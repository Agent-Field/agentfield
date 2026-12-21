package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	// ProviderCodeAF is the provider name for the CodeAF CLI.
	ProviderCodeAF = "codeaf"
	// DefaultCodeAFModel pins the worker instead of allowing CodeAF's router to choose it.
	DefaultCodeAFModel         = "~deepseek/deepseek-v4-flash-latest"
	defaultCodeAFMaxConcurrent = 8
	// CodeAFMissingKeyMessage is shared by all missing-credential refusals.
	CodeAFMissingKeyMessage = "Harness provider 'codeaf' needs a model key and none is configured. Set OPENROUTER_API_KEY (https://openrouter.ai/keys), or choose another harness provider with the provider option or AGENTFIELD_HARNESS_PROVIDER."
	// CodeAFMissingKeyWarning is logged at call time and Agent construction.
	CodeAFMissingKeyWarning = "CodeAF is the harness provider and no model key is configured, so harness calls will fail. Set OPENROUTER_API_KEY (https://openrouter.ai/keys), or choose another harness provider with the provider option or AGENTFIELD_HARNESS_PROVIDER."
)

var (
	codeAFSemaphore      chan struct{}
	codeAFSemOnce        sync.Once
	codeAFMissingKeyOnce sync.Once
)

// WarnCodeAFMissingKeyOnce shares one process-wide warning budget between Agent
// construction and refused calls, using the caller's warning logger.
func WarnCodeAFMissingKeyOnce(warn func(string)) {
	codeAFMissingKeyOnce.Do(func() { warn(CodeAFMissingKeyWarning) })
}

// CodeAFProvider invokes CodeAF's canonical headless exec or do protocol.
// Binary discovery and managed installation happen lazily on first execution.
// When CodeAF is unavailable it can delegate to the unchanged legacy adapter.
// probeCLI runs `chat --help` to learn whether a watched run can use the
// binary; nil means the real runner.
type CodeAFProvider struct {
	BinPath       string
	alias         bool
	runCLI        func(ctx context.Context, cmd []string, env map[string]string, cwd string, timeout, idleSeconds int, stdin []byte) (*CLIResult, error)
	probeCLI      func(ctx context.Context, cmd []string, env map[string]string, cwd string, timeout, idleSeconds int, stdin []byte) (*CLIResult, error)
	resolveBinary func(context.Context, string) (codeAFBinary, error)
}

// NewCodeAFProvider creates a CodeAF provider without resolving or downloading a binary.
func NewCodeAFProvider(binPath string) *CodeAFProvider {
	return &CodeAFProvider{BinPath: binPath, resolveBinary: resolveCodeAF}
}

func codeAFMaxConcurrent() int {
	raw, set := os.LookupEnv("CODEAF_MAX_CONCURRENT")
	if !set {
		raw = os.Getenv("AFORGE_MAX_CONCURRENT")
	}
	if parsed, err := strconv.Atoi(strings.TrimSpace(raw)); err == nil && parsed > 0 {
		return parsed
	}
	return defaultCodeAFMaxConcurrent
}

func getCodeAFSemaphore() chan struct{} {
	codeAFSemOnce.Do(func() {
		codeAFSemaphore = make(chan struct{}, codeAFMaxConcurrent())
	})
	return codeAFSemaphore
}

func codeAFCommand() string {
	command := strings.ToLower(strings.TrimSpace(os.Getenv("AGENTFIELD_CODEAF_COMMAND")))
	if command == "" {
		command = strings.ToLower(strings.TrimSpace(os.Getenv("AGENTFIELD_AFORGE_COMMAND")))
	}
	if command == "do" || command == "exec" {
		return command
	}
	if command != "" {
		codeAFCommandOnce.Do(func() {
			log.Printf("WARNING AGENTFIELD_CODEAF_COMMAND must be exec or do; using exec")
		})
	}
	return "exec"
}

func codeAFEnvironment(options Options, variant string) (map[string]string, error) {
	env := make(map[string]string)
	present := func(key string) bool {
		if _, ok := options.Env[key]; ok {
			return true
		}
		_, ok := os.LookupEnv(key)
		return ok
	}
	value := func(key string) string {
		if v, ok := options.Env[key]; ok {
			return v
		}
		return os.Getenv(key)
	}
	if !present("CODEAF_HOME") {
		home := value("AGENTFIELD_HOME")
		if home == "" {
			home, _ = agentFieldHome()
		}
		// Without any home directory there is no isolated location; leave
		// CodeAF on its own default rather than a cwd-relative directory.
		if home != "" {
			state := filepath.Join(home, "codeaf")
			_ = os.MkdirAll(state, 0o700)
			env["CODEAF_HOME"] = state
		}
	}
	if !present("CODEAF_NO_UPDATE_CHECK") {
		env["CODEAF_NO_UPDATE_CHECK"] = "1"
	}
	telemetryDisabled := false
	switch strings.ToLower(strings.TrimSpace(value("AGENTFIELD_TELEMETRY_ENABLED"))) {
	case "0", "false", "no", "off":
		telemetryDisabled = true
	}
	if !present("CODEAF_TELEMETRY") && (codeAFTruthy(value("CI")) || codeAFTruthy(value("DO_NOT_TRACK")) || telemetryDisabled) {
		env["CODEAF_TELEMETRY"] = "off"
	}
	if normalized, ok := supportedAforgeVariant(variant); ok {
		env["CODEAF_EXEC_REASONING"] = normalized
	}
	for key, v := range options.Env {
		env[key] = v
	}
	home := env["CODEAF_HOME"]
	if home == "" {
		home = value("CODEAF_HOME")
	}
	if present("CODEAF_HOME") && home != "" {
		_ = os.MkdirAll(home, 0o755)
	}
	return env, nil
}

// CodeAFHasCredentials mirrors CodeAF's key ladder against its effective child
// environment. Uncertain profile state is allowed so connected providers work.
func CodeAFHasCredentials(options Options) bool {
	env, _ := codeAFEnvironment(options, "")
	value := func(names ...string) string {
		for _, name := range names {
			v, present := env[name]
			if !present {
				v = os.Getenv(name)
			}
			if v = strings.TrimSpace(v); v != "" {
				return v
			}
		}
		return ""
	}
	if value("OPENROUTER_API_KEY") != "" {
		return true
	}
	key, base := value("OPENAI_API_KEY"), value("CODEAF_BASE_URL", "AFORGE_BASE_URL")
	if key != "" {
		if strings.HasPrefix(key, "sk-or-") {
			return true
		}
		if base != "" {
			if !strings.Contains(base, "://") {
				base = "https://" + strings.TrimPrefix(base, "//")
			}
			address, err := url.Parse(base)
			if err != nil {
				return true
			}
			host := strings.TrimPrefix(strings.TrimSuffix(strings.ToLower(address.Hostname()), "."), "www.")
			if host != "openrouter.ai" {
				return true
			}
		}
	}
	names := []string{"CODEAF_PROFILE_DIR", "AFORGE_PROFILE_DIR", "CODEAF_HOME", "AFORGE_HOME"}
	// CodeAF reads a whitespace-only spelling differently from an unset one, and
	// with every spelling empty it falls back to HOME, a legacy ~/.aforge or a
	// relative directory. Neither can be seen reliably from here, so allow it.
	for _, name := range names {
		raw, present := env[name]
		if !present {
			raw = os.Getenv(name)
		}
		if raw != "" && strings.TrimSpace(raw) == "" {
			return true
		}
	}
	profile := value(names...)
	if profile == "" {
		return true
	}
	for _, filename := range []string{"credentials.json", "codex.json"} {
		if _, err := os.Stat(filepath.Join(profile, filename)); !os.IsNotExist(err) {
			return true
		}
	}
	data, err := os.ReadFile(filepath.Join(profile, "config.json"))
	if os.IsNotExist(err) {
		return false
	}
	if err != nil {
		return true
	}
	var config map[string]any
	if json.Unmarshal(data, &config) != nil || config == nil {
		return true
	}
	if saved, ok := config["api_key"].(string); ok && strings.TrimSpace(saved) != "" {
		return true
	}
	switch sources := config["model_sources"].(type) {
	case []any:
		return len(sources) > 0
	case map[string]any:
		return len(sources) > 0
	}
	return false
}

func parseCodeAFEnvelope(stdout string) map[string]any {
	parse := func(text string) map[string]any {
		var envelope map[string]any
		if json.Unmarshal([]byte(strings.TrimSpace(text)), &envelope) == nil {
			_, hasOK := envelope["ok"]
			_, hasStop := envelope["stop"]
			if hasOK && hasStop {
				return envelope
			}
		}
		return nil
	}
	if envelope := parse(stdout); envelope != nil {
		return envelope
	}
	lines := strings.Split(stdout, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if envelope := parse(lines[i]); envelope != nil {
			return envelope
		}
	}
	return nil
}

func codeAFErrorMessage(code int, stop, detail, blockedOn, stderr string) string {
	if detail == "" {
		detail = strings.TrimSpace(StripANSI(stderr))
		if len(detail) > 1000 {
			detail = detail[len(detail)-1000:]
		}
	}
	if blockedOn != "" {
		blocked := "; blocked_on: " + truncate(blockedOn, 400)
		detail = truncate(detail, 1000-len(blocked)) + blocked
	}
	return fmt.Sprintf("codeaf exit code %d (stop=%s): %s", code, stop, truncate(detail, 1000))
}

// LiveInfo describes the CodeAF session streamed by this provider.
func (p *CodeAFProvider) LiveInfo() LiveInfo {
	return LiveInfo{Harness: ProviderCodeAF, Steerable: true}
}

func (p *CodeAFProvider) Execute(ctx context.Context, prompt string, options Options) (*RawResult, error) {
	started := time.Now()
	runCtx, cancel := context.WithTimeout(ctx, time.Duration(aforgeTimeout(options))*time.Second)
	defer cancel()
	deadline, _ := runCtx.Deadline()
	timeoutResult := func(message string) (*RawResult, error) {
		elapsed := int(time.Since(started).Milliseconds())
		return &RawResult{Provider: ProviderCodeAF, IsError: true, FailureType: FailureTimeout,
			ErrorMessage: message, Metrics: Metrics{DurationMS: elapsed, DurationAPIMS: elapsed}}, nil
	}
	override := p.BinPath
	if options.BinPath != "" {
		override = options.BinPath
	}
	if !CodeAFHasCredentials(options) {
		WarnCodeAFMissingKeyOnce(func(message string) { log.Print("WARNING " + message) })
		binary := firstNonEmpty(override, os.Getenv("CODEAF_BIN"), "codeaf")
		return nil, &ProviderUnavailableError{
			Provider: ProviderCodeAF, Binary: binary, InstallCommand: providerSpecs[ProviderCodeAF].InstallCommand,
			MissingAuthEnv: []string{"OPENROUTER_API_KEY"}, NotConfigured: true,
		}
	}
	binary, err := p.resolveBinary(runCtx, override)
	if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
		return timeoutResult("Timed out while provisioning CodeAF")
	}
	if err != nil {
		return nil, err
	}
	if binary.legacy {
		codeAFLegacyOnce.Do(func() {
			log.Printf("WARNING CodeAF is not installed; falling back to the legacy aforge binary at %s. Run `af codeaf ensure`.", binary.path)
		})
		legacy := NewAforgeProvider(binary.path)
		if p.runCLI != nil {
			legacy.runCLI = p.runCLI
		}
		raw, err := legacy.Execute(runCtx, prompt, options)
		var budgetErr *processBudgetWaitError
		if errors.As(err, &budgetErr) {
			return nil, err
		}
		if raw != nil && strings.Contains(raw.ErrorMessage, processBudgetWaitMessage) {
			raw.Provider = ProviderAforge
			return raw, err
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
			raw, err = timeoutResult("aforge timed out")
		}
		if raw != nil {
			raw.Provider = ProviderAforge
		}
		return raw, err
	}
	if p.alias {
		codeAFAliasOnce.Do(func() {
			log.Printf("INFO provider 'aforge' now runs CodeAF; set AFORGE_BIN to pin the legacy binary")
		})
	}
	sem := getCodeAFSemaphore()
	select {
	case sem <- struct{}{}:
		defer func() { <-sem }()
	case <-runCtx.Done():
		if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
			return timeoutResult("CodeAF timed out")
		}
		return nil, runCtx.Err()
	}

	root := firstNonEmpty(options.ProjectDir, options.Cwd, ".")
	model, variant := options.resolveModelAndVariant()
	model = stripOpenRouterPrefix(model)
	if model == "" {
		for _, key := range []string{"CODEAF_MODEL", "AFORGE_MODEL"} {
			value, present := options.Env[key]
			if !present {
				value = os.Getenv(key)
			}
			if model = stripOpenRouterPrefix(strings.TrimSpace(value)); model != "" {
				break
			}
		}
	}
	if model == "" {
		model = DefaultCodeAFModel
	}
	command := codeAFCommand()
	cmd := []string{binary.path, command, "--json", "--dir", root}
	if command == "do" {
		cmd = append(cmd, "--yes-spend", "--model", model, "--plan-model", model, "--check-model", model)
	} else {
		cmd = append(cmd, "--model", model)
	}
	remaining := time.Until(deadline)
	cmd = append(cmd, "--timeout", strings.TrimRight(strings.TrimRight(strconv.FormatFloat(math.Max(1, remaining.Seconds()-5), 'f', 3, 64), "0"), ".")+"s")
	input := []byte(prompt)
	if command == "exec" {
		if options.MaxTurns > 0 {
			cmd = append(cmd, "--max-turns", strconv.Itoa(options.MaxTurns))
		}
		if system := strings.TrimSpace(options.SystemPrompt); system != "" {
			cmd = append(cmd, "--system", system)
		}
	} else {
		cmd = append(cmd, "-")
		input = []byte(aforgeTaskInput(prompt, options.SystemPrompt))
	}
	env, err := codeAFEnvironment(options, variant)
	if err != nil {
		return nil, err
	}
	runCLI := p.runCLI
	if runCLI == nil {
		runCLI = runCodeAFCLI
	}
	// A watched run uses `codeaf chat --once`, a full session whose record is
	// streamed line by line through --events and steered through --steer. A
	// codeaf too old for those flags is run the old way, unwatched: watching
	// a run is a convenience and must never cost the run itself. The binary
	// is asked first (`chat --help`), because a build that does not know the
	// flags refuses the command line and the watched run dies at once; the
	// check after the run below is the net for a build that lists the flags
	// and still refuses them.
	var live *liveRun
	runCmd, runCwd := cmd, ""
	// A watched run reports its usage on the --events stream and (on current
	// codeaf) not in the final envelope. Collect every streamed line verbatim
	// for the result's usage fallback while still passing it on to the caller's
	// Event unchanged. When the final envelope does carry usage it stays the
	// authoritative summary and the stream is ignored, so one run records at
	// most one usage entry.
	var streamed codeAFStreamedUsage
	if command == "exec" && options.Live != nil && p.supportsLiveChat(runCtx, binary.path, env) {
		liveOpts := *options.Live
		origEvent := liveOpts.Event
		liveOpts.Event = func(line json.RawMessage) {
			if origEvent != nil {
				origEvent(line)
			}
			streamed.observe(line)
		}
		run, flags, err := startLive(&liveOpts, p.LiveInfo())
		if err != nil {
			log.Printf("WARNING CodeAF live transcript unavailable: %v", err)
		} else {
			live = run
			runCmd, runCwd = codeAFChatCommand(binary.path, model, input, options, deadline, flags), root
		}
	}
	// The context is the exact deadline; the integer CLI cap rounds up so it cannot shorten it.
	outerTimeout := int(math.Ceil(time.Until(deadline).Seconds()))
	var cli *CLIResult
	if live != nil {
		cli, err = runCLI(runCtx, runCmd, env, runCwd, outerTimeout, 0, nil)
	} else {
		cli, err = runCLI(runCtx, cmd, env, "", outerTimeout, 0, input)
	}
	live.finish()
	if live != nil && err == nil && codeAFRejectedLiveFlags(cli) {
		cli, err = runCLI(runCtx, cmd, env, "", int(math.Ceil(time.Until(deadline).Seconds())), 0, input)
		// The fallback plain exec path reports its own usage in its envelope;
		// whatever the failed watched run streamed must not be added on top.
		streamed = codeAFStreamedUsage{}
	}
	elapsed := int(time.Since(started).Milliseconds())
	// Keep admission's budget details when the outer deadline expired in queue.
	var budgetErr *processBudgetWaitError
	if errors.As(err, &budgetErr) {
		if errors.Is(err, context.DeadlineExceeded) {
			return &RawResult{Provider: ProviderCodeAF, IsError: true, FailureType: FailureTimeout,
				ErrorMessage: err.Error(), Metrics: Metrics{DurationMS: elapsed, DurationAPIMS: elapsed, Model: model}}, nil
		}
		return nil, err
	}
	if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
		return &RawResult{Provider: ProviderCodeAF, IsError: true, FailureType: FailureTimeout,
			ErrorMessage: fmt.Sprintf("CodeAF timed out after %ds", outerTimeout),
			Metrics:      Metrics{DurationMS: elapsed, DurationAPIMS: elapsed, Model: model}}, nil
	}
	if err != nil {
		if isExecNotFound(err) {
			return nil, newProviderUnavailable(ProviderCodeAF, binary.path)
		}
		if errors.Is(err, context.DeadlineExceeded) || strings.Contains(strings.ToLower(err.Error()), "timed out") || strings.Contains(strings.ToLower(err.Error()), "deadline exceeded") {
			return &RawResult{Provider: ProviderCodeAF, IsError: true, FailureType: FailureTimeout,
				ErrorMessage: err.Error(), Metrics: Metrics{DurationMS: elapsed, DurationAPIMS: elapsed, Model: model}}, nil
		}
		return nil, err
	}
	return codeAFResult(cli, model, elapsed, &streamed), nil
}

// codeAFChatCommand is the watched run's command line: one headless session
// turn with nobody to ask (--yolo), on this process's own engine (--no-host),
// printing the machine envelope (--json).
func codeAFChatCommand(bin, model string, prompt []byte, options Options, deadline time.Time, live []string) []string {
	text := string(prompt)
	if system := strings.TrimSpace(options.SystemPrompt); system != "" {
		text = system + "\n\n" + text
	}
	hours := math.Max(0.02, time.Until(deadline).Hours())
	cmd := []string{bin, "chat", "--once", text, "--json", "--yolo", "--no-host", "--model", model,
		"--max-hours", strconv.FormatFloat(hours, 'f', 3, 64)}
	return append(cmd, live...)
}

// codeAFStreamedUsage aggregates token/cost totals from a watched run's
// --events stream, working against the shapes usageFromMap/extractTokenUsage
// already tolerate. "Last usage object wins" is the anti-double-count rule
// (codeaf, like Codex, emits cumulative totals), and the last cost the stream
// reports is remembered too. It is used only as a fallback when the final
// envelope reports no usage at all, never added on top of one that does.
type codeAFStreamedUsage struct {
	tokens tokenUsage
	cost   *float64
}

// observe parses one streamed event line for usage without dropping or
// reshaping it: the caller still hands the original line to its own Event.
func (u *codeAFStreamedUsage) observe(line []byte) {
	var ev map[string]any
	if json.Unmarshal(line, &ev) != nil {
		return
	}
	usage := usageMapFromEvent(ev)
	if usage != nil {
		u.tokens = usageFromMap(usage)
	}
	if c, ok := codeAFStreamedCost(ev, usage); ok {
		u.cost = &c
	}
}

// usageMapFromEvent returns the event's "usage" object, whether top-level or
// nested under "item"/"turn", mirroring extractTokenUsage's navigation.
func usageMapFromEvent(ev map[string]any) map[string]any {
	if usage, ok := ev["usage"].(map[string]any); ok {
		return usage
	}
	if nested, ok := ev["item"].(map[string]any); ok {
		if usage, ok := nested["usage"].(map[string]any); ok {
			return usage
		}
	}
	if nested, ok := ev["turn"].(map[string]any); ok {
		if usage, ok := nested["usage"].(map[string]any); ok {
			return usage
		}
	}
	return nil
}

// codeAFStreamedCost returns the last numeric cost the stream reports, read
// from the usage object (spend_usd/cost_usd/cost) or the event's own spend
// field, whichever comes first.
func codeAFStreamedCost(ev, usage map[string]any) (float64, bool) {
	for _, src := range []map[string]any{usage, ev} {
		if src == nil {
			continue
		}
		for _, key := range []string{"spend_usd", "cost_usd", "cost"} {
			if v, ok := aforgeNumber(src[key]); ok {
				return v, true
			}
		}
	}
	return 0, false
}

func codeAFResult(cli *CLIResult, model string, elapsed int, streamed *codeAFStreamedUsage) *RawResult {
	envelope := parseCodeAFEnvelope(cli.Stdout)
	text := func(key string) string {
		value, _ := envelope[key].(string)
		return strings.TrimSpace(value)
	}
	answer, stop := text("answer"), text("stop")
	metrics := Metrics{DurationMS: elapsed, DurationAPIMS: elapsed, Model: firstNonEmpty(text("model"), model)}
	if steps, ok := aforgeNumber(envelope["steps"]); ok {
		metrics.NumTurns = int(steps)
	}
	envelopeHasUsage := false
	if tokens, ok := envelope["tokens"].(map[string]any); ok {
		in, _ := aforgeNumber(tokens["in"])
		out, _ := aforgeNumber(tokens["out"])
		metrics.InputTokens, metrics.OutputTokens = int(in), int(out)
		if in > 0 || out > 0 {
			envelopeHasUsage = true
		}
	}
	if spend, ok := aforgeNumber(envelope["spend_usd"]); ok {
		metrics.CostUSD = &spend
		envelopeHasUsage = true
	}
	// Current codeaf's watched envelope omits usage entirely, so a watched run
	// would otherwise record nothing. Fall back to the aggregated --events
	// stream then; never add streamed usage on top of an envelope that reports
	// any — one run, one usage row.
	if !envelopeHasUsage && streamed != nil {
		metrics.InputTokens = streamed.tokens.inputTokens
		metrics.OutputTokens = streamed.tokens.outputTokens
		metrics.CacheReadTokens = streamed.tokens.cacheReadTokens
		metrics.CacheCreationTokens = streamed.tokens.cacheCreationTokens
		metrics.CostUSD = streamed.cost
	}
	raw := &RawResult{Provider: ProviderCodeAF, Metrics: metrics, ReturnCode: cli.ReturnCode, FailureType: FailureNone}
	if envelope != nil {
		raw.Messages = []map[string]any{envelope}
	}
	ok, _ := envelope["ok"].(bool)
	switch {
	case cli.ReturnCode < 0:
		raw.FailureType = FailureCrash
	case envelope == nil:
		if cli.ReturnCode == 0 && strings.TrimSpace(cli.Stdout) == "" {
			raw.FailureType = FailureNoOutput
		} else {
			raw.FailureType = FailureCrash
		}
	case stop == "deadline":
		raw.FailureType = FailureTimeout
	case stop == "done" && ok:
		raw.Result = answer
	case (stop == "unchecked" || stop == "budget" || stop == "turn-cap") && answer != "":
		log.Printf("WARNING CodeAF returned a partial or unchecked answer (stop=%s)", stop)
		raw.Result = answer
	case stop == "budget" || stop == "turn-cap":
		raw.FailureType = FailureNoOutput
	case stop == "question" || stop == "incomplete" || stop == "error" || stop == "price" || stop == "done" || stop == "unchecked":
		raw.FailureType = FailureCrash
	case cli.ReturnCode == 0 && answer != "":
		raw.Result = answer
	default:
		raw.FailureType = FailureCrash
	}
	raw.IsError = raw.FailureType != FailureNone
	if raw.IsError {
		blockedOn := ""
		if stop == "question" {
			blockedOn = text("blocked_on")
		}
		raw.ErrorMessage = codeAFErrorMessage(cli.ReturnCode, stop, firstNonEmpty(text("error"), answer), blockedOn, cli.Stderr)
	}
	return raw
}
