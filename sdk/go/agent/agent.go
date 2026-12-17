package agent

import (
	"bytes"
	"context"
	cryptorand "crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math/rand"
	"net"
	"net/http"
	"net/url"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/Agent-Field/agentfield/sdk/go/ai"
	"github.com/Agent-Field/agentfield/sdk/go/client"
	"github.com/Agent-Field/agentfield/sdk/go/did"
	"github.com/Agent-Field/agentfield/sdk/go/harness"
	triggerspkg "github.com/Agent-Field/agentfield/sdk/go/triggers"
	"github.com/Agent-Field/agentfield/sdk/go/types"
)

// processInstanceID is shared by every Agent in this boot and survives reconnects.
var processInstanceID = func() string {
	var b [16]byte
	if _, err := cryptorand.Read(b[:]); err != nil {
		panic(err)
	}
	b[6] = (b[6] & 15) | 64
	b[8] = (b[8] & 63) | 128
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[:4], b[4:6], b[6:8], b[8:10], b[10:])
}()

type executionContextKey struct{}

// RunWatchedHeader is set to "1" by the control plane on execution deliveries
// whose run has an owner watching its live harness transcript.
const RunWatchedHeader = "X-AgentField-Run-Watched"

// ExecutionContext captures the headers AgentField sends with each execution request.
type ExecutionContext struct {
	RunID             string
	ExecutionID       string
	ParentExecutionID string
	SessionID         string
	ActorID           string
	WorkflowID        string
	ParentWorkflowID  string
	RootWorkflowID    string
	Depth             int
	AgentNodeID       string
	ReasonerName      string
	StartedAt         time.Time
	RunWatched        bool

	// DID fields — populated when DID authentication is enabled.
	CallerDID    string
	TargetDID    string
	AgentNodeDID string
}

func init() {
	rand.Seed(time.Now().UnixNano())
}

// HandlerFunc processes a reasoner invocation.
type HandlerFunc func(ctx context.Context, input map[string]any) (any, error)

// ReasonerOption applies metadata to a reasoner registration.
type ReasonerOption func(*Reasoner)

// WithInputSchema overrides the auto-generated input schema.
func WithInputSchema(raw json.RawMessage) ReasonerOption {
	return func(r *Reasoner) {
		if len(raw) > 0 {
			r.InputSchema = raw
		}
	}
}

// WithOutputSchema overrides the default output schema.
func WithOutputSchema(raw json.RawMessage) ReasonerOption {
	return func(r *Reasoner) {
		if len(raw) > 0 {
			r.OutputSchema = raw
		}
	}
}

// WithCLI marks this reasoner as CLI-accessible.
func WithCLI() ReasonerOption {
	return func(r *Reasoner) {
		r.CLIEnabled = true
	}
}

// WithDefaultCLI marks the reasoner as the default CLI handler.
func WithDefaultCLI() ReasonerOption {
	return func(r *Reasoner) {
		r.CLIEnabled = true
		r.DefaultCLI = true
	}
}

// WithCLIFormatter registers a custom formatter for CLI output.
func WithCLIFormatter(formatter func(context.Context, any, error)) ReasonerOption {
	return func(r *Reasoner) {
		r.CLIFormatter = formatter
	}
}

// WithDescription adds a caller-facing summary for the reasoner. It is shown
// by local help/list commands AND registered with the control plane, where
// discovery (`GET /api/v1/discovery/capabilities`) and `af ls` surface it —
// say what the reasoner does and when a caller should pick it.
func WithDescription(desc string) ReasonerOption {
	return func(r *Reasoner) {
		r.Description = desc
	}
}

// WithAcceptsWebhook sets the accepts_webhook flag for UI-managed trigger guardrailing.
// Pass "true" to explicitly opt in, "false" to refuse, or omit for auto-detect (True if
// any triggers declared, else "warn").
func WithAcceptsWebhook(flag string) ReasonerOption {
	return func(r *Reasoner) {
		if flag != "" {
			r.AcceptsWebhook = &flag
		}
	}
}

// Reasoner represents a single handler exposed by the agent.
type Reasoner struct {
	Name         string
	Handler      HandlerFunc
	InputSchema  json.RawMessage
	OutputSchema json.RawMessage
	Tags         []string

	CLIEnabled   bool
	DefaultCLI   bool
	CLIFormatter func(context.Context, any, error)
	Description  string

	// VCEnabled overrides the agent-level VCEnabled setting for this reasoner.
	// nil = inherit agent setting, true/false = override.
	VCEnabled *bool

	// RequireRealtimeValidation forces control-plane verification for this
	// reasoner, skipping local verification even when enabled.
	RequireRealtimeValidation bool

	// Triggers declares external Sources whose events should invoke this
	// reasoner. Bindings are sent at registration time; the control plane
	// upserts a code-managed Trigger per binding. The canonical form is
	// WithTriggers(...); the WithEventTrigger / WithScheduleTrigger helpers
	// are sugar that append to this slice.
	Triggers []types.TriggerBinding

	// AcceptsWebhook controls whether UI-managed triggers can invoke this reasoner.
	// nil/empty = inherit default ("warn"), "true" = explicitly opt in, "false" = explicitly refuse.
	// Auto-set to "true" if any Triggers are declared.
	AcceptsWebhook *string

	// triggerBindings stores the full triggers.Binding values (including the
	// non-serialisable Transform function) for dispatch-time use. Populated
	// by withTriggersBinding / OnEvent / OnSchedule. Not exported because
	// the wire payload uses Triggers (types.TriggerBinding) above.
	triggerBindings []triggerspkg.Binding
}

// EventTrigger describes an external event source binding for a reasoner.
// Use it as a typed argument to WithTriggers — the control plane registers
// the binding and minting of the public ingest URL happens server-side.
type EventTrigger struct {
	Source    string
	Types     []string
	SecretEnv string
	Config    map[string]any
}

// ScheduleTrigger describes a cron-style schedule binding for a reasoner.
// Use it as a typed argument to WithTriggers; the control plane runs the
// schedule and dispatches a synthetic "tick" event when it fires.
type ScheduleTrigger struct {
	Cron     string
	Timezone string
}

// captureCodeOrigin captures the file and line number of the caller using runtime.Caller.
// skip=1 walks past captureCodeOrigin to the immediate caller (e.g., WithEventTrigger).
// skip=2 walks past captureCodeOrigin and WithEventTrigger to the user's call site.
func captureCodeOrigin(skip int) string {
	_, file, line, ok := runtime.Caller(skip)
	if !ok {
		return ""
	}
	return fmt.Sprintf("%s:%d", file, line)
}

// WithTriggers is the canonical decorator-equivalent for declaring trigger
// bindings on a Go reasoner. Pass a mix of EventTrigger, ScheduleTrigger,
// or triggers.Binding values; unknown types are silently ignored so adding
// new kinds later is backward compatible.
func WithTriggers(trigs ...any) ReasonerOption {
	codeOrigin := captureCodeOrigin(2)
	return func(r *Reasoner) {
		for _, t := range trigs {
			// If it's a triggers.Binding, store both the wire binding AND
			// the full Binding (preserving Transform) for dispatch-time use.
			if tb, ok := t.(triggerspkg.Binding); ok {
				wire := bindingToWire(tb)
				if wire.CodeOrigin == "" {
					wire.CodeOrigin = codeOrigin
				}
				if tb.CodeOrigin == "" {
					tb.CodeOrigin = codeOrigin
				}
				r.Triggers = append(r.Triggers, wire)
				r.triggerBindings = append(r.triggerBindings, tb)
				continue
			}
			binding, ok := triggerToBinding(t)
			if !ok {
				continue
			}
			if binding.CodeOrigin == "" {
				binding.CodeOrigin = codeOrigin
			}
			r.Triggers = append(r.Triggers, binding)
		}
	}
}

// WithEventTrigger is sugar that appends a single EventTrigger to the
// reasoner's bindings. It is equivalent to
// WithTriggers(EventTrigger{Source: source, Types: types}).
func WithEventTrigger(source string, eventTypes ...string) ReasonerOption {
	codeOrigin := captureCodeOrigin(2)
	return func(r *Reasoner) {
		b, _ := triggerToBinding(EventTrigger{Source: source, Types: eventTypes})
		b.CodeOrigin = codeOrigin
		r.Triggers = append(r.Triggers, b)
	}
}

// WithScheduleTrigger is sugar for declaring a single cron schedule. The
// expression follows the standard 5-field cron format.
func WithScheduleTrigger(expression string) ReasonerOption {
	codeOrigin := captureCodeOrigin(2)
	return func(r *Reasoner) {
		b, _ := triggerToBinding(ScheduleTrigger{Cron: expression})
		b.CodeOrigin = codeOrigin
		r.Triggers = append(r.Triggers, b)
	}
}

// WithTriggerSecretEnv attaches a secret env var name to the most recently
// declared trigger binding on the reasoner. Use it after WithEventTrigger
// when the source requires a secret (Stripe, GitHub, Slack, generic_hmac).
func WithTriggerSecretEnv(envVar string) ReasonerOption {
	return func(r *Reasoner) {
		if len(r.Triggers) == 0 {
			return
		}
		r.Triggers[len(r.Triggers)-1].SecretEnvVar = envVar
	}
}

// WithTriggerConfig attaches a config blob to the most recently declared
// trigger binding. Source impls validate the config server-side.
func WithTriggerConfig(cfg map[string]any) ReasonerOption {
	return func(r *Reasoner) {
		if len(r.Triggers) == 0 {
			return
		}
		raw, err := json.Marshal(cfg)
		if err != nil {
			return
		}
		r.Triggers[len(r.Triggers)-1].Config = raw
	}
}

// triggerToBinding normalizes typed trigger values into the wire payload.
func triggerToBinding(t any) (types.TriggerBinding, bool) {
	switch v := t.(type) {
	case EventTrigger:
		var cfg json.RawMessage
		if len(v.Config) > 0 {
			if raw, err := json.Marshal(v.Config); err == nil {
				cfg = raw
			}
		}
		return types.TriggerBinding{
			Source:       v.Source,
			EventTypes:   v.Types,
			Config:       cfg,
			SecretEnvVar: v.SecretEnv,
		}, true
	case ScheduleTrigger:
		tz := v.Timezone
		if tz == "" {
			tz = "UTC"
		}
		cfg, _ := json.Marshal(map[string]any{
			"expression": v.Cron,
			"timezone":   tz,
		})
		return types.TriggerBinding{Source: "cron", Config: cfg}, true
	case triggerspkg.Binding:
		return bindingToWire(v), true
	default:
		return types.TriggerBinding{}, false
	}
}

// WithVCEnabled overrides VC generation for this specific reasoner.
func WithVCEnabled(enabled bool) ReasonerOption {
	return func(r *Reasoner) {
		r.VCEnabled = &enabled
	}
}

// WithReasonerTags sets tags for this reasoner (used for tag-based authorization).
func WithReasonerTags(tags ...string) ReasonerOption {
	return func(r *Reasoner) {
		r.Tags = tags
	}
}

// WithRequireRealtimeValidation forces control-plane verification for this
// reasoner instead of local verification, even when LocalVerification is enabled.
func WithRequireRealtimeValidation() ReasonerOption {
	return func(r *Reasoner) {
		r.RequireRealtimeValidation = true
	}
}

// ExecuteError is a structured error from agent-to-agent calls via the control
// plane. It preserves the HTTP status code and any structured error details
// (e.g., permission_denied response fields) so callers can inspect them.
type ExecuteError struct {
	StatusCode   int
	Message      string
	ErrorDetails interface{}
}

func (e *ExecuteError) Error() string {
	return e.Message
}

// Config drives Agent behaviour.
type Config struct {
	// NodeID is the unique identifier for this agent node. Required.
	// Must be a non-empty identifier suitable for registration (alphanumeric
	// characters, hyphens are recommended). Example: "my-agent-1".
	NodeID string

	// Version identifies the agent implementation version. Required.
	// Typically in semver or short string form (e.g. "v1.2.3" or "1.0.0").
	Version string

	// TeamID groups related agents together for organization. Optional.
	// Default: "default" (if empty, New() sets it to "default").
	TeamID string

	// AgentFieldURL is the base URL of the AgentField control plane server.
	// Optional for local-only or serverless usage, required when registering
	// with a control plane or making cross-node calls. Default: empty.
	// Format: a valid HTTP/HTTPS URL, e.g. "https://agentfield.example.com".
	AgentFieldURL string

	// ListenAddress is the network address the agent HTTP server binds to.
	// Optional. Default: ":8001" (if empty, New() sets it to ":8001").
	// Format: "host:port" or ":port" (e.g. ":8001" or "0.0.0.0:8001").
	ListenAddress string

	// PublicURL is the public-facing base URL reported to the control plane.
	// Optional. Default: "http://localhost" + ListenAddress (if empty,
	// New() constructs a default using ListenAddress).
	// Format: a valid HTTP/HTTPS URL.
	PublicURL string

	// Token is the bearer token used for authenticating to the control plane.
	// Optional. Default: empty (no auth). When set, the token is sent as
	// an Authorization: Bearer <token> header on control-plane requests.
	Token string

	// APIKey authenticates control-plane requests via the X-API-Key header.
	// Optional. Defaults to the AGENTFIELD_API_KEY environment variable, which
	// `af run` exports for the agents it starts, so an agent registers against
	// an authenticated control plane without carrying the key in its code.
	// Unlike Token this is only ever sent outbound; it is not used to validate
	// incoming requests.
	APIKey string

	// DeploymentType describes how the agent runs (affects execution behavior).
	// Optional. Default: "long_running". Common values: "long_running",
	// "serverless". Use a descriptive string for custom modes.
	DeploymentType string

	// LeaseRefreshInterval controls how frequently the agent refreshes its
	// lease/heartbeat with the control plane. Optional.
	// Default: 2m (2 minutes). Valid: any positive time.Duration. This value
	// is also sent to the control plane as the HeartbeatInterval during node
	// registration; when zero, the registration falls back to 30s. When
	// DisableLeaseLoop is true, "0s" is registered instead so the control
	// plane does not expect heartbeats.
	LeaseRefreshInterval time.Duration

	// CallTimeout bounds every INDIVIDUAL outbound HTTP request this agent
	// makes through its shared client (e.g. memory backend requests).
	// Optional. Default: 15s.
	//
	// NOTE: cross-agent Call() does NOT use this timeout. Its async submit and
	// status polls run through dedicated clients bounded by
	// AGENTFIELD_CALL_SUBMIT_TIMEOUT_SECONDS / AGENTFIELD_CALL_POLL_TIMEOUT_SECONDS,
	// with transient failures retried within AGENTFIELD_CALL_RETRY_WINDOW_SECONDS,
	// so a child reasoner may run arbitrarily long; bound the overall Call wait
	// with the ctx passed to Call instead.
	CallTimeout time.Duration

	// ShutdownTimeout is the maximum time graceful shutdown waits for in-flight
	// executions. It overrides AGENTFIELD_SHUTDOWN_TIMEOUT. Default: 30s.
	ShutdownTimeout time.Duration

	// DisableLeaseLoop disables automatic periodic lease refreshes.
	// Optional. Default: false. When true, node registration reports
	// HeartbeatInterval as "0s" to signal that the agent does not heartbeat.
	DisableLeaseLoop bool

	// Logger is used for agent logging output. Optional.
	// Default: a standard logger writing to stdout with the "[agent] " prefix
	// (if nil, New() creates a default logger).
	Logger *log.Logger

	// AIConfig configures LLM/AI capabilities for the agent.
	// Optional. If nil, AI features are disabled. Provide a valid
	// *ai.Config to enable AI-related APIs.
	AIConfig *ai.Config

	// CLIConfig controls CLI-specific behaviour and help text.
	// Optional. If nil, CLI behavior uses sensible defaults.
	CLIConfig *CLIConfig

	// MemoryBackend allows plugging in a custom memory storage backend.
	// Optional. If nil, an in-memory backend is used (data lost on restart).
	MemoryBackend MemoryBackend

	// DID is the agent's decentralized identifier for DID authentication.
	// Optional. If set along with PrivateKeyJWK, enables DID auth on
	// all control plane requests without auto-registration.
	DID string

	// PrivateKeyJWK is the JWK-formatted Ed25519 private key for signing
	// DID-authenticated requests. Optional. Must be set together with DID.
	PrivateKeyJWK string

	// EnableDID enables automatic DID registration during Initialize().
	// The agent registers with the control plane's DID service to obtain
	// a cryptographic identity (Ed25519 keys and DID). DID authentication
	// is then applied to all subsequent control plane requests.
	// If DID and PrivateKeyJWK are already set, registration is skipped.
	// Optional. Default: false.
	EnableDID bool

	// VCEnabled enables Verifiable Credential generation after each execution.
	// Requires DID authentication (either EnableDID or DID/PrivateKeyJWK).
	// When enabled, the agent generates a W3C Verifiable Credential for each
	// reasoner execution and stores it on the control plane for audit trails.
	// Optional. Default: false.
	VCEnabled bool

	// Tags are metadata labels attached to the agent during registration.
	// Used by the control plane for protection rules (e.g., agents tagged
	// "sensitive" require permission for cross-agent calls).
	// Optional. Default: nil.
	Tags []string

	// InternalToken is validated on incoming requests when RequireOriginAuth
	// is true. The control plane sends this token as Authorization: Bearer
	// when forwarding execution requests. If empty, Token is used instead.
	// Optional. Default: "" (falls back to Token).
	InternalToken string

	// RequireOriginAuth when true, validates that incoming execution
	// requests include an Authorization header matching InternalToken
	// (or Token if InternalToken is empty). This ensures only the
	// control plane can invoke reasoners, blocking direct access to the
	// agent's HTTP port. /health and /discover endpoints remain open.
	// Optional. Default: false.
	RequireOriginAuth bool

	// LocalVerification enables decentralized verification of incoming
	// requests using cached policies, revocations, and the admin's public key.
	// When enabled, the agent verifies DID signatures locally without
	// hitting the control plane for every call.
	// Optional. Default: false.
	LocalVerification bool

	// VerificationRefreshInterval controls how often the local verifier
	// refreshes its caches from the control plane.
	// Optional. Default: 5 minutes.
	VerificationRefreshInterval time.Duration

	// HarnessConfig configures the default harness runner for dispatching
	// tasks to external coding agents (opencode, claude-code).
	// Optional. If nil, Harness() calls require per-call provider options.
	HarnessConfig *HarnessConfig
}

// CLIConfig controls CLI behaviour and presentation.
type CLIConfig struct {
	AppName        string
	AppDescription string
	DisableColors  bool

	DefaultOutputFormat string
	HelpPreamble        string
	HelpEpilog          string
	EnvironmentVars     []string
}

// Agent manages registration, lease renewal, and HTTP routing.
type Agent struct {
	cfg        Config
	client     *client.Client
	httpClient *http.Client

	// callSubmitClient and callPollClient are dedicated HTTP clients for the
	// async Agent.Call path. They are separate from httpClient so the submit
	// and poll requests carry their own (larger) per-request timeouts without
	// affecting memory-backend or other client traffic. Resolved once in New()
	// from AGENTFIELD_CALL_SUBMIT_TIMEOUT_SECONDS / AGENTFIELD_CALL_POLL_TIMEOUT_SECONDS.
	callSubmitClient *http.Client
	callPollClient   *http.Client
	// callRetryWindow bounds how long consecutive transient poll/submit
	// failures are tolerated before the call is declared failed with an
	// "unreachable" error. Resolved from AGENTFIELD_CALL_RETRY_WINDOW_SECONDS.
	callRetryWindow time.Duration

	reasoners map[string]*Reasoner
	skills    map[string]*Reasoner
	sessions  map[string]SessionDefinition
	aiClient  *ai.Client // AI/LLM client
	memory    *Memory    // Memory system for state management

	// DID/VC subsystem
	didManager  *did.Manager
	vcGenerator *did.VCGenerator

	// Local verification (decentralized mode)
	localVerifier               *LocalVerifier
	realtimeValidationFunctions map[string]struct{}

	harnessRunner *harness.Runner

	serverMu sync.RWMutex
	server   *http.Server

	stopLease     chan struct{}
	stopLeaseOnce sync.Once
	shutdownDone  chan struct{}
	shutdownOnce  sync.Once
	logger        *log.Logger

	router      http.Handler
	handlerOnce sync.Once

	procLogRing *processLogRing
	procLogOnce sync.Once

	spanEventCh   chan types.WorkflowExecutionEvent
	spanEventOnce sync.Once

	initMu        sync.Mutex
	initialized   bool
	leaseLoopOnce sync.Once

	defaultCLIReasoner string

	// cancelFuncs tracks the context.CancelFunc for every in-flight reasoner
	// invocation, keyed by execution_id. The control plane's cancel
	// dispatcher POSTs to /_internal/executions/:id/cancel and we look up
	// the matching cancel func to short-circuit the reasoner's context.
	// Reasoners are responsible for honoring ctx.Done() — most idiomatic
	// Go code does this through net/http, database/sql, etc.
	cancelMu    sync.Mutex
	cancelFuncs map[string]context.CancelFunc
	// steer holds the mailbox of every execution running the codeaf harness
	// right now, keyed by execution_id (harness_live.go). An execution not in
	// it cannot be steered.
	steer        steerBoxes
	relays       relays
	link         linkState
	executionWG  sync.WaitGroup
	shutdownMu   sync.Mutex
	shuttingDown bool

	// pauseManager tracks pending Agent.Pause() calls, keyed by
	// approval_request_id, and resolves them when the control plane POSTs an
	// approval resolution to /webhooks/approval.
	pauseManager *PauseManager

	startTime time.Time
}

// New constructs an Agent.
func New(cfg Config) (*Agent, error) {
	if cfg.NodeID == "" {
		return nil, errors.New("config.NodeID is required")
	}
	if cfg.Version == "" {
		return nil, errors.New("config.Version is required")
	}
	if cfg.TeamID == "" {
		cfg.TeamID = "default"
	}
	if strings.TrimSpace(cfg.APIKey) == "" {
		cfg.APIKey = strings.TrimSpace(os.Getenv("AGENTFIELD_API_KEY"))
	}
	// A LINK-ONLY NODE HAS NO INBOUND PORT (link.go): it listens on loopback
	// only and registers the link host, so the control plane reaches it down
	// the link it opens and nothing else can reach it at all.
	if LinkOnly() {
		cfg.ListenAddress = "127.0.0.1:0"
		cfg.PublicURL = linkOnlyURL(cfg.NodeID)
	}
	if cfg.ListenAddress == "" {
		cfg.ListenAddress = ":8001"
	}
	if cfg.PublicURL == "" {
		cfg.PublicURL = "http://localhost" + cfg.ListenAddress
	}
	if strings.TrimSpace(cfg.DeploymentType) == "" {
		cfg.DeploymentType = "long_running"
	}
	if cfg.LeaseRefreshInterval <= 0 {
		cfg.LeaseRefreshInterval = 2 * time.Minute
	}
	if cfg.Logger == nil {
		cfg.Logger = log.New(os.Stdout, "[agent] ", log.LstdFlags)
	}
	warnCodeAFConfiguration(cfg)

	if cfg.CallTimeout <= 0 {
		cfg.CallTimeout = 15 * time.Second
	}
	if cfg.ShutdownTimeout <= 0 {
		cfg.ShutdownTimeout = resolveShutdownTimeout(os.Getenv("AGENTFIELD_SHUTDOWN_TIMEOUT"), cfg.Logger)
	}
	httpClient := &http.Client{
		Timeout: cfg.CallTimeout,
	}

	// Dedicated clients + retry window for the async Agent.Call path. See the
	// resolver's doc comment for the env vars and defaults. A slow-but-healthy
	// control plane must not abort an already-accepted submit, so the submit
	// client's timeout is intentionally generous (default 120s), and each poll
	// gets its own (default 60s) rather than inheriting CallTimeout's 15s.
	callSubmitTimeout := resolveCallDurationEnv(envCallSubmitTimeoutSeconds, defaultCallSubmitTimeout)
	callPollTimeout := resolveCallDurationEnv(envCallPollTimeoutSeconds, defaultCallPollTimeout)
	callRetryWindow := resolveCallDurationEnv(envCallRetryWindowSeconds, defaultCallRetryWindow)
	callSubmitClient := &http.Client{Timeout: callSubmitTimeout}
	callPollClient := &http.Client{Timeout: callPollTimeout}

	// Initialize AI client if config provided
	var aiClient *ai.Client
	var err error
	if cfg.AIConfig != nil {
		aiClient, err = ai.NewClient(cfg.AIConfig)
		if err != nil {
			return nil, fmt.Errorf("initialize AI client: %w", err)
		}
	}

	a := &Agent{
		cfg:                         cfg,
		httpClient:                  httpClient,
		callSubmitClient:            callSubmitClient,
		callPollClient:              callPollClient,
		callRetryWindow:             callRetryWindow,
		reasoners:                   make(map[string]*Reasoner),
		skills:                      make(map[string]*Reasoner),
		sessions:                    make(map[string]SessionDefinition),
		aiClient:                    aiClient,
		memory:                      NewMemory(cfg.MemoryBackend),
		stopLease:                   make(chan struct{}),
		shutdownDone:                make(chan struct{}),
		logger:                      cfg.Logger,
		realtimeValidationFunctions: make(map[string]struct{}),
		cancelFuncs:                 make(map[string]context.CancelFunc),
		pauseManager:                NewPauseManager(),
		startTime:                   time.Now(),
	}

	// Initialize local verifier if enabled
	if cfg.LocalVerification && cfg.AgentFieldURL != "" {
		refreshInterval := cfg.VerificationRefreshInterval
		if refreshInterval <= 0 {
			refreshInterval = 5 * time.Minute
		}
		// NewLocalVerifier sends its third argument as X-API-Key. Prefer the
		// dedicated APIKey, falling back to Token so existing callers that
		// used it as the key keep working.
		verifierKey := strings.TrimSpace(cfg.APIKey)
		if verifierKey == "" {
			verifierKey = cfg.Token
		}
		a.localVerifier = NewLocalVerifier(cfg.AgentFieldURL, refreshInterval, verifierKey)
		cfg.Logger.Printf("Local verification enabled (refresh every %s)", refreshInterval)
	}

	if strings.TrimSpace(cfg.AgentFieldURL) != "" {
		opts := []client.Option{client.WithInstanceID(processInstanceID), client.WithHTTPClient(httpClient), client.WithBearerToken(cfg.Token)}
		if apiKey := strings.TrimSpace(cfg.APIKey); apiKey != "" {
			opts = append(opts, client.WithAPIKey(apiKey))
		}
		if cfg.DID != "" && cfg.PrivateKeyJWK != "" {
			opts = append(opts, client.WithDIDAuth(cfg.DID, cfg.PrivateKeyJWK))
		}
		c, err := client.New(cfg.AgentFieldURL, opts...)
		if err != nil {
			return nil, err
		}
		a.client = c
	}

	return a, nil
}

func contextWithExecution(ctx context.Context, exec ExecutionContext) context.Context {
	return context.WithValue(ctx, executionContextKey{}, exec)
}

func executionContextFrom(ctx context.Context) ExecutionContext {
	if ctx == nil {
		return ExecutionContext{}
	}
	if val, ok := ctx.Value(executionContextKey{}).(ExecutionContext); ok {
		return val
	}
	return ExecutionContext{}
}

// ChildContext creates a new execution context for a nested local call.
func (ec ExecutionContext) ChildContext(agentNodeID, reasonerName string) ExecutionContext {
	runID := ec.RunID
	if runID == "" {
		runID = ec.WorkflowID
	}
	if runID == "" {
		runID = generateRunID()
	}

	workflowID := ec.WorkflowID
	if workflowID == "" {
		workflowID = runID
	}
	rootWorkflowID := ec.RootWorkflowID
	if rootWorkflowID == "" {
		rootWorkflowID = workflowID
	}

	return ExecutionContext{
		RunID:             runID,
		ExecutionID:       generateExecutionID(),
		ParentExecutionID: ec.ExecutionID,
		SessionID:         ec.SessionID,
		ActorID:           ec.ActorID,
		WorkflowID:        workflowID,
		ParentWorkflowID:  workflowID,
		RootWorkflowID:    rootWorkflowID,
		Depth:             ec.Depth + 1,
		AgentNodeID:       agentNodeID,
		ReasonerName:      reasonerName,
		StartedAt:         time.Now(),
		RunWatched:        ec.RunWatched,
		CallerDID:         ec.CallerDID,
		TargetDID:         ec.TargetDID,
		AgentNodeDID:      ec.AgentNodeDID,
	}
}

func generateRunID() string {
	return fmt.Sprintf("run_%d_%06d", time.Now().UnixNano(), rand.Intn(1_000_000))
}

func generateExecutionID() string {
	return fmt.Sprintf("exec_%d_%06d", time.Now().UnixNano(), rand.Intn(1_000_000))
}

func cloneInputMap(input map[string]any) map[string]any {
	if input == nil {
		return nil
	}
	copied := make(map[string]any, len(input))
	for k, v := range input {
		copied[k] = v
	}
	return copied
}

func stringFromMap(m map[string]any, keys ...string) string {
	for _, key := range keys {
		if val, ok := m[key]; ok {
			if str, ok := val.(string); ok && strings.TrimSpace(str) != "" {
				return strings.TrimSpace(str)
			}
		}
	}
	return ""
}

func rawToMap(raw json.RawMessage) map[string]any {
	if len(raw) == 0 {
		return map[string]any{}
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		return map[string]any{}
	}
	return out
}

// Handler exposes the agent as an http.Handler for serverless or custom hosting scenarios.
func (a *Agent) Handler() http.Handler {
	return a.handler()
}

// ServeHTTP implements http.Handler directly.
func (a *Agent) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	a.Handler().ServeHTTP(w, r)
}

// Execute runs a specific reasoner by name.
func (a *Agent) Execute(ctx context.Context, reasonerName string, input map[string]any) (any, error) {
	reasoner, ok := a.reasoners[reasonerName]
	if !ok {
		reasoner, ok = a.skills[reasonerName]
	}
	if !ok {
		return nil, fmt.Errorf("unknown reasoner or skill %q", reasonerName)
	}
	if input == nil {
		input = make(map[string]any)
	}
	// Trigger dispatch: honour the envelope shape here too so a caller that
	// forwards a raw dispatcher payload through Execute() gets the same
	// unwrap + Transform + context injection as the HTTP paths.
	ctx, input = applyTriggerDispatch(ctx, reasoner, input)
	a.logExecutionInfo(ctx, "reasoner.invoke.start", "starting local reasoner execution", map[string]any{
		"reasoner_id": reasonerName,
		"mode":        "direct",
	})
	start := time.Now()
	result, err := reasoner.Handler(ctx, input)
	durationMS := time.Since(start).Milliseconds()
	if err != nil {
		a.logExecutionError(ctx, "reasoner.invoke.failed", "reasoner execution failed", map[string]any{
			"reasoner_id": reasonerName,
			"mode":        "direct",
			"duration_ms": durationMS,
			"error":       err.Error(),
		})
		return nil, err
	}
	a.logExecutionInfo(ctx, "reasoner.invoke.complete", "reasoner execution completed", map[string]any{
		"reasoner_id": reasonerName,
		"mode":        "direct",
		"duration_ms": durationMS,
	})
	return result, nil
}

// HandleServerlessEvent allows custom serverless entrypoints to normalize arbitrary
// platform events (Lambda, Vercel, Supabase, etc.) before delegating to the agent.
// The adapter can rewrite the incoming event into the generic payload that
// handleExecute expects: keys like path, target/reasoner, input, execution_context.
func (a *Agent) HandleServerlessEvent(ctx context.Context, event map[string]any, adapter func(map[string]any) map[string]any) (map[string]any, int, error) {
	if adapter != nil {
		event = adapter(event)
	}

	path := stringFromMap(event, "path", "rawPath")
	reasoner := stringFromMap(event, "reasoner", "target", "skill")
	if reasoner == "" && path != "" {
		cleaned := strings.Trim(path, "/")
		parts := strings.Split(cleaned, "/")
		if len(parts) >= 2 && (parts[0] == "execute" || parts[0] == "reasoners" || parts[0] == "skills") {
			reasoner = parts[1]
		} else if len(parts) == 1 {
			reasoner = parts[0]
		}
	}
	if reasoner == "" {
		return map[string]any{"error": "missing target or reasoner"}, http.StatusBadRequest, nil
	}

	input := extractInputFromServerless(event)
	execCtx := a.buildExecutionContextFromServerless(&http.Request{Header: http.Header{}}, event, reasoner)
	ctx = contextWithExecution(ctx, execCtx)

	handler, ok := a.reasoners[reasoner]
	if !ok {
		handler, ok = a.skills[reasoner]
	}
	if !ok {
		return map[string]any{"error": "reasoner not found"}, http.StatusNotFound, nil
	}

	// Trigger dispatch: serverless deployments receive the dispatcher envelope
	// directly in the platform event, so unwrap here as well.
	ctx, input = applyTriggerDispatch(ctx, handler, input)

	a.logExecutionInfo(ctx, "reasoner.invoke.start", "starting serverless reasoner execution", map[string]any{
		"reasoner_id": reasoner,
		"mode":        "serverless",
	})
	start := time.Now()
	result, err := handler.Handler(ctx, input)
	durationMS := time.Since(start).Milliseconds()
	if err != nil {
		a.logExecutionError(ctx, "reasoner.invoke.failed", "reasoner execution failed", map[string]any{
			"reasoner_id": reasoner,
			"mode":        "serverless",
			"duration_ms": durationMS,
			"error":       err.Error(),
		})
		return map[string]any{"error": err.Error()}, http.StatusInternalServerError, nil
	}

	a.logExecutionInfo(ctx, "reasoner.invoke.complete", "reasoner execution completed", map[string]any{
		"reasoner_id": reasoner,
		"mode":        "serverless",
		"duration_ms": durationMS,
	})

	// Normalize to map for consistent JSON responses.
	if payload, ok := result.(map[string]any); ok {
		return payload, http.StatusOK, nil
	}
	return map[string]any{"result": result}, http.StatusOK, nil
}

func (a *Agent) handler() http.Handler {
	a.handlerOnce.Do(func() {
		mux := http.NewServeMux()
		mux.HandleFunc("/health", a.healthHandler)
		mux.HandleFunc("/status", a.statusHandler)
		mux.HandleFunc("/discover", a.handleDiscover)
		mux.HandleFunc("/agentfield/v1/logs", a.handleAgentfieldLogs)
		mux.HandleFunc("/execute", a.handleExecute)
		mux.HandleFunc("/execute/", a.handleExecute)
		mux.HandleFunc("/reasoners/", a.handleReasoner)
		mux.HandleFunc("/skills/", a.handleSkill)
		mux.HandleFunc("/_internal/executions/", a.handleInternalExecution)
		mux.HandleFunc("/webhooks/approval", a.handleApprovalWebhook)
		mux.HandleFunc("/shutdown", a.handleShutdown)

		var handler http.Handler = mux

		// Apply local verification middleware if enabled
		if a.localVerifier != nil {
			handler = a.localVerificationMiddleware(handler)
		}

		originToken := a.cfg.InternalToken
		if originToken == "" {
			originToken = a.cfg.Token
		}
		if a.cfg.RequireOriginAuth && originToken != "" {
			a.router = a.originAuthMiddleware(handler, originToken)
		} else {
			a.router = handler
		}
	})
	return a.router
}

// originAuthMiddleware validates that incoming requests to execute/reasoner
// endpoints include an Authorization header matching the expected token.
// Health and discovery endpoints are exempt.
func (a *Agent) originAuthMiddleware(next http.Handler, token string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Path
		if path == "/health" || path == "/status" || path == "/discover" || path == "/agentfield/v1/logs" {
			next.ServeHTTP(w, r)
			return
		}
		// /webhooks/approval is a control-plane→worker approval-resolution
		// callback delivered unauthenticated (see notifyApprovalCallback in the
		// control plane), analogous to the cancel notification. It only
		// resolves a pause the agent itself initiated, so treat it as an open
		// infrastructure route rather than a caller-initiated invocation.
		if path == "/webhooks/approval" {
			next.ServeHTTP(w, r)
			return
		}

		expected := "Bearer " + token
		if r.Header.Get("Authorization") != expected {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			w.Write([]byte(`{"error":"unauthorized","message":"valid Authorization header required"}`))
			return
		}

		next.ServeHTTP(w, r)
	})
}

// localVerificationMiddleware verifies incoming DID signatures locally
// using cached admin public key and checks revocation lists.
func (a *Agent) localVerificationMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Path

		// Only verify execution endpoints
		if path == "/health" || path == "/status" || path == "/discover" || path == "/agentfield/v1/logs" {
			next.ServeHTTP(w, r)
			return
		}
		// /_internal/executions/.../cancel is a control-plane→worker
		// notification, not a DID-signed user-initiated call. Bearer-token
		// origin auth still applies via originAuthMiddleware.
		if strings.HasPrefix(path, "/_internal/") {
			next.ServeHTTP(w, r)
			return
		}
		// /webhooks/approval is a control-plane→worker approval-resolution
		// callback, delivered unauthenticated by the control plane. It carries
		// no DID signature; skip local verification (same rationale as the
		// cancel notification above).
		if path == "/webhooks/approval" {
			next.ServeHTTP(w, r)
			return
		}

		// Extract function name to check realtime validation requirement
		funcName := ""
		if strings.HasPrefix(path, "/execute/") {
			funcName = strings.TrimPrefix(path, "/execute/")
		} else if strings.HasPrefix(path, "/reasoners/") {
			funcName = strings.TrimPrefix(path, "/reasoners/")
		} else if strings.HasPrefix(path, "/skills/") {
			funcName = strings.TrimPrefix(path, "/skills/")
		}
		funcName = strings.TrimSuffix(funcName, "/")

		// Skip local verification for realtime-validated functions
		if _, skip := a.realtimeValidationFunctions[funcName]; skip {
			next.ServeHTTP(w, r)
			return
		}

		// Refresh cache if stale — block until refresh completes so that
		// registration and revocation checks use up-to-date data.
		if a.localVerifier.NeedsRefresh() {
			if err := a.localVerifier.Refresh(); err != nil {
				a.logger.Printf("warn: local verification cache refresh failed: %v", err)
			}
		}

		// Allow trusted control-plane requests to bypass DID verification.
		// The control plane sends Authorization: Bearer <internal_token> when
		// forwarding execution requests on behalf of callers.
		internalToken := a.cfg.InternalToken
		if internalToken == "" {
			internalToken = a.cfg.Token
		}
		if internalToken != "" {
			if r.Header.Get("Authorization") == "Bearer "+internalToken {
				next.ServeHTTP(w, r)
				return
			}
		}

		// Extract DID auth headers
		callerDID := r.Header.Get("X-Caller-DID")
		signature := r.Header.Get("X-DID-Signature")
		timestamp := r.Header.Get("X-DID-Timestamp")
		nonce := r.Header.Get("X-DID-Nonce")

		// Require DID authentication — fail closed when no caller DID provided.
		if callerDID == "" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			json.NewEncoder(w).Encode(map[string]string{
				"error":   "did_auth_required",
				"message": "DID authentication required",
			})
			return
		}

		// Require signature when caller DID is present.
		if signature == "" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			json.NewEncoder(w).Encode(map[string]string{
				"error":   "signature_required",
				"message": "DID signature required",
			})
			return
		}

		// Check revocation
		if a.localVerifier.CheckRevocation(callerDID) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusForbidden)
			json.NewEncoder(w).Encode(map[string]string{
				"error":   "did_revoked",
				"message": "Caller DID " + callerDID + " has been revoked",
			})
			return
		}

		// Check registration — reject DIDs not registered with the control plane
		if !a.localVerifier.CheckRegistration(callerDID) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusForbidden)
			json.NewEncoder(w).Encode(map[string]string{
				"error":   "did_not_registered",
				"message": "Caller DID " + callerDID + " is not registered with the control plane",
			})
			return
		}

		// Verify signature — need to read and buffer the body
		body, err := io.ReadAll(r.Body)
		if err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":"body_read_error","message":"Failed to read request body"}`))
			return
		}
		// Restore body for downstream handlers
		r.Body = io.NopCloser(bytes.NewReader(body))

		if !a.localVerifier.VerifySignature(callerDID, signature, timestamp, body, nonce) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			w.Write([]byte(`{"error":"signature_invalid","message":"DID signature verification failed"}`))
			return
		}

		// Evaluate access policies after successful signature verification.
		if !a.localVerifier.EvaluatePolicy(nil, a.cfg.Tags, funcName, nil) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusForbidden)
			json.NewEncoder(w).Encode(map[string]string{
				"error":   "policy_denied",
				"message": "Access denied by policy",
			})
			return
		}

		next.ServeHTTP(w, r)
	})
}

func (a *Agent) healthHandler(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"status": "ok"})
}

// statusHandler answers the control plane's HTTP health-monitor poll
// (GET {base_url}/status), which requires a JSON body with status:"running".
func (a *Agent) statusHandler(w http.ResponseWriter, r *http.Request) {
	phase := "ready"
	if a.isShuttingDown() {
		phase = "draining"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":         "running",
		"instance_id":    processInstanceID,
		"phase":          phase,
		"node_id":        a.cfg.NodeID,
		"version":        a.cfg.Version,
		"uptime_seconds": int(time.Since(a.startTime).Seconds()),
	})
}

func (a *Agent) handleDiscover(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	writeJSON(w, http.StatusOK, a.discoveryPayload())
}

func (a *Agent) discoveryPayload() map[string]any {
	reasoners := make([]map[string]any, 0, len(a.reasoners))
	for _, reasoner := range a.reasoners {
		reasoners = append(reasoners, map[string]any{
			"id":            reasoner.Name,
			"input_schema":  rawToMap(reasoner.InputSchema),
			"output_schema": rawToMap(reasoner.OutputSchema),
			"tags":          []string{},
		})
	}
	skills := make([]map[string]any, 0, len(a.skills))
	for _, skill := range a.skills {
		skills = append(skills, map[string]any{
			"id":           skill.Name,
			"input_schema": rawToMap(skill.InputSchema),
			"tags":         skill.Tags,
		})
	}

	deployment := strings.TrimSpace(a.cfg.DeploymentType)
	if deployment == "" {
		deployment = "long_running"
	}

	return map[string]any{
		"node_id":         a.cfg.NodeID,
		"version":         a.cfg.Version,
		"deployment_type": deployment,
		"auth_required":   a.cfg.RequireOriginAuth || a.cfg.LocalVerification,
		"reasoners":       reasoners,
		"skills":          skills,
		"sessions":        a.SessionDefinitions(),
	}
}

func (a *Agent) handleExecute(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if a.rejectDispatchDuringShutdown(w, r) {
		return
	}
	defer a.executionWG.Done()

	targetName := strings.TrimPrefix(r.URL.Path, "/execute")
	targetName = strings.TrimPrefix(targetName, "/")

	var payload map[string]any
	if r.Body != nil {
		defer r.Body.Close()
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil && !errors.Is(err, io.EOF) {
			http.Error(w, fmt.Sprintf("invalid JSON: %v", err), http.StatusBadRequest)
			return
		}
	}
	if payload == nil {
		payload = make(map[string]any)
	}

	reasonerName := strings.TrimSpace(targetName)
	if reasonerName == "" {
		reasonerName = stringFromMap(payload, "reasoner", "target", "skill")
	}

	if reasonerName == "" {
		http.Error(w, "missing target or reasoner", http.StatusBadRequest)
		return
	}

	reasoner, ok := a.reasoners[reasonerName]
	if !ok {
		reasoner, ok = a.skills[reasonerName]
	}
	if !ok {
		http.NotFound(w, r)
		return
	}

	input := extractInputFromServerless(payload)
	execCtx := a.buildExecutionContextFromServerless(r, payload, reasonerName)
	a.fillDIDContext(&execCtx)
	cancellableCtx, releaseCancel := a.registerCancellableExecution(r.Context(), execCtx.ExecutionID)
	defer releaseCancel()
	ctx := contextWithExecution(cancellableCtx, execCtx)
	// Fresh per-execution cost tracker: LLM/harness usage recorded during the
	// reasoner is isolated to this request (concurrent requests each get
	// their own tracker) and attached to the 200 body afterward.
	tracker := NewCostTracker()
	ctx = contextWithCostTracker(ctx, tracker)

	// Trigger dispatch: the /execute route can also carry the dispatcher
	// envelope, so unwrap + Transform + inject here as well.
	ctx, input = applyTriggerDispatch(ctx, reasoner, input)

	start := time.Now()
	a.logExecutionInfo(ctx, "reasoner.invoke.start", "starting reasoner execution", map[string]any{
		"reasoner_id": reasonerName,
		"mode":        "http",
	})
	result, err := reasoner.Handler(ctx, input)
	durationMS := time.Since(start).Milliseconds()

	if err != nil {
		a.logger.Printf("reasoner %s failed: %v", reasonerName, err)
		a.logExecutionError(ctx, "reasoner.invoke.failed", "reasoner execution failed", map[string]any{
			"reasoner_id": reasonerName,
			"mode":        "http",
			"duration_ms": durationMS,
			"error":       err.Error(),
		})
		a.maybeGenerateVC(execCtx, input, nil, "failed", err.Error(), durationMS, reasoner)
		// Propagate structured error details (e.g. from a failed inner Call)
		// so the control plane can expose them to the original caller.
		var execErr *ExecuteError
		if errors.As(err, &execErr) {
			response := map[string]any{"error": execErr.Message}
			if execErr.ErrorDetails != nil {
				response["error_details"] = execErr.ErrorDetails
			}
			// Propagate the upstream HTTP status code (e.g. 403 from permission
			// middleware) so the control plane can forward it to the original caller.
			statusCode := execErr.StatusCode
			if statusCode < 400 {
				statusCode = http.StatusInternalServerError
			}
			writeJSON(w, statusCode, response)
			return
		}
		// A reasoner that ran but failed can return &ReasonerFailed{Result: ...}
		// to preserve its structured outcome; carry it onto the error response
		// (mirroring the async status payload) so the result is not lost.
		var rf *ReasonerFailed
		if errors.As(err, &rf) {
			response := map[string]any{"error": rf.Message}
			if rf.Result != nil {
				response["result"] = rf.Result
			}
			if rf.ErrorDetails != nil {
				response["error_details"] = rf.ErrorDetails
			}
			writeJSON(w, http.StatusInternalServerError, response)
			return
		}
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
		return
	}

	a.maybeGenerateVC(execCtx, input, result, "succeeded", "", durationMS, reasoner)
	a.logExecutionInfo(ctx, "reasoner.invoke.complete", "reasoner execution completed", map[string]any{
		"reasoner_id": reasonerName,
		"mode":        "http",
		"duration_ms": durationMS,
	})
	writeJSON(w, http.StatusOK, wrapSyncResultWithUsage(result, tracker))
}

func extractInputFromServerless(payload map[string]any) map[string]any {
	if payload == nil {
		return map[string]any{}
	}

	if raw, ok := payload["input"]; ok {
		if m, ok := raw.(map[string]any); ok {
			return m
		}
		return map[string]any{"value": raw}
	}

	filtered := make(map[string]any)
	for k, v := range payload {
		switch strings.ToLower(k) {
		case "target", "reasoner", "skill", "type", "target_type", "path", "execution_context", "executioncontext", "context":
			continue
		default:
			filtered[k] = v
		}
	}
	return filtered
}

func (a *Agent) buildExecutionContextFromServerless(r *http.Request, payload map[string]any, reasonerName string) ExecutionContext {
	execCtx := ExecutionContext{
		RunID:             strings.TrimSpace(r.Header.Get("X-Run-ID")),
		ExecutionID:       strings.TrimSpace(r.Header.Get("X-Execution-ID")),
		ParentExecutionID: strings.TrimSpace(r.Header.Get("X-Parent-Execution-ID")),
		SessionID:         strings.TrimSpace(r.Header.Get("X-Session-ID")),
		ActorID:           strings.TrimSpace(r.Header.Get("X-Actor-ID")),
		WorkflowID:        strings.TrimSpace(r.Header.Get("X-Workflow-ID")),
		AgentNodeID:       a.cfg.NodeID,
		ReasonerName:      reasonerName,
		StartedAt:         time.Now(),
		RunWatched:        strings.TrimSpace(r.Header.Get(RunWatchedHeader)) == "1",
		CallerDID:         strings.TrimSpace(r.Header.Get("X-Caller-DID")),
		TargetDID:         strings.TrimSpace(r.Header.Get("X-Target-DID")),
		AgentNodeDID:      strings.TrimSpace(r.Header.Get("X-Agent-Node-DID")),
	}

	if ctxMap, ok := payload["execution_context"].(map[string]any); ok {
		if execCtx.ExecutionID == "" {
			execCtx.ExecutionID = stringFromMap(ctxMap, "execution_id", "executionId")
		}
		if execCtx.RunID == "" {
			execCtx.RunID = stringFromMap(ctxMap, "run_id", "runId")
		}
		if execCtx.WorkflowID == "" {
			execCtx.WorkflowID = stringFromMap(ctxMap, "workflow_id", "workflowId")
		}
		if execCtx.ParentExecutionID == "" {
			execCtx.ParentExecutionID = stringFromMap(ctxMap, "parent_execution_id", "parentExecutionId")
		}
		if execCtx.SessionID == "" {
			execCtx.SessionID = stringFromMap(ctxMap, "session_id", "sessionId")
		}
		if execCtx.ActorID == "" {
			execCtx.ActorID = stringFromMap(ctxMap, "actor_id", "actorId")
		}
	}

	if execCtx.RunID == "" {
		execCtx.RunID = generateRunID()
	}
	if execCtx.ExecutionID == "" {
		execCtx.ExecutionID = generateExecutionID()
	}
	if execCtx.WorkflowID == "" {
		execCtx.WorkflowID = execCtx.RunID
	}
	if execCtx.RootWorkflowID == "" {
		execCtx.RootWorkflowID = execCtx.WorkflowID
	}
	if execCtx.ParentWorkflowID == "" && execCtx.ParentExecutionID != "" {
		execCtx.ParentWorkflowID = execCtx.RootWorkflowID
	}

	return execCtx
}

func (a *Agent) handleReasoner(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if a.rejectDispatchDuringShutdown(w, r) {
		return
	}
	defer a.executionWG.Done()

	name := strings.TrimPrefix(r.URL.Path, "/reasoners/")
	if name == "" {
		http.NotFound(w, r)
		return
	}

	reasoner, ok := a.reasoners[name]
	if !ok {
		http.NotFound(w, r)
		return
	}

	defer r.Body.Close()
	var input map[string]any
	if err := json.NewDecoder(r.Body).Decode(&input); err != nil {
		http.Error(w, fmt.Sprintf("invalid JSON: %v", err), http.StatusBadRequest)
		return
	}

	execCtx := ExecutionContext{
		RunID:             r.Header.Get("X-Run-ID"),
		ExecutionID:       r.Header.Get("X-Execution-ID"),
		ParentExecutionID: r.Header.Get("X-Parent-Execution-ID"),
		SessionID:         r.Header.Get("X-Session-ID"),
		ActorID:           r.Header.Get("X-Actor-ID"),
		WorkflowID:        r.Header.Get("X-Workflow-ID"),
		AgentNodeID:       a.cfg.NodeID,
		ReasonerName:      name,
		StartedAt:         time.Now(),
		RunWatched:        strings.TrimSpace(r.Header.Get(RunWatchedHeader)) == "1",
		CallerDID:         r.Header.Get("X-Caller-DID"),
		TargetDID:         r.Header.Get("X-Target-DID"),
		AgentNodeDID:      r.Header.Get("X-Agent-Node-DID"),
	}
	if execCtx.WorkflowID == "" {
		execCtx.WorkflowID = execCtx.RunID
	}
	if execCtx.RootWorkflowID == "" {
		execCtx.RootWorkflowID = execCtx.WorkflowID
	}
	a.fillDIDContext(&execCtx)

	// In serverless mode we want a synchronous execution so the control plane can return
	// the result immediately; skip the async path even if an execution ID is present.
	if a.cfg.DeploymentType != "serverless" && execCtx.ExecutionID != "" && strings.TrimSpace(a.cfg.AgentFieldURL) != "" {
		a.shutdownMu.Lock()
		if a.shuttingDown && !a.assignedDescendant(r) {
			a.shutdownMu.Unlock()
			http.Error(w, "agent is shutting down", http.StatusServiceUnavailable)
			return
		}
		a.executionWG.Add(1)
		a.shutdownMu.Unlock()
		// Async dispatch — handleReasoner returns 202 immediately, the
		// goroutine owns the lifetime. executeReasonerAsync registers its
		// own cancellation hook against execution_id, so the cancel
		// dispatcher can still reach this run.
		ctx := contextWithExecution(r.Context(), execCtx)
		a.logExecutionInfo(ctx, "reasoner.invoke.accepted", "accepted asynchronous execution request", map[string]any{
			"reasoner_id": name,
			"mode":        "async",
		})
		go func() {
			defer a.executionWG.Done()
			a.executeReasonerAsync(reasoner, cloneInputMap(input), execCtx)
		}()
		writeJSON(w, http.StatusAccepted, map[string]any{
			"status":        "processing",
			"execution_id":  execCtx.ExecutionID,
			"run_id":        execCtx.RunID,
			"reasoner_name": name,
		})
		return
	}

	// Sync path — wrap r.Context() with a cancel hook keyed on
	// execution_id so the control-plane cancel-dispatcher (POST
	// /_internal/executions/:id/cancel) can short-circuit reasoner code
	// that honors ctx.Done().
	cancellableCtx, releaseCancel := a.registerCancellableExecution(r.Context(), execCtx.ExecutionID)
	defer releaseCancel()

	ctx := contextWithExecution(cancellableCtx, execCtx)
	// Fresh per-execution cost tracker for the sync path; usage recorded by
	// the reasoner is attached to the 200 body below.
	tracker := NewCostTracker()
	ctx = contextWithCostTracker(ctx, tracker)

	// Trigger dispatch: unwrap the {event, _meta} envelope when present,
	// apply the binding's Transform, and attach *triggers.Context to ctx so
	// the handler can read it via triggers.FromContext(ctx). Direct calls
	// pass through unchanged.
	ctx, input = applyTriggerDispatch(ctx, reasoner, input)

	start := time.Now()
	a.logExecutionInfo(ctx, "reasoner.invoke.start", "starting reasoner execution", map[string]any{
		"reasoner_id": name,
		"mode":        "http",
	})
	result, err := reasoner.Handler(ctx, input)
	durationMS := time.Since(start).Milliseconds()

	if err != nil {
		a.logger.Printf("reasoner %s failed: %v", name, err)
		a.logExecutionError(ctx, "reasoner.invoke.failed", "reasoner execution failed", map[string]any{
			"reasoner_id": name,
			"mode":        "http",
			"duration_ms": durationMS,
			"error":       err.Error(),
		})
		a.maybeGenerateVC(execCtx, input, nil, "failed", err.Error(), durationMS, reasoner)
		// Preserve structured downstream errors (e.g. policy denies from inner
		// agent calls) so local endpoint callers receive the correct status code.
		var execErr *ExecuteError
		if errors.As(err, &execErr) {
			response := map[string]any{"error": execErr.Message}
			if execErr.ErrorDetails != nil {
				response["error_details"] = execErr.ErrorDetails
			}
			statusCode := execErr.StatusCode
			if statusCode < 400 {
				statusCode = http.StatusInternalServerError
			}
			writeJSON(w, statusCode, response)
			return
		}
		// Preserve a ReasonerFailed's structured result/details on the sync
		// error response, mirroring the async failed-status payload.
		var rf *ReasonerFailed
		if errors.As(err, &rf) {
			response := map[string]any{"error": rf.Message}
			if rf.Result != nil {
				response["result"] = rf.Result
			}
			if rf.ErrorDetails != nil {
				response["error_details"] = rf.ErrorDetails
			}
			writeJSON(w, http.StatusInternalServerError, response)
			return
		}

		writeJSON(w, http.StatusInternalServerError, map[string]any{
			"error": err.Error(),
		})
		return
	}

	a.maybeGenerateVC(execCtx, input, result, "succeeded", "", durationMS, reasoner)
	a.logExecutionInfo(ctx, "reasoner.invoke.complete", "reasoner execution completed", map[string]any{
		"reasoner_id": name,
		"mode":        "http",
		"duration_ms": durationMS,
	})
	writeJSON(w, http.StatusOK, wrapSyncResultWithUsage(result, tracker))
}

func (a *Agent) handleSkill(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if a.rejectDispatchDuringShutdown(w, r) {
		return
	}
	defer a.executionWG.Done()

	name := strings.TrimPrefix(r.URL.Path, "/skills/")
	if name == "" {
		http.NotFound(w, r)
		return
	}

	skill, ok := a.skills[name]
	if !ok {
		http.NotFound(w, r)
		return
	}

	defer r.Body.Close()
	var input map[string]any
	if err := json.NewDecoder(r.Body).Decode(&input); err != nil {
		http.Error(w, fmt.Sprintf("invalid JSON: %v", err), http.StatusBadRequest)
		return
	}
	if input == nil {
		input = map[string]any{}
	}

	execCtx := a.buildExecutionContextFromServerless(r, map[string]any{"input": input}, name)
	a.fillDIDContext(&execCtx)
	ctx := contextWithExecution(r.Context(), execCtx)
	// Fresh per-execution cost tracker so concurrent skill invocations are
	// isolated; usage is attached to the 200 body below.
	tracker := NewCostTracker()
	ctx = contextWithCostTracker(ctx, tracker)
	result, err := skill.Handler(ctx, input)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	writeJSON(w, http.StatusOK, wrapSyncResultWithUsage(result, tracker))
}

func (a *Agent) rejectDispatchDuringShutdown(w http.ResponseWriter, r *http.Request) bool {
	a.shutdownMu.Lock()
	defer a.shutdownMu.Unlock()
	if !a.shuttingDown || a.assignedDescendant(r) {
		a.executionWG.Add(1)
		return false
	}
	http.Error(w, "agent is shutting down", http.StatusServiceUnavailable)
	return true
}

func (a *Agent) executeReasonerAsync(reasoner *Reasoner, input map[string]any, execCtx ExecutionContext) {
	// Register a cancel hook keyed on execution_id so a control-plane
	// cancel reaches the still-running reasoner. release fires both on
	// natural completion (deferred) and on cancel (via ctx.Done()).
	cancellableCtx, release := a.registerCancellableExecution(context.Background(), execCtx.ExecutionID)
	defer release()
	ctx := contextWithExecution(cancellableCtx, execCtx)
	// Fresh per-execution cost tracker: LLM/harness usage recorded while the
	// reasoner runs is read back below and attached to the terminal status
	// callback. Concurrent executions each get their own tracker.
	tracker := NewCostTracker()
	ctx = contextWithCostTracker(ctx, tracker)

	// Trigger dispatch: same unwrap + Transform + context injection as the
	// sync path, so both paths deliver identical semantics to the handler.
	ctx, input = applyTriggerDispatch(ctx, reasoner, input)

	start := time.Now()
	a.logExecutionInfo(ctx, "reasoner.invoke.start", "starting asynchronous reasoner execution", map[string]any{
		"reasoner_id": reasoner.Name,
		"mode":        "async",
	})

	defer func() {
		if rec := recover(); rec != nil {
			errMsg := fmt.Sprintf("panic: %v", rec)
			durationMS := time.Since(start).Milliseconds()
			payload := map[string]any{
				"status":        "failed",
				"error":         errMsg,
				"execution_id":  execCtx.ExecutionID,
				"run_id":        execCtx.RunID,
				"completed_at":  time.Now().UTC().Format(time.RFC3339),
				"duration_ms":   durationMS,
				"reasoner_name": reasoner.Name,
			}
			a.logExecutionError(ctx, "reasoner.invoke.failed", "reasoner execution panicked", map[string]any{
				"reasoner_id": reasoner.Name,
				"mode":        "async",
				"duration_ms": durationMS,
				"error":       errMsg,
			})
			a.maybeGenerateVC(execCtx, input, nil, "failed", errMsg, durationMS, reasoner)
			attachUsageToPayload(payload, tracker)
			if err := a.sendExecutionStatus(execCtx.ExecutionID, payload); err != nil {
				a.logger.Printf("failed to send panic status: %v", err)
				a.logExecutionWarn(ctx, "execution.status.failed", "failed to send panic status update", map[string]any{
					"reasoner_id": reasoner.Name,
					"error":       err.Error(),
				})
			}
		}
	}()

	result, err := reasoner.Handler(ctx, input)
	durationMS := time.Since(start).Milliseconds()
	payload := map[string]any{
		"execution_id":  execCtx.ExecutionID,
		"run_id":        execCtx.RunID,
		"completed_at":  time.Now().UTC().Format(time.RFC3339),
		"duration_ms":   durationMS,
		"reasoner_name": reasoner.Name,
	}

	if err != nil {
		status := "failed"
		errorMessage := err.Error()
		if errors.Is(err, context.Canceled) && errors.Is(ctx.Err(), context.Canceled) && a.isShuttingDown() {
			status = "cancelled"
			errorMessage = "cancelled during graceful shutdown"
		}
		payload["status"] = status
		payload["error"] = errorMessage
		// A reasoner that ran, determined its own work failed, and wants its
		// structured outcome preserved returns &ReasonerFailed{Result: ...}.
		// Carry that result/details onto the failed-status payload so the single
		// (5x-retried) status post records status=failed WITHOUT discarding the
		// rich result — the control plane stores the result regardless of
		// terminal status. Byte-parity with the Python async handler.
		var rf *ReasonerFailed
		if errors.As(err, &rf) {
			if rf.Result != nil {
				payload["result"] = rf.Result
			}
			if rf.ErrorDetails != nil {
				payload["error_details"] = rf.ErrorDetails
			}
		}
		a.logExecutionError(ctx, "reasoner.invoke.failed", "reasoner execution failed", map[string]any{
			"reasoner_id": reasoner.Name,
			"mode":        "async",
			"duration_ms": durationMS,
			"error":       err.Error(),
		})
		a.maybeGenerateVC(execCtx, input, nil, status, errorMessage, durationMS, reasoner)
	} else {
		payload["status"] = "succeeded"
		payload["result"] = result
		a.logExecutionInfo(ctx, "reasoner.invoke.complete", "reasoner execution completed", map[string]any{
			"reasoner_id": reasoner.Name,
			"mode":        "async",
			"duration_ms": durationMS,
		})
		a.maybeGenerateVC(execCtx, input, result, "succeeded", "", durationMS, reasoner)
	}

	// Attach the execution's usage rollup to the terminal status payload —
	// success AND failure both carry it (usage was spent either way). The key
	// is omitted entirely when nothing was recorded, per the usage contract.
	attachUsageToPayload(payload, tracker)

	if err := a.sendExecutionStatus(execCtx.ExecutionID, payload); err != nil {
		a.logger.Printf("async status update failed: %v", err)
		a.logExecutionWarn(ctx, "execution.status.failed", "failed to send execution status update", map[string]any{
			"reasoner_id": reasoner.Name,
			"error":       err.Error(),
		})
	}
}

// applyControlPlaneAuth sets the auth headers a control plane accepts on a
// request this package builds by hand.
//
// Everything that goes through the shared client (sdk/go/client) already gets
// these — see client.do. A handful of paths construct their own *http.Request
// and have to mirror it, or a control plane running with an API key rejects
// them with 401. Token and APIKey are separate settings and either may be set
// alone, so both headers are applied independently.
func (a *Agent) applyControlPlaneAuth(req *http.Request) {
	if req == nil {
		return
	}
	if token := strings.TrimSpace(a.cfg.Token); token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	if apiKey := strings.TrimSpace(a.cfg.APIKey); apiKey != "" {
		req.Header.Set("X-API-Key", apiKey)
	}
}

func (a *Agent) sendExecutionStatus(executionID string, payload map[string]any) error {
	base := strings.TrimSpace(a.cfg.AgentFieldURL)
	if executionID == "" || base == "" {
		return fmt.Errorf("missing execution id or AgentField URL")
	}
	callbackURL := strings.TrimSuffix(base, "/") + "/api/v1/executions/" + url.PathEscape(executionID) + "/status"
	payloadBytes, err := json.Marshal(payload)
	if err != nil {
		return fmt.Errorf("encode status payload: %w", err)
	}
	return a.postExecutionStatus(context.Background(), callbackURL, payloadBytes)
}

func (a *Agent) postExecutionStatus(ctx context.Context, callbackURL string, payload []byte) error {
	var lastErr error
	for attempt := 0; attempt < 5; attempt++ {
		attemptCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
		req, err := http.NewRequestWithContext(attemptCtx, http.MethodPost, callbackURL, bytes.NewReader(payload))
		if err != nil {
			cancel()
			return fmt.Errorf("create status request: %w", err)
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Agent-Instance-ID", processInstanceID)

		// Include API auth headers (Bearer token / API key)
		a.applyControlPlaneAuth(req)

		// Sign request with DID auth headers if configured
		if a.client != nil {
			a.client.SignHTTPRequest(req, payload)
		}

		resp, err := a.httpClient.Do(req)
		if err != nil {
			lastErr = err
		} else {
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			if resp.StatusCode >= 200 && resp.StatusCode < 300 {
				cancel()
				return nil
			}
			lastErr = fmt.Errorf("status update returned %d", resp.StatusCode)
			if !isTransientPollStatus(resp.StatusCode) {
				// A client error such as 404 (unknown execution) or 409
				// (terminal status conflict) will not change on a resend,
				// so fail fast instead of backing off.
				cancel()
				return lastErr
			}
		}
		cancel()
		if attempt < 4 {
			time.Sleep(time.Second << attempt)
		}
	}
	return lastErr
}

// Poll pacing for Call's async-submit + wait loop. Mirrors the Python SDK's
// _await_execution_sync (sdk/python/agentfield/client.py:970-1011) with the
// AsyncConfig defaults from sdk/python/agentfield/async_config.py:
// interval starts at max(initial_poll_interval, 0.25s), doubles per poll
// capped at max_poll_interval (4s), and each sleep is jittered by
// uniform(0.8, 1.2) clamped to [50ms, 4s] (client.py:1141-1143).
const (
	callInitialPollInterval = 250 * time.Millisecond
	callMaxPollInterval     = 4 * time.Second
	callMinPollInterval     = 50 * time.Millisecond
)

// Env vars controlling Agent.Call resilience to transient control-plane
// outages. They follow the AGENTFIELD_* integer-seconds convention used by
// AGENTFIELD_HARNESS_IDLE_SECONDS (sdk/go/harness/cli.go). All are read once
// per Agent in New() and cached on the struct.
const (
	// envCallPollTimeoutSeconds bounds each individual status-poll HTTP
	// request. Default 60s.
	envCallPollTimeoutSeconds = "AGENTFIELD_CALL_POLL_TIMEOUT_SECONDS"
	// envCallSubmitTimeoutSeconds bounds the async-submit POST. Default 120s —
	// deliberately generous so a slow-but-healthy CP does not abort a request
	// that may already have been accepted (re-POSTing is not idempotent).
	envCallSubmitTimeoutSeconds = "AGENTFIELD_CALL_SUBMIT_TIMEOUT_SECONDS"
	// envCallRetryWindowSeconds bounds how long consecutive transient failures
	// (poll timeouts/5xx, or submit dial failures) are tolerated before the
	// call fails with an "unreachable" error. Default 300s. A single success
	// resets the window.
	envCallRetryWindowSeconds = "AGENTFIELD_CALL_RETRY_WINDOW_SECONDS"
)

const (
	defaultCallPollTimeout   = 60 * time.Second
	defaultCallSubmitTimeout = 120 * time.Second
	defaultCallRetryWindow   = 5 * time.Minute

	// callRetryBackoffMin/Max bound the exponential backoff BETWEEN consecutive
	// failed submit/poll attempts (distinct from the healthy poll pacing above).
	callRetryBackoffMin = 500 * time.Millisecond
	callRetryBackoffMax = 15 * time.Second

	// callNotFoundRetryWindow bounds how long a 404 on a just-submitted
	// execution is retried before failing with a distinct error. The control
	// plane can briefly lag between accepting a submit and making the execution
	// row queryable, so a 404 is treated as transient for a SHORTER window than
	// a general outage. The effective window is min(this, callRetryWindow) so a
	// shrunk retry window (tests) shrinks the 404 window too.
	callNotFoundRetryWindow = 30 * time.Second
)

// resolveCallDurationEnv reads an integer-seconds env var, falling back to def
// when unset, unparseable, or non-positive. Mirrors resolveIdleSeconds' laxity.
func resolveCallDurationEnv(name string, def time.Duration) time.Duration {
	raw := strings.TrimSpace(os.Getenv(name))
	if raw == "" {
		return def
	}
	v, err := strconv.Atoi(raw)
	if err != nil || v <= 0 {
		return def
	}
	return time.Duration(v) * time.Second
}

// requestNeverReachedServer reports whether an HTTP client error proves the
// request never reached the server, so re-sending it cannot cause a duplicate
// side effect. Only dial-phase failures qualify: the connection was never
// established, hence no bytes of the request body were delivered. Ambiguous
// failures (a timeout while awaiting response headers — the server may have
// accepted and be processing the request) and caller cancellation return
// false, so a non-idempotent submit is never blindly retried.
func requestNeverReachedServer(err error) bool {
	if err == nil {
		return false
	}
	// Caller-driven cancellation / deadline is not a "never reached" signal:
	// the request may have been sent before the caller gave up.
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	// Connection actively refused: nothing is listening, so no request landed.
	if errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	// DNS resolution failed: the request never left the client.
	var dnsErr *net.DNSError
	if errors.As(err, &dnsErr) {
		return true
	}
	// A net.OpError whose Op is "dial" means the failure happened while
	// establishing the connection, before any request bytes were written.
	var opErr *net.OpError
	if errors.As(err, &opErr) && opErr.Op == "dial" {
		return true
	}
	return false
}

// isTransientPollStatus reports whether an HTTP status returned by a status
// poll is a transient control-plane condition worth retrying (overload, gateway
// hiccups) rather than a permanent client error. 404 is handled separately
// (bounded, distinct message) because it means "not visible yet", and other 4xx
// (auth, bad request) are permanent and abort immediately.
func isTransientPollStatus(code int) bool {
	switch code {
	case http.StatusRequestTimeout, // 408
		http.StatusTooManyRequests: // 429
		return true
	}
	return code >= 500
}

// nextRetryBackoff doubles the failure backoff, clamped to
// [callRetryBackoffMin, callRetryBackoffMax].
func nextRetryBackoff(current time.Duration) time.Duration {
	next := current * 2
	if next > callRetryBackoffMax {
		return callRetryBackoffMax
	}
	if next < callRetryBackoffMin {
		return callRetryBackoffMin
	}
	return next
}

// sleepCtx sleeps for d unless ctx is cancelled first. It returns true if the
// full duration elapsed, false if ctx was cancelled during the wait.
func sleepCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

// nextCallPollInterval applies the Python _next_poll_interval jitter:
// uniform(0.8, 1.2) * current, clamped to [callMinPollInterval, callMaxPollInterval].
func nextCallPollInterval(current time.Duration) time.Duration {
	jittered := time.Duration(float64(current) * (0.8 + 0.4*rand.Float64()))
	if jittered < callMinPollInterval {
		return callMinPollInterval
	}
	if jittered > callMaxPollInterval {
		return callMaxPollInterval
	}
	return jittered
}

// Call invokes another reasoner via the AgentField control plane, preserving execution context.
//
// The call is submitted to the asynchronous execute endpoint
// (POST /api/v1/execute/async/{target}) and the result is awaited by polling
// GET /api/v1/executions/{execution_id} until the execution reaches a terminal
// status — mirroring the Python SDK's app.call
// (sdk/python/agentfield/client.py _submit_execution_sync/_await_execution_sync).
//
// Timeout semantics: each submit and each poll is an independent HTTP request
// bounded by its own dedicated client timeout
// (AGENTFIELD_CALL_SUBMIT_TIMEOUT_SECONDS / AGENTFIELD_CALL_POLL_TIMEOUT_SECONDS),
// NOT by Config.CallTimeout and NOT by the end-to-end call. Transient submit
// and poll failures are retried within AGENTFIELD_CALL_RETRY_WINDOW_SECONDS
// (see submitAsyncExecution / awaitExecutionResult), so a brief control-plane
// outage does not kill a long-running call. A child reasoner may run
// arbitrarily long; the overall wait is bounded only by ctx. Cancelling ctx
// aborts the wait but does NOT cancel the child execution server-side — the
// child keeps running on its node and the control plane records its result
// (the Python SDK behaves the same way when the caller stops waiting).
func (a *Agent) Call(ctx context.Context, target string, input map[string]any) (map[string]any, error) {
	if strings.TrimSpace(a.cfg.AgentFieldURL) == "" {
		return nil, errors.New("AgentFieldURL is required to call other reasoners")
	}

	if !strings.Contains(target, ".") {
		target = fmt.Sprintf("%s.%s", a.cfg.NodeID, strings.TrimPrefix(target, "."))
	}

	execCtx := executionContextFrom(ctx)
	runID := execCtx.RunID
	if runID == "" {
		// A run a trigger started arrives with its workflow id and no run id.
		// The child belongs to that same run, or its parent link is lost and
		// every call would start a tree of its own.
		runID = execCtx.WorkflowID
	}
	if runID == "" {
		runID = generateRunID()
	}

	payload := map[string]any{"input": input}
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("marshal call payload: %w", err)
	}

	a.logExecutionInfo(ctx, "call.outbound.start", "starting cross-node call", map[string]any{
		"target":      target,
		"reasoner_id": strings.TrimPrefix(target, a.cfg.NodeID+"."),
	})

	base := strings.TrimSuffix(a.cfg.AgentFieldURL, "/")

	executionID, submittedRunID, err := a.submitAsyncExecution(ctx, base, target, body, execCtx, runID)
	if err != nil {
		return nil, err
	}
	if submittedRunID != "" {
		runID = submittedRunID
	}

	return a.awaitExecutionResult(ctx, base, target, executionID, runID, execCtx)
}

// applyCallHeaders sets the execution-context lineage headers shared by the
// async submit and every status poll. The control plane reads these via
// readExecutionHeaders (control-plane/internal/handlers/execute.go) through
// the same prepareExecution path for both the sync and async endpoints, so
// workflow DAG parentage is recorded identically.
func (a *Agent) applyCallHeaders(req *http.Request, execCtx ExecutionContext, runID string) {
	req.Header.Set("Accept", "application/json")
	req.Header.Set("X-Run-ID", runID)
	if execCtx.ExecutionID != "" {
		req.Header.Set("X-Parent-Execution-ID", execCtx.ExecutionID)
	}
	if execCtx.WorkflowID != "" {
		req.Header.Set("X-Workflow-ID", execCtx.WorkflowID)
	}
	if execCtx.SessionID != "" {
		req.Header.Set("X-Session-ID", execCtx.SessionID)
	}
	if execCtx.ActorID != "" {
		req.Header.Set("X-Actor-ID", execCtx.ActorID)
	}
	// DID metadata headers for execution context propagation.
	if a.didManager != nil && a.didManager.IsRegistered() {
		req.Header.Set("X-Agent-Node-DID", a.didManager.GetAgentDID())
	}
	if execCtx.AgentNodeDID != "" {
		req.Header.Set("X-Agent-Node-DID", execCtx.AgentNodeDID)
	}
	// Include caller agent identity for permission middleware
	req.Header.Set("X-Caller-Agent-ID", a.cfg.NodeID)

	a.applyControlPlaneAuth(req)
}

// submitAsyncExecution POSTs to /api/v1/execute/async/{target} and returns the
// accepted execution's identifiers. Mirrors Python _submit_execution_sync
// (client.py:866-905): any HTTP status >= 400 is an ExecuteError, and a
// response without an execution_id is rejected.
func (a *Agent) submitAsyncExecution(
	ctx context.Context,
	base, target string,
	body []byte,
	execCtx ExecutionContext,
	runID string,
) (executionID, submittedRunID string, err error) {
	url := fmt.Sprintf("%s/api/v1/execute/async/%s", base, strings.TrimPrefix(target, "/"))

	var (
		resp        *http.Response
		streakStart time.Time
		backoff     = callRetryBackoffMin
		attempt     int
	)
	for {
		attempt++
		req, buildErr := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
		if buildErr != nil {
			a.logExecutionError(ctx, "call.outbound.failed", "failed to build cross-node call request", map[string]any{
				"target": target,
				"error":  buildErr.Error(),
			})
			return "", "", fmt.Errorf("build request: %w", buildErr)
		}
		req.Header.Set("Content-Type", "application/json")
		a.applyCallHeaders(req, execCtx, runID)

		// Sign request with DID auth headers if configured. Re-signed on every
		// attempt so a retry carries a fresh signature timestamp.
		if a.client != nil {
			a.client.SignHTTPRequest(req, body)
		}

		var doErr error
		resp, doErr = a.callSubmitClient.Do(req)
		if doErr == nil {
			break
		}
		// Caller-driven cancellation/deadline: surface verbatim, never retry.
		if ctxErr := ctx.Err(); ctxErr != nil {
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call submit cancelled", map[string]any{
				"target": target,
				"error":  ctxErr.Error(),
			})
			return "", "", ctxErr
		}
		// Re-POSTing execute/async is NOT idempotent — a duplicate would
		// double-run the target reasoner. Retry ONLY when the request provably
		// never reached the server (dial/DNS/connection-refused); every
		// ambiguous failure (e.g. a timeout awaiting headers, where the CP may
		// already have accepted the request) fails without a retry. The submit
		// client's generous timeout (default 120s) is what protects a
		// slow-but-healthy CP from a premature abort.
		if !requestNeverReachedServer(doErr) {
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call failed", map[string]any{
				"target": target,
				"error":  doErr.Error(),
			})
			return "", "", fmt.Errorf("perform execute call (not retried to avoid double-execution): %w", doErr)
		}
		now := time.Now()
		if streakStart.IsZero() {
			streakStart = now
		}
		elapsed := now.Sub(streakStart)
		if elapsed >= a.callRetryWindow {
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call submit unreachable", map[string]any{
				"target":     target,
				"attempts":   attempt,
				"elapsed_ms": elapsed.Milliseconds(),
				"error":      doErr.Error(),
			})
			return "", "", fmt.Errorf("control plane unreachable for %s: submit to %s never connected after %d attempts: %w",
				elapsed.Round(time.Second), target, attempt, doErr)
		}
		a.logExecutionWarn(ctx, "call.outbound.submit_retry", "cross-node call submit failed to connect, retrying", map[string]any{
			"target":     target,
			"attempt":    attempt,
			"elapsed_ms": elapsed.Milliseconds(),
			"window_ms":  a.callRetryWindow.Milliseconds(),
			"error":      doErr.Error(),
		})
		if !sleepCtx(ctx, backoff) {
			return "", "", ctx.Err()
		}
		backoff = nextRetryBackoff(backoff)
	}
	defer resp.Body.Close()

	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", "", fmt.Errorf("read execute response: %w", err)
	}

	if resp.StatusCode >= 400 {
		// Try to parse structured error from control plane response.
		var errResp struct {
			Error        string      `json:"error"`
			ErrorDetails interface{} `json:"error_details"`
		}
		if json.Unmarshal(bodyBytes, &errResp) == nil && errResp.Error != "" {
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call rejected", map[string]any{
				"target": target,
				"status": resp.StatusCode,
				"error":  errResp.Error,
			})
			return "", "", &ExecuteError{
				StatusCode:   resp.StatusCode,
				Message:      errResp.Error,
				ErrorDetails: errResp.ErrorDetails,
			}
		}
		a.logExecutionError(ctx, "call.outbound.failed", "cross-node call returned error status", map[string]any{
			"target": target,
			"status": resp.StatusCode,
		})
		return "", "", &ExecuteError{
			StatusCode: resp.StatusCode,
			Message:    fmt.Sprintf("execute failed (%d): %s", resp.StatusCode, strings.TrimSpace(string(bodyBytes))),
		}
	}

	var submitResp struct {
		ExecutionID string `json:"execution_id"`
		RunID       string `json:"run_id"`
		Status      string `json:"status"`
	}
	if err := json.Unmarshal(bodyBytes, &submitResp); err != nil {
		a.logExecutionError(ctx, "call.outbound.failed", "failed to decode cross-node call response", map[string]any{
			"target": target,
			"error":  err.Error(),
		})
		return "", "", fmt.Errorf("decode execute response: %w", err)
	}
	if submitResp.ExecutionID == "" {
		a.logExecutionError(ctx, "call.outbound.failed", "async submission missing execution id", map[string]any{
			"target": target,
		})
		return "", "", errors.New("execution submission missing identifiers")
	}

	return submitResp.ExecutionID, submitResp.RunID, nil
}

// awaitExecutionResult polls GET /api/v1/executions/{execution_id} until the
// execution reaches a terminal status. Statuses are normalized, "succeeded"
// returns the result, and {failed, cancelled, timeout} surface the execution
// error (with the status endpoint's "error" field coalesced into the message —
// Python parity, client.py:1000-1002).
//
// Resilience to transient control-plane outages (this is the key departure from
// the Python SDK, whose _await_execution_sync raise_for_status()es on every
// poll and so lets a single blip kill a 30-minute call): a transient poll
// failure — a transport error/timeout, or a 408/429/5xx — does NOT fail the
// call. Consecutive failures are retried with exponential backoff (capped at
// callRetryBackoffMax) for up to a.callRetryWindow of UNBROKEN failure; a single
// successful poll resets that window. Only when the window is exceeded does the
// call fail with a "control plane unreachable for Xs" error. A 404 (execution
// not yet queryable right after submit) is retried within a shorter bounded
// window and then fails with a distinct message. Other 4xx are permanent and
// abort immediately. Each poll request is bounded by callPollClient's timeout;
// the overall wait is otherwise bounded only by ctx.
func (a *Agent) awaitExecutionResult(
	ctx context.Context,
	base, target, executionID, runID string,
	execCtx ExecutionContext,
) (map[string]any, error) {
	pollURL := fmt.Sprintf("%s/api/v1/executions/%s", base, url.PathEscape(executionID))
	interval := callInitialPollInterval

	var (
		transientStreakStart time.Time
		notFoundStreakStart  time.Time
		failCount            int
		failBackoff          = callRetryBackoffMin
		childWaiting         bool
		lastStatusReason     string
	)

	wrapCtxErr := func(err error) error {
		if lastStatusReason != "" {
			return fmt.Errorf("%w (%s)", err, lastStatusReason)
		}
		return err
	}

	// resetFailureStreak clears the consecutive-failure bookkeeping — called
	// after any successful poll, honoring "a successful poll resets the window".
	resetFailureStreak := func() {
		transientStreakStart = time.Time{}
		notFoundStreakStart = time.Time{}
		failCount = 0
		failBackoff = callRetryBackoffMin
	}

	// recordTransientFailure advances the transient-failure window. It returns
	// retry=true (keep polling after a backoff) until the window is exceeded,
	// at which point it returns the terminal "unreachable" error.
	recordTransientFailure := func(cause error) (bool, error) {
		now := time.Now()
		if transientStreakStart.IsZero() {
			transientStreakStart = now
		}
		notFoundStreakStart = time.Time{}
		failCount++
		elapsed := now.Sub(transientStreakStart)
		if elapsed >= a.callRetryWindow {
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call control plane unreachable", map[string]any{
				"target":       target,
				"execution_id": executionID,
				"attempts":     failCount,
				"elapsed_ms":   elapsed.Milliseconds(),
				"error":        cause.Error(),
			})
			return false, fmt.Errorf("control plane unreachable for %s: %d consecutive failed polls of execution %s: %w",
				elapsed.Round(time.Second), failCount, executionID, cause)
		}
		a.logExecutionWarn(ctx, "call.outbound.poll_retry", "cross-node call status poll failed, retrying", map[string]any{
			"target":       target,
			"execution_id": executionID,
			"attempt":      failCount,
			"elapsed_ms":   elapsed.Milliseconds(),
			"window_ms":    a.callRetryWindow.Milliseconds(),
			"error":        cause.Error(),
		})
		return true, nil
	}

	// recordNotFound advances the shorter 404 window (the CP may briefly lag
	// between accepting a submit and making the execution row queryable).
	recordNotFound := func() (bool, error) {
		now := time.Now()
		if notFoundStreakStart.IsZero() {
			notFoundStreakStart = now
		}
		transientStreakStart = time.Time{}
		failCount++
		window := callNotFoundRetryWindow
		if a.callRetryWindow < window {
			window = a.callRetryWindow
		}
		elapsed := now.Sub(notFoundStreakStart)
		if elapsed >= window {
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call execution not found", map[string]any{
				"target":       target,
				"execution_id": executionID,
				"attempts":     failCount,
				"elapsed_ms":   elapsed.Milliseconds(),
			})
			return false, &ExecuteError{
				StatusCode: http.StatusNotFound,
				Message: fmt.Sprintf("execution %s not found on control plane after %s (submit was accepted but the execution never became queryable)",
					executionID, elapsed.Round(time.Second)),
			}
		}
		a.logExecutionWarn(ctx, "call.outbound.poll_retry", "cross-node call execution not yet visible, retrying", map[string]any{
			"target":       target,
			"execution_id": executionID,
			"attempt":      failCount,
			"elapsed_ms":   elapsed.Milliseconds(),
			"reason":       "not_found",
		})
		return true, nil
	}

	// backoffAfterFailure sleeps the current failure backoff (honoring ctx) and
	// advances it. Returns false if ctx was cancelled during the wait.
	backoffAfterFailure := func() bool {
		if !sleepCtx(ctx, failBackoff) {
			return false
		}
		failBackoff = nextRetryBackoff(failBackoff)
		return true
	}

	for {
		if err := ctx.Err(); err != nil {
			err = wrapCtxErr(err)
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call wait cancelled", map[string]any{
				"target":       target,
				"execution_id": executionID,
				"error":        err.Error(),
			})
			return nil, err
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodGet, pollURL, nil)
		if err != nil {
			return nil, fmt.Errorf("build status request: %w", err)
		}
		a.applyCallHeaders(req, execCtx, runID)
		if a.client != nil {
			a.client.SignHTTPRequest(req, nil)
		}

		resp, err := a.callPollClient.Do(req)
		if err != nil {
			// Distinguish caller cancellation from transport failures so the
			// ctx-cancel contract surfaces context.Canceled/DeadlineExceeded.
			if ctxErr := ctx.Err(); ctxErr != nil {
				ctxErr = wrapCtxErr(ctxErr)
				a.logExecutionError(ctx, "call.outbound.failed", "cross-node call wait cancelled", map[string]any{
					"target":       target,
					"execution_id": executionID,
					"error":        ctxErr.Error(),
				})
				return nil, ctxErr
			}
			// A transport error/timeout is transient: retry within the window
			// instead of killing a call that may have been running for a long
			// time (the observed real-world failure — one timed-out poll aborted
			// a 30-minute call).
			retry, failErr := recordTransientFailure(fmt.Errorf("poll execution status: %w", err))
			if !retry {
				return nil, failErr
			}
			if !backoffAfterFailure() {
				return nil, wrapCtxErr(ctx.Err())
			}
			continue
		}

		bodyBytes, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if readErr != nil {
			return nil, fmt.Errorf("read execution status: %w", readErr)
		}

		// 404: the execution row may not be queryable yet right after submit.
		// Retry within a bounded (shorter) window, then fail distinctly.
		if resp.StatusCode == http.StatusNotFound {
			retry, failErr := recordNotFound()
			if !retry {
				return nil, failErr
			}
			if !backoffAfterFailure() {
				return nil, wrapCtxErr(ctx.Err())
			}
			continue
		}

		// Transient server-side conditions (408/429/5xx): retry within the
		// failure window rather than aborting the call.
		if isTransientPollStatus(resp.StatusCode) {
			retry, failErr := recordTransientFailure(fmt.Errorf("poll execution status %d: %s",
				resp.StatusCode, strings.TrimSpace(string(bodyBytes))))
			if !retry {
				return nil, failErr
			}
			if !backoffAfterFailure() {
				return nil, wrapCtxErr(ctx.Err())
			}
			continue
		}

		// Other 4xx (auth, bad request): a persistent client error retrying
		// cannot fix — abort with the status.
		if resp.StatusCode >= 400 {
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call status poll returned error status", map[string]any{
				"target":       target,
				"execution_id": executionID,
				"status":       resp.StatusCode,
			})
			return nil, &ExecuteError{
				StatusCode: resp.StatusCode,
				Message:    fmt.Sprintf("execution status failed (%d): %s", resp.StatusCode, strings.TrimSpace(string(bodyBytes))),
			}
		}

		// A genuine 2xx answer from the CP resets the failure window.
		resetFailureStreak()

		var statusResp struct {
			ExecutionID  string          `json:"execution_id"`
			RunID        string          `json:"run_id"`
			Status       string          `json:"status"`
			StatusReason *string         `json:"status_reason"`
			Result       json.RawMessage `json:"result"`
			Error        *string         `json:"error"`
			ErrorMessage *string         `json:"error_message"`
			ErrorDetails interface{}     `json:"error_details"`
		}
		if err := json.Unmarshal(bodyBytes, &statusResp); err != nil {
			a.logExecutionError(ctx, "call.outbound.failed", "failed to decode execution status response", map[string]any{
				"target":       target,
				"execution_id": executionID,
				"error":        err.Error(),
			})
			return nil, fmt.Errorf("decode execute response: %w", err)
		}

		status := types.NormalizeStatus(statusResp.Status)
		statusReason := ""
		if statusResp.StatusReason != nil {
			statusReason = strings.TrimSpace(*statusResp.StatusReason)
		}
		if statusReason != "" {
			lastStatusReason = statusReason
		} else if status == types.ExecutionStatusRunning || status == types.ExecutionStatusQueued {
			lastStatusReason = ""
		}

		if status == types.ExecutionStatusWaiting {
			if !childWaiting {
				childWaiting = true
				waitAttrs := map[string]any{
					"target":       target,
					"execution_id": executionID,
				}
				waitMsg := "cross-node call waiting"
				if statusReason != "" {
					waitAttrs["status_reason"] = statusReason
					waitMsg = fmt.Sprintf("cross-node call waiting (%s)", statusReason)
				}
				a.logExecutionInfo(ctx, "call.outbound.waiting", waitMsg, waitAttrs)
				a.notifyAwaiterStatus(ctx, base, execCtx.ExecutionID, executionID, types.ExecutionStatusWaiting)
			}
		} else if childWaiting {
			childWaiting = false
			a.notifyAwaiterStatus(ctx, base, execCtx.ExecutionID, executionID, types.ExecutionStatusRunning)
		}

		if status == types.ExecutionStatusSucceeded {
			var result map[string]any
			if len(statusResp.Result) > 0 && string(statusResp.Result) != "null" {
				if err := json.Unmarshal(statusResp.Result, &result); err != nil {
					a.logExecutionError(ctx, "call.outbound.failed", "failed to decode cross-node call result", map[string]any{
						"target":       target,
						"execution_id": executionID,
						"error":        err.Error(),
					})
					return nil, fmt.Errorf("decode execute response: %w", err)
				}
			}
			a.logExecutionInfo(ctx, "call.outbound.complete", "cross-node call completed", map[string]any{
				"target":       target,
				"execution_id": executionID,
				"run_id":       runID,
			})
			return result, nil
		}

		if types.TerminalStatuses[status] {
			// error_message, falling back to the status endpoint's "error"
			// field — Python parity (client.py:1000-1002).
			message := ""
			if statusResp.ErrorMessage != nil && *statusResp.ErrorMessage != "" {
				message = *statusResp.ErrorMessage
			} else if statusResp.Error != nil && *statusResp.Error != "" {
				message = *statusResp.Error
			}
			if message == "" {
				message = fmt.Sprintf("execute status %s", status)
			}
			if lastStatusReason != "" && !strings.Contains(message, lastStatusReason) {
				message = fmt.Sprintf("%s (%s)", message, lastStatusReason)
			}
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call did not succeed", map[string]any{
				"target":       target,
				"execution_id": executionID,
				"status":       status,
				"error":        message,
			})
			// StatusBadGateway matches what the synchronous execute endpoint
			// returns for failed executions, so ExecuteError.StatusCode keeps
			// its pre-async meaning for callers that inspect it.
			return nil, &ExecuteError{
				StatusCode:   http.StatusBadGateway,
				Message:      message,
				ErrorDetails: statusResp.ErrorDetails,
			}
		}

		// Non-terminal: sleep with jittered exponential backoff, honoring ctx.
		select {
		case <-ctx.Done():
			ctxErr := wrapCtxErr(ctx.Err())
			a.logExecutionError(ctx, "call.outbound.failed", "cross-node call wait cancelled", map[string]any{
				"target":       target,
				"execution_id": executionID,
				"error":        ctxErr.Error(),
			})
			return nil, ctxErr
		case <-time.After(nextCallPollInterval(interval)):
		}
		interval *= 2
		if interval > callMaxPollInterval {
			interval = callMaxPollInterval
		}
	}
}

// notifyAwaiterStatus informs the control plane that this execution has entered
// or left WAITING because of an awaited child call. Failures are logged and
// ignored so a transient control-plane error never fails the call.
func (a *Agent) notifyAwaiterStatus(
	ctx context.Context,
	base, parentExecutionID, childExecutionID, status string,
) {
	if parentExecutionID == "" {
		return
	}
	logFailure := func(errMsg string) {
		a.logExecutionWarn(ctx, "call.outbound.awaiter_status_failed", "failed to notify awaiter status", map[string]any{
			"execution_id":        childExecutionID,
			"parent_execution_id": parentExecutionID,
			"status":              status,
			"error":               errMsg,
		})
	}

	notifyURL := fmt.Sprintf(
		"%s/api/v1/agents/%s/executions/%s/awaiter-status",
		base,
		url.PathEscape(a.cfg.NodeID),
		url.PathEscape(parentExecutionID),
	)
	payload, _ := json.Marshal(struct {
		Status string `json:"status"`
		Reason string `json:"reason"`
	}{
		Status: status,
		Reason: fmt.Sprintf("awaiting child %s", childExecutionID),
	})

	notifyCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(notifyCtx, http.MethodPost, notifyURL, bytes.NewReader(payload))
	if err != nil {
		logFailure(err.Error())
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	req.Header.Set("X-Caller-Agent-ID", a.cfg.NodeID)
	a.applyControlPlaneAuth(req)
	if a.client != nil {
		a.client.SignHTTPRequest(req, payload)
	}

	resp, err := a.callPollClient.Do(req)
	if err != nil {
		logFailure(err.Error())
		return
	}
	bodyBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
	_ = resp.Body.Close()
	if resp.StatusCode >= 400 {
		logFailure(fmt.Sprintf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(bodyBytes))))
	}
}

// emitWorkflowEvent sends a workflow event to the control plane asynchronously.
// Failures are logged but do not impact the caller.
func (a *Agent) emitWorkflowEvent(
	execCtx ExecutionContext,
	status string,
	input map[string]any,
	result any,
	err error,
	durationMS int64,
) {
	if strings.TrimSpace(a.cfg.AgentFieldURL) == "" {
		return
	}

	event := types.WorkflowExecutionEvent{
		ExecutionID: execCtx.ExecutionID,
		WorkflowID:  execCtx.WorkflowID,
		RunID:       execCtx.RunID,
		ReasonerID:  execCtx.ReasonerName,
		Type:        execCtx.ReasonerName,
		AgentNodeID: a.cfg.NodeID,
		Status:      status,
	}

	if execCtx.ParentExecutionID != "" {
		event.ParentExecutionID = &execCtx.ParentExecutionID
	}
	if execCtx.ParentWorkflowID != "" {
		event.ParentWorkflowID = &execCtx.ParentWorkflowID
	}
	if input != nil {
		event.InputData = input
	}
	if result != nil {
		event.Result = result
	}
	if err != nil {
		event.Error = err.Error()
	}
	if durationMS > 0 {
		event.DurationMS = &durationMS
	}

	if sendErr := a.sendWorkflowEvent(event); sendErr != nil {
		a.logger.Printf("workflow event send failed: %v", sendErr)
	}
}

func (a *Agent) sendWorkflowEvent(event types.WorkflowExecutionEvent) error {
	url := strings.TrimSuffix(a.cfg.AgentFieldURL, "/") + "/api/v1/workflow/executions/events"

	body, err := json.Marshal(event)
	if err != nil {
		return fmt.Errorf("marshal event: %w", err)
	}

	attempts := 1
	if types.IsTerminalStatus(event.Status) {
		attempts = 3
	}
	var lastErr error
	for attempt := 0; attempt < attempts; attempt++ {
		// Each delivery gets a fresh deadline: the previous request may have
		// timed out after committing the execution but before its projection.
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
		if err != nil {
			cancel()
			return fmt.Errorf("create request: %w", err)
		}
		req.Header.Set("Content-Type", "application/json")
		a.applyControlPlaneAuth(req)
		if a.client != nil {
			a.client.SignHTTPRequest(req, body)
		}
		resp, err := a.httpClient.Do(req)
		if err != nil {
			lastErr = fmt.Errorf("send request: %w", err)
			cancel()
			continue
		}
		bodyBytes, readErr := io.ReadAll(resp.Body)
		resp.Body.Close()
		cancel()
		if resp.StatusCode >= 400 {
			lastErr = fmt.Errorf("server returned %d: %s", resp.StatusCode, strings.TrimSpace(string(bodyBytes)))
			if !isTransientPollStatus(resp.StatusCode) {
				return lastErr
			}
		} else if readErr != nil {
			lastErr = fmt.Errorf("read event response: %w", readErr)
		} else {
			return nil
		}
	}
	return lastErr
}

// CallLocal invokes a registered reasoner directly within this agent process,
// maintaining execution lineage and emitting workflow events to the control plane.
// It should be used for same-node composition; use Call for cross-node calls.
func (a *Agent) CallLocal(ctx context.Context, reasonerName string, input map[string]any) (any, error) {
	reasoner, ok := a.reasoners[reasonerName]
	if !ok {
		reasoner, ok = a.skills[reasonerName]
	}
	if !ok {
		return nil, fmt.Errorf("unknown reasoner or skill %q", reasonerName)
	}

	parentCtx := executionContextFrom(ctx)

	childCtx := a.buildChildContext(parentCtx, reasonerName)
	ctx = contextWithExecution(ctx, childCtx)

	a.logExecutionInfo(ctx, "call.local.start", "starting local reasoner call", map[string]any{
		"reasoner_id": reasonerName,
		"depth":       childCtx.Depth,
	})
	a.emitWorkflowEvent(childCtx, "running", input, nil, nil, 0)

	start := time.Now()
	result, err := reasoner.Handler(ctx, input)
	durationMS := time.Since(start).Milliseconds()

	if err != nil {
		a.logExecutionError(ctx, "call.local.failed", "local reasoner call failed", map[string]any{
			"reasoner_id": reasonerName,
			"duration_ms": durationMS,
			"error":       err.Error(),
		})
		a.emitWorkflowEvent(childCtx, "failed", input, nil, err, durationMS)
	} else {
		a.logExecutionInfo(ctx, "call.local.complete", "local reasoner call completed", map[string]any{
			"reasoner_id": reasonerName,
			"duration_ms": durationMS,
		})
		a.emitWorkflowEvent(childCtx, "succeeded", input, result, nil, durationMS)
	}

	return result, err
}

func (a *Agent) buildChildContext(parent ExecutionContext, reasonerName string) ExecutionContext {
	if parent.RunID == "" && parent.ExecutionID == "" {
		runID := generateRunID()
		return ExecutionContext{
			RunID:          runID,
			ExecutionID:    generateExecutionID(),
			SessionID:      parent.SessionID,
			ActorID:        parent.ActorID,
			WorkflowID:     runID,
			RootWorkflowID: runID,
			Depth:          0,
			AgentNodeID:    a.cfg.NodeID,
			ReasonerName:   reasonerName,
			StartedAt:      time.Now(),
		}
	}

	return parent.ChildContext(a.cfg.NodeID, reasonerName)
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if payload == nil {
		return
	}
	if err := json.NewEncoder(w).Encode(payload); err != nil {
		// best-effort fallback
		_, _ = w.Write([]byte(`{}`))
	}
}

// AI makes an AI/LLM call with the given prompt and options.
// Returns an error if AI is not configured for this agent.
//
// Example usage:
//
//	response, err := agent.AI(ctx, "What is the weather?",
//	    ai.WithSystem("You are a weather assistant"),
//	    ai.WithTemperature(0.7))
func (a *Agent) AI(ctx context.Context, prompt string, opts ...ai.Option) (*ai.Response, error) {
	if a.aiClient == nil {
		return nil, errors.New("AI not configured for this agent; set AIConfig in agent Config")
	}
	resp, err := a.aiClient.Complete(ctx, prompt, opts...)
	if err == nil {
		a.recordAIUsage(ctx, resp)
	}
	return resp, err
}

// AIWithTools makes an AI call with tool-calling support.
// It discovers available capabilities, converts them to tool schemas,
// and runs a tool-call loop that dispatches calls via agent.Call().
//
// Example:
//
//	resp, trace, err := agent.AIWithTools(ctx, "Help the user with their ticket",
//	    ai.DefaultToolCallConfig(),
//	    agent.WithDiscoveryInputSchema(true),
//	)
func (a *Agent) AIWithTools(ctx context.Context, prompt string, config ai.ToolCallConfig, discoveryOpts ...DiscoveryOption) (*ai.Response, *ai.ToolCallTrace, error) {
	if a.aiClient == nil {
		return nil, nil, errors.New("AI not configured for this agent; set AIConfig in agent Config")
	}

	// Discover available tools
	discoveryOpts = append(discoveryOpts, WithDiscoveryInputSchema(true))
	result, err := a.Discover(ctx, discoveryOpts...)
	if err != nil {
		return nil, nil, fmt.Errorf("discover tools: %w", err)
	}
	if result.JSON == nil {
		return nil, nil, errors.New("discovery returned no JSON result")
	}

	tools := ai.CapabilitiesToToolDefinitions(result.JSON.Capabilities)
	if len(tools) == 0 {
		// No tools available, fall back to regular AI call
		resp, err := a.AI(ctx, prompt)
		return resp, &ai.ToolCallTrace{TotalTurns: 1}, err
	}

	messages := []ai.Message{
		{
			Role:    "user",
			Content: []ai.ContentPart{{Type: "text", Text: prompt}},
		},
	}

	allowedTargets := make(map[string]struct{}, len(tools))
	for _, tool := range tools {
		allowedTargets[normalizeToolInvocationTarget(agentToolNameToInvocationTarget(tool.Function.Name))] = struct{}{}
	}

	callFn := func(ctx context.Context, target string, input map[string]interface{}) (map[string]interface{}, error) {
		target = normalizeToolInvocationTarget(target)
		if _, ok := allowedTargets[target]; !ok {
			return nil, fmt.Errorf("tool call target %q is not a discovered capability", target)
		}
		return a.Call(ctx, target, input)
	}

	resp, trace, err := a.aiClient.ExecuteToolCallLoop(ctx, messages, tools, config, callFn)
	// Record usage even on error: intermediate turns that completed before
	// the failure still consumed tokens.
	a.recordToolLoopUsage(ctx, resp, trace)
	return resp, trace, err
}

func normalizeToolInvocationTarget(target string) string {
	if strings.Contains(target, ":skill:") {
		parts := strings.SplitN(target, ":skill:", 2)
		return parts[0] + "." + parts[1]
	}
	if strings.Contains(target, ":") {
		parts := strings.SplitN(target, ":", 2)
		return parts[0] + "." + parts[1]
	}
	return target
}

func agentToolNameToInvocationTarget(name string) string {
	return strings.ReplaceAll(name, "__", ":")
}

// AIStream makes a streaming AI/LLM call.
// Returns channels for streaming chunks and errors.
//
// Example usage:
//
//	chunks, errs := agent.AIStream(ctx, "Tell me a story")
//	for chunk := range chunks {
//	    if len(chunk.Choices) > 0 {
//	        fmt.Print(chunk.Choices[0].Delta.Content)
//	    }
//	}
//	if err := <-errs; err != nil {
//	    log.Fatal(err)
//	}
func (a *Agent) AIStream(ctx context.Context, prompt string, opts ...ai.Option) (<-chan ai.StreamChunk, <-chan error) {
	if a.aiClient == nil {
		errCh := make(chan error, 1)
		errCh <- errors.New("AI not configured for this agent; set AIConfig in agent Config")
		close(errCh)
		chunkCh := make(chan ai.StreamChunk)
		close(chunkCh)
		return chunkCh, errCh
	}
	chunks, errs := a.aiClient.StreamComplete(ctx, prompt, opts...)
	tracker := costTrackerFromContext(ctx)
	if tracker == nil {
		return chunks, errs
	}

	// Forward chunks unchanged while watching for the terminal usage chunk
	// (providers that stream usage accounting — e.g. OpenRouter with
	// usage.include — attach it to the final chunk). Usage is recorded once
	// the stream ends; when the provider streams no usage, nothing is
	// recorded (best-effort, the stream itself is never disturbed).
	out := make(chan ai.StreamChunk)
	go func() {
		defer close(out)
		var usage *ai.Usage
		model := ""
	forward:
		for chunk := range chunks {
			if chunk.Model != "" {
				model = chunk.Model
			}
			if chunk.Usage != nil {
				usage = chunk.Usage
			}
			select {
			case out <- chunk:
			case <-ctx.Done():
				break forward
			}
		}
		a.recordLLMUsage(ctx, model, usage)
	}()
	return out, errs
}

// ExecutionContextFrom returns the execution context embedded in the provided context, if any.
func ExecutionContextFrom(ctx context.Context) ExecutionContext {
	return executionContextFrom(ctx)
}

// Memory returns the agent's memory system for state management.
// Memory provides hierarchical scoped storage (workflow, session, user, global).
//
// Example usage:
//
//	// Store in default (session) scope
//	agent.Memory().Set(ctx, "key", "value")
//
//	// Retrieve from session scope
//	val, _ := agent.Memory().Get(ctx, "key")
//
//	// Use global scope for cross-session data
//	agent.Memory().GlobalScope().Set(ctx, "shared_key", data)
func (a *Agent) Memory() *Memory {
	return a.memory
}

// formatHeartbeatInterval formats a LeaseRefreshInterval as a Go duration
// string for the control plane's HeartbeatInterval field. If the interval
// is zero (which should not happen after NewAgent's default, but guards
// against direct field construction), it falls back to the documented
// default so the control plane does not receive "0s".
func formatHeartbeatInterval(d time.Duration) string {
	if d <= 0 {
		return defaultHeartbeatInterval.String()
	}
	return d.String()
}

// defaultHeartbeatInterval is the fallback sent to the control plane when
// LeaseRefreshInterval is zero. Kept in sync with the LeaseRefreshInterval
// default applied in NewAgent.
var defaultHeartbeatInterval = 30 * time.Second

// The control plane stamps ownership before dispatch. During drain only a
// descendant already assigned to this boot may enter the execution group.
func (a *Agent) assignedDescendant(r *http.Request) bool {
	select {
	case <-a.shutdownDone:
		return false
	default:
	}
	return r.Header.Get("X-Parent-Execution-ID") != "" && r.Header.Get("X-Agent-Instance-ID") == processInstanceID
}
func (a *Agent) inflightIDs() []string {
	a.cancelMu.Lock()
	defer a.cancelMu.Unlock()
	ids := make([]string, 0, len(a.cancelFuncs))
	for id := range a.cancelFuncs {
		ids = append(ids, id)
	}
	return ids
}
