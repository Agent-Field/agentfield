package harness

import (
	"os"
	"strconv"
	"strings"
)

// mergedChildEnv is the single environment merge for harness subprocesses.
// Legacy callers use an empty overlay to unset a variable; CodeAF preserves it.
func mergedChildEnv(overrides map[string]string, codeaf bool) map[string]string {
	merged := make(map[string]string)
	for _, entry := range os.Environ() {
		if key, value, found := strings.Cut(entry, "="); found {
			merged[key] = value
		}
	}
	_, parentProcs := merged["GOMAXPROCS"]
	_, callerProcs := overrides["GOMAXPROCS"]
	if codeaf {
		delete(merged, "CODEAF_MODELS")
		delete(merged, "AFORGE_MODELS")
	}
	for key, value := range overrides {
		if value == "" && !codeaf {
			delete(merged, key)
		} else {
			merged[key] = value
		}
	}
	// Check presence before merging: an explicit empty value/unset is also a
	// caller decision and must not be replaced by the SDK default.
	if !parentProcs && !callerProcs {
		value := strings.TrimSpace(merged["AGENTFIELD_HARNESS_CHILD_GOMAXPROCS"])
		if value != "0" && !strings.EqualFold(value, "off") {
			if n, err := strconv.Atoi(value); err == nil && n > 0 {
				merged["GOMAXPROCS"] = value
			} else if budget := childGOMAXPROCSBudget(); budget.Known && budget.Budget <= smallProcessBudget {
				merged["GOMAXPROCS"] = defaultChildGOMAXPROCS
			}
		}
	}
	return merged
}

// The default cap only applies where threads are scarce: a cgroup with a known
// PID limit at or under smallProcessBudget (Railway: 1,000; a pod's PID limit).
// GOMAXPROCS reaches everything a child launches, so elsewhere it would only
// slow a child's own `go build` and `go test` (their -p and -parallel follow it).
const (
	smallProcessBudget     = 4096
	defaultChildGOMAXPROCS = "2"
)

// childGOMAXPROCSBudget is the budget the default reads; tests replace it.
var childGOMAXPROCSBudget = readProcessBudget

func processEnvList(env map[string]string) []string {
	result := make([]string, 0, len(env))
	for key, value := range env {
		result = append(result, key+"="+value)
	}
	return result
}
