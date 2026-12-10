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
			if n, err := strconv.Atoi(value); err != nil || n <= 0 {
				value = "2"
			}
			merged["GOMAXPROCS"] = value
		}
	}
	return merged
}

func processEnvList(env map[string]string) []string {
	result := make([]string, 0, len(env))
	for key, value := range env {
		result = append(result, key+"="+value)
	}
	return result
}
