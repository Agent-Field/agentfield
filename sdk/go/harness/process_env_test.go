package harness

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func unsetTestEnv(t *testing.T, key string) {
	t.Helper()
	t.Setenv(key, "")
	require.NoError(t, os.Unsetenv(key))
}

// withChildBudget makes the GOMAXPROCS default see the given cgroup budget.
func withChildBudget(t *testing.T, status ProcessBudgetStatus) {
	t.Helper()
	previous := childGOMAXPROCSBudget
	childGOMAXPROCSBudget = func() ProcessBudgetStatus { return status }
	t.Cleanup(func() { childGOMAXPROCSBudget = previous })
}

var railwayBudget = ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 10}

func TestMergedChildGOMAXPROCS(t *testing.T) {
	withChildBudget(t, railwayBudget)
	for _, tc := range []struct {
		name    string
		parent  *string
		overlay map[string]string
		setting string
		want    string
		present bool
	}{
		{name: "default", want: "2", present: true},
		{name: "parent", parent: stringPointer("4"), want: "4", present: true},
		{name: "empty parent", parent: stringPointer(""), want: "", present: true},
		{name: "caller", overlay: map[string]string{"GOMAXPROCS": "3"}, want: "3", present: true},
		{name: "caller wins", parent: stringPointer("4"), overlay: map[string]string{"GOMAXPROCS": "3"}, want: "3", present: true},
		{name: "explicit unset", overlay: map[string]string{"GOMAXPROCS": ""}},
		{name: "unset inherited", parent: stringPointer("4"), overlay: map[string]string{"GOMAXPROCS": ""}},
		{name: "override", setting: "5", want: "5", present: true},
		{name: "per call override", overlay: map[string]string{"AGENTFIELD_HARNESS_CHILD_GOMAXPROCS": "6"}, want: "6", present: true},
		{name: "zero disables", setting: "0"},
		{name: "off disables", setting: " OFF "},
		{name: "per call opt out", overlay: map[string]string{"AGENTFIELD_HARNESS_CHILD_GOMAXPROCS": "off"}},
		{name: "invalid default", setting: "bad", want: "2", present: true},
		{name: "negative default", setting: "-1", want: "2", present: true},
		{name: "explicit despite opt out", setting: "off", parent: stringPointer("4"), want: "4", present: true},
	} {
		for _, codeaf := range []bool{false, true} {
			flavor := "legacy"
			if codeaf {
				flavor = "codeaf"
			}
			t.Run(tc.name+"/"+flavor, func(t *testing.T) {
				unsetTestEnv(t, "GOMAXPROCS")
				if tc.parent != nil {
					t.Setenv("GOMAXPROCS", *tc.parent)
				}
				t.Setenv("AGENTFIELD_HARNESS_CHILD_GOMAXPROCS", tc.setting)
				merged := mergedChildEnv(tc.overlay, codeaf)
				value, present := merged["GOMAXPROCS"]
				wantPresent := tc.present
				if codeaf {
					if _, set := tc.overlay["GOMAXPROCS"]; set {
						wantPresent = true
					}
				}
				assert.Equal(t, wantPresent, present)
				assert.Equal(t, tc.want, value)
				if tc.parent == nil {
					_, present = os.LookupEnv("GOMAXPROCS")
					assert.False(t, present)
				}
			})
		}
	}
}

// The default cap only applies under a small known PID budget: elsewhere it would
// only slow a child's own go build and go test, which inherit GOMAXPROCS.
func TestChildGOMAXPROCSDefaultOnlyUnderASmallBudget(t *testing.T) {
	for _, tc := range []struct {
		name    string
		budget  ProcessBudgetStatus
		setting string
		want    string
		present bool
	}{
		{name: "railway", budget: railwayBudget, want: "2", present: true},
		{name: "at the threshold", budget: ProcessBudgetStatus{Known: true, Budget: smallProcessBudget}, want: "2", present: true},
		{name: "large pod limit", budget: ProcessBudgetStatus{Known: true, Budget: smallProcessBudget + 1}},
		{name: "unknown: no cgroup limit, macOS, Windows", budget: ProcessBudgetStatus{}},
		{name: "explicit setting applies anywhere", budget: ProcessBudgetStatus{}, setting: "3", want: "3", present: true},
		{name: "invalid setting is the default", budget: ProcessBudgetStatus{}, setting: "bad"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			withChildBudget(t, tc.budget)
			unsetTestEnv(t, "GOMAXPROCS")
			t.Setenv("AGENTFIELD_HARNESS_CHILD_GOMAXPROCS", tc.setting)
			value, present := mergedChildEnv(nil, false)["GOMAXPROCS"]
			assert.Equal(t, tc.present, present)
			assert.Equal(t, tc.want, value)
		})
	}
}

func TestEveryProviderChildGOMAXPROCS(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fixture is a POSIX shell script")
	}
	withChildBudget(t, railwayBudget)
	isolateCodeAF(t)
	unsetTestEnv(t, "GOMAXPROCS")
	unsetTestEnv(t, "AGENTFIELD_HARNESS_CHILD_GOMAXPROCS")
	t.Setenv("AGENTFIELD_HARNESS_PID_WATERMARK", "0")
	dir := t.TempDir()
	script := writeTestScript(t, dir, "provider-env", `#!/bin/sh
printf '%s' "${GOMAXPROCS-unset}" > "$HARNESS_ENV_CAPTURE"
printf '%s\n' '{"ok":true,"stop":"done","answer":"ok","text":"ok","settled":true,"deliverable":"ok","type":"result","result":"ok"}'
`)
	for _, name := range []string{ProviderCodeAF, ProviderAforge, ProviderClaudeCode, ProviderCodex, ProviderGemini, ProviderOpenCode, ProviderPi, ProviderOMP, ProviderCursor} {
		t.Run(name, func(t *testing.T) {
			provider, err := BuildProvider(name, script)
			require.NoError(t, err)
			for _, tc := range []struct{ name, value, want string }{
				{"default", "", "2"}, {"caller", "7", "7"},
			} {
				t.Run(tc.name, func(t *testing.T) {
					capture := filepath.Join(dir, name+"-"+tc.name)
					env := map[string]string{"HARNESS_ENV_CAPTURE": capture}
					if tc.value != "" {
						env["GOMAXPROCS"] = tc.value
					}
					_, err := provider.Execute(admissionContext(t), "hello", Options{Env: env, Timeout: 5})
					require.NoError(t, err)
					data, err := os.ReadFile(capture)
					require.NoError(t, err, "provider must actually launch its child")
					assert.Equal(t, tc.want, string(data))
				})
			}
		})
	}
	t.Run("doctor", func(t *testing.T) {
		capture := filepath.Join(dir, "doctor-env")
		t.Setenv("HARNESS_ENV_CAPTURE", capture)
		_, err := execVersionProbe(context.Background(), []string{script, "--version"})
		require.NoError(t, err)
		data, err := os.ReadFile(capture)
		require.NoError(t, err)
		assert.Equal(t, "2", string(data))
	})
	t.Run("OpenCode configuration environment", func(t *testing.T) {
		assert.Equal(t, "2", mergedProcessEnv(nil)["GOMAXPROCS"])
		assert.Equal(t, "4", mergedProcessEnv(map[string]string{"GOMAXPROCS": "4"})["GOMAXPROCS"])
	})
}
