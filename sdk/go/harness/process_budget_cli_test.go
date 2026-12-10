package harness

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func installTestAdmission(t *testing.T, a *processAdmission) {
	t.Helper()
	previous := childProcessAdmission
	childProcessAdmission = a
	t.Cleanup(func() { childProcessAdmission = previous })
	t.Setenv("AGENTFIELD_HARNESS_PID_WATERMARK", "70")
}

func TestCLIProcessBudgetTimeoutAndStatus(t *testing.T) {
	a, _, _, _ := admissionFixture(t)
	installTestAdmission(t, a)
	started := time.Now()
	a.poll = func(ctx context.Context) error {
		deadline, ok := ctx.Deadline()
		assert.True(t, ok, "the CLI timeout must include admission")
		assert.WithinDuration(t, started.Add(time.Second), deadline, 100*time.Millisecond)
		status := ProcessBudget()
		assert.Equal(t, ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 700, Waiting: 1}, status)
		return context.DeadlineExceeded // controlled clock expiry, no actual child
	}
	result, err := RunCLI(context.Background(), []string{"must-not-launch"}, nil, "", 1)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Nil(t, result)
	assert.Contains(t, err.Error(), "timed out waiting for process headroom")
	assert.Contains(t, err.Error(), "process budget=1000 in_use=700")
	assert.Zero(t, ProcessBudget().Waiting)
}

func TestEveryProviderProcessBudgetTimeout(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fixture is a POSIX shell script")
	}
	isolateCodeAF(t)
	a, _, _, _ := admissionFixture(t)
	installTestAdmission(t, a)
	a.poll = func(context.Context) error { return context.DeadlineExceeded }
	dir := t.TempDir()
	script := writeTestScript(t, dir, "must-not-launch", "#!/bin/sh\necho ran > \"$HARNESS_LAUNCHED\"\n")
	for _, name := range []string{ProviderCodeAF, ProviderAforge, ProviderClaudeCode, ProviderCodex, ProviderGemini, ProviderOpenCode, ProviderPi, ProviderOMP, ProviderCursor} {
		t.Run(name, func(t *testing.T) {
			provider, err := BuildProvider(name, script)
			require.NoError(t, err)
			launched := filepath.Join(dir, name)
			runner := NewRunner(Options{Provider: name})
			raw, err := runner.executeWithRetry(admissionContext(t), provider, "hello", Options{
				Provider: name, Env: map[string]string{"HARNESS_LAUNCHED": launched}, Timeout: 1, MaxRetries: 3,
			})
			require.NoError(t, err)
			require.NotNil(t, raw)
			assert.Equal(t, FailureTimeout, raw.FailureType)
			assert.Contains(t, raw.ErrorMessage, "timed out waiting for process headroom")
			assert.Contains(t, raw.ErrorMessage, "process budget=1000 in_use=700")
			_, err = os.Stat(launched)
			assert.True(t, os.IsNotExist(err), "must fail before launch")
		})
	}
}

func TestCodeAFBudgetDetailsSurviveOuterDeadline(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		t.Run(fmt.Sprint("legacy=", legacy), func(t *testing.T) {
			isolateCodeAF(t)
			p := stubCodeAF()
			p.resolveBinary = func(context.Context, string) (codeAFBinary, error) {
				return codeAFBinary{path: p.BinPath, legacy: legacy}, nil
			}
			p.runCLI = func(ctx context.Context, _ []string, _ map[string]string, _ string, _, _ int, _ []byte) (*CLIResult, error) {
				<-ctx.Done() // an actual call deadline, without sleeps-as-asserts
				return nil, &processBudgetWaitError{
					status: ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 700}, watermark: 70, cause: ctx.Err(),
				}
			}
			raw, err := p.Execute(context.Background(), "p", Options{Timeout: 1})
			require.NoError(t, err)
			require.NotNil(t, raw)
			assert.Equal(t, FailureTimeout, raw.FailureType)
			assert.Contains(t, raw.ErrorMessage, "timed out waiting for process headroom")
			assert.Contains(t, raw.ErrorMessage, "process budget=1000 in_use=700")
		})
	}
}

func TestCLIProcessBudgetOwnTimeout(t *testing.T) {
	a, _, _, _ := admissionFixture(t)
	installTestAdmission(t, a)
	polls := 0
	a.poll = func(ctx context.Context) error {
		polls++
		<-ctx.Done()
		return ctx.Err()
	}
	_, err := RunCLI(context.Background(), []string{"must-not-launch"}, nil, "", 1)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Contains(t, err.Error(), "timed out waiting for process headroom (process budget=1000 in_use=700 watermark=70%)")
	assert.Equal(t, 1, polls)
	assert.Zero(t, ProcessBudget().Waiting)
}
