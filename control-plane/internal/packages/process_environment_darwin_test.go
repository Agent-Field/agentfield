//go:build darwin

package packages

import (
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

// The shutdown budget reads the environment of a child agent process. On
// Darwin that goes through `ps -E`; this pins the parser against a real
// child so a drift in ps output cannot silently drop the budget to its
// default.
func TestProcessEnvironmentReadsChildProcessOnDarwin(t *testing.T) {
	if value, ok := os.LookupEnv("AGENTFIELD_SHUTDOWN_BUDGET_CHILD"); ok && value == "1" {
		// The child: stay alive until the parent has read this process (its
		// cleanup kills and reaps it). Exiting at once would race the parent's
		// read and fail the test intermittently.
		time.Sleep(30 * time.Second)
		os.Exit(0)
	}

	// Re-exec the test binary as the child so the test needs no external tool.
	child := exec.Command(os.Args[0], "-test.run=^TestProcessEnvironmentReadsChildProcessOnDarwin$", "-test.count=1")
	child.Env = append(os.Environ(),
		"AGENTFIELD_SHUTDOWN_BUDGET_CHILD=1",
		"AGENTFIELD_SHUTDOWN_TIMEOUT=7",
		"AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space",
	)
	if err := child.Start(); err != nil {
		t.Fatalf("start child: %v", err)
	}
	defer func() { _ = child.Process.Kill(); _ = child.Wait() }()

	pid := child.Process.Pid
	var environment []string
	for attempt := 0; attempt < 50; attempt++ {
		if environment = processEnvironment(pid); len(environment) > 0 {
			break
		}
		// The process may not be visible to ps for a moment after fork.
		time.Sleep(10 * time.Millisecond)
	}
	if len(environment) == 0 {
		t.Fatal("processEnvironment(child)=nil")
	}

	entry := InstalledPackage{Runtime: RuntimeInfo{PID: &pid}}
	if got := agentShutdownBudgetWith(entry, func(int) []string { return environment }); got != 7*time.Second {
		t.Fatalf("budget=%s, want 7s from child environment", got)
	}

	found := false
	for _, item := range environment {
		if strings.HasPrefix(item, "AGENTFIELD_SHUTDOWN_BUDGET_MARKER=") {
			found = true
		}
	}
	if !found {
		t.Fatalf("marker variable missing from child environment (%d entries)", len(environment))
	}
}
