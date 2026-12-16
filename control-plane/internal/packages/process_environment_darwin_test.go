//go:build darwin

package packages

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"slices"
	"testing"
	"time"
)

// The shutdown budget reads the environment of a child agent process. On
// Darwin that goes through kern.procargs2; this pins the parser against a
// real child so a layout drift in the kernel buffer cannot silently drop the
// budget to its default.
func TestProcessEnvironmentReadsChildProcessOnDarwin(t *testing.T) {
	if value, ok := os.LookupEnv("AGENTFIELD_SHUTDOWN_BUDGET_CHILD"); ok && value == "1" {
		// The child: stay alive until the parent has read this process (its
		// cleanup kills and reaps it). Exiting at once would race the parent's
		// read and fail the test intermittently.
		time.Sleep(30 * time.Second)
		os.Exit(0)
	}

	// Re-exec the test binary as the child so the test needs no external tool.
	// The argv token AGENTFIELD_SHUTDOWN_TIMEOUT=999 must never be taken for an
	// environment entry: it would push the budget to 999s.
	child := exec.Command(os.Args[0], "-test.run=^TestProcessEnvironmentReadsChildProcessOnDarwin$", "-test.count=1")
	child.Args = append(child.Args, "AGENTFIELD_SHUTDOWN_TIMEOUT=999")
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
		// The sysctl may not answer for a moment after fork.
		time.Sleep(10 * time.Millisecond)
	}
	if len(environment) == 0 {
		t.Fatal("processEnvironment(child)=nil")
	}

	entry := InstalledPackage{Runtime: RuntimeInfo{PID: &pid}}
	if got := agentShutdownBudgetWith(entry, func(int) []string { return environment }); got != 7*time.Second {
		t.Fatalf("budget=%s, want 7s from child environment", got)
	}

	if !slices.Contains(environment, "AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space") {
		t.Fatalf("environment=%q, want an entry exactly equal to %q", environment, "AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space")
	}
}

// buildProcArgs2 hand-builds a kern.procargs2 buffer: 4-byte little-endian
// argc, exec path + NUL, NUL padding, argv entries + NUL, envp entries + NUL
// and, when trailingEmpty is set, the empty string that terminates envp.
// padding controls the number of NUL bytes between the exec path and argv.
func buildProcArgs2(argc uint32, execPath string, padding int, argv, envp []string, trailingEmpty bool) []byte {
	var buf []byte
	var head [4]byte
	binary.LittleEndian.PutUint32(head[:], argc)
	buf = append(buf, head[:]...)
	buf = append(buf, execPath...)
	buf = append(buf, 0)
	buf = append(buf, make([]byte, padding)...)
	for _, arg := range argv {
		buf = append(buf, arg...)
		buf = append(buf, 0)
	}
	for _, entry := range envp {
		buf = append(buf, entry...)
		buf = append(buf, 0)
	}
	if trailingEmpty {
		buf = append(buf, 0)
	}
	return buf
}

func TestProcessEnvironmentParseProcArgs2_Cases(t *testing.T) {
	tests := []struct {
		name          string
		argc          uint32
		execPath      string
		padding       int
		argv          []string
		envp          []string
		trailingEmpty bool
		want          []string
	}{
		{
			name:          "value with spaces kept intact",
			argc:          2,
			execPath:      "/usr/local/bin/agent",
			padding:       5,
			argv:          []string{"agent", "--port=8001"},
			envp:          []string{"AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space", "AGENTFIELD_SHUTDOWN_TIMEOUT=7"},
			trailingEmpty: true,
			want:          []string{"AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space", "AGENTFIELD_SHUTDOWN_TIMEOUT=7"},
		},
		{
			name:          "value ending in a backslash does not swallow the next variable",
			argc:          1,
			execPath:      "/bin/agent",
			padding:       3,
			argv:          []string{"agent"},
			envp:          []string{"NOTE=trailing\\", "AGENTFIELD_SHUTDOWN_TIMEOUT=7"},
			trailingEmpty: true,
			want:          []string{"NOTE=trailing\\", "AGENTFIELD_SHUTDOWN_TIMEOUT=7"},
		},
		{
			name:          "argv token that looks like a variable is not environment",
			argc:          3,
			execPath:      "/usr/local/bin/agent",
			padding:       1,
			argv:          []string{"agent", "--server=http://localhost:8080", "AGENTFIELD_SHUTDOWN_TIMEOUT=999"},
			envp:          []string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7"},
			trailingEmpty: true,
			want:          []string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7"},
		},
		{
			name:          "value containing an equals sign",
			argc:          1,
			execPath:      "/bin/agent",
			padding:       0,
			argv:          []string{"agent"},
			envp:          []string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7", "FORMULA=a=b=c"},
			trailingEmpty: true,
			want:          []string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7", "FORMULA=a=b=c"},
		},
		{
			name:          "no padding at all",
			argc:          1,
			execPath:      "/bin/agent",
			padding:       0,
			argv:          []string{"agent"},
			envp:          []string{"A=1"},
			trailingEmpty: true,
			want:          []string{"A=1"},
		},
		{
			name:          "empty environment yields nil",
			argc:          1,
			execPath:      "/bin/agent",
			padding:       2,
			argv:          []string{"agent"},
			envp:          nil,
			trailingEmpty: true,
			want:          nil,
		},
		{
			name:          "empty argv with environment only",
			argc:          0,
			execPath:      "/bin/agent",
			padding:       4,
			argv:          nil,
			envp:          []string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7", "OTHER=x"},
			trailingEmpty: true,
			want:          []string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7", "OTHER=x"},
		},
		{
			name:          "empty argv, no trailing empty string",
			argc:          0,
			execPath:      "/bin/agent",
			padding:       0,
			argv:          nil,
			envp:          []string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7"},
			trailingEmpty: false,
			want:          []string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7"},
		},
		{
			name:          "no trailing empty string, buffer ends after the last entry",
			argc:          1,
			execPath:      "/bin/agent",
			padding:       2,
			argv:          []string{"agent"},
			envp:          []string{"A=1", "AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space", "B=2"},
			trailingEmpty: false,
			want:          []string{"A=1", "AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space", "B=2"},
		},
		{
			name:          "entry after an empty string is not part of the environment",
			argc:          1,
			execPath:      "/bin/agent",
			padding:       0,
			argv:          []string{"agent"},
			envp:          []string{"A=1", "", "APPLE=not environment"},
			trailingEmpty: false,
			want:          []string{"A=1"},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			buf := buildProcArgs2(test.argc, test.execPath, test.padding, test.argv, test.envp, test.trailingEmpty)
			got := parseProcArgs2(buf)
			if !slices.Equal(got, test.want) {
				t.Fatalf("parseProcArgs2=%q, want %q", got, test.want)
			}
		})
	}
}

func TestProcessEnvironmentParseProcArgs2_ArgvTokenNeverLeaks(t *testing.T) {
	// The budget reads the first AGENTFIELD_SHUTDOWN_TIMEOUT entry; the argv
	// token would push it to 999s if the parser leaked argv into the result.
	buf := buildProcArgs2(2, "/usr/local/bin/agent", 7,
		[]string{"agent", "AGENTFIELD_SHUTDOWN_TIMEOUT=999"},
		[]string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7"}, true)

	environment := parseProcArgs2(buf)
	for _, item := range environment {
		if item == "AGENTFIELD_SHUTDOWN_TIMEOUT=999" {
			t.Fatalf("argv token leaked into environment: %q", environment)
		}
	}
	pid := 4242
	entry := InstalledPackage{Runtime: RuntimeInfo{PID: &pid}}
	if got := agentShutdownBudgetWith(entry, func(int) []string { return environment }); got != 7*time.Second {
		t.Fatalf("budget=%s, want 7s: argv token must not override the environment", got)
	}
}

func TestProcessEnvironmentParseProcArgs2_Malformed(t *testing.T) {
	full := buildProcArgs2(3, "/usr/local/bin/agent", 5,
		[]string{"agent", "run", "AGENTFIELD_SHUTDOWN_TIMEOUT=999"},
		[]string{"AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space", "AGENTFIELD_SHUTDOWN_TIMEOUT=7"}, true)
	execEnd := 4 + len("/usr/local/bin/agent") + 1
	argvEnd := execEnd + 5 + len("agent") + 1 + len("run") + 1 + len("AGENTFIELD_SHUTDOWN_TIMEOUT=999") + 1

	tests := []struct {
		name string
		buf  []byte
		want []string
	}{
		{name: "nil buffer", buf: nil, want: nil},
		{name: "empty buffer", buf: []byte{}, want: nil},
		{name: "3-byte buffer (argc does not fit)", buf: []byte{3, 0, 0}, want: nil},
		{name: "argc only, no exec path", buf: full[:4], want: nil},
		{name: "exec path without NUL", buf: full[:execEnd-1], want: nil},
		{name: "argc larger than the entries present", buf: buildProcArgs2(9, "/bin/agent", 0, []string{"agent"}, []string{"A=1"}, true), want: nil},
		{name: "argc over MaxInt32", buf: buildProcArgs2(uint32(math.MaxInt32)+1, "/bin/agent", 0, nil, []string{"A=1"}, true), want: nil},
		{name: "truncated inside argv entry", buf: full[:execEnd+5+len("agent")+1+2], want: nil},
		{name: "truncated inside the first env entry yields nothing", buf: full[:argvEnd+len("AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with sp")], want: nil},
		{name: "truncated inside second env entry keeps the first", buf: full[:argvEnd+len("AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space")+1+len("AGENTFIELD_SHUTDOWN_TIMEOUT=")], want: []string{"AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space"}},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := parseProcArgs2(test.buf)
			if !slices.Equal(got, test.want) {
				t.Fatalf("parseProcArgs2=%q, want %q", got, test.want)
			}
		})
	}
}

func TestProcessEnvironmentParseProcArgs2_TruncatedNeverPanics(t *testing.T) {
	// Every prefix of a well-formed buffer, and every prefix with its argc
	// bytes replaced by a large value, must parse without panicking.
	full := buildProcArgs2(2, "/usr/local/bin/agent", 3,
		[]string{"agent", "AGENTFIELD_SHUTDOWN_TIMEOUT=999"},
		[]string{"NOTE=trailing\\", "AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space", "AGENTFIELD_SHUTDOWN_TIMEOUT=7"}, true)

	for length := 0; length <= len(full); length++ {
		parseProcArgs2(full[:length])
		oversized := slices.Clone(full[:length])
		if len(oversized) >= 4 {
			binary.LittleEndian.PutUint32(oversized[:4], math.MaxInt32)
		}
		parseProcArgs2(oversized)
	}

	// Arbitrary bytes must not panic either.
	for _, b := range []byte{0, 1, '=', 'a', 0xFF} {
		parseProcArgs2(bytes.Repeat([]byte{b}, 64))
	}
}

func TestProcessEnvironmentParseProcArgs2_BudgetFromParsedEnvironment(t *testing.T) {
	// End to end through the parser: the same buffer the kernel would hand
	// back for a child that carries both a decoy argv token and a real value.
	buf := buildProcArgs2(2, "/usr/local/bin/agent", 5,
		[]string{"agent", "AGENTFIELD_SHUTDOWN_TIMEOUT=999"},
		[]string{"AGENTFIELD_SHUTDOWN_TIMEOUT=7", "AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space"}, true)

	pid := 4242
	entry := InstalledPackage{Runtime: RuntimeInfo{PID: &pid}}
	got := agentShutdownBudgetWith(entry, func(int) []string { return parseProcArgs2(buf) })
	if got != 7*time.Second {
		t.Fatalf("budget=%s, want 7s", got)
	}
	if !slices.Contains(parseProcArgs2(buf), "AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space") {
		t.Fatalf("environment=%q, want an entry exactly equal to %q", parseProcArgs2(buf), "AGENTFIELD_SHUTDOWN_BUDGET_MARKER=with space")
	}
}

// TestProcessEnvironmentParseProcArgs2_InvalidPids pins the processEnvironment
// guards that do not reach the sysctl.
func TestProcessEnvironmentParseProcArgs2_InvalidPids(t *testing.T) {
	for _, pid := range []int{0, -1} {
		if got := processEnvironment(pid); got != nil {
			t.Fatalf("processEnvironment(%d)=%q, want nil", pid, got)
		}
	}
	if got := processEnvironment(1 << 30); got != nil {
		t.Fatalf("processEnvironment(missing pid)=%q, want nil", got)
	}
	if got := processEnvironment(os.Getpid()); !slices.Equal(got, os.Environ()) {
		t.Fatalf("processEnvironment(self)=%q, want os.Environ()", got)
	}
}
