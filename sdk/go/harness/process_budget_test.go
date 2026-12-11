package harness

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCgroupProcessBudget(t *testing.T) {
	for _, tc := range []struct {
		name, membership, dir, max, current string
		known                               bool
	}{
		{"v2 root", "0::/\n", ".", "1000\n", "701\n", true},
		{"v2 nested own cgroup", "0::/kubepods.slice/pod/container\n", "kubepods.slice/pod/container", "1000", "701", true},
		{"v2 colon in name", "0::/pod:container\n", "pod:container", "1000", "701", true},
		{"v1", "4:cpu,cpuacct:/different\n7:pids:/pod/container\n", "pids/pod/container", "1000", "701", true},
		{"v1 combined controllers", "7:cpu,pids:/pod\n", "pids/pod", "1000", "701", true},
		{"hybrid fallback", "0::/unavailable\n7:pids:/pod\n", "pids/pod", "1000", "701", true},
		{"unlimited", "0::/pod\n", "pod", "max", "701", false},
		{"v1 unlimited", "7:pids:/pod\n", "pids/pod", "max", "701", false},
		{"missing max", "0::/pod\n", "pod", "", "701", false},
		{"missing current", "0::/pod\n", "pod", "1000", "", false},
		{"malformed max", "0::/pod\n", "pod", "garbage", "701", false},
		{"negative current", "0::/pod\n", "pod", "1000", "-1", false},
		{"zero limit", "0::/pod\n", "pod", "0", "0", false},
		{"overflow", "0::/pod\n", "pod", "999999999999999999999999", "701", false},
		{"wrong controller", "7:cpu:/pod\n", "pids/pod", "1000", "701", false},
		{"malformed membership", "garbage\n0::relative\n", "pod", "1000", "701", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			membership := filepath.Join(root, "membership")
			require.NoError(t, os.WriteFile(membership, []byte(tc.membership), 0o600))
			cgroup := filepath.Join(root, "cgroup")
			dir := filepath.Join(cgroup, filepath.FromSlash(tc.dir))
			require.NoError(t, os.MkdirAll(dir, 0o700))
			// A tempting mount-root limit must not substitute for the own cgroup.
			if tc.dir != "." {
				require.NoError(t, os.WriteFile(filepath.Join(cgroup, "pids.max"), []byte("42"), 0o600))
				require.NoError(t, os.WriteFile(filepath.Join(cgroup, "pids.current"), []byte("41"), 0o600))
			}
			for name, content := range map[string]string{"pids.max": tc.max, "pids.current": tc.current} {
				if content != "" {
					require.NoError(t, os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600))
				}
			}
			got := readCgroupProcessBudget(membership, cgroup)
			assert.Equal(t, tc.known, got.Known)
			if tc.known {
				assert.Equal(t, int64(1000), got.Budget)
				assert.Equal(t, int64(701), got.InUse)
			} else {
				assert.Zero(t, got.Budget)
				assert.Zero(t, got.InUse)
			}
		})
	}
	t.Run("missing membership", func(t *testing.T) {
		assert.Equal(t, ProcessBudgetStatus{}, readCgroupProcessBudget(filepath.Join(t.TempDir(), "missing"), t.TempDir()))
	})
	t.Run("unreadable files", func(t *testing.T) {
		root := t.TempDir()
		membership := filepath.Join(root, "membership")
		require.NoError(t, os.WriteFile(membership, []byte("0::/\n"), 0o600))
		// A directory is unreadable as a control file even when tests run as root.
		require.NoError(t, os.Mkdir(filepath.Join(root, "pids.max"), 0o700))
		require.NoError(t, os.WriteFile(filepath.Join(root, "pids.current"), []byte("1"), 0o600))
		assert.False(t, readCgroupProcessBudget(membership, root).Known)
	})
}

func TestResolvePIDWatermark(t *testing.T) {
	for _, tc := range []struct {
		value string
		want  int
	}{
		{"", 70}, {"70", 70}, {" 80 ", 80}, {"0", 0}, {"100", 100},
		{"-1", 70}, {"101", 70}, {"off", 70}, {"NaN", 70}, {"0.7", 70},
	} {
		t.Run(tc.value, func(t *testing.T) {
			t.Setenv("AGENTFIELD_HARNESS_PID_WATERMARK", tc.value)
			assert.Equal(t, tc.want, resolvePIDWatermark())
		})
	}
}

// fakeAdmissionClock advances only when a test sends a tick. Poll notifications
// and log notifications establish ordering; time is never used as an assertion.
type fakeAdmissionClock struct {
	ticks   chan struct{}
	polling chan struct{}
}

func (c *fakeAdmissionClock) poll(ctx context.Context) error {
	c.polling <- struct{}{}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-c.ticks:
		return nil
	}
}

type fakeProcessBudget struct {
	mu    sync.Mutex
	value ProcessBudgetStatus
}

func (b *fakeProcessBudget) read() ProcessBudgetStatus {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.value
}
func (b *fakeProcessBudget) set(value ProcessBudgetStatus) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.value = value
}

func admissionFixture(t *testing.T) (*processAdmission, *fakeProcessBudget, *fakeAdmissionClock, chan string) {
	t.Helper()
	budget := &fakeProcessBudget{value: ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 700}}
	clock := &fakeAdmissionClock{ticks: make(chan struct{}, 16), polling: make(chan struct{}, 16)}
	logs := make(chan string, 16)
	a := newProcessAdmission(budget.read)
	a.poll = clock.poll
	a.logf = func(format string, args ...any) { logs <- fmt.Sprintf(format, args...) }
	return a, budget, clock, logs
}

func budgetReceive[T any](t *testing.T, ch <-chan T) T {
	t.Helper()
	select {
	case value := <-ch:
		return value
	case <-time.After(5 * time.Second):
		t.Fatal("admission test did not progress")
		var zero T
		return zero
	}
}

func admissionContext(t *testing.T) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	t.Cleanup(cancel)
	return ctx
}

func TestProcessAdmissionImmediate(t *testing.T) {
	for _, tc := range []struct {
		name      string
		status    ProcessBudgetStatus
		watermark int
	}{
		{"below", ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 699}, 70},
		{"unknown", ProcessBudgetStatus{}, 70},
		{"disabled", ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 1000}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := newProcessAdmission(func() ProcessBudgetStatus { return tc.status })
			a.poll = func(context.Context) error { t.Fatal("unexpected wait"); return nil }
			a.logf = func(string, ...any) { t.Fatal("unexpected wait log") }
			started := false
			sentinel := fmt.Errorf("launch failure")
			err := a.start(admissionContext(t), tc.watermark, func() error { started = true; return sentinel })
			assert.True(t, started)
			assert.ErrorIs(t, err, sentinel)
			assert.Zero(t, a.status().Waiting)
		})
	}
}

func TestProcessAdmissionWaitAndRelease(t *testing.T) {
	for _, unknown := range []bool{false, true} {
		t.Run(fmt.Sprint("unknown=", unknown), func(t *testing.T) {
			a, budget, clock, logs := admissionFixture(t)
			ctx := admissionContext(t)
			done := make(chan error, 1)
			started := make(chan struct{}, 1)
			go func() { done <- a.start(ctx, 70, func() error { started <- struct{}{}; return nil }) }()
			message := budgetReceive(t, logs)
			assert.Contains(t, message, "waiting for process headroom")
			assert.Contains(t, message, "process_budget=1000 in_use=700 waiting=1 watermark=70%")
			budgetReceive(t, clock.polling)
			assert.Equal(t, 1, a.status().Waiting)
			// Tick once while still full: there must be no second wait log.
			clock.ticks <- struct{}{}
			budgetReceive(t, clock.polling)
			assert.Empty(t, logs)
			assert.Empty(t, started)
			budget.set(ProcessBudgetStatus{Known: !unknown, Budget: 1000, InUse: 699})
			clock.ticks <- struct{}{}
			require.NoError(t, budgetReceive(t, done))
			budgetReceive(t, started)
			assert.Zero(t, a.status().Waiting)
			assert.Empty(t, logs)
		})
	}
}

func TestProcessAdmissionCancellationAndDeadline(t *testing.T) {
	for _, cause := range []error{context.Canceled, context.DeadlineExceeded} {
		t.Run(cause.Error(), func(t *testing.T) {
			a, _, clock, _ := admissionFixture(t)
			ctx, cancel := context.WithCancel(admissionContext(t))
			defer cancel()
			// The injected clock delivers the deadline without a wall-clock wait.
			if cause == context.DeadlineExceeded {
				a.poll = func(ctx context.Context) error { clock.polling <- struct{}{}; <-clock.ticks; return cause }
			}
			done := make(chan error, 1)
			go func() { done <- a.start(ctx, 70, func() error { return fmt.Errorf("must not start") }) }()
			budgetReceive(t, clock.polling)
			if cause == context.Canceled {
				cancel()
			} else {
				clock.ticks <- struct{}{}
			}
			err := budgetReceive(t, done)
			require.ErrorIs(t, err, cause)
			assert.Contains(t, err.Error(), "waiting for process headroom (process budget=1000 in_use=700 watermark=70%)")
			if cause == context.DeadlineExceeded {
				assert.Contains(t, err.Error(), "timed out")
			}
			assert.Zero(t, a.status().Waiting)
			assert.False(t, isTransient(err.Error()))
		})
	}
}

func TestProcessAdmissionFIFOAndCanceledWaiter(t *testing.T) {
	a, budget, clock, logs := admissionFixture(t)
	ctx := admissionContext(t)
	started := make(chan int, 8)
	release := make(chan struct{}, 8)
	done := make(chan error, 8)
	launch := func(id int, ctx context.Context) {
		go func() {
			done <- a.start(ctx, 70, func() error {
				started <- id
				select {
				case <-release:
					return nil
				case <-ctx.Done():
					return ctx.Err()
				}
			})
		}()
	}
	launch(0, ctx)
	budgetReceive(t, clock.polling)
	budgetReceive(t, logs)
	canceled, cancel := context.WithCancel(ctx)
	launch(1, canceled)
	budgetReceive(t, logs) // waiter 1 is in the queue
	launch(2, ctx)
	budgetReceive(t, logs)
	cancel()
	require.ErrorIs(t, budgetReceive(t, done), context.Canceled)
	assert.Equal(t, 2, a.status().Waiting)
	budget.set(ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 10})
	clock.ticks <- struct{}{}
	assert.Equal(t, 0, budgetReceive(t, started))
	// New arrivals cannot overtake a queued waiter, even below the watermark.
	launch(3, ctx)
	budgetReceive(t, logs)
	release <- struct{}{}
	assert.Equal(t, 2, budgetReceive(t, started))
	release <- struct{}{}
	assert.Equal(t, 3, budgetReceive(t, started))
	release <- struct{}{}
	for i := 0; i < 3; i++ {
		require.NoError(t, budgetReceive(t, done))
	}
	assert.Zero(t, a.status().Waiting)
}

func TestProcessAdmissionCanceledHeadReleasesNext(t *testing.T) {
	a, budget, clock, logs := admissionFixture(t)
	ctx := admissionContext(t)
	head, cancel := context.WithCancel(ctx)
	defer cancel()
	done := make(chan error, 2)
	go func() { done <- a.start(head, 70, func() error { panic("canceled head started") }) }()
	budgetReceive(t, clock.polling)
	budgetReceive(t, logs)
	go func() { done <- a.start(ctx, 70, func() error { return nil }) }()
	budgetReceive(t, logs)
	budget.set(ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 1})
	cancel()
	first, second := budgetReceive(t, done), budgetReceive(t, done)
	if first == nil {
		assert.ErrorIs(t, second, context.Canceled)
	} else {
		assert.ErrorIs(t, first, context.Canceled)
		assert.NoError(t, second)
	}
	assert.Zero(t, a.status().Waiting)
}

func TestProcessAdmissionRechecksAfterLaunch(t *testing.T) {
	a, budget, clock, logs := admissionFixture(t)
	ctx := admissionContext(t)
	firstDone, secondDone := make(chan error, 1), make(chan error, 1)
	go func() {
		firstDone <- a.start(ctx, 70, func() error {
			// Simulate a child consuming more threads as soon as it starts.
			budget.set(ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 800})
			return nil
		})
	}()
	budgetReceive(t, clock.polling)
	budgetReceive(t, logs)
	go func() { secondDone <- a.start(ctx, 70, func() error { return nil }) }()
	budgetReceive(t, logs)
	budget.set(ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 600})
	clock.ticks <- struct{}{}
	require.NoError(t, budgetReceive(t, firstDone))
	budgetReceive(t, clock.polling) // second re-read the usage instead of launching
	assert.Empty(t, secondDone)
	budget.set(ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 600})
	clock.ticks <- struct{}{}
	require.NoError(t, budgetReceive(t, secondDone))
}

func TestProcessAdmissionWithoutDeadlineIsBounded(t *testing.T) {
	previous := maxProcessBudgetWait
	maxProcessBudgetWait = 50 * time.Millisecond
	t.Cleanup(func() { maxProcessBudgetWait = previous })
	a := newProcessAdmission(func() ProcessBudgetStatus { return ProcessBudgetStatus{Known: true, Budget: 1000, InUse: 900} })
	a.logf = func(string, ...any) {}
	done := make(chan error, 1)
	// No deadline on the call: the headroom wait still ends, as a timeout that says why.
	go func() {
		done <- a.start(context.Background(), 70, func() error { return fmt.Errorf("must not start") })
	}()
	err := budgetReceive(t, done)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Contains(t, err.Error(), "timed out waiting for process headroom")
	assert.Zero(t, a.status().Waiting)
}
