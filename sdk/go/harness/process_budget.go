package harness

import (
	"context"
	"fmt"
	"log"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ProcessBudgetStatus is a point-in-time cgroup PID/thread budget and the number
// of calls queued for admission in this SDK process. Budget and InUse are zero
// when Known is false. It does not estimate future child thread growth.
type ProcessBudgetStatus struct {
	Known   bool
	Budget  int64
	InUse   int64
	Waiting int
}

// ProcessBudget returns the current process budget even when admission is
// disabled. Non-Linux systems and unreadable/unlimited cgroups report unknown.
// No background sampler or HTTP endpoint is started.
func ProcessBudget() ProcessBudgetStatus {
	return childProcessAdmission.status()
}

const processBudgetWaitMessage = "waiting for process headroom"

// maxProcessBudgetWait bounds the headroom wait of a call that has no deadline.
var maxProcessBudgetWait = 10 * time.Minute

type processBudgetWaitError struct {
	status    ProcessBudgetStatus
	watermark int
	cause     error
}

func (e *processBudgetWaitError) Error() string {
	action := "canceled"
	if e.cause == context.DeadlineExceeded {
		action = "timed out"
	}
	return fmt.Sprintf("harness %s %s (process budget=%d in_use=%d watermark=%d%%): %v",
		action, processBudgetWaitMessage, e.status.Budget, e.status.InUse, e.watermark, e.cause)
}

func (e *processBudgetWaitError) Unwrap() error { return e.cause }

func resolvePIDWatermark() int {
	value, err := strconv.Atoi(strings.TrimSpace(os.Getenv("AGENTFIELD_HARNESS_PID_WATERMARK")))
	if err != nil || value < 0 || value > 100 {
		return 70
	}
	return value
}

// A waiter holds its place until start returns, so FIFO applies to actual
// launches, including a newly arriving call when the budget has just dropped.
// Only the head polls; other waiters can still cancel immediately.
type processAdmission struct {
	mu    sync.Mutex
	queue []chan struct{}
	read  func() ProcessBudgetStatus
	poll  func(context.Context) error
	logf  func(string, ...any)
}

func newProcessAdmission(read func() ProcessBudgetStatus) *processAdmission {
	return &processAdmission{
		read: read,
		poll: func(ctx context.Context) error {
			timer := time.NewTimer(100 * time.Millisecond)
			defer timer.Stop()
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-timer.C:
				return nil
			}
		},
		logf: log.Printf,
	}
}

var childProcessAdmission = newProcessAdmission(readProcessBudget)

func (a *processAdmission) status() ProcessBudgetStatus {
	s := a.read()
	a.mu.Lock()
	s.Waiting = len(a.queue)
	a.mu.Unlock()
	return s
}

func (a *processAdmission) remove(turn chan struct{}) {
	a.mu.Lock()
	defer a.mu.Unlock()
	for i, item := range a.queue {
		if item == turn {
			copy(a.queue[i:], a.queue[i+1:])
			a.queue[len(a.queue)-1] = nil
			a.queue = a.queue[:len(a.queue)-1]
			if i == 0 && len(a.queue) > 0 {
				close(a.queue[0])
			}
			return
		}
	}
}

func (a *processAdmission) start(ctx context.Context, watermark int, start func() error) error {
	if watermark == 0 || !a.read().Known {
		return start()
	}
	// A call with no deadline still never waits for headroom forever: children
	// that hold PIDs (a stuck or idle one) may never let usage drop.
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, maxProcessBudgetWait)
		defer cancel()
	}
	turn := make(chan struct{})
	a.mu.Lock()
	queued := len(a.queue) > 0
	a.queue = append(a.queue, turn)
	if !queued {
		close(turn)
	}
	a.mu.Unlock()
	defer a.remove(turn)

	last := a.status()
	logged := false
	logWait := func() {
		if !logged {
			a.logf("harness %s: process_budget=%d in_use=%d waiting=%d watermark=%d%% known=%t",
				processBudgetWaitMessage, last.Budget, last.InUse, last.Waiting, watermark, last.Known)
			logged = true
		}
	}
	if queued {
		logWait()
	}
	waitError := func() error {
		return &processBudgetWaitError{status: last, watermark: watermark, cause: ctx.Err()}
	}
	select {
	case <-ctx.Done():
		return waitError()
	case <-turn:
	}
	for {
		if ctx.Err() != nil {
			return waitError()
		}
		last = a.status()
		if ctx.Err() != nil {
			return waitError()
		}
		if !last.Known || float64(last.InUse) < float64(last.Budget)*float64(watermark)/100 {
			err := start()
			if err != nil && logged && ctx.Err() != nil {
				return waitError()
			}
			return err
		}
		logWait()
		if err := a.poll(ctx); err != nil {
			return &processBudgetWaitError{status: last, watermark: watermark, cause: err}
		}
	}
}
