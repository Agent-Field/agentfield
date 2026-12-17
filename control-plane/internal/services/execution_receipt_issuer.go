package services

import (
	"context"
	"strings"
	"sync"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

const (
	defaultReceiptIssuerWorkers        = 2
	defaultReceiptIssuerMaxAttempts    = 10
	defaultReceiptIssuerRetryBaseDelay = 1 * time.Second
	defaultReceiptIssuerRetryMaxDelay  = 2 * time.Minute
	defaultReceiptIssuerMaxQueueSize   = 4096
	defaultReceiptIssuerStopTimeout    = 5 * time.Second
	defaultReceiptIssuerSweepInterval  = 5 * time.Minute
	defaultReceiptIssuerSweepLookback  = 7 * 24 * time.Hour
	defaultReceiptIssuerSweepBatchSize = 500
	// defaultReceiptIssuerStopJoinTimeout bounds the final wait for workers to
	// exit after StopTimeout has already cancelled their context.
	defaultReceiptIssuerStopJoinTimeout = 2 * time.Second
	// maxReceiptSweepGivenUpIDs bounds the in-memory negative cache of
	// execution ids that used up their attempts; the oldest are dropped first.
	maxReceiptSweepGivenUpIDs = 10000
	// receiptSweepGivenUpTTL is how long the sweep skips an execution id that
	// used up its attempts. It is short on purpose: attempts can be used up by
	// a passing outage (DID or database down for a few minutes), and those
	// receipts must still be issued without waiting for a restart. A
	// permanently unissuable id costs one round of attempts per TTL.
	receiptSweepGivenUpTTL = time.Hour
)

// receiptGivenUp is one negative-cache entry: an execution id the issuer
// stopped retrying, and when it did, so later sweeps skip it until
// receiptSweepGivenUpTTL has passed since then.
type receiptGivenUp struct {
	executionID string
	givenUpAt   time.Time
}

// executionTerminalHookRegistrar is implemented by storage backends that emit
// callbacks whenever an execution record commits a transition to terminal status.
type executionTerminalHookRegistrar interface {
	RegisterExecutionTerminalHook(fn func(executionID string)) func()
}

// executionReceiptSweepStore is implemented by storage backends that can find
// recent terminal executions missing an execution receipt via an indexed query.
type executionReceiptSweepStore interface {
	ListTerminalExecutionsWithoutReceipts(ctx context.Context, since time.Time, limit int) ([]string, error)
}

// executionReceiptSweepPager is implemented by storage backends whose sweep
// query can resume after a keyset cursor, so the issuer can page past
// executions it has given up on instead of re-reading the newest rows.
type executionReceiptSweepPager interface {
	ListTerminalExecutionsWithoutReceiptsPage(ctx context.Context, since time.Time, limit int, cursor *storage.ReceiptSweepCursor) ([]string, *storage.ReceiptSweepCursor, error)
}

// ExecutionReceiptIssuerConfig tunes the asynchronous execution receipt issuer.
type ExecutionReceiptIssuerConfig struct {
	Workers         int
	MaxAttempts     int
	RetryBaseDelay  time.Duration
	RetryMaxDelay   time.Duration
	MaxQueueSize    int
	StopTimeout     time.Duration
	StopJoinTimeout time.Duration
	SweepInterval   time.Duration
	SweepLookback   time.Duration
	SweepBatchSize  int
	DisableSweep    bool
	// IssueFn overrides VCService.IssueExecutionReceipt when non-nil (for tests).
	IssueFn func(ctx context.Context, executionID string) (*types.ExecutionVC, error)
}

type receiptTask struct {
	executionID string
	attempt     int
}

// ExecutionReceiptIssuer listens for executions reaching a terminal status,
// periodically sweeps recent terminal executions missing receipts, and issues
// execution receipts asynchronously with bounded queuing and multi-minute retry
// backoff so receipt issuance never blocks or fails the execution path.
type ExecutionReceiptIssuer struct {
	vcService      *VCService
	store          storage.StorageProvider
	workers        int
	maxAttempts    int
	retryBaseDelay time.Duration
	retryMaxDelay  time.Duration
	maxQueueSize   int
	stopTimeout    time.Duration
	stopJoinWait   time.Duration
	sweepInterval  time.Duration
	sweepLookback  time.Duration
	sweepBatchSize int
	disableSweep   bool
	issueFn        func(ctx context.Context, executionID string) (*types.ExecutionVC, error)

	mu          sync.Mutex
	started     bool
	draining    bool
	stopped     bool
	queue       []receiptTask
	pending     map[string]struct{}
	retryTimers map[string]*time.Timer
	// givenUp is the bounded negative cache of execution ids that used up
	// their attempts (oldest first); givenUpAt indexes it by id. Sweeps skip
	// these ids until receiptSweepGivenUpTTL has passed since they were given up.
	givenUp   []receiptGivenUp
	givenUpAt map[string]time.Time
	// sweepCursor is the keyset position of the last row the previous sweep
	// page returned; nil means the next sweep starts from the newest row.
	sweepCursor *storage.ReceiptSweepCursor
	wakeCh      chan struct{}
	drainCh     chan struct{}
	unregister  func()
	cancelWork  context.CancelFunc
	cancelSweep context.CancelFunc
	wg          sync.WaitGroup
}

// NewExecutionReceiptIssuer constructs an ExecutionReceiptIssuer with sane defaults.
func NewExecutionReceiptIssuer(vcService *VCService, store storage.StorageProvider, cfg ExecutionReceiptIssuerConfig) *ExecutionReceiptIssuer {
	workers := cfg.Workers
	if workers <= 0 {
		workers = defaultReceiptIssuerWorkers
	}
	maxAttempts := cfg.MaxAttempts
	if maxAttempts <= 0 {
		maxAttempts = defaultReceiptIssuerMaxAttempts
	}
	retryBase := cfg.RetryBaseDelay
	if retryBase <= 0 {
		retryBase = defaultReceiptIssuerRetryBaseDelay
	}
	retryMax := cfg.RetryMaxDelay
	if retryMax <= 0 {
		retryMax = defaultReceiptIssuerRetryMaxDelay
	}
	if retryMax < retryBase {
		retryMax = retryBase
	}
	maxQueue := cfg.MaxQueueSize
	if maxQueue <= 0 {
		maxQueue = defaultReceiptIssuerMaxQueueSize
	}
	stopTimeout := cfg.StopTimeout
	if stopTimeout <= 0 {
		stopTimeout = defaultReceiptIssuerStopTimeout
	}
	stopJoinWait := cfg.StopJoinTimeout
	if stopJoinWait <= 0 {
		stopJoinWait = defaultReceiptIssuerStopJoinTimeout
	}
	sweepInterval := cfg.SweepInterval
	if sweepInterval <= 0 {
		sweepInterval = defaultReceiptIssuerSweepInterval
	}
	sweepLookback := cfg.SweepLookback
	if sweepLookback <= 0 {
		sweepLookback = defaultReceiptIssuerSweepLookback
	}
	sweepBatchSize := cfg.SweepBatchSize
	if sweepBatchSize <= 0 {
		sweepBatchSize = defaultReceiptIssuerSweepBatchSize
	}
	issueFn := cfg.IssueFn
	if issueFn == nil && vcService != nil {
		issueFn = vcService.IssueExecutionReceipt
	}

	return &ExecutionReceiptIssuer{
		vcService:      vcService,
		store:          store,
		workers:        workers,
		maxAttempts:    maxAttempts,
		retryBaseDelay: retryBase,
		retryMaxDelay:  retryMax,
		maxQueueSize:   maxQueue,
		stopTimeout:    stopTimeout,
		stopJoinWait:   stopJoinWait,
		sweepInterval:  sweepInterval,
		sweepLookback:  sweepLookback,
		sweepBatchSize: sweepBatchSize,
		disableSweep:   cfg.DisableSweep,
		issueFn:        issueFn,
		pending:        make(map[string]struct{}),
		retryTimers:    make(map[string]*time.Timer),
		givenUpAt:      make(map[string]time.Time),
		wakeCh:         make(chan struct{}, 1),
	}
}

// Start registers the terminal-execution hook on storage, starts background
// worker goroutines, and starts the startup + periodic reconciler sweep.
// Calling Start more than once without Stop is a no-op.
func (i *ExecutionReceiptIssuer) Start(ctx context.Context) {
	if i == nil {
		return
	}
	i.mu.Lock()
	if i.started {
		i.mu.Unlock()
		return
	}
	if ctx == nil {
		ctx = context.Background()
	}
	workCtx, cancelWork := context.WithCancel(ctx)
	sweepCtx, cancelSweep := context.WithCancel(workCtx)
	drainCh := make(chan struct{})

	i.started = true
	i.draining = false
	i.stopped = false
	i.drainCh = drainCh
	i.cancelWork = cancelWork
	i.cancelSweep = cancelSweep

	if registrar, ok := i.store.(executionTerminalHookRegistrar); ok {
		i.unregister = registrar.RegisterExecutionTerminalHook(i.Enqueue)
	}

	for w := 0; w < i.workers; w++ {
		i.wg.Add(1)
		go i.worker(workCtx, drainCh)
	}
	if !i.disableSweep {
		i.wg.Add(1)
		go i.sweepLoop(sweepCtx)
	}
	i.mu.Unlock()
}

// QueueDepth returns the current number of executions waiting in the queue.
func (i *ExecutionReceiptIssuer) QueueDepth() int {
	if i == nil {
		return 0
	}
	i.mu.Lock()
	defer i.mu.Unlock()
	return len(i.queue)
}

// Enqueue schedules an execution for asynchronous receipt issuance. It never
// blocks or fails the caller; when the queue is full it drops the item with a
// Warn log so the periodic sweep can catch up later.
func (i *ExecutionReceiptIssuer) Enqueue(executionID string) {
	i.enqueue(executionID)
}

func (i *ExecutionReceiptIssuer) enqueue(executionID string) bool {
	if i == nil {
		return false
	}
	executionID = strings.TrimSpace(executionID)
	if executionID == "" {
		return false
	}
	if i.vcService != nil && (!i.vcService.IsExecutionVCEnabled() || !i.vcService.ShouldPersistExecutionVC()) {
		return false
	}

	i.mu.Lock()
	if i.stopped || i.draining {
		i.mu.Unlock()
		return false
	}
	if _, exists := i.pending[executionID]; exists {
		i.mu.Unlock()
		return true
	}
	if len(i.queue) >= i.maxQueueSize {
		depth := len(i.queue)
		maxQueue := i.maxQueueSize
		i.mu.Unlock()
		logger.Logger.Warn().
			Str("execution_id", executionID).
			Int("queue_depth", depth).
			Int("max_queue_size", maxQueue).
			Msg("Execution receipt issuer queue full; dropping execution for sweep recovery")
		return false
	}
	i.pending[executionID] = struct{}{}
	i.queue = append(i.queue, receiptTask{executionID: executionID, attempt: 1})
	recordExecutionReceiptQueueDepth(len(i.queue))
	i.mu.Unlock()

	select {
	case i.wakeCh <- struct{}{}:
	default:
	}
	return true
}

// Stop unregisters the storage hook, stops the periodic sweep and pending retry
// timers, drains queued receipts within the configured StopTimeout bound, and
// then cancels any remaining work and waits at most StopJoinTimeout more for
// the workers to exit, so shutdown never hangs even if an issue call ignores
// its context. Whatever remains undrained is picked up by the startup sweep
// on the next boot.
func (i *ExecutionReceiptIssuer) Stop() {
	if i == nil {
		return
	}
	i.mu.Lock()
	if !i.started {
		i.stopped = true
		i.draining = true
		i.stopRetryTimersLocked()
		i.queue = nil
		clear(i.pending)
		recordExecutionReceiptQueueDepth(0)
		i.mu.Unlock()
		return
	}
	i.started = false
	i.draining = true
	i.stopped = true
	unregister := i.unregister
	i.unregister = nil
	cancelSweep := i.cancelSweep
	i.cancelSweep = nil
	cancelWork := i.cancelWork
	i.cancelWork = nil
	drainCh := i.drainCh
	i.drainCh = nil
	i.stopRetryTimersLocked()
	i.mu.Unlock()

	if unregister != nil {
		unregister()
	}
	if cancelSweep != nil {
		cancelSweep()
	}
	if drainCh != nil {
		close(drainCh)
	}

	done := make(chan struct{})
	go func() {
		i.wg.Wait()
		close(done)
	}()

	timer := time.NewTimer(i.stopTimeout)
	defer timer.Stop()

	select {
	case <-done:
		if cancelWork != nil {
			cancelWork()
		}
	case <-timer.C:
		if cancelWork != nil {
			cancelWork()
		}
		// The drain bound expired and work is cancelled; bound the final join
		// too, since an issue call that ignores its context would otherwise
		// hold shutdown until it returns.
		joinTimer := time.NewTimer(i.stopJoinWait)
		select {
		case <-done:
			joinTimer.Stop()
		case <-joinTimer.C:
			logger.Logger.Warn().
				Dur("stop_timeout", i.stopTimeout).
				Dur("join_timeout", i.stopJoinWait).
				Msg("Execution receipt issuer workers did not exit after stop timeout; abandoning them")
		}
	}

	i.mu.Lock()
	remaining := len(i.queue)
	i.queue = nil
	clear(i.pending)
	i.stopRetryTimersLocked()
	recordExecutionReceiptQueueDepth(0)
	i.mu.Unlock()

	if remaining > 0 {
		logger.Logger.Warn().
			Int("undrained_receipts", remaining).
			Dur("stop_timeout", i.stopTimeout).
			Msg("Execution receipt issuer stop timeout reached; remaining executions will be recovered by sweep")
	}
}

func (i *ExecutionReceiptIssuer) stopRetryTimersLocked() {
	for id, timer := range i.retryTimers {
		timer.Stop()
		delete(i.retryTimers, id)
		delete(i.pending, id)
	}
}

func (i *ExecutionReceiptIssuer) popNext() (receiptTask, bool) {
	i.mu.Lock()
	defer i.mu.Unlock()
	if len(i.queue) == 0 {
		return receiptTask{}, false
	}
	task := i.queue[0]
	i.queue = i.queue[1:]
	recordExecutionReceiptQueueDepth(len(i.queue))
	return task, true
}

func (i *ExecutionReceiptIssuer) worker(workCtx context.Context, drainCh <-chan struct{}) {
	defer i.wg.Done()
	for {
		if workCtx.Err() != nil {
			return
		}
		if task, ok := i.popNext(); ok {
			i.processTask(workCtx, task)
			continue
		}
		select {
		case <-workCtx.Done():
			return
		case <-drainCh:
			if task, ok := i.popNext(); ok {
				i.processTask(workCtx, task)
				continue
			}
			return
		case <-i.wakeCh:
		}
	}
}

func (i *ExecutionReceiptIssuer) processTask(ctx context.Context, task receiptTask) {
	if i.issueFn == nil {
		i.clearPending(task.executionID)
		return
	}
	if i.vcService != nil && (!i.vcService.IsExecutionVCEnabled() || !i.vcService.ShouldPersistExecutionVC()) {
		i.clearPending(task.executionID)
		return
	}
	if ctx.Err() != nil {
		i.clearPending(task.executionID)
		return
	}

	_, err := i.issueFn(ctx, task.executionID)
	if err == nil {
		i.clearPending(task.executionID)
		return
	}

	// Attempts before the last one log at Debug; only giving up logs a Warn,
	// so an execution that can never be issued does not spam the log while
	// the sweep keeps finding it.
	gaveUp := task.attempt >= i.maxAttempts && ctx.Err() == nil
	logEvent := logger.Logger.Debug()
	if gaveUp {
		logEvent = logger.Logger.Warn()
	}
	logEvent.
		Err(err).
		Str("execution_id", task.executionID).
		Int("attempt", task.attempt).
		Int("max_attempts", i.maxAttempts).
		Bool("gave_up", gaveUp).
		Msg("Failed to issue execution receipt")

	if task.attempt >= i.maxAttempts || ctx.Err() != nil {
		i.clearPending(task.executionID)
		if gaveUp {
			i.markGivenUp(task.executionID, time.Now().UTC())
		}
		return
	}

	delay := i.retryDelay(task.attempt)
	i.scheduleRetry(task.executionID, task.attempt+1, delay)
}

func (i *ExecutionReceiptIssuer) clearPending(executionID string) {
	i.mu.Lock()
	delete(i.pending, executionID)
	i.mu.Unlock()
}

// markGivenUp records an execution id that used up its attempts in the
// negative cache, dropping the oldest entries once the cache holds
// maxReceiptSweepGivenUpIDs ids.
func (i *ExecutionReceiptIssuer) markGivenUp(executionID string, now time.Time) {
	i.mu.Lock()
	defer i.mu.Unlock()
	if _, exists := i.givenUpAt[executionID]; exists {
		return
	}
	i.givenUp = append(i.givenUp, receiptGivenUp{executionID: executionID, givenUpAt: now})
	i.givenUpAt[executionID] = now
	for len(i.givenUp) > maxReceiptSweepGivenUpIDs {
		oldest := i.givenUp[0]
		i.givenUp = i.givenUp[1:]
		delete(i.givenUpAt, oldest.executionID)
	}
}

// isGivenUp reports whether the negative cache holds executionID. Entries
// older than the cache TTL (receiptSweepGivenUpTTL, or the sweep lookback if
// shorter) are expired as they pass the head of the queue.
func (i *ExecutionReceiptIssuer) isGivenUp(executionID string, now time.Time) bool {
	i.mu.Lock()
	defer i.mu.Unlock()
	ttl := receiptSweepGivenUpTTL
	if i.sweepLookback > 0 && i.sweepLookback < ttl {
		ttl = i.sweepLookback
	}
	for len(i.givenUp) > 0 && now.Sub(i.givenUp[0].givenUpAt) >= ttl {
		oldest := i.givenUp[0]
		i.givenUp = i.givenUp[1:]
		delete(i.givenUpAt, oldest.executionID)
	}
	_, exists := i.givenUpAt[executionID]
	return exists
}

// takeSweepCursor returns the keyset position the next sweep page resumes
// from and clears it, so a failed or interrupted sweep restarts from the top.
func (i *ExecutionReceiptIssuer) takeSweepCursor() *storage.ReceiptSweepCursor {
	i.mu.Lock()
	defer i.mu.Unlock()
	cursor := i.sweepCursor
	i.sweepCursor = nil
	return cursor
}

// saveSweepCursor remembers where the sweep stopped so the next one continues
// past it; a nil cursor means wrap to the newest row.
func (i *ExecutionReceiptIssuer) saveSweepCursor(cursor *storage.ReceiptSweepCursor) {
	i.mu.Lock()
	defer i.mu.Unlock()
	i.sweepCursor = cursor
}

// retryDelay computes the exponential backoff delay after the given 1-based attempt,
// capped at retryMaxDelay.
func (i *ExecutionReceiptIssuer) retryDelay(attempt int) time.Duration {
	delay := i.retryBaseDelay
	for step := 1; step < attempt; step++ {
		if delay >= i.retryMaxDelay/2 {
			return i.retryMaxDelay
		}
		delay *= 2
	}
	if delay > i.retryMaxDelay {
		return i.retryMaxDelay
	}
	return delay
}

func (i *ExecutionReceiptIssuer) scheduleRetry(executionID string, nextAttempt int, delay time.Duration) {
	i.mu.Lock()
	if i.stopped || i.draining {
		delete(i.pending, executionID)
		i.mu.Unlock()
		return
	}
	if prev, ok := i.retryTimers[executionID]; ok {
		prev.Stop()
	}
	i.retryTimers[executionID] = time.AfterFunc(delay, func() {
		i.requeueRetry(executionID, nextAttempt)
	})
	i.mu.Unlock()
}

func (i *ExecutionReceiptIssuer) requeueRetry(executionID string, nextAttempt int) {
	i.mu.Lock()
	delete(i.retryTimers, executionID)
	if i.stopped || i.draining {
		delete(i.pending, executionID)
		i.mu.Unlock()
		return
	}
	if len(i.queue) >= i.maxQueueSize {
		depth := len(i.queue)
		maxQueue := i.maxQueueSize
		delete(i.pending, executionID)
		i.mu.Unlock()
		logger.Logger.Warn().
			Str("execution_id", executionID).
			Int("attempt", nextAttempt).
			Int("queue_depth", depth).
			Int("max_queue_size", maxQueue).
			Msg("Execution receipt issuer queue full; dropping retry for sweep recovery")
		return
	}
	i.queue = append(i.queue, receiptTask{executionID: executionID, attempt: nextAttempt})
	recordExecutionReceiptQueueDepth(len(i.queue))
	i.mu.Unlock()

	select {
	case i.wakeCh <- struct{}{}:
	default:
	}
}

func (i *ExecutionReceiptIssuer) sweepLoop(ctx context.Context) {
	defer i.wg.Done()
	i.sweepOnce(ctx)

	ticker := time.NewTicker(i.sweepInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			i.sweepOnce(ctx)
		}
	}
}

// sweepOnce enqueues one batch of recent terminal executions that have no
// receipt. When the store supports paging, the batch is the page after the
// cursor the previous sweep left, so executions the issuer keeps failing on
// (a quarantined agent, say) cannot starve older rows behind them; a page
// shorter than the batch size means the sweep reached the end of the window
// and the next one wraps to the newest row. Ids in the negative cache, which
// used up their attempts within the last receiptSweepGivenUpTTL, are skipped. Ids the
// sweep could not enqueue (queue full, stopping) are re-found by the next
// sweep, which restarts from the top.
func (i *ExecutionReceiptIssuer) sweepOnce(ctx context.Context) {
	if i.store == nil || ctx.Err() != nil {
		return
	}
	if i.vcService != nil && (!i.vcService.IsExecutionVCEnabled() || !i.vcService.ShouldPersistExecutionVC()) {
		return
	}

	since := time.Now().UTC().Add(-i.sweepLookback)
	var (
		ids    []string
		cursor *storage.ReceiptSweepCursor
		err    error
	)
	if pager, ok := i.store.(executionReceiptSweepPager); ok {
		ids, cursor, err = pager.ListTerminalExecutionsWithoutReceiptsPage(ctx, since, i.sweepBatchSize, i.takeSweepCursor())
	} else if sweeper, ok := i.store.(executionReceiptSweepStore); ok {
		ids, err = sweeper.ListTerminalExecutionsWithoutReceipts(ctx, since, i.sweepBatchSize)
	} else {
		return
	}
	if err != nil {
		if ctx.Err() == nil {
			logger.Logger.Warn().Err(err).Msg("Failed to sweep terminal executions missing receipts")
		}
		return
	}
	// A full page means there may be more rows; continue after it next time.
	// A short page is the end of the window: wrap to the newest row.
	if len(ids) < i.sweepBatchSize {
		cursor = nil
	}
	i.saveSweepCursor(cursor)

	now := time.Now().UTC()
	for _, id := range ids {
		if ctx.Err() != nil {
			return
		}
		if i.isGivenUp(id, now) {
			continue
		}
		if !i.enqueue(id) {
			// Stop enqueueing this batch once stopped or queue hits its cap;
			// restart the next sweep from the top so the rows left behind
			// here are found again.
			i.saveSweepCursor(nil)
			return
		}
	}
}
