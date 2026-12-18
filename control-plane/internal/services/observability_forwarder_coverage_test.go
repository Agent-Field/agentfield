package services

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"
)

// coverageStore wraps mockObservabilityStore with switchable failures so the
// forwarder's storage error branches can be exercised deterministically.
type coverageStore struct {
	*mockObservabilityStore

	// fail* return the configured error instead of delegating to the base store.
	failGetWebhook    atomic.Bool
	failListDLQ       atomic.Bool
	failDelete        atomic.Bool
	failRecordFailure atomic.Bool
	failEligible      atomic.Bool
	failEligibleCount atomic.Bool
	failParkedCount   atomic.Bool
	failAddSingle     atomic.Bool
	failBatchFirst    atomic.Bool // fail the first batch write, succeed afterwards
	failListAgents    atomic.Bool
	omitRetryStore    atomic.Bool // hide the deadLetterRetryStore capability
	omitBatchWriter   atomic.Bool // hide the deadLetterBatchWriter capability
	omitDIDLookup     atomic.Bool // hide the agentWebDIDLookup capability (always hidden here)
	hangEligibleCount atomic.Bool // block GetDeadLetterQueueEligibleCount until ctx is done

	eligibleCalls  atomic.Int64
	parkedCalls    atomic.Int64
	listCalls      atomic.Int64
	deleteCalls    atomic.Int64
	recordCalls    atomic.Int64
	addSingleCalls atomic.Int64
	batchCalls     atomic.Int64
}

func newCoverageStore() *coverageStore {
	return &coverageStore{mockObservabilityStore: newMockObservabilityStore()}
}

var errCoverageStorage = errors.New("storage unavailable")

func (s *coverageStore) GetObservabilityWebhook(ctx context.Context) (*types.ObservabilityWebhookConfig, error) {
	if s.failGetWebhook.Load() {
		return nil, errCoverageStorage
	}
	return s.mockObservabilityStore.GetObservabilityWebhook(ctx)
}

func (s *coverageStore) GetDeadLetterQueue(ctx context.Context, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	s.listCalls.Add(1)
	if s.failListDLQ.Load() {
		return nil, errCoverageStorage
	}
	return s.mockObservabilityStore.GetDeadLetterQueue(ctx, limit, offset)
}

func (s *coverageStore) DeleteFromDeadLetterQueue(ctx context.Context, ids []int64) error {
	s.deleteCalls.Add(1)
	if s.failDelete.Load() {
		return errCoverageStorage
	}
	return s.mockObservabilityStore.DeleteFromDeadLetterQueue(ctx, ids)
}

func (s *coverageStore) RecordDeadLetterFailure(ctx context.Context, id int64, errorMessage string) error {
	s.recordCalls.Add(1)
	if s.failRecordFailure.Load() {
		return errCoverageStorage
	}
	return s.mockObservabilityStore.RecordDeadLetterFailure(ctx, id, errorMessage)
}

func (s *coverageStore) GetDeadLetterQueueEligible(ctx context.Context, maxRetries, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	if s.failEligible.Load() {
		return nil, errCoverageStorage
	}
	return s.mockObservabilityStore.GetDeadLetterQueueEligible(ctx, maxRetries, limit, offset)
}

func (s *coverageStore) GetDeadLetterQueueEligibleCount(ctx context.Context, maxRetries int) (int64, error) {
	s.eligibleCalls.Add(1)
	if s.hangEligibleCount.Load() {
		<-ctx.Done()
		return 0, ctx.Err()
	}
	if s.failEligibleCount.Load() {
		return 0, errCoverageStorage
	}
	return s.mockObservabilityStore.GetDeadLetterQueueEligibleCount(ctx, maxRetries)
}

func (s *coverageStore) GetDeadLetterQueueParkedCount(ctx context.Context, maxRetries int) (int64, error) {
	s.parkedCalls.Add(1)
	if s.failParkedCount.Load() {
		return 0, errCoverageStorage
	}
	return s.mockObservabilityStore.GetDeadLetterQueueParkedCount(ctx, maxRetries)
}

func (s *coverageStore) AddToDeadLetterQueue(ctx context.Context, event *types.ObservabilityEvent, errorMessage string, retryCount int) error {
	s.addSingleCalls.Add(1)
	if s.failAddSingle.Load() {
		return errCoverageStorage
	}
	return s.mockObservabilityStore.AddToDeadLetterQueue(ctx, event, errorMessage, retryCount)
}

// AddBatchToDeadLetterQueue is the deadLetterBatchWriter capability. A failure
// here must make the forwarder fall back to per-event AddToDeadLetterQueue.
func (s *coverageStore) AddBatchToDeadLetterQueue(ctx context.Context, evts []types.ObservabilityEvent, errorMessage string, retryCount int) error {
	s.batchCalls.Add(1)
	if s.failBatchFirst.Load() {
		s.failBatchFirst.Store(false)
		return errCoverageStorage
	}
	for i := range evts {
		if err := s.mockObservabilityStore.AddToDeadLetterQueue(ctx, &evts[i], errorMessage, retryCount); err != nil {
			return err
		}
	}
	return nil
}

func (s *coverageStore) ListAgents(ctx context.Context, filters types.AgentFilters) ([]*types.AgentNode, error) {
	if s.failListAgents.Load() {
		return nil, errCoverageStorage
	}
	return s.mockObservabilityStore.ListAgents(ctx, filters)
}

// retryStoreHidden hides the deadLetterRetryStore capability so the forwarder
// takes its in-memory filtering fallback for eligible/parked counts.
type retryStoreHidden struct {
	*coverageStore
}

func (s *retryStoreHidden) GetDeadLetterQueueEligible(ctx context.Context, maxRetries, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	return nil, errors.New("must not be called when capability is hidden")
}
func (s *retryStoreHidden) GetDeadLetterQueueEligibleCount(ctx context.Context, maxRetries int) (int64, error) {
	return 0, errors.New("must not be called when capability is hidden")
}
func (s *retryStoreHidden) GetDeadLetterQueueParkedCount(ctx context.Context, maxRetries int) (int64, error) {
	return 0, errors.New("must not be called when capability is hidden")
}
func (s *retryStoreHidden) RecordDeadLetterFailure(ctx context.Context, id int64, errorMessage string) error {
	return errors.New("must not be called when capability is hidden")
}
func (s *retryStoreHidden) AddBatchToDeadLetterQueue(ctx context.Context, evts []types.ObservabilityEvent, errorMessage string, retryCount int) error {
	return errors.New("must not be callled when capability is hidden")
}

// basicOnlyStore implements ONLY the base ObservabilityWebhookStore interface.
// It holds the mock by pointer instead of embedding it, so none of the mock's
// optional capabilities (deadLetterRetryStore, deadLetterBatchWriter,
// agentWebDIDLookup) are promoted into its method set.
type basicOnlyStore struct {
	mock *mockObservabilityStore
}

func (s *basicOnlyStore) GetObservabilityWebhook(ctx context.Context) (*types.ObservabilityWebhookConfig, error) {
	return s.mock.GetObservabilityWebhook(ctx)
}
func (s *basicOnlyStore) AddToDeadLetterQueue(ctx context.Context, event *types.ObservabilityEvent, errorMessage string, retryCount int) error {
	return s.mock.AddToDeadLetterQueue(ctx, event, errorMessage, retryCount)
}
func (s *basicOnlyStore) GetDeadLetterQueueCount(ctx context.Context) (int64, error) {
	return s.mock.GetDeadLetterQueueCount(ctx)
}
func (s *basicOnlyStore) GetDeadLetterQueue(ctx context.Context, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	return s.mock.GetDeadLetterQueue(ctx, limit, offset)
}
func (s *basicOnlyStore) DeleteFromDeadLetterQueue(ctx context.Context, ids []int64) error {
	return s.mock.DeleteFromDeadLetterQueue(ctx, ids)
}
func (s *basicOnlyStore) ClearDeadLetterQueue(ctx context.Context) error {
	return s.mock.ClearDeadLetterQueue(ctx)
}
func (s *basicOnlyStore) ListAgents(ctx context.Context, filters types.AgentFilters) ([]*types.AgentNode, error) {
	return s.mock.ListAgents(ctx, filters)
}

// coverageConfig returns a fast forwarder config with every periodic loop
// disabled so tests drive behaviour explicitly.
func coverageConfig(client *http.Client) ObservabilityForwarderConfig {
	no := false
	return ObservabilityForwarderConfig{
		BatchSize:             2,
		BatchTimeout:          10 * time.Millisecond,
		HTTPTimeout:           500 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       20 * time.Millisecond,
		WorkerCount:           1,
		QueueSize:             64,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   -1,
		AutoRedriveMaxRetries: 2,
		AutoRedrive:           &no,
		HTTPClient:            client,
	}
}

func coverageSeedDLQ(t *testing.T, store *coverageStore, n int, retryCount int) []string {
	t.Helper()
	ids := make([]string, n)
	for i := 0; i < n; i++ {
		ids[i] = uuid.New().String()
		require.NoError(t, store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
			EventID:     ids[i],
			EventSource: "execution",
			EventType:   "execution_completed",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		}, "seed", retryCount))
	}
	return ids
}

// coverageStatusServer answers with the scripted status codes in order; once
// the script is exhausted it keeps answering with the last code.
func coverageStatusServer(t *testing.T, codes ...int) (*httptest.Server, *atomic.Int64) {
	t.Helper()
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		n := int(calls.Add(1)) - 1
		code := codes[len(codes)-1]
		if n < len(codes) {
			code = codes[n]
		}
		w.WriteHeader(code)
	}))
	t.Cleanup(srv.Close)
	return srv, &calls
}

func coverageStart(t *testing.T, store ObservabilityWebhookStore, cfg ObservabilityForwarderConfig) *observabilityForwarder {
	t.Helper()
	f := NewObservabilityForwarder(store, cfg).(*observabilityForwarder)
	ctx := context.Background()
	require.NoError(t, f.Start(ctx))
	t.Cleanup(func() { _ = f.Stop(ctx) })
	return f
}

func coverageWaitFailing(t *testing.T, f *observabilityForwarder, want bool) {
	t.Helper()
	require.Eventually(t, func() bool { return f.failing.Load() == want }, 3*time.Second, 5*time.Millisecond)
}

// unmarshalableEvent cannot be serialized; batches containing it fail to marshal.
type unmarshalableEvent struct{}

func (unmarshalableEvent) MarshalJSON() ([]byte, error) { return nil, errors.New("cannot marshal") }

func coverageBadEvent(id string) types.ObservabilityEvent {
	return types.ObservabilityEvent{
		EventID:     id,
		EventSource: "execution",
		EventType:   "bad",
		Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
		Data:        unmarshalableEvent{},
	}
}

func coverageDeadlines(t *testing.T, d time.Duration) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), d)
	t.Cleanup(cancel)
	return ctx
}

// coverageUnstarted builds a forwarder that is never Started, so none of its
// goroutines run and a test may drive internal helpers (deliverDLQChunk,
// drainDLQForAutoRedrive, ...) directly. A live lifecycle context is attached
// because those helpers treat a nil ctx as "cancelled", and the forwarder is
// marked stopped so nothing a helper triggers (ReloadConfig, clearFailingState,
// ...) can spawn a background goroutine. Config must be fully set through cfg
// before this call: no forwarder field is written afterwards.
func coverageUnstarted(t *testing.T, store ObservabilityWebhookStore, cfg ObservabilityForwarderConfig) *observabilityForwarder {
	t.Helper()
	f := NewObservabilityForwarder(store, cfg).(*observabilityForwarder)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	f.stopMu.Lock()
	f.stopped = true
	f.ctx, f.cancel = ctx, cancel
	f.stopMu.Unlock()
	return f
}

// coverageMarkFailingParked marks a STARTED forwarder's receiver as failing
// without letting its probe loop probe: the failing flag and a next-probe
// time an hour out are set under one failMu critical section, the same mutex
// the loop holds while it reads both, so the loop either sees failing=false
// and keeps waiting on failWakeCh or sees failing=true with a distant probe
// and waits on its timer. It never runs probeWithDLQ, which would otherwise
// start immediately (recordProbeFailure re-enters failing state and reschedules
// the probe, racing the test). Only call it while the webhook config is
// already in its final state: applyReloadedConfig resets failNextProbe.
func coverageMarkFailingParked(f *observabilityForwarder) {
	f.failMu.Lock()
	f.failing.Store(true)
	f.failNextProbe = time.Now().Add(time.Hour)
	f.failMu.Unlock()
}

// coverageSettleAfterProbe waits for the probe that applyReloadedConfig
// scheduled (failNextProbe = now on a failing receiver with eligible rows) to
// run once, then clears the failing state through clearFailingState(false),
// which bumps the epoch: a probe that claimed the slot before the clear is
// rejected by recordProbeFailure and cannot re-enter failing state. It then
// waits until that probe has released its slot and no further probe or redrive
// is in flight, so the caller's later assertions only observe its own calls.
func coverageSettleAfterProbe(t *testing.T, f *observabilityForwarder) {
	t.Helper()
	attempts := f.probeAttempts.Load()
	require.Eventually(t, func() bool {
		return f.probeAttempts.Load() > attempts && !f.isLiveProbeActive() && !f.isRedriveInFlight()
	}, 3*time.Second, 2*time.Millisecond, "reload must schedule a probe on a failing receiver with eligible rows")
	f.clearFailingState(false)
	idle := func() bool { return !f.isLiveProbeActive() && !f.isRedriveInFlight() && !f.failing.Load() }
	require.Eventually(t, idle, 3*time.Second, 2*time.Millisecond, "a probe claimed before the clear must release its slot")
	require.Never(t, func() bool { return !idle() }, 100*time.Millisecond, 2*time.Millisecond, "probe loop must stay idle once the failing state is cleared")
}

func TestForwarderCoverage_ReloadConfigStoreError(t *testing.T) {
	store := newCoverageStore()
	store.failGetWebhook.Store(true)
	f := NewObservabilityForwarder(store, coverageConfig(nil)).(*observabilityForwarder)

	err := f.ReloadConfig(context.Background())
	require.Error(t, err)
	require.Contains(t, err.Error(), "failed to load observability webhook config")
	require.ErrorIs(t, err, errCoverageStorage)
}

func TestForwarderCoverage_StartKeepsRunningWhenInitialConfigLoadFails(t *testing.T) {
	store := newCoverageStore()
	store.failGetWebhook.Store(true)
	f := NewObservabilityForwarder(store, coverageConfig(nil)).(*observabilityForwarder)
	ctx := context.Background()
	require.NoError(t, f.Start(ctx), "a failing store must not prevent Start")
	t.Cleanup(func() { _ = f.Stop(ctx) })
	require.True(t, f.isRunning())
	require.False(t, f.isWebhookEnabled())

	// Once the store recovers, a reload picks the webhook up and a later Start
	// warning path for a config-managed webhook shadowing a stored one is exercised.
	store.failGetWebhook.Store(false)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://x.example/h", Enabled: true})
	require.NoError(t, f.ReloadConfig(ctx))
	require.True(t, f.isWebhookEnabled())
}

func TestForwarderCoverage_StaticConfigShadowsStoredWebhook(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "global", URL: "http://stored.example/hook", Enabled: true})
	cfg := coverageConfig(nil)
	cfg.StaticConfig = &types.ObservabilityWebhookConfig{ID: "static", URL: "http://static.example/hook", Enabled: true}
	f := NewObservabilityForwarder(store, cfg).(*observabilityForwarder)
	ctx := context.Background()
	require.NoError(t, f.Start(ctx))
	t.Cleanup(func() { _ = f.Stop(ctx) })

	// The config-managed webhook wins over the stored one and the stored one is never consulted again.
	require.Equal(t, "http://static.example/hook", f.GetStatus().WebhookURL)
	require.NoError(t, f.ReloadConfig(ctx))
	require.Equal(t, "http://static.example/hook", f.GetStatus().WebhookURL)
}

func TestForwarderCoverage_StopWaitsForWorkersOrReturnsContextError(t *testing.T) {
	store := newCoverageStore()
	f := NewObservabilityForwarder(store, coverageConfig(nil)).(*observabilityForwarder)
	ctx := context.Background()
	require.NoError(t, f.Start(ctx))

	// Block a worker so Stop has to wait; an already-expired ctx must surface ctx.Err().
	f.wg.Add(1)
	release := make(chan struct{})
	go func() {
		defer f.wg.Done()
		<-release
	}()
	stopped := make(chan error, 1)
	go func() { stopped <- f.Stop(ctx) }()
	select {
	case err := <-stopped:
		t.Fatalf("Stop returned early: %v", err)
	case <-time.After(50 * time.Millisecond):
	}
	close(release)
	require.NoError(t, <-stopped)
	// A second Stop after everything wound down is a no-op success.
	require.NoError(t, f.Stop(ctx))

	// Stop with an already-cancelled context returns the context error.
	f2 := NewObservabilityForwarder(newCoverageStore(), coverageConfig(nil)).(*observabilityForwarder)
	require.NoError(t, f2.Start(ctx))
	f2.wg.Add(1)
	go func() { defer f2.wg.Done(); <-time.After(150 * time.Millisecond) }()
	sctx, cancel := context.WithTimeout(ctx, 10*time.Millisecond)
	defer cancel()
	err := f2.Stop(sctx)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	require.NoError(t, f2.Stop(ctx))
}

func TestForwarderCoverage_ApplyReloadedConfigWhenNotRunning(t *testing.T) {
	store := newCoverageStore()
	f := NewObservabilityForwarder(store, coverageConfig(nil)).(*observabilityForwarder)
	// Not started: isRunning() is false, so a reload only records the config and
	// must not touch the DLQ eligibility store.
	require.NoError(t, f.ReloadConfig(context.Background()))
	require.False(t, f.isWebhookEnabled())

	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://x.example/h", Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))
	require.True(t, f.isWebhookEnabled())
	require.Equal(t, int64(0), store.eligibleCalls.Load(), "no eligibility check before Start")

	// Disable again: pending reload probe is cleared and failing state reset.
	f.reloadProbePending.Store(true)
	f.failing.Store(true)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", Enabled: false})
	require.NoError(t, f.ReloadConfig(context.Background()))
	require.False(t, f.reloadProbePending.Load())
	require.False(t, f.failing.Load())
}

func TestForwarderCoverage_ApplyReloadedConfigWhileFailingWithoutEligibleRows(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	cfg := coverageConfig(nil)
	yes := true
	cfg.AutoRedrive = &yes
	f := coverageStart(t, store, cfg)
	f.failing.Store(true)

	// Change the URL (so the config changed) while the eligibility count fails:
	// hasEligible=false -> failing state is cleared.
	store.failEligibleCount.Store(true)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:2/h", Enabled: true})
	callsBefore := store.eligibleCalls.Load()
	require.NoError(t, f.ReloadConfig(context.Background()))
	require.Equal(t, callsBefore+1, store.eligibleCalls.Load(), "reload consults eligibility exactly once")
	require.False(t, f.failing.Load(), "reload with no eligible rows must clear failing state")
}

func TestForwarderCoverage_ApplyReloadedConfigWhileFailingWithEligibleRows(t *testing.T) {
	store := newCoverageStore()
	// Seed only after Start: rows present at Start make Start's own startup redrive
	// claim the single-flight slot, which would change the state under test.
	// AutoRedrive stays on for the whole test (set before Start; f.cfg is read
	// lock-free by the forwarder goroutines and must never be written afterwards).
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	cfg := coverageConfig(nil)
	yes := true
	cfg.AutoRedrive = &yes
	cfg.HTTPClient = testHTTPClient()
	f := coverageStart(t, store, cfg)
	coverageSeedDLQ(t, store, 2, 0)
	f.failing.Store(true)
	f.failMu.Lock()
	f.failEpoch = 5
	f.failProbeActive = true
	f.failProbeBackoff = time.Hour
	f.failNextProbe = time.Now().Add(time.Hour)
	f.failMu.Unlock()

	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:2/h", Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))
	f.failMu.Lock()
	epoch, active, next := f.failEpoch, f.failProbeActive, f.failNextProbe
	f.failMu.Unlock()
	require.Equal(t, uint64(6), epoch)
	require.False(t, active, "probe slot must be released so a recovery probe can run")
	require.True(t, next.Before(time.Now().Add(time.Second)), "next probe must be immediate")
	require.True(t, f.failing.Load(), "failing state persists until the probe succeeds")
}

func TestForwarderCoverage_ApplyReloadedConfigDefersProbeWhileRedriveInFlight(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	cfg := coverageConfig(nil)
	yes := true
	cfg.AutoRedrive = &yes
	f := coverageStart(t, store, cfg)
	// Seed only after Start: rows present at Start make Start's own startup redrive
	// claim the single-flight slot, and its finishRedrive clears reloadProbePending.
	coverageSeedDLQ(t, store, 2, 0)
	f.failing.Store(true)

	// A redrive is already in flight when the config changes: the reload must
	// park a pending probe instead of starting a second redrive.
	existing := &redriveExecution{done: make(chan struct{})}
	f.redriveMu.Lock()
	f.activeRedrive = existing
	f.redriveMu.Unlock()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:2/h", Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))
	require.True(t, f.reloadProbePending.Load(), "reload must defer the probe until the running redrive finishes")
	f.redriveMu.Lock()
	same := f.activeRedrive
	f.redriveMu.Unlock()
	require.Same(t, existing, same, "reload must not start a second redrive")
	f.redriveMu.Lock()
	f.activeRedrive = nil
	f.redriveMu.Unlock()
	f.reloadProbePending.Store(false)
}

// TestForwarderCoverage_ApplyReloadedConfigHealthyDefersRedriveWhileRedriveInFlight
// is the healthy twin of the test above: with eligible rows and a redrive
// already in flight, a config change parks the follow-up redrive as a pending
// probe instead of starting a second redrive.
func TestForwarderCoverage_ApplyReloadedConfigHealthyDefersRedriveWhileRedriveInFlight(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	cfg := coverageConfig(nil)
	yes := true
	cfg.AutoRedrive = &yes
	f := coverageStart(t, store, cfg)
	coverageSeedDLQ(t, store, 2, 0)

	existing := &redriveExecution{done: make(chan struct{})}
	f.redriveMu.Lock()
	f.activeRedrive = existing
	f.redriveMu.Unlock()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:2/h", Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))
	require.True(t, f.reloadProbePending.Load(), "reload must defer the follow-up redrive until the running redrive finishes")
	f.redriveMu.Lock()
	same := f.activeRedrive
	f.redriveMu.Unlock()
	require.Same(t, existing, same, "reload must not start a second redrive")
	require.False(t, f.failing.Load(), "a healthy receiver stays healthy")

	// The eligibility trigger itself also yields to the in-flight redrive: with
	// eligible rows and a healthy receiver it returns early and starts nothing.
	f.triggerAutoRedriveIfEligible()
	f.redriveMu.Lock()
	same = f.activeRedrive
	f.redriveMu.Unlock()
	require.Same(t, existing, same, "trigger must not start a second redrive while one is in flight")

	f.redriveMu.Lock()
	f.activeRedrive = nil
	f.redriveMu.Unlock()
	f.reloadProbePending.Store(false)
}

func TestForwarderCoverage_ApplyReloadedConfigHealthyWithEligibleRowsRedrives(t *testing.T) {
	var delivered atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		delivered.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)

	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	cfg := coverageConfig(testHTTPClient())
	yes := true
	cfg.AutoRedrive = &yes
	f := coverageStart(t, store, cfg)
	// Seed only after Start so the reload below is what triggers the redrive.
	coverageSeedDLQ(t, store, 3, 0)

	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))
	require.Eventually(t, func() bool { return delivered.Load() > 0 && store.deleteCalls.Load() > 0 }, 3*time.Second, 10*time.Millisecond)
}

func TestForwarderCoverage_RedriveJoinsProbeAndThenStartsFullRedrive(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	f := coverageStart(t, store, coverageConfig(nil))

	// Pretend a probe-mode redrive is in flight; a manual Redrive must wait for
	// it and then start its own full redrive rather than returning the probe's result.
	run := &redriveExecution{done: make(chan struct{}), mode: redriveModeProbe}
	f.redriveMu.Lock()
	f.activeRedrive = run
	f.redriveMu.Unlock()

	go func() {
		time.Sleep(30 * time.Millisecond)
		f.finishRedrive(run, types.ObservabilityRedriveResponse{Success: false, Message: "probe done"})
	}()

	ctx := context.Background()
	resp := f.Redrive(ctx)
	require.Contains(t, resp.Message, "redrove")
	require.NotEqual(t, "probe done", resp.Message)
	require.False(t, f.isRedriveInFlight())
}

func TestForwarderCoverage_RedriveCancelledWhileJoiningProbe(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	f := coverageStart(t, store, coverageConfig(nil))

	run := &redriveExecution{done: make(chan struct{}), mode: redriveModeProbe}
	f.redriveMu.Lock()
	f.activeRedrive = run
	f.redriveMu.Unlock()
	t.Cleanup(func() { f.finishRedrive(run, types.ObservabilityRedriveResponse{}) })

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(20 * time.Millisecond)
		cancel()
	}()
	resp := f.Redrive(ctx)
	require.False(t, resp.Success)
	require.Equal(t, "redrive cancelled", resp.Message)
}

func TestForwarderCoverage_FinishRedriveReloadProbePendingWhileFailing(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	cfg := coverageConfig(nil)
	yes := true
	cfg.AutoRedrive = &yes
	f := coverageStart(t, store, cfg)
	f.failing.Store(true)
	f.failMu.Lock()
	f.failNextProbe = time.Now().Add(time.Hour)
	f.failMu.Unlock()
	f.reloadProbePending.Store(true)

	run := &redriveExecution{done: make(chan struct{}), mode: redriveModeFull}
	f.redriveMu.Lock()
	f.activeRedrive = run
	f.redriveMu.Unlock()
	f.finishRedrive(run, types.ObservabilityRedriveResponse{Success: true})

	require.False(t, f.reloadProbePending.Load())
	f.failMu.Lock()
	next := f.failNextProbe
	f.failMu.Unlock()
	require.True(t, next.Before(time.Now().Add(time.Second)), "pending reload must schedule an immediate recovery probe")
}

func TestForwarderCoverage_FinishRedriveReloadProbePendingHealthyTriggersRedrive(t *testing.T) {
	var delivered atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		delivered.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true})
	cfg := coverageConfig(testHTTPClient())
	yes := true
	cfg.AutoRedrive = &yes
	f := coverageStart(t, store, cfg)
	// Seed only after Start: rows present at Start would be delivered by the
	// startup redrive, and the redrive under test must come from finishRedrive.
	coverageSeedDLQ(t, store, 1, 0)
	f.reloadProbePending.Store(true)

	run := &redriveExecution{done: make(chan struct{})}
	f.finishRedrive(run, types.ObservabilityRedriveResponse{Success: true})
	require.Eventually(t, func() bool { return delivered.Load() >= 1 }, 3*time.Second, 10*time.Millisecond)
	require.False(t, f.reloadProbePending.Load())
}

func TestForwarderCoverage_RecordDLQFailureLogsAndContinues(t *testing.T) {
	store := newCoverageStore()
	f := NewObservabilityForwarder(store, coverageConfig(nil)).(*observabilityForwarder)
	ids := coverageSeedDLQ(t, store, 1, 0)
	// RecordDeadLetterFailure fails: the forwarder must not panic and the row keeps its retry count.
	store.failRecordFailure.Store(true)
	f.recordDLQFailure(1, "boom")
	require.Equal(t, int64(1), store.recordCalls.Load())
	entries, err := store.GetDeadLetterQueue(context.Background(), 10, 0)
	require.NoError(t, err)
	require.Equal(t, 0, entries[0].RetryCount)
	require.Equal(t, ids[0], entries[0].EventID)

	// A store without the retry capability is skipped silently.
	basic := &basicOnlyStore{mock: newMockObservabilityStore()}
	f.store = basic
	var basicImpl ObservabilityWebhookStore = basic
	_, hasRetry := basicImpl.(deadLetterRetryStore)
	require.False(t, hasRetry, "basicOnlyStore must not expose the retry-store capability")
	_, hasBatch := basicImpl.(deadLetterBatchWriter)
	require.False(t, hasBatch, "basicOnlyStore must not expose the batch-writer capability")
	require.NotPanics(t, func() { f.recordDLQFailure(1, "ignored") })
}

func TestForwarderCoverage_EligibleFallbacksWithoutRetryStore(t *testing.T) {
	// The retry-store capability is hidden, so the forwarder must fall back to
	// paging GetDeadLetterQueue and filtering rows in memory.
	basic := &basicOnlyStore{mock: newMockObservabilityStore()}
	for i := 0; i < 7; i++ {
		rc := 0
		if i%2 == 1 { // 4 rows parked (1,3,5)
			rc = 99
		}
		_ = basic.mock.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{EventID: uuid.New().String(), Data: map[string]interface{}{"i": i}}, "seed", rc)
	}
	f := NewObservabilityForwarder(basic, coverageConfig(nil)).(*observabilityForwarder)
	f.cfg.MaxAttempts = 2
	f.cfg.AutoRedriveMaxRetries = 2 // threshold 4
	ctx := context.Background()

	entries, err := f.getEligibleDLQEntries(ctx, 10, 0)
	require.NoError(t, err)
	require.Len(t, entries, 4)
	count, err := f.getEligibleDLQCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(4), count)
	parked, err := f.getParkedDLQCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(3), parked)

	// Offset skips eligible rows; limit truncates the page.
	entries, err = f.getEligibleDLQEntries(ctx, 2, 1)
	require.NoError(t, err)
	require.Len(t, entries, 2)
	require.Equal(t, entries[0].RetryCount, 0)

	// Pagination across multiple pages (scanPage is 100).
	for i := 0; i < 150; i++ {
		require.NoError(t, basic.mock.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{EventID: uuid.New().String()}, "seed", 0))
	}
	entries, err = f.getEligibleDLQEntries(ctx, 10, 0)
	require.NoError(t, err)
	require.Len(t, entries, 10)
	count, err = f.getEligibleDLQCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(154), count)
	parked, err = f.getParkedDLQCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(3), parked)
	require.False(t, f.hasMoreEligibleThan(154))
	require.True(t, f.hasMoreEligibleThan(153))
}

func TestForwarderCoverage_EligibilityCountersPropagateStoreErrors(t *testing.T) {
	ctx := coverageDeadlines(t, time.Second)

	// Store exposing the retry-store capability: each counter returns its error.
	cs := newCoverageStore()
	cs.failEligibleCount.Store(true)
	cs.failParkedCount.Store(true)
	cs.failEligible.Store(true)
	f := NewObservabilityForwarder(cs, coverageConfig(nil)).(*observabilityForwarder)
	_, err := f.getEligibleDLQCount(ctx)
	require.ErrorIs(t, err, errCoverageStorage)
	_, err = f.getParkedDLQCount(ctx)
	require.ErrorIs(t, err, errCoverageStorage)
	_, err = f.getEligibleDLQEntries(ctx, 10, 0)
	require.ErrorIs(t, err, errCoverageStorage)
	require.False(t, f.hasMoreEligibleThan(0), "a count error must read as no more rows")
	// GetStatus keeps the zero counts instead of failing when the store errors.
	st := f.GetStatus()
	require.Equal(t, int64(0), st.DeadLetterParkedCount)

	// Eligibility count that hangs until its deadline: triggerAutoRedriveIfEligible
	// gives up after its 2s budget... use a ctx-aware store so the hang ends at ctx.
	cs2 := newCoverageStore()
	cs2.hangEligibleCount.Store(true)
	f2 := NewObservabilityForwarder(cs2, coverageConfig(nil)).(*observabilityForwarder)
	_, err = f2.getEligibleDLQCount(ctx)
	require.Error(t, err)
}

func TestForwarderCoverage_EligibleFallbacksPropagateListErrors(t *testing.T) {
	ctx := coverageDeadlines(t, time.Second)
	// Store WITHOUT the retry-store capability: the in-memory paging fallback
	// must surface GetDeadLetterQueue errors from entries, count and parked count.
	basic := &basicOnlyStore{mock: newMockObservabilityStore()}
	f := NewObservabilityForwarder(basic, coverageConfig(nil)).(*observabilityForwarder)
	var base ObservabilityWebhookStore = basic
	_, hasRetry := base.(deadLetterRetryStore)
	require.False(t, hasRetry)

	// Make the underlying mock's list fail by swapping the mock for a coverage store
	// wrapped so that only the base interface is visible.
	cs := newCoverageStore()
	cs.failListDLQ.Store(true)
	basic.mock = cs.mockObservabilityStore
	f.store = &basicOnlyStore{mock: cs.mockObservabilityStore}
	// Route list calls through a failing delegate: simplest is a tiny store.
	failing := &failingListStore{inner: cs.mockObservabilityStore}
	f.store = failing
	_, err := f.getEligibleDLQEntries(ctx, 10, 0)
	require.Error(t, err)
	_, err = f.getEligibleDLQCount(ctx)
	require.Error(t, err)
	_, err = f.getParkedDLQCount(ctx)
	require.Error(t, err)
}

// failingListStore exposes only the base interface and fails every DLQ page read.
type failingListStore struct {
	inner *mockObservabilityStore
}

func (s *failingListStore) GetObservabilityWebhook(ctx context.Context) (*types.ObservabilityWebhookConfig, error) {
	return s.inner.GetObservabilityWebhook(ctx)
}
func (s *failingListStore) AddToDeadLetterQueue(ctx context.Context, event *types.ObservabilityEvent, errorMessage string, retryCount int) error {
	return s.inner.AddToDeadLetterQueue(ctx, event, errorMessage, retryCount)
}
func (s *failingListStore) GetDeadLetterQueueCount(ctx context.Context) (int64, error) {
	return s.inner.GetDeadLetterQueueCount(ctx)
}
func (s *failingListStore) GetDeadLetterQueue(ctx context.Context, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	return nil, errCoverageStorage
}
func (s *failingListStore) DeleteFromDeadLetterQueue(ctx context.Context, ids []int64) error {
	return s.inner.DeleteFromDeadLetterQueue(ctx, ids)
}
func (s *failingListStore) ClearDeadLetterQueue(ctx context.Context) error {
	return s.inner.ClearDeadLetterQueue(ctx)
}
func (s *failingListStore) ListAgents(ctx context.Context, filters types.AgentFilters) ([]*types.AgentNode, error) {
	return s.inner.ListAgents(ctx, filters)
}

func TestForwarderCoverage_ManualRedriveStoreReadError(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	coverageSeedDLQ(t, store, 2, 0)
	f := coverageStart(t, store, coverageConfig(nil))

	store.failListDLQ.Store(true)
	resp := f.Redrive(context.Background())
	require.False(t, resp.Success)
	require.Contains(t, resp.Message, "failed to read dead letter queue")
	require.Equal(t, int64(1), store.listCalls.Load(), "redrive must stop at the first failed page read")
	require.Equal(t, 2, len(store.dlqEntries), "rows must stay in the DLQ")
}

func TestForwarderCoverage_ManualRedriveMarshalFailureRecordsFailureAndParks(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	require.NoError(t, store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventSource: "execution",
		EventType:   "bad",
		Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
		Data:        unmarshalableEvent{},
	}, "seed", 0))
	// The mock store serializes Data as "{}" for the unmarshalable event, so the
	// DLQ payload is valid JSON and would redrive fine. Replace the payload with
	// something that still fails to marshal after reconstruction.
	store.mu.Lock()
	for i := range store.dlqEntries {
		store.dlqEntries[i].Payload = `{"broken":`
	}
	store.mu.Unlock()

	f := coverageStart(t, store, coverageConfig(nil))
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))

	resp := f.Redrive(context.Background())
	require.False(t, resp.Success)
	require.Equal(t, 1, resp.Failed)
	require.Equal(t, 0, resp.Processed)
	require.Equal(t, int64(0), calls.Load(), "unmarshalable rows must never be sent")
	require.Equal(t, int64(1), store.recordCalls.Load())
	require.Contains(t, store.dlqEntries[0].ErrorMessage, "marshal event")
}

func TestForwarderCoverage_ManualRedriveCancelledMidBackoff(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	coverageRedriveSeed := coverageSeedDLQ(t, store, 1, 0)
	_ = coverageRedriveSeed

	// Long backoff: cancelling the caller's ctx during the backoff must abort the redrive.
	// The retry settings go into the config before Start; f.cfg is read lock-free by
	// the forwarder goroutines and must never be written afterwards.
	cfg := coverageConfig(testHTTPClient())
	cfg.MaxAttempts = 3
	cfg.RetryBackoff = 200 * time.Millisecond
	cfg.MaxRetryBackoff = 200 * time.Millisecond
	f := coverageStart(t, store, cfg)
	srv, calls := coverageStatusServer(t, 500)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan types.ObservabilityRedriveResponse, 1)
	go func() { done <- f.Redrive(ctx) }()
	require.Eventually(t, func() bool { return calls.Load() >= 1 }, 2*time.Second, 5*time.Millisecond)
	cancel()
	select {
	case resp := <-done:
		require.Equal(t, "redrive cancelled", resp.Message)
		require.False(t, resp.Success)
	case <-time.After(3 * time.Second):
		t.Fatal("Redrive did not return after cancellation")
	}
	require.Equal(t, 1, len(store.dlqEntries), "undelivered row must stay in the DLQ")
}

func TestForwarderCoverage_ManualRedriveStopsOnOutage(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	coverageSeedDLQ(t, store, 3, 0)
	f := coverageStart(t, store, coverageConfig(testHTTPClient()))
	srv, calls := coverageStatusServer(t, 503)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))

	resp := f.Redrive(context.Background())
	require.False(t, resp.Success)
	require.Contains(t, resp.Message, "receiver outage")
	require.Equal(t, 1, resp.Failed)
	require.Equal(t, int64(2), calls.Load(), "MaxAttempts outage retries per row")
	require.True(t, f.failing.Load())
	require.Len(t, store.dlqEntries, 3, "no row may be deleted on outage")
}

func TestForwarderCoverage_ManualRedriveRejectionLeavesRowAndClearsFailing(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	ids := coverageSeedDLQ(t, store, 2, 0)
	f := coverageStart(t, store, coverageConfig(testHTTPClient()))

	// Receiver rejects the first row with 422 and accepts the second.
	var mu sync.Mutex
	seen := map[string]bool{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var batch types.ObservabilityEventBatch
		_ = json.Unmarshal(body, &batch)
		mu.Lock()
		defer mu.Unlock()
		for _, ev := range batch.Events {
			seen[ev.EventID] = true
			if ev.EventID == ids[0] {
				w.WriteHeader(http.StatusUnprocessableEntity)
				return
			}
		}
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))

	f.failing.Store(true)
	resp := f.Redrive(context.Background())
	require.False(t, resp.Success)
	require.Equal(t, 1, resp.Processed)
	require.Equal(t, 1, resp.Failed)
	require.False(t, f.failing.Load(), "a redrive that made progress clears failing state")
	require.Len(t, store.dlqEntries, 1)
	require.Equal(t, ids[0], store.dlqEntries[0].EventID)
	require.Equal(t, 1, store.dlqEntries[0].RetryCount)
	require.Contains(t, store.dlqEntries[0].ErrorMessage, "422")
	require.Equal(t, int64(1), store.recordCalls.Load())
	require.NotNil(t, f.lastError.Load())
}

func TestForwarderCoverage_ManualRedriveDeleteFailureKeepsRows(t *testing.T) {
	store := newCoverageStore()
	srv, _ := coverageStatusServer(t, 200)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true})
	coverageSeedDLQ(t, store, 1, 0)

	// The first delete fails (row delivered but kept); the follow-up pass re-reads
	// the page, delivers it again and the second delete succeeds. The wrapping
	// store is installed before Start: f.store is read lock-free by the forwarder
	// goroutines and must never be swapped on a started forwarder.
	var deletes atomic.Int64
	f := coverageStart(t, &deleteOnceFailingStore{coverageStore: store, deletes: &deletes}, coverageConfig(testHTTPClient()))
	resp := f.Redrive(context.Background())
	require.GreaterOrEqual(t, resp.Processed, 2, "row is delivered on both passes")
	require.Equal(t, int64(2), deletes.Load())
	require.Empty(t, store.dlqEntries, "second delete removes the row")
	require.GreaterOrEqual(t, store.listCalls.Load(), int64(2))
	require.False(t, f.failing.Load())
}

// deleteOnceFailingStore fails the first DeleteFromDeadLetterQueue call and
// delegates everything else to the coverage store.
type deleteOnceFailingStore struct {
	*coverageStore
	deletes     *atomic.Int64
	deleteCalls atomic.Int64
}

func (s *deleteOnceFailingStore) DeleteFromDeadLetterQueue(ctx context.Context, ids []int64) error {
	n := s.deleteCalls.Add(1)
	s.deletes.Add(1)
	if n == 1 {
		return errCoverageStorage
	}
	return s.coverageStore.DeleteFromDeadLetterQueue(ctx, ids)
}

func TestForwarderCoverage_TriggerAutoRedriveSkipsWhenDisabledOrFailing(t *testing.T) {
	// AutoRedrive is fixed per forwarder before Start: it is read by the
	// forwarder's own goroutines (probe loop, sweep loop, redrive), so a
	// running forwarder must never have it written underneath them.
	newStarted := func(t *testing.T, autoRedrive bool, store *coverageStore) *observabilityForwarder {
		t.Helper()
		cfg := coverageConfig(nil)
		cfg.AutoRedrive = &autoRedrive
		return coverageStart(t, store, cfg)
	}

	t.Run("auto-redrive disabled", func(t *testing.T) {
		store := newCoverageStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
		coverageSeedDLQ(t, store, 1, 0)
		f := newStarted(t, false, store)
		snapshot := func() int64 { return store.eligibleCalls.Load() }

		// Auto-redrive disabled: no eligibility checks and no redrive.
		before := snapshot()
		f.triggerAutoRedriveIfEligible()
		f.triggerAutoRedrive()
		require.Equal(t, before, snapshot())
		require.False(t, f.isRedriveInFlight())

		// Webhook disabled: no redrive even when triggerAutoRedrive is called
		// directly (auto-redrive stays off so only the explicit trigger is measured).
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", Enabled: false})
		require.NoError(t, f.ReloadConfig(context.Background()))
		before = snapshot()
		f.triggerAutoRedriveIfEligible()
		f.triggerAutoRedrive()
		require.Equal(t, before, snapshot())
		require.False(t, f.isRedriveInFlight())
	})

	t.Run("auto-redrive enabled", func(t *testing.T) {
		store := newCoverageStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
		f := newStarted(t, true, store)
		snapshot := func() int64 { return store.eligibleCalls.Load() }

		// Webhook disabled: with auto-redrive on, the explicit trigger is
		// still refused while the webhook is disabled. (The reload runs while
		// the receiver is healthy: a failing receiver with eligible rows would
		// be probed immediately on re-enable, see applyReloadedConfig.)
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", Enabled: false})
		require.NoError(t, f.ReloadConfig(context.Background()))
		before := snapshot()
		f.triggerAutoRedriveIfEligible()
		f.triggerAutoRedrive()
		require.Equal(t, before, snapshot())
		require.False(t, f.isRedriveInFlight())
		// The eligible row is only seeded now: Start and the reload above would
		// each trigger an automatic redrive for it on a healthy receiver.
		coverageSeedDLQ(t, store, 1, 0)

		// Failing receiver: no auto-redrive. The receiver is marked failing
		// with its next probe parked (coverageMarkFailingParked) so the probe
		// loop does not probe on its own, then the webhook is re-enabled: the
		// reload keeps a failing receiver failing while eligible rows exist.
		coverageMarkFailingParked(f)
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
		require.NoError(t, f.ReloadConfig(context.Background()))
		require.True(t, f.failing.Load(), "reload keeps a failing receiver failing while eligible rows exist")
		before = snapshot()
		f.triggerAutoRedriveIfEligible()
		require.Equal(t, before, snapshot())

		// Eligibility count error: the check runs once and no redrive starts.
		// The reload scheduled one probe on the failing receiver; wait for it
		// to run and the probe loop to go quiet, so the count assertions below
		// only observe this test's own calls.
		coverageSettleAfterProbe(t, f)
		store.failEligibleCount.Store(true)
		before = snapshot()
		f.triggerAutoRedriveIfEligible()
		require.Equal(t, before+1, snapshot())
		require.False(t, f.isRedriveInFlight())

		// Redrive already in flight: no second redrive and no extra eligibility check.
		store.failEligibleCount.Store(false)
		existing := &redriveExecution{done: make(chan struct{})}
		f.redriveMu.Lock()
		f.activeRedrive = existing
		f.redriveMu.Unlock()
		before = snapshot()
		f.triggerAutoRedrive()
		require.Equal(t, before, snapshot())
		f.redriveMu.Lock()
		same := f.activeRedrive
		f.activeRedrive = nil
		f.redriveMu.Unlock()
		require.Same(t, existing, same)
	})
}

func TestForwarderCoverage_TriggerAutoRedriveNotRunning(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	coverageSeedDLQ(t, store, 1, 0)
	f := NewObservabilityForwarder(store, coverageConfig(nil)).(*observabilityForwarder)
	require.NoError(t, f.ReloadConfig(context.Background()))
	// Not started: triggerAutoRedriveIfEligible returns before any store call.
	f.triggerAutoRedriveIfEligible()
	require.Equal(t, int64(0), store.eligibleCalls.Load())
	// triggerAutoRedrive when stopped finishes the run immediately as cancelled.
	f.stopMu.Lock()
	f.stopped = true
	f.stopMu.Unlock()
	f.triggerAutoRedrive()
	require.False(t, f.isRedriveInFlight(), "a redrive that could not be spawned is finished immediately")
}

func TestForwarderCoverage_AutoRedriveSweepLoopExitsOnStop(t *testing.T) {
	store := newCoverageStore()
	cfg := coverageConfig(nil)
	yes := true
	cfg.AutoRedrive = &yes
	cfg.AutoRedriveInterval = 10 * time.Millisecond
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	coverageSeedDLQ(t, store, 1, 0)
	f := coverageStart(t, store, cfg)
	// The sweep loop runs until ctx is done; Stop must join it promptly.
	require.Eventually(t, func() bool { return store.eligibleCalls.Load() > 0 }, 2*time.Second, 5*time.Millisecond)
	require.NoError(t, f.Stop(context.Background()))
	done := make(chan struct{})
	go func() { f.wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("sweep loop did not exit after Stop")
	}
	before := store.eligibleCalls.Load()
	time.Sleep(50 * time.Millisecond)
	require.Equal(t, before, store.eligibleCalls.Load(), "no sweeps after Stop")
}

// ---------------------------------------------------------------------------
// Failing-state helpers
// ---------------------------------------------------------------------------

func TestForwarderCoverage_EnterFailingStateGuards(t *testing.T) {
	store := newCoverageStore()
	// Unstarted: no probe loop runs, so the failing-state fields this test
	// inspects and sets under failMu are only touched by the code under test.
	f := coverageUnstarted(t, store, coverageConfig(nil))

	// Webhook disabled: entering failing state is refused.
	errBoom := errors.New("boom")
	f.enterFailingState(0, errBoom)
	require.False(t, f.failing.Load())

	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))

	// Stale epoch: ignored.
	f.enterFailingState(99, errBoom)
	require.False(t, f.failing.Load())

	// Current epoch: enters failing state, records the error and closes the notify channel.
	epoch := f.currentFailEpoch()
	notify := f.failingNotifyCh()
	f.enterFailingState(epoch, errBoom)
	require.True(t, f.failing.Load())
	require.NotNil(t, f.lastError.Load())
	require.Equal(t, "boom", *f.GetStatus().LastError)
	select {
	case <-notify:
	default:
		t.Fatal("failEnteredCh must be closed when failing state is entered")
	}
	f.failMu.Lock()
	next, backoff := f.failNextProbe, f.failProbeBackoff
	f.failMu.Unlock()
	require.True(t, next.After(time.Now().Add(-time.Second)))
	require.Equal(t, f.cfg.RetryBackoff, backoff)

	// Already failing: a second call does not reset backoff or re-close the channel.
	f.failMu.Lock()
	f.failProbeBackoff = time.Hour
	f.failNextProbe = time.Now().Add(time.Hour)
	failEntered := f.failEnteredCh
	f.failMu.Unlock()
	f.enterFailingState(epoch, errors.New("again"))
	f.failMu.Lock()
	backoff2, failEntered2 := f.failProbeBackoff, f.failEnteredCh
	f.failMu.Unlock()
	require.Equal(t, time.Hour, backoff2)
	require.True(t, failEntered == failEntered2, "entered channel must not be re-armed while still failing")
	require.Equal(t, "again", *f.GetStatus().LastError, "lastError is refreshed for an already-failing receiver")

	// enterFailingState with a nil error keeps the previous lastError.
	f.enterFailingState(epoch, nil)
	require.Equal(t, "again", *f.GetStatus().LastError)
}

func TestForwarderCoverage_RecordProbeFailureEpochAndDisabledGuards(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	// Not started, so no probeLoop goroutine drains failWakeCh and the wake-up
	// signal can be observed directly.
	f := NewObservabilityForwarder(store, coverageConfig(nil)).(*observabilityForwarder)
	require.NoError(t, f.ReloadConfig(context.Background()))
	f.failWakeCh = make(chan struct{}, 1)

	// Stale epoch while enabled: nothing changes except a wake-up signal.
	f.failing.Store(true)
	f.failMu.Lock()
	f.failProbeActive = true
	f.failEpoch = 3
	f.failProbeBackoff = 7 * time.Millisecond
	f.failMu.Unlock()
	f.recordProbeFailure(2, errors.New("stale"))
	f.failMu.Lock()
	active, backoff := f.failProbeActive, f.failProbeBackoff
	f.failMu.Unlock()
	require.True(t, active, "a stale probe must not touch the active-probe slot")
	require.Equal(t, 7*time.Millisecond, backoff)
	select {
	case <-f.failWakeCh:
	default:
		t.Fatal("stale probe must still wake the probe loop")
	}

	// Stale epoch while the webhook is disabled: the probe slot is released.
	f.reloadProbePending.Store(false)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", Enabled: false})
	require.NoError(t, f.ReloadConfig(context.Background()))
	f.failMu.Lock()
	f.failProbeActive = true
	f.failMu.Unlock()
	f.recordProbeFailure(2, errors.New("stale-disabled"))
	f.failMu.Lock()
	active = f.failProbeActive
	f.failMu.Unlock()
	require.False(t, active, "disabling the webhook must release the probe slot")

	// Current epoch, not yet failing: enters failing state with fresh backoff.
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	require.NoError(t, f.ReloadConfig(context.Background()))
	epoch := f.currentFailEpoch()
	f.failMu.Lock()
	f.failProbeActive = true
	f.failMu.Unlock()
	f.recordProbeFailure(epoch, errors.New("probe failed"))
	require.True(t, f.failing.Load())
	require.Equal(t, "probe failed", *f.GetStatus().LastError)
	f.failMu.Lock()
	active, backoff, next := f.failProbeActive, f.failProbeBackoff, f.failNextProbe
	f.failMu.Unlock()
	require.False(t, active)
	require.Equal(t, f.cfg.RetryBackoff, backoff)
	require.True(t, next.After(time.Now()))

	// Second failure doubles the backoff and keeps lastError.
	f.recordProbeFailure(epoch, errors.New("probe failed again"))
	f.failMu.Lock()
	backoff2 := f.failProbeBackoff
	f.failMu.Unlock()
	require.Equal(t, 2*f.cfg.RetryBackoff, backoff2)
	require.Equal(t, "probe failed again", *f.GetStatus().LastError)

	// Backoff is capped at MaxRetryBackoff and a nil error keeps lastError.
	f.failMu.Lock()
	f.failProbeBackoff = f.cfg.MaxRetryBackoff
	f.failMu.Unlock()
	f.recordProbeFailure(epoch, nil)
	f.failMu.Lock()
	backoff3 := f.failProbeBackoff
	f.failMu.Unlock()
	require.Equal(t, f.cfg.MaxRetryBackoff, backoff3)
	require.Equal(t, "probe failed again", *f.GetStatus().LastError)

	// A zero backoff recovers to the configured RetryBackoff.
	f.failMu.Lock()
	f.failProbeBackoff = 0
	f.failMu.Unlock()
	f.recordProbeFailure(epoch, nil)
	f.failMu.Lock()
	backoff4 := f.failProbeBackoff
	f.failMu.Unlock()
	require.Equal(t, f.cfg.RetryBackoff, backoff4)
}

func TestForwarderCoverage_DeferNextProbeAndClearFailingState(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	// Not started: failWakeCh is only touched by the code under test.
	f := NewObservabilityForwarder(store, coverageConfig(nil)).(*observabilityForwarder)
	require.NoError(t, f.ReloadConfig(context.Background()))
	f.failWakeCh = make(chan struct{}, 1)

	// Not failing: deferNextProbe leaves the schedule alone.
	f.failMu.Lock()
	f.failNextProbe = time.Time{}
	f.failMu.Unlock()
	f.deferNextProbe()
	f.failMu.Lock()
	require.True(t, f.failNextProbe.IsZero())
	f.failMu.Unlock()

	// Failing with zero/negative backoff: falls back to RetryBackoff, then to 1s.
	f.failing.Store(true)
	f.failMu.Lock()
	f.failProbeBackoff = 0
	f.failMu.Unlock()
	f.deferNextProbe()
	f.failMu.Lock()
	next := f.failNextProbe
	f.failMu.Unlock()
	require.True(t, next.After(time.Now()), "defer must push the next probe forward")

	saved := f.cfg.RetryBackoff
	f.cfg.RetryBackoff = 0
	f.failMu.Lock()
	f.failProbeBackoff = -1
	f.failMu.Unlock()
	f.deferNextProbe()
	f.failMu.Lock()
	next = f.failNextProbe
	f.failMu.Unlock()
	require.True(t, next.After(time.Now().Add(500*time.Millisecond)), "zero configured backoff falls back to one second")
	f.cfg.RetryBackoff = saved

	// clearFailingState resets state, re-arms the entered channel and wakes the loop.
	f.failMu.Lock()
	f.failEnteredCh = make(chan struct{})
	epochBefore := f.failEpoch
	f.failMu.Unlock()
	f.clearFailingState(false)
	require.False(t, f.failing.Load())
	f.failMu.Lock()
	epochAfter, active, backoff, next := f.failEpoch, f.failProbeActive, f.failProbeBackoff, f.failNextProbe
	failEntered := f.failEnteredCh
	f.failMu.Unlock()
	require.Equal(t, epochBefore+1, epochAfter)
	require.False(t, active)
	require.Equal(t, f.cfg.RetryBackoff, backoff)
	require.True(t, next.IsZero())
	select {
	case <-failEntered:
		t.Fatal("failEnteredCh must be re-armed after recovery")
	default:
	}
	select {
	case <-f.failWakeCh:
	default:
		t.Fatal("clearFailingState must wake the probe loop")
	}

	// Clearing when not failing is a harmless epoch bump.
	f.clearFailingState(false)
	f.failMu.Lock()
	require.Equal(t, epochAfter+1, f.failEpoch)
	f.failMu.Unlock()
}

func TestForwarderCoverage_ClearFailingStateTriggerRedriveRequiresAutoRedrive(t *testing.T) {
	var delivered atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		delivered.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)

	// AutoRedrive is read by the forwarder's own goroutines, so each setting
	// gets its own started forwarder instead of being written at runtime.
	newStarted := func(t *testing.T, autoRedrive bool, store *coverageStore) *observabilityForwarder {
		t.Helper()
		cfg := coverageConfig(testHTTPClient())
		cfg.AutoRedrive = &autoRedrive
		return coverageStart(t, store, cfg)
	}

	t.Run("auto-redrive off", func(t *testing.T) {
		store := newCoverageStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true})
		coverageSeedDLQ(t, store, 2, 0)
		// Recovery does not redrive.
		f := newStarted(t, false, store)
		coverageMarkFailingParked(f)
		f.clearFailingState(true)
		require.False(t, f.failing.Load())
		time.Sleep(80 * time.Millisecond)
		require.Equal(t, int64(0), delivered.Load(), "no redrive without auto-redrive")
	})

	t.Run("auto-redrive on", func(t *testing.T) {
		delivered.Store(0)
		store := newCoverageStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true})
		// Recovery redrives the eligible rows. The rows are seeded after Start
		// and the receiver is marked failing with its probe parked, so the only
		// path to a redrive is the recovery below.
		f := newStarted(t, true, store)
		coverageMarkFailingParked(f)
		coverageSeedDLQ(t, store, 2, 0)
		require.Equal(t, int64(0), delivered.Load(), "nothing is delivered while the receiver is failing")
		f.clearFailingState(true)
		require.Eventually(t, func() bool { return delivered.Load() >= 1 && len(store.snapshotEntries()) == 0 }, 3*time.Second, 10*time.Millisecond)
	})
}

func (s *coverageStore) snapshotEntries() []types.ObservabilityDeadLetterEntry {
	s.mockObservabilityStore.mu.Lock()
	defer s.mockObservabilityStore.mu.Unlock()
	out := make([]types.ObservabilityDeadLetterEntry, len(s.dlqEntries))
	copy(out, s.dlqEntries)
	return out
}

func TestForwarderCoverage_TryClaimLiveProbeAndDefer(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	f := coverageStart(t, store, coverageConfig(nil))

	// Not failing: no claim.
	_, ok := f.tryClaimLiveProbe()
	require.False(t, ok)
	require.False(t, f.isLiveProbeActive())

	// Failing but next probe in the future: no claim.
	f.failing.Store(true)
	f.failMu.Lock()
	f.failNextProbe = time.Now().Add(time.Hour)
	f.failMu.Unlock()
	_, ok = f.tryClaimLiveProbe()
	require.False(t, ok)

	// Failing with a due probe but a redrive in flight: no claim.
	f.failMu.Lock()
	f.failNextProbe = time.Time{}
	f.failMu.Unlock()
	existing := &redriveExecution{done: make(chan struct{})}
	f.redriveMu.Lock()
	f.activeRedrive = existing
	f.redriveMu.Unlock()
	_, ok = f.tryClaimLiveProbe()
	require.False(t, ok)

	// Due and idle: the probe slot is claimed exactly once.
	f.redriveMu.Lock()
	f.activeRedrive = nil
	f.redriveMu.Unlock()
	epoch, ok := f.tryClaimLiveProbe()
	require.True(t, ok)
	require.Equal(t, f.currentFailEpoch(), epoch)
	require.True(t, f.isLiveProbeActive())
	_, ok = f.tryClaimLiveProbe()
	require.False(t, ok, "probe slot is single-flight")
}

// ---------------------------------------------------------------------------
// deliverDLQChunk / drainDLQForAutoRedrive
// ---------------------------------------------------------------------------

func TestForwarderCoverage_DeliverDLQChunkGuards(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	// The helpers are driven on forwarders that are never Started, so no
	// goroutine reads the fields the test sets.
	f := coverageUnstarted(t, store, coverageConfig(nil))
	require.NoError(t, f.ReloadConfig(context.Background()))
	cfg := &types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true}
	ids := coverageSeedDLQ(t, store, 2, 0)

	// Empty chunk: nothing happens.
	require.Equal(t, dlqChunkResult{}, f.deliverDLQChunk(cfg, nil))

	// Cancelled lifecycle: the chunk is reported cancelled without a send.
	cancelled := coverageUnstarted(t, store, coverageConfig(nil))
	cancelled.cancel()
	res := cancelled.deliverDLQChunk(cfg, store.snapshotEntries())
	require.True(t, res.cancelled)
	require.Equal(t, 0, res.delivered)

	// Failing receiver: reported as an outage error without a send.
	f2 := coverageUnstarted(t, store, coverageConfig(nil))
	require.NoError(t, f2.ReloadConfig(context.Background()))
	f2.failing.Store(true)
	errStr := "receiver down"
	f2.lastError.Store(&errStr)
	res = f2.deliverDLQChunk(cfg, f2.getEntries())
	require.Error(t, res.outageErr)
	require.Contains(t, res.outageErr.Error(), "receiver down")
	require.Equal(t, 2, len(ids))
}

func (f *observabilityForwarder) getEntries() []types.ObservabilityDeadLetterEntry {
	cs, ok := f.store.(*coverageStore)
	if !ok {
		return nil
	}
	return cs.snapshotEntries()
}

func TestForwarderCoverage_DeliverDLQChunkSplitIsolatesRejectedRow(t *testing.T) {
	store := newCoverageStore()
	ids := coverageSeedDLQ(t, store, 4, 0)
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var batch types.ObservabilityEventBatch
		_ = json.Unmarshal(body, &batch)
		for _, ev := range batch.Events {
			if ev.EventID == ids[2] {
				w.WriteHeader(http.StatusUnprocessableEntity)
				return
			}
		}
		mu.Lock()
		for _, ev := range batch.Events {
			_ = ev
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)
	cfg := &types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true}
	store.SetWebhookConfig(cfg)
	// Unstarted: the helper runs on the test goroutine only.
	f := coverageUnstarted(t, store, coverageConfig(testHTTPClient()))
	require.NoError(t, f.ReloadConfig(context.Background()))

	res := f.deliverDLQChunk(cfg, store.snapshotEntries())
	require.Equal(t, 3, res.delivered)
	require.Equal(t, []int64{store.idOf(ids[2])}, res.rejectedIDs)
	require.Equal(t, 1, res.keptEligible)
	require.NoError(t, res.outageErr)
	require.NoError(t, res.delErr)
	require.False(t, res.cancelled)
	require.Len(t, store.snapshotEntries(), 1, "only the rejected row stays in the DLQ")
	require.Equal(t, ids[2], store.snapshotEntries()[0].EventID)
	require.Equal(t, 1, store.snapshotEntries()[0].RetryCount)
	require.Contains(t, store.snapshotEntries()[0].ErrorMessage, "422")
	require.Equal(t, int64(3), f.forwarded.Load())
	require.False(t, f.failing.Load())
}

func (s *coverageStore) idOf(eventID string) int64 {
	s.mockObservabilityStore.mu.Lock()
	defer s.mockObservabilityStore.mu.Unlock()
	for _, e := range s.dlqEntries {
		if e.EventID == eventID {
			return e.ID
		}
	}
	return -1
}

func TestForwarderCoverage_DeliverDLQChunkOutageRetriesThenFails(t *testing.T) {
	store := newCoverageStore()
	coverageSeedDLQ(t, store, 2, 0)
	srv, calls := coverageStatusServer(t, 503, 503)
	cfg := &types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true}
	store.SetWebhookConfig(cfg)
	f := coverageUnstarted(t, store, coverageConfig(testHTTPClient()))
	require.NoError(t, f.ReloadConfig(context.Background()))

	res := f.deliverDLQChunk(cfg, store.snapshotEntries())
	require.Error(t, res.outageErr)
	require.Equal(t, int64(2), calls.Load(), "MaxAttempts sends for the chunk")
	require.True(t, f.failing.Load(), "an outage enters failing state")
	require.Len(t, store.snapshotEntries(), 2, "rows stay in the DLQ on outage")
}

func TestForwarderCoverage_DeliverDLQChunkDeleteFailureAndSingleReject(t *testing.T) {
	store := newCoverageStore()
	ids := coverageSeedDLQ(t, store, 1, 0)
	srv, _ := coverageStatusServer(t, 200)
	cfg := &types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true}
	store.SetWebhookConfig(cfg)
	// Unstarted forwarders only: MaxAttempts differs per phase, so each phase
	// gets its own forwarder built with that setting instead of writing f.cfg.
	f := coverageUnstarted(t, store, coverageConfig(testHTTPClient()))
	require.NoError(t, f.ReloadConfig(context.Background()))

	// Delete fails after a successful send: reported as delErr, rows stay, no failing state.
	store.failDelete.Store(true)
	res := f.deliverDLQChunk(cfg, store.snapshotEntries())
	require.ErrorIs(t, res.delErr, errCoverageStorage)
	require.Equal(t, 0, res.delivered)
	require.Len(t, store.snapshotEntries(), 1)
	require.False(t, f.failing.Load())
	store.failDelete.Store(false)

	// Single row rejected with 400: recorded, kept eligible while under the park threshold.
	srv400, _ := coverageStatusServer(t, 400)
	cfg400 := &types.ObservabilityWebhookConfig{ID: "g", URL: srv400.URL, Enabled: true}
	cfgSingle := coverageConfig(testHTTPClient())
	cfgSingle.MaxAttempts = 1
	f1 := coverageUnstarted(t, store, cfgSingle)
	require.NoError(t, f1.ReloadConfig(context.Background()))
	res = f1.deliverDLQChunk(cfg400, store.snapshotEntries())
	require.Equal(t, []int64{store.idOf(ids[0])}, res.rejectedIDs)
	require.Equal(t, 1, res.keptEligible)
	require.Equal(t, 1, store.snapshotEntries()[0].RetryCount)
	require.False(t, f1.failing.Load())

	// Parked row (retry_count at threshold) is rejected but no longer kept eligible.
	store.failRecordFailure.Store(true)
	store.mockObservabilityStore.mu.Lock()
	store.dlqEntries[0].RetryCount = f1.autoRedriveParkThreshold()
	store.mockObservabilityStore.mu.Unlock()
	res = f1.deliverDLQChunk(cfg400, store.snapshotEntries())
	require.Equal(t, []int64{store.idOf(ids[0])}, res.rejectedIDs)
	require.Equal(t, 0, res.keptEligible)
	// RecordDeadLetterFailure failing is logged, not fatal.
	require.Equal(t, 1, len(store.snapshotEntries()))
}

func TestForwarderCoverage_DeliverDLQChunkUnmarshalableSingleRow(t *testing.T) {
	store := newCoverageStore()
	bad := types.ObservabilityDeadLetterEntry{
		ID:             1,
		EventID:        "bad",
		EventSource:    "execution",
		EventType:      "bad",
		EventTimestamp: time.Now().UTC(),
		Payload:        `{"broken":`,
		ErrorMessage:   "seed",
		RetryCount:     0,
		CreatedAt:      time.Now().UTC(),
	}
	store.mockObservabilityStore.mu.Lock()
	store.dlqEntries = []types.ObservabilityDeadLetterEntry{bad}
	store.dlqNextID = 2
	store.mockObservabilityStore.mu.Unlock()
	cfg := &types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true}
	store.SetWebhookConfig(cfg)
	f := coverageUnstarted(t, store, coverageConfig(testHTTPClient()))
	require.NoError(t, f.ReloadConfig(context.Background()))

	var sent atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sent.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)
	live := &types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true}

	res := f.deliverDLQChunk(live, store.snapshotEntries())
	require.Equal(t, []int64{1}, res.rejectedIDs)
	require.Equal(t, 1, res.keptEligible)
	require.Equal(t, int64(0), sent.Load(), "an unmarshalable row is never sent")
	require.Equal(t, int64(1), store.recordCalls.Load())
	require.Contains(t, store.snapshotEntries()[0].ErrorMessage, "marshal event")

	// Multi-row chunk with an unmarshalable event: the chunk is split so the
	// good rows are delivered and only the bad row is recorded.
	good := bad
	good.ID = 2
	good.EventID = "good"
	good.Payload = `{"ok":true}`
	store.mockObservabilityStore.mu.Lock()
	store.dlqEntries = []types.ObservabilityDeadLetterEntry{bad, good}
	store.mockObservabilityStore.mu.Unlock()
	store.recordCalls.Store(0)
	res = f.deliverDLQChunk(live, store.snapshotEntries())
	require.Equal(t, 1, res.delivered)
	require.Equal(t, []int64{1}, res.rejectedIDs)
	require.Equal(t, int64(1), sent.Load())
	require.Equal(t, int64(1), store.recordCalls.Load())
	remaining := store.snapshotEntries()
	require.Len(t, remaining, 1)
	require.Equal(t, "bad", remaining[0].EventID)
}

func TestForwarderCoverage_DrainDLQForAutoRedrivePaths(t *testing.T) {
	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	coverageSeedDLQ(t, store, 3, 0)
	// Unstarted forwarders: the drain runs on the test goroutine only.
	f := coverageUnstarted(t, store, coverageConfig(testHTTPClient()))
	require.NoError(t, f.ReloadConfig(context.Background()))

	// Cancelled lifecycle ctx: reports cancelled with nothing processed.
	f.cancel()
	resp, rejected := f.drainDLQForAutoRedrive(0, nil)
	require.Equal(t, "redrive cancelled", resp.Message)
	require.Equal(t, 0, rejected)

	// Fresh forwarder: failing receiver pauses immediately.
	f2 := coverageUnstarted(t, store, coverageConfig(testHTTPClient()))
	require.NoError(t, f2.ReloadConfig(context.Background()))
	f2.failing.Store(true)
	resp, _ = f2.drainDLQForAutoRedrive(0, nil)
	require.Contains(t, resp.Message, "receiver failing; paused")

	// Webhook disabled: the drain stops and reports it.
	f2.failing.Store(false)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", Enabled: false})
	require.NoError(t, f2.ReloadConfig(context.Background()))
	resp, _ = f2.drainDLQForAutoRedrive(0, nil)
	require.Contains(t, resp.Message, "webhook not configured or disabled")

	// Eligibility read error: reported and no rows are sent.
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: "http://127.0.0.1:1/h", Enabled: true})
	require.NoError(t, f2.ReloadConfig(context.Background()))
	store.failEligible.Store(true)
	resp, _ = f2.drainDLQForAutoRedrive(0, nil)
	require.Contains(t, resp.Message, "failed to read dead letter queue")
	require.Len(t, store.snapshotEntries(), 3)
}

func TestForwarderCoverage_DrainDLQForAutoRedriveDeliversRejectsAndPausesOnOutage(t *testing.T) {
	store := newCoverageStore()
	ids := coverageSeedDLQ(t, store, 5, 0)
	var mu sync.Mutex
	var failAll atomic.Bool
	var sends atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sends.Add(1)
		if failAll.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		body, _ := io.ReadAll(r.Body)
		var batch types.ObservabilityEventBatch
		_ = json.Unmarshal(body, &batch)
		mu.Lock()
		defer mu.Unlock()
		for _, ev := range batch.Events {
			if ev.EventID == ids[1] {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
		}
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)
	cfg := &types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true}
	store.SetWebhookConfig(cfg)
	// Unstarted forwarder with the chunk size and attempt limit set up front:
	// f.cfg is never written after construction.
	drainCfg := coverageConfig(testHTTPClient())
	drainCfg.BatchSize = 2
	drainCfg.MaxAttempts = 1
	f := coverageUnstarted(t, store, drainCfg)
	require.NoError(t, f.ReloadConfig(context.Background()))

	resp, rejected := f.drainDLQForAutoRedrive(0, nil)
	require.False(t, resp.Success, "a rejected row makes the drain unsuccessful")
	require.Equal(t, 4, resp.Processed)
	require.Equal(t, 1, resp.Failed)
	require.Equal(t, 1, rejected)
	require.Contains(t, resp.Message, "1 rejected")
	remaining := store.snapshotEntries()
	require.Len(t, remaining, 1)
	require.Equal(t, ids[1], remaining[0].EventID)
	require.Equal(t, 1, remaining[0].RetryCount, "rejected row has retry_count incremented and stays eligible")
	require.False(t, f.failing.Load(), "a 400 rejection never enters failing state")

	// Receiver goes down mid-drain: the drain pauses with an outage and rows stay.
	coverageSeedDLQ(t, store, 3, 0)
	failAll.Store(true)
	sends.Store(0)
	resp, _ = f.drainDLQForAutoRedrive(0, nil)
	require.False(t, resp.Success)
	require.Contains(t, resp.Message, "paused after failure")
	require.True(t, f.failing.Load())
	require.GreaterOrEqual(t, sends.Load(), int64(1))
	require.Len(t, store.snapshotEntries(), 4, "outage rows plus the rejected row stay in the DLQ")

	// Drain while failing: paused immediately with no send.
	sends.Store(0)
	resp, _ = f.drainDLQForAutoRedrive(0, nil)
	require.Contains(t, resp.Message, "receiver failing; paused")
	require.Equal(t, int64(0), sends.Load())
}

func TestForwarderCoverage_DrainDLQForAutoRedriveDeleteFailureAndCancellation(t *testing.T) {
	store := newCoverageStore()
	coverageSeedDLQ(t, store, 2, 0)
	srv, _ := coverageStatusServer(t, 200)
	cfg := &types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true}
	store.SetWebhookConfig(cfg)
	// Unstarted forwarders, one per phase, each built with the settings it
	// needs: f.cfg is never written after construction.
	singleAttempt := func() ObservabilityForwarderConfig {
		c := coverageConfig(testHTTPClient())
		c.MaxAttempts = 1
		return c
	}
	f := coverageUnstarted(t, store, singleAttempt())
	require.NoError(t, f.ReloadConfig(context.Background()))

	// Delete fails after delivery: reported, no further sends.
	store.failDelete.Store(true)
	resp, _ := f.drainDLQForAutoRedrive(0, nil)
	require.Contains(t, resp.Message, "failed to delete redriven entries from DLQ")
	require.Len(t, store.snapshotEntries(), 2)
	store.failDelete.Store(false)

	// Lifecycle cancelled between chunks: reported as cancelled.
	cancelCfg := singleAttempt()
	cancelCfg.BatchSize = 1
	f2 := coverageUnstarted(t, store, cancelCfg)
	require.NoError(t, f2.ReloadConfig(context.Background()))
	f2.cancel()
	resp, _ = f2.drainDLQForAutoRedrive(0, nil)
	require.Equal(t, "redrive cancelled", resp.Message)

	// Rows already rejected earlier in the run are skipped (kept in place, no resend).
	f3 := coverageUnstarted(t, store, singleAttempt())
	entries := store.snapshotEntries()
	prior := map[int64]struct{}{entries[0].ID: {}}
	srv2, sends := coverageStatusServer(t, 200)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: srv2.URL, Enabled: true})
	require.NoError(t, f3.ReloadConfig(context.Background()))
	resp, rejected := f3.drainDLQForAutoRedrive(0, prior)
	require.False(t, resp.Success)
	require.Equal(t, 1, resp.Processed)
	require.Equal(t, 1, resp.Failed, "previously rejected rows count as failed for this run")
	require.Equal(t, 1, rejected)
	require.Equal(t, int64(1), sends.Load(), "the previously rejected row is not re-sent")
	left := store.snapshotEntries()
	require.Len(t, left, 1)
	require.Equal(t, entries[0].ID, left[0].ID)
}

func TestForwarderCoverage_SplitAndDeliverDLQChunkStopsOnLeftFailure(t *testing.T) {
	store := newCoverageStore()
	coverageSeedDLQ(t, store, 4, 0)
	srv, sends := coverageStatusServer(t, 503)
	cfg := &types.ObservabilityWebhookConfig{ID: "g", URL: srv.URL, Enabled: true}
	store.SetWebhookConfig(cfg)
	// Unstarted forwarders with the single-attempt limit set up front, so
	// f.cfg is never written after construction.
	singleAttempt := func() ObservabilityForwarderConfig {
		c := coverageConfig(testHTTPClient())
		c.MaxAttempts = 1
		return c
	}
	f := coverageUnstarted(t, store, singleAttempt())
	require.NoError(t, f.ReloadConfig(context.Background()))

	// Left half fails with an outage: the right half is never attempted.
	res := f.splitAndDeliverDLQChunk(cfg, store.snapshotEntries())
	require.Error(t, res.outageErr)
	require.Equal(t, int64(1), sends.Load(), "only the left half is attempted")
	require.True(t, f.failing.Load())
	require.Len(t, store.snapshotEntries(), 4)

	// Left half cannot be deleted after delivery: the split stops with delErr.
	srvOK, _ := coverageStatusServer(t, 200)
	cfgOK := &types.ObservabilityWebhookConfig{ID: "g", URL: srvOK.URL, Enabled: true}
	f2 := coverageUnstarted(t, store, singleAttempt())
	require.NoError(t, f2.ReloadConfig(context.Background()))
	store.failDelete.Store(true)
	res = f2.splitAndDeliverDLQChunk(cfgOK, store.snapshotEntries())
	require.ErrorIs(t, res.delErr, errCoverageStorage)
	store.failDelete.Store(false)

	// Successful halves are summed.
	f3 := coverageUnstarted(t, store, singleAttempt())
	require.NoError(t, f3.ReloadConfig(context.Background()))
	res = f3.splitAndDeliverDLQChunk(cfgOK, store.snapshotEntries())
	require.NoError(t, res.outageErr)
	require.NoError(t, res.delErr)
	require.Equal(t, 4, res.delivered)
	require.Empty(t, store.snapshotEntries())
}
