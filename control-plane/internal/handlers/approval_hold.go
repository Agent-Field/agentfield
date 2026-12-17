package handlers

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/google/uuid"
)

const (
	defaultApprovalHoldSweepInterval = 10 * time.Second
	defaultApprovalHoldClaimLeaseTTL = 30 * time.Second
	defaultApprovalHoldWorkers       = 8
	initialApprovalHoldRetryBackoff  = 150 * time.Millisecond
	maxApprovalHoldRetryBackoff      = 2 * time.Second
)

var (
	pendingApprovalConfigMu sync.RWMutex
	pendingApprovalConfig   config.AuthorizationConfig

	approvalHoldManagerMu      sync.RWMutex
	defaultApprovalHoldManager *ApprovalHoldManager
)

// SetPendingApprovalConfig sets the process-wide authorization config governing
// pending-approval call holding. Safe to call at server startup and in tests.
func SetPendingApprovalConfig(cfg config.AuthorizationConfig) {
	pendingApprovalConfigMu.Lock()
	defer pendingApprovalConfigMu.Unlock()
	pendingApprovalConfig = cfg
}

// GetPendingApprovalConfig returns the current pending-approval config.
func GetPendingApprovalConfig() config.AuthorizationConfig {
	pendingApprovalConfigMu.RLock()
	defer pendingApprovalConfigMu.RUnlock()
	return pendingApprovalConfig
}

// SetApprovalHoldManager registers the process-wide ApprovalHoldManager.
func SetApprovalHoldManager(m *ApprovalHoldManager) {
	approvalHoldManagerMu.Lock()
	defer approvalHoldManagerMu.Unlock()
	defaultApprovalHoldManager = m
}

// GetApprovalHoldManager returns the registered ApprovalHoldManager, or nil.
func GetApprovalHoldManager() *ApprovalHoldManager {
	approvalHoldManagerMu.RLock()
	defer approvalHoldManagerMu.RUnlock()
	return defaultApprovalHoldManager
}

// ApprovalHoldManager owns the durable hold queue for calls targeting agents
// in pending_approval status: FIFO release on approval with post-approval
// policy re-evaluation, failure on rejection/removal/suspension, bounded
// timeout sweeps, restart recovery, and multi-replica claim safety.
type ApprovalHoldManager struct {
	store             ExecutionStore
	payloads          services.PayloadStore
	webhooks          services.WebhookDispatcher
	accessEvaluator   *services.AccessEvaluator
	triggerDispatcher *services.TriggerDispatcher
	agentCallTimeout  time.Duration
	internalToken     string
	authConfig        config.AuthorizationConfig
	instanceID        string
	sweepInterval     time.Duration
	claimLeaseTTL     time.Duration

	nodeLocks       sync.Map      // agentNodeID -> *sync.Mutex
	nodeBackoff     sync.Map      // agentNodeID -> time.Duration
	retryScheduled  sync.Map      // agentNodeID -> struct{}
	reconcileQueued sync.Map      // agentNodeID -> struct{}: a periodic reconcile is queued or running
	nodeSem         chan struct{} // bounds concurrent per-agent reconcile workers

	mu         sync.Mutex
	started    bool
	loopCtx    context.Context
	cancelLoop context.CancelFunc
	wg         sync.WaitGroup
}

// ApprovalHoldManagerConfig bundles dependencies for NewApprovalHoldManager.
type ApprovalHoldManagerConfig struct {
	Store             ExecutionStore
	Payloads          services.PayloadStore
	Webhooks          services.WebhookDispatcher
	AccessEvaluator   *services.AccessEvaluator
	TriggerDispatcher *services.TriggerDispatcher
	AgentCallTimeout  time.Duration
	InternalToken     string
	AuthConfig        config.AuthorizationConfig
	SweepInterval     time.Duration
	ClaimLeaseTTL     time.Duration
	InstanceID        string
}

// NewApprovalHoldManager constructs an ApprovalHoldManager.
func NewApprovalHoldManager(cfg ApprovalHoldManagerConfig) *ApprovalHoldManager {
	sweepInterval := cfg.SweepInterval
	if sweepInterval <= 0 {
		sweepInterval = defaultApprovalHoldSweepInterval
	}
	leaseTTL := cfg.ClaimLeaseTTL
	if leaseTTL <= 0 {
		leaseTTL = defaultApprovalHoldClaimLeaseTTL
	}
	instanceID := strings.TrimSpace(cfg.InstanceID)
	if instanceID == "" {
		instanceID = uuid.NewString()
	}
	timeout := cfg.AgentCallTimeout
	if timeout <= 0 {
		timeout = config.DefaultAgentCallTimeout
	}
	return &ApprovalHoldManager{
		store:             cfg.Store,
		payloads:          cfg.Payloads,
		webhooks:          cfg.Webhooks,
		accessEvaluator:   cfg.AccessEvaluator,
		triggerDispatcher: cfg.TriggerDispatcher,
		agentCallTimeout:  timeout,
		internalToken:     cfg.InternalToken,
		authConfig:        cfg.AuthConfig,
		instanceID:        instanceID,
		sweepInterval:     sweepInterval,
		claimLeaseTTL:     leaseTTL,
		nodeSem:           make(chan struct{}, defaultApprovalHoldWorkers),
	}
}

func (m *ApprovalHoldManager) holdStore() (storage.PendingApprovalCallStore, bool) {
	if m == nil || m.store == nil {
		return nil, false
	}
	hs, ok := m.store.(storage.PendingApprovalCallStore)
	return hs, ok
}

func (m *ApprovalHoldManager) nodeLock(agentID string) *sync.Mutex {
	val, _ := m.nodeLocks.LoadOrStore(agentID, &sync.Mutex{})
	return val.(*sync.Mutex)
}

func (m *ApprovalHoldManager) baseContext() context.Context {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.loopCtx != nil {
		return m.loopCtx
	}
	return context.Background()
}

// Start launches the unconditional background sweep/reconciliation loop.
func (m *ApprovalHoldManager) Start(ctx context.Context) {
	if m == nil {
		return
	}
	m.mu.Lock()
	if m.started {
		m.mu.Unlock()
		return
	}
	if ctx == nil {
		ctx = context.Background()
	}
	m.loopCtx, m.cancelLoop = context.WithCancel(ctx)
	m.started = true
	loopCtx := m.loopCtx
	m.wg.Add(1)
	m.mu.Unlock()

	go func() {
		defer m.wg.Done()
		ticker := time.NewTicker(m.sweepInterval)
		defer ticker.Stop()
		for {
			select {
			case <-loopCtx.Done():
				return
			case <-ticker.C:
				m.SweepExpired(loopCtx)
				m.reconcileAllAsync(loopCtx)
			}
		}
	}()
}

// Stop cancels background sweeps and waits for in-flight settlement goroutines.
func (m *ApprovalHoldManager) Stop() {
	if m == nil {
		return
	}
	m.mu.Lock()
	cancel := m.cancelLoop
	m.started = false
	m.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	m.wg.Wait()
}

func (m *ApprovalHoldManager) recoveryContext(fallback context.Context) context.Context {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.loopCtx != nil {
		return m.loopCtx
	}
	if fallback != nil {
		return fallback
	}
	return context.Background()
}

// Recover triggers startup recovery over all durable pending_approval_calls rows
// without blocking server startup on any slow agent.
func (m *ApprovalHoldManager) Recover(ctx context.Context) {
	if m == nil {
		return
	}
	if ctx == nil {
		ctx = context.Background()
	}
	m.SweepExpired(ctx)
	m.reconcileAllAsync(m.recoveryContext(ctx))
}

// NotifyApproved schedules asynchronous FIFO settlement after tags are approved.
func (m *ApprovalHoldManager) NotifyApproved(agentID string) {
	if m == nil || strings.TrimSpace(agentID) == "" {
		return
	}
	m.spawnAsync(func(ctx context.Context) {
		m.SettleAgent(ctx, agentID)
	})
}

// NotifyRejected schedules asynchronous failure of all held calls after tags are rejected.
func (m *ApprovalHoldManager) NotifyRejected(agentID, reason string) {
	if m == nil || strings.TrimSpace(agentID) == "" {
		return
	}
	m.spawnAsync(func(ctx context.Context) {
		m.FailRejectedAgent(ctx, agentID, reason)
	})
}

// NotifySuspended schedules asynchronous failure of all held calls after node suspension.
func (m *ApprovalHoldManager) NotifySuspended(agentID, reason string) {
	if m == nil || strings.TrimSpace(agentID) == "" {
		return
	}
	m.spawnAsync(func(ctx context.Context) {
		m.FailSuspendedAgent(ctx, agentID, reason)
	})
}

// NotifyRemoved schedules asynchronous failure of all held calls after node removal.
func (m *ApprovalHoldManager) NotifyRemoved(agentID string) {
	if m == nil || strings.TrimSpace(agentID) == "" {
		return
	}
	m.spawnAsync(func(ctx context.Context) {
		m.FailRemovedAgent(ctx, agentID)
	})
}

// TriggerWebhook notifies the configured webhook dispatcher for executionID.
func (m *ApprovalHoldManager) TriggerWebhook(executionID string) {
	if m == nil || m.webhooks == nil || executionID == "" {
		return
	}
	if err := m.webhooks.Notify(context.Background(), executionID); err != nil {
		logger.Logger.Warn().Err(err).Str("execution_id", executionID).Msg("approval hold: failed to enqueue webhook delivery")
	}
}

func (m *ApprovalHoldManager) spawnAsync(fn func(ctx context.Context)) {
	ctx := m.baseContext()
	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		fn(ctx)
	}()
}

// ReconcileAll inspects every agent with active held rows and settles each one
// concurrently using a bounded worker pool so one slow agent cannot block others.
// Agents currently being settled on this replica are skipped via TryLock.
func (m *ApprovalHoldManager) ReconcileAll(ctx context.Context) {
	hs, ok := m.holdStore()
	if !ok {
		return
	}
	nodeIDs, err := hs.ListDistinctPendingApprovalNodeIDs(ctx)
	if err != nil {
		logger.Logger.Warn().Err(err).Msg("approval hold: failed to list distinct pending node IDs")
		return
	}
	var wg sync.WaitGroup
	for _, nodeID := range nodeIDs {
		if ctx.Err() != nil {
			break
		}
		select {
		case m.nodeSem <- struct{}{}:
		case <-ctx.Done():
			wg.Wait()
			return
		}
		wg.Add(1)
		go func(id string) {
			defer func() {
				<-m.nodeSem
				wg.Done()
			}()
			m.settleAgentTryLock(ctx, id)
		}(nodeID)
	}
	wg.Wait()
}

// reconcileAllAsync dispatches per-agent reconciliation off the sweep goroutine
// using the bounded worker pool so neither startup nor periodic ticks block on one agent.
func (m *ApprovalHoldManager) reconcileAllAsync(ctx context.Context) {
	hs, ok := m.holdStore()
	if !ok {
		return
	}
	nodeIDs, err := hs.ListDistinctPendingApprovalNodeIDs(ctx)
	if err != nil {
		logger.Logger.Warn().Err(err).Msg("approval hold: failed to list distinct pending node IDs")
		return
	}
	for _, nodeID := range nodeIDs {
		if ctx.Err() != nil {
			return
		}
		id := nodeID
		// At most one queued or running reconcile per agent, so ticks do not pile
		// up goroutines behind nodeSem while the store is slow.
		if _, queued := m.reconcileQueued.LoadOrStore(id, struct{}{}); queued {
			continue
		}
		m.wg.Add(1)
		go func() {
			defer m.wg.Done()
			defer m.reconcileQueued.Delete(id)
			select {
			case m.nodeSem <- struct{}{}:
			case <-ctx.Done():
				return
			}
			defer func() { <-m.nodeSem }()
			m.settleAgentTryLock(ctx, id)
		}()
	}
}

func (m *ApprovalHoldManager) scheduleDelayedSettle(agentID string) {
	if m == nil || strings.TrimSpace(agentID) == "" {
		return
	}
	if _, already := m.retryScheduled.LoadOrStore(agentID, struct{}{}); already {
		return
	}
	delay := initialApprovalHoldRetryBackoff
	if prev, ok := m.nodeBackoff.Load(agentID); ok {
		if d, ok := prev.(time.Duration); ok && d > 0 {
			delay = d * 2
			if delay > maxApprovalHoldRetryBackoff {
				delay = maxApprovalHoldRetryBackoff
			}
		}
	}
	m.nodeBackoff.Store(agentID, delay)

	ctx := m.baseContext()
	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		if !sleepWithContext(ctx, delay) {
			m.retryScheduled.Delete(agentID)
			return
		}
		select {
		case m.nodeSem <- struct{}{}:
		case <-ctx.Done():
			m.retryScheduled.Delete(agentID)
			return
		}
		defer func() { <-m.nodeSem }()
		m.retryScheduled.Delete(agentID)
		m.settleAgentTryLock(ctx, agentID)
	}()
}

// SweepExpired claims and times out expired held calls whose target agent is not
// approved. Uses TryLock per agent so one busy agent never stalls expiry for others.
func (m *ApprovalHoldManager) SweepExpired(ctx context.Context) {
	hs, ok := m.holdStore()
	if !ok {
		return
	}
	now := time.Now().UTC()
	expired, err := hs.ListExpiredPendingApprovalCalls(ctx, now, 200)
	if err != nil {
		logger.Logger.Warn().Err(err).Msg("approval hold: failed to list expired calls")
		return
	}
	stateCache := make(map[string]holdAgentState)
	for _, call := range expired {
		if ctx.Err() != nil {
			return
		}
		state, cached := stateCache[call.AgentNodeID]
		if !cached {
			_, state = m.inspectAgentState(ctx, call.AgentNodeID)
			stateCache[call.AgentNodeID] = state
		}
		// Never fail a call in the timeout sweep when agent state cannot be
		// determined due to a transient store error. For an already-approved
		// agent, only fail still-held calls targeting a pooled agent when no
		// instance became ready before the call's deadline.
		if state == holdAgentStateUnknown {
			continue
		}
		approvedNotReady := false
		if state == holdAgentStateApproved {
			if !agenturl.HasInstances(call.AgentNodeID) ||
				agenturl.HasReadyInstance(call.AgentNodeID) {
				continue
			}
			approvedNotReady = true
		}
		mu := m.nodeLock(call.AgentNodeID)
		if !mu.TryLock() {
			continue
		}
		if approvedNotReady && (!agenturl.HasInstances(call.AgentNodeID) || agenturl.HasReadyInstance(call.AgentNodeID)) {
			mu.Unlock()
			continue
		}
		claimed, claimErr := hs.ClaimPendingApprovalCall(ctx, call.ExecutionID, m.instanceID, time.Now().UTC().Add(m.claimLeaseTTL))
		if claimErr == nil && claimed {
			if approvedNotReady {
				m.failApprovedAgentNotReady(ctx, hs, call)
			} else {
				m.expireClaimedCall(ctx, hs, call)
			}
		}
		mu.Unlock()
	}
}

// SettleAgent inspects agentID's persisted state and settles all held calls for it.
func (m *ApprovalHoldManager) SettleAgent(ctx context.Context, agentID string) {
	hs, ok := m.holdStore()
	if !ok || strings.TrimSpace(agentID) == "" {
		return
	}
	mu := m.nodeLock(agentID)
	mu.Lock()
	retryLater := m.settleAgentLocked(ctx, hs, agentID)
	mu.Unlock()
	if retryLater {
		m.scheduleDelayedSettle(agentID)
	}
}

func (m *ApprovalHoldManager) settleAgentTryLock(ctx context.Context, agentID string) {
	hs, ok := m.holdStore()
	if !ok || strings.TrimSpace(agentID) == "" {
		return
	}
	mu := m.nodeLock(agentID)
	if !mu.TryLock() {
		return
	}
	retryLater := m.settleAgentLocked(ctx, hs, agentID)
	mu.Unlock()
	if retryLater {
		m.scheduleDelayedSettle(agentID)
	}
}

func (m *ApprovalHoldManager) settleAgentLocked(ctx context.Context, hs storage.PendingApprovalCallStore, agentID string) (retryLater bool) {
	agent, state := m.inspectAgentState(ctx, agentID)
	switch state {
	case holdAgentStateUnknown:
		// Transient storage error: leave rows held and retry on the next tick.
		return false
	case holdAgentStateMissing:
		m.failAllHeldLocked(ctx, hs, agentID, types.ExecutionReasonAgentRemoved,
			fmt.Sprintf("target agent '%s' was removed before tag approval completed", agentID))
	case holdAgentStateSuspended:
		m.failAllHeldLocked(ctx, hs, agentID, "agent_suspended", "agent is suspended")
	case holdAgentStateRejected:
		m.failAllHeldLocked(ctx, hs, agentID, types.ExecutionReasonAgentApprovalRejected,
			fmt.Sprintf("target agent '%s' tag approval was rejected", agentID))
	case holdAgentStatePending:
		// Still pending approval; only expire rows whose deadline passed.
		m.expireDueForAgentLocked(ctx, hs, agentID)
	case holdAgentStateApproved:
		return m.drainApprovedLocked(ctx, hs, agentID, agent)
	}
	return false
}

// FailRejectedAgent fails all held calls for agentID with agent_approval_rejected.
func (m *ApprovalHoldManager) FailRejectedAgent(ctx context.Context, agentID, reason string) {
	hs, ok := m.holdStore()
	if !ok || strings.TrimSpace(agentID) == "" {
		return
	}
	mu := m.nodeLock(agentID)
	mu.Lock()
	defer mu.Unlock()

	msg := fmt.Sprintf("target agent '%s' tag approval was rejected", agentID)
	if trimmed := strings.TrimSpace(reason); trimmed != "" {
		msg = fmt.Sprintf("%s: %s", msg, trimmed)
	}
	m.failAllHeldLocked(ctx, hs, agentID, types.ExecutionReasonAgentApprovalRejected, msg)
}

// FailSuspendedAgent fails all held calls for agentID with agent_suspended.
func (m *ApprovalHoldManager) FailSuspendedAgent(ctx context.Context, agentID, _ string) {
	hs, ok := m.holdStore()
	if !ok || strings.TrimSpace(agentID) == "" {
		return
	}
	mu := m.nodeLock(agentID)
	mu.Lock()
	defer mu.Unlock()

	m.failAllHeldLocked(ctx, hs, agentID, "agent_suspended", "agent is suspended")
}

// FailRemovedAgent fails all held calls for agentID with agent_removed.
func (m *ApprovalHoldManager) FailRemovedAgent(ctx context.Context, agentID string) {
	hs, ok := m.holdStore()
	if !ok || strings.TrimSpace(agentID) == "" {
		return
	}
	mu := m.nodeLock(agentID)
	mu.Lock()
	defer mu.Unlock()

	m.failAllHeldLocked(ctx, hs, agentID, types.ExecutionReasonAgentRemoved,
		fmt.Sprintf("target agent '%s' was removed before tag approval completed", agentID))
}

type holdAgentState int

const (
	holdAgentStatePending holdAgentState = iota
	holdAgentStateApproved
	holdAgentStateRejected
	holdAgentStateSuspended
	holdAgentStateMissing
	holdAgentStateUnknown
)

type approvalNodeSuspensionLookup interface {
	GetNodeSuspension(ctx context.Context, nodeID string) (*types.SuspendedNode, error)
}

func (m *ApprovalHoldManager) inspectAgentState(ctx context.Context, agentID string) (*types.AgentNode, holdAgentState) {
	// Check primary-key suspension table directly if available.
	if lookup, ok := m.store.(approvalNodeSuspensionLookup); ok {
		if susp, err := lookup.GetNodeSuspension(ctx, agentID); err == nil && susp != nil {
			return nil, holdAgentStateSuspended
		}
	}

	agent, err := m.store.GetAgent(ctx, agentID)
	if err != nil || agent == nil {
		versions, listErr := m.store.ListAgentVersions(ctx, agentID)
		if listErr != nil {
			logger.Logger.Warn().
				Err(listErr).
				AnErr("get_agent_err", err).
				Str("agent_id", agentID).
				Msg("approval hold: storage error inspecting agent state; skipping tick")
			return nil, holdAgentStateUnknown
		}
		if len(versions) == 0 {
			if err != nil && !isAgentNotFoundError(err) && !errors.Is(err, sql.ErrNoRows) {
				logger.Logger.Warn().
					Err(err).
					Str("agent_id", agentID).
					Msg("approval hold: non-not-found error from GetAgent; skipping tick")
				return nil, holdAgentStateUnknown
			}
			return nil, holdAgentStateMissing
		}
		for _, v := range versions {
			if v != nil && v.Suspension != nil {
				return v, holdAgentStateSuspended
			}
		}
		if selected, _ := selectVersionedAgent(versions); selected != nil {
			return selected, holdAgentStateApproved
		}
		for _, v := range versions {
			if v != nil && v.LifecycleStatus == types.AgentStatusPendingApproval {
				return v, holdAgentStatePending
			}
		}
		for _, v := range versions {
			if v != nil && v.LifecycleStatus == types.AgentStatusOffline && len(v.ApprovedTags) == 0 {
				return v, holdAgentStateRejected
			}
		}
		return versions[0], holdAgentStateApproved
	}

	if agent.Suspension != nil {
		return agent, holdAgentStateSuspended
	}
	if agent.LifecycleStatus == types.AgentStatusPendingApproval {
		return agent, holdAgentStatePending
	}
	if agent.LifecycleStatus == types.AgentStatusOffline && len(agent.ApprovedTags) == 0 {
		return agent, holdAgentStateRejected
	}
	return agent, holdAgentStateApproved
}

func (m *ApprovalHoldManager) releaseClaim(ctx context.Context, hs storage.PendingApprovalCallStore, executionID string) {
	base := ctx
	if base == nil {
		base = context.Background()
	}
	releaseCtx, cancel := context.WithTimeout(context.WithoutCancel(base), 5*time.Second)
	defer cancel()
	if err := hs.ReleasePendingApprovalCallClaim(releaseCtx, executionID, m.instanceID); err != nil {
		logger.Logger.Warn().Err(err).Str("execution_id", executionID).Msg("approval hold: failed to release claim")
	}
}

func (m *ApprovalHoldManager) settleClaimed(ctx context.Context, hs storage.PendingApprovalCallStore, executionID, finalState string, settledAt time.Time) {
	base := ctx
	if base == nil {
		base = context.Background()
	}
	settleCtx, cancel := context.WithTimeout(context.WithoutCancel(base), 5*time.Second)
	defer cancel()
	if _, err := hs.SettleClaimedPendingApprovalCall(settleCtx, executionID, m.instanceID, finalState, settledAt); err != nil {
		logger.Logger.Warn().Err(err).Str("execution_id", executionID).Str("final_state", finalState).Msg("approval hold: failed to settle claimed call")
	}
}

func settleStateForNonWaitingExecution(exec *types.Execution, fallback string) string {
	if exec == nil {
		return fallback
	}
	switch exec.Status {
	case types.ExecutionStatusCancelled:
		return types.PendingApprovalCallStateCancelled
	case types.ExecutionStatusQueued, types.ExecutionStatusRunning, types.ExecutionStatusSucceeded:
		return types.PendingApprovalCallStateDispatched
	case types.ExecutionStatusTimeout:
		return types.PendingApprovalCallStateTimedOut
	default:
		return fallback
	}
}

func (m *ApprovalHoldManager) expireDueForAgentLocked(ctx context.Context, hs storage.PendingApprovalCallStore, agentID string) {
	now := time.Now().UTC()
	calls, err := hs.ListReleasablePendingApprovalCalls(ctx, agentID, now, 200)
	if err != nil {
		return
	}
	for _, call := range calls {
		if now.Before(call.ExpiresAt) {
			continue
		}
		claimed, claimErr := hs.ClaimPendingApprovalCall(ctx, call.ExecutionID, m.instanceID, time.Now().UTC().Add(m.claimLeaseTTL))
		if claimErr == nil && claimed {
			m.expireClaimedCall(ctx, hs, call)
		}
	}
}

func (m *ApprovalHoldManager) expireClaimedCall(ctx context.Context, hs storage.PendingApprovalCallStore, call *types.PendingApprovalCall) {
	waitDur := call.ExpiresAt.Sub(call.HeldAt)
	if waitDur <= 0 {
		waitDur = m.authConfig.EffectivePendingApprovalWaitTimeout()
	}
	msg := fmt.Sprintf("timed out after %s waiting for tag approval of agent '%s'", waitDur.Round(time.Second), call.AgentNodeID)
	m.terminateClaimedCall(ctx, hs, call, types.ExecutionStatusTimeout, types.ExecutionReasonAgentApprovalTimeout, msg, types.PendingApprovalCallStateTimedOut, true)
}

func (m *ApprovalHoldManager) failApprovedAgentNotReady(ctx context.Context, hs storage.PendingApprovalCallStore, call *types.PendingApprovalCall) {
	msg := fmt.Sprintf("agent '%s' was approved but no instance became ready before the call's deadline", call.AgentNodeID)
	m.terminateClaimedCall(ctx, hs, call, types.ExecutionStatusFailed, types.ExecutionReasonAgentNotReady, msg, types.PendingApprovalCallStateFailed, false)
}

func (m *ApprovalHoldManager) terminateClaimedCall(ctx context.Context, hs storage.PendingApprovalCallStore, call *types.PendingApprovalCall, status types.ExecutionStatus, reason, msg, holdFinalState string, emitAccessDeny bool) {
	exec, err := m.store.GetExecutionRecord(ctx, call.ExecutionID)
	if err != nil {
		m.releaseClaim(ctx, hs, call.ExecutionID)
		return
	}
	now := time.Now().UTC()
	if exec == nil || exec.Status != types.ExecutionStatusWaiting {
		finalState := settleStateForNonWaitingExecution(exec, holdFinalState)
		m.settleClaimed(ctx, hs, call.ExecutionID, finalState, now)
		return
	}
	m.terminateHeldExecution(ctx, hs, call, exec, status, reason, msg, holdFinalState, emitAccessDeny)
}

func (m *ApprovalHoldManager) failAllHeldLocked(ctx context.Context, hs storage.PendingApprovalCallStore, agentID, reason, message string) {
	for {
		calls, err := hs.ListReleasablePendingApprovalCalls(ctx, agentID, time.Now().UTC(), 100)
		if err != nil {
			logger.Logger.Warn().Err(err).Str("agent_id", agentID).Msg("approval hold: failed to list held calls for failure settlement")
			return
		}
		if len(calls) == 0 {
			return
		}
		progressed := 0
		for _, call := range calls {
			if ctx.Err() != nil {
				return
			}
			claimed, claimErr := hs.ClaimPendingApprovalCall(ctx, call.ExecutionID, m.instanceID, time.Now().UTC().Add(m.claimLeaseTTL))
			if claimErr != nil || !claimed {
				continue
			}
			exec, execErr := m.store.GetExecutionRecord(ctx, call.ExecutionID)
			if execErr != nil {
				m.releaseClaim(ctx, hs, call.ExecutionID)
				continue
			}
			progressed++
			if exec == nil || exec.Status != types.ExecutionStatusWaiting {
				finalState := settleStateForNonWaitingExecution(exec, types.PendingApprovalCallStateFailed)
				m.settleClaimed(ctx, hs, call.ExecutionID, finalState, time.Now().UTC())
				continue
			}
			m.terminateHeldExecution(ctx, hs, call, exec, types.ExecutionStatusFailed, reason, message, types.PendingApprovalCallStateFailed, true)
		}
		if progressed == 0 {
			return
		}
	}
}

type releaseOutcome int

const (
	releaseOutcomeProgressed releaseOutcome = iota
	releaseOutcomeSkip
	releaseOutcomeStop
	releaseOutcomeRetryLater
)

func (m *ApprovalHoldManager) drainApprovedLocked(ctx context.Context, hs storage.PendingApprovalCallStore, agentID string, initialAgent *types.AgentNode) (retryLater bool) {
	for {
		if ctx.Err() != nil {
			return false
		}
		calls, err := hs.ListReleasablePendingApprovalCalls(ctx, agentID, time.Now().UTC(), 100)
		if err != nil {
			logger.Logger.Warn().Err(err).Str("agent_id", agentID).Msg("approval hold: failed to list releasable calls for approved agent")
			return false
		}
		if len(calls) == 0 {
			m.nodeBackoff.Delete(agentID)
			return false
		}

		agent := initialAgent
		progressed := 0
		for _, call := range calls {
			if ctx.Err() != nil {
				return false
			}

			// Re-check agent state before each item so mid-drain revocation,
			// suspension, removal, or transient store errors take effect immediately.
			freshAgent, state := m.inspectAgentState(ctx, agentID)
			switch state {
			case holdAgentStateUnknown:
				return true
			case holdAgentStatePending:
				// Revoked back to pending_approval mid-drain; leave remaining calls held.
				return false
			case holdAgentStateMissing:
				m.failAllHeldLocked(ctx, hs, agentID, types.ExecutionReasonAgentRemoved,
					fmt.Sprintf("target agent '%s' was removed before tag approval completed", agentID))
				return false
			case holdAgentStateSuspended:
				m.failAllHeldLocked(ctx, hs, agentID, "agent_suspended", "agent is suspended")
				return false
			case holdAgentStateRejected:
				m.failAllHeldLocked(ctx, hs, agentID, types.ExecutionReasonAgentApprovalRejected,
					fmt.Sprintf("target agent '%s' tag approval was rejected", agentID))
				return false
			case holdAgentStateApproved:
				agent = freshAgent
			}

			// For pooled agents, keep held calls queued until at least one healthy
			// instance reports ready; fail expired held calls with agent_not_ready.
			if agenturl.HasInstances(agentID) && !agenturl.HasReadyInstance(agentID) {
				if !time.Now().UTC().Before(call.ExpiresAt) {
					claimed, claimErr := hs.ClaimPendingApprovalCall(ctx, call.ExecutionID, m.instanceID, time.Now().UTC().Add(m.claimLeaseTTL))
					if claimErr == nil && claimed {
						m.failApprovedAgentNotReady(ctx, hs, call)
						progressed++
					}
					continue
				}
				return true
			}

			if call.Kind == types.PendingApprovalCallKindTrigger {
				claimed, claimErr := hs.ClaimPendingApprovalCall(ctx, call.ExecutionID, m.instanceID, time.Now().UTC().Add(m.claimLeaseTTL))
				if claimErr != nil || !claimed {
					continue
				}
				outcome := m.releaseTriggerCall(ctx, hs, call, agent)
				if outcome == releaseOutcomeProgressed {
					progressed++
					m.nodeBackoff.Delete(agentID)
				} else if outcome == releaseOutcomeRetryLater {
					return true
				}
				continue
			}

			outcome := m.releaseExecuteCall(ctx, hs, call, agent)
			switch outcome {
			case releaseOutcomeProgressed:
				progressed++
				m.nodeBackoff.Delete(agentID)
			case releaseOutcomeRetryLater:
				return true
			case releaseOutcomeStop:
				return false
			}
		}

		if progressed == 0 {
			return false
		}
	}
}

func (m *ApprovalHoldManager) releaseTriggerCall(ctx context.Context, hs storage.PendingApprovalCallStore, call *types.PendingApprovalCall, agent *types.AgentNode) releaseOutcome {
	exec, err := m.store.GetExecutionRecord(ctx, call.ExecutionID)
	if err != nil {
		m.releaseClaim(ctx, hs, call.ExecutionID)
		return releaseOutcomeRetryLater
	}
	now := time.Now().UTC()
	if exec == nil || exec.Status != types.ExecutionStatusWaiting {
		finalState := settleStateForNonWaitingExecution(exec, types.PendingApprovalCallStateFailed)
		m.settleClaimed(ctx, hs, call.ExecutionID, finalState, now)
		return releaseOutcomeProgressed
	}
	// Only expire calls that were still held (never claimed for release before expiry).
	if call.State == types.PendingApprovalCallStateHeld && now.After(call.ExpiresAt) {
		m.expireClaimedCall(ctx, hs, call)
		return releaseOutcomeProgressed
	}
	if m.triggerDispatcher == nil {
		m.terminateHeldExecution(ctx, hs, call, exec, types.ExecutionStatusFailed, string(ErrorCategoryInternal), "trigger dispatcher unavailable", types.PendingApprovalCallStateFailed, false)
		return releaseOutcomeProgressed
	}
	if err := m.triggerDispatcher.DispatchHeldEvent(ctx, call, agent); err != nil {
		logger.Logger.Warn().Err(err).Str("execution_id", call.ExecutionID).Msg("approval hold: held trigger dispatch failed")
		m.terminateHeldExecution(
			ctx,
			hs,
			call,
			exec,
			types.ExecutionStatusFailed,
			string(ErrorCategoryInternal),
			fmt.Sprintf("held trigger dispatch failed: %v", err),
			types.PendingApprovalCallStateFailed,
			false,
		)
		return releaseOutcomeProgressed
	}
	finalState := types.PendingApprovalCallStateDispatched
	if curExec, curErr := m.store.GetExecutionRecord(ctx, call.ExecutionID); curErr == nil && curExec != nil && curExec.Status == types.ExecutionStatusCancelled {
		finalState = types.PendingApprovalCallStateCancelled
	}
	m.settleClaimed(ctx, hs, call.ExecutionID, finalState, time.Now().UTC())
	return releaseOutcomeProgressed
}

// releaseExecuteCall releases a single held execute/legacy call with non-blocking
// concurrency pacing, post-approval policy evaluation, and FIFO preservation.
// Never sleeps while holding the per-agent mutex; returns releaseOutcomeRetryLater
// so the caller unlocks and schedules a delayed retry outside the lock.
func (m *ApprovalHoldManager) releaseExecuteCall(ctx context.Context, hs storage.PendingApprovalCallStore, call *types.PendingApprovalCall, agent *types.AgentNode) releaseOutcome {
	if ctx.Err() != nil {
		return releaseOutcomeStop
	}

	claimed, claimErr := hs.ClaimPendingApprovalCall(ctx, call.ExecutionID, m.instanceID, time.Now().UTC().Add(m.claimLeaseTTL))
	if claimErr != nil || !claimed {
		return releaseOutcomeSkip
	}

	exec, err := m.store.GetExecutionRecord(ctx, call.ExecutionID)
	if err != nil {
		m.releaseClaim(ctx, hs, call.ExecutionID)
		return releaseOutcomeRetryLater
	}
	now := time.Now().UTC()
	if exec == nil || exec.Status != types.ExecutionStatusWaiting {
		finalState := settleStateForNonWaitingExecution(exec, types.PendingApprovalCallStateFailed)
		m.settleClaimed(ctx, hs, call.ExecutionID, finalState, now)
		return releaseOutcomeProgressed
	}
	// Only expire calls that were still held (never claimed for release before expiry);
	// an abandoned releasing row for an approved agent is reclaimed and dispatched.
	if call.State == types.PendingApprovalCallStateHeld && now.After(call.ExpiresAt) {
		m.expireClaimedCall(ctx, hs, call)
		return releaseOutcomeProgressed
	}

	// Load stored input payload (falling back to PayloadStore if inline bytes are empty).
	storedBytes := exec.InputPayload
	if len(storedBytes) == 0 && exec.InputURI != nil && *exec.InputURI != "" && m.payloads != nil {
		if rc, loadErr := m.payloads.Open(ctx, *exec.InputURI); loadErr == nil && rc != nil {
			if data, readErr := io.ReadAll(rc); readErr == nil {
				storedBytes = data
			}
			_ = rc.Close()
		}
	}
	stored := types.DecodeStoredExecutionPayload(storedBytes)
	if stored.Input == nil {
		stored.Input = map[string]interface{}{}
	}
	llmEndpoint := extractRequestedLLMEndpoint(ExecuteRequest{Input: stored.Input, Context: stored.Context})

	// Pace gently on concurrency/worker-pool saturation without sleeping under nodeLock.
	pool := getAsyncWorkerPool()
	reserved, stopped := pool.reserveForAdmission()
	if stopped {
		m.releaseClaim(ctx, hs, call.ExecutionID)
		return releaseOutcomeStop
	}
	if !reserved {
		m.releaseClaim(ctx, hs, call.ExecutionID)
		return releaseOutcomeRetryLater
	}

	precondErr := CheckExecutionPreconditions(call.AgentNodeID, llmEndpoint)
	if precondErr != nil {
		pool.releaseReservation()
		var pe *executionPreconditionError
		if errors.As(precondErr, &pe) && pe.Category() == ErrorCategoryConcurrencyLimit {
			m.releaseClaim(ctx, hs, call.ExecutionID)
			return releaseOutcomeRetryLater
		}
		m.terminateHeldExecution(ctx, hs, call, exec, types.ExecutionStatusFailed, string(classifyExecutionError(precondErr)), precondErr.Error(), types.PendingApprovalCallStateFailed, false)
		return releaseOutcomeProgressed
	}

	// Re-check execution record is still waiting before evaluating policy,
	// so a concurrent cancel never triggers a spurious policy decision.
	latestExec, err := m.store.GetExecutionRecord(ctx, call.ExecutionID)
	if err != nil {
		ReleaseExecutionSlot(call.AgentNodeID)
		pool.releaseReservation()
		m.releaseClaim(ctx, hs, call.ExecutionID)
		return releaseOutcomeRetryLater
	}
	if latestExec == nil || latestExec.Status != types.ExecutionStatusWaiting {
		ReleaseExecutionSlot(call.AgentNodeID)
		pool.releaseReservation()
		finalState := settleStateForNonWaitingExecution(latestExec, types.PendingApprovalCallStateFailed)
		m.settleClaimed(ctx, hs, call.ExecutionID, finalState, time.Now().UTC())
		return releaseOutcomeProgressed
	}
	exec = latestExec

	// Post-approval authorization evaluation: emits exactly ONE AccessEvent (allow or deny).
	if m.accessEvaluator != nil && m.authConfig.Enabled {
		outcome := m.accessEvaluator.EvaluateCall(ctx, services.CallAuthInput{
			CallerDID:         call.CallerDID,
			ParentExecutionID: pointerValue(exec.ParentExecutionID),
			TargetAgent:       agent,
			TargetAgentID:     call.AgentNodeID,
			TargetDID:         call.TargetDID,
			FunctionName:      exec.ReasonerID,
			InputParams:       stored.Input,
			ExecutionID:       exec.ExecutionID,
			WorkflowID:        exec.RunID,
		})
		if !outcome.Allowed {
			ReleaseExecutionSlot(call.AgentNodeID)
			pool.releaseReservation()
			reason := outcome.ErrorCode
			if reason == "" {
				reason = outcome.Reason
			}
			msg := outcome.Message
			if msg == "" {
				msg = "access denied by policy"
			}
			// EvaluateCall already emitted the single deny AccessEvent, so emitAccessDeny=false.
			m.terminateHeldExecution(ctx, hs, call, exec, types.ExecutionStatusFailed, reason, msg, types.PendingApprovalCallStateFailed, false)
			return releaseOutcomeProgressed
		}
	}

	// Rebuild preparedExecution from durable storage (restart-safe).
	plan, buildErr := m.rebuildPreparedExecution(ctx, call, exec, agent, stored)
	if buildErr != nil {
		ReleaseExecutionSlot(call.AgentNodeID)
		pool.releaseReservation()
		m.terminateHeldExecution(ctx, hs, call, exec, types.ExecutionStatusFailed, string(classifyExecutionError(buildErr)), buildErr.Error(), types.PendingApprovalCallStateFailed, false)
		return releaseOutcomeProgressed
	}
	plan.slotHeld = true

	// Atomically transition waiting -> queued, ensuring a concurrent cancel wins.
	var transitioned bool
	updatedExec, updateErr := m.store.UpdateExecutionRecord(ctx, exec.ExecutionID, func(current *types.Execution) (*types.Execution, error) {
		if current == nil {
			return nil, fmt.Errorf("execution %s not found", exec.ExecutionID)
		}
		if current.Status != types.ExecutionStatusWaiting {
			return current, nil
		}
		current.Status = types.ExecutionStatusQueued
		current.StatusReason = nil
		current.InstanceID = plan.exec.InstanceID
		current.UpdatedAt = time.Now().UTC()
		transitioned = true
		return current, nil
	})
	if updateErr != nil {
		agenturl.ReleaseAssignment(ctx, exec.AgentNodeID, exec.ExecutionID)
		plan.releaseSlot()
		pool.releaseReservation()
		m.releaseClaim(ctx, hs, call.ExecutionID)
		return releaseOutcomeRetryLater
	}
	if !transitioned {
		agenturl.ReleaseAssignment(ctx, exec.AgentNodeID, exec.ExecutionID)
		plan.releaseSlot()
		pool.releaseReservation()
		finalState := settleStateForNonWaitingExecution(updatedExec, types.PendingApprovalCallStateFailed)
		m.settleClaimed(ctx, hs, call.ExecutionID, finalState, time.Now().UTC())
		return releaseOutcomeProgressed
	}
	plan.exec = updatedExec

	_ = m.store.UpdateWorkflowExecution(ctx, exec.ExecutionID, func(current *types.WorkflowExecution) (*types.WorkflowExecution, error) {
		if current == nil {
			return nil, nil
		}
		if current.Status != string(types.ExecutionStatusWaiting) {
			return current, nil
		}
		current.Status = string(types.ExecutionStatusQueued)
		current.StatusReason = nil
		current.InstanceID = plan.exec.InstanceID
		current.UpdatedAt = time.Now().UTC()
		return current, nil
	})

	m.settleClaimed(ctx, hs, call.ExecutionID, types.PendingApprovalCallStateDispatched, time.Now().UTC())

	controller := newExecutionController(m.store, m.payloads, m.webhooks, m.agentCallTimeout, m.internalToken)
	controller.publishExecutionResumedFromApproval(plan)
	controller.publishExecutionQueuedEvent(plan)

	job := asyncExecutionJob{
		controller: controller,
		plan:       *plan,
	}
	plan.slotHeld = false
	if ok := pool.submitReserved(job); !ok {
		pool.releaseReservation()
		shutdownErr := newControlPlaneShutdownError("async execution queue stopped; retry later")
		job.terminateForControlPlaneShutdown(shutdownErr)
		return releaseOutcomeStop
	}

	return releaseOutcomeProgressed
}

func (m *ApprovalHoldManager) rebuildPreparedExecution(
	ctx context.Context,
	call *types.PendingApprovalCall,
	exec *types.Execution,
	agent *types.AgentNode,
	stored types.StoredExecutionPayload,
) (*preparedExecution, error) {
	if agent == nil {
		return nil, fmt.Errorf("agent '%s' not found", call.AgentNodeID)
	}
	copyAgent := *agent
	agent = &copyAgent

	if agent.DeploymentType == "" && agent.Metadata.Custom != nil {
		if v, ok := agent.Metadata.Custom["serverless"]; ok && fmt.Sprint(v) == "true" {
			agent.DeploymentType = "serverless"
		}
	}
	if agent.DeploymentType == "serverless" && (agent.InvocationURL == nil || *agent.InvocationURL == "") {
		endpoint, err := agenturl.ForNode(agent.ID, agent.BaseURL, "execute")
		if err != nil {
			return nil, err
		}
		invocationURL := endpoint.String()
		agent.InvocationURL = &invocationURL
	}

	target := &parsedTarget{
		NodeID:     exec.NodeID,
		TargetName: exec.ReasonerID,
		TargetType: call.TargetType,
	}
	if target.NodeID == "" {
		target.NodeID = call.AgentNodeID
	}
	targetType, err := determineTargetType(agent, target.TargetName)
	if err != nil {
		return nil, err
	}
	target.TargetType = targetType
	if _, err := checkedAgentURL(agent, target); err != nil {
		return nil, err
	}

	instance, endpoint, assignErr := agenturl.AssignExecution(ctx, exec)
	if assignErr != nil {
		return nil, assignErr
	}
	execCopy := *exec
	execCopy.InstanceID = instance
	if endpoint != "" {
		agent.BaseURL = endpoint
	}

	agentPayload := make(map[string]interface{}, len(stored.Input))
	for k, v := range stored.Input {
		agentPayload[k] = v
	}
	var agentPayloadBytes []byte
	if agent.DeploymentType == "serverless" {
		headers := executionHeaders{
			runID:                   execCopy.RunID,
			parentExecutionID:       execCopy.ParentExecutionID,
			sessionID:               execCopy.SessionID,
			actorID:                 execCopy.ActorID,
			replaySourceRunID:       call.ReplaySourceRunID,
			replayBeforeExecutionID: call.ReplayBeforeExecutionID,
			replayMode:              call.ReplayMode,
		}
		agentPayloadBytes, err = json.Marshal(buildServerlessPayload(target, &execCopy, headers, agentPayload))
	} else {
		agentPayloadBytes, err = json.Marshal(agentPayload)
	}
	if err != nil {
		agenturl.ReleaseAssignment(ctx, execCopy.AgentNodeID, execCopy.ExecutionID)
		return nil, fmt.Errorf("encode agent payload: %w", err)
	}

	webhookRegistered, _ := m.store.HasExecutionWebhook(ctx, execCopy.ExecutionID)
	execCopy.WebhookRegistered = webhookRegistered

	recordExecutionDIDs(execCopy.ExecutionID, call.CallerDID, call.TargetDID)

	mode := call.ExecutionMode
	if mode == "" {
		mode = "async"
	}

	return &preparedExecution{
		exec:                    &execCopy,
		requestBody:             agentPayloadBytes,
		agent:                   agent,
		target:                  target,
		targetType:              targetType,
		executionMode:           mode,
		webhookRegistered:       webhookRegistered,
		callerDID:               call.CallerDID,
		targetDID:               call.TargetDID,
		routedVersion:           call.RoutedVersion,
		replaySourceRunID:       call.ReplaySourceRunID,
		replayBeforeExecutionID: call.ReplayBeforeExecutionID,
		replayMode:              call.ReplayMode,
		fromApprovalHold:        true,
	}, nil
}

func (m *ApprovalHoldManager) terminateHeldExecution(
	ctx context.Context,
	hs storage.PendingApprovalCallStore,
	call *types.PendingApprovalCall,
	exec *types.Execution,
	terminalStatus types.ExecutionStatus,
	statusReason string,
	errMsg string,
	holdFinalState string,
	emitAccessDeny bool,
) {
	now := time.Now().UTC()
	var transitioned bool
	updated, err := m.store.UpdateExecutionRecord(ctx, call.ExecutionID, func(current *types.Execution) (*types.Execution, error) {
		if current == nil {
			return nil, fmt.Errorf("execution %s not found", call.ExecutionID)
		}
		if current.Status != types.ExecutionStatusWaiting {
			return current, nil
		}
		current.Status = terminalStatus
		current.StatusReason = &statusReason
		current.ErrorMessage = &errMsg
		current.CompletedAt = pointerTime(now)
		dur := now.Sub(current.StartedAt).Milliseconds()
		if dur < 0 {
			dur = 0
		}
		current.DurationMS = &dur
		current.UpdatedAt = now
		transitioned = true
		return current, nil
	})
	if err != nil {
		logger.Logger.Warn().Err(err).Str("execution_id", call.ExecutionID).Msg("approval hold: failed to update execution record on termination")
		m.releaseClaim(ctx, hs, call.ExecutionID)
		return
	}
	if !transitioned {
		finalState := settleStateForNonWaitingExecution(updated, holdFinalState)
		m.settleClaimed(ctx, hs, call.ExecutionID, finalState, now)
		return
	}

	_ = m.store.UpdateWorkflowExecution(ctx, call.ExecutionID, func(current *types.WorkflowExecution) (*types.WorkflowExecution, error) {
		if current == nil {
			return nil, nil
		}
		if current.Status != string(types.ExecutionStatusWaiting) {
			return current, nil
		}
		current.Status = string(terminalStatus)
		current.StatusReason = &statusReason
		current.ErrorMessage = &errMsg
		current.CompletedAt = pointerTime(now)
		dur := now.Sub(current.StartedAt).Milliseconds()
		if dur < 0 {
			dur = 0
		}
		current.DurationMS = &dur
		current.UpdatedAt = now
		return current, nil
	})

	m.settleClaimed(ctx, hs, call.ExecutionID, holdFinalState, now)

	if call.Kind == types.PendingApprovalCallKindTrigger && m.triggerDispatcher != nil && call.InboundEventID != "" {
		m.triggerDispatcher.FailHeldEvent(ctx, call.InboundEventID, errMsg)
	}

	if emitAccessDeny && m.accessEvaluator != nil && m.authConfig.Enabled && call.Kind != types.PendingApprovalCallKindTrigger {
		m.accessEvaluator.PublishHoldTerminalDenial(ctx, services.CallAuthInput{
			CallerDID:         call.CallerDID,
			ParentExecutionID: pointerValue(exec.ParentExecutionID),
			TargetAgentID:     call.AgentNodeID,
			TargetDID:         call.TargetDID,
			FunctionName:      exec.ReasonerID,
			ExecutionID:       exec.ExecutionID,
			WorkflowID:        exec.RunID,
		}, statusReason)
	}

	if hasWH, whErr := m.store.HasExecutionWebhook(ctx, call.ExecutionID); whErr == nil && hasWH {
		m.TriggerWebhook(call.ExecutionID)
	}

	eventData := map[string]interface{}{
		"error":             errMsg,
		"status_reason":     statusReason,
		"transition_source": "approval_hold_manager",
	}
	if call.CallerDID != "" {
		eventData["caller_did"] = call.CallerDID
	}
	if call.TargetDID != "" {
		eventData["target_did"] = call.TargetDID
	}
	enrichExecutionLifecycleData(eventData, updated, string(terminalStatus))
	ev := events.ExecutionEvent{
		Type:        events.ExecutionFailed,
		ExecutionID: updated.ExecutionID,
		WorkflowID:  updated.RunID,
		AgentNodeID: updated.AgentNodeID,
		Status:      string(terminalStatus),
		Timestamp:   now,
		Data:        eventData,
	}
	if bus := m.store.GetExecutionEventBus(); bus != nil && bus != events.GlobalExecutionEventBus {
		bus.Publish(ev)
	}
	events.GlobalExecutionEventBus.Publish(ev)

	payload, _ := json.Marshal(map[string]interface{}{
		"status_reason": statusReason,
		"error":         errMsg,
	})
	statusStr := string(terminalStatus)
	_ = m.store.StoreWorkflowExecutionEvent(ctx, &types.WorkflowExecutionEvent{
		ExecutionID:  updated.ExecutionID,
		WorkflowID:   updated.RunID,
		RunID:        &updated.RunID,
		EventType:    "execution." + statusStr,
		Status:       &statusStr,
		StatusReason: &statusReason,
		Payload:      payload,
		EmittedAt:    now,
	})
}

func sleepWithContext(ctx context.Context, d time.Duration) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func (c *executionController) publishExecutionResumedFromApproval(plan *preparedExecution) {
	if plan == nil || plan.exec == nil {
		return
	}
	now := time.Now().UTC()
	data := map[string]interface{}{
		"transition_source": "agent_tag_approval",
		"status":            string(types.ExecutionStatusQueued),
		"target_type":       plan.targetType,
		"execution_mode":    plan.executionMode,
	}
	attachPlanDIDs(data, plan)
	enrichExecutionLifecycleData(data, plan.exec, string(types.ExecutionStatusQueued))
	ev := events.ExecutionEvent{
		Type:        events.ExecutionResumed,
		ExecutionID: plan.exec.ExecutionID,
		WorkflowID:  plan.exec.RunID,
		AgentNodeID: plan.exec.AgentNodeID,
		Status:      string(types.ExecutionStatusQueued),
		Timestamp:   now,
		Data:        data,
	}
	if c.eventBus != nil && c.eventBus != events.GlobalExecutionEventBus {
		c.eventBus.Publish(ev)
	}
	events.GlobalExecutionEventBus.Publish(ev)
}
