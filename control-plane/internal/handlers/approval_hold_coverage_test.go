package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

type failingWebhookDispatcher struct {
	err error
}

func (f *failingWebhookDispatcher) Start(context.Context) error { return nil }
func (f *failingWebhookDispatcher) Stop(context.Context) error  { return nil }
func (f *failingWebhookDispatcher) Notify(_ context.Context, _ string) error {
	return f.err
}

type nonHoldStoreForCov struct {
	ExecutionStore
}

type holdManagerStoreStub struct {
	*storage.LocalStorage
	listDistinctErr    error
	listExpiredErr     error
	listReleasableErr  error
	claimErr           error
	claimFalse         bool
	releaseClaimErr    error
	settleClaimedErr   error
	getAgentFn         func(ctx context.Context, id string) (*types.AgentNode, error)
	listVersionsFn     func(ctx context.Context, id string) ([]*types.AgentNode, error)
	getSuspensionFn    func(ctx context.Context, nodeID string) (*types.SuspendedNode, error)
	getExecErr         error
	getExecOnCall      int32
	getExecCalls       atomic.Int32
	updateExecErr      error
	cancelOnUpdate     bool
	returnNonWaitingOn int32
}

func (s *holdManagerStoreStub) ListDistinctPendingApprovalNodeIDs(ctx context.Context) ([]string, error) {
	if s.listDistinctErr != nil {
		return nil, s.listDistinctErr
	}
	return s.LocalStorage.ListDistinctPendingApprovalNodeIDs(ctx)
}

func (s *holdManagerStoreStub) ListExpiredPendingApprovalCalls(ctx context.Context, now time.Time, limit int) ([]*types.PendingApprovalCall, error) {
	if s.listExpiredErr != nil {
		return nil, s.listExpiredErr
	}
	return s.LocalStorage.ListExpiredPendingApprovalCalls(ctx, now, limit)
}

func (s *holdManagerStoreStub) ListReleasablePendingApprovalCalls(ctx context.Context, agentNodeID string, now time.Time, limit int) ([]*types.PendingApprovalCall, error) {
	if s.listReleasableErr != nil {
		return nil, s.listReleasableErr
	}
	return s.LocalStorage.ListReleasablePendingApprovalCalls(ctx, agentNodeID, now, limit)
}

func (s *holdManagerStoreStub) ClaimPendingApprovalCall(ctx context.Context, executionID, leaseOwner string, leaseUntil time.Time) (bool, error) {
	if s.claimErr != nil {
		return false, s.claimErr
	}
	if s.claimFalse {
		return false, nil
	}
	return s.LocalStorage.ClaimPendingApprovalCall(ctx, executionID, leaseOwner, leaseUntil)
}

func (s *holdManagerStoreStub) ReleasePendingApprovalCallClaim(ctx context.Context, executionID, leaseOwner string) error {
	if s.releaseClaimErr != nil {
		return s.releaseClaimErr
	}
	return s.LocalStorage.ReleasePendingApprovalCallClaim(ctx, executionID, leaseOwner)
}

func (s *holdManagerStoreStub) SettleClaimedPendingApprovalCall(ctx context.Context, executionID, leaseOwner, finalState string, settledAt time.Time) (bool, error) {
	if s.settleClaimedErr != nil {
		return false, s.settleClaimedErr
	}
	return s.LocalStorage.SettleClaimedPendingApprovalCall(ctx, executionID, leaseOwner, finalState, settledAt)
}

func (s *holdManagerStoreStub) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	if s.getAgentFn != nil {
		return s.getAgentFn(ctx, id)
	}
	return s.LocalStorage.GetAgent(ctx, id)
}

func (s *holdManagerStoreStub) ListAgentVersions(ctx context.Context, id string) ([]*types.AgentNode, error) {
	if s.listVersionsFn != nil {
		return s.listVersionsFn(ctx, id)
	}
	return s.LocalStorage.ListAgentVersions(ctx, id)
}

func (s *holdManagerStoreStub) GetNodeSuspension(ctx context.Context, nodeID string) (*types.SuspendedNode, error) {
	if s.getSuspensionFn != nil {
		return s.getSuspensionFn(ctx, nodeID)
	}
	return s.LocalStorage.GetNodeSuspension(ctx, nodeID)
}

func (s *holdManagerStoreStub) GetExecutionRecord(ctx context.Context, executionID string) (*types.Execution, error) {
	n := s.getExecCalls.Add(1)
	if s.getExecErr != nil && (s.getExecOnCall == 0 || n == s.getExecOnCall) {
		return nil, s.getExecErr
	}
	exec, err := s.LocalStorage.GetExecutionRecord(ctx, executionID)
	if err == nil && exec != nil && s.returnNonWaitingOn > 0 && n == s.returnNonWaitingOn {
		copied := *exec
		copied.Status = types.ExecutionStatusCancelled
		return &copied, nil
	}
	return exec, err
}

func (s *holdManagerStoreStub) UpdateExecutionRecord(ctx context.Context, executionID string, updater func(*types.Execution) (*types.Execution, error)) (*types.Execution, error) {
	if s.updateExecErr != nil {
		return nil, s.updateExecErr
	}
	if s.cancelOnUpdate {
		_, _ = s.LocalStorage.UpdateExecutionRecord(ctx, executionID, func(cur *types.Execution) (*types.Execution, error) {
			if cur != nil {
				cur.Status = types.ExecutionStatusCancelled
			}
			return cur, nil
		})
	}
	return s.LocalStorage.UpdateExecutionRecord(ctx, executionID, updater)
}

func insertWaitingHeldCall(t *testing.T, ls *storage.LocalStorage, ctx context.Context, execID, agentID, kind string, expiresAt time.Time, inputPayload []byte, inputURI *string) (*types.Execution, *types.PendingApprovalCall) {
	t.Helper()
	now := time.Now().UTC()
	reason := types.ExecutionReasonWaitingForAgentApproval
	exec := &types.Execution{
		ExecutionID:  execID,
		RunID:        "run-" + execID,
		AgentNodeID:  agentID,
		NodeID:       agentID,
		ReasonerID:   "echo",
		Status:       types.ExecutionStatusWaiting,
		StatusReason: &reason,
		InputPayload: inputPayload,
		InputURI:     inputURI,
		StartedAt:    now,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
	call := &types.PendingApprovalCall{
		ExecutionID:    execID,
		AgentNodeID:    agentID,
		Kind:           kind,
		State:          types.PendingApprovalCallStateHeld,
		TargetType:     "reasoner",
		ExecutionMode:  "async",
		InboundEventID: "ev-" + execID,
		TriggerID:      "trig-" + execID,
		HeldAt:         now,
		ExpiresAt:      expiresAt,
	}
	require.NoError(t, ls.CreateExecutionWithPendingApprovalCall(ctx, exec, call, 100, 1000))
	require.NoError(t, ls.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID:   exec.RunID,
		ExecutionID:  execID,
		AgentNodeID:  agentID,
		ReasonerID:   "echo",
		Status:       string(types.ExecutionStatusWaiting),
		StatusReason: &reason,
		StartedAt:    now,
		CreatedAt:    now,
		UpdatedAt:    now,
	}))
	return exec, call
}

func TestApprovalHoldManager_LifecycleAndNotifyHelpers(t *testing.T) {
	ls, ctx := setupApprovalHoldSQLiteStore(t)

	// Nil receiver safety checks.
	var nilMgr *ApprovalHoldManager
	nilMgr.Start(ctx)
	nilMgr.Stop()
	nilMgr.Recover(ctx)
	nilMgr.NotifyApproved("a")
	nilMgr.NotifyRejected("a", "r")
	nilMgr.NotifySuspended("a", "r")
	nilMgr.NotifyRemoved("a")
	nilMgr.TriggerWebhook("e")
	nilMgr.scheduleDelayedSettle("a")

	// Non-hold store safety checks.
	noHoldMgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store: nonHoldStoreForCov{ExecutionStore: ls},
	})
	noHoldMgr.ReconcileAll(ctx)
	noHoldMgr.reconcileAllAsync(ctx)
	noHoldMgr.SweepExpired(ctx)
	noHoldMgr.SettleAgent(ctx, "agent-1")
	noHoldMgr.settleAgentTryLock(ctx, "agent-1")
	noHoldMgr.FailRejectedAgent(ctx, "agent-1", "bad")
	noHoldMgr.FailSuspendedAgent(ctx, "agent-1", "susp")
	noHoldMgr.FailRemovedAgent(ctx, "agent-1")

	// Start with fast sweep interval, duplicate Start no-op, Recover with nil ctx, Stop.
	whFail := &failingWebhookDispatcher{err: errors.New("wh queue full")}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:         ls,
		Webhooks:      whFail,
		SweepInterval: 20 * time.Millisecond,
	})
	// TriggerWebhook with error logs warning without panicking; empty executionID is no-op.
	mgr.TriggerWebhook("")
	mgr.TriggerWebhook("exec-wh-err")

	// recoveryContext with nil loopCtx and nil fallback returns Background.
	require.NotNil(t, mgr.recoveryContext(nil))

	// Insert an already-expired call so Start's ticker sweeps it.
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "agent-life",
		BaseURL:         "http://127.0.0.1:1",
		LifecycleStatus: types.AgentStatusPendingApproval,
		Reasoners:       []types.ReasonerDefinition{{ID: "echo"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))
	insertWaitingHeldCall(t, ls, ctx, "exec-life-exp", "agent-life", types.PendingApprovalCallKindExecute, time.Now().UTC().Add(-time.Minute), []byte(`{"input":{}}`), nil)

	mgr.Start(nil)
	mgr.Start(ctx) // duplicate start is a no-op
	require.NotNil(t, mgr.recoveryContext(nil))
	mgr.Recover(nil)

	require.Eventually(t, func() bool {
		ex, err := ls.GetExecutionRecord(ctx, "exec-life-exp")
		return err == nil && ex != nil && ex.Status == types.ExecutionStatusTimeout
	}, 3*time.Second, 20*time.Millisecond)

	// Test NotifySuspended and NotifyRemoved asynchronously.
	insertWaitingHeldCall(t, ls, ctx, "exec-susp", "agent-susp", types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
	mgr.NotifySuspended("agent-susp", "maintenance")
	require.Eventually(t, func() bool {
		ex, err := ls.GetExecutionRecord(ctx, "exec-susp")
		return err == nil && ex != nil && ex.Status == types.ExecutionStatusFailed && ex.StatusReason != nil && *ex.StatusReason == "agent_suspended"
	}, 3*time.Second, 20*time.Millisecond)

	insertWaitingHeldCall(t, ls, ctx, "exec-rem", "agent-rem", types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
	mgr.NotifyRemoved("agent-rem")
	require.Eventually(t, func() bool {
		ex, err := ls.GetExecutionRecord(ctx, "exec-rem")
		return err == nil && ex != nil && ex.Status == types.ExecutionStatusFailed && ex.StatusReason != nil && *ex.StatusReason == types.ExecutionReasonAgentRemoved
	}, 3*time.Second, 20*time.Millisecond)

	// Empty agentID no-ops on Notify*.
	mgr.NotifyApproved(" ")
	mgr.NotifyRejected(" ", "x")
	mgr.NotifySuspended(" ", "x")
	mgr.NotifyRemoved(" ")

	// scheduleDelayedSettle backoff doubling, dedup, and cancellation on Stop.
	mgr.nodeBackoff.Store("agent-backoff", maxApprovalHoldRetryBackoff)
	mgr.scheduleDelayedSettle("agent-backoff")
	mgr.scheduleDelayedSettle("agent-backoff") // duplicate skipped
	mgr.Stop()
}

func TestApprovalHoldManager_InspectAgentStateAndSettleStateHelpers(t *testing.T) {
	ls, ctx := setupApprovalHoldSQLiteStore(t)

	// settleStateForNonWaitingExecution covers all status branches.
	require.Equal(t, "fallback", settleStateForNonWaitingExecution(nil, "fallback"))
	require.Equal(t, types.PendingApprovalCallStateCancelled, settleStateForNonWaitingExecution(&types.Execution{Status: types.ExecutionStatusCancelled}, "fallback"))
	require.Equal(t, types.PendingApprovalCallStateDispatched, settleStateForNonWaitingExecution(&types.Execution{Status: types.ExecutionStatusQueued}, "fallback"))
	require.Equal(t, types.PendingApprovalCallStateDispatched, settleStateForNonWaitingExecution(&types.Execution{Status: types.ExecutionStatusRunning}, "fallback"))
	require.Equal(t, types.PendingApprovalCallStateDispatched, settleStateForNonWaitingExecution(&types.Execution{Status: types.ExecutionStatusSucceeded}, "fallback"))
	require.Equal(t, types.PendingApprovalCallStateTimedOut, settleStateForNonWaitingExecution(&types.Execution{Status: types.ExecutionStatusTimeout}, "fallback"))
	require.Equal(t, "fallback", settleStateForNonWaitingExecution(&types.Execution{Status: types.ExecutionStatusFailed}, "fallback"))

	// inspectAgentState: direct suspended node via GetNodeSuspension.
	stub := &holdManagerStoreStub{
		LocalStorage: ls,
		getSuspensionFn: func(_ context.Context, _ string) (*types.SuspendedNode, error) {
			return &types.SuspendedNode{NodeID: "n1"}, nil
		},
	}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub})
	_, state := mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateSuspended, state)

	// Direct agent with inline Suspension != nil.
	stub.getSuspensionFn = func(_ context.Context, _ string) (*types.SuspendedNode, error) { return nil, nil }
	stub.getAgentFn = func(_ context.Context, _ string) (*types.AgentNode, error) {
		return &types.AgentNode{ID: "n1", Suspension: &types.NodeSuspensionInfo{Reason: "ops"}}, nil
	}
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateSuspended, state)

	// Direct agent offline with no approved tags -> rejected.
	stub.getAgentFn = func(_ context.Context, _ string) (*types.AgentNode, error) {
		return &types.AgentNode{ID: "n1", LifecycleStatus: types.AgentStatusOffline}, nil
	}
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateRejected, state)

	// Versioned fallback: GetAgent returns not-found, ListAgentVersions returns error -> unknown.
	stub.getAgentFn = func(_ context.Context, _ string) (*types.AgentNode, error) {
		return nil, storage.ErrNodeNotFound
	}
	stub.listVersionsFn = func(_ context.Context, _ string) ([]*types.AgentNode, error) {
		return nil, errors.New("db unavailable")
	}
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateUnknown, state)

	// Empty versions + non-not-found GetAgent error -> unknown.
	stub.getAgentFn = func(_ context.Context, _ string) (*types.AgentNode, error) {
		return nil, errors.New("timeout")
	}
	stub.listVersionsFn = func(_ context.Context, _ string) ([]*types.AgentNode, error) { return nil, nil }
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateUnknown, state)

	// Empty versions + not-found error -> missing.
	stub.getAgentFn = func(_ context.Context, _ string) (*types.AgentNode, error) {
		return nil, storage.ErrNodeNotFound
	}
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateMissing, state)

	// Versioned agent suspended -> suspended.
	stub.listVersionsFn = func(_ context.Context, _ string) ([]*types.AgentNode, error) {
		return []*types.AgentNode{{ID: "n1", Version: "1", Suspension: &types.NodeSuspensionInfo{Reason: "s"}}}, nil
	}
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateSuspended, state)

	// Versioned agent ready -> selected -> approved.
	stub.listVersionsFn = func(_ context.Context, _ string) ([]*types.AgentNode, error) {
		return []*types.AgentNode{{ID: "n1", Version: "1", LifecycleStatus: types.AgentStatusReady, HealthStatus: types.HealthStatusActive}}, nil
	}
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateApproved, state)

	// Versioned agent pending approval -> pending.
	stub.listVersionsFn = func(_ context.Context, _ string) ([]*types.AgentNode, error) {
		return []*types.AgentNode{{ID: "n1", Version: "1", LifecycleStatus: types.AgentStatusPendingApproval, HealthStatus: types.HealthStatusInactive}}, nil
	}
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStatePending, state)

	// Versioned agent offline without approved tags -> rejected.
	stub.listVersionsFn = func(_ context.Context, _ string) ([]*types.AgentNode, error) {
		return []*types.AgentNode{{ID: "n1", Version: "1", LifecycleStatus: types.AgentStatusOffline, HealthStatus: types.HealthStatusInactive}}, nil
	}
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateRejected, state)

	// Versioned agent offline WITH approved tags -> fallback approved.
	stub.listVersionsFn = func(_ context.Context, _ string) ([]*types.AgentNode, error) {
		return []*types.AgentNode{{ID: "n1", Version: "1", LifecycleStatus: types.AgentStatusOffline, HealthStatus: types.HealthStatusInactive, ApprovedTags: []string{"t1"}}}, nil
	}
	_, state = mgr.inspectAgentState(ctx, "n1")
	require.Equal(t, holdAgentStateApproved, state)
}

func TestApprovalHoldManager_ErrorPathsAndReconcileEdgeCases(t *testing.T) {
	ls, ctx := setupApprovalHoldSQLiteStore(t)

	stub := &holdManagerStoreStub{
		LocalStorage:      ls,
		listDistinctErr:   errors.New("distinct fail"),
		listExpiredErr:    errors.New("expired fail"),
		listReleasableErr: errors.New("releasable fail"),
		releaseClaimErr:   errors.New("release fail"),
		settleClaimedErr:  errors.New("settle fail"),
	}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub})

	// List errors are handled gracefully without panicking.
	mgr.ReconcileAll(ctx)
	mgr.reconcileAllAsync(ctx)
	mgr.SweepExpired(ctx)
	mgr.expireDueForAgentLocked(ctx, stub, "a1")
	require.False(t, mgr.drainApprovedLocked(ctx, stub, "a1", nil))

	// releaseClaim & settleClaimed with nil ctx and error logging.
	mgr.releaseClaim(nil, stub, "exec-x")
	mgr.settleClaimed(nil, stub, "exec-x", types.PendingApprovalCallStateFailed, time.Now().UTC())

	// Cancelled context stops ReconcileAll, reconcileAllAsync, SweepExpired, drainApprovedLocked, releaseExecuteCall.
	cancelledCtx, cancel := context.WithCancel(ctx)
	cancel()
	stub.listDistinctErr = nil
	stub.listExpiredErr = nil
	stub.listReleasableErr = nil
	insertWaitingHeldCall(t, ls, ctx, "exec-ctx", "agent-ctx", types.PendingApprovalCallKindExecute, time.Now().UTC().Add(-time.Minute), []byte(`{"input":{}}`), nil)
	mgr.ReconcileAll(cancelledCtx)
	mgr.reconcileAllAsync(cancelledCtx)
	mgr.SweepExpired(cancelledCtx)
	require.False(t, mgr.drainApprovedLocked(cancelledCtx, stub, "agent-ctx", nil))
	require.Equal(t, releaseOutcomeStop, mgr.releaseExecuteCall(cancelledCtx, stub, &types.PendingApprovalCall{ExecutionID: "exec-ctx"}, nil))
	require.False(t, sleepWithContext(cancelledCtx, time.Second))

	// expireDueForAgentLocked skips non-expired calls and expires due calls.
	stub.releaseClaimErr = nil
	stub.settleClaimedErr = nil
	insertWaitingHeldCall(t, ls, ctx, "exec-future", "agent-ctx", types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
	mgr.expireDueForAgentLocked(ctx, stub, "agent-ctx")
	exExp, _ := ls.GetExecutionRecord(ctx, "exec-ctx")
	require.Equal(t, types.ExecutionStatusTimeout, exExp.Status)
	exFut, _ := ls.GetExecutionRecord(ctx, "exec-future")
	require.Equal(t, types.ExecutionStatusWaiting, exFut.Status)
}

func TestApprovalHoldManager_ReleaseTriggerCallBranches(t *testing.T) {
	ls, ctx := setupApprovalHoldSQLiteStore(t)
	agent := &types.AgentNode{
		ID:              "agent-trig",
		BaseURL:         "http://127.0.0.1:1",
		LifecycleStatus: types.AgentStatusReady,
		HealthStatus:    types.HealthStatusActive,
		Reasoners:       []types.ReasonerDefinition{{ID: "echo"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}
	require.NoError(t, ls.RegisterAgent(ctx, agent))

	t.Run("GetExecutionRecord error releases claim and requests retry", func(t *testing.T) {
		_, call := insertWaitingHeldCall(t, ls, ctx, "trig-get-err", agent.ID, types.PendingApprovalCallKindTrigger, time.Now().UTC().Add(time.Hour), []byte(`{}`), nil)
		stub := &holdManagerStoreStub{LocalStorage: ls, getExecErr: errors.New("db err")}
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub})
		claimed, err := ls.ClaimPendingApprovalCall(ctx, call.ExecutionID, mgr.instanceID, time.Now().UTC().Add(time.Minute))
		require.NoError(t, err)
		require.True(t, claimed)

		out := mgr.releaseTriggerCall(ctx, stub, call, agent)
		require.Equal(t, releaseOutcomeRetryLater, out)
	})

	t.Run("non-waiting execution settles cleanly", func(t *testing.T) {
		_, call := insertWaitingHeldCall(t, ls, ctx, "trig-non-wait", agent.ID, types.PendingApprovalCallKindTrigger, time.Now().UTC().Add(time.Hour), []byte(`{}`), nil)
		_, err := ls.UpdateExecutionRecord(ctx, call.ExecutionID, func(e *types.Execution) (*types.Execution, error) {
			e.Status = types.ExecutionStatusCancelled
			return e, nil
		})
		require.NoError(t, err)

		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: ls})
		claimed, err := ls.ClaimPendingApprovalCall(ctx, call.ExecutionID, mgr.instanceID, time.Now().UTC().Add(time.Minute))
		require.NoError(t, err)
		require.True(t, claimed)

		out := mgr.releaseTriggerCall(ctx, ls, call, agent)
		require.Equal(t, releaseOutcomeProgressed, out)
		got, err := ls.GetPendingApprovalCall(ctx, call.ExecutionID)
		require.NoError(t, err)
		require.Equal(t, types.PendingApprovalCallStateCancelled, got.State)
	})

	t.Run("expired held trigger expires and marks inbound event failed", func(t *testing.T) {
		_, call := insertWaitingHeldCall(t, ls, ctx, "trig-expired", agent.ID, types.PendingApprovalCallKindTrigger, time.Now().UTC().Add(-time.Minute), []byte(`{}`), nil)
		require.NoError(t, ls.CreateTrigger(ctx, &types.Trigger{
			ID:             call.TriggerID,
			SourceName:     "webhook",
			TargetNodeID:   agent.ID,
			TargetReasoner: "echo",
			ManagedBy:      types.ManagedByUI,
			Enabled:        true,
			CreatedAt:      time.Now().UTC(),
			UpdatedAt:      time.Now().UTC(),
		}))
		require.NoError(t, ls.InsertInboundEvent(ctx, &types.InboundEvent{
			ID:             call.InboundEventID,
			TriggerID:      call.TriggerID,
			SourceName:     "webhook",
			EventType:      "webhook.test",
			IdempotencyKey: "idem-" + call.InboundEventID,
			RawPayload:     json.RawMessage(`{}`),
			Status:         types.InboundEventStatusWaitingApproval,
			ReceivedAt:     time.Now().UTC(),
		}))

		td := services.NewTriggerDispatcher(ls, nil)
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: ls, TriggerDispatcher: td})
		claimed, err := ls.ClaimPendingApprovalCall(ctx, call.ExecutionID, mgr.instanceID, time.Now().UTC().Add(time.Minute))
		require.NoError(t, err)
		require.True(t, claimed)

		out := mgr.releaseTriggerCall(ctx, ls, call, agent)
		require.Equal(t, releaseOutcomeProgressed, out)
		ev, err := ls.GetInboundEvent(ctx, call.InboundEventID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusFailed, ev.Status)
	})

	t.Run("nil trigger dispatcher terminates held execution", func(t *testing.T) {
		_, call := insertWaitingHeldCall(t, ls, ctx, "trig-nil-disp", agent.ID, types.PendingApprovalCallKindTrigger, time.Now().UTC().Add(time.Hour), []byte(`{}`), nil)
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: ls})
		claimed, err := ls.ClaimPendingApprovalCall(ctx, call.ExecutionID, mgr.instanceID, time.Now().UTC().Add(time.Minute))
		require.NoError(t, err)
		require.True(t, claimed)

		out := mgr.releaseTriggerCall(ctx, ls, call, agent)
		require.Equal(t, releaseOutcomeProgressed, out)
		ex, _ := ls.GetExecutionRecord(ctx, call.ExecutionID)
		require.Equal(t, types.ExecutionStatusFailed, ex.Status)
		require.Contains(t, *ex.ErrorMessage, "trigger dispatcher unavailable")
	})

	t.Run("trigger dispatcher error fails execution and success settles dispatched", func(t *testing.T) {
		// Error from DispatchHeldEvent (via failing GetExecutionRecord in trigger dispatcher store).
		_, callErr := insertWaitingHeldCall(t, ls, ctx, "trig-disp-err", agent.ID, types.PendingApprovalCallKindTrigger, time.Now().UTC().Add(time.Hour), []byte(`{}`), nil)
		errTD := services.NewTriggerDispatcher(&holdManagerStoreStub{LocalStorage: ls, getExecErr: errors.New("dispatch boom")}, nil)
		mgrFail := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: ls, TriggerDispatcher: errTD})
		mgrFail.SettleAgent(ctx, agent.ID)
		ex, _ := ls.GetExecutionRecord(ctx, callErr.ExecutionID)
		require.Equal(t, types.ExecutionStatusFailed, ex.Status)
		require.Contains(t, *ex.ErrorMessage, "dispatch boom")

		// Happy path dispatches over HTTP and settles hold row as dispatched.
		var hits atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		}))
		defer srv.Close()
		okAgent := *agent
		okAgent.BaseURL = srv.URL
		require.NoError(t, ls.RegisterAgent(ctx, &okAgent))

		_, callOK := insertWaitingHeldCall(t, ls, ctx, "trig-disp-ok", okAgent.ID, types.PendingApprovalCallKindTrigger, time.Now().UTC().Add(time.Hour), []byte(`{}`), nil)
		require.NoError(t, ls.CreateTrigger(ctx, &types.Trigger{
			ID:             callOK.TriggerID,
			SourceName:     "webhook",
			TargetNodeID:   okAgent.ID,
			TargetReasoner: "echo",
			ManagedBy:      types.ManagedByUI,
			Enabled:        true,
			CreatedAt:      time.Now().UTC(),
			UpdatedAt:      time.Now().UTC(),
		}))
		require.NoError(t, ls.InsertInboundEvent(ctx, &types.InboundEvent{
			ID:             callOK.InboundEventID,
			TriggerID:      callOK.TriggerID,
			SourceName:     "webhook",
			EventType:      "webhook.test",
			IdempotencyKey: "idem-" + callOK.InboundEventID,
			RawPayload:     json.RawMessage(`{}`),
			Status:         types.InboundEventStatusWaitingApproval,
			ReceivedAt:     time.Now().UTC(),
		}))

		okTD := services.NewTriggerDispatcher(ls, nil)
		mgrOK := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: ls, TriggerDispatcher: okTD})
		mgrOK.SettleAgent(ctx, okAgent.ID)
		require.Equal(t, int32(1), hits.Load())
		got, _ := ls.GetPendingApprovalCall(ctx, callOK.ExecutionID)
		require.Equal(t, types.PendingApprovalCallStateDispatched, got.State)
	})
}

func TestApprovalHoldManager_DrainMidFlightTransitionsAndReleaseExecuteBranches(t *testing.T) {
	ls, ctx := setupApprovalHoldSQLiteStore(t)

	// Drain mid-flight state changes: Unknown, Missing, Suspended, Rejected.
	for _, tc := range []struct {
		name           string
		setupStub      func(s *holdManagerStoreStub)
		wantRetryLater bool
		wantExecStatus types.ExecutionStatus
	}{
		{
			name: "unknown requests retryLater",
			setupStub: func(s *holdManagerStoreStub) {
				s.getAgentFn = func(_ context.Context, _ string) (*types.AgentNode, error) {
					return nil, errors.New("transient error")
				}
				s.listVersionsFn = func(_ context.Context, _ string) ([]*types.AgentNode, error) { return nil, nil }
			},
			wantRetryLater: true,
			wantExecStatus: types.ExecutionStatusWaiting,
		},
		{
			name: "missing fails held calls with agent_removed",
			setupStub: func(s *holdManagerStoreStub) {
				s.getAgentFn = func(_ context.Context, _ string) (*types.AgentNode, error) {
					return nil, storage.ErrNodeNotFound
				}
				s.listVersionsFn = func(_ context.Context, _ string) ([]*types.AgentNode, error) { return nil, nil }
			},
			wantRetryLater: false,
			wantExecStatus: types.ExecutionStatusFailed,
		},
		{
			name: "suspended fails held calls with agent_suspended",
			setupStub: func(s *holdManagerStoreStub) {
				s.getSuspensionFn = func(_ context.Context, _ string) (*types.SuspendedNode, error) {
					return &types.SuspendedNode{NodeID: "agent-mid"}, nil
				}
			},
			wantRetryLater: false,
			wantExecStatus: types.ExecutionStatusFailed,
		},
		{
			name: "rejected fails held calls with agent_approval_rejected",
			setupStub: func(s *holdManagerStoreStub) {
				s.getAgentFn = func(_ context.Context, _ string) (*types.AgentNode, error) {
					return &types.AgentNode{ID: "agent-mid", LifecycleStatus: types.AgentStatusOffline}, nil
				}
			},
			wantRetryLater: false,
			wantExecStatus: types.ExecutionStatusFailed,
		},
	} {
		t.Run("mid_drain_"+tc.name, func(t *testing.T) {
			agentID := "agent-mid-" + tc.name
			execID := "exec-mid-" + tc.name
			insertWaitingHeldCall(t, ls, ctx, execID, agentID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
			stub := &holdManagerStoreStub{LocalStorage: ls}
			tc.setupStub(stub)
			mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub})
			retry := mgr.drainApprovedLocked(ctx, stub, agentID, nil)
			require.Equal(t, tc.wantRetryLater, retry)
			ex, err := ls.GetExecutionRecord(ctx, execID)
			require.NoError(t, err)
			require.Equal(t, tc.wantExecStatus, ex.Status)
		})
	}

	// releaseExecuteCall edge cases: claim false, GetExecutionRecord errors, expired, PayloadStore fallback, rebuild error, UpdateExecutionRecord concurrent cancel, and serverless rebuild.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()

	agent := &types.AgentNode{
		ID:              "agent-rel-exec",
		BaseURL:         srv.URL,
		LifecycleStatus: types.AgentStatusReady,
		HealthStatus:    types.HealthStatusActive,
		Reasoners:       []types.ReasonerDefinition{{ID: "echo"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}
	require.NoError(t, ls.RegisterAgent(ctx, agent))

	t.Run("claim false returns skip", func(t *testing.T) {
		_, call := insertWaitingHeldCall(t, ls, ctx, "rel-claim-false", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
		stub := &holdManagerStoreStub{LocalStorage: ls, claimFalse: true}
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub})
		require.Equal(t, releaseOutcomeSkip, mgr.releaseExecuteCall(ctx, stub, call, agent))
	})

	t.Run("GetExecutionRecord error on first and second fetch returns retryLater", func(t *testing.T) {
		_, call := insertWaitingHeldCall(t, ls, ctx, "rel-get-err1", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
		stub1 := &holdManagerStoreStub{LocalStorage: ls, getExecErr: errors.New("err1"), getExecOnCall: 1}
		mgr1 := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub1})
		require.Equal(t, releaseOutcomeRetryLater, mgr1.releaseExecuteCall(ctx, stub1, call, agent))

		stub2 := &holdManagerStoreStub{LocalStorage: ls, getExecErr: errors.New("err2"), getExecOnCall: 2}
		mgr2 := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub2})
		require.Equal(t, releaseOutcomeRetryLater, mgr2.releaseExecuteCall(ctx, stub2, call, agent))

		// Second fetch returning non-waiting settles cleanly.
		stub3 := &holdManagerStoreStub{LocalStorage: ls, returnNonWaitingOn: 2}
		mgr3 := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub3})
		require.Equal(t, releaseOutcomeProgressed, mgr3.releaseExecuteCall(ctx, stub3, call, agent))
	})

	t.Run("non-waiting on first fetch and expired held call", func(t *testing.T) {
		_, callNW := insertWaitingHeldCall(t, ls, ctx, "rel-non-wait", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
		_, _ = ls.UpdateExecutionRecord(ctx, callNW.ExecutionID, func(e *types.Execution) (*types.Execution, error) {
			e.Status = types.ExecutionStatusSucceeded
			return e, nil
		})
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: ls})
		require.Equal(t, releaseOutcomeProgressed, mgr.releaseExecuteCall(ctx, ls, callNW, agent))

		_, callExp := insertWaitingHeldCall(t, ls, ctx, "rel-expired", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(-time.Minute), []byte(`{"input":{}}`), nil)
		require.Equal(t, releaseOutcomeProgressed, mgr.releaseExecuteCall(ctx, ls, callExp, agent))
		ex, _ := ls.GetExecutionRecord(ctx, callExp.ExecutionID)
		require.Equal(t, types.ExecutionStatusTimeout, ex.Status)
	})

	t.Run("payload loaded from PayloadStore URI and concurrent cancel during UpdateExecutionRecord", func(t *testing.T) {
		payloads := services.NewFilePayloadStore(t.TempDir())
		rec, err := payloads.SaveBytes(ctx, []byte(`{"input":{"hello":"from-store"}}`))
		require.NoError(t, err)
		uri := rec.URI

		_, call := insertWaitingHeldCall(t, ls, ctx, "rel-uri-cancel", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), nil, &uri)
		stub := &holdManagerStoreStub{LocalStorage: ls, cancelOnUpdate: true}
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub, Payloads: payloads})
		require.Equal(t, releaseOutcomeProgressed, mgr.releaseExecuteCall(ctx, stub, call, agent))
		got, err := ls.GetPendingApprovalCall(ctx, call.ExecutionID)
		require.NoError(t, err)
		require.Equal(t, types.PendingApprovalCallStateCancelled, got.State)
	})

	t.Run("rebuild error terminates execution and policy deny defaults empty fields", func(t *testing.T) {
		_, callNil := insertWaitingHeldCall(t, ls, ctx, "rel-nil-agent", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: ls})
		require.Equal(t, releaseOutcomeProgressed, mgr.releaseExecuteCall(ctx, ls, callNil, nil))
		ex, _ := ls.GetExecutionRecord(ctx, callNil.ExecutionID)
		require.Equal(t, types.ExecutionStatusFailed, ex.Status)
		require.Contains(t, *ex.ErrorMessage, "not found")

		// Policy deny with empty ErrorCode/Message falls back to Reason/default message.
		_, callPol := insertWaitingHeldCall(t, ls, ctx, "rel-pol-deny", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
		eval := services.NewAccessEvaluator(
			&staticPolicyEvaluator{fn: func(_, _ []string, _ string, _ map[string]any) *types.PolicyEvaluationResult {
				return &types.PolicyEvaluationResult{Matched: true, Allowed: false, Reason: "blocked_by_test"}
			}},
			nil, nil, &staticDIDResolver{}, false,
		)
		mgrPol := NewApprovalHoldManager(ApprovalHoldManagerConfig{
			Store:           ls,
			AccessEvaluator: eval,
			AuthConfig:      config.AuthorizationConfig{Enabled: true},
		})
		require.Equal(t, releaseOutcomeProgressed, mgrPol.releaseExecuteCall(ctx, ls, callPol, agent))
		exPol, _ := ls.GetExecutionRecord(ctx, callPol.ExecutionID)
		require.Equal(t, types.ExecutionStatusFailed, exPol.Status)
	})

	t.Run("rebuildPreparedExecution serverless and error branches", func(t *testing.T) {
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: ls})
		exec, call := insertWaitingHeldCall(t, ls, ctx, "rel-serverless", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{"x":1}}`), nil)
		exec.NodeID = "" // exercises fallback to call.AgentNodeID
		call.ExecutionMode = ""

		// Serverless via Metadata.Custom["serverless"] == "true" without InvocationURL.
		slAgent := *agent
		slAgent.DeploymentType = ""
		slAgent.InvocationURL = nil
		slAgent.Metadata = types.AgentMetadata{Custom: map[string]interface{}{"serverless": "true"}}
		plan, err := mgr.rebuildPreparedExecution(ctx, call, exec, &slAgent, types.StoredExecutionPayload{Input: map[string]any{"x": 1}})
		require.NoError(t, err)
		require.Equal(t, "async", plan.executionMode)
		require.Equal(t, "serverless", plan.agent.DeploymentType)
		require.NotNil(t, plan.agent.InvocationURL)
		var decoded map[string]any
		require.NoError(t, json.Unmarshal(plan.requestBody, &decoded))
		require.Contains(t, decoded, "target")

		// Serverless with invalid BaseURL fails agenturl.ForNode.
		badSl := slAgent
		badSl.BaseURL = "://bad"
		_, err = mgr.rebuildPreparedExecution(ctx, call, exec, &badSl, types.StoredExecutionPayload{})
		require.Error(t, err)

		// Missing reasoner fails determineTargetType.
		noReasoner := *agent
		noReasoner.Reasoners = nil
		_, err = mgr.rebuildPreparedExecution(ctx, call, exec, &noReasoner, types.StoredExecutionPayload{})
		require.Error(t, err)

		// Non-JSON-encodable input fails json.Marshal.
		_, err = mgr.rebuildPreparedExecution(ctx, call, exec, agent, types.StoredExecutionPayload{Input: map[string]any{"bad": make(chan int)}})
		require.Error(t, err)
	})

	t.Run("terminateHeldExecution error, non-transitioned, and negative duration clamping", func(t *testing.T) {
		// UpdateExecutionRecord error releases claim.
		exec, call := insertWaitingHeldCall(t, ls, ctx, "term-err", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{}`), nil)
		stub := &holdManagerStoreStub{LocalStorage: ls, updateExecErr: fmt.Errorf("write failed")}
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: stub})
		mgr.terminateHeldExecution(ctx, stub, call, exec, types.ExecutionStatusFailed, "err", "msg", types.PendingApprovalCallStateFailed, false)

		// Future StartedAt clamps duration to 0.
		exec2, call2 := insertWaitingHeldCall(t, ls, ctx, "term-future-start", agent.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{}`), nil)
		future := time.Now().UTC().Add(time.Hour)
		_, _ = ls.UpdateExecutionRecord(ctx, exec2.ExecutionID, func(e *types.Execution) (*types.Execution, error) {
			e.StartedAt = future
			return e, nil
		})
		_ = ls.UpdateWorkflowExecution(ctx, exec2.ExecutionID, func(w *types.WorkflowExecution) (*types.WorkflowExecution, error) {
			w.StartedAt = future
			return w, nil
		})
		mgr2 := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: ls})
		_, _ = ls.ClaimPendingApprovalCall(ctx, call2.ExecutionID, mgr2.instanceID, time.Now().UTC().Add(time.Minute))
		mgr2.terminateHeldExecution(ctx, ls, call2, exec2, types.ExecutionStatusFailed, "err", "msg", types.PendingApprovalCallStateFailed, false)
		got2, _ := ls.GetExecutionRecord(ctx, exec2.ExecutionID)
		require.NotNil(t, got2.DurationMS)
		require.Equal(t, int64(0), *got2.DurationMS)
	})
}
