package services

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

// nonHoldStorage wraps a StorageProvider without exposing storage.PendingApprovalCallStore.
type nonHoldStorage struct {
	storage.StorageProvider
}

// holdStoreOverride wraps a LocalStorage to inject specific errors on hold-store or workflow-store calls.
type holdStoreOverride struct {
	*storage.LocalStorage
	countAgentErr           error
	countTotalErr           error
	createHoldErr           error
	storeWorkflowErr        error
	getExecErr              error
	updateExecErr           error
	cancelOnUpdate          bool
	setRunOwnerErr          error
	setDispatchedWfErr      error
	markProcessedErr        error
	getAgentAfterCreateNode *types.AgentNode
	getAgentCalls           atomic.Int32
}

func (h *holdStoreOverride) CountActivePendingApprovalCalls(ctx context.Context, agentID string) (int, error) {
	if h.countAgentErr != nil {
		return 0, h.countAgentErr
	}
	return h.LocalStorage.CountActivePendingApprovalCalls(ctx, agentID)
}

func (h *holdStoreOverride) CountTotalActivePendingApprovalCalls(ctx context.Context) (int, error) {
	if h.countTotalErr != nil {
		return 0, h.countTotalErr
	}
	return h.LocalStorage.CountTotalActivePendingApprovalCalls(ctx)
}

func (h *holdStoreOverride) CreateExecutionWithPendingApprovalCall(ctx context.Context, exec *types.Execution, call *types.PendingApprovalCall, maxPerAgent, maxTotal int) error {
	if h.createHoldErr != nil {
		return h.createHoldErr
	}
	return h.LocalStorage.CreateExecutionWithPendingApprovalCall(ctx, exec, call, maxPerAgent, maxTotal)
}

func (h *holdStoreOverride) StoreWorkflowExecution(ctx context.Context, execution *types.WorkflowExecution) error {
	if h.storeWorkflowErr != nil {
		return h.storeWorkflowErr
	}
	return h.LocalStorage.StoreWorkflowExecution(ctx, execution)
}

func (h *holdStoreOverride) GetExecutionRecord(ctx context.Context, executionID string) (*types.Execution, error) {
	if h.getExecErr != nil {
		return nil, h.getExecErr
	}
	return h.LocalStorage.GetExecutionRecord(ctx, executionID)
}

func (h *holdStoreOverride) UpdateExecutionRecord(ctx context.Context, executionID string, updater func(*types.Execution) (*types.Execution, error)) (*types.Execution, error) {
	if h.updateExecErr != nil {
		return nil, h.updateExecErr
	}
	if h.cancelOnUpdate {
		// Simulate a concurrent cancel transitioning the execution before the updater runs.
		_, _ = h.LocalStorage.UpdateExecutionRecord(ctx, executionID, func(cur *types.Execution) (*types.Execution, error) {
			if cur != nil {
				cur.Status = types.ExecutionStatusCancelled
			}
			return cur, nil
		})
	}
	return h.LocalStorage.UpdateExecutionRecord(ctx, executionID, updater)
}

func (h *holdStoreOverride) SetRunOwner(ctx context.Context, runID, nodeID string) error {
	if h.setRunOwnerErr != nil {
		return h.setRunOwnerErr
	}
	return h.LocalStorage.SetRunOwner(ctx, runID, nodeID)
}

func (h *holdStoreOverride) SetInboundEventDispatchedWorkflow(ctx context.Context, eventID, workflowID string) error {
	if h.setDispatchedWfErr != nil {
		return h.setDispatchedWfErr
	}
	return h.LocalStorage.SetInboundEventDispatchedWorkflow(ctx, eventID, workflowID)
}

func (h *holdStoreOverride) MarkInboundEventProcessed(ctx context.Context, eventID, status, errorMsg, vcID string) error {
	if h.markProcessedErr != nil {
		return h.markProcessedErr
	}
	return h.LocalStorage.MarkInboundEventProcessed(ctx, eventID, status, errorMsg, vcID)
}

func (h *holdStoreOverride) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	n := h.getAgentCalls.Add(1)
	if h.getAgentAfterCreateNode != nil && n >= 2 {
		return h.getAgentAfterCreateNode, nil
	}
	return h.LocalStorage.GetAgent(ctx, id)
}

func waitAuthConfig(grace time.Duration) config.AuthorizationConfig {
	return config.AuthorizationConfig{
		PendingApprovalPolicy:           "wait",
		PendingApprovalWaitTimeout:      time.Minute,
		MaxPendingApprovalCallsPerAgent: 10,
		MaxPendingApprovalCallsTotal:    100,
		PostApprovalReadyGrace:          grace,
	}
}

func TestTriggerDispatcher_FailHeldEventAndIsTriggerDialRefused(t *testing.T) {
	node, trig, ev := dispatcherTrigger("http://127.0.0.1:1", []types.ReasonerDefinition{{ID: "handle"}})
	ctx, provider, d := storeDispatchFixture(t, node, trig, ev)

	// Empty/whitespace event ID is a no-op.
	d.FailHeldEvent(ctx, "   ", "ignored")
	stored, err := provider.GetInboundEvent(ctx, ev.ID)
	require.NoError(t, err)
	require.Equal(t, types.InboundEventStatusReceived, stored.Status)

	// Non-empty event ID marks the event failed.
	d.FailHeldEvent(ctx, ev.ID, "approval rejected")
	stored, err = provider.GetInboundEvent(ctx, ev.ID)
	require.NoError(t, err)
	require.Equal(t, types.InboundEventStatusFailed, stored.Status)
	require.Equal(t, "approval rejected", stored.ErrorMessage)

	// isTriggerDialRefused cases.
	require.False(t, isTriggerDialRefused(nil))
	require.True(t, isTriggerDialRefused(fmt.Errorf("wrapped: %w", syscall.ECONNREFUSED)))
	require.True(t, isTriggerDialRefused(&net.OpError{Op: "dial", Net: "tcp", Err: errors.New("refused")}))
	require.True(t, isTriggerDialRefused(errors.New("dial tcp 127.0.0.1:9999: Connection Refused")))
	require.False(t, isTriggerDialRefused(errors.New("tls handshake timeout")))
}

func TestTriggerDispatcher_PendingApprovalEvent_RejectionAndErrors(t *testing.T) {
	t.Run("hold disabled marks event failed with agent_pending_approval", func(t *testing.T) {
		node, trig, ev := dispatcherTrigger("http://127.0.0.1:1", []types.ReasonerDefinition{{ID: "handle"}})
		node.LifecycleStatus = types.AgentStatusPendingApproval
		ctx, provider, d := storeDispatchFixture(t, node, trig, ev)
		d.WithAuthorizationConfig(config.AuthorizationConfig{
			PendingApprovalPolicy: "reject",
		})

		d.handlePendingApprovalEvent(ctx, node, trig, ev)

		stored, err := provider.GetInboundEvent(ctx, ev.ID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Equal(t, "agent_pending_approval", stored.ErrorMessage)
	})

	t.Run("missing target reasoner marks event failed", func(t *testing.T) {
		node, trig, ev := dispatcherTrigger("http://127.0.0.1:1", []types.ReasonerDefinition{{ID: "other"}})
		node.LifecycleStatus = types.AgentStatusPendingApproval
		ctx, provider, d := storeDispatchFixture(t, node, trig, ev)
		d.WithAuthorizationConfig(waitAuthConfig(50 * time.Millisecond))

		d.DispatchEvent(ctx, trig, ev)

		stored, err := provider.GetInboundEvent(ctx, ev.ID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Contains(t, stored.ErrorMessage, "not found on node")
	})

	t.Run("storage without PendingApprovalCallStore fails event", func(t *testing.T) {
		node, trig, ev := dispatcherTrigger("http://127.0.0.1:1", []types.ReasonerDefinition{{ID: "handle"}})
		node.LifecycleStatus = types.AgentStatusPendingApproval
		ctx, provider, baseDisp := storeDispatchFixture(t, node, trig, ev)
		d := NewTriggerDispatcher(nonHoldStorage{StorageProvider: baseDisp.storage}, nil).
			WithAuthorizationConfig(waitAuthConfig(50 * time.Millisecond))

		d.DispatchEvent(ctx, trig, ev)

		stored, err := provider.GetInboundEvent(ctx, ev.ID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Equal(t, "agent_pending_approval", stored.ErrorMessage)
	})

	t.Run("per-agent and global queue cap checks and errors", func(t *testing.T) {
		node, trig, ev := dispatcherTrigger("http://127.0.0.1:1", []types.ReasonerDefinition{{ID: "handle"}})
		node.LifecycleStatus = types.AgentStatusPendingApproval
		ctx, _, baseDisp := storeDispatchFixture(t, node, trig, ev)
		provider := baseDisp.storage.(*storage.LocalStorage)

		// Per-agent count error.
		ov := &holdStoreOverride{LocalStorage: provider, countAgentErr: errors.New("count-agent-err")}
		d := NewTriggerDispatcher(ov, nil).WithAuthorizationConfig(waitAuthConfig(50 * time.Millisecond))
		d.DispatchEvent(ctx, trig, ev)
		stored, _ := provider.GetInboundEvent(ctx, ev.ID)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Contains(t, stored.ErrorMessage, "check pending approval queue cap")

		// Global count error.
		ev2 := *ev
		ev2.ID = "ev-global-err"
		ev2.IdempotencyKey = "idem-global-err"
		require.NoError(t, provider.InsertInboundEvent(ctx, &ev2))
		ov.countAgentErr = nil
		ov.countTotalErr = errors.New("count-total-err")
		d.DispatchEvent(ctx, trig, &ev2)
		stored, _ = provider.GetInboundEvent(ctx, ev2.ID)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Contains(t, stored.ErrorMessage, "check global pending approval queue cap")

		// CreateExecutionWithPendingApprovalCall cap exceeded and generic error.
		ov.countTotalErr = nil
		ov.createHoldErr = storage.ErrPendingApprovalAgentCapExceeded
		ev3 := *ev
		ev3.ID = "ev-create-cap"
		ev3.IdempotencyKey = "idem-create-cap"
		require.NoError(t, provider.InsertInboundEvent(ctx, &ev3))
		d.DispatchEvent(ctx, trig, &ev3)
		stored, _ = provider.GetInboundEvent(ctx, ev3.ID)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Equal(t, "agent_approval_queue_full", stored.ErrorMessage)

		ov.createHoldErr = errors.New("insert-failed")
		ev4 := *ev
		ev4.ID = "ev-create-err"
		ev4.IdempotencyKey = "idem-create-err"
		require.NoError(t, provider.InsertInboundEvent(ctx, &ev4))
		d.DispatchEvent(ctx, trig, &ev4)
		stored, _ = provider.GetInboundEvent(ctx, ev4.ID)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Contains(t, stored.ErrorMessage, "create held dispatch execution record")

		// StoreWorkflowExecution failure settles hold row as failed.
		ov.createHoldErr = nil
		ov.storeWorkflowErr = errors.New("wf-store-failed")
		ev5 := *ev
		ev5.ID = "ev-wf-err"
		ev5.IdempotencyKey = "idem-wf-err"
		require.NoError(t, provider.InsertInboundEvent(ctx, &ev5))
		d.DispatchEvent(ctx, trig, &ev5)
		stored, _ = provider.GetInboundEvent(ctx, ev5.ID)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Contains(t, stored.ErrorMessage, "wf-store-failed")
		activeCount, err := provider.CountActivePendingApprovalCalls(ctx, node.ID)
		require.NoError(t, err)
		require.Equal(t, 0, activeCount)
	})

	t.Run("per-agent cap reached and global cap reached reject new holds", func(t *testing.T) {
		node, trig, ev := dispatcherTrigger("http://127.0.0.1:1", []types.ReasonerDefinition{{ID: "handle"}})
		node.LifecycleStatus = types.AgentStatusPendingApproval
		ctx, provider, d := storeDispatchFixture(t, node, trig, ev)
		cfg := waitAuthConfig(50 * time.Millisecond)
		cfg.MaxPendingApprovalCallsPerAgent = 1
		cfg.MaxPendingApprovalCallsTotal = 10
		d.WithAuthorizationConfig(cfg)

		// First event is held.
		d.DispatchEvent(ctx, trig, ev)
		stored, err := provider.GetInboundEvent(ctx, ev.ID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusWaitingApproval, stored.Status)

		// Second event hits per-agent cap.
		ev2 := *ev
		ev2.ID = "ev-cap-agent"
		ev2.IdempotencyKey = "idem-cap-agent"
		require.NoError(t, provider.InsertInboundEvent(ctx, &ev2))
		d.DispatchEvent(ctx, trig, &ev2)
		stored, err = provider.GetInboundEvent(ctx, ev2.ID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Equal(t, "agent_approval_queue_full", stored.ErrorMessage)

		// Third event with higher per-agent cap but global cap=1 hits global cap.
		cfg.MaxPendingApprovalCallsPerAgent = 10
		cfg.MaxPendingApprovalCallsTotal = 1
		d.WithAuthorizationConfig(cfg)
		ev3 := *ev
		ev3.ID = "ev-cap-global"
		ev3.IdempotencyKey = "idem-cap-global"
		require.NoError(t, provider.InsertInboundEvent(ctx, &ev3))
		d.DispatchEvent(ctx, trig, &ev3)
		stored, err = provider.GetInboundEvent(ctx, ev3.ID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Equal(t, "agent_approval_queue_full", stored.ErrorMessage)
	})
}

func TestTriggerDispatcher_PendingApprovalEvent_HoldSuccessVCAndTOCTOU(t *testing.T) {
	vcService, didService, provider, ctx := setupVCTestEnvironment(t)
	localStore, ok := provider.(*storage.LocalStorage)
	require.True(t, ok)

	_, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-hold-vc",
		Reasoners:   []types.ReasonerDefinition{{ID: "handle"}},
	})
	require.NoError(t, err)

	node := &types.AgentNode{
		ID:              "node-hold-vc",
		BaseURL:         "http://127.0.0.1:1",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusPendingApproval,
		ProposedTags:    []string{"sensitive"},
		Reasoners:       []types.ReasonerDefinition{{ID: "handle"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}
	require.NoError(t, localStore.RegisterAgent(ctx, node))

	trig := &types.Trigger{
		ID:             "trig-hold-vc",
		SourceName:     "webhook",
		TargetNodeID:   node.ID,
		TargetReasoner: "handle",
		ManagedBy:      types.ManagedByUI,
		Enabled:        true,
		CreatedAt:      time.Now().UTC(),
		UpdatedAt:      time.Now().UTC(),
	}
	require.NoError(t, localStore.CreateTrigger(ctx, trig))

	ev := &types.InboundEvent{
		ID:                "ev-hold-vc",
		TriggerID:         trig.ID,
		SourceName:        "webhook",
		EventType:         "webhook.received",
		IdempotencyKey:    "idem-hold-vc",
		RawPayload:        json.RawMessage(`{"k":"v"}`),
		NormalizedPayload: json.RawMessage(`{"k":"v"}`),
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        time.Now().UTC(),
	}
	require.NoError(t, localStore.InsertInboundEvent(ctx, ev))

	// Simulate agent transitioning to ready right before TOCTOU re-check.
	readyNode := *node
	readyNode.LifecycleStatus = types.AgentStatusReady
	ov := &holdStoreOverride{
		LocalStorage:            localStore,
		getAgentAfterCreateNode: &readyNode,
	}

	subID := "trig-hold-waiting-sub"
	ch := events.GlobalExecutionEventBus.Subscribe(subID)
	t.Cleanup(func() { events.GlobalExecutionEventBus.Unsubscribe(subID) })

	var settledAgent string
	d := NewTriggerDispatcher(ov, vcService).
		WithAuthorizationConfig(waitAuthConfig(50 * time.Millisecond)).
		WithPendingApprovalSettleCallback(func(agentID string) {
			settledAgent = agentID
		})

	d.DispatchEvent(ctx, trig, ev)

	require.Equal(t, node.ID, settledAgent, "TOCTOU re-check must trigger settle callback when agent left pending_approval")

	storedEv, err := localStore.GetInboundEvent(ctx, ev.ID)
	require.NoError(t, err)
	require.Equal(t, types.InboundEventStatusWaitingApproval, storedEv.Status)
	require.NotEmpty(t, storedEv.DispatchedWorkflowID)
	require.NotEmpty(t, storedEv.VCID)

	holds, err := localStore.ListPendingApprovalCalls(ctx, node.ID, []string{types.PendingApprovalCallStateHeld}, 10)
	require.NoError(t, err)
	require.Len(t, holds, 1)
	require.Equal(t, ev.ID, holds[0].InboundEventID)
	require.Equal(t, trig.ID, holds[0].TriggerID)
	require.Equal(t, storedEv.VCID, holds[0].ParentVCID)

	exec, err := localStore.GetExecutionRecord(ctx, holds[0].ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusWaiting, exec.Status)
	require.NotNil(t, exec.StatusReason)
	require.Equal(t, types.ExecutionReasonWaitingForAgentApproval, *exec.StatusReason)

	select {
	case waitEv := <-ch:
		require.Equal(t, events.ExecutionWaiting, waitEv.Type)
		require.Equal(t, holds[0].ExecutionID, waitEv.ExecutionID)
	case <-time.After(2 * time.Second):
		t.Fatal("expected ExecutionWaiting event")
	}
}

func TestTriggerDispatcher_DispatchHeldEvent_HTTPAndErrorPaths(t *testing.T) {
	setupHeldCall := func(t *testing.T, baseURL string) (context.Context, *storage.LocalStorage, *TriggerDispatcher, *types.AgentNode, *types.Trigger, *types.InboundEvent, *types.PendingApprovalCall) {
		t.Helper()
		node, trig, ev := dispatcherTrigger(baseURL, []types.ReasonerDefinition{{ID: "handle"}})
		node.LifecycleStatus = types.AgentStatusPendingApproval
		ctx, _, d := storeDispatchFixture(t, node, trig, ev)
		provider := d.storage.(*storage.LocalStorage)
		d.WithAuthorizationConfig(waitAuthConfig(100 * time.Millisecond)).WithInternalToken("secret-tok")
		d.DispatchEvent(ctx, trig, ev)

		holds, err := provider.ListPendingApprovalCalls(ctx, node.ID, []string{types.PendingApprovalCallStateHeld}, 10)
		require.NoError(t, err)
		require.Len(t, holds, 1)

		// Approve node.
		node.LifecycleStatus = types.AgentStatusReady
		require.NoError(t, provider.RegisterAgent(ctx, node))
		return ctx, provider, d, node, trig, ev, holds[0]
	}

	t.Run("nil call or nil node returns error", func(t *testing.T) {
		node, trig, ev := dispatcherTrigger("http://127.0.0.1:1", []types.ReasonerDefinition{{ID: "handle"}})
		ctx, _, d := storeDispatchFixture(t, node, trig, ev)
		require.Error(t, d.DispatchHeldEvent(ctx, nil, node))
		require.Error(t, d.DispatchHeldEvent(ctx, &types.PendingApprovalCall{}, nil))
	})

	t.Run("HTTP dispatch success sends headers and completes execution", func(t *testing.T) {
		var mu sync.Mutex
		var gotAuth, gotParentVC, gotTriggerID, gotReqID, gotWatched string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			gotAuth = r.Header.Get("Authorization")
			gotParentVC = r.Header.Get("X-Parent-VC-ID")
			gotTriggerID = r.Header.Get("X-Trigger-ID")
			gotReqID = r.Header.Get("X-AgentField-Request-ID")
			gotWatched = r.Header.Get(nodelink.RunWatchedHeader)
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"handled":true}`))
		}))
		defer srv.Close()

		ctx, provider, d, node, trig, ev, hold := setupHeldCall(t, srv.URL)
		hold.ParentVCID = "vc-parent-123"
		hold.RequestID = "" // exercises fallback request ID generation

		require.NoError(t, d.DispatchHeldEvent(ctx, hold, node))

		mu.Lock()
		require.Equal(t, "Bearer secret-tok", gotAuth)
		require.Equal(t, "vc-parent-123", gotParentVC)
		require.Equal(t, trig.ID, gotTriggerID)
		require.NotEmpty(t, gotReqID)
		require.Equal(t, "1", gotWatched)
		mu.Unlock()

		storedEv, err := provider.GetInboundEvent(ctx, ev.ID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusDispatched, storedEv.Status)

		exec, err := provider.GetExecutionRecord(ctx, hold.ExecutionID)
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusSucceeded, exec.Status)
	})

	t.Run("refused dial retries and fails after grace expires", func(t *testing.T) {
		// Reserve and immediately close a local TCP listener so dial gets ECONNREFUSED.
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		closedAddr := ln.Addr().String()
		require.NoError(t, ln.Close())

		ctx, provider, d, node, _, ev, hold := setupHeldCall(t, "http://"+closedAddr)
		// Short grace so the test finishes quickly after 1 retry or immediate grace check.
		d.WithAuthorizationConfig(waitAuthConfig(10 * time.Millisecond))

		require.NoError(t, d.DispatchHeldEvent(ctx, hold, node))

		storedEv, err := provider.GetInboundEvent(ctx, ev.ID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusFailed, storedEv.Status)
		require.Contains(t, storedEv.ErrorMessage, "dispatch request failed")

		exec, err := provider.GetExecutionRecord(ctx, hold.ExecutionID)
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusFailed, exec.Status)
	})

	t.Run("refused dial cancels cleanly when context expires during retry wait", func(t *testing.T) {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		closedAddr := ln.Addr().String()
		require.NoError(t, ln.Close())

		ctx, _, d, node, _, _, hold := setupHeldCall(t, "http://"+closedAddr)
		d.WithAuthorizationConfig(waitAuthConfig(5 * time.Second))

		start := time.Now()
		callCtx, cancel := context.WithTimeout(ctx, 80*time.Millisecond)
		defer cancel()
		require.NoError(t, d.DispatchHeldEvent(callCtx, hold, node))
		require.Less(t, time.Since(start), 2*time.Second, "must abort retry loop on context cancellation instead of waiting full grace")
		require.ErrorIs(t, callCtx.Err(), context.DeadlineExceeded)
	})

	t.Run("missing records, cancelled state, missing reasoner, invalid baseURL, and update errors", func(t *testing.T) {
		ctx, provider, d, node, _, ev, hold := setupHeldCall(t, "http://127.0.0.1:1")

		// Missing execution record marks inbound event failed.
		missingHold := *hold
		missingHold.ExecutionID = "exec-does-not-exist"
		require.NoError(t, d.DispatchHeldEvent(ctx, &missingHold, node))
		storedEv, _ := provider.GetInboundEvent(ctx, ev.ID)
		require.Equal(t, types.InboundEventStatusFailed, storedEv.Status)
		require.Equal(t, "held execution record not found", storedEv.ErrorMessage)

		// GetExecutionRecord error propagates.
		ov := &holdStoreOverride{LocalStorage: provider, getExecErr: errors.New("db err")}
		dOv := NewTriggerDispatcher(ov, nil)
		require.Error(t, dOv.DispatchHeldEvent(ctx, hold, node))

		// UpdateExecutionRecord error propagates (and releases link assignment).
		ov.getExecErr = nil
		ov.updateExecErr = errors.New("update err")
		hub := &nodelink.Hub{}
		defer hub.Close()
		dOv.WithLink(hub)
		require.Error(t, dOv.DispatchHeldEvent(ctx, hold, node))

		// Concurrent cancel during UpdateExecutionRecord marks inbound event cancelled.
		ov.updateExecErr = nil
		ov.cancelOnUpdate = true
		require.NoError(t, dOv.DispatchHeldEvent(ctx, hold, node))
		storedEv, _ = provider.GetInboundEvent(ctx, ev.ID)
		require.Equal(t, "execution cancelled", storedEv.ErrorMessage)

		// Already-cancelled execution on entry marks inbound event cancelled.
		require.NoError(t, d.DispatchHeldEvent(ctx, hold, node))
		storedEv, _ = provider.GetInboundEvent(ctx, ev.ID)
		require.Equal(t, "execution cancelled", storedEv.ErrorMessage)
	})

	t.Run("missing trigger, missing inbound event, missing reasoner, and invalid baseURL", func(t *testing.T) {
		// Missing trigger.
		ctx, provider, d, node, _, ev, hold := setupHeldCall(t, "http://127.0.0.1:1")
		badTrigHold := *hold
		badTrigHold.TriggerID = "no-such-trigger"
		require.NoError(t, d.DispatchHeldEvent(ctx, &badTrigHold, node))
		storedEv, _ := provider.GetInboundEvent(ctx, ev.ID)
		require.Equal(t, types.InboundEventStatusFailed, storedEv.Status)
		require.Contains(t, storedEv.ErrorMessage, "not found")

		// Missing inbound event.
		ctx2, provider2, d2, node2, _, _, hold2 := setupHeldCall(t, "http://127.0.0.1:1")
		badEvHold := *hold2
		badEvHold.InboundEventID = "no-such-event"
		require.NoError(t, d2.DispatchHeldEvent(ctx2, &badEvHold, node2))
		exec2, _ := provider2.GetExecutionRecord(ctx2, hold2.ExecutionID)
		require.Equal(t, types.ExecutionStatusFailed, exec2.Status)

		// Missing reasoner on approved node.
		ctx3, provider3, d3, node3, _, ev3, hold3 := setupHeldCall(t, "http://127.0.0.1:1")
		node3NoReasoner := *node3
		node3NoReasoner.Reasoners = nil
		require.NoError(t, d3.DispatchHeldEvent(ctx3, hold3, &node3NoReasoner))
		storedEv3, _ := provider3.GetInboundEvent(ctx3, ev3.ID)
		require.Equal(t, types.InboundEventStatusFailed, storedEv3.Status)
		require.Contains(t, storedEv3.ErrorMessage, "not found on node")

		// Invalid BaseURL fails agenturl.ForNode cleanly.
		ctx4, provider4, d4, node4, _, ev4, hold4 := setupHeldCall(t, "://bad-url")
		require.NoError(t, d4.DispatchHeldEvent(ctx4, hold4, node4))
		storedEv4, _ := provider4.GetInboundEvent(ctx4, ev4.ID)
		require.Equal(t, types.InboundEventStatusFailed, storedEv4.Status)
		require.Contains(t, storedEv4.ErrorMessage, "build request")
	})
}

func TestTriggerDispatcher_DispatchHeldEvent_OverLiveLink(t *testing.T) {
	cases := []struct {
		name           string
		ack            *nodelink.Ack
		wantEventStat  string
		wantExecStatus string
	}{
		{
			name:           "accepted",
			ack:            &nodelink.Ack{Outcome: nodelink.OutcomeAccepted},
			wantEventStat:  types.InboundEventStatusDispatched,
			wantExecStatus: types.ExecutionStatusRunning,
		},
		{
			name:           "done",
			ack:            &nodelink.Ack{Outcome: nodelink.OutcomeDone, Result: json.RawMessage(`{"ok":1}`)},
			wantEventStat:  types.InboundEventStatusDispatched,
			wantExecStatus: types.ExecutionStatusSucceeded,
		},
		{
			name:           "expired",
			ack:            &nodelink.Ack{Outcome: nodelink.OutcomeExpired},
			wantEventStat:  types.InboundEventStatusFailed,
			wantExecStatus: types.ExecutionStatusFailed,
		},
		{
			name:           "rejected",
			ack:            &nodelink.Ack{Outcome: nodelink.OutcomeRejected, Error: "boom"},
			wantEventStat:  types.InboundEventStatusFailed,
			wantExecStatus: types.ExecutionStatusFailed,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			node, trig, ev := dispatcherTrigger("http://127.0.0.1:1", []types.ReasonerDefinition{{ID: "handle"}})
			node.LifecycleStatus = types.AgentStatusPendingApproval
			ctx, _, d := storeDispatchFixture(t, node, trig, ev)
			provider := d.storage.(*storage.LocalStorage)
			d.WithAuthorizationConfig(waitAuthConfig(50 * time.Millisecond))

			// Hold while pending approval.
			d.DispatchEvent(ctx, trig, ev)
			holds, err := provider.ListPendingApprovalCalls(ctx, node.ID, []string{types.PendingApprovalCallStateHeld}, 10)
			require.NoError(t, err)
			require.Len(t, holds, 1)
			hold := holds[0]
			hold.ParentVCID = "vc-link-1"

			// Bring up a live websocket link for the node.
			gin.SetMode(gin.TestMode)
			hub := &nodelink.Hub{Sweep: 10 * time.Millisecond}
			r := gin.New()
			r.GET("/api/v1/nodes/:node_id/link", hub.Handler())
			cp := httptest.NewServer(r)
			defer cp.Close()
			defer hub.Close()
			d.WithLink(hub)

			conn, _, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(cp.URL, "http")+"/api/v1/nodes/"+node.ID+"/link", nil)
			require.NoError(t, err)
			defer conn.Close()

			read := func() nodelink.Frame {
				_ = conn.SetReadDeadline(time.Now().Add(3 * time.Second))
				_, raw, rErr := conn.ReadMessage()
				require.NoError(t, rErr)
				f, dErr := nodelink.Decode(raw)
				require.NoError(t, dErr)
				return f
			}
			send := func(f nodelink.Frame, body any) {
				raw, eErr := nodelink.Encode(f, body)
				require.NoError(t, eErr)
				require.NoError(t, conn.WriteMessage(websocket.TextMessage, raw))
			}

			require.Equal(t, nodelink.TWelcome, read().T)
			send(nodelink.Frame{T: nodelink.THello}, nodelink.Hello{InstanceID: "inst-1"})
			require.Equal(t, nodelink.TOK, read().T)
			require.Eventually(t, func() bool { return hub.Live(node.ID) }, 3*time.Second, 5*time.Millisecond)

			node.LifecycleStatus = types.AgentStatusReady
			require.NoError(t, provider.RegisterAgent(ctx, node))

			require.NoError(t, d.DispatchHeldEvent(ctx, hold, node))

			f := read()
			require.Equal(t, nodelink.TDeliver, f.T)
			var b nodelink.DeliverBody
			require.NoError(t, json.Unmarshal(f.Body, &b))
			require.Equal(t, "vc-link-1", b.Headers["X-Parent-VC-ID"])
			require.Equal(t, "1", b.Headers[nodelink.RunWatchedHeader])

			send(nodelink.Frame{T: nodelink.TAck, ID: f.ID}, *tc.ack)

			require.Eventually(t, func() bool {
				stored, sErr := provider.GetInboundEvent(ctx, ev.ID)
				return sErr == nil && stored.Status == tc.wantEventStat
			}, 3*time.Second, 10*time.Millisecond)

			// The event and the execution are updated one after the other; wait for both.
			require.Eventually(t, func() bool {
				exec, eErr := provider.GetExecutionRecord(ctx, hold.ExecutionID)
				return eErr == nil && exec != nil && exec.Status == tc.wantExecStatus
			}, 3*time.Second, 10*time.Millisecond, "execution status should become %s", tc.wantExecStatus)
		})
	}
}
