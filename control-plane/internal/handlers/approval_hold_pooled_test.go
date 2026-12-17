package handlers

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func setupPooledApprovalTest(
	t *testing.T,
	pongWait time.Duration,
	waitTimeout time.Duration,
	agentHandler http.HandlerFunc,
) (
	*storage.LocalStorage,
	context.Context,
	*nodelink.Hub,
	*services.TagApprovalService,
	*ApprovalHoldManager,
	*gin.Engine,
	*httptest.Server,
) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)
	heartbeatCache = &HeartbeatCache{nodes: make(map[string]*CachedNodeData)}

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	hub := &nodelink.Hub{Agents: store, PongWait: pongWait, Sweep: 25 * time.Millisecond}
	agenturl.SetLinkCarrier(hub)
	t.Cleanup(func() {
		agenturl.SetLinkCarrier(nil)
		hub.Close()
	})

	agentServer := httptest.NewServer(agentHandler)
	t.Cleanup(agentServer.Close)

	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	statusMgr := services.NewStatusManager(store, services.StatusManagerConfig{}, nil, nil)

	authCfg := config.AuthorizationConfig{
		PendingApprovalPolicy:      "wait",
		PendingApprovalWaitTimeout: waitTimeout,
	}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
		InstanceID:       "cp-replica-1",
	})
	usePendingApprovalEnv(t, authCfg, mgr)
	tagSvc.SetOnApproveCallback(func(_ context.Context, agentID string) {
		mgr.NotifyApproved(agentID)
	})

	router := gin.New()
	router.POST("/api/v1/nodes/register", RegisterNodeHandler(store, nil, nil, nil, nil, tagSvc))
	router.POST("/api/v1/nodes/:node_id/heartbeat", HeartbeatHandler(store, nil, nil, statusMgr, nil))
	router.PATCH("/api/v1/nodes/:node_id/status", NodeStatusLeaseHandler(store, statusMgr, nil, nil, DefaultLeaseTTL))
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

	return store, ctx, hub, tagSvc, mgr, router, agentServer
}

func registerPooledPendingViaRouter(t *testing.T, router *gin.Engine, nodeID, instanceID, baseURL string, tags []string) {
	t.Helper()
	raw, err := json.Marshal(types.AgentNode{
		ID:           nodeID,
		Version:      "1.0.0",
		BaseURL:      baseURL,
		InstanceID:   instanceID,
		ProposedTags: tags,
		Reasoners:    []types.ReasonerDefinition{{ID: "work", Tags: tags, ProposedTags: tags}},
	})
	require.NoError(t, err)
	req := httptest.NewRequest(http.MethodPost, "/api/v1/nodes/register", strings.NewReader(string(raw)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Agent-Instance-ID", instanceID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusCreated, rec.Code, rec.Body.String())
	require.Contains(t, rec.Body.String(), `"pending_approval"`)
}

func TestApprovalHold_PooledAgentWaitsForReadyHeartbeat(t *testing.T) {
	var hits atomic.Int32
	var seenExecs sync.Map
	store, ctx, hub, tagSvc, mgr, router, agentServer := setupPooledApprovalTest(
		t,
		45*time.Second,
		30*time.Second,
		func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			execID := r.Header.Get("X-Execution-ID")
			if execID != "" {
				_, dup := seenExecs.LoadOrStore(execID, true)
				require.False(t, dup, "execution %s dispatched twice", execID)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		},
	)
	defer mgr.Stop()

	registerPooledPendingViaRouter(t, router, "pooled-py", "boot-1", agentServer.URL, []string{"payments"})
	require.True(t, hub.HasInstances("pooled-py"))

	// Enqueue two held async calls while agent is pending_approval.
	execIDs := make([]string, 0, 2)
	for i := 0; i < 2; i++ {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/pooled-py.work", strings.NewReader(`{"input":{"n":1}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())
		var resp AsyncExecuteResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		execIDs = append(execIDs, resp.ExecutionID)
	}

	// Admin approves tags BEFORE the agent sends any ready heartbeat.
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "pooled-py", []string{"payments"}, "admin"))
	// Synchronously settle as well to make sure drainApprovedLocked ran.
	mgr.SettleAgent(ctx, "pooled-py")

	// Calls MUST remain held (waiting), NOT failed with internal_error.
	for _, id := range execIDs {
		rec, err := store.GetExecutionRecord(ctx, id)
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusWaiting, rec.Status, "call %s should stay held until an instance is ready (got status=%s reason=%v err=%v)", id, rec.Status, rec.StatusReason, rec.ErrorMessage)
	}
	require.Equal(t, int32(0), hits.Load())

	// A starting heartbeat arriving after approval must not mark the node offline
	// or dispatch calls prematurely.
	hbStart := httptest.NewRequest(http.MethodPost, "/api/v1/nodes/pooled-py/heartbeat", strings.NewReader(`{"status":"starting","version":"1.0.0","instance_id":"boot-1"}`))
	hbStart.Header.Set("Content-Type", "application/json")
	hbStart.Header.Set("X-Agent-Instance-ID", "boot-1")
	recStart := httptest.NewRecorder()
	router.ServeHTTP(recStart, hbStart)
	require.Equal(t, http.StatusOK, recStart.Code, recStart.Body.String())

	agentAfterStart, err := store.GetAgent(ctx, "pooled-py")
	require.NoError(t, err)
	require.NotEqual(t, types.AgentStatusOffline, agentAfterStart.LifecycleStatus, "starting heartbeat after approval must never flip agent to offline")
	require.Equal(t, int32(0), hits.Load())

	// Agent notices approval and sends its ready heartbeat: held calls must now dispatch once and succeed.
	hbReady := httptest.NewRequest(http.MethodPost, "/api/v1/nodes/pooled-py/heartbeat", strings.NewReader(`{"status":"ready","version":"1.0.0","instance_id":"boot-1"}`))
	hbReady.Header.Set("Content-Type", "application/json")
	hbReady.Header.Set("X-Agent-Instance-ID", "boot-1")
	recReady := httptest.NewRecorder()
	router.ServeHTTP(recReady, hbReady)
	require.Equal(t, http.StatusOK, recReady.Code, recReady.Body.String())

	for _, id := range execIDs {
		require.Eventually(t, func() bool {
			rec, err := store.GetExecutionRecord(ctx, id)
			return err == nil && rec != nil && rec.Status == types.ExecutionStatusSucceeded
		}, 5*time.Second, 20*time.Millisecond, "held call %s did not succeed after ready heartbeat", id)
	}
	require.Equal(t, int32(2), hits.Load(), "every held call must be dispatched exactly once")
}

func TestApprovalHold_PooledAgentWaitsForReadyStatusLease(t *testing.T) {
	var hits atomic.Int32
	store, ctx, _, tagSvc, mgr, router, agentServer := setupPooledApprovalTest(
		t,
		45*time.Second,
		30*time.Second,
		func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		},
	)
	defer mgr.Stop()

	registerPooledPendingViaRouter(t, router, "pooled-go", "go-boot-1", agentServer.URL, []string{"payments"})

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/pooled-go.work", strings.NewReader(`{"input":{"v":1}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code)
	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "pooled-go", []string{"payments"}, "admin"))
	mgr.SettleAgent(ctx, "pooled-go")

	cur, err := store.GetExecutionRecord(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusWaiting, cur.Status)

	// Go SDK sends PATCH /nodes/:id/status with phase=starting before noticing approval.
	patchStart := httptest.NewRequest(http.MethodPatch, "/api/v1/nodes/pooled-go/status", strings.NewReader(`{"phase":"starting","version":"1.0.0"}`))
	patchStart.Header.Set("Content-Type", "application/json")
	patchStart.Header.Set("X-Agent-Instance-ID", "go-boot-1")
	recPatchStart := httptest.NewRecorder()
	router.ServeHTTP(recPatchStart, patchStart)
	require.Equal(t, http.StatusOK, recPatchStart.Code, recPatchStart.Body.String())

	agentRow, err := store.GetAgent(ctx, "pooled-go")
	require.NoError(t, err)
	require.NotEqual(t, types.AgentStatusOffline, agentRow.LifecycleStatus)

	// Go SDK notices approval and sends PATCH /nodes/:id/status with phase=ready.
	patchReady := httptest.NewRequest(http.MethodPatch, "/api/v1/nodes/pooled-go/status", strings.NewReader(`{"phase":"ready","version":"1.0.0","health_score":100}`))
	patchReady.Header.Set("Content-Type", "application/json")
	patchReady.Header.Set("X-Agent-Instance-ID", "go-boot-1")
	recPatchReady := httptest.NewRecorder()
	router.ServeHTTP(recPatchReady, patchReady)
	require.Equal(t, http.StatusOK, recPatchReady.Code, recPatchReady.Body.String())

	require.Eventually(t, func() bool {
		c, err := store.GetExecutionRecord(ctx, resp.ExecutionID)
		return err == nil && c != nil && c.Status == types.ExecutionStatusSucceeded
	}, 5*time.Second, 20*time.Millisecond)
	require.Equal(t, int32(1), hits.Load())
}

func TestApprovalHold_PooledAgentNotReadyBeforeDeadline(t *testing.T) {
	store, ctx, _, tagSvc, mgr, router, agentServer := setupPooledApprovalTest(
		t,
		45*time.Second,
		60*time.Millisecond,
		func(w http.ResponseWriter, r *http.Request) {
			t.Errorf("agent should not be called when no instance becomes ready")
			w.WriteHeader(http.StatusOK)
		},
	)
	defer mgr.Stop()

	registerPooledPendingViaRouter(t, router, "never-ready", "boot-1", agentServer.URL, []string{"payments"})

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/never-ready.work", strings.NewReader(`{"input":{"v":1}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code)
	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "never-ready", []string{"payments"}, "admin"))
	mgr.SettleAgent(ctx, "never-ready")

	// Before deadline, the call must still be waiting.
	before, err := store.GetExecutionRecord(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusWaiting, before.Status)

	// Wait past the call's deadline; no instance ever sends ready.
	time.Sleep(100 * time.Millisecond)
	mgr.SweepExpired(ctx)

	after, err := store.GetExecutionRecord(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusFailed, after.Status)
	require.NotNil(t, after.StatusReason)
	require.Equal(t, types.ExecutionReasonAgentNotReady, *after.StatusReason)
	require.NotEqual(t, string(ErrorCategoryInternal), *after.StatusReason)
	require.NotNil(t, after.ErrorMessage)
	require.Contains(t, *after.ErrorMessage, "never-ready")
	require.Contains(t, *after.ErrorMessage, "no instance became ready")
	require.Equal(t, http.StatusServiceUnavailable, httpStatusForFailedExecution(after))

	// Also verify drainApprovedLocked (SettleAgent) directly expires an overdue
	// held call with agent_not_ready when SweepExpired has not run yet.
	registerPooledPendingViaRouter(t, router, "never-ready-drain", "boot-2", agentServer.URL, []string{"payments"})
	req2 := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/never-ready-drain.work", strings.NewReader(`{"input":{"v":2}}`))
	req2.Header.Set("Content-Type", "application/json")
	rec2 := httptest.NewRecorder()
	router.ServeHTTP(rec2, req2)
	require.Equal(t, http.StatusAccepted, rec2.Code)
	var resp2 AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec2.Body.Bytes(), &resp2))

	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "never-ready-drain", []string{"payments"}, "admin"))
	time.Sleep(100 * time.Millisecond)
	mgr.SettleAgent(ctx, "never-ready-drain")

	after2, err := store.GetExecutionRecord(ctx, resp2.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusFailed, after2.Status)
	require.NotNil(t, after2.StatusReason)
	require.Equal(t, types.ExecutionReasonAgentNotReady, *after2.StatusReason)
}

func TestApprovalHold_StartingHeartbeatsKeepLeaseAliveAndPendingNeverBecomesReady(t *testing.T) {
	var hits atomic.Int32
	store, ctx, hub, tagSvc, mgr, router, agentServer := setupPooledApprovalTest(
		t,
		150*time.Millisecond,
		10*time.Second,
		func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		},
	)
	defer mgr.Stop()

	registerPooledPendingViaRouter(t, router, "long-wait", "boot-live", agentServer.URL, []string{"payments"})

	// Send starting heartbeats across >2x PongWait so the lease stays alive.
	for i := 0; i < 6; i++ {
		time.Sleep(50 * time.Millisecond)
		hb := httptest.NewRequest(http.MethodPost, "/api/v1/nodes/long-wait/heartbeat", strings.NewReader(`{"status":"starting","version":"1.0.0","instance_id":"boot-live"}`))
		hb.Header.Set("Content-Type", "application/json")
		hb.Header.Set("X-Agent-Instance-ID", "boot-live")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, hb)
		require.Equal(t, http.StatusOK, rec.Code, "starting heartbeat #%d should renew lease instead of 409: %s", i, rec.Body.String())
	}

	// Even a rogue ready heartbeat while pending_approval must not promote the
	// agent or its pooled instance to ready.
	for _, tc := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodPost, "/api/v1/nodes/long-wait/heartbeat", `{"status":"ready","version":"1.0.0","instance_id":"boot-live"}`},
		{http.MethodPatch, "/api/v1/nodes/long-wait/status", `{"phase":"ready","version":"1.0.0"}`},
	} {
		req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Agent-Instance-ID", "boot-live")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	}

	require.NoError(t, hub.CheckInstance("long-wait", "boot-live"), "lease kept alive by starting heartbeats must not be lost")
	agentRow, err := store.GetAgent(ctx, "long-wait")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusPendingApproval, agentRow.LifecycleStatus)

	// Hold a call, approve, verify it stays held (proving the earlier ready heartbeats
	// during pending_approval did NOT mark the pooled instance ready), then send ready.
	execReq := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/long-wait.work", strings.NewReader(`{"input":{"v":1}}`))
	execReq.Header.Set("Content-Type", "application/json")
	execRec := httptest.NewRecorder()
	router.ServeHTTP(execRec, execReq)
	require.Equal(t, http.StatusAccepted, execRec.Code)
	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(execRec.Body.Bytes(), &resp))

	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "long-wait", []string{"payments"}, "admin"))
	mgr.SettleAgent(ctx, "long-wait")

	held, err := store.GetExecutionRecord(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusWaiting, held.Status, "instance must not have been marked ready while pending_approval")

	// Now send ready heartbeat after approval: must return 200 (not 409) and complete the call.
	hbReady := httptest.NewRequest(http.MethodPost, "/api/v1/nodes/long-wait/heartbeat", strings.NewReader(`{"status":"ready","version":"1.0.0","instance_id":"boot-live"}`))
	hbReady.Header.Set("Content-Type", "application/json")
	hbReady.Header.Set("X-Agent-Instance-ID", "boot-live")
	recReady := httptest.NewRecorder()
	router.ServeHTTP(recReady, hbReady)
	require.Equal(t, http.StatusOK, recReady.Code, recReady.Body.String())

	require.Eventually(t, func() bool {
		c, err := store.GetExecutionRecord(ctx, resp.ExecutionID)
		return err == nil && c != nil && c.Status == types.ExecutionStatusSucceeded
	}, 5*time.Second, 20*time.Millisecond)
	require.Equal(t, int32(1), hits.Load())
}

func TestApprovalHold_PooledTwoReplicasAndSweepNeverDispatchTwice(t *testing.T) {
	var hits atomic.Int32
	var seenExecs sync.Map
	store, ctx, _, tagSvc, mgr1, router, agentServer := setupPooledApprovalTest(
		t,
		45*time.Second,
		30*time.Second,
		func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			execID := r.Header.Get("X-Execution-ID")
			if execID != "" {
				_, dup := seenExecs.LoadOrStore(execID, true)
				require.False(t, dup, "execution %s dispatched twice across replicas", execID)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		},
	)
	defer mgr1.Stop()

	payloads := services.NewFilePayloadStore(t.TempDir())
	mgr2 := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       GetPendingApprovalConfig(),
		InstanceID:       "cp-replica-2",
	})
	defer mgr2.Stop()

	registerPooledPendingViaRouter(t, router, "pooled-ha", "boot-ha", agentServer.URL, []string{"payments"})

	const total = 4
	execIDs := make([]string, 0, total)
	for i := 0; i < total; i++ {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/pooled-ha.work", strings.NewReader(`{"input":{"i":1}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusAccepted, rec.Code)
		var resp AsyncExecuteResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		execIDs = append(execIDs, resp.ExecutionID)
	}

	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "pooled-ha", []string{"payments"}, "admin"))

	// Send ready heartbeat and race both replicas + SweepExpired simultaneously.
	hbReady := httptest.NewRequest(http.MethodPost, "/api/v1/nodes/pooled-ha/heartbeat", strings.NewReader(`{"status":"ready","version":"1.0.0","instance_id":"boot-ha"}`))
	hbReady.Header.Set("Content-Type", "application/json")
	hbReady.Header.Set("X-Agent-Instance-ID", "boot-ha")
	recReady := httptest.NewRecorder()
	router.ServeHTTP(recReady, hbReady)
	require.Equal(t, http.StatusOK, recReady.Code)

	var wg sync.WaitGroup
	wg.Add(3)
	go func() { defer wg.Done(); mgr1.SettleAgent(ctx, "pooled-ha") }()
	go func() { defer wg.Done(); mgr2.SettleAgent(ctx, "pooled-ha") }()
	go func() { defer wg.Done(); mgr1.SweepExpired(ctx); mgr2.SweepExpired(ctx) }()
	wg.Wait()

	for _, id := range execIDs {
		require.Eventually(t, func() bool {
			rec, err := store.GetExecutionRecord(ctx, id)
			return err == nil && rec != nil && rec.Status == types.ExecutionStatusSucceeded
		}, 5*time.Second, 20*time.Millisecond)
	}
	require.Equal(t, int32(total), hits.Load(), "each held call must be dispatched exactly once")
}

// A running pooled agent that is revoked keeps sending ready heartbeats. Re-approving it must let a new
// call through at once: the revoke must not have demoted its ready instance.
func TestApprovalHold_RunningAgentRevokedThenReapprovedStaysReady(t *testing.T) {
	_, ctx, hub, tagSvc, mgr, router, agentServer := setupPooledApprovalTest(t, 45*time.Second, 30*time.Second,
		func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		})
	defer mgr.Stop()

	heartbeat := func(status string) int {
		r := httptest.NewRequest(http.MethodPost, "/api/v1/nodes/run-agent/heartbeat",
			strings.NewReader(`{"status":"`+status+`","version":"1.0.0","instance_id":"boot-1"}`))
		r.Header.Set("Content-Type", "application/json")
		r.Header.Set("X-Agent-Instance-ID", "boot-1")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, r)
		return rec.Code
	}

	registerPooledPendingViaRouter(t, router, "run-agent", "boot-1", agentServer.URL, []string{"payments"})
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "run-agent", []string{"payments"}, "admin"))
	require.Equal(t, http.StatusOK, heartbeat("ready"))
	require.True(t, hub.HasReadyInstance("run-agent"), "ready after the first approval")

	require.NoError(t, tagSvc.RevokeAgentTags(ctx, "run-agent", "admin", "test"))
	require.Equal(t, http.StatusOK, heartbeat("ready"), "a revoked agent's heartbeat still renews its lease")
	require.True(t, hub.HasReadyInstance("run-agent"), "a ready heartbeat while pending must not demote a ready instance")

	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "run-agent", []string{"payments"}, "admin"))
	require.True(t, hub.HasReadyInstance("run-agent"), "still ready after re-approval, before any new heartbeat")

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/run-agent.work", strings.NewReader(`{"input":{"v":1}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code, "a call right after re-approval is accepted: %s", strings.TrimSpace(rec.Body.String()))
}

// A replica claims a held call for release and dies; the pooled agent never becomes ready. The call must still
// end at its deadline with agent_not_ready instead of waiting forever.
func TestApprovalHold_AbandonedReleasingClaimEndsAtDeadline(t *testing.T) {
	store, ctx, _, tagSvc, mgr, router, agentServer := setupPooledApprovalTest(t, 45*time.Second, 300*time.Millisecond,
		func(w http.ResponseWriter, r *http.Request) {
			t.Errorf("the agent must not be called")
			w.WriteHeader(http.StatusOK)
		})
	defer mgr.Stop()
	registerPooledPendingViaRouter(t, router, "ab-agent", "boot-1", agentServer.URL, []string{"payments"})
	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/ab-agent.work", strings.NewReader(`{"input":{"v":1}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code)
	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

	claimed, err := store.ClaimPendingApprovalCall(ctx, resp.ExecutionID, "dead-replica", time.Now().Add(30*time.Millisecond))
	require.NoError(t, err)
	require.True(t, claimed)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "ab-agent", []string{"payments"}, "admin"))

	require.Eventually(t, func() bool {
		mgr.SettleAgent(ctx, "ab-agent")
		mgr.SweepExpired(ctx)
		cur, getErr := store.GetExecutionRecord(ctx, resp.ExecutionID)
		return getErr == nil && cur != nil && cur.Status == types.ExecutionStatusFailed &&
			cur.StatusReason != nil && *cur.StatusReason == types.ExecutionReasonAgentNotReady
	}, 5*time.Second, 100*time.Millisecond, "an abandoned releasing call must end at its deadline with agent_not_ready")
}
