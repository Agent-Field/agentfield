package handlers

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/server/middleware"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func setupApprovalHoldSQLiteStore(t *testing.T) (*storage.LocalStorage, context.Context) {
	t.Helper()
	ctx := context.Background()
	tmp := t.TempDir()
	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	err := ls.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tmp, "hold_test.db"),
			KVStorePath:  filepath.Join(tmp, "hold_test.bolt"),
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	t.Cleanup(func() { _ = ls.Close(ctx) })
	return ls, ctx
}

type recordingWebhookDispatcher struct {
	mu       sync.Mutex
	notified []string
}

func (r *recordingWebhookDispatcher) Start(context.Context) error { return nil }
func (r *recordingWebhookDispatcher) Stop(context.Context) error  { return nil }
func (r *recordingWebhookDispatcher) Notify(_ context.Context, executionID string) error {
	r.mu.Lock()
	r.notified = append(r.notified, executionID)
	r.mu.Unlock()
	return nil
}
func (r *recordingWebhookDispatcher) contains(id string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, got := range r.notified {
		if got == id {
			return true
		}
	}
	return false
}

type staticDIDResolver struct {
	didToAgent map[string]string
}

func (s *staticDIDResolver) GenerateDIDWeb(agentID string) string {
	return "did:web:localhost:agents:" + agentID
}

func (s *staticDIDResolver) ResolveAgentIDByDID(_ context.Context, did string) string {
	return s.didToAgent[did]
}

type staticPolicyEvaluator struct {
	fn func(callerTags, targetTags []string, functionName string, inputParams map[string]any) *types.PolicyEvaluationResult
}

func (s *staticPolicyEvaluator) EvaluateAccess(callerTags, targetTags []string, functionName string, inputParams map[string]any) *types.PolicyEvaluationResult {
	if s.fn != nil {
		return s.fn(callerTags, targetTags, functionName, inputParams)
	}
	return &types.PolicyEvaluationResult{Matched: false}
}

func drainAccessEventsForHoldTest(ch chan events.AccessEvent, wait time.Duration) []events.AccessEvent {
	var out []events.AccessEvent
	deadline := time.After(wait)
	for {
		select {
		case ev := <-ch:
			out = append(out, ev)
		case <-deadline:
			return out
		}
	}
}

func registerPendingAgent(t *testing.T, store *storage.LocalStorage, ctx context.Context, id, baseURL string, proposedTags []string) {
	t.Helper()
	now := time.Now().UTC()
	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              id,
		BaseURL:         baseURL,
		Reasoners:       []types.ReasonerDefinition{{ID: "work", Tags: proposedTags, ProposedTags: proposedTags}},
		Skills:          []types.SkillDefinition{{ID: "skill_a", Tags: proposedTags, ProposedTags: proposedTags}},
		ProposedTags:    proposedTags,
		HealthStatus:    types.HealthStatusUnknown,
		LifecycleStatus: types.AgentStatusPendingApproval,
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))
}

func usePendingApprovalEnv(t *testing.T, cfg config.AuthorizationConfig, mgr *ApprovalHoldManager) {
	t.Helper()
	prevCfg := GetPendingApprovalConfig()
	prevMgr := GetApprovalHoldManager()
	SetPendingApprovalConfig(cfg)
	SetApprovalHoldManager(mgr)
	t.Cleanup(func() {
		if mgr != nil {
			mgr.Stop()
		}
		SetApprovalHoldManager(prevMgr)
		SetPendingApprovalConfig(prevCfg)
	})
}

func TestExecuteAsync_PendingApproval_PersistsWaitingAndReleasesPoolReservation(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())
	registerPendingAgent(t, store, ctx, "agent-cap-a", "http://127.0.0.1:19999", []string{"payments"})
	registerPendingAgent(t, store, ctx, "agent-cap-b", "http://127.0.0.1:19998", []string{"payments"})

	cfg := config.AuthorizationConfig{
		PendingApprovalPolicy:           "wait",
		PendingApprovalWaitTimeout:      30 * time.Minute,
		MaxPendingApprovalCallsPerAgent: 2,
		MaxPendingApprovalCallsTotal:    3,
	}
	usePendingApprovalEnv(t, cfg, nil)

	pool := newAsyncWorkerPool(1, 1)
	useAsyncPoolForTest(t, pool)

	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

	submit := func(target string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/"+target, strings.NewReader(`{"input":{"k":"v"}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// First 2 calls to agent-cap-a succeed with 202 status=waiting and hold zero pool slots.
	for i := 0; i < 2; i++ {
		rec := submit("agent-cap-a.work")
		require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())
		require.Equal(t, "true", rec.Header().Get("X-AgentField-Pending-Approval"))

		var body AsyncExecuteResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, types.ExecutionStatusWaiting, body.Status)
		require.NotNil(t, body.StatusReason)
		require.Equal(t, types.ExecutionReasonWaitingForAgentApproval, *body.StatusReason)
		require.Empty(t, body.EnqueuedAt)
		require.Equal(t, 0, len(pool.reservations), "waiting execution must release pool reservation immediately")

		execRec, err := store.GetExecutionRecord(ctx, body.ExecutionID)
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusWaiting, execRec.Status)
		require.NotNil(t, execRec.StatusReason)
		require.Equal(t, types.ExecutionReasonWaitingForAgentApproval, *execRec.StatusReason)

		wfRec, err := store.GetWorkflowExecution(ctx, body.ExecutionID)
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusWaiting, wfRec.Status)
		require.Nil(t, wfRec.ApprovalRequestID, "agent approval wait must stay separate from HITL approval columns")
		require.Nil(t, wfRec.ApprovalStatus)
	}

	// 3rd call to agent-cap-a trips per-agent cap -> 503 agent_approval_queue_full + Retry-After: 5.
	recFull := submit("agent-cap-a.work")
	require.Equal(t, http.StatusServiceUnavailable, recFull.Code)
	require.Equal(t, "5", recFull.Header().Get("Retry-After"))
	require.Contains(t, recFull.Body.String(), "agent_approval_queue_full")

	// 1st call to agent-cap-b succeeds (total becomes 3/3).
	recB1 := submit("agent-cap-b.work")
	require.Equal(t, http.StatusAccepted, recB1.Code)

	// 2nd call to agent-cap-b trips global cap (3/3) -> 503 agent_approval_queue_full.
	recB2 := submit("agent-cap-b.work")
	require.Equal(t, http.StatusServiceUnavailable, recB2.Code)
	require.Equal(t, "5", recB2.Header().Get("Retry-After"))
	require.Contains(t, recB2.Body.String(), "agent_approval_queue_full")
}

func TestExecuteSync_PendingApproval_CompletesOnApproval(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"answer":"approved-ok"}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, store, ctx, "billing-agent", agentServer.URL, []string{"payments"})
	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "caller-agent",
		BaseURL:         "http://127.0.0.1:19991",
		ApprovedTags:    []string{"analytics"},
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
	}))

	callerDID := "did:web:localhost:agents:caller-agent"
	didResolver := &staticDIDResolver{didToAgent: map[string]string{callerDID: "caller-agent"}}
	policySvc := &staticPolicyEvaluator{
		fn: func(callerTags, targetTags []string, fn string, _ map[string]any) *types.PolicyEvaluationResult {
			for _, tt := range targetTags {
				if tt == "payments" {
					return &types.PolicyEvaluationResult{Matched: true, Allowed: true, PolicyID: 11, PolicyName: "allow-payments", Reason: "matched"}
				}
			}
			return &types.PolicyEvaluationResult{Matched: false}
		},
	}
	evaluator := services.NewAccessEvaluator(policySvc, nil, store, didResolver, true)
	authCfg := config.AuthorizationConfig{
		Enabled:                    true,
		DefaultDeny:                true,
		PendingApprovalPolicy:      "wait",
		PendingApprovalWaitTimeout: 5 * time.Minute,
		PostApprovalReadyGrace:     2 * time.Second,
	}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AccessEvaluator:  evaluator,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	tagSvc.SetOnApproveCallback(func(_ context.Context, agentID string) {
		mgr.NotifyApproved(agentID)
	})

	ch := events.GlobalAccessEventBus.Subscribe(t.Name())
	defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

	router := gin.New()
	router.Use(func(c *gin.Context) {
		c.Set(string(middleware.VerifiedCallerDIDKey), callerDID)
		c.Next()
	})
	router.Use(middleware.PermissionCheckMiddleware(policySvc, nil, store, didResolver, middleware.PermissionConfig{
		Enabled:             true,
		DefaultDeny:         true,
		HoldPendingApproval: true,
	}))
	router.POST("/api/v1/execute/:target", ExecuteHandler(store, payloads, nil, 5*time.Second, ""))

	rec := httptest.NewRecorder()
	done := make(chan struct{})
	go func() {
		defer close(done)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/billing-agent.work", strings.NewReader(`{"input":{"amount":10}}`))
		req.Header.Set("Content-Type", "application/json")
		router.ServeHTTP(rec, req)
	}()

	// Wait until the hold row is persisted, confirm zero access events emitted so far.
	require.Eventually(t, func() bool {
		cnt, _ := store.CountActivePendingApprovalCalls(ctx, "billing-agent")
		return cnt == 1
	}, 2*time.Second, 10*time.Millisecond)
	require.Empty(t, drainAccessEventsForHoldTest(ch, 30*time.Millisecond))

	// Approve tags mid-request.
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "billing-agent", []string{"payments"}, "admin"))

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("sync request did not complete after approval")
	}

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	var body ExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
	require.Equal(t, types.ExecutionStatusSucceeded, body.Status)
	require.Equal(t, map[string]interface{}{"answer": "approved-ok"}, body.Result)

	gotEvents := drainAccessEventsForHoldTest(ch, 100*time.Millisecond)
	require.Len(t, gotEvents, 1, "expected exactly one access decision for the held call")
	require.Equal(t, "allow", gotEvents[0].Decision)
	require.Equal(t, "allow-payments", gotEvents[0].PolicyName)
	require.Equal(t, body.ExecutionID, gotEvents[0].ExecutionID)
}

func TestExecuteSync_PendingApproval_Fails403OnRejectionAndPolicyDeny(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	t.Run("tag rejection returns 403 with reason and single deny event", func(t *testing.T) {
		store, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())
		registerPendingAgent(t, store, ctx, "rej-agent", "http://127.0.0.1:19995", []string{"sensitive"})

		didResolver := &staticDIDResolver{}
		policySvc := &staticPolicyEvaluator{}
		evaluator := services.NewAccessEvaluator(policySvc, nil, store, didResolver, true)
		authCfg := config.AuthorizationConfig{Enabled: true, DefaultDeny: true, PendingApprovalPolicy: "wait"}
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
			Store:            store,
			Payloads:         payloads,
			AccessEvaluator:  evaluator,
			AgentCallTimeout: 5 * time.Second,
			AuthConfig:       authCfg,
		})
		usePendingApprovalEnv(t, authCfg, mgr)

		tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
		tagSvc.SetOnRejectCallback(func(_ context.Context, agentID, reason string) {
			mgr.NotifyRejected(agentID, reason)
		})

		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := gin.New()
		router.POST("/api/v1/execute/:target", ExecuteHandler(store, payloads, nil, 5*time.Second, ""))

		rec := httptest.NewRecorder()
		done := make(chan struct{})
		go func() {
			defer close(done)
			req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/rej-agent.work", strings.NewReader(`{"input":{}}`))
			req.Header.Set("Content-Type", "application/json")
			router.ServeHTTP(rec, req)
		}()

		require.Eventually(t, func() bool {
			cnt, _ := store.CountActivePendingApprovalCalls(ctx, "rej-agent")
			return cnt == 1
		}, 2*time.Second, 10*time.Millisecond)

		require.NoError(t, tagSvc.RejectAgentTags(ctx, "rej-agent", "sec-admin", "untrusted build"))

		<-done
		require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())
		var resp ExecuteResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		require.Equal(t, types.ExecutionStatusFailed, resp.Status)
		require.NotNil(t, resp.StatusReason)
		require.Equal(t, types.ExecutionReasonAgentApprovalRejected, *resp.StatusReason)
		require.NotNil(t, resp.ErrorMessage)
		require.Contains(t, *resp.ErrorMessage, "untrusted build")

		got := drainAccessEventsForHoldTest(ch, 100*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "deny", got[0].Decision)
		require.Equal(t, types.ExecutionReasonAgentApprovalRejected, got[0].Reason)
	})

	t.Run("post-approval policy deny returns 403 and emits single deny event without contacting agent", func(t *testing.T) {
		store, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())

		var agentCalled atomic.Bool
		agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			agentCalled.Store(true)
			w.WriteHeader(http.StatusOK)
		}))
		defer agentServer.Close()

		registerPendingAgent(t, store, ctx, "deny-agent", agentServer.URL, []string{"payments"})
		didResolver := &staticDIDResolver{}
		policySvc := &staticPolicyEvaluator{
			fn: func(_, _ []string, _ string, _ map[string]any) *types.PolicyEvaluationResult {
				return &types.PolicyEvaluationResult{Matched: true, Allowed: false, PolicyID: 99, PolicyName: "block-all", Reason: "forbidden"}
			},
		}
		evaluator := services.NewAccessEvaluator(policySvc, nil, store, didResolver, true)
		authCfg := config.AuthorizationConfig{Enabled: true, DefaultDeny: true, PendingApprovalPolicy: "wait"}
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
			Store:            store,
			Payloads:         payloads,
			AccessEvaluator:  evaluator,
			AgentCallTimeout: 5 * time.Second,
			AuthConfig:       authCfg,
		})
		usePendingApprovalEnv(t, authCfg, mgr)

		tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
		tagSvc.SetOnApproveCallback(func(_ context.Context, agentID string) {
			mgr.NotifyApproved(agentID)
		})

		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := gin.New()
		router.POST("/api/v1/execute/:target", ExecuteHandler(store, payloads, nil, 5*time.Second, ""))

		rec := httptest.NewRecorder()
		done := make(chan struct{})
		go func() {
			defer close(done)
			req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/deny-agent.work", strings.NewReader(`{"input":{}}`))
			req.Header.Set("Content-Type", "application/json")
			router.ServeHTTP(rec, req)
		}()

		require.Eventually(t, func() bool {
			cnt, _ := store.CountActivePendingApprovalCalls(ctx, "deny-agent")
			return cnt == 1
		}, 2*time.Second, 10*time.Millisecond)

		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "deny-agent", []string{"payments"}, "admin"))
		<-done

		require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())
		require.False(t, agentCalled.Load(), "denied call must never contact target agent")
		var resp ExecuteResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		require.NotNil(t, resp.StatusReason)
		require.Equal(t, "access_denied", *resp.StatusReason)

		got := drainAccessEventsForHoldTest(ch, 100*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "deny", got[0].Decision)
		require.Equal(t, "block-all", got[0].PolicyName)
	})
}

func TestExecuteSync_PendingApproval_TimeoutKeepsExecutionWaitingAndReturnsPollURL(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"late":"completed"}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, store, ctx, "slow-approval-agent", agentServer.URL, []string{"payments"})
	authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	tagSvc.SetOnApproveCallback(func(_ context.Context, agentID string) {
		mgr.NotifyApproved(agentID)
	})

	router := gin.New()
	router.POST("/api/v1/execute/:target", ExecuteHandler(store, payloads, nil, 150*time.Millisecond, ""))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/slow-approval-agent.work", strings.NewReader(`{"input":{}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	require.Equal(t, http.StatusGatewayTimeout, rec.Code, rec.Body.String())
	execID := rec.Header().Get("X-Execution-ID")
	require.NotEmpty(t, execID)
	require.Equal(t, "/api/v1/executions/"+execID, rec.Header().Get("Location"))

	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
	require.Equal(t, execID, body["execution_id"])
	require.Equal(t, types.ExecutionStatusWaiting, body["status"])
	require.Equal(t, types.ExecutionReasonWaitingForAgentApproval, body["status_reason"])
	require.Equal(t, "/api/v1/executions/"+execID, body["poll_url"])
	require.Equal(t, "sync_wait_timeout", body["error"])

	// Execution must STILL be waiting in storage (not failed or cancelled).
	execRec, err := store.GetExecutionRecord(ctx, execID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusWaiting, execRec.Status)

	// Later approval must still dispatch and complete it.
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "slow-approval-agent", []string{"payments"}, "admin"))
	require.Eventually(t, func() bool {
		cur, _ := store.GetExecutionRecord(ctx, execID)
		return cur != nil && cur.Status == types.ExecutionStatusSucceeded
	}, 5*time.Second, 20*time.Millisecond)
}

func TestApprovalHoldManager_FIFOOrderingAndConcurrencyPacing(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()

	oldLimiter := concurrencyLimiter
	concurrencyLimiter = &AgentConcurrencyLimiter{maxPerAgent: 1}
	t.Cleanup(func() { concurrencyLimiter = oldLimiter })
	// Cleanups run last-in first-out: stop the async pool (which waits for its
	// jobs, and they release their slots through concurrencyLimiter) before the
	// limiter is restored.
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	var mu sync.Mutex
	var order []float64
	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]interface{}
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		order = append(order, body["seq"].(float64))
		mu.Unlock()
		time.Sleep(60 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, store, ctx, "fifo-agent", agentServer.URL, []string{"payments"})
	authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

	var execIDs []string
	for i := 1; i <= 4; i++ {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/fifo-agent.work", strings.NewReader(fmt.Sprintf(`{"input":{"seq":%d}}`, i)))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusAccepted, rec.Code)
		var resp AsyncExecuteResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		execIDs = append(execIDs, resp.ExecutionID)
		time.Sleep(5 * time.Millisecond)
	}

	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "fifo-agent", []string{"payments"}, "admin"))
	mgr.SettleAgent(ctx, "fifo-agent")

	require.Eventually(t, func() bool {
		for _, id := range execIDs {
			cur, _ := store.GetExecutionRecord(ctx, id)
			if cur == nil || cur.Status != types.ExecutionStatusSucceeded {
				return false
			}
		}
		return true
	}, 8*time.Second, 25*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []float64{1, 2, 3, 4}, order, "held calls must dispatch in strict FIFO order without 429 failures")
}

type toctouApprovingStore struct {
	*storage.LocalStorage
	approveOnce sync.Once
	agentID     string
}

func (s *toctouApprovingStore) CreatePendingApprovalCall(ctx context.Context, call *types.PendingApprovalCall) error {
	if err := s.LocalStorage.CreatePendingApprovalCall(ctx, call); err != nil {
		return err
	}
	s.triggerApprove(ctx)
	return nil
}

func (s *toctouApprovingStore) CreateExecutionWithPendingApprovalCall(ctx context.Context, exec *types.Execution, call *types.PendingApprovalCall, maxPerAgent, maxTotal int) error {
	if err := s.LocalStorage.CreateExecutionWithPendingApprovalCall(ctx, exec, call, maxPerAgent, maxTotal); err != nil {
		return err
	}
	s.triggerApprove(ctx)
	return nil
}

func (s *toctouApprovingStore) triggerApprove(ctx context.Context) {
	// Simulate admin approving the agent right as the hold row commits.
	s.approveOnce.Do(func() {
		tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, s.LocalStorage)
		_ = tagSvc.ApproveAgentTags(ctx, s.agentID, []string{"payments"}, "admin")
	})
}

func TestApprovalHoldManager_TOCTOUApprovalDuringInsert(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	baseStore, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"toctou":"ok"}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, baseStore, ctx, "toctou-agent", agentServer.URL, []string{"payments"})
	store := &toctouApprovingStore{LocalStorage: baseStore, agentID: "toctou-agent"}

	authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            baseStore,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/toctou-agent.work", strings.NewReader(`{"input":{}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code)

	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

	// Post-insert TOCTOU re-check must trigger settlement automatically so the execution succeeds.
	require.Eventually(t, func() bool {
		cur, _ := baseStore.GetExecutionRecord(ctx, resp.ExecutionID)
		return cur != nil && cur.Status == types.ExecutionStatusSucceeded
	}, 5*time.Second, 20*time.Millisecond)
}

func TestApprovalHoldManager_RevokeMidDrainStopsRemaining(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	var dispatched atomic.Int32
	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		dispatched.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, store, ctx, "revoke-mid-agent", agentServer.URL, []string{"payments"})

	// Use policy evaluator hook to revoke the agent immediately after the 1st call is evaluated!
	var evalCount atomic.Int32
	policySvc := &staticPolicyEvaluator{
		fn: func(_, _ []string, _ string, _ map[string]any) *types.PolicyEvaluationResult {
			if evalCount.Add(1) == 1 {
				_ = tagSvc.RevokeAgentTags(ctx, "revoke-mid-agent", "admin", "mid-drain revoke")
			}
			return &types.PolicyEvaluationResult{Matched: true, Allowed: true, PolicyID: 1, PolicyName: "allow"}
		},
	}
	evaluator := services.NewAccessEvaluator(policySvc, nil, store, &staticDIDResolver{}, true)
	authCfg := config.AuthorizationConfig{Enabled: true, DefaultDeny: true, PendingApprovalPolicy: "wait"}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AccessEvaluator:  evaluator,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

	var execIDs []string
	for i := 0; i < 3; i++ {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/revoke-mid-agent.work", strings.NewReader(`{"input":{}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusAccepted, rec.Code)
		var resp AsyncExecuteResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		execIDs = append(execIDs, resp.ExecutionID)
		time.Sleep(5 * time.Millisecond)
	}

	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "revoke-mid-agent", []string{"payments"}, "admin"))
	mgr.SettleAgent(ctx, "revoke-mid-agent")

	require.Eventually(t, func() bool {
		cur, _ := store.GetExecutionRecord(ctx, execIDs[0])
		return cur != nil && cur.Status == types.ExecutionStatusSucceeded
	}, 5*time.Second, 20*time.Millisecond)

	// Remaining 2 calls must stay held/waiting because the agent was revoked mid-drain.
	for _, id := range execIDs[1:] {
		cur, err := store.GetExecutionRecord(ctx, id)
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusWaiting, cur.Status)
		hold, err := store.GetPendingApprovalCall(ctx, id)
		require.NoError(t, err)
		require.Equal(t, types.PendingApprovalCallStateHeld, hold.State)
	}
	require.Equal(t, int32(1), dispatched.Load())
}

func TestApprovalHoldManager_CancelWinsRaceWithApprove(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())
	webhooks := &recordingWebhookDispatcher{}

	var called atomic.Bool
	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		called.Store(true)
		w.WriteHeader(http.StatusOK)
	}))
	defer agentServer.Close()

	registerPendingAgent(t, store, ctx, "cancel-race-agent", agentServer.URL, []string{"payments"})
	authCfg := config.AuthorizationConfig{Enabled: true, PendingApprovalPolicy: "wait"}
	evaluator := services.NewAccessEvaluator(&staticPolicyEvaluator{}, nil, store, &staticDIDResolver{}, false)
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		Webhooks:         webhooks,
		AccessEvaluator:  evaluator,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, webhooks, 5*time.Second, ""))
	router.POST("/api/v1/executions/:execution_id/cancel", CancelExecutionHandler(store))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/cancel-race-agent.work", strings.NewReader(`{"input":{}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code)

	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

	ch := events.GlobalAccessEventBus.Subscribe(t.Name())
	defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

	// Cancel first, then approve — cancelled execution must never dispatch and must emit zero deny AccessEvents.
	cancelReq := httptest.NewRequest(http.MethodPost, "/api/v1/executions/"+resp.ExecutionID+"/cancel", strings.NewReader(`{"reason":"user aborted"}`))
	cancelReq.Header.Set("Content-Type", "application/json")
	cancelRec := httptest.NewRecorder()
	router.ServeHTTP(cancelRec, cancelReq)
	require.Equal(t, http.StatusOK, cancelRec.Code)

	hold, err := store.GetPendingApprovalCall(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.PendingApprovalCallStateCancelled, hold.State)

	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "cancel-race-agent", []string{"payments"}, "admin"))
	mgr.SettleAgent(ctx, "cancel-race-agent")

	time.Sleep(100 * time.Millisecond)
	require.False(t, called.Load(), "cancelled call must never be dispatched")

	cur, err := store.GetExecutionRecord(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusCancelled, cur.Status)

	got := drainAccessEventsForHoldTest(ch, 50*time.Millisecond)
	require.Empty(t, got, "user cancellation must emit zero access denial events")
}

func TestApprovalHoldManager_ExpiryRemovalAndSuspension(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())
	webhooks := &recordingWebhookDispatcher{}

	registerPendingAgent(t, store, ctx, "expire-agent", "http://127.0.0.1:19980", []string{"payments"})
	registerPendingAgent(t, store, ctx, "remove-agent", "http://127.0.0.1:19981", []string{"payments"})
	registerPendingAgent(t, store, ctx, "suspend-agent", "http://127.0.0.1:19982", []string{"payments"})

	authCfg := config.AuthorizationConfig{
		Enabled:                    true,
		PendingApprovalPolicy:      "wait",
		PendingApprovalWaitTimeout: 40 * time.Millisecond,
	}
	evaluator := services.NewAccessEvaluator(&staticPolicyEvaluator{}, nil, store, &staticDIDResolver{}, false)
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		Webhooks:         webhooks,
		AccessEvaluator:  evaluator,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, webhooks, 5*time.Second, ""))

	submitWithWebhook := func(target string) string {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/"+target, strings.NewReader(`{"input":{}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusAccepted, rec.Code)
		var resp AsyncExecuteResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		// Register a webhook directly in storage to verify delivery on terminal outcomes.
		require.NoError(t, store.RegisterExecutionWebhook(ctx, &types.ExecutionWebhook{
			ExecutionID: resp.ExecutionID,
			URL:         "https://example.com/hook",
			Status:      types.ExecutionWebhookStatusPending,
		}))
		return resp.ExecutionID
	}

	ch := events.GlobalAccessEventBus.Subscribe(t.Name())
	defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

	// 1. Expiry -> status=timeout, status_reason=agent_approval_timeout, webhook + deny event.
	expExecID := submitWithWebhook("expire-agent.work")
	time.Sleep(60 * time.Millisecond)
	mgr.SweepExpired(ctx)

	expRec, err := store.GetExecutionRecord(ctx, expExecID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusTimeout, expRec.Status)
	require.NotNil(t, expRec.StatusReason)
	require.Equal(t, types.ExecutionReasonAgentApprovalTimeout, *expRec.StatusReason)
	require.True(t, webhooks.contains(expExecID))

	// 2. Removal -> status=failed, status_reason=agent_removed, webhook + deny event.
	SetPendingApprovalConfig(config.AuthorizationConfig{Enabled: true, PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute})
	remExecID := submitWithWebhook("remove-agent.work")
	mgr.FailRemovedAgent(ctx, "remove-agent")

	remRec, err := store.GetExecutionRecord(ctx, remExecID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusFailed, remRec.Status)
	require.NotNil(t, remRec.StatusReason)
	require.Equal(t, types.ExecutionReasonAgentRemoved, *remRec.StatusReason)
	require.True(t, webhooks.contains(remExecID))

	// 3. Suspension -> status=failed, status_reason=agent_suspended, webhook + deny event.
	suspExecID := submitWithWebhook("suspend-agent.work")
	_, _, err = store.SuspendNode(ctx, "suspend-agent", "policy breach", "admin")
	require.NoError(t, err)
	mgr.SettleAgent(ctx, "suspend-agent")

	suspRec, err := store.GetExecutionRecord(ctx, suspExecID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusFailed, suspRec.Status)
	require.NotNil(t, suspRec.StatusReason)
	require.Equal(t, "agent_suspended", *suspRec.StatusReason)
	require.True(t, webhooks.contains(suspExecID))

	got := drainAccessEventsForHoldTest(ch, 100*time.Millisecond)
	require.Len(t, got, 3)
	reasons := map[string]bool{}
	for _, ev := range got {
		require.Equal(t, "deny", ev.Decision)
		reasons[ev.Reason] = true
	}
	require.True(t, reasons[types.ExecutionReasonAgentApprovalTimeout])
	require.True(t, reasons[types.ExecutionReasonAgentRemoved])
	require.True(t, reasons["agent_suspended"])
}

func TestApprovalHoldManager_PostApprovalReadinessGraceAbsorbsECONNREFUSED(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	// Reserve a free loopback port, then close it so dials get ECONNREFUSED until we re-bind.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := ln.Addr().String()
	require.NoError(t, ln.Close())

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())
	registerPendingAgent(t, store, ctx, "delayed-bind-agent", "http://"+addr, []string{"payments"})

	authCfg := config.AuthorizationConfig{
		PendingApprovalPolicy:      "wait",
		PendingApprovalWaitTimeout: 5 * time.Minute,
		PostApprovalReadyGrace:     5 * time.Second,
	}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/delayed-bind-agent.work", strings.NewReader(`{"input":{"v":1}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code)

	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	tagSvc.SetOnApproveCallback(func(_ context.Context, agentID string) {
		mgr.NotifyApproved(agentID)
	})
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "delayed-bind-agent", []string{"payments"}, "admin"))

	// Delay binding the HTTP listener by 700ms (simulating SDK waitForApproval startup gap).
	time.Sleep(700 * time.Millisecond)
	lateLn, err := net.Listen("tcp", addr)
	require.NoError(t, err)
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ready":"after-grace"}`))
	}))
	srv.Listener = lateLn
	srv.Start()
	defer srv.Close()

	require.Eventually(t, func() bool {
		cur, _ := store.GetExecutionRecord(ctx, resp.ExecutionID)
		return cur != nil && cur.Status == types.ExecutionStatusSucceeded
	}, 6*time.Second, 25*time.Millisecond)
}

func TestApprovalHoldManager_RestartRecoveryPreservesCallerDIDAndDispatches(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	var seenCallerDID atomic.Value
	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenCallerDID.Store(r.Header.Get("X-Caller-DID"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"recovered":true}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, store, ctx, "restart-agent", agentServer.URL, []string{"payments"})
	authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
	usePendingApprovalEnv(t, authCfg, nil)

	const verifiedCaller = "did:web:localhost:agents:persisted-caller"
	router := gin.New()
	router.Use(func(c *gin.Context) {
		c.Set(string(middleware.VerifiedCallerDIDKey), verifiedCaller)
		c.Next()
	})
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/restart-agent.work", strings.NewReader(`{"input":{"a":1}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code)

	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

	// Wipe in-memory DID cache to simulate full control-plane process restart.
	lookupExecutionDIDs(resp.ExecutionID, true)

	// Approve while control plane is "down", then boot a fresh ApprovalHoldManager and call Recover.
	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "restart-agent", []string{"payments"}, "admin"))

	freshMgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	defer freshMgr.Stop()
	freshMgr.Recover(ctx)

	require.Eventually(t, func() bool {
		cur, _ := store.GetExecutionRecord(ctx, resp.ExecutionID)
		return cur != nil && cur.Status == types.ExecutionStatusSucceeded
	}, 5*time.Second, 20*time.Millisecond)
	require.Equal(t, verifiedCaller, seenCallerDID.Load())
}

func TestTriggerDispatcher_PendingApproval_HoldsAndDispatchesOnApproval(t *testing.T) {
	store, ctx := setupApprovalHoldSQLiteStore(t)

	var received atomic.Int32
	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		received.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"handled":true}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, store, ctx, "trig-agent", agentServer.URL, []string{"payments"})
	registerPendingAgent(t, store, ctx, "trig-rej-agent", agentServer.URL, []string{"payments"})

	trig := &types.Trigger{
		ID:             "trig-1",
		SourceName:     "webhook",
		TargetNodeID:   "trig-agent",
		TargetReasoner: "work",
		Enabled:        true,
	}
	require.NoError(t, store.CreateTrigger(ctx, trig))
	ev := &types.InboundEvent{
		ID:                "ev-1",
		TriggerID:         trig.ID,
		SourceName:        "webhook",
		EventType:         "invoice.created",
		RawPayload:        json.RawMessage(`{"id":1}`),
		NormalizedPayload: json.RawMessage(`{"id":1}`),
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        time.Now().UTC(),
	}
	require.NoError(t, store.InsertInboundEvent(ctx, ev))

	authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
	dispatcher := services.NewTriggerDispatcher(store, nil).WithAuthorizationConfig(authCfg)
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:             store,
		TriggerDispatcher: dispatcher,
		AgentCallTimeout:  5 * time.Second,
		AuthConfig:        authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	// Dispatch while pending -> held with inbound_events.status == waiting_approval and agent NOT called.
	dispatcher.DispatchEvent(ctx, trig, ev)
	require.Equal(t, int32(0), received.Load())

	storedEv, err := store.GetInboundEvent(ctx, ev.ID)
	require.NoError(t, err)
	require.Equal(t, types.InboundEventStatusWaitingApproval, storedEv.Status)

	cnt, err := store.CountActivePendingApprovalCalls(ctx, "trig-agent")
	require.NoError(t, err)
	require.Equal(t, 1, cnt)

	// Approve -> dispatched and inbound_events.status == dispatched.
	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "trig-agent", []string{"payments"}, "admin"))
	mgr.SettleAgent(ctx, "trig-agent")

	require.Equal(t, int32(1), received.Load())
	storedEv, err = store.GetInboundEvent(ctx, ev.ID)
	require.NoError(t, err)
	require.Equal(t, types.InboundEventStatusDispatched, storedEv.Status)

	// Rejection fails held trigger cleanly.
	trigRej := &types.Trigger{
		ID:             "trig-rej",
		SourceName:     "schedule",
		TargetNodeID:   "trig-rej-agent",
		TargetReasoner: "work",
		Enabled:        true,
	}
	require.NoError(t, store.CreateTrigger(ctx, trigRej))
	evRej := &types.InboundEvent{
		ID:                "ev-rej",
		TriggerID:         trigRej.ID,
		SourceName:        "schedule",
		EventType:         "tick",
		RawPayload:        json.RawMessage(`{}`),
		NormalizedPayload: json.RawMessage(`{}`),
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        time.Now().UTC(),
	}
	require.NoError(t, store.InsertInboundEvent(ctx, evRej))
	dispatcher.DispatchEvent(ctx, trigRej, evRej)

	require.NoError(t, tagSvc.RejectAgentTags(ctx, "trig-rej-agent", "admin", "bad tags"))
	mgr.FailRejectedAgent(ctx, "trig-rej-agent", "bad tags")

	storedRej, err := store.GetInboundEvent(ctx, evRej.ID)
	require.NoError(t, err)
	require.Equal(t, types.InboundEventStatusFailed, storedRej.Status)
	require.Contains(t, storedRej.ErrorMessage, "bad tags")
}

func TestMCP_ExecuteReasoner_PendingApproval_WaitForRunSucceedsAfterApproval(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"mcp_result":"done"}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, store, ctx, "mcp-agent", agentServer.URL, []string{"payments"})
	authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	tagSvc.SetOnApproveCallback(func(_ context.Context, agentID string) {
		mgr.NotifyApproved(agentID)
	})

	router := gin.New()
	router.POST("/mcp", MCPHandler(store, payloads, nil, 5*time.Second, "", "test", nil))

	execResp, isErr := mcpCallTool(t, router, "execute_reasoner", map[string]interface{}{
		"target": "mcp-agent.work",
		"input":  map[string]interface{}{"x": 1},
	})
	require.False(t, isErr, "execute_reasoner returned error: %v", execResp)
	require.Equal(t, types.ExecutionStatusWaiting, execResp["status"])
	require.Equal(t, types.ExecutionReasonWaitingForAgentApproval, execResp["status_reason"])
	runID, _ := execResp["run_id"].(string)
	require.NotEmpty(t, runID)

	go func() {
		time.Sleep(100 * time.Millisecond)
		_ = tagSvc.ApproveAgentTags(ctx, "mcp-agent", []string{"payments"}, "admin")
	}()

	waitResp, isErr := mcpCallTool(t, router, "wait_run", map[string]interface{}{
		"run_id":          runID,
		"timeout_seconds": 5,
	})
	require.False(t, isErr, "wait_run returned error: %v", waitResp)
	require.Equal(t, false, waitResp["timed_out"])
	require.Equal(t, types.ExecutionStatusSucceeded, waitResp["status"])
}

type versionedOnlyStore struct {
	*storage.LocalStorage
	versionedNodeID string
}

func (s *versionedOnlyStore) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	if id == s.versionedNodeID {
		return nil, fmt.Errorf("agent '%s' not found", id)
	}
	return s.LocalStorage.GetAgent(ctx, id)
}

func TestExecutePrepare_AllVersionsPendingApproval_HoldsInsteadOf400(t *testing.T) {
	gin.SetMode(gin.TestMode)

	baseStore, ctx := setupApprovalHoldSQLiteStore(t)
	now := time.Now().UTC()
	for _, ver := range []string{"v1", "v2"} {
		require.NoError(t, baseStore.RegisterAgent(ctx, &types.AgentNode{
			ID:              "versioned-pending",
			Version:         ver,
			BaseURL:         "http://127.0.0.1:19990",
			Reasoners:       []types.ReasonerDefinition{{ID: "work", Tags: []string{"payments"}}},
			ProposedTags:    []string{"payments"},
			HealthStatus:    types.HealthStatusUnknown,
			LifecycleStatus: types.AgentStatusPendingApproval,
			RegisteredAt:    now,
			LastHeartbeat:   now,
		}))
	}

	store := &versionedOnlyStore{LocalStorage: baseStore, versionedNodeID: "versioned-pending"}
	usePendingApprovalEnv(t, config.AuthorizationConfig{PendingApprovalPolicy: "wait"}, nil)
	controller := newExecutionController(store, nil, nil, 5*time.Second, "")

	plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
		ctx,
		"versioned-pending.work",
		ExecuteRequest{Input: map[string]interface{}{"k": "v"}},
		executionHeaders{},
		"",
		"",
		true,
		types.ExecutionStatusQueued,
	)
	require.NoError(t, err)
	require.NotNil(t, plan)
	require.True(t, plan.heldForApproval)
	require.Equal(t, types.ExecutionStatusWaiting, plan.exec.Status)
	require.NotNil(t, plan.exec.StatusReason)
	require.Equal(t, types.ExecutionReasonWaitingForAgentApproval, *plan.exec.StatusReason)
	require.NotEmpty(t, plan.routedVersion)
}
