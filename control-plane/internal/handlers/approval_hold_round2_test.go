package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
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

// flippingApprovalStore simulates an agent transitioning from pending_approval
// to ready immediately after the first GetAgent call (the permission middleware
// read), right before the handler re-reads the agent.
type flippingApprovalStore struct {
	*storage.LocalStorage
	targetID string
	reads    atomic.Int32
}

func (s *flippingApprovalStore) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	agent, err := s.LocalStorage.GetAgent(ctx, id)
	if err != nil || agent == nil || id != s.targetID {
		return agent, err
	}
	n := s.reads.Add(1)
	if n == 1 {
		return agent, nil
	}
	copyAgent := *agent
	copyAgent.LifecycleStatus = types.AgentStatusReady
	copyAgent.HealthStatus = types.HealthStatusActive
	copyAgent.ApprovedTags = append([]string(nil), agent.ProposedTags...)
	return &copyAgent, nil
}

// H1: An agent approved between the permission middleware's pending check and
// the handler's admission read must still be evaluated by the access policy
// (and emit its single AccessEvent) on sync, async, session-tool, replay, MCP,
// and legacy hold paths.
func TestH1_ApprovalRaceBetweenMiddlewareAndHandler_EnforcesPolicy(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	const callerDID = "did:web:localhost:agents:caller-h1"

	denyPolicy := &staticPolicyEvaluator{
		fn: func(_, _ []string, _ string, _ map[string]any) *types.PolicyEvaluationResult {
			return &types.PolicyEvaluationResult{
				Matched:    true,
				Allowed:    false,
				PolicyID:   99,
				PolicyName: "deny-all",
				Reason:     "denied_by_policy",
			}
		},
	}
	allowPolicy := &staticPolicyEvaluator{
		fn: func(_, _ []string, _ string, _ map[string]any) *types.PolicyEvaluationResult {
			return &types.PolicyEvaluationResult{
				Matched:    true,
				Allowed:    true,
				PolicyID:   100,
				PolicyName: "allow-all",
				Reason:     "allowed_by_policy",
			}
		},
	}
	didRes := &staticDIDResolver{didToAgent: map[string]string{callerDID: "caller-h1"}}

	runPath := func(t *testing.T, pathKind string, pol services.AccessPolicyEvaluator, expectStatus int, expectDecision string, expectAgentHits int32) {
		t.Helper()
		baseStore, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())

		var agentHits atomic.Int32
		agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			agentHits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		}))
		defer agentServer.Close()

		registerPendingAgent(t, baseStore, ctx, "race-agent", agentServer.URL, []string{"payments"})
		flipStore := &flippingApprovalStore{LocalStorage: baseStore, targetID: "race-agent"}
		usePendingApprovalEnv(t, config.AuthorizationConfig{
			Enabled:               true,
			DefaultDeny:           true,
			PendingApprovalPolicy: "wait",
		}, nil)

		mw := middleware.PermissionCheckMiddleware(pol, nil, flipStore, didRes, middleware.PermissionConfig{
			Enabled:             true,
			DefaultDeny:         true,
			HoldPendingApproval: true,
		})

		router := gin.New()
		router.Use(func(c *gin.Context) {
			c.Set(string(middleware.VerifiedCallerDIDKey), callerDID)
			c.Next()
		})
		router.POST("/api/v1/execute/:target", mw, ExecuteHandler(flipStore, payloads, nil, 5*time.Second, ""))
		router.POST("/api/v1/execute/async/:target", mw, ExecuteAsyncHandler(flipStore, payloads, nil, 5*time.Second, ""))
		router.POST("/api/v1/session-instances/:session_id/tools/:tool", func(c *gin.Context) {
			c.Params = append(c.Params, gin.Param{Key: "target", Value: "race-agent." + c.Param("tool")})
			c.Next()
		}, mw, ExecuteAsyncHandler(flipStore, payloads, nil, 5*time.Second, ""))

		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		var url string
		switch pathKind {
		case "sync":
			url = "/api/v1/execute/race-agent.work"
		case "async":
			url = "/api/v1/execute/async/race-agent.work"
		case "session-tool":
			url = "/api/v1/session-instances/sess-1/tools/work"
		default:
			t.Fatalf("unknown pathKind %s", pathKind)
		}

		req := httptest.NewRequest(http.MethodPost, url, strings.NewReader(`{"input":{"amount":10}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, expectStatus, rec.Code, "body=%s", rec.Body.String())
		if expectDecision == "deny" {
			require.Contains(t, rec.Body.String(), "access_denied")
			time.Sleep(100 * time.Millisecond)
			require.Equal(t, int32(0), agentHits.Load(), "denied call must never reach target agent")
		} else {
			require.Eventually(t, func() bool {
				return agentHits.Load() == expectAgentHits
			}, 3*time.Second, 20*time.Millisecond)
		}

		got := drainAccessEventsForHoldTest(ch, 150*time.Millisecond)
		require.Len(t, got, 1, "must emit exactly one access decision on approval race")
		require.Equal(t, expectDecision, got[0].Decision)
	}

	for _, kind := range []string{"sync", "async", "session-tool"} {
		t.Run("deny_"+kind, func(t *testing.T) {
			runPath(t, kind, denyPolicy, http.StatusForbidden, "deny", 0)
		})
	}
	t.Run("allow_async", func(t *testing.T) {
		runPath(t, "async", allowPolicy, http.StatusAccepted, "allow", 1)
	})
}

func TestH1_ReplayHitAndMCPAndLegacy_EnforceDeferredPolicy(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	const callerDID = "did:web:localhost:agents:caller-h1-extra"
	denyPolicy := &staticPolicyEvaluator{
		fn: func(_, _ []string, _ string, _ map[string]any) *types.PolicyEvaluationResult {
			return &types.PolicyEvaluationResult{Matched: true, Allowed: false, PolicyID: 77, PolicyName: "deny-all", Reason: "denied"}
		},
	}
	didRes := &staticDIDResolver{didToAgent: map[string]string{callerDID: "caller-h1-extra"}}

	t.Run("replay hit after middleware deferred still evaluates policy and returns 403", func(t *testing.T) {
		store, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())
		registerPendingAgent(t, store, ctx, "replay-agent", "http://127.0.0.1:19991", []string{"payments"})

		// Seed a prior succeeded execution so findReplayHit matches and clears holdingForApproval.
		now := time.Now().UTC()
		require.NoError(t, store.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   "exec-source-1",
			RunID:         "run-source-1",
			AgentNodeID:   "replay-agent",
			NodeID:        "replay-agent",
			ReasonerID:    "work",
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(`{"input":{"k":"v"}}`),
			ResultPayload: json.RawMessage(`{"cached":true}`),
			StartedAt:     now.Add(-time.Minute),
		}))

		usePendingApprovalEnv(t, config.AuthorizationConfig{Enabled: true, DefaultDeny: true, PendingApprovalPolicy: "wait"}, nil)
		mw := middleware.PermissionCheckMiddleware(denyPolicy, nil, store, didRes, middleware.PermissionConfig{
			Enabled:             true,
			DefaultDeny:         true,
			HoldPendingApproval: true,
		})

		router := gin.New()
		router.Use(func(c *gin.Context) {
			c.Set(string(middleware.VerifiedCallerDIDKey), callerDID)
			c.Next()
		})
		router.POST("/api/v1/execute/async/:target", mw, ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/replay-agent.work", strings.NewReader(`{"input":{"k":"v"}}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Parent-Execution-ID", "parent-1")
		req.Header.Set("X-AgentField-Replay-Source-Run-ID", "run-source-1")
		req.Header.Set("X-AgentField-Replay-Mode", "all-succeeded")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusForbidden, rec.Code, "body=%s", rec.Body.String())
		require.Contains(t, rec.Body.String(), "access_denied")
		got := drainAccessEventsForHoldTest(ch, 150*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "deny", got[0].Decision)
	})

	t.Run("MCP approval race between authorizer and startAsyncRun enforces policy", func(t *testing.T) {
		baseStore, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())

		var agentHits atomic.Int32
		agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			agentHits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		}))
		defer agentServer.Close()

		registerPendingAgent(t, baseStore, ctx, "mcp-race", agentServer.URL, []string{"payments"})
		flipStore := &flippingApprovalStore{LocalStorage: baseStore, targetID: "mcp-race"}
		usePendingApprovalEnv(t, config.AuthorizationConfig{Enabled: true, DefaultDeny: true, PendingApprovalPolicy: "wait"}, nil)

		perm := middleware.PermissionCheckMiddleware(denyPolicy, nil, flipStore, didRes, middleware.PermissionConfig{
			Enabled:             true,
			DefaultDeny:         true,
			HoldPendingApproval: true,
		})
		authorizer := func(reqCtx context.Context, cDID, target string, input map[string]interface{}) (string, *services.AccessEvaluator, bool, error) {
			body, _ := json.Marshal(map[string]interface{}{"input": input})
			req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/"+target, bytes.NewReader(body)).WithContext(reqCtx)
			rec := httptest.NewRecorder()
			checkCtx, _ := gin.CreateTestContext(rec)
			checkCtx.Request = req
			checkCtx.Params = gin.Params{{Key: "target", Value: target}}
			if cDID != "" {
				checkCtx.Set(string(middleware.VerifiedCallerDIDKey), cDID)
			}
			perm(checkCtx)
			if rec.Code >= http.StatusBadRequest || checkCtx.IsAborted() {
				return "", nil, false, fmt.Errorf("permission check rejected target")
			}
			return middleware.GetTargetDID(checkCtx), middleware.GetDeferredAccessEvaluator(checkCtx), middleware.IsTargetPendingApproval(checkCtx), nil
		}

		router := gin.New()
		router.Use(func(c *gin.Context) {
			c.Set(string(middleware.VerifiedCallerDIDKey), callerDID)
			c.Next()
		})
		router.POST("/mcp", MCPHandler(flipStore, payloads, nil, 5*time.Second, "", "test", authorizer))

		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		payload, isErr := mcpCallTool(t, router, "execute_reasoner", map[string]interface{}{
			"target": "mcp-race.work",
			"input":  map[string]interface{}{"x": 1},
		})
		require.True(t, isErr, "MCP call must fail with policy denial on approval race, got %v", payload)
		require.Equal(t, "access_denied", payload["error"])
		time.Sleep(100 * time.Millisecond)
		require.Equal(t, int32(0), agentHits.Load(), "denied MCP call must never reach target agent")

		got := drainAccessEventsForHoldTest(ch, 150*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "deny", got[0].Decision)
	})

	t.Run("legacy reasoner hold path approval race enforces policy when auth is enabled", func(t *testing.T) {
		baseStore, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())

		var agentHits atomic.Int32
		agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			agentHits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		}))
		defer agentServer.Close()

		registerPendingAgent(t, baseStore, ctx, "legacy-race", agentServer.URL, []string{"payments"})
		flipStore := &flippingApprovalStore{LocalStorage: baseStore, targetID: "legacy-race"}

		authCfg := config.AuthorizationConfig{Enabled: true, DefaultDeny: true, PendingApprovalPolicy: "wait"}
		eval := services.NewAccessEvaluator(denyPolicy, nil, flipStore, didRes, true)
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
			Store:           flipStore,
			Payloads:        payloads,
			AccessEvaluator: eval,
			AuthConfig:      authCfg,
		})
		usePendingApprovalEnv(t, authCfg, mgr)

		router := gin.New()
		router.Use(func(c *gin.Context) {
			c.Set(string(middleware.VerifiedCallerDIDKey), callerDID)
			c.Next()
		})
		router.POST("/api/v1/reasoners/:reasoner_id", ExecuteReasonerHandler(flipStore))

		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		req := httptest.NewRequest(http.MethodPost, "/api/v1/reasoners/legacy-race.work", strings.NewReader(`{"input":{}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusForbidden, rec.Code, "body=%s", rec.Body.String())
		require.Contains(t, rec.Body.String(), "access_denied")
		require.Equal(t, int32(0), agentHits.Load())

		got := drainAccessEventsForHoldTest(ch, 150*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "deny", got[0].Decision)
	})
}

type failingAgentLookupStore struct {
	*storage.LocalStorage
	failLookups atomic.Bool
}

func (s *failingAgentLookupStore) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	if s.failLookups.Load() {
		return nil, errors.New("database is locked")
	}
	return s.LocalStorage.GetAgent(ctx, id)
}

func (s *failingAgentLookupStore) ListAgentVersions(ctx context.Context, id string) ([]*types.AgentNode, error) {
	if s.failLookups.Load() {
		return nil, errors.New("database is locked")
	}
	return s.LocalStorage.ListAgentVersions(ctx, id)
}

// H2: Reconcile marks an agent removed only on a definite not-found, never on a
// transient store error (both GetAgent and ListAgentVersions failing).
func TestH2_ReconcileStoreError_DoesNotMarkAgentRemoved(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	baseStore, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"recovered":true}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, baseStore, ctx, "flaky-agent", agentServer.URL, []string{"payments"})
	flakyStore := &failingAgentLookupStore{LocalStorage: baseStore}

	authCfg := config.AuthorizationConfig{Enabled: true, PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            flakyStore,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(baseStore, payloads, nil, 5*time.Second, ""))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/flaky-agent.work", strings.NewReader(`{"input":{}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code)

	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

	// Both GetAgent and ListAgentVersions return "database is locked".
	flakyStore.failLookups.Store(true)
	mgr.ReconcileAll(ctx)
	mgr.SettleAgent(ctx, "flaky-agent")

	execRec, err := baseStore.GetExecutionRecord(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusWaiting, execRec.Status, "transient store error must never fail execution as agent_removed")
	holdRow, err := baseStore.GetPendingApprovalCall(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.PendingApprovalCallStateHeld, holdRow.State)

	// Once storage recovers and agent is approved, next ReconcileAll dispatches it.
	flakyStore.failLookups.Store(false)
	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, baseStore)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "flaky-agent", []string{"payments"}, "admin"))
	mgr.ReconcileAll(ctx)

	require.Eventually(t, func() bool {
		cur, _ := baseStore.GetExecutionRecord(ctx, resp.ExecutionID)
		return cur != nil && cur.Status == types.ExecutionStatusSucceeded
	}, 5*time.Second, 20*time.Millisecond)
}

// H3: An abandoned releasing claim whose lease expired is reclaimable by drain,
// reconcile, and Recover; SweepExpired never fails a call whose agent is approved.
func TestH3_AbandonedReleasingClaim_ReclaimedAndNeverFailedBySweep(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	var agentHits atomic.Int32
	agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		agentHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"reclaimed":true}`))
	}))
	defer agentServer.Close()

	registerPendingAgent(t, store, ctx, "reclaim-agent", agentServer.URL, []string{"payments"})
	authCfg := config.AuthorizationConfig{
		PendingApprovalPolicy:      "wait",
		PendingApprovalWaitTimeout: 50 * time.Millisecond,
	}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            store,
		Payloads:         payloads,
		AgentCallTimeout: 5 * time.Second,
		AuthConfig:       authCfg,
		InstanceID:       "healthy-replica",
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/reclaim-agent.work", strings.NewReader(`{"input":{"v":1}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code)

	var resp AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

	// Approve the agent, then simulate a dead replica claiming the row and abandoning it
	// with an already-expired lease AND wait past expires_at.
	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "reclaim-agent", []string{"payments"}, "admin"))

	claimed, err := store.ClaimPendingApprovalCall(ctx, resp.ExecutionID, "dead-replica", time.Now().UTC().Add(-time.Second))
	require.NoError(t, err)
	require.True(t, claimed)

	time.Sleep(80 * time.Millisecond) // past expires_at

	// SweepExpired must NEVER fail an approved agent's releasing/reclaimable row.
	mgr.SweepExpired(ctx)
	cur, err := store.GetExecutionRecord(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusWaiting, cur.Status, "SweepExpired must not fail approved agent's abandoned releasing call")

	// Recover must reclaim the expired releasing claim and run the call exactly once.
	// Subscribe first: the global completion worker publishes the terminal event
	// (through the package-level logger) after the status write, so waiting for
	// the event joins that worker before this test returns and a later test
	// swaps the logger.
	eventsCh := events.GlobalExecutionEventBus.Subscribe("h3-abandoned-releasing")
	defer events.GlobalExecutionEventBus.Unsubscribe("h3-abandoned-releasing")
	mgr.Recover(ctx)
	defer mgr.Stop()

	require.Eventually(t, func() bool {
		c, _ := store.GetExecutionRecord(ctx, resp.ExecutionID)
		return c != nil && c.Status == types.ExecutionStatusSucceeded
	}, 5*time.Second, 20*time.Millisecond)
	require.Equal(t, int32(1), agentHits.Load(), "reclaimed call must run exactly once")
	timeout := time.After(5 * time.Second)
	for done := false; !done; {
		select {
		case ev := <-eventsCh:
			done = ev.ExecutionID == resp.ExecutionID && ev.Status == string(types.ExecutionStatusSucceeded)
		case <-timeout:
			t.Fatalf("terminal event for %s was not published", resp.ExecutionID)
		}
	}

	holdRow, err := store.GetPendingApprovalCall(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.PendingApprovalCallStateDispatched, holdRow.State)

	// Verify shutdown claim release uses context.WithoutCancel so cancelled ctx still releases claim.
	now := time.Now().UTC()
	require.NoError(t, store.CreatePendingApprovalCall(ctx, &types.PendingApprovalCall{
		ExecutionID: "exec-cancel-release",
		AgentNodeID: "reclaim-agent",
		Kind:        types.PendingApprovalCallKindExecute,
		HeldAt:      now,
		ExpiresAt:   now.Add(time.Minute),
	}))
	ok, err := store.ClaimPendingApprovalCall(ctx, "exec-cancel-release", "healthy-replica", now.Add(time.Minute))
	require.NoError(t, err)
	require.True(t, ok)
	cancelledCtx, cancel := context.WithCancel(ctx)
	cancel()
	mgr.releaseClaim(cancelledCtx, store, "exec-cancel-release")
	releasedRow, err := store.GetPendingApprovalCall(ctx, "exec-cancel-release")
	require.NoError(t, err)
	require.Equal(t, types.PendingApprovalCallStateHeld, releasedRow.State)
}

// M1: Per-agent and total caps are enforced atomically under concurrent submits.
func TestM1_ConcurrentHandlerAdmission_EnforcesPerAgentAndTotalCapsAtomically(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	t.Run("per-agent cap 3 with 2 held and 12 concurrent submits admits exactly 1", func(t *testing.T) {
		store, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())
		registerPendingAgent(t, store, ctx, "cap-agent", "http://127.0.0.1:19992", []string{"payments"})

		usePendingApprovalEnv(t, config.AuthorizationConfig{
			PendingApprovalPolicy:           "wait",
			PendingApprovalWaitTimeout:      10 * time.Minute,
			MaxPendingApprovalCallsPerAgent: 3,
			MaxPendingApprovalCallsTotal:    100,
		}, nil)

		router := gin.New()
		router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

		submit := func() int {
			req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/cap-agent.work", strings.NewReader(`{"input":{}}`))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			return rec.Code
		}

		require.Equal(t, http.StatusAccepted, submit())
		require.Equal(t, http.StatusAccepted, submit())

		const concurrent = 12
		var accepted, rejected atomic.Int32
		start := make(chan struct{})
		var wg sync.WaitGroup
		for i := 0; i < concurrent; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				code := submit()
				if code == http.StatusAccepted {
					accepted.Add(1)
				} else if code == http.StatusServiceUnavailable {
					rejected.Add(1)
				}
			}()
		}
		close(start)
		wg.Wait()

		require.Equal(t, int32(1), accepted.Load(), "exact cap enforcement: only 1 of 12 concurrent submits allowed")
		require.Equal(t, int32(11), rejected.Load())

		cnt, err := store.CountActivePendingApprovalCalls(ctx, "cap-agent")
		require.NoError(t, err)
		require.Equal(t, 3, cnt)
	})

	t.Run("global cap 4 across multiple agents admits exactly remaining slots", func(t *testing.T) {
		store, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())
		registerPendingAgent(t, store, ctx, "global-a", "http://127.0.0.1:19993", []string{"payments"})
		registerPendingAgent(t, store, ctx, "global-b", "http://127.0.0.1:19994", []string{"payments"})
		registerPendingAgent(t, store, ctx, "global-c", "http://127.0.0.1:19995", []string{"payments"})

		usePendingApprovalEnv(t, config.AuthorizationConfig{
			PendingApprovalPolicy:           "wait",
			PendingApprovalWaitTimeout:      10 * time.Minute,
			MaxPendingApprovalCallsPerAgent: 100,
			MaxPendingApprovalCallsTotal:    4,
		}, nil)

		router := gin.New()
		router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

		submitTo := func(agentID string) int {
			req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/"+agentID+".work", strings.NewReader(`{"input":{}}`))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			return rec.Code
		}

		require.Equal(t, http.StatusAccepted, submitTo("global-a"))
		require.Equal(t, http.StatusAccepted, submitTo("global-a"))

		var accepted, rejected atomic.Int32
		start := make(chan struct{})
		var wg sync.WaitGroup
		for i := 0; i < 12; i++ {
			wg.Add(1)
			target := "global-b"
			if i%2 == 1 {
				target = "global-c"
			}
			go func(agentID string) {
				defer wg.Done()
				<-start
				code := submitTo(agentID)
				if code == http.StatusAccepted {
					accepted.Add(1)
				} else if code == http.StatusServiceUnavailable {
					rejected.Add(1)
				}
			}(target)
		}
		close(start)
		wg.Wait()

		require.Equal(t, int32(2), accepted.Load())
		require.Equal(t, int32(10), rejected.Load())
		total, err := store.CountTotalActivePendingApprovalCalls(ctx)
		require.NoError(t, err)
		require.Equal(t, 4, total)
	})
}

type failingHoldStore struct {
	*storage.LocalStorage
}

func (s *failingHoldStore) CreateExecutionWithPendingApprovalCall(_ context.Context, _ *types.Execution, _ *types.PendingApprovalCall, _, _ int) error {
	return errors.New("simulated hold write failure")
}

// nonHoldExecutionStore embeds only ExecutionStore (hiding storage.PendingApprovalCallStore).
type nonHoldExecutionStore struct {
	ExecutionStore
}

// M2: Hold write failure leaves zero orphaned waiting executions; stores without
// PendingApprovalCallStore fall back to immediate HTTP 503.
func TestM2_HoldWriteFailureAndNonHoldStoreFallback(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	t.Run("hold insert failure leaves zero waiting executions", func(t *testing.T) {
		baseStore, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())
		registerPendingAgent(t, baseStore, ctx, "m2-agent", "http://127.0.0.1:19996", []string{"payments"})
		usePendingApprovalEnv(t, config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}, nil)

		store := &failingHoldStore{LocalStorage: baseStore}
		router := gin.New()
		router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/m2-agent.work", strings.NewReader(`{"input":{}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.GreaterOrEqual(t, rec.Code, http.StatusBadRequest)

		execs, err := baseStore.QueryExecutionRecords(ctx, types.ExecutionFilter{})
		require.NoError(t, err)
		require.Empty(t, execs, "failed hold write must leave zero orphaned waiting executions")
		cnt, err := baseStore.CountTotalActivePendingApprovalCalls(ctx)
		require.NoError(t, err)
		require.Equal(t, 0, cnt)
	})

	t.Run("store without PendingApprovalCallStore returns immediate 503", func(t *testing.T) {
		baseStore, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())
		registerPendingAgent(t, baseStore, ctx, "nohold-agent", "http://127.0.0.1:19997", []string{"payments"})
		usePendingApprovalEnv(t, config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}, nil)

		noHold := &nonHoldExecutionStore{ExecutionStore: baseStore}
		router := gin.New()
		router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(noHold, payloads, nil, 5*time.Second, ""))

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/nohold-agent.work", strings.NewReader(`{"input":{}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusServiceUnavailable, rec.Code, "body=%s", rec.Body.String())
		require.Contains(t, rec.Body.String(), "agent_pending_approval")

		execs, err := baseStore.QueryExecutionRecords(ctx, types.ExecutionFilter{})
		require.NoError(t, err)
		require.Empty(t, execs)
	})
}

type triggerRaceStore struct {
	*storage.LocalStorage
	failFirstUpdate atomic.Bool
	cancelBeforeRun atomic.Bool
	onUpdateCalls   atomic.Int32
}

func (s *triggerRaceStore) UpdateExecutionRecord(ctx context.Context, executionID string, updater func(*types.Execution) (*types.Execution, error)) (*types.Execution, error) {
	n := s.onUpdateCalls.Add(1)
	if s.failFirstUpdate.Load() && n == 1 {
		return nil, errors.New("simulated waiting->running update failure")
	}
	if s.cancelBeforeRun.Load() && n == 1 {
		// Simulate a concurrent cancel landing right before waiting->running.
		_, _ = s.LocalStorage.UpdateExecutionRecord(ctx, executionID, func(cur *types.Execution) (*types.Execution, error) {
			cur.Status = types.ExecutionStatusCancelled
			return cur, nil
		})
	}
	return s.LocalStorage.UpdateExecutionRecord(ctx, executionID, updater)
}

// M3: Held trigger release errors fail the execution + inbound event, and a
// concurrent cancel wins cleanly over waiting -> running dispatch.
func TestM3_HeldTrigger_ReleaseErrorAndCancelRace(t *testing.T) {
	t.Run("release error fails execution and inbound event instead of leaving execution waiting", func(t *testing.T) {
		baseStore, ctx := setupApprovalHoldSQLiteStore(t)
		agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		defer agentServer.Close()

		registerPendingAgent(t, baseStore, ctx, "trig-err-agent", agentServer.URL, []string{"payments"})
		trig := &types.Trigger{ID: "trig-err", SourceName: "webhook", TargetNodeID: "trig-err-agent", TargetReasoner: "work", Enabled: true}
		require.NoError(t, baseStore.CreateTrigger(ctx, trig))
		ev := &types.InboundEvent{
			ID: "ev-err", TriggerID: trig.ID, SourceName: "webhook", EventType: "test",
			RawPayload: json.RawMessage(`{}`), NormalizedPayload: json.RawMessage(`{}`),
			Status: types.InboundEventStatusReceived, ReceivedAt: time.Now().UTC(),
		}
		require.NoError(t, baseStore.InsertInboundEvent(ctx, ev))

		raceStore := &triggerRaceStore{LocalStorage: baseStore}
		authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
		dispatcher := services.NewTriggerDispatcher(raceStore, nil).WithAuthorizationConfig(authCfg)
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
			Store:             raceStore,
			TriggerDispatcher: dispatcher,
			AuthConfig:        authCfg,
		})
		usePendingApprovalEnv(t, authCfg, mgr)

		dispatcher.DispatchEvent(ctx, trig, ev)
		calls, err := baseStore.ListPendingApprovalCalls(ctx, "trig-err-agent", nil, 10)
		require.NoError(t, err)
		require.Len(t, calls, 1)
		execID := calls[0].ExecutionID

		tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, baseStore)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "trig-err-agent", []string{"payments"}, "admin"))

		raceStore.failFirstUpdate.Store(true)
		mgr.SettleAgent(ctx, "trig-err-agent")

		execRec, err := baseStore.GetExecutionRecord(ctx, execID)
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusFailed, execRec.Status, "release error must fail the execution too")

		storedEv, err := baseStore.GetInboundEvent(ctx, ev.ID)
		require.NoError(t, err)
		require.Equal(t, types.InboundEventStatusFailed, storedEv.Status)

		holdRow, err := baseStore.GetPendingApprovalCall(ctx, execID)
		require.NoError(t, err)
		require.Equal(t, types.PendingApprovalCallStateFailed, holdRow.State)
	})

	t.Run("cancel wins race over waiting->running transition and agent is never called", func(t *testing.T) {
		baseStore, ctx := setupApprovalHoldSQLiteStore(t)
		var agentHits atomic.Int32
		agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			agentHits.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		defer agentServer.Close()

		registerPendingAgent(t, baseStore, ctx, "trig-cancel-agent", agentServer.URL, []string{"payments"})
		trig := &types.Trigger{ID: "trig-cancel", SourceName: "webhook", TargetNodeID: "trig-cancel-agent", TargetReasoner: "work", Enabled: true}
		require.NoError(t, baseStore.CreateTrigger(ctx, trig))
		ev := &types.InboundEvent{
			ID: "ev-cancel", TriggerID: trig.ID, SourceName: "webhook", EventType: "test",
			RawPayload: json.RawMessage(`{}`), NormalizedPayload: json.RawMessage(`{}`),
			Status: types.InboundEventStatusReceived, ReceivedAt: time.Now().UTC(),
		}
		require.NoError(t, baseStore.InsertInboundEvent(ctx, ev))

		raceStore := &triggerRaceStore{LocalStorage: baseStore}
		authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
		dispatcher := services.NewTriggerDispatcher(raceStore, nil).WithAuthorizationConfig(authCfg)
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
			Store:             raceStore,
			TriggerDispatcher: dispatcher,
			AuthConfig:        authCfg,
		})
		usePendingApprovalEnv(t, authCfg, mgr)

		dispatcher.DispatchEvent(ctx, trig, ev)
		calls, err := baseStore.ListPendingApprovalCalls(ctx, "trig-cancel-agent", nil, 10)
		require.NoError(t, err)
		require.Len(t, calls, 1)
		execID := calls[0].ExecutionID

		tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, baseStore)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "trig-cancel-agent", []string{"payments"}, "admin"))

		raceStore.cancelBeforeRun.Store(true)
		mgr.SettleAgent(ctx, "trig-cancel-agent")

		require.Equal(t, int32(0), agentHits.Load(), "cancelled trigger must never dispatch to agent")
		execRec, err := baseStore.GetExecutionRecord(ctx, execID)
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusCancelled, execRec.Status)

		holdRow, err := baseStore.GetPendingApprovalCall(ctx, execID)
		require.NoError(t, err)
		require.Equal(t, types.PendingApprovalCallStateCancelled, holdRow.State)
	})
}

// M4: One slow agent must not block Recover, SweepExpired, or settlement for other agents.
func TestM4_SlowAgentDoesNotBlockRecoverOrOtherAgents(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	store, ctx := setupApprovalHoldSQLiteStore(t)
	payloads := services.NewFilePayloadStore(t.TempDir())

	slowStarted := make(chan struct{})
	releaseSlow := make(chan struct{})
	slowServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-slowStarted:
		default:
			close(slowStarted)
		}
		<-releaseSlow
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"slow":true}`))
	}))
	defer func() {
		select {
		case <-releaseSlow:
		default:
			close(releaseSlow)
		}
		slowServer.Close()
	}()

	fastServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"fast":true}`))
	}))
	defer fastServer.Close()

	registerPendingAgent(t, store, ctx, "agent-a-slow", slowServer.URL, []string{"payments"})
	registerPendingAgent(t, store, ctx, "agent-b-expire", fastServer.URL, []string{"payments"})
	registerPendingAgent(t, store, ctx, "agent-c-fast", fastServer.URL, []string{"payments"})

	trigSlow := &types.Trigger{ID: "trig-slow", SourceName: "webhook", TargetNodeID: "agent-a-slow", TargetReasoner: "work", Enabled: true}
	require.NoError(t, store.CreateTrigger(ctx, trigSlow))
	evSlow := &types.InboundEvent{
		ID: "ev-slow", TriggerID: trigSlow.ID, SourceName: "webhook", EventType: "slow",
		RawPayload: json.RawMessage(`{}`), NormalizedPayload: json.RawMessage(`{}`),
		Status: types.InboundEventStatusReceived, ReceivedAt: time.Now().UTC(),
	}
	require.NoError(t, store.InsertInboundEvent(ctx, evSlow))

	authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
	dispatcher := services.NewTriggerDispatcher(store, nil).WithAuthorizationConfig(authCfg)
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:             store,
		Payloads:          payloads,
		TriggerDispatcher: dispatcher,
		AgentCallTimeout:  5 * time.Second,
		AuthConfig:        authCfg,
	})
	usePendingApprovalEnv(t, authCfg, mgr)

	// Hold slow trigger on agent-a-slow.
	dispatcher.DispatchEvent(ctx, trigSlow, evSlow)

	// Hold an expired call on agent-b-expire and a normal call on agent-c-fast.
	router := gin.New()
	router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

	SetPendingApprovalConfig(config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 20 * time.Millisecond})
	reqB := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/agent-b-expire.work", strings.NewReader(`{"input":{}}`))
	reqB.Header.Set("Content-Type", "application/json")
	recB := httptest.NewRecorder()
	router.ServeHTTP(recB, reqB)
	require.Equal(t, http.StatusAccepted, recB.Code)
	var respB AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(recB.Body.Bytes(), &respB))

	SetPendingApprovalConfig(authCfg)
	reqC := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/agent-c-fast.work", strings.NewReader(`{"input":{}}`))
	reqC.Header.Set("Content-Type", "application/json")
	recC := httptest.NewRecorder()
	router.ServeHTTP(recC, reqC)
	require.Equal(t, http.StatusAccepted, recC.Code)
	var respC AsyncExecuteResponse
	require.NoError(t, json.Unmarshal(recC.Body.Bytes(), &respC))

	time.Sleep(40 * time.Millisecond)

	// Approve agent-a-slow and agent-c-fast; leave agent-b-expire pending so it expires.
	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "agent-a-slow", []string{"payments"}, "admin"))
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "agent-c-fast", []string{"payments"}, "admin"))

	// Recover must return promptly without blocking on agent-a-slow.
	recoverStart := time.Now()
	mgr.Recover(ctx)
	require.Less(t, time.Since(recoverStart), 500*time.Millisecond, "Recover must not block startup on a slow agent")

	// Wait until slow trigger is actively blocked inside HTTP dispatch.
	select {
	case <-slowStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("slow trigger never started")
	}

	// While agent-a-slow is still blocked, agent-b-expire timed out and agent-c-fast succeeded.
	execB, err := store.GetExecutionRecord(ctx, respB.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusTimeout, execB.Status)

	require.Eventually(t, func() bool {
		execC, _ := store.GetExecutionRecord(ctx, respC.ExecutionID)
		return execC != nil && execC.Status == types.ExecutionStatusSucceeded
	}, 3*time.Second, 20*time.Millisecond)

	close(releaseSlow)
	mgr.Stop()
}

type failingUpdateOnceStore struct {
	*storage.LocalStorage
	updateAttempts atomic.Int32
	failUntil      int32
}

func (s *failingUpdateOnceStore) UpdateExecutionRecord(ctx context.Context, executionID string, updater func(*types.Execution) (*types.Execution, error)) (*types.Execution, error) {
	n := s.updateAttempts.Add(1)
	if n <= s.failUntil {
		return nil, errors.New("transient update error")
	}
	return s.LocalStorage.UpdateExecutionRecord(ctx, executionID, updater)
}

// M5: terminateHeldExecution guards on waiting status (never overwrites queued/running),
// and drain backs off instead of spinning after a failed update.
func TestM5_GuardOnWaitingAndBackoffOnFailedUpdate(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	t.Run("terminateHeldExecution does not overwrite running execution", func(t *testing.T) {
		store, ctx := setupApprovalHoldSQLiteStore(t)
		now := time.Now().UTC()
		reason := types.ExecutionReasonWaitingForAgentApproval
		require.NoError(t, store.CreateExecutionWithPendingApprovalCall(ctx, &types.Execution{
			ExecutionID:  "exec-already-running",
			RunID:        "run-m5",
			AgentNodeID:  "agent-m5",
			NodeID:       "agent-m5",
			ReasonerID:   "work",
			Status:       types.ExecutionStatusWaiting,
			StatusReason: &reason,
			StartedAt:    now,
		}, &types.PendingApprovalCall{
			ExecutionID: "exec-already-running",
			AgentNodeID: "agent-m5",
			Kind:        types.PendingApprovalCallKindExecute,
			HeldAt:      now.Add(-time.Minute),
			ExpiresAt:   now.Add(-time.Second),
		}, 10, 100))

		// Simulate another replica moving the execution to running.
		_, err := store.UpdateExecutionRecord(ctx, "exec-already-running", func(cur *types.Execution) (*types.Execution, error) {
			cur.Status = types.ExecutionStatusRunning
			cur.StatusReason = nil
			return cur, nil
		})
		require.NoError(t, err)

		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{Store: store, InstanceID: "rep-2"})
		claimed, err := store.ClaimPendingApprovalCall(ctx, "exec-already-running", "rep-2", now.Add(time.Minute))
		require.NoError(t, err)
		require.True(t, claimed)

		call, err := store.GetPendingApprovalCall(ctx, "exec-already-running")
		require.NoError(t, err)
		exec, err := store.GetExecutionRecord(ctx, "exec-already-running")
		require.NoError(t, err)

		mgr.terminateHeldExecution(ctx, store, call, exec, types.ExecutionStatusTimeout, types.ExecutionReasonAgentApprovalTimeout, "timed out", types.PendingApprovalCallStateTimedOut, true)

		after, err := store.GetExecutionRecord(ctx, "exec-already-running")
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusRunning, after.Status, "terminateHeldExecution must not overwrite non-waiting execution")
		holdAfter, err := store.GetPendingApprovalCall(ctx, "exec-already-running")
		require.NoError(t, err)
		require.Equal(t, types.PendingApprovalCallStateDispatched, holdAfter.State)
	})

	t.Run("drain stops and backs off instead of tight-looping after failed waiting->queued update", func(t *testing.T) {
		baseStore, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())
		agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		}))
		defer agentServer.Close()

		registerPendingAgent(t, baseStore, ctx, "backoff-agent", agentServer.URL, []string{"payments"})
		flakyStore := &failingUpdateOnceStore{LocalStorage: baseStore, failUntil: 1}

		authCfg := config.AuthorizationConfig{PendingApprovalPolicy: "wait", PendingApprovalWaitTimeout: 10 * time.Minute}
		mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
			Store:            flakyStore,
			Payloads:         payloads,
			AgentCallTimeout: 5 * time.Second,
			AuthConfig:       authCfg,
		})
		usePendingApprovalEnv(t, authCfg, mgr)

		router := gin.New()
		router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(baseStore, payloads, nil, 5*time.Second, ""))
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/backoff-agent.work", strings.NewReader(`{"input":{}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusAccepted, rec.Code)
		var resp AsyncExecuteResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))

		tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, baseStore)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "backoff-agent", []string{"payments"}, "admin"))

		// First SettleAgent hits the update error, backs off immediately (1 attempt, no spin loop),
		// and schedules a delayed retry that succeeds once the error clears.
		mgr.SettleAgent(ctx, "backoff-agent")
		require.Equal(t, int32(1), flakyStore.updateAttempts.Load(), "must back off after 1 failed update instead of spinning")

		require.Eventually(t, func() bool {
			cur, _ := baseStore.GetExecutionRecord(ctx, resp.ExecutionID)
			return cur != nil && cur.Status == types.ExecutionStatusSucceeded
		}, 3*time.Second, 20*time.Millisecond)
		mgr.Stop()
	})
}

// M6: No behavior change outside the hold path (never-held sync waits keep old
// responses; reject mode is byte-identical to origin/main across corners).
func TestM6_NeverHeldSyncWaitAndRejectModeCompatibility(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ResetAsyncWorkerPoolForTesting()
	t.Cleanup(ResetAsyncWorkerPoolForTesting)

	t.Run("never-held sync wait timeout and cancelled keep pre-existing responses", func(t *testing.T) {
		store, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())

		// Ready agent returning HTTP 202 (async ack), never completing on its own.
		agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"accepted":true}`))
		}))
		defer agentServer.Close()

		now := time.Now().UTC()
		require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
			ID:              "ready-sync-agent",
			BaseURL:         agentServer.URL,
			Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			RegisteredAt:    now,
			LastHeartbeat:   now,
		}))

		// 1. Sync wait timeout on never-held execution: old error format, NOT sync_wait_timeout/poll_url.
		routerShort := gin.New()
		routerShort.POST("/api/v1/execute/:target", ExecuteHandler(store, payloads, nil, 120*time.Millisecond, ""))
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/ready-sync-agent.work", strings.NewReader(`{"input":{}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		routerShort.ServeHTTP(rec, req)

		require.Equal(t, http.StatusBadRequest, rec.Code, "never-held sync wait timeout must preserve origin/main HTTP 400")
		require.NotContains(t, rec.Body.String(), "sync_wait_timeout")
		require.NotContains(t, rec.Body.String(), "poll_url")
		require.Contains(t, rec.Body.String(), "execution timeout after")

		// 2. Sync execution reaching timeout/cancelled while waiting on agent callback (never held):
		// preserves exact origin/main HTTP 200 with that status (no 504/409).
		for _, termStatus := range []types.ExecutionStatus{types.ExecutionStatusCancelled, types.ExecutionStatusTimeout} {
			runID := "run-m6-" + string(termStatus)
			routerTerm := gin.New()
			routerTerm.POST("/api/v1/execute/:target", ExecuteHandler(store, payloads, nil, 5*time.Second, ""))
			done := make(chan *httptest.ResponseRecorder, 1)
			go func() {
				r := httptest.NewRequest(http.MethodPost, "/api/v1/execute/ready-sync-agent.work", strings.NewReader(`{"input":{"s":"`+string(termStatus)+`"}}`))
				r.Header.Set("Content-Type", "application/json")
				r.Header.Set("X-Run-ID", runID)
				w := httptest.NewRecorder()
				routerTerm.ServeHTTP(w, r)
				done <- w
			}()

			var targetExecID string
			require.Eventually(t, func() bool {
				execs, _ := store.QueryExecutionRecords(ctx, types.ExecutionFilter{RunID: pointerString(runID)})
				for _, e := range execs {
					if e.Status == types.ExecutionStatusRunning {
						targetExecID = e.ExecutionID
						return true
					}
				}
				return false
			}, 2*time.Second, 15*time.Millisecond)

			_, err := store.UpdateExecutionRecord(ctx, targetExecID, func(cur *types.Execution) (*types.Execution, error) {
				cur.Status = termStatus
				return cur, nil
			})
			require.NoError(t, err)

			select {
			case recTerm := <-done:
				require.Equal(t, http.StatusOK, recTerm.Code, "never-held %s sync wait must preserve old HTTP 200", termStatus)
				require.Contains(t, recTerm.Body.String(), fmt.Sprintf(`"status":"%s"`, termStatus))
			case <-time.After(3 * time.Second):
				t.Fatalf("never-held sync call did not return after %s", termStatus)
			}
		}
	})

	t.Run("reject mode preserves legacy inactive-before-pending order, trigger dispatch, and reject header", func(t *testing.T) {
		store, ctx := setupApprovalHoldSQLiteStore(t)
		payloads := services.NewFilePayloadStore(t.TempDir())

		var triggerHits atomic.Int32
		agentServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			triggerHits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"dispatched":true}`))
		}))
		defer agentServer.Close()

		now := time.Now().UTC()
		require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
			ID:              "inactive-pending",
			BaseURL:         agentServer.URL,
			Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
			Skills:          []types.SkillDefinition{{ID: "sk"}},
			HealthStatus:    types.HealthStatusInactive,
			LifecycleStatus: types.AgentStatusPendingApproval,
			RegisteredAt:    now,
			LastHeartbeat:   now,
		}))

		rejectCfg := config.AuthorizationConfig{PendingApprovalPolicy: "reject"}
		usePendingApprovalEnv(t, rejectCfg, nil)

		// Legacy reasoner & skill in reject mode: inactive check runs BEFORE pending_approval check.
		router := gin.New()
		router.POST("/api/v1/reasoners/:reasoner_id", ExecuteReasonerHandler(store))
		router.POST("/api/v1/skills/:skill_id", ExecuteSkillHandler(store))
		router.POST("/api/v1/execute/async/:target", ExecuteAsyncHandler(store, payloads, nil, 5*time.Second, ""))

		for _, path := range []string{"/api/v1/reasoners/inactive-pending.work", "/api/v1/skills/inactive-pending.sk"} {
			req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(`{"input":{}}`))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			require.Equal(t, http.StatusServiceUnavailable, rec.Code)
			require.Contains(t, rec.Body.String(), "is not healthy (status: inactive)", "reject mode must preserve origin/main inactive-first ordering")
		}

		// Triggers in reject mode dispatch as on origin/main (do not fail with agent_pending_approval).
		registerPendingAgent(t, store, ctx, "trig-reject-agent", agentServer.URL, []string{"payments"})
		trig := &types.Trigger{ID: "trig-rej-m6", SourceName: "webhook", TargetNodeID: "trig-reject-agent", TargetReasoner: "work", Enabled: true}
		require.NoError(t, store.CreateTrigger(ctx, trig))
		ev := &types.InboundEvent{
			ID: "ev-rej-m6", TriggerID: trig.ID, SourceName: "webhook", EventType: "ping",
			RawPayload: json.RawMessage(`{}`), NormalizedPayload: json.RawMessage(`{}`),
			Status: types.InboundEventStatusReceived, ReceivedAt: time.Now().UTC(),
		}
		require.NoError(t, store.InsertInboundEvent(ctx, ev))

		dispatcher := services.NewTriggerDispatcher(store, nil).WithAuthorizationConfig(rejectCfg)
		dispatcher.DispatchEvent(ctx, trig, ev)
		require.Equal(t, int32(1), triggerHits.Load(), "reject mode must dispatch triggers as on origin/main")

		// Per-request X-AgentField-Pending-Approval: reject header through execute handler in wait mode.
		SetPendingApprovalConfig(config.AuthorizationConfig{PendingApprovalPolicy: "wait"})
		reqHdr := httptest.NewRequest(http.MethodPost, "/api/v1/execute/async/trig-reject-agent.work", strings.NewReader(`{"input":{}}`))
		reqHdr.Header.Set("Content-Type", "application/json")
		reqHdr.Header.Set(middleware.PendingApprovalHeader, "reject")
		recHdr := httptest.NewRecorder()
		router.ServeHTTP(recHdr, reqHdr)
		require.Equal(t, http.StatusServiceUnavailable, recHdr.Code)
		require.Contains(t, recHdr.Body.String(), "agent_pending_approval")
	})
}
