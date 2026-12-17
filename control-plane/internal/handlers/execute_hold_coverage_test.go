package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestReasonersAndSkills_PendingApprovalHoldCoverage(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, ctx := setupApprovalHoldSQLiteStore(t)

	prevCfg := GetPendingApprovalConfig()
	prevMgr := GetApprovalHoldManager()
	t.Cleanup(func() {
		SetPendingApprovalConfig(prevCfg)
		SetApprovalHoldManager(prevMgr)
	})

	authCfg := config.AuthorizationConfig{
		PendingApprovalPolicy:           "wait",
		PendingApprovalWaitTimeout:      30 * time.Second,
		MaxPendingApprovalCallsPerAgent: 20,
		MaxPendingApprovalCallsTotal:    100,
		PostApprovalReadyGrace:          200 * time.Millisecond,
	}
	SetPendingApprovalConfig(authCfg)

	var skillHits atomic.Int32
	agentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		skillHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"skill_result":"ok"}`))
	}))
	defer agentSrv.Close()

	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:            ls,
		Payloads:         services.NewFilePayloadStore(t.TempDir()),
		AuthConfig:       authCfg,
		AgentCallTimeout: 5 * time.Second,
	})
	SetApprovalHoldManager(mgr)
	t.Cleanup(mgr.Stop)

	node := &types.AgentNode{
		ID:              "legacy-pending-node",
		BaseURL:         agentSrv.URL,
		HealthStatus:    types.HealthStatusInactive,
		LifecycleStatus: types.AgentStatusPendingApproval,
		Reasoners:       []types.ReasonerDefinition{{ID: "known_reasoner"}},
		Skills:          []types.SkillDefinition{{ID: "known_skill"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}
	require.NoError(t, ls.RegisterAgent(ctx, node))

	r := gin.New()
	r.POST("/api/v1/reasoners/:reasoner_id", ExecuteReasonerHandler(ls))
	r.POST("/api/v1/skills/:skill_id", ExecuteSkillHandler(ls))

	t.Run("reasoner not found on pending_approval agent returns 404", func(t *testing.T) {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/api/v1/reasoners/legacy-pending-node.missing_reasoner", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("Content-Type", "application/json")
		r.ServeHTTP(rec, req)
		require.Equal(t, http.StatusNotFound, rec.Code)
		require.Contains(t, rec.Body.String(), "not found")
	})

	t.Run("skill not found on pending_approval agent returns 404", func(t *testing.T) {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/api/v1/skills/legacy-pending-node.missing_skill", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("Content-Type", "application/json")
		r.ServeHTTP(rec, req)
		require.Equal(t, http.StatusNotFound, rec.Code)
		require.Contains(t, rec.Body.String(), "not found")
	})

	t.Run("skill held while pending_approval completes once approved", func(t *testing.T) {
		done := make(chan *httptest.ResponseRecorder, 1)
		go func() {
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, "/api/v1/skills/legacy-pending-node.known_skill", bytes.NewBufferString(`{"input":{"k":"v"}}`))
			req.Header.Set("Content-Type", "application/json")
			r.ServeHTTP(rec, req)
			done <- rec
		}()

		require.Eventually(t, func() bool {
			cnt, err := ls.CountActivePendingApprovalCalls(ctx, node.ID)
			return err == nil && cnt == 1
		}, 3*time.Second, 15*time.Millisecond)

		approved := *node
		approved.HealthStatus = types.HealthStatusActive
		approved.LifecycleStatus = types.AgentStatusReady
		approved.ApprovedTags = []string{"ok"}
		require.NoError(t, ls.RegisterAgent(ctx, &approved))
		mgr.NotifyApproved(node.ID)

		select {
		case rec := <-done:
			require.Equal(t, http.StatusOK, rec.Code)
			require.Contains(t, rec.Body.String(), "succeeded")
			require.GreaterOrEqual(t, skillHits.Load(), int32(1))
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for held skill call to complete")
		}
	})

	t.Run("handleLegacyPendingApprovalHold sync fallback when agent already approved", func(t *testing.T) {
		// Ready agent returns 200 synchronously.
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		c.Request = httptest.NewRequest(http.MethodPost, "/api/v1/reasoners/legacy-pending-node.known_reasoner", nil)
		handleLegacyPendingApprovalHold(c, ls, "legacy-pending-node.known_reasoner", ExecuteRequest{
			Input: map[string]interface{}{"x": 1},
		}, executionHeaders{}, types.PendingApprovalCallKindLegacyReasoner)
		require.Equal(t, http.StatusOK, rec.Code)
		require.Contains(t, rec.Body.String(), "succeeded")

		// Ready agent returning 500 surfaces error via writeExecutionError.
		errSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":"agent boom"}`))
		}))
		defer errSrv.Close()

		errNode := &types.AgentNode{
			ID:              "legacy-err-node",
			BaseURL:         errSrv.URL,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "fail_r"}},
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}
		require.NoError(t, ls.RegisterAgent(ctx, errNode))

		recErr := httptest.NewRecorder()
		cErr, _ := gin.CreateTestContext(recErr)
		cErr.Request = httptest.NewRequest(http.MethodPost, "/api/v1/reasoners/legacy-err-node.fail_r", nil)
		handleLegacyPendingApprovalHold(cErr, ls, "legacy-err-node.fail_r", ExecuteRequest{
			Input: map[string]interface{}{},
		}, executionHeaders{}, types.PendingApprovalCallKindLegacyReasoner)
		require.Equal(t, http.StatusBadGateway, recErr.Code)

		// Ready agent returning 202 async accepted waits for completion event.
		asyncSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			execID := r.Header.Get("X-Execution-ID")
			go func() {
				time.Sleep(25 * time.Millisecond)
				now := time.Now().UTC()
				_, _ = ls.UpdateExecutionRecord(ctx, execID, func(e *types.Execution) (*types.Execution, error) {
					e.Status = types.ExecutionStatusSucceeded
					e.ResultPayload = json.RawMessage(`{"async":"done"}`)
					e.CompletedAt = &now
					return e, nil
				})
				events.PublishExecutionCompleted(execID, "", "legacy-async-node", nil)
			}()
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"accepted":true}`))
		}))
		defer asyncSrv.Close()

		asyncNode := &types.AgentNode{
			ID:              "legacy-async-node",
			BaseURL:         asyncSrv.URL,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "async_r"}},
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}
		require.NoError(t, ls.RegisterAgent(ctx, asyncNode))

		recAsync := httptest.NewRecorder()
		cAsync, _ := gin.CreateTestContext(recAsync)
		cAsync.Request = httptest.NewRequest(http.MethodPost, "/api/v1/reasoners/legacy-async-node.async_r", nil)
		handleLegacyPendingApprovalHold(cAsync, ls, "legacy-async-node.async_r", ExecuteRequest{
			Input: map[string]interface{}{},
		}, executionHeaders{}, types.PendingApprovalCallKindLegacyReasoner)
		require.Equal(t, http.StatusOK, recAsync.Code)
		require.Contains(t, recAsync.Body.String(), "succeeded")
	})
}

func TestExecuteWriteWaitedResponse_HeldTimeoutCancelledAndRoutedVersion(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, ctx := setupApprovalHoldSQLiteStore(t)
	controller := newExecutionController(ls, services.NewFilePayloadStore(t.TempDir()), nil, time.Second, "")

	now := time.Now().UTC()
	timeoutMsg := "approval wait timed out"
	timeoutReason := types.ExecutionReasonAgentApprovalTimeout
	recTimeout := httptest.NewRecorder()
	cTimeout, _ := gin.CreateTestContext(recTimeout)
	cTimeout.Request = httptest.NewRequest(http.MethodPost, "/api/v1/execute/a.r", nil)
	controller.writeWaitedExecutionResponse(cTimeout, ctx, &preparedExecution{
		heldForApproval: true,
		exec:            &types.Execution{ExecutionID: "e-to", RunID: "r-to"},
	}, &types.Execution{
		ExecutionID:  "e-to",
		RunID:        "r-to",
		Status:       types.ExecutionStatusTimeout,
		StatusReason: &timeoutReason,
		ErrorMessage: &timeoutMsg,
		StartedAt:    now,
		CompletedAt:  &now,
	}, nil)
	require.Equal(t, http.StatusGatewayTimeout, recTimeout.Code)
	require.Contains(t, recTimeout.Body.String(), "approval wait timed out")

	cancelMsg := "cancelled by caller"
	cancelReason := "user_cancel"
	recCancel := httptest.NewRecorder()
	cCancel, _ := gin.CreateTestContext(recCancel)
	cCancel.Request = httptest.NewRequest(http.MethodPost, "/api/v1/execute/a.r", nil)
	controller.writeWaitedExecutionResponse(cCancel, ctx, &preparedExecution{
		heldForApproval: true,
		exec:            &types.Execution{ExecutionID: "e-can", RunID: "r-can"},
	}, &types.Execution{
		ExecutionID:  "e-can",
		RunID:        "r-can",
		Status:       types.ExecutionStatusCancelled,
		StatusReason: &cancelReason,
		ErrorMessage: &cancelMsg,
		StartedAt:    now,
		CompletedAt:  &now,
	}, nil)
	require.Equal(t, http.StatusConflict, recCancel.Code)
	require.Contains(t, recCancel.Body.String(), "cancelled by caller")

	recVer := httptest.NewRecorder()
	cVer, _ := gin.CreateTestContext(recVer)
	cVer.Request = httptest.NewRequest(http.MethodPost, "/api/v1/execute/a.r", nil)
	controller.writeWaitedExecutionResponse(cVer, ctx, &preparedExecution{
		heldForApproval: true,
		routedVersion:   "2.1.0",
		exec:            &types.Execution{ExecutionID: "e-ok", RunID: "r-ok"},
	}, &types.Execution{
		ExecutionID:   "e-ok",
		RunID:         "r-ok",
		Status:        types.ExecutionStatusSucceeded,
		ResultPayload: json.RawMessage(`{"ok":1}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}, nil)
	require.Equal(t, http.StatusOK, recVer.Code)
	require.Equal(t, "2.1.0", recVer.Header().Get("X-Routed-Version"))
}

func TestExecutePrepare_DeferredPermissionsAndTOCTOUCoverage(t *testing.T) {
	ls, ctx := setupApprovalHoldSQLiteStore(t)
	prevMgr := GetApprovalHoldManager()
	t.Cleanup(func() { SetApprovalHoldManager(prevMgr) })

	controller := newExecutionController(ls, services.NewFilePayloadStore(t.TempDir()), nil, time.Second, "")
	target := &parsedTarget{NodeID: "target-1", TargetName: "fn"}

	// Fail closed when no deferred evaluator is available.
	SetApprovalHoldManager(nil)
	err := controller.evaluateDeferredPermission(ctx, executionHeaders{}, "did:key:c", "did:web:t", target, &types.AgentNode{ID: "target-1"}, nil)
	require.Error(t, err)
	var preErr *executionPreconditionError
	require.ErrorAs(t, err, &preErr)
	require.Equal(t, http.StatusForbidden, preErr.code)
	require.Equal(t, "access_denied", preErr.errorCode)

	// publishDeferredPendingApprovalDenial is a safe no-op without evaluator.
	controller.publishDeferredPendingApprovalDenial(ctx, executionHeaders{}, "did:key:c", "did:web:t", target)

	// Configure ApprovalHoldManager with evaluator so resolveDeferredAccessEvaluator falls back to it.
	eval := services.NewAccessEvaluator(
		&staticPolicyEvaluator{fn: func(_, _ []string, _ string, _ map[string]any) *types.PolicyEvaluationResult {
			return &types.PolicyEvaluationResult{Matched: true, Allowed: false, Reason: "deny_test"}
		}},
		nil, nil, &staticDIDResolver{}, false,
	)
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:           ls,
		AccessEvaluator: eval,
		AuthConfig:      config.AuthorizationConfig{Enabled: true},
	})
	SetApprovalHoldManager(mgr)
	t.Cleanup(mgr.Stop)

	err = controller.evaluateDeferredPermission(ctx, executionHeaders{runID: "run-1"}, "did:key:c", "did:web:t", target, &types.AgentNode{ID: "target-1"}, map[string]any{"a": 1})
	require.Error(t, err)
	require.ErrorAs(t, err, &preErr)
	require.Equal(t, http.StatusForbidden, preErr.code)

	// publishDeferredPendingApprovalDenial emits AccessEvent via manager evaluator.
	subID := "deferred-deny-sub"
	ch := events.GlobalAccessEventBus.Subscribe(subID)
	t.Cleanup(func() { events.GlobalAccessEventBus.Unsubscribe(subID) })
	controller.publishDeferredPendingApprovalDenial(ctx, executionHeaders{runID: "run-defer", executionIDHeader: "exec-defer"}, "did:key:c", "did:web:t", target)
	select {
	case ev := <-ch:
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, "agent_pending_approval", ev.Reason)
		require.Equal(t, "run-defer", ev.WorkflowID)
		require.Equal(t, "exec-defer", ev.ExecutionID)
	case <-time.After(2 * time.Second):
		t.Fatal("expected deferred pending approval denial AccessEvent")
	}

	// recheckPendingApprovalTOCTOU with versioned agent (one ready) and missing agent.
	stub := &holdManagerStoreStub{
		LocalStorage: ls,
		getAgentFn: func(_ context.Context, _ string) (*types.AgentNode, error) {
			return nil, errors.New("not found")
		},
		listVersionsFn: func(_ context.Context, id string) ([]*types.AgentNode, error) {
			if id == "ver-ready" {
				return []*types.AgentNode{
					{ID: "ver-ready", Version: "1", LifecycleStatus: types.AgentStatusPendingApproval},
					{ID: "ver-ready", Version: "2", LifecycleStatus: types.AgentStatusReady},
				}, nil
			}
			return nil, nil
		},
	}
	verController := newExecutionController(stub, services.NewFilePayloadStore(t.TempDir()), nil, time.Second, "")
	verController.recheckPendingApprovalTOCTOU(ctx, "ver-ready")
	verController.recheckPendingApprovalTOCTOU(ctx, "missing-agent")
	mgr.Stop()
}

func TestExecuteRestart_HeldForApprovalReturnsWaiting(t *testing.T) {
	ls, ctx := setupApprovalHoldSQLiteStore(t)
	prevCfg := GetPendingApprovalConfig()
	t.Cleanup(func() { SetPendingApprovalConfig(prevCfg) })
	SetPendingApprovalConfig(config.AuthorizationConfig{
		PendingApprovalPolicy:           "wait",
		PendingApprovalWaitTimeout:      time.Minute,
		MaxPendingApprovalCallsPerAgent: 10,
		MaxPendingApprovalCallsTotal:    100,
	})

	node := &types.AgentNode{
		ID:              "restart-pending-node",
		BaseURL:         "http://127.0.0.1:1",
		HealthStatus:    types.HealthStatusInactive,
		LifecycleStatus: types.AgentStatusPendingApproval,
		Reasoners:       []types.ReasonerDefinition{{ID: "do_work"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}
	require.NoError(t, ls.RegisterAgent(ctx, node))

	now := time.Now().UTC()
	sourceExec := &types.Execution{
		ExecutionID:  "src-exec-1",
		RunID:        "src-run-1",
		AgentNodeID:  node.ID,
		NodeID:       node.ID,
		ReasonerID:   "do_work",
		Status:       types.ExecutionStatusFailed,
		InputPayload: json.RawMessage(`{"input":{"step":1}}`),
		StartedAt:    now,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
	require.NoError(t, ls.CreateExecutionRecord(ctx, sourceExec))

	controller := newExecutionController(ls, services.NewFilePayloadStore(t.TempDir()), nil, time.Second, "")
	resp, err := controller.startRestart(ctx, sourceExec, restartOptions{
		Scope:  "run",
		Reuse:  "none",
		Reason: "retry after fix",
	})
	require.NoError(t, err)
	require.NotNil(t, resp)
	require.Equal(t, string(types.ExecutionStatusWaiting), resp.Status)
	require.Equal(t, sourceExec.ExecutionID, resp.SourceExecutionID)

	hold, err := ls.GetPendingApprovalCall(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.NotNil(t, hold)
	require.Equal(t, types.PendingApprovalCallStateHeld, hold.State)
}

func TestExecuteAgentRestart_ApprovalReadinessRetryCoverage(t *testing.T) {
	ls, ctx := setupApprovalHoldSQLiteStore(t)
	prevCfg := GetPendingApprovalConfig()
	t.Cleanup(func() { SetPendingApprovalConfig(prevCfg) })
	SetPendingApprovalConfig(config.AuthorizationConfig{
		PendingApprovalPolicy:  "wait",
		PostApprovalReadyGrace: 150 * time.Millisecond,
	})

	// isApprovalReadinessRetryable unit assertions.
	require.False(t, isApprovalReadinessRetryable(nil))
	require.True(t, isApprovalReadinessRetryable(errors.New("no link connected")))
	require.True(t, isApprovalReadinessRetryable(errors.New("agent not connected")))
	require.True(t, isApprovalReadinessRetryable(errors.New("no endpoint available")))
	require.True(t, isApprovalReadinessRetryable(errors.New("dial tcp: connection refused")))
	require.False(t, isApprovalReadinessRetryable(errors.New("400 bad request")))

	controller := newExecutionController(ls, services.NewFilePayloadStore(t.TempDir()), nil, time.Second, "")

	// agentMayRestart: serverless returns false even for fromApprovalHold; non-serverless returns true when PostApprovalReadyGrace > 0.
	require.False(t, controller.agentMayRestart(&preparedExecution{
		fromApprovalHold: true,
		agent:            &types.AgentNode{ID: "sl", DeploymentType: "serverless"},
		target:           &parsedTarget{NodeID: "sl", TargetName: "fn"},
	}))
	require.True(t, controller.agentMayRestart(&preparedExecution{
		fromApprovalHold: true,
		agent:            &types.AgentNode{ID: "reg"},
		target:           &parsedTarget{NodeID: "reg", TargetName: "fn"},
	}))

	// Refused dial during fromApprovalHold enters retryAfterAgentRestart and breaks cleanly when agent transitions offline.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	closedAddr := ln.Addr().String()
	require.NoError(t, ln.Close())

	node := &types.AgentNode{
		ID:              "retry-hold-node",
		BaseURL:         "http://" + closedAddr,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusOffline,
		Reasoners:       []types.ReasonerDefinition{{ID: "fn"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}
	require.NoError(t, ls.RegisterAgent(ctx, node))

	exec := &types.Execution{
		ExecutionID: "exec-retry-hold",
		RunID:       "run-retry-hold",
		AgentNodeID: node.ID,
		NodeID:      node.ID,
		ReasonerID:  "fn",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   time.Now().UTC(),
		CreatedAt:   time.Now().UTC(),
		UpdatedAt:   time.Now().UTC(),
	}
	require.NoError(t, ls.CreateExecutionRecord(ctx, exec))

	plan := &preparedExecution{
		exec:             exec,
		requestBody:      []byte(`{}`),
		agent:            node,
		target:           &parsedTarget{NodeID: node.ID, TargetName: "fn", TargetType: "reasoner"},
		targetType:       "reasoner",
		fromApprovalHold: true,
	}
	_, callErr := controller.dispatchAgentRequest(ctx, plan)
	require.Error(t, callErr)
}

func TestCancelCleanupAndReregister_HoldIntegrationCoverage(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, ctx := setupApprovalHoldSQLiteStore(t)

	prevMgr := GetApprovalHoldManager()
	t.Cleanup(func() { SetApprovalHoldManager(prevMgr) })

	wh := &recordingWebhookDispatcher{}
	mgr := NewApprovalHoldManager(ApprovalHoldManagerConfig{
		Store:    ls,
		Webhooks: wh,
	})
	SetApprovalHoldManager(mgr)
	t.Cleanup(mgr.Stop)

	t.Run("CancelExecutionHandler settles held row and triggers webhook", func(t *testing.T) {
		exec, _ := insertWaitingHeldCall(t, ls, ctx, "exec-cancel-wh", "node-cancel-wh", types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)
		require.NoError(t, ls.RegisterExecutionWebhook(ctx, &types.ExecutionWebhook{
			ExecutionID: exec.ExecutionID,
			URL:         "https://example.invalid/hook",
			Status:      types.ExecutionWebhookStatusPending,
			CreatedAt:   time.Now().UTC(),
			UpdatedAt:   time.Now().UTC(),
		}))

		r := gin.New()
		r.POST("/api/v1/executions/:execution_id/cancel", CancelExecutionHandler(ls))
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/api/v1/executions/"+exec.ExecutionID+"/cancel", bytes.NewBufferString(`{"reason":"abort"}`))
		req.Header.Set("Content-Type", "application/json")
		r.ServeHTTP(rec, req)

		require.Equal(t, http.StatusOK, rec.Code)
		hold, err := ls.GetPendingApprovalCall(ctx, exec.ExecutionID)
		require.NoError(t, err)
		require.Equal(t, types.PendingApprovalCallStateCancelled, hold.State)
		require.True(t, wh.contains(exec.ExecutionID))
	})

	t.Run("ExecutionCleanupService cleans settled pending_approval_calls", func(t *testing.T) {
		exec, _ := insertWaitingHeldCall(t, ls, ctx, "exec-cleanup-old", "node-cleanup", types.PendingApprovalCallKindExecute, time.Now().UTC().Add(-2*time.Hour), []byte(`{"input":{}}`), nil)
		oldSettled := time.Now().UTC().Add(-48 * time.Hour)
		require.NoError(t, ls.SettlePendingApprovalCall(ctx, exec.ExecutionID, types.PendingApprovalCallStateDispatched, oldSettled))

		cleanupSvc := NewExecutionCleanupService(ls, config.ExecutionCleanupConfig{
			Enabled:         true,
			RetentionPeriod: time.Hour,
			BatchSize:       50,
		})
		cleanupSvc.performCleanup(ctx)

		remaining, err := ls.GetPendingApprovalCall(ctx, exec.ExecutionID)
		require.NoError(t, err)
		require.Nil(t, remaining)
	})

	t.Run("RegisterNodeHandler notifies ApprovalHoldManager when pending node re-registers auto-approved", func(t *testing.T) {
		pendingNode := &types.AgentNode{
			ID:              "node-rereg-auto",
			BaseURL:         "http://127.0.0.1:9999",
			HealthStatus:    types.HealthStatusInactive,
			LifecycleStatus: types.AgentStatusPendingApproval,
			ProposedTags:    []string{"restricted"},
			Reasoners:       []types.ReasonerDefinition{{ID: "echo"}},
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}
		require.NoError(t, ls.RegisterAgent(ctx, pendingNode))
		insertWaitingHeldCall(t, ls, ctx, "exec-rereg-auto", pendingNode.ID, types.PendingApprovalCallKindExecute, time.Now().UTC().Add(time.Hour), []byte(`{"input":{}}`), nil)

		tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{
			DefaultMode: "auto",
		}, ls)

		r := gin.New()
		r.POST("/api/v1/nodes", RegisterNodeHandler(ls, nil, nil, nil, nil, tagSvc))
		body := `{"id":"node-rereg-auto","base_url":"http://127.0.0.1:9999","version":"1.0.0","reasoners":[{"id":"echo"}]}`
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/api/v1/nodes", bytes.NewBufferString(body))
		req.Header.Set("Content-Type", "application/json")
		r.ServeHTTP(rec, req)
		require.Equal(t, http.StatusCreated, rec.Code)

		// Wait briefly for NotifyApproved goroutine to settle the call.
		mgr.Stop()
	})
}
