package handlers

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/server/middleware"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func setupHandlerReceiptEnv(t *testing.T) (*storage.LocalStorage, *services.DIDService, *services.VCService, *services.ExecutionReceiptIssuer) {
	t.Helper()
	ctx := context.Background()
	tempDir := t.TempDir()

	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tempDir, "handler-receipts.db"),
			KVStorePath:  filepath.Join(tempDir, "handler-receipts.bolt"),
		},
	}))

	ksDir := filepath.Join(tempDir, "keys")
	ks, err := services.NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
	require.NoError(t, err)

	didCfg := &config.DIDConfig{
		Enabled:  true,
		Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"},
		VCRequirements: config.VCRequirements{
			RequireVCForExecution: true,
			PersistExecutionVC:    true,
			HashSensitiveData:     true,
		},
	}
	reg := services.NewDIDRegistryWithStorage(ls)
	require.NoError(t, reg.Initialize())
	didSvc := services.NewDIDService(didCfg, ks, reg)
	require.NoError(t, didSvc.Initialize("handler-receipt-server"))

	vcSvc := services.NewVCService(didCfg, didSvc, ls)
	require.NoError(t, vcSvc.Initialize())

	issuer := services.NewExecutionReceiptIssuer(vcSvc, ls, services.ExecutionReceiptIssuerConfig{
		Workers:        2,
		MaxAttempts:    3,
		RetryBaseDelay: 20 * time.Millisecond,
	})
	issuer.Start(ctx)

	t.Cleanup(func() {
		issuer.Stop()
		_ = ls.Close(context.Background())
		agenturl.Configure(false, nil)
	})

	return ls, didSvc, vcSvc, issuer
}

func waitForHandlerVCs(t *testing.T, ls *storage.LocalStorage, execID string, want int) []*types.ExecutionVCInfo {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		vcs, err := ls.ListExecutionVCs(context.Background(), types.VCFilters{ExecutionID: &execID})
		require.NoError(t, err)
		if len(vcs) == want {
			return vcs
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %d execution VC(s) for %s; got %d", want, execID, len(vcs))
		}
		time.Sleep(15 * time.Millisecond)
	}
}

func TestExecutionReceipt_DIDHandlers_CallerDIDOverride(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, didSvc, vcSvc, _ := setupHandlerReceiptEnv(t)
	ctx := context.Background()

	regA, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: "node-a"})
	require.NoError(t, err)
	regB, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-b",
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-b",
		BaseURL:   "http://127.0.0.1:9201",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))

	now := time.Now().UTC()
	execID := "exec-handler-caller-override"
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   execID,
		RunID:         "wf-handler-override",
		AgentNodeID:   "node-b",
		ReasonerID:    "work",
		NodeID:        "node-b",
		CallerDID:     regA.IdentityPackage.AgentDID.DID,
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"in":1}`),
		ResultPayload: json.RawMessage(`{"out":2}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))

	h := NewDIDHandlers(didSvc, vcSvc)
	h.SetExecutionStore(ls)

	router := gin.New()
	router.POST("/api/v1/execution/vc", h.CreateExecutionVC)

	// Wait for the async issuer or let POST /api/v1/execution/vc race it; either way
	// the response and persisted receipt must use A's recorded caller DID, never B's.
	body, err := json.Marshal(map[string]any{
		"execution_context": map[string]any{
			"execution_id":   execID,
			"workflow_id":    "wf-handler-override",
			"session_id":     "sess-1",
			"caller_did":     regB.IdentityPackage.AgentDID.DID,
			"target_did":     regB.IdentityPackage.ReasonerDIDs["work"].DID,
			"agent_node_did": regB.IdentityPackage.AgentDID.DID,
			"timestamp":      now.Format(time.RFC3339),
		},
		"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"in":1}`)),
		"output_data": base64.StdEncoding.EncodeToString([]byte(`{"out":2}`)),
		"status":      "succeeded",
		"duration_ms": 15,
	})
	require.NoError(t, err)

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	var resp map[string]any
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
	require.Equal(t, regA.IdentityPackage.AgentDID.DID, resp["caller_did"], "handler must use execution's recorded caller_did, never body's")
	require.Equal(t, regB.IdentityPackage.ReasonerDIDs["work"].DID, resp["target_did"])

	vcs := waitForHandlerVCs(t, ls, execID, 1)
	require.Equal(t, resp["vc_id"], vcs[0].VCID)
}

func TestExecutionReceipt_Handlers_SyncCancelStatusAndCallerDID(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, didSvc, vcSvc, _ := setupHandlerReceiptEnv(t)
	ctx := context.Background()

	agenturl.Configure(false, []string{"127.0.0.1/32"})

	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer worker.Close()

	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "agent-target",
		BaseURL:         worker.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "run"}},
	}))
	regCaller, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: "agent-caller"})
	require.NoError(t, err)
	callerDID := regCaller.IdentityPackage.AgentDID.DID

	payloads := services.NewFilePayloadStore(t.TempDir())
	router := gin.New()
	router.POST("/api/v1/execute/:target", func(c *gin.Context) {
		if hdr := c.GetHeader("X-Test-Verified-Caller"); hdr != "" {
			c.Set(string(middleware.VerifiedCallerDIDKey), hdr)
		}
		c.Next()
	}, ExecuteHandler(ls, payloads, nil, 5*time.Second, ""))
	router.POST("/api/v1/executions/:execution_id/status", UpdateExecutionStatusHandler(ls, payloads, nil, 5*time.Second, ""))
	router.POST("/api/v1/executions/:execution_id/cancel", CancelExecutionHandler(ls))

	// Sync cross-agent call records verified caller DID on execution and issues 1 verified receipt.
	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/agent-target.run", strings.NewReader(`{"input":{"k":"v"}}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Test-Verified-Caller", callerDID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	var execResp ExecuteResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &execResp))
	vcs := waitForHandlerVCs(t, ls, execResp.ExecutionID, 1)
	require.Equal(t, callerDID, vcs[0].CallerDID)
	require.Equal(t, string(types.ExecutionStatusSucceeded), vcs[0].Status)

	fullVC, err := vcSvc.GetExecutionVCByExecutionID(execResp.ExecutionID)
	require.NoError(t, err)
	verified, err := vcSvc.VerifyVC(fullVC.VCDocument)
	require.NoError(t, err)
	require.True(t, verified.Valid)

	// Cancel path issues 1 receipt with status cancelled.
	now := time.Now().UTC()
	cancelExecID := "exec-handler-cancel"
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: cancelExecID,
		RunID:       "wf-handler-cancel",
		AgentNodeID: "agent-target",
		ReasonerID:  "run",
		NodeID:      "agent-target",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   now,
	}))
	cancelReq := httptest.NewRequest(http.MethodPost, "/api/v1/executions/"+cancelExecID+"/cancel", strings.NewReader(`{"reason":"stop"}`))
	cancelReq.Header.Set("Content-Type", "application/json")
	cancelRec := httptest.NewRecorder()
	router.ServeHTTP(cancelRec, cancelReq)
	require.Equal(t, http.StatusOK, cancelRec.Code)
	cancelVCs := waitForHandlerVCs(t, ls, cancelExecID, 1)
	require.Equal(t, string(types.ExecutionStatusCancelled), cancelVCs[0].Status)

	// Status callback path issues 1 receipt with status failed.
	cbExecID := "exec-handler-cb-fail"
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: cbExecID,
		RunID:       "wf-handler-cb",
		AgentNodeID: "agent-target",
		ReasonerID:  "run",
		NodeID:      "agent-target",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   now,
	}))
	cbReq := httptest.NewRequest(http.MethodPost, "/api/v1/executions/"+cbExecID+"/status", strings.NewReader(`{"status":"failed","error":"callback boom"}`))
	cbReq.Header.Set("Content-Type", "application/json")
	cbRec := httptest.NewRecorder()
	router.ServeHTTP(cbRec, cbReq)
	require.Equal(t, http.StatusOK, cbRec.Code)
	cbVCs := waitForHandlerVCs(t, ls, cbExecID, 1)
	require.Equal(t, string(types.ExecutionStatusFailed), cbVCs[0].Status)
}

func testHashJSON(raw []byte) string {
	encoded, _ := json.Marshal(raw)
	sum := sha256.Sum256(encoded)
	return base64.RawURLEncoding.EncodeToString(sum[:])
}

func TestExecutionReceipt_SDKPost_UsesControlPlaneRecordAndDefersNonTerminal(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, didSvc, vcSvc, issuer := setupHandlerReceiptEnv(t)
	ctx := context.Background()

	regA, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: "node-m3-a"})
	require.NoError(t, err)
	regB, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-m3-b",
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-m3-b",
		BaseURL:   "http://127.0.0.1:9203",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))

	h := NewDIDHandlers(didSvc, vcSvc)
	h.SetExecutionStore(ls)
	router := gin.New()
	router.POST("/api/v1/execution/vc", h.CreateExecutionVC)

	t.Run("non-terminal execution does not persist body and issuer writes real receipt at completion", func(t *testing.T) {
		now := time.Now().UTC().Truncate(time.Second)
		execID := "exec-m3-running"
		cpInput := []byte(`{"cp_input":"real"}`)
		require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:  execID,
			RunID:        "wf-m3-running",
			AgentNodeID:  "node-m3-b",
			ReasonerID:   "work",
			NodeID:       "node-m3-b",
			CallerDID:    regA.IdentityPackage.AgentDID.DID,
			Status:       types.ExecutionStatusRunning,
			InputPayload: json.RawMessage(cpInput),
			StartedAt:    now,
		}))

		// Forged SDK post while the execution is still running.
		body, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   execID,
				"workflow_id":    "wf-forged",
				"session_id":     "sess-forged",
				"caller_did":     regB.IdentityPackage.AgentDID.DID,
				"target_did":     regA.IdentityPackage.AgentDID.DID,
				"agent_node_did": regB.IdentityPackage.AgentDID.DID,
				"timestamp":      now.Add(time.Hour).Format(time.RFC3339),
			},
			"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"forged":"in"}`)),
			"output_data": base64.StdEncoding.EncodeToString([]byte(`{"forged":"out"}`)),
			"status":      "succeeded",
			"duration_ms": 999,
		})
		require.NoError(t, err)

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		// Response keeps the 13-key SDK response shape without persisting or signing a forged receipt.
		var resp map[string]any
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		for _, key := range []string{
			"vc_id", "execution_id", "workflow_id", "session_id", "issuer_did",
			"target_did", "caller_did", "vc_document", "signature",
			"input_hash", "output_hash", "status", "created_at",
		} {
			require.Contains(t, resp, key)
		}
		_, parseErr := time.Parse(time.RFC3339, resp["created_at"].(string))
		require.NoError(t, parseErr)
		require.Empty(t, resp["vc_id"], "non-terminal execution must not mint/persist a receipt from the request body")
		require.Empty(t, resp["signature"])
		require.Equal(t, string(types.ExecutionStatusRunning), resp["status"])
		require.Equal(t, regA.IdentityPackage.AgentDID.DID, resp["caller_did"])

		storedBeforeTerminal, err := ls.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &execID})
		require.NoError(t, err)
		require.Empty(t, storedBeforeTerminal, "non-terminal SDK post must not persist any row in execution_vcs")

		// Now the run ends in failure; the control-plane issuer persists the authoritative receipt.
		completedAt := now.Add(77 * time.Millisecond)
		dur := int64(77)
		errMsg := "real failure"
		cpOutput := []byte(`{"cp_err":"boom"}`)
		_, err = ls.UpdateExecutionRecord(ctx, execID, func(cur *types.Execution) (*types.Execution, error) {
			cur.Status = types.ExecutionStatusFailed
			cur.ResultPayload = json.RawMessage(cpOutput)
			cur.ErrorMessage = &errMsg
			cur.CompletedAt = &completedAt
			cur.DurationMS = &dur
			return cur, nil
		})
		require.NoError(t, err)

		vcs := waitForHandlerVCs(t, ls, execID, 1)
		require.Equal(t, string(types.ExecutionStatusFailed), vcs[0].Status)
		require.Equal(t, regA.IdentityPackage.AgentDID.DID, vcs[0].CallerDID)
		require.Equal(t, regB.IdentityPackage.ReasonerDIDs["work"].DID, vcs[0].TargetDID)
		require.Equal(t, testHashJSON(cpInput), vcs[0].InputHash)
		require.Equal(t, testHashJSON(cpOutput), vcs[0].OutputHash)

		fullVC, err := vcSvc.GetExecutionVCByExecutionID(execID)
		require.NoError(t, err)
		var doc types.VCDocument
		require.NoError(t, json.Unmarshal(fullVC.VCDocument, &doc))
		require.Equal(t, 77, doc.CredentialSubject.Execution.DurationMS)
		require.Equal(t, "real failure", doc.CredentialSubject.Execution.ErrorMessage)
	})

	t.Run("terminal execution row overrides status, caller, target, hashes, and timing from body", func(t *testing.T) {
		// Stop the background issuer so POST /api/v1/execution/vc is the first writer for this terminal row.
		issuer.Stop()

		t0 := time.Now().UTC().Add(-2 * time.Minute).Truncate(time.Second)
		dur := int64(123)
		errMsg := "cp failed"
		sess := "sess-cp"
		cpInput := []byte(`{"cp":"in"}`)
		cpOutput := []byte(`{"cp":"out"}`)
		execID := "exec-m3-terminal"
		require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   execID,
			RunID:         "wf-m3-terminal",
			SessionID:     &sess,
			AgentNodeID:   "node-m3-b",
			ReasonerID:    "work",
			NodeID:        "node-m3-b",
			CallerDID:     regA.IdentityPackage.AgentDID.DID,
			Status:        types.ExecutionStatusFailed,
			InputPayload:  json.RawMessage(cpInput),
			ResultPayload: json.RawMessage(cpOutput),
			ErrorMessage:  &errMsg,
			StartedAt:     t0.Add(-123 * time.Millisecond),
			CompletedAt:   &t0,
			DurationMS:    &dur,
		}))

		body, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   execID,
				"workflow_id":    "wf-forged",
				"session_id":     "sess-forged",
				"caller_did":     regB.IdentityPackage.AgentDID.DID,
				"target_did":     regB.IdentityPackage.AgentDID.DID, // wrong component DID on same agent
				"agent_node_did": regB.IdentityPackage.AgentDID.DID,
				"timestamp":      t0.Add(2 * time.Hour).Format(time.RFC3339),
			},
			"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"body":"in"}`)),
			"output_data": base64.StdEncoding.EncodeToString([]byte(`{"body":"out"}`)),
			"status":      "succeeded",
			"duration_ms": 9999,
		})
		require.NoError(t, err)

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		var resp map[string]any
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		require.NotEmpty(t, resp["vc_id"])
		require.Equal(t, string(types.ExecutionStatusFailed), resp["status"])
		require.Equal(t, "wf-m3-terminal", resp["workflow_id"])
		require.Equal(t, "sess-cp", resp["session_id"])
		require.Equal(t, regA.IdentityPackage.AgentDID.DID, resp["caller_did"])
		require.Equal(t, regB.IdentityPackage.ReasonerDIDs["work"].DID, resp["target_did"])
		require.Equal(t, testHashJSON(cpInput), resp["input_hash"])
		require.Equal(t, testHashJSON(cpOutput), resp["output_hash"])

		fullVC, err := vcSvc.GetExecutionVCByExecutionID(execID)
		require.NoError(t, err)
		var doc types.VCDocument
		require.NoError(t, json.Unmarshal(fullVC.VCDocument, &doc))
		require.Equal(t, 123, doc.CredentialSubject.Execution.DurationMS)
		require.Equal(t, "cp failed", doc.CredentialSubject.Execution.ErrorMessage)
		require.Equal(t, t0.Format(time.RFC3339), doc.CredentialSubject.Execution.Timestamp)
	})

	t.Run("local non-routed call with no execution row keeps legacy body behavior", func(t *testing.T) {
		now := time.Now().UTC().Truncate(time.Second)
		execID := "exec-m3-local-only"
		body, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   execID,
				"workflow_id":    "wf-local",
				"session_id":     "sess-local",
				"caller_did":     regB.IdentityPackage.AgentDID.DID,
				"target_did":     regB.IdentityPackage.ReasonerDIDs["work"].DID,
				"agent_node_did": regB.IdentityPackage.AgentDID.DID,
				"timestamp":      now.Format(time.RFC3339),
			},
			"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"local":"in"}`)),
			"output_data": base64.StdEncoding.EncodeToString([]byte(`{"local":"out"}`)),
			"status":      "succeeded",
			"duration_ms": 18,
		})
		require.NoError(t, err)

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		var resp map[string]any
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		require.NotEmpty(t, resp["vc_id"])
		require.Equal(t, regB.IdentityPackage.AgentDID.DID, resp["caller_did"])
		require.Equal(t, string(types.ExecutionStatusSucceeded), resp["status"])
	})

	t.Run("thin mock VCService defers non-terminal execution and derives duration from timestamps", func(t *testing.T) {
		now := time.Now().UTC().Truncate(time.Second)
		sess := "sess-mock"
		require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID: "exec-m3-mock-running",
			RunID:       "wf-m3-mock",
			SessionID:   &sess,
			AgentNodeID: "node-m3-b",
			ReasonerID:  "work",
			NodeID:      "node-m3-b",
			CallerDID:   regA.IdentityPackage.AgentDID.DID,
			Status:      types.ExecutionStatusRunning,
			StartedAt:   now,
		}))

		mockCalled := false
		mockVC := &mockThinVCService{onGenerate: func() { mockCalled = true }}
		mh := NewDIDHandlers(didSvc, mockVC)
		mh.SetExecutionStore(ls)
		mRouter := gin.New()
		mRouter.POST("/api/v1/execution/vc", mh.CreateExecutionVC)

		body, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id": "exec-m3-mock-running",
				"workflow_id":  "wf-forged",
				"caller_did":   regB.IdentityPackage.AgentDID.DID,
				"timestamp":    now.Format(time.RFC3339),
			},
			"status":      "succeeded",
			"duration_ms": 999,
		})
		require.NoError(t, err)

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		mRouter.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)
		require.False(t, mockCalled, "non-terminal execution must not invoke thin mock GenerateExecutionVC")

		var resp map[string]any
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		require.Empty(t, resp["vc_id"])
		require.Equal(t, string(types.ExecutionStatusRunning), resp["status"])
		require.Equal(t, regA.IdentityPackage.AgentDID.DID, resp["caller_did"])

		// Also cover duration derivation when DurationMS is nil on a terminal execution.
		completedAt := now.Add(250 * time.Millisecond)
		require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID: "exec-m3-derived-dur",
			RunID:       "wf-m3-dur",
			AgentNodeID: "node-m3-b",
			ReasonerID:  "work",
			NodeID:      "node-m3-b",
			Status:      types.ExecutionStatusSucceeded,
			StartedAt:   now,
			CompletedAt: &completedAt,
		}))
		durBody, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id": "exec-m3-derived-dur",
				"workflow_id":  "wf-m3-dur",
				"timestamp":    now.Format(time.RFC3339),
			},
			"status":      "failed",
			"duration_ms": 9999,
		})
		require.NoError(t, err)
		durReq := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(durBody))
		durReq.Header.Set("Content-Type", "application/json")
		durRec := httptest.NewRecorder()
		router.ServeHTTP(durRec, durReq)
		require.Equal(t, http.StatusOK, durRec.Code, durRec.Body.String())

		fullDurVC, err := vcSvc.GetExecutionVCByExecutionID("exec-m3-derived-dur")
		require.NoError(t, err)
		var durDoc types.VCDocument
		require.NoError(t, json.Unmarshal(fullDurVC.VCDocument, &durDoc))
		require.Equal(t, 250, durDoc.CredentialSubject.Execution.DurationMS)
	})
}

type mockThinVCService struct {
	onGenerate func()
}

func (m *mockThinVCService) VerifyVC(json.RawMessage) (*types.VCVerificationResponse, error) {
	return nil, nil
}
func (m *mockThinVCService) GetWorkflowVCChain(string) (*types.WorkflowVCChainResponse, error) {
	return nil, nil
}
func (m *mockThinVCService) CreateWorkflowVC(string, string, []string) (*types.WorkflowVC, error) {
	return nil, nil
}
func (m *mockThinVCService) GenerateExecutionVC(*types.ExecutionContext, []byte, []byte, string, *string, int) (*types.ExecutionVC, error) {
	if m.onGenerate != nil {
		m.onGenerate()
	}
	return nil, nil
}
func (m *mockThinVCService) QueryExecutionVCs(*types.VCFilters) ([]types.ExecutionVC, error) {
	return nil, nil
}
func (m *mockThinVCService) ListWorkflowVCs() ([]*types.WorkflowVC, error) { return nil, nil }
func (m *mockThinVCService) GetExecutionVCByExecutionID(string) (*types.ExecutionVC, error) {
	return nil, nil
}
func (m *mockThinVCService) ListAgentTagVCs() ([]*types.AgentTagVCRecord, error) { return nil, nil }

func TestExecutionReceipt_TriggerProvenance_SetsParentVCID(t *testing.T) {
	ls, didSvc, vcSvc, _ := setupHandlerReceiptEnv(t)
	ctx := context.Background()
	agenturl.Configure(false, []string{"127.0.0.1/32"})

	_, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-trig-prov",
		Reasoners:   []types.ReasonerDefinition{{ID: "handle_event"}},
	})
	require.NoError(t, err)

	// Target agent returns 200 directly without calling POST /api/v1/execution/vc,
	// so the control plane issues the execution receipt itself.
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"handled":true}`))
	}))
	defer target.Close()

	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "node-trig-prov",
		BaseURL:         target.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "handle_event"}},
	}))

	trig := &types.Trigger{
		ID:             "trg_prov_001",
		SourceName:     "stripe",
		TargetNodeID:   "node-trig-prov",
		TargetReasoner: "handle_event",
		ManagedBy:      types.ManagedByCode,
		Enabled:        true,
		Config:         json.RawMessage(`{}`),
		CreatedAt:      time.Now().UTC(),
		UpdatedAt:      time.Now().UTC(),
	}
	require.NoError(t, ls.CreateTrigger(ctx, trig))

	ev := &types.InboundEvent{
		ID:                "evt_prov_001",
		TriggerID:         trig.ID,
		SourceName:        "stripe",
		EventType:         "invoice.paid",
		RawPayload:        json.RawMessage(`{"id":"evt_prov_001"}`),
		NormalizedPayload: json.RawMessage(`{"id":"evt_prov_001"}`),
		IdempotencyKey:    "evt_prov_001",
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        time.Now().UTC(),
	}
	require.NoError(t, ls.InsertInboundEvent(ctx, ev))

	dispatcher := services.NewTriggerDispatcher(ls, vcSvc)
	dispatcher.DispatchEvent(ctx, trig, ev)

	// Find the dispatched root execution and the minted trigger_event VC.
	updatedEv, err := ls.GetInboundEvent(ctx, ev.ID)
	require.NoError(t, err)
	require.NotEmpty(t, updatedEv.VCID, "dispatcher must mint a trigger_event VC")
	require.NotEmpty(t, updatedEv.DispatchedWorkflowID)

	execs, err := ls.QueryExecutionRecords(ctx, types.ExecutionFilter{RunID: &updatedEv.DispatchedWorkflowID})
	require.NoError(t, err)
	require.Len(t, execs, 1)
	execID := execs[0].ExecutionID

	vcs := waitForHandlerVCs(t, ls, execID, 1)
	require.NotNil(t, vcs[0].ParentVCID, "control-plane issued receipt must carry parent_vc_id from trigger event VC")
	require.Equal(t, updatedEv.VCID, *vcs[0].ParentVCID)

	meta := TriggerForExecution(ctx, ls, execID)
	require.NotNil(t, meta, "TriggerForExecution must resolve trigger metadata from control-plane issued receipt")
	require.Equal(t, trig.ID, meta.TriggerID)
	require.Equal(t, "stripe", meta.SourceName)
	require.Equal(t, ev.ID, meta.EventID)
}

func TestExecutionReceipt_RestartPreservesCallerDID(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, didSvc, vcSvc, _ := setupHandlerReceiptEnv(t)
	ctx := context.Background()
	agenturl.Configure(false, []string{"127.0.0.1/32"})

	regA, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: "node-restart-caller"})
	require.NoError(t, err)
	callerDID := regA.IdentityPackage.AgentDID.DID

	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"restarted":true}`))
	}))
	defer worker.Close()

	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "node-restart-target",
		BaseURL:         worker.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
	}))

	now := time.Now().UTC()
	sourceExecID := "exec-restart-source"
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  sourceExecID,
		RunID:        "wf-restart-source",
		AgentNodeID:  "node-restart-target",
		ReasonerID:   "work",
		NodeID:       "node-restart-target",
		CallerDID:    callerDID,
		Status:       types.ExecutionStatusFailed,
		InputPayload: json.RawMessage(`{"input":{"k":"v"}}`),
		StartedAt:    now,
		CompletedAt:  &now,
	}))

	payloads := services.NewFilePayloadStore(t.TempDir())
	router := gin.New()
	router.POST("/api/v1/executions/:execution_id/restart", RestartExecutionHandler(ls, payloads, nil, 5*time.Second, ""))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/executions/"+sourceExecID+"/restart", strings.NewReader(`{"scope":"execution"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())

	var resp restartExecutionResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
	require.NotEmpty(t, resp.ExecutionID)

	restartedRec, err := ls.GetExecutionRecord(ctx, resp.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, callerDID, restartedRec.CallerDID, "restarted execution must preserve the original caller_did")

	vcs := waitForHandlerVCs(t, ls, resp.ExecutionID, 1)
	require.Equal(t, callerDID, vcs[0].CallerDID, "receipt for restarted execution must carry the original caller_did")
	require.Equal(t, string(types.ExecutionStatusSucceeded), vcs[0].Status)
	_ = vcSvc
}

func TestExecutionReceipt_NoRowPost_ConflictsWithStoredRunAndMarksRequestFacts(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, didSvc, vcSvc, issuer := setupHandlerReceiptEnv(t)
	issuer.Stop()
	ctx := context.Background()

	regA, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-m3-conflict-a",
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-m3-conflict-a",
		BaseURL:   "http://127.0.0.1:9209",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))

	cpDID, err := didSvc.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	now := time.Now().UTC().Truncate(time.Second)

	// Seed a stored execution and run in `executions`.
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-stored-real",
		RunID:         "run-stored-real",
		AgentNodeID:   "node-m3-conflict-a",
		ReasonerID:    "work",
		NodeID:        "node-m3-conflict-a",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"real":true}`),
		ResultPayload: json.RawMessage(`{"ok":true}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))

	// Seed a stored workflow run with no executions row yet.
	require.NoError(t, ls.StoreWorkflowRun(ctx, &types.WorkflowRun{
		RunID:          "run-only-stored",
		RootWorkflowID: "run-only-stored",
		Status:         string(types.ExecutionStatusRunning),
		CreatedAt:      now,
		UpdatedAt:      now,
	}))

	// Seed a stored legacy workflow_executions row.
	require.NoError(t, ls.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID:  "wf-legacy-stored",
		ExecutionID: "exec-legacy-stored",
		AgentNodeID: "node-m3-conflict-a",
		ReasonerID:  "work",
		Status:      string(types.ExecutionStatusSucceeded),
		StartedAt:   now,
	}))

	h := NewDIDHandlers(didSvc, vcSvc)
	h.SetExecutionStore(ls)
	router := gin.New()
	router.POST("/api/v1/execution/vc", h.CreateExecutionVC)

	postVC := func(execID, workflowID string) *httptest.ResponseRecorder {
		body, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   execID,
				"workflow_id":    workflowID,
				"session_id":     "sess-m3",
				"caller_did":     regA.IdentityPackage.AgentDID.DID,
				"target_did":     regA.IdentityPackage.ReasonerDIDs["work"].DID,
				"agent_node_did": regA.IdentityPackage.AgentDID.DID,
				"timestamp":      now.Format(time.RFC3339),
			},
			"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"forged":"in"}`)),
			"output_data": base64.StdEncoding.EncodeToString([]byte(`{"forged":"out"}`)),
			"status":      "succeeded",
			"duration_ms": 25,
		})
		require.NoError(t, err)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	t.Run("refuses 409 when execution_id belongs to a stored workflow execution", func(t *testing.T) {
		rec := postVC("exec-legacy-stored", "wf-novel-1")
		require.Equal(t, http.StatusConflict, rec.Code, rec.Body.String())

		// Also refuse via VCService when DIDHandlers has no executionStore attached.
		hNoStore := NewDIDHandlers(didSvc, vcSvc)
		rNoStore := gin.New()
		rNoStore.POST("/api/v1/execution/vc", hNoStore.CreateExecutionVC)
		body, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   "exec-legacy-stored",
				"workflow_id":    "wf-novel-nostore",
				"caller_did":     regA.IdentityPackage.AgentDID.DID,
				"agent_node_did": regA.IdentityPackage.AgentDID.DID,
				"timestamp":      now.Format(time.RFC3339),
			},
			"status":      "succeeded",
			"duration_ms": 10,
		})
		require.NoError(t, err)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		recNoStore := httptest.NewRecorder()
		rNoStore.ServeHTTP(recNoStore, req)
		require.Equal(t, http.StatusConflict, recNoStore.Code, recNoStore.Body.String())

		vcs, err := ls.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: func() *string { s := "exec-legacy-stored"; return &s }()})
		require.NoError(t, err)
		require.Empty(t, vcs, "rejected request must not persist a receipt")
	})

	t.Run("new execution_id under an existing workflow_id succeeds with facts_source request", func(t *testing.T) {
		rec := postVC("exec-local-under-stored-run", "run-stored-real")
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		var resp struct {
			VCID       string          `json:"vc_id"`
			IssuerDID  string          `json:"issuer_did"`
			VCDocument json.RawMessage `json:"vc_document"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		require.NotEmpty(t, resp.VCID)
		require.Equal(t, cpDID, resp.IssuerDID)

		var doc types.VCDocument
		require.NoError(t, json.Unmarshal(resp.VCDocument, &doc))
		require.Equal(t, "control_plane", doc.CredentialSubject.Audit.Metadata["issuer_type"])
		require.Equal(t, "request", doc.CredentialSubject.Audit.Metadata["facts_source"])
	})

	t.Run("standalone request with novel IDs succeeds and marks facts_source request", func(t *testing.T) {
		rec := postVC("exec-standalone-novel", "wf-standalone-novel")
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		var resp struct {
			VCID       string          `json:"vc_id"`
			IssuerDID  string          `json:"issuer_did"`
			VCDocument json.RawMessage `json:"vc_document"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		require.NotEmpty(t, resp.VCID)
		require.Equal(t, cpDID, resp.IssuerDID)

		var doc types.VCDocument
		require.NoError(t, json.Unmarshal(resp.VCDocument, &doc))
		require.Equal(t, "control_plane", doc.CredentialSubject.Audit.Metadata["issuer_type"])
		require.Equal(t, "request", doc.CredentialSubject.Audit.Metadata["facts_source"])
	})

	t.Run("observed execution row keeps issuer_type control_plane without facts_source request", func(t *testing.T) {
		rec := postVC("exec-stored-real", "run-stored-real")
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		var resp struct {
			VCDocument json.RawMessage `json:"vc_document"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		var doc types.VCDocument
		require.NoError(t, json.Unmarshal(resp.VCDocument, &doc))
		require.Equal(t, "control_plane", doc.CredentialSubject.Audit.Metadata["issuer_type"])
		require.NotEqual(t, "request", doc.CredentialSubject.Audit.Metadata["facts_source"])
	})
}

func TestExecutionReceipt_LocalSubCallUnderStoredRunAllowedAndStoredExecConflicts(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, didSvc, vcSvc, issuer := setupHandlerReceiptEnv(t)
	issuer.Stop()
	ctx := context.Background()

	regA, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-l5-subcall",
		Reasoners:   []types.ReasonerDefinition{{ID: "helper"}},
	})
	require.NoError(t, err)
	regOutsider, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-l5-outsider",
		Reasoners:   []types.ReasonerDefinition{{ID: "probe"}},
	})
	require.NoError(t, err)
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-l5-subcall",
		BaseURL:   "http://127.0.0.1:9215",
		Reasoners: []types.ReasonerDefinition{{ID: "helper"}},
	}))
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-l5-outsider",
		BaseURL:   "http://127.0.0.1:9216",
		Reasoners: []types.ReasonerDefinition{{ID: "probe"}},
	}))

	cpDID, err := didSvc.GetControlPlaneIssuerDID()
	require.NoError(t, err)
	now := time.Now().UTC().Truncate(time.Second)

	// Seed a routed execution under run-routed-1, a workflow_runs row, a workflows row,
	// and a legacy workflow_executions row (stored execution without an executions row).
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  "exec-routed-parent",
		RunID:        "run-routed-1",
		AgentNodeID:  "node-l5-subcall",
		ReasonerID:   "helper",
		NodeID:       "node-l5-subcall",
		Status:       types.ExecutionStatusRunning,
		InputPayload: json.RawMessage(`{"parent":true}`),
		StartedAt:    now,
	}))
	require.NoError(t, ls.StoreWorkflowRun(ctx, &types.WorkflowRun{
		RunID:          "run-routed-only",
		RootWorkflowID: "run-routed-only",
		Status:         string(types.ExecutionStatusRunning),
		CreatedAt:      now,
		UpdatedAt:      now,
	}))
	require.NoError(t, ls.CreateOrUpdateWorkflow(ctx, &types.Workflow{
		WorkflowID: "wf-routed-table",
		Status:     string(types.ExecutionStatusRunning),
		StartedAt:  now,
	}))
	require.NoError(t, ls.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID:  "wf-legacy-exec",
		ExecutionID: "exec-legacy-stored-l5",
		AgentNodeID: "node-l5-subcall",
		ReasonerID:  "helper",
		Status:      string(types.ExecutionStatusSucceeded),
		StartedAt:   now,
	}))

	postVC := func(router *gin.Engine, execID, workflowID string) *httptest.ResponseRecorder {
		body, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   execID,
				"workflow_id":    workflowID,
				"session_id":     "sess-l5",
				"caller_did":     regA.IdentityPackage.AgentDID.DID,
				"target_did":     regA.IdentityPackage.ReasonerDIDs["helper"].DID,
				"agent_node_did": regA.IdentityPackage.AgentDID.DID,
				"timestamp":      now.Format(time.RFC3339),
			},
			"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"sub":1}`)),
			"output_data": base64.StdEncoding.EncodeToString([]byte(`{"sub":2}`)),
			"status":      "succeeded",
			"duration_ms": 12,
		})
		require.NoError(t, err)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	h := NewDIDHandlers(didSvc, vcSvc)
	h.SetExecutionStore(ls)
	router := gin.New()
	router.POST("/api/v1/execution/vc", h.CreateExecutionVC)

	// New execution_id under an existing workflow where the posting agent already has a stored
	// execution succeeds with facts_source="request".
	for _, tc := range []struct {
		name       string
		execID     string
		workflowID string
	}{
		{"existing_executions_run_id", "exec-local-sub-1", "run-routed-1"},
		{"existing_legacy_workflow_id", "exec-local-sub-4", "wf-legacy-exec"},
	} {
		t.Run("local_subcall_"+tc.name, func(t *testing.T) {
			rec := postVC(router, tc.execID, tc.workflowID)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

			var resp struct {
				VCID       string          `json:"vc_id"`
				IssuerDID  string          `json:"issuer_did"`
				VCDocument json.RawMessage `json:"vc_document"`
			}
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
			require.NotEmpty(t, resp.VCID)
			require.Equal(t, cpDID, resp.IssuerDID)

			var doc types.VCDocument
			require.NoError(t, json.Unmarshal(resp.VCDocument, &doc))
			require.Equal(t, "control_plane", doc.CredentialSubject.Audit.Metadata["issuer_type"])
			require.Equal(t, "request", doc.CredentialSubject.Audit.Metadata["facts_source"])
			require.Equal(t, tc.workflowID, doc.CredentialSubject.WorkflowID)
			require.Equal(t, tc.execID, doc.CredentialSubject.ExecutionID)
		})
	}

	// Stored workflow rows where the posting agent has NO stored execution must be refused with 403.
	for _, tc := range []struct {
		name       string
		execID     string
		workflowID string
	}{
		{"workflow_runs_without_agent_exec", "exec-local-sub-2", "run-routed-only"},
		{"workflows_without_agent_exec", "exec-local-sub-3", "wf-routed-table"},
	} {
		t.Run("forbidden_"+tc.name, func(t *testing.T) {
			rec := postVC(router, tc.execID, tc.workflowID)
			require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())
		})
	}

	// Outsider agent posting under another agent's stored workflow is refused with 403,
	// including when authenticated via API-key CallerAgentIDKey or DID auth context.
	t.Run("forbidden_outsider_and_authenticated_caller_mismatch", func(t *testing.T) {
		bodyOutsider, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   "exec-outsider-l5",
				"workflow_id":    "run-routed-1",
				"session_id":     "sess-l5",
				"caller_did":     regOutsider.IdentityPackage.AgentDID.DID,
				"target_did":     regOutsider.IdentityPackage.ReasonerDIDs["probe"].DID,
				"agent_node_did": regOutsider.IdentityPackage.AgentDID.DID,
				"timestamp":      now.Format(time.RFC3339),
			},
			"input_data":  base64.StdEncoding.EncodeToString([]byte(`{}`)),
			"output_data": base64.StdEncoding.EncodeToString([]byte(`{}`)),
			"status":      "succeeded",
		})
		require.NoError(t, err)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(bodyOutsider))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())

		// Authenticated CallerAgentIDKey set to outsider cannot spoof node-l5-subcall's body DIDs.
		authRouter := gin.New()
		authRouter.Use(func(c *gin.Context) {
			if id := c.GetHeader("X-Test-Auth-Agent"); id != "" {
				c.Set(string(middleware.CallerAgentIDKey), id)
			}
			if did := c.GetHeader("X-Test-Auth-DID"); did != "" {
				c.Set(string(middleware.VerifiedCallerDIDKey), did)
			}
			c.Next()
		})
		authRouter.POST("/api/v1/execution/vc", h.CreateExecutionVC)

		bodyA, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   "exec-auth-check-1",
				"workflow_id":    "run-routed-1",
				"session_id":     "sess-l5",
				"caller_did":     regA.IdentityPackage.AgentDID.DID,
				"target_did":     regA.IdentityPackage.ReasonerDIDs["helper"].DID,
				"agent_node_did": regA.IdentityPackage.AgentDID.DID,
				"timestamp":      now.Format(time.RFC3339),
			},
			"input_data":  base64.StdEncoding.EncodeToString([]byte(`{}`)),
			"output_data": base64.StdEncoding.EncodeToString([]byte(`{}`)),
			"status":      "succeeded",
		})
		require.NoError(t, err)

		// Mismatched CallerAgentIDKey -> 403.
		reqBadAgent := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(bodyA))
		reqBadAgent.Header.Set("Content-Type", "application/json")
		reqBadAgent.Header.Set("X-Test-Auth-Agent", "node-l5-outsider")
		recBadAgent := httptest.NewRecorder()
		authRouter.ServeHTTP(recBadAgent, reqBadAgent)
		require.Equal(t, http.StatusForbidden, recBadAgent.Code, recBadAgent.Body.String())

		// Mismatched VerifiedCallerDIDKey -> 403.
		reqBadDID := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(bodyA))
		reqBadDID.Header.Set("Content-Type", "application/json")
		reqBadDID.Header.Set("X-Test-Auth-DID", regOutsider.IdentityPackage.AgentDID.DID)
		recBadDID := httptest.NewRecorder()
		authRouter.ServeHTTP(recBadDID, reqBadDID)
		require.Equal(t, http.StatusForbidden, recBadDID.Code, recBadDID.Body.String())

		// Matching CallerAgentIDKey -> 200.
		reqGoodAgent := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(bodyA))
		reqGoodAgent.Header.Set("Content-Type", "application/json")
		reqGoodAgent.Header.Set("X-Test-Auth-Agent", "node-l5-subcall")
		recGoodAgent := httptest.NewRecorder()
		authRouter.ServeHTTP(recGoodAgent, reqGoodAgent)
		require.Equal(t, http.StatusOK, recGoodAgent.Code, recGoodAgent.Body.String())
	})

	// Body execution_id belonging to a stored execution (workflow_executions) is still refused with 409
	// via the single service-level check (both with and without SetExecutionStore).
	t.Run("stored_execution_id_refused_409", func(t *testing.T) {
		rec := postVC(router, "exec-legacy-stored-l5", "wf-novel-l5")
		require.Equal(t, http.StatusConflict, rec.Code, rec.Body.String())

		hNoStore := NewDIDHandlers(didSvc, vcSvc)
		rNoStore := gin.New()
		rNoStore.POST("/api/v1/execution/vc", hNoStore.CreateExecutionVC)
		recNoStore := postVC(rNoStore, "exec-legacy-stored-l5", "wf-novel-l5-nostore")
		require.Equal(t, http.StatusConflict, recNoStore.Code, recNoStore.Body.String())

		vcs, err := ls.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: func() *string { s := "exec-legacy-stored-l5"; return &s }()})
		require.NoError(t, err)
		require.Empty(t, vcs, "rejected request must not persist a receipt")
	})

	// ExportVCs includes informational verification_metadata.control_plane_did.
	t.Run("export_vcs_includes_control_plane_did", func(t *testing.T) {
		exportRouter := gin.New()
		exportRouter.GET("/api/v1/did/export/vcs", h.ExportVCs)
		req := httptest.NewRequest(http.MethodGet, "/api/v1/did/export/vcs", nil)
		rec := httptest.NewRecorder()
		exportRouter.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
		var exported struct {
			VerificationMetadata struct {
				ControlPlaneDID string `json:"control_plane_did"`
			} `json:"verification_metadata"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &exported))
		require.Equal(t, cpDID, exported.VerificationMetadata.ControlPlaneDID)
	})
}
