package server

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/ard"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/rs/zerolog"
	"github.com/stretchr/testify/require"
)

func newReceiptTestServer(t *testing.T, mutate func(cfg *config.Config)) *AgentFieldServer {
	t.Helper()
	cfg := baseConfigForDBTests()
	cfg.UI.Enabled = false
	cfg.Features.Connector.Enabled = false
	cfg.Features.DID.Enabled = true
	cfg.Features.DID.VCRequirements.RequireVCForExecution = true
	cfg.Features.DID.VCRequirements.PersistExecutionVC = true
	cfg.Features.DID.VCRequirements.HashSensitiveData = true
	cfg.API.Auth.APIKey = ""
	cfg.AgentField.Registration.AgentEndpointAllowedHosts = []string{"127.0.0.1/32"}
	cfg.AgentField.Registration.WebhookAllowedHosts = []string{"127.0.0.1/32"}

	home := t.TempDir()
	t.Setenv("AGENTFIELD_HOME", home)
	t.Setenv("AGENTFIELD_CONFIG_SOURCE", "")
	cfg.Storage.Local.DatabasePath = filepath.Join(home, "server.db")
	cfg.Storage.Local.KVStorePath = filepath.Join(home, "server.bolt")
	cfg.Features.DID.Keystore.Path = filepath.Join(home, "keys")

	if mutate != nil {
		mutate(&cfg)
	}

	srv, err := NewAgentFieldServer(&cfg)
	require.NoError(t, err)
	srv.setupRoutes()
	t.Cleanup(func() {
		require.NoError(t, srv.Stop())
		agenturl.Configure(false, nil)
		services.SetWebhookAllowedHosts(nil)
	})
	return srv
}

func waitForExecutionVCs(t *testing.T, srv *AgentFieldServer, executionID string, want int, timeout time.Duration) []*types.ExecutionVCInfo {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for {
		vcs, err := srv.storage.ListExecutionVCs(context.Background(), types.VCFilters{ExecutionID: &executionID})
		require.NoError(t, err)
		if len(vcs) == want {
			return vcs
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %d execution VC(s) for %s; got %d", want, executionID, len(vcs))
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestExecutionReceipt_TerminalPaths_AndDisabled(t *testing.T) {
	srv := newReceiptTestServer(t, nil)
	ctx := context.Background()

	okWorker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"answer":42}`))
	}))
	defer okWorker.Close()

	failWorker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"boom"}`))
	}))
	defer failWorker.Close()

	asyncBlock := make(chan struct{})
	var asyncUnblockOnce sync.Once
	unblockAsync := func() { asyncUnblockOnce.Do(func() { close(asyncBlock) }) }
	defer unblockAsync()

	asyncWorker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-asyncBlock
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusAccepted)
		_, _ = w.Write([]byte(`{"accepted":true}`))
	}))
	defer asyncWorker.Close()

	for _, node := range []*types.AgentNode{
		{
			ID:              "node-ok",
			BaseURL:         okWorker.URL,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
		},
		{
			ID:              "node-fail",
			BaseURL:         failWorker.URL,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "fail"}},
		},
		{
			ID:              "node-async",
			BaseURL:         asyncWorker.URL,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "slow"}},
		},
	} {
		require.NoError(t, srv.storage.RegisterAgent(ctx, node))
	}

	t.Run("sync succeeded run gets one receipt", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/node-ok.work", strings.NewReader(`{"input":{"x":1}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		var resp struct {
			ExecutionID string `json:"execution_id"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		require.NotEmpty(t, resp.ExecutionID)

		vcs := waitForExecutionVCs(t, srv, resp.ExecutionID, 1, 2*time.Second)
		require.Equal(t, string(types.ExecutionStatusSucceeded), vcs[0].Status)

		fullVC, err := srv.vcService.GetExecutionVCByExecutionID(resp.ExecutionID)
		require.NoError(t, err)
		verifyResp, err := srv.vcService.VerifyVC(fullVC.VCDocument)
		require.NoError(t, err)
		require.True(t, verifyResp.Valid, "receipt must verify: %+v", verifyResp)
	})

	t.Run("failed run gets one receipt", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/node-fail.fail", strings.NewReader(`{"input":{"x":2}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.GreaterOrEqual(t, rec.Code, http.StatusBadRequest)

		execID := rec.Header().Get("X-Execution-ID")
		if execID == "" {
			var body map[string]any
			_ = json.Unmarshal(rec.Body.Bytes(), &body)
			execID, _ = body["execution_id"].(string)
		}
		if execID == "" {
			execs, err := srv.storage.QueryExecutionRecords(ctx, types.ExecutionFilter{AgentNodeID: strPtr("node-fail")})
			require.NoError(t, err)
			require.NotEmpty(t, execs)
			execID = execs[0].ExecutionID
		}

		vcs := waitForExecutionVCs(t, srv, execID, 1, 2*time.Second)
		require.Equal(t, string(types.ExecutionStatusFailed), vcs[0].Status)
	})

	t.Run("async run completed by agent status callback gets one receipt", func(t *testing.T) {
		execID := "exec-async-callback-receipt"
		now := time.Now().UTC()
		require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:  execID,
			RunID:        "run-async-cb",
			AgentNodeID:  "node-async",
			ReasonerID:   "slow",
			NodeID:       "node-async",
			Status:       types.ExecutionStatusRunning,
			InputPayload: json.RawMessage(`{"input":{"a":1}}`),
			StartedAt:    now,
			CreatedAt:    now,
			UpdatedAt:    now,
		}))

		cbReq := httptest.NewRequest(http.MethodPost, "/api/v1/executions/"+execID+"/status", strings.NewReader(`{"status":"succeeded","result":{"done":true},"duration_ms":42}`))
		cbReq.Header.Set("Content-Type", "application/json")
		cbRec := httptest.NewRecorder()
		srv.Router.ServeHTTP(cbRec, cbReq)
		require.Equal(t, http.StatusOK, cbRec.Code, cbRec.Body.String())

		vcs := waitForExecutionVCs(t, srv, execID, 1, 2*time.Second)
		require.Equal(t, string(types.ExecutionStatusSucceeded), vcs[0].Status)
	})

	t.Run("cancelled run gets one receipt", func(t *testing.T) {
		execID := "exec-cancel-receipt"
		now := time.Now().UTC()
		require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:  execID,
			RunID:        "run-cancel",
			AgentNodeID:  "node-ok",
			ReasonerID:   "work",
			NodeID:       "node-ok",
			Status:       types.ExecutionStatusRunning,
			InputPayload: json.RawMessage(`{"input":{"c":1}}`),
			StartedAt:    now,
			CreatedAt:    now,
			UpdatedAt:    now,
		}))

		cancelReq := httptest.NewRequest(http.MethodPost, "/api/v1/executions/"+execID+"/cancel", strings.NewReader(`{"reason":"user aborted"}`))
		cancelReq.Header.Set("Content-Type", "application/json")
		cancelRec := httptest.NewRecorder()
		srv.Router.ServeHTTP(cancelRec, cancelReq)
		require.Equal(t, http.StatusOK, cancelRec.Code, cancelRec.Body.String())

		vcs := waitForExecutionVCs(t, srv, execID, 1, 2*time.Second)
		require.Equal(t, string(types.ExecutionStatusCancelled), vcs[0].Status)
	})

	t.Run("reaped timed-out run gets one receipt", func(t *testing.T) {
		execID := "exec-reap-receipt"
		staleAt := time.Now().UTC().Add(-2 * time.Hour)
		require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:  execID,
			RunID:        "run-reap",
			AgentNodeID:  "node-ok",
			ReasonerID:   "work",
			NodeID:       "node-ok",
			Status:       types.ExecutionStatusRunning,
			InputPayload: json.RawMessage(`{"input":{"r":1}}`),
			StartedAt:    staleAt,
			CreatedAt:    staleAt,
			UpdatedAt:    staleAt,
		}))
		// Force updated_at back in time since CreateExecutionRecord stamps time.Now().
		_, err := srv.storage.UpdateExecutionRecord(ctx, execID, func(cur *types.Execution) (*types.Execution, error) {
			return cur, nil
		})
		require.NoError(t, err)
		time.Sleep(25 * time.Millisecond)

		reaped, err := srv.storage.MarkStaleExecutions(ctx, 10*time.Millisecond, 100)
		require.NoError(t, err)
		require.Equal(t, 1, reaped)

		vcs := waitForExecutionVCs(t, srv, execID, 1, 2*time.Second)
		require.Equal(t, string(types.ExecutionStatusTimeout), vcs[0].Status)
	})

	t.Run("receipts disabled issues none", func(t *testing.T) {
		offSrv := newReceiptTestServer(t, func(cfg *config.Config) {
			cfg.Features.DID.VCRequirements.RequireVCForExecution = false
		})
		require.NoError(t, offSrv.storage.RegisterAgent(ctx, &types.AgentNode{
			ID:              "node-off",
			BaseURL:         okWorker.URL,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
		}))

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/node-off.work", strings.NewReader(`{"input":{"x":3}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		offSrv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		var resp struct {
			ExecutionID string `json:"execution_id"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		time.Sleep(150 * time.Millisecond)

		vcs, err := offSrv.storage.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &resp.ExecutionID})
		require.NoError(t, err)
		require.Empty(t, vcs, "no receipt may be stored when RequireVCForExecution is false")
	})
}

func TestExecutionReceipt_ARDTarget_SignedByControlPlane(t *testing.T) {
	ardServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"result":{"temp_c":21}}`))
	}))
	defer ardServer.Close()

	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.AgentField.ARD.Enabled = true
		cfg.AgentField.ARD.External.InvocationEnabled = true
	})
	ctx := context.Background()

	state := ard.State{
		Imports: []ard.ExternalEntry{{
			ID:          "ext-weather-1",
			Identifier:  "weather.forecast",
			Type:        "reasoner",
			DisplayName: "Weather Forecast",
			URL:         ardServer.URL + "/forecast",
			ImportedAt:  time.Now().UTC(),
		}},
		Bindings: map[string]ard.ExternalBinding{
			"ext-weather-1": {
				ExternalEntryID: "ext-weather-1",
				Callable:        true,
				LocalTarget:     "external.weather",
				Adapter:         "http-json",
				TimeoutMS:       5000,
				UpdatedAt:       time.Now().UTC(),
			},
		},
	}
	rawState, err := json.Marshal(state)
	require.NoError(t, err)
	require.NoError(t, srv.storage.SetConfig(ctx, ard.StateConfigKey, string(rawState), "test"))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/external.weather", strings.NewReader(`{"input":{"city":"NYC"}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	srv.Router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	var resp struct {
		ExecutionID string `json:"execution_id"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
	require.NotEmpty(t, resp.ExecutionID)

	vcs := waitForExecutionVCs(t, srv, resp.ExecutionID, 1, 2*time.Second)

	cpDID, err := srv.didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)
	require.Equal(t, cpDID, vcs[0].IssuerDID, "ARD execution receipt must be signed by control plane DID")

	fullVC, err := srv.vcService.GetExecutionVCByExecutionID(resp.ExecutionID)
	require.NoError(t, err)

	verifyResp, err := srv.vcService.VerifyVC(fullVC.VCDocument)
	require.NoError(t, err)
	require.True(t, verifyResp.Valid, "ARD receipt signature must verify: %+v", verifyResp)

	var vcDoc types.VCDocument
	require.NoError(t, json.Unmarshal(fullVC.VCDocument, &vcDoc))
	require.Equal(t, cpDID, vcDoc.Issuer)
	require.Contains(t, string(fullVC.VCDocument), ardServer.URL+"/forecast")
	require.Equal(t, "control_plane", vcDoc.CredentialSubject.Audit.Metadata["issuer_type"])
}

func TestExecutionReceipt_CrossAgentCallerDID_IgnoresRequestBody(t *testing.T) {
	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.Features.DID.Authorization.DIDAuthEnabled = true
		cfg.Features.DID.Authorization.Domain = "localhost:8080"
	})
	ctx := context.Background()

	workerB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"from":"agent-b"}`))
	}))
	defer workerB.Close()

	nodeA := &types.AgentNode{
		ID:              "agent-a",
		BaseURL:         workerB.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "caller"}},
	}
	nodeB := &types.AgentNode{
		ID:              "agent-b",
		BaseURL:         workerB.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
	}
	require.NoError(t, srv.storage.RegisterAgent(ctx, nodeA))
	require.NoError(t, srv.storage.RegisterAgent(ctx, nodeB))

	regA, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: nodeA.ID,
		Reasoners:   nodeA.Reasoners,
	})
	require.NoError(t, err)
	require.True(t, regA.Success)

	didWebDocA, err := srv.didWebService.CreateDIDDocument(ctx, nodeA.ID, json.RawMessage(regA.IdentityPackage.AgentDID.PublicKeyJWK))
	require.NoError(t, err)
	require.NotNil(t, didWebDocA)
	didWebA := didWebDocA.ID
	require.NotEmpty(t, didWebA)

	regB, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: nodeB.ID,
		Reasoners:   nodeB.Reasoners,
	})
	require.NoError(t, err)
	require.True(t, regB.Success)
	targetBReasonerDID := regB.IdentityPackage.ReasonerDIDs["work"].DID
	targetBAgentDID := regB.IdentityPackage.AgentDID.DID

	// Sign request as agent A using agent A's Ed25519 private key.
	body := []byte(`{"input":{"msg":"hello B"}}`)
	ts := strconv.FormatInt(time.Now().Unix(), 10)
	bodyHash := sha256.Sum256(body)
	payload := fmt.Sprintf("%s:%x", ts, bodyHash)

	var jwk map[string]any
	require.NoError(t, json.Unmarshal([]byte(regA.IdentityPackage.AgentDID.PrivateKeyJWK), &jwk))
	seed, err := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
	require.NoError(t, err)
	sig := ed25519.Sign(ed25519.NewKeyFromSeed(seed), []byte(payload))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/agent-b.work", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Caller-DID", didWebA)
	req.Header.Set("X-DID-Timestamp", ts)
	req.Header.Set("X-DID-Signature", base64.StdEncoding.EncodeToString(sig))

	rec := httptest.NewRecorder()
	srv.Router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	var execResp struct {
		ExecutionID string `json:"execution_id"`
		RunID       string `json:"run_id"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &execResp))
	require.NotEmpty(t, execResp.ExecutionID)

	// Even when the SDK posts POST /api/v1/execution/vc claiming B is the caller,
	// the receipt must record A as the caller and B as the target.
	vcBody, err := json.Marshal(map[string]any{
		"execution_context": map[string]any{
			"execution_id":   execResp.ExecutionID,
			"workflow_id":    execResp.RunID,
			"session_id":     "sess-cross",
			"caller_did":     targetBAgentDID,
			"target_did":     didWebA,
			"agent_node_did": targetBAgentDID,
			"timestamp":      time.Now().UTC().Format(time.RFC3339),
		},
		"input_data":  base64.StdEncoding.EncodeToString(body),
		"output_data": base64.StdEncoding.EncodeToString([]byte(`{"from":"agent-b"}`)),
		"status":      "succeeded",
		"duration_ms": 12,
	})
	require.NoError(t, err)

	vcReq := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(vcBody))
	vcReq.Header.Set("Content-Type", "application/json")
	vcRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(vcRec, vcReq)
	require.Equal(t, http.StatusOK, vcRec.Code, vcRec.Body.String())

	vcs := waitForExecutionVCs(t, srv, execResp.ExecutionID, 1, 2*time.Second)
	require.Equal(t, didWebA, vcs[0].CallerDID, "receipt caller_did must be A's verified DID, not body's caller_did")
	require.Contains(t, []string{targetBReasonerDID, targetBAgentDID}, vcs[0].TargetDID, "receipt target_did must be B's DID")
}

type syncLogBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncLogBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncLogBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func TestExecutionReceipt_IssuingFailure_CompletesWarnsAndRetries(t *testing.T) {
	srv := newReceiptTestServer(t, nil)
	ctx := context.Background()

	okWorker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer okWorker.Close()

	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:              "node-retry",
		BaseURL:         okWorker.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
	}))

	serverID, err := srv.didService.GetAgentFieldServerID()
	require.NoError(t, err)
	origReg, err := srv.didService.GetRegistry(serverID)
	require.NoError(t, err)

	// Temporarily remove the active signing registry so receipt issuance fails
	// on the first attempt while the execution itself still completes cleanly.
	require.NoError(t, srv.didRegistry.DeleteRegistry(serverID))

	logBuf := &syncLogBuffer{}
	prevLogger := logger.Logger
	logger.Logger = zerolog.New(logBuf)
	defer func() { logger.Logger = prevLogger }()

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/node-retry.work", strings.NewReader(`{"input":{"retry":true}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	srv.Router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, "execution must still complete despite receipt signing error: %s", rec.Body.String())

	var resp struct {
		ExecutionID string `json:"execution_id"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
	require.NotEmpty(t, resp.ExecutionID)

	// Wait for the first issuing failure. Attempts before the last one log
	// at Debug (only giving up logs a Warn), so a failure the retry will
	// overcome must leave no Warn behind.
	deadline := time.Now().Add(2 * time.Second)
	for !strings.Contains(logBuf.String(), `"gave_up":false`) {
		if time.Now().After(deadline) {
			t.Fatalf("expected a failure log on receipt signing failure; logs=%s", logBuf.String())
		}
		time.Sleep(15 * time.Millisecond)
	}
	require.NotContains(t, logBuf.String(), `"level":"warn"`, "a retryable issuing failure must log at Debug, not Warn")

	// Restore the signing registry so the bounded retry succeeds and issues the receipt.
	require.NoError(t, srv.didRegistry.StoreRegistry(origReg))

	vcs := waitForExecutionVCs(t, srv, resp.ExecutionID, 1, 5*time.Second)
	require.Equal(t, string(types.ExecutionStatusSucceeded), vcs[0].Status)
}

func TestExecutionReceipt_ServerStop_DrainsAfterStreamCancel(t *testing.T) {
	home := t.TempDir()
	dbPath := filepath.Join(home, "server-drain.db")
	kvPath := filepath.Join(home, "server-drain.bolt")
	keysPath := filepath.Join(home, "keys")

	cfg := baseConfigForDBTests()
	cfg.UI.Enabled = false
	cfg.Features.Connector.Enabled = false
	cfg.Features.DID.Enabled = true
	cfg.Features.DID.VCRequirements.RequireVCForExecution = true
	cfg.Features.DID.VCRequirements.PersistExecutionVC = true
	cfg.Features.DID.VCRequirements.HashSensitiveData = true
	cfg.API.Auth.APIKey = ""
	cfg.Storage.Local.DatabasePath = dbPath
	cfg.Storage.Local.KVStorePath = kvPath
	cfg.Features.DID.Keystore.Path = keysPath

	t.Setenv("AGENTFIELD_HOME", home)
	t.Setenv("AGENTFIELD_CONFIG_SOURCE", "")

	srv, err := NewAgentFieldServer(&cfg)
	require.NoError(t, err)
	srv.setupRoutes()

	ctx := context.Background()
	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:              "node-drain",
		BaseURL:         "http://127.0.0.1:9401",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
	}))

	now := time.Now().UTC()
	execID := "exec-finish-during-drain"
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: execID,
		RunID:       "wf-drain",
		AgentNodeID: "node-drain",
		ReasonerID:  "work",
		NodeID:      "node-drain",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   now,
	}))

	// Simulate the beginning of Server.Stop() cancelling streamCtx before HTTP/async drain finishes.
	srv.cancelStreams()

	// An in-flight execution finishes during HTTP/async drain after streamCtx is cancelled.
	completedAt := time.Now().UTC()
	_, err = srv.storage.UpdateExecutionRecord(ctx, execID, func(cur *types.Execution) (*types.Execution, error) {
		cur.Status = types.ExecutionStatusSucceeded
		cur.ResultPayload = json.RawMessage(`{"ok":true}`)
		cur.CompletedAt = &completedAt
		return cur, nil
	})
	require.NoError(t, err)

	// Stop must drain the receipt issuer cleanly before returning (and before storage closes).
	require.NoError(t, srv.Stop())
	t.Cleanup(func() { _ = srv.storage.Close(context.Background()) })

	vcs, err := srv.storage.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &execID})
	require.NoError(t, err)
	require.Len(t, vcs, 1, "execution finishing after streamCtx cancel must still get a receipt before storage closes")
	require.Equal(t, string(types.ExecutionStatusSucceeded), vcs[0].Status)
}

func strPtr(s string) *string { return &s }
