package server

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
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
	"github.com/Agent-Field/agentfield/control-plane/internal/cli"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/server/knowledgebase"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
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

func signDIDAuthHeaders(t *testing.T, privateKeyJWK string, body []byte) (string, string) {
	t.Helper()
	ts := strconv.FormatInt(time.Now().Unix(), 10)
	bodyHash := sha256.Sum256(body)
	payload := fmt.Sprintf("%s:%x", ts, bodyHash)

	var jwk map[string]any
	require.NoError(t, json.Unmarshal([]byte(privateKeyJWK), &jwk))
	seed, err := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
	require.NoError(t, err)
	sig := ed25519.Sign(ed25519.NewKeyFromSeed(seed), []byte(payload))
	return ts, base64.StdEncoding.EncodeToString(sig)
}

func TestExecutionReceipt_TwoStepRun_SignedByControlPlane(t *testing.T) {
	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.Features.DID.Authorization.DIDAuthEnabled = true
		cfg.Features.DID.Authorization.Domain = "localhost:8080"
	})
	ctx := context.Background()

	betaWorker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"price":123}`))
	}))
	defer betaWorker.Close()

	var (
		didWebAlpha     string
		alphaPrivKeyJWK string
		betaExecID      string
		betaMu          sync.Mutex
	)

	alphaWorker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		runID := r.Header.Get("X-Run-ID")
		if runID == "" {
			runID = r.Header.Get("X-Workflow-ID")
		}
		parentExecID := r.Header.Get("X-Execution-ID")

		betaBody := []byte(`{"input":{"sku":"widget"}}`)
		ts, sig := signDIDAuthHeaders(t, alphaPrivKeyJWK, betaBody)
		betaReq := httptest.NewRequest(http.MethodPost, "/api/v1/execute/beta.quote", bytes.NewReader(betaBody))
		betaReq.Header.Set("Content-Type", "application/json")
		betaReq.Header.Set("X-Caller-DID", didWebAlpha)
		betaReq.Header.Set("X-DID-Timestamp", ts)
		betaReq.Header.Set("X-DID-Signature", sig)
		if runID != "" {
			betaReq.Header.Set("X-Run-ID", runID)
			betaReq.Header.Set("X-Workflow-ID", runID)
		}
		if parentExecID != "" {
			betaReq.Header.Set("X-Parent-Execution-ID", parentExecID)
		}

		betaRec := httptest.NewRecorder()
		srv.Router.ServeHTTP(betaRec, betaReq)
		if betaRec.Code != http.StatusOK {
			w.WriteHeader(http.StatusBadGateway)
			_, _ = w.Write(betaRec.Body.Bytes())
			return
		}
		var bResp struct {
			ExecutionID string `json:"execution_id"`
		}
		_ = json.Unmarshal(betaRec.Body.Bytes(), &bResp)
		betaMu.Lock()
		betaExecID = bResp.ExecutionID
		betaMu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"quote":123}`))
	}))
	defer alphaWorker.Close()

	nodeAlpha := &types.AgentNode{
		ID:              "alpha",
		BaseURL:         alphaWorker.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "call"}},
	}
	nodeBeta := &types.AgentNode{
		ID:              "beta",
		BaseURL:         betaWorker.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "quote"}},
	}
	require.NoError(t, srv.storage.RegisterAgent(ctx, nodeAlpha))
	require.NoError(t, srv.storage.RegisterAgent(ctx, nodeBeta))

	regAlpha, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: nodeAlpha.ID,
		Reasoners:   nodeAlpha.Reasoners,
	})
	require.NoError(t, err)
	require.True(t, regAlpha.Success)
	alphaPrivKeyJWK = regAlpha.IdentityPackage.AgentDID.PrivateKeyJWK

	didWebDocAlpha, err := srv.didWebService.CreateDIDDocument(ctx, nodeAlpha.ID, json.RawMessage(regAlpha.IdentityPackage.AgentDID.PublicKeyJWK))
	require.NoError(t, err)
	didWebAlpha = didWebDocAlpha.ID

	regBeta, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: nodeBeta.ID,
		Reasoners:   nodeBeta.Reasoners,
	})
	require.NoError(t, err)
	require.True(t, regBeta.Success)

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/alpha.call", strings.NewReader(`{"input":{"item":"widget"}}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	srv.Router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	var alphaResp struct {
		ExecutionID string `json:"execution_id"`
		RunID       string `json:"run_id"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &alphaResp))
	require.NotEmpty(t, alphaResp.ExecutionID)
	require.NotEmpty(t, alphaResp.RunID)

	betaMu.Lock()
	gotBetaExecID := betaExecID
	betaMu.Unlock()
	require.NotEmpty(t, gotBetaExecID)

	cpDID, err := srv.didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	alphaVCs := waitForExecutionVCs(t, srv, alphaResp.ExecutionID, 1, 2*time.Second)
	betaVCs := waitForExecutionVCs(t, srv, gotBetaExecID, 1, 2*time.Second)

	alphaFull, err := srv.vcService.GetExecutionVCByExecutionID(alphaResp.ExecutionID)
	require.NoError(t, err)
	betaFull, err := srv.vcService.GetExecutionVCByExecutionID(gotBetaExecID)
	require.NoError(t, err)

	// Both receipts must be issued and signed by the control-plane DID and verify.
	for _, pair := range []struct {
		name string
		info *types.ExecutionVCInfo
		full *types.ExecutionVC
	}{
		{"alpha", alphaVCs[0], alphaFull},
		{"beta", betaVCs[0], betaFull},
	} {
		require.Equal(t, cpDID, pair.info.IssuerDID, "%s receipt issuer_did must be control plane DID", pair.name)
		require.Equal(t, cpDID, pair.full.IssuerDID, "%s full receipt issuer_did must be control plane DID", pair.name)

		var doc types.VCDocument
		require.NoError(t, json.Unmarshal(pair.full.VCDocument, &doc))
		require.Equal(t, cpDID, doc.Issuer)
		require.Equal(t, cpDID+"#key-1", doc.Proof.VerificationMethod)
		require.Equal(t, "control_plane", doc.CredentialSubject.Audit.Metadata["issuer_type"])

		verifyResp, err := srv.vcService.VerifyVC(pair.full.VCDocument)
		require.NoError(t, err)
		require.True(t, verifyResp.Valid, "%s receipt must verify: %+v", pair.name, verifyResp)
	}

	// alpha's receipt names alpha (target) and no caller.
	alphaCallDID := regAlpha.IdentityPackage.ReasonerDIDs["call"].DID
	require.Equal(t, alphaCallDID, alphaFull.TargetDID)
	require.Empty(t, alphaFull.CallerDID)

	// beta's receipt names beta (target) and alpha (caller).
	betaQuoteDID := regBeta.IdentityPackage.ReasonerDIDs["quote"].DID
	require.Equal(t, betaQuoteDID, betaFull.TargetDID)
	require.Equal(t, didWebAlpha, betaFull.CallerDID)

	var betaDoc types.VCDocument
	require.NoError(t, json.Unmarshal(betaFull.VCDocument, &betaDoc))
	require.Equal(t, betaQuoteDID, betaDoc.CredentialSubject.Target.DID)
	require.Equal(t, regBeta.IdentityPackage.AgentDID.DID, betaDoc.CredentialSubject.Target.AgentNodeDID)
	require.Equal(t, "quote", betaDoc.CredentialSubject.Target.FunctionName)
	require.Equal(t, didWebAlpha, betaDoc.CredentialSubject.Caller.DID)

	// Workflow VC chain endpoint and CLI offline verifier must both pass.
	chainReq := httptest.NewRequest(http.MethodGet, "/api/v1/did/workflow/"+alphaResp.RunID+"/vc-chain", nil)
	chainRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(chainRec, chainReq)
	require.Equal(t, http.StatusOK, chainRec.Code, chainRec.Body.String())

	var chain types.WorkflowVCChainResponse
	require.NoError(t, json.Unmarshal(chainRec.Body.Bytes(), &chain))
	require.True(t, chain.Verifiable, "chain must be verifiable, unresolved=%v", chain.UnresolvedDIDs)
	require.Empty(t, chain.UnresolvedDIDs)
	require.Len(t, chain.ComponentVCs, 2)
	require.Equal(t, cpDID, chain.WorkflowVC.IssuerDID)

	cliRes := cli.VerifyProvenanceJSON(chainRec.Body.Bytes(), cli.VerifyOptions{TrustedIssuers: []string{cpDID}})
	require.True(t, cliRes.Valid, "CLI verifier must pass for two-step run when pinned: %+v", cliRes.Comprehensive)
	require.True(t, cliRes.IssuerTrusted)
	require.Len(t, cliRes.ComponentResults, 2)
	require.True(t, cliRes.ComponentResults[0].SignatureValid)
	require.True(t, cliRes.ComponentResults[1].SignatureValid)
}

func TestExecutionReceipt_UnsignedAgent_SignedByControlPlane(t *testing.T) {
	srv := newReceiptTestServer(t, nil)
	ctx := context.Background()

	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"answer":42}`))
	}))
	defer worker.Close()

	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:              "unsigned-agent",
		BaseURL:         worker.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "compute"}},
	}))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/unsigned-agent.compute", strings.NewReader(`{"input":{"x":1}}`))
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

	require.Equal(t, cpDID, vcs[0].IssuerDID, "unsigned agent receipt must be issued by control plane DID")
	require.Empty(t, vcs[0].CallerDID)
	require.NotEmpty(t, vcs[0].TargetDID)
	require.NotEqual(t, cpDID, vcs[0].TargetDID)

	fullVC, err := srv.vcService.GetExecutionVCByExecutionID(resp.ExecutionID)
	require.NoError(t, err)

	var vcDoc types.VCDocument
	require.NoError(t, json.Unmarshal(fullVC.VCDocument, &vcDoc))
	require.Equal(t, cpDID, vcDoc.Issuer)
	require.Equal(t, cpDID+"#key-1", vcDoc.Proof.VerificationMethod)
	require.Equal(t, "control_plane", vcDoc.CredentialSubject.Audit.Metadata["issuer_type"])
	require.Equal(t, fullVC.TargetDID, vcDoc.CredentialSubject.Target.DID)
	require.Equal(t, "compute", vcDoc.CredentialSubject.Target.FunctionName)

	verifyResp, err := srv.vcService.VerifyVC(fullVC.VCDocument)
	require.NoError(t, err)
	require.True(t, verifyResp.Valid, "unsigned agent receipt must verify: %+v", verifyResp)

	cliRes := cli.VerifyProvenanceJSON(fullVC.VCDocument, cli.VerifyOptions{TrustedIssuers: []string{cpDID}})
	require.True(t, cliRes.Valid, "CLI verifier must accept bare control-plane receipt when pinned: %+v", cliRes.Comprehensive)
	require.True(t, cliRes.IssuerTrusted)
}

func TestExecutionReceipt_WorkflowVCAndCLI_NewAndOldStyleReceipts(t *testing.T) {
	srv := newReceiptTestServer(t, nil)
	ctx := context.Background()

	cpDID, err := srv.didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	reg, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "legacy-agent",
		Reasoners:   []types.ReasonerDefinition{{ID: "step"}},
	})
	require.NoError(t, err)
	require.True(t, reg.Success)
	agentDID := reg.IdentityPackage.AgentDID.DID
	reasonerDID := reg.IdentityPackage.ReasonerDIDs["step"].DID

	// 1. Stored old-style receipt signed by the agent's own DID (pre-control-plane signing).
	now := time.Now().UTC()
	oldDoc := types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
		Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
		ID:           "urn:agentfield:vc:vc-old-style-1",
		Issuer:       agentDID,
		IssuanceDate: now.Format(time.RFC3339),
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-old-style-1",
			WorkflowID:  "wf-old-style",
			SessionID:   "sess-old",
			Caller:      types.VCCaller{DID: agentDID, Type: "agent", AgentNodeDID: agentDID},
			Target:      types.VCTarget{DID: reasonerDID, AgentNodeDID: agentDID, FunctionName: "step"},
			Execution: types.VCExecution{
				InputHash:  "hash-in-old",
				OutputHash: "hash-out-old",
				Timestamp:  now.Format(time.RFC3339),
				DurationMS: 10,
				Status:     "succeeded",
			},
			Audit: types.VCAudit{
				InputDataHash:  "hash-in-old",
				OutputDataHash: "hash-out-old",
				Metadata:       map[string]interface{}{"agentfield_version": "1.0.0", "vc_version": "1.0"},
			},
		},
	}
	canonicalBytes, err := json.Marshal(oldDoc)
	require.NoError(t, err)
	var jwk map[string]any
	require.NoError(t, json.Unmarshal([]byte(reg.IdentityPackage.AgentDID.PrivateKeyJWK), &jwk))
	seed, err := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
	require.NoError(t, err)
	oldSig := base64.RawURLEncoding.EncodeToString(ed25519.Sign(ed25519.NewKeyFromSeed(seed), canonicalBytes))
	oldDoc.Proof = types.VCProof{
		Type:               "Ed25519Signature2020",
		Created:            now.Format(time.RFC3339),
		VerificationMethod: agentDID + "#key-1",
		ProofPurpose:       "assertionMethod",
		ProofValue:         oldSig,
	}
	oldDocBytes, err := json.Marshal(oldDoc)
	require.NoError(t, err)

	require.NoError(t, srv.storage.StoreExecutionVC(
		ctx,
		"vc-old-style-1", "exec-old-style-1", "wf-old-style", "sess-old",
		agentDID, reasonerDID, agentDID,
		"hash-in-old", "hash-out-old", "succeeded",
		oldDocBytes, oldSig, "", int64(len(oldDocBytes)),
	))

	oldVerify, err := srv.vcService.VerifyVC(oldDocBytes)
	require.NoError(t, err)
	require.True(t, oldVerify.Valid, "stored old-style receipt must still verify: %+v", oldVerify)

	oldChainReq := httptest.NewRequest(http.MethodGet, "/api/v1/did/workflow/wf-old-style/vc-chain", nil)
	oldChainRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(oldChainRec, oldChainReq)
	require.Equal(t, http.StatusOK, oldChainRec.Code)
	oldCLI := cli.VerifyProvenanceJSON(oldChainRec.Body.Bytes(), cli.VerifyOptions{TrustedIssuers: []string{cpDID, agentDID}})
	require.True(t, oldCLI.Valid, "CLI verifier must pass for stored old-style chain when issuers are pinned: %+v", oldCLI.Comprehensive)
	require.True(t, oldCLI.IssuerTrusted)

	// 2. Chain of new-style receipts signed by the control-plane DID.
	for i, execID := range []string{"exec-new-1", "exec-new-2"} {
		require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   execID,
			RunID:         "wf-new-style",
			AgentNodeID:   "legacy-agent",
			ReasonerID:    "step",
			NodeID:        "legacy-agent",
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(fmt.Sprintf(`{"step":%d}`, i+1)),
			ResultPayload: json.RawMessage(`{"ok":true}`),
			StartedAt:     now,
			CompletedAt:   &now,
			CreatedAt:     now,
			UpdatedAt:     now,
		}))
		vc, err := srv.vcService.IssueExecutionReceipt(ctx, execID)
		require.NoError(t, err)
		require.NotNil(t, vc)
		require.Equal(t, cpDID, vc.IssuerDID)
	}

	newChainReq := httptest.NewRequest(http.MethodGet, "/api/v1/did/workflow/wf-new-style/vc-chain", nil)
	newChainRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(newChainRec, newChainReq)
	require.Equal(t, http.StatusOK, newChainRec.Code)

	var newChain types.WorkflowVCChainResponse
	require.NoError(t, json.Unmarshal(newChainRec.Body.Bytes(), &newChain))
	require.True(t, newChain.Verifiable)
	require.Equal(t, cpDID, newChain.WorkflowVC.IssuerDID)
	require.Len(t, newChain.ComponentVCs, 2)

	newCLI := cli.VerifyProvenanceJSON(newChainRec.Body.Bytes(), cli.VerifyOptions{TrustedIssuers: []string{cpDID}})
	require.True(t, newCLI.Valid, "CLI verifier must pass for new-style chain when pinned: %+v", newCLI.Comprehensive)
	require.True(t, newCLI.IssuerTrusted)
	require.True(t, newCLI.Comprehensive.WorkflowVerification.SignatureValid)

	wfVerify, err := srv.vcService.VerifyWorkflowVCComprehensive("wf-new-style")
	require.NoError(t, err)
	require.True(t, wfVerify.Valid, "server workflow verifier must pass for new-style chain: %+v", wfVerify)
}

func strPtr(s string) *string { return &s }

func TestExecutionReceipt_VerifyAuditAndOfflineTrust(t *testing.T) {
	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.UI.Enabled = true
	})
	ctx := context.Background()

	cpDID, err := srv.didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	regAgent, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "trusted-legacy-agent",
		Reasoners:   []types.ReasonerDefinition{{ID: "step"}},
	})
	require.NoError(t, err)
	require.True(t, regAgent.Success)
	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:        "trusted-legacy-agent",
		BaseURL:   "http://127.0.0.1:9521",
		Reasoners: []types.ReasonerDefinition{{ID: "step"}},
	}))
	agentDID := regAgent.IdentityPackage.AgentDID.DID
	reasonerDID := regAgent.IdentityPackage.ReasonerDIDs["step"].DID

	otherAgent, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "other-agent",
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	require.True(t, otherAgent.Success)

	postVerifyAudit := func(path string, payload []byte) cli.VCVerificationResult {
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, "path=%s body=%s", path, rec.Body.String())
		var res cli.VCVerificationResult
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &res))
		return res
	}

	now := time.Now().UTC().Truncate(time.Second)

	// 1. Random self-signed did:key receipt: NOT trusted offline OR through verify-audit.
	attackerPub, attackerPriv, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err)
	randomDID := "did:key:z" + base64.RawURLEncoding.EncodeToString(append([]byte{0xed, 0x01}, attackerPub...))
	randomDoc := types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1"},
		Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
		ID:           "urn:agentfield:vc:random-attacker-1",
		Issuer:       randomDID,
		IssuanceDate: now.Format(time.RFC3339),
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-random-1",
			WorkflowID:  "wf-random-1",
			Target:      types.VCTarget{DID: reasonerDID, AgentNodeDID: agentDID, FunctionName: "step"},
			Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Status: "succeeded"},
		},
	}
	randomCanonical, err := json.Marshal(randomDoc)
	require.NoError(t, err)
	randomDoc.Proof = types.VCProof{
		Type:               "Ed25519Signature2020",
		Created:            now.Format(time.RFC3339),
		VerificationMethod: randomDID + "#key-1",
		ProofPurpose:       "assertionMethod",
		ProofValue:         base64.RawURLEncoding.EncodeToString(ed25519.Sign(attackerPriv, randomCanonical)),
	}
	randomBytes, err := json.Marshal(randomDoc)
	require.NoError(t, err)

	unpinnedRandom := cli.VerifyProvenanceJSON(randomBytes, cli.VerifyOptions{})
	require.True(t, unpinnedRandom.Valid, "offline_unpinned: intact receipt without --issuer must remain valid")
	require.True(t, unpinnedRandom.SignatureValid, "offline_unpinned: cryptographic signature is valid")
	require.False(t, unpinnedRandom.IssuerTrusted, "offline_unpinned: issuer must not be trusted without --issuer")
	require.Empty(t, unpinnedRandom.Error)
	require.Less(t, unpinnedRandom.Comprehensive.OverallScore, 100.0, "offline_unpinned: score must be below 100")
	require.Contains(t, unpinnedRandom.Message, "issuer not pinned")
	require.NotEmpty(t, unpinnedRandom.Warnings)
	require.Contains(t, unpinnedRandom.Warnings[0], "issuer not pinned: this proves the file was not changed after it was signed, not who signed it; pass --issuer <control-plane DID> to check the signer")

	for _, pair := range []struct {
		name    string
		res     cli.VCVerificationResult
		wantMsg string
	}{
		{"offline_pinned_to_cp", cli.VerifyProvenanceJSON(randomBytes, cli.VerifyOptions{TrustedIssuers: []string{cpDID}}), "issuer not trusted: pinned " + cpDID + ", receipt signed by " + randomDID},
		{"server_api_verify_audit", postVerifyAudit("/api/v1/did/verify-audit", randomBytes), "valid signature, issuer not trusted"},
		{"server_ui_verify_audit", postVerifyAudit("/api/ui/v1/did/verify-audit", randomBytes), "valid signature, issuer not trusted"},
	} {
		require.False(t, pair.res.Valid, "%s: random self-signed receipt must not pass", pair.name)
		require.True(t, pair.res.SignatureValid, "%s: cryptographic signature is valid", pair.name)
		require.False(t, pair.res.IssuerTrusted, "%s: random issuer must not be trusted", pair.name)
		require.Less(t, pair.res.Comprehensive.OverallScore, 100.0, "%s: score must be below 100", pair.name)
		require.Contains(t, pair.res.Message, pair.wantMsg, "%s", pair.name)
	}

	// 2. Forged receipt under the real control-plane DID with a fake bundle entry fails offline AND through verify-audit.
	forgedDoc := randomDoc
	forgedDoc.ID = "urn:agentfield:vc:forged-real-cp"
	forgedDoc.Issuer = cpDID
	forgedDoc.Proof = types.VCProof{}
	forgedCanonical, err := json.Marshal(forgedDoc)
	require.NoError(t, err)
	forgedSig := base64.RawURLEncoding.EncodeToString(ed25519.Sign(attackerPriv, forgedCanonical))
	forgedDoc.Proof = types.VCProof{
		Type:               "Ed25519Signature2020",
		Created:            now.Format(time.RFC3339),
		VerificationMethod: cpDID + "#key-1",
		ProofPurpose:       "assertionMethod",
		ProofValue:         forgedSig,
	}
	forgedDocBytes, err := json.Marshal(forgedDoc)
	require.NoError(t, err)
	forgedChainBytes, err := json.Marshal(cli.EnhancedVCChain{
		WorkflowID:     "wf-forged-cp",
		WorkflowStatus: "succeeded",
		ExecutionVCs: []types.ExecutionVC{{
			VCID:        "urn:agentfield:vc:forged-real-cp",
			ExecutionID: "exec-random-1",
			WorkflowID:  "wf-random-1",
			IssuerDID:   cpDID,
			TargetDID:   reasonerDID,
			VCDocument:  forgedDocBytes,
			Signature:   forgedSig,
			InputHash:   "in",
			OutputHash:  "out",
			Status:      "succeeded",
		}},
		DIDResolutionBundle: map[string]cli.DIDResolutionInfo{
			cpDID: {
				DID:    cpDID,
				Method: "key",
				PublicKeyJWK: map[string]interface{}{
					"kty": "OKP",
					"crv": "Ed25519",
					"x":   base64.RawURLEncoding.EncodeToString(attackerPub),
				},
				ResolvedFrom: "bundled",
			},
		},
	})
	require.NoError(t, err)

	for _, pair := range []struct {
		name string
		res  cli.VCVerificationResult
	}{
		{"offline_pinned_to_cp", cli.VerifyProvenanceJSON(forgedChainBytes, cli.VerifyOptions{TrustedIssuers: []string{cpDID}})},
		{"server_api_verify_audit", postVerifyAudit("/api/v1/did/verify-audit", forgedChainBytes)},
	} {
		require.False(t, pair.res.Valid, "%s: forged receipt with fake bundle must fail", pair.name)
		require.False(t, pair.res.SignatureValid, "%s: forged signature must not be valid", pair.name)
		require.False(t, pair.res.IssuerTrusted, "%s: forged receipt must not be trusted", pair.name)
	}

	// 3. Real control-plane receipt: passes as trusted when pinned offline AND via verify-audit.
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-real-trusted-1",
		RunID:         "wf-real-trusted-1",
		AgentNodeID:   "trusted-legacy-agent",
		ReasonerID:    "step",
		NodeID:        "trusted-legacy-agent",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"x":1}`),
		ResultPayload: json.RawMessage(`{"y":2}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))
	realVC, err := srv.vcService.IssueExecutionReceipt(ctx, "exec-real-trusted-1")
	require.NoError(t, err)
	require.Equal(t, cpDID, realVC.IssuerDID)

	unpinnedReal := cli.VerifyProvenanceJSON(realVC.VCDocument, cli.VerifyOptions{})
	require.True(t, unpinnedReal.Valid)
	require.True(t, unpinnedReal.SignatureValid)
	require.False(t, unpinnedReal.IssuerTrusted)
	require.Empty(t, unpinnedReal.Error)
	require.NotEmpty(t, unpinnedReal.Warnings)
	require.Contains(t, unpinnedReal.Warnings[0], "issuer not pinned:")

	pinnedReal := cli.VerifyProvenanceJSON(realVC.VCDocument, cli.VerifyOptions{TrustedIssuers: []string{cpDID}})
	require.True(t, pinnedReal.Valid, "%+v", pinnedReal.Comprehensive)
	require.True(t, pinnedReal.SignatureValid)
	require.True(t, pinnedReal.IssuerTrusted)
	require.Equal(t, 100.0, pinnedReal.Comprehensive.OverallScore)

	serverReal := postVerifyAudit("/api/v1/did/verify-audit", realVC.VCDocument)
	require.True(t, serverReal.Valid, "verify-audit must trust its own control-plane DID: %+v", serverReal.Comprehensive)
	require.True(t, serverReal.SignatureValid)
	require.True(t, serverReal.IssuerTrusted)
	require.Equal(t, 100.0, serverReal.Comprehensive.OverallScore)

	// 4. Old agent-issued receipt: trusted by verify-audit ONLY when stored in execution_vcs, and offline ONLY when pinned.
	signWithAgent := func(reg *types.DIDRegistrationResponse, doc types.VCDocument) []byte {
		canonical, err := json.Marshal(doc)
		require.NoError(t, err)
		var jwk map[string]any
		require.NoError(t, json.Unmarshal([]byte(reg.IdentityPackage.AgentDID.PrivateKeyJWK), &jwk))
		seed, err := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
		require.NoError(t, err)
		doc.Proof = types.VCProof{
			Type:               "Ed25519Signature2020",
			Created:            now.Format(time.RFC3339),
			VerificationMethod: reg.IdentityPackage.AgentDID.DID + "#key-1",
			ProofPurpose:       "assertionMethod",
			ProofValue:         base64.RawURLEncoding.EncodeToString(ed25519.Sign(ed25519.NewKeyFromSeed(seed), canonical)),
		}
		out, err := json.Marshal(doc)
		require.NoError(t, err)
		return out
	}

	oldDocBytes := signWithAgent(regAgent, types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
		Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
		ID:           "urn:agentfield:vc:vc-old-trusted-1",
		Issuer:       agentDID,
		IssuanceDate: now.Format(time.RFC3339),
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-old-agent-trusted",
			WorkflowID:  "wf-old-agent-trusted",
			Caller:      types.VCCaller{DID: agentDID, Type: "agent", AgentNodeDID: agentDID},
			Target:      types.VCTarget{DID: reasonerDID, AgentNodeDID: agentDID, FunctionName: "step"},
			Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
			Audit:       types.VCAudit{InputDataHash: "in", OutputDataHash: "out", Metadata: map[string]interface{}{"vc_version": "1.0"}},
		},
	})

	// Offline: valid signature/integrity without --issuer, untrusted unless pinned to agentDID.
	oldOfflineUnpinned := cli.VerifyProvenanceJSON(oldDocBytes, cli.VerifyOptions{})
	require.True(t, oldOfflineUnpinned.Valid)
	require.True(t, oldOfflineUnpinned.SignatureValid)
	require.False(t, oldOfflineUnpinned.IssuerTrusted)
	require.Empty(t, oldOfflineUnpinned.Error)
	require.NotEmpty(t, oldOfflineUnpinned.Warnings)
	require.Contains(t, oldOfflineUnpinned.Warnings[0], "issuer not pinned:")

	oldOfflinePinned := cli.VerifyProvenanceJSON(oldDocBytes, cli.VerifyOptions{TrustedIssuers: []string{agentDID}})
	require.True(t, oldOfflinePinned.Valid, "%+v", oldOfflinePinned.Comprehensive)
	require.True(t, oldOfflinePinned.IssuerTrusted)
	require.Equal(t, 100.0, oldOfflinePinned.Comprehensive.OverallScore)

	// Server verify-audit: an unstored old receipt is NOT trusted; once stored in execution_vcs, it IS trusted.
	unstoredOldServer := postVerifyAudit("/api/v1/did/verify-audit", oldDocBytes)
	require.False(t, unstoredOldServer.Valid, "unstored old receipt must not be trusted by verify-audit")
	require.True(t, unstoredOldServer.SignatureValid)
	require.False(t, unstoredOldServer.IssuerTrusted)

	// Store the legacy receipt BEFORE creating the terminal execution record so the background
	// receipt sweep observes the existing receipt and does not race to insert a new one.
	var oldParsed types.VCDocument
	require.NoError(t, json.Unmarshal(oldDocBytes, &oldParsed))
	require.NoError(t, srv.storage.StoreExecutionVC(
		ctx, "vc-old-trusted-1", "exec-old-agent-trusted", "wf-old-agent-trusted", "",
		agentDID, reasonerDID, agentDID, "in", "out", "succeeded",
		oldDocBytes, oldParsed.Proof.ProofValue, "", int64(len(oldDocBytes)),
	))
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-old-agent-trusted",
		RunID:         "wf-old-agent-trusted",
		AgentNodeID:   "trusted-legacy-agent",
		ReasonerID:    "step",
		NodeID:        "trusted-legacy-agent",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"old":1}`),
		ResultPayload: json.RawMessage(`{"old":2}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))

	oldServer := postVerifyAudit("/api/v1/did/verify-audit", oldDocBytes)
	require.True(t, oldServer.Valid, "verify-audit must trust stored older receipt: %+v", oldServer.Comprehensive)
	require.True(t, oldServer.IssuerTrusted)
	require.Equal(t, 100.0, oldServer.Comprehensive.OverallScore)

	// Negative check: a different registered agent signing a receipt for trusted-legacy-agent's execution is NOT trusted!
	wrongAgentDocBytes := signWithAgent(otherAgent, types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1"},
		Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
		ID:           "urn:agentfield:vc:vc-wrong-agent",
		Issuer:       otherAgent.IdentityPackage.AgentDID.DID,
		IssuanceDate: now.Format(time.RFC3339),
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-old-agent-trusted",
			WorkflowID:  "wf-old-agent-trusted",
			Target:      types.VCTarget{DID: reasonerDID, AgentNodeDID: agentDID, FunctionName: "step"},
			Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
		},
	})
	wrongAgentRes := postVerifyAudit("/api/v1/did/verify-audit", wrongAgentDocBytes)
	require.False(t, wrongAgentRes.Valid, "agent signing another agent's execution must not be trusted")
	require.True(t, wrongAgentRes.SignatureValid)
	require.False(t, wrongAgentRes.IssuerTrusted)

	// Negative check: an agent forging issuer_type: "control_plane" is NOT trusted as an older receipt.
	forgedCPTypeBytes := signWithAgent(regAgent, types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1"},
		Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
		ID:           "urn:agentfield:vc:vc-agent-claiming-cp",
		Issuer:       agentDID,
		IssuanceDate: now.Format(time.RFC3339),
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-old-agent-trusted",
			WorkflowID:  "wf-old-agent-trusted",
			Target:      types.VCTarget{DID: reasonerDID, AgentNodeDID: agentDID, FunctionName: "step"},
			Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
			Audit:       types.VCAudit{Metadata: map[string]interface{}{"issuer_type": "control_plane"}},
		},
	})
	forgedCPTypeRes := postVerifyAudit("/api/v1/did/verify-audit", forgedCPTypeBytes)
	require.False(t, forgedCPTypeRes.Valid, "agent claiming issuer_type=control_plane must not be trusted")
	require.True(t, forgedCPTypeRes.SignatureValid)
	require.False(t, forgedCPTypeRes.IssuerTrusted)
}

func TestExecutionReceipt_MixedChain_WorkflowVCSignedByControlPlane(t *testing.T) {
	srv := newReceiptTestServer(t, nil)
	ctx := context.Background()

	cpDID, err := srv.didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	reg, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "mixed-srv-agent",
		Reasoners:   []types.ReasonerDefinition{{ID: "step"}},
	})
	require.NoError(t, err)
	require.True(t, reg.Success)
	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:        "mixed-srv-agent",
		BaseURL:   "http://127.0.0.1:9522",
		Reasoners: []types.ReasonerDefinition{{ID: "step"}},
	}))
	agentDID := reg.IdentityPackage.AgentDID.DID
	reasonerDID := reg.IdentityPackage.ReasonerDIDs["step"].DID

	storeOld := func(wfID, execID, vcID string, ts time.Time) {
		doc := types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:" + vcID,
			Issuer:       agentDID,
			IssuanceDate: ts.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: execID,
				WorkflowID:  wfID,
				Caller:      types.VCCaller{DID: agentDID, Type: "agent", AgentNodeDID: agentDID},
				Target:      types.VCTarget{DID: reasonerDID, AgentNodeDID: agentDID, FunctionName: "step"},
				Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Timestamp: ts.Format(time.RFC3339), Status: "succeeded"},
				Audit:       types.VCAudit{InputDataHash: "in", OutputDataHash: "out", Metadata: map[string]interface{}{"vc_version": "1.0"}},
			},
		}
		canonical, err := json.Marshal(doc)
		require.NoError(t, err)
		var jwk map[string]any
		require.NoError(t, json.Unmarshal([]byte(reg.IdentityPackage.AgentDID.PrivateKeyJWK), &jwk))
		seed, err := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
		require.NoError(t, err)
		sig := base64.RawURLEncoding.EncodeToString(ed25519.Sign(ed25519.NewKeyFromSeed(seed), canonical))
		doc.Proof = types.VCProof{
			Type:               "Ed25519Signature2020",
			Created:            ts.Format(time.RFC3339),
			VerificationMethod: agentDID + "#key-1",
			ProofPurpose:       "assertionMethod",
			ProofValue:         sig,
		}
		docBytes, err := json.Marshal(doc)
		require.NoError(t, err)
		require.NoError(t, srv.storage.StoreExecutionVC(
			ctx, vcID, execID, wfID, "", agentDID, reasonerDID, agentDID,
			"in", "out", "succeeded", docBytes, sig, "", int64(len(docBytes)),
		))
	}

	issueNew := func(wfID, execID string, ts time.Time) {
		require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   execID,
			RunID:         wfID,
			AgentNodeID:   "mixed-srv-agent",
			ReasonerID:    "step",
			NodeID:        "mixed-srv-agent",
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(`{"new":1}`),
			ResultPayload: json.RawMessage(`{"new":2}`),
			StartedAt:     ts,
			CompletedAt:   &ts,
		}))
		vc, err := srv.vcService.IssueExecutionReceipt(ctx, execID)
		require.NoError(t, err)
		require.Equal(t, cpDID, vc.IssuerDID)
	}

	for _, tc := range []struct {
		name     string
		wfID     string
		oldFirst bool
	}{
		{"old_first", "wf-srv-mixed-old-first", true},
		{"new_first", "wf-srv-mixed-new-first", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t0 := time.Now().UTC().Add(-2 * time.Minute).Truncate(time.Second)
			t1 := t0.Add(time.Minute)
			if tc.oldFirst {
				storeOld(tc.wfID, "exec-old-"+tc.name, "vc-old-"+tc.name, t0)
				issueNew(tc.wfID, "exec-new-"+tc.name, t1)
			} else {
				issueNew(tc.wfID, "exec-new-"+tc.name, t0)
				storeOld(tc.wfID, "exec-old-"+tc.name, "vc-old-"+tc.name, t1)
			}

			chainReq := httptest.NewRequest(http.MethodGet, "/api/v1/did/workflow/"+tc.wfID+"/vc-chain", nil)
			chainRec := httptest.NewRecorder()
			srv.Router.ServeHTTP(chainRec, chainReq)
			require.Equal(t, http.StatusOK, chainRec.Code, chainRec.Body.String())

			var chain types.WorkflowVCChainResponse
			require.NoError(t, json.Unmarshal(chainRec.Body.Bytes(), &chain))
			require.True(t, chain.Verifiable)
			require.Equal(t, cpDID, chain.WorkflowVC.IssuerDID)

			// Verify offline with both issuers pinned.
			cliRes := cli.VerifyProvenanceJSON(chainRec.Body.Bytes(), cli.VerifyOptions{TrustedIssuers: []string{cpDID, agentDID}})
			require.True(t, cliRes.Valid, "%+v", cliRes.Comprehensive)
			require.True(t, cliRes.IssuerTrusted)

			// Verify via server verify-audit (automatically trusts cpDID + registered agent for old receipt).
			auditReq := httptest.NewRequest(http.MethodPost, "/api/v1/did/verify-audit", bytes.NewReader(chainRec.Body.Bytes()))
			auditReq.Header.Set("Content-Type", "application/json")
			auditRec := httptest.NewRecorder()
			srv.Router.ServeHTTP(auditRec, auditReq)
			require.Equal(t, http.StatusOK, auditRec.Code, auditRec.Body.String())
			var auditRes cli.VCVerificationResult
			require.NoError(t, json.Unmarshal(auditRec.Body.Bytes(), &auditRes))
			require.True(t, auditRes.Valid, "%+v", auditRes.Comprehensive)
			require.True(t, auditRes.IssuerTrusted)
		})
	}
}

func TestExecutionReceipt_VerifyAudit_StoreBackedOldReceiptTrust(t *testing.T) {
	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.UI.Enabled = true
	})
	ctx := context.Background()

	cpDID, err := srv.didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	regMal, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "agent-mal",
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	require.True(t, regMal.Success)
	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:        "agent-mal",
		BaseURL:   "http://127.0.0.1:9531",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))
	malDID := regMal.IdentityPackage.AgentDID.DID
	malWorkDID := regMal.IdentityPackage.ReasonerDIDs["work"].DID

	regAlpha, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "agent-alpha-old",
		Reasoners:   []types.ReasonerDefinition{{ID: "call"}},
	})
	require.NoError(t, err)
	require.True(t, regAlpha.Success)
	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:        "agent-alpha-old",
		BaseURL:   "http://127.0.0.1:9532",
		Reasoners: []types.ReasonerDefinition{{ID: "call"}},
	}))
	alphaDID := regAlpha.IdentityPackage.AgentDID.DID

	regBeta, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "agent-beta-old",
		Reasoners:   []types.ReasonerDefinition{{ID: "quote"}},
	})
	require.NoError(t, err)
	require.True(t, regBeta.Success)
	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:        "agent-beta-old",
		BaseURL:   "http://127.0.0.1:9533",
		Reasoners: []types.ReasonerDefinition{{ID: "quote"}},
	}))
	betaDID := regBeta.IdentityPackage.AgentDID.DID
	betaQuoteDID := regBeta.IdentityPackage.ReasonerDIDs["quote"].DID

	now := time.Now().UTC().Truncate(time.Second)

	signDoc := func(reg *types.DIDRegistrationResponse, doc types.VCDocument) ([]byte, string) {
		canonical, err := json.Marshal(doc)
		require.NoError(t, err)
		var jwk map[string]any
		require.NoError(t, json.Unmarshal([]byte(reg.IdentityPackage.AgentDID.PrivateKeyJWK), &jwk))
		seed, err := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
		require.NoError(t, err)
		sig := base64.RawURLEncoding.EncodeToString(ed25519.Sign(ed25519.NewKeyFromSeed(seed), canonical))
		doc.Proof = types.VCProof{
			Type:               "Ed25519Signature2020",
			Created:            now.Format(time.RFC3339),
			VerificationMethod: reg.IdentityPackage.AgentDID.DID + "#key-1",
			ProofPurpose:       "assertionMethod",
			ProofValue:         sig,
		}
		out, err := json.Marshal(doc)
		require.NoError(t, err)
		return out, sig
	}

	signWorkflowDoc := func(reg *types.DIDRegistrationResponse, doc types.WorkflowVCDocument) ([]byte, string) {
		canonical, err := json.Marshal(doc)
		require.NoError(t, err)
		var jwk map[string]any
		require.NoError(t, json.Unmarshal([]byte(reg.IdentityPackage.AgentDID.PrivateKeyJWK), &jwk))
		seed, err := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
		require.NoError(t, err)
		sig := base64.RawURLEncoding.EncodeToString(ed25519.Sign(ed25519.NewKeyFromSeed(seed), canonical))
		doc.Proof = types.VCProof{
			Type:               "Ed25519Signature2020",
			Created:            now.Format(time.RFC3339),
			VerificationMethod: reg.IdentityPackage.AgentDID.DID + "#key-1",
			ProofPurpose:       "assertionMethod",
			ProofValue:         sig,
		}
		out, err := json.Marshal(doc)
		require.NoError(t, err)
		return out, sig
	}

	postVerifyAudit := func(path string, payload []byte) cli.VCVerificationResult {
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, "path=%s body=%s", path, rec.Body.String())
		var res cli.VCVerificationResult
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &res))
		return res
	}

	assertUntrusted := func(t *testing.T, payload []byte) {
		t.Helper()
		for _, path := range []string{"/api/v1/did/verify-audit", "/api/ui/v1/did/verify-audit"} {
			res := postVerifyAudit(path, payload)
			require.False(t, res.Valid, "%s: forged/unstored receipt must be invalid", path)
			require.True(t, res.SignatureValid, "%s: signature itself is valid", path)
			require.False(t, res.IssuerTrusted, "%s: issuer must not be trusted", path)
			require.Contains(t, res.Message, "valid signature, issuer not trusted", "%s", path)
		}
	}

	// M1 forgery 1 (C1): nonexistent execution id, mal names itself as target.
	t.Run("M1_C1_nonexistent_execution_id_is_untrusted", func(t *testing.T) {
		raw, _ := signDoc(regMal, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-m1-c1",
			Issuer:       malDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-m1-does-not-exist",
				WorkflowID:  "wf-m1-fake",
				Caller:      types.VCCaller{DID: malDID, Type: "agent", AgentNodeDID: malDID},
				Target:      types.VCTarget{DID: malWorkDID, AgentNodeDID: malDID, FunctionName: "work"},
				Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
			},
		})
		assertUntrusted(t, raw)
	})

	// M1 forgery 2 (C4): mixed target claims (target.agentNodeDid = mal, target.did = beta's reasoner).
	t.Run("M1_C4_mixed_target_claims_is_untrusted", func(t *testing.T) {
		raw, _ := signDoc(regMal, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-m1-c4",
			Issuer:       malDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-m1-mixed-claims",
				WorkflowID:  "wf-m1-mixed",
				Caller:      types.VCCaller{DID: malDID, Type: "agent", AgentNodeDID: malDID},
				Target:      types.VCTarget{DID: betaQuoteDID, AgentNodeDID: malDID, FunctionName: "quote"},
				Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
			},
		})
		assertUntrusted(t, raw)
	})

	// M1 forgery 3 (C5): real execution id belonging to mal, signed content names beta's workflow and target.
	t.Run("M1_C5_real_execution_id_with_other_agent_workflow_and_target_is_untrusted", func(t *testing.T) {
		// Even with a real stored old receipt for exec-m1-mal-real, a differently signed receipt
		// reusing that execution_id (or vc_id) with beta's workflow and target must be untrusted.
		realMalDoc, realMalSig := signDoc(regMal, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-m1-c5-real",
			Issuer:       malDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-m1-mal-real",
				WorkflowID:  "wf-m1-mal-real",
				Caller:      types.VCCaller{DID: malDID, Type: "agent", AgentNodeDID: malDID},
				Target:      types.VCTarget{DID: malWorkDID, AgentNodeDID: malDID, FunctionName: "work"},
				Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
			},
		})
		require.NoError(t, srv.storage.StoreExecutionVC(
			ctx, "vc-m1-c5-real", "exec-m1-mal-real", "wf-m1-mal-real", "",
			malDID, malWorkDID, malDID, "in", "out", "succeeded",
			realMalDoc, realMalSig, "", int64(len(realMalDoc)),
		))
		require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   "exec-m1-mal-real",
			RunID:         "wf-m1-mal-real",
			AgentNodeID:   "agent-mal",
			ReasonerID:    "work",
			NodeID:        "agent-mal",
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(`{"a":1}`),
			ResultPayload: json.RawMessage(`{"b":2}`),
			StartedAt:     now,
			CompletedAt:   &now,
		}))

		forgedC5, _ := signDoc(regMal, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-m1-c5-real",
			Issuer:       malDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-m1-mal-real",
				WorkflowID:  "wf-beta-other",
				Caller:      types.VCCaller{DID: malDID, Type: "agent", AgentNodeDID: malDID},
				Target:      types.VCTarget{DID: betaQuoteDID, AgentNodeDID: betaDID, FunctionName: "quote"},
				Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
			},
		})
		assertUntrusted(t, forgedC5)
	})

	// L3 target-ownership test: no execution row, mal signs a receipt targeting beta only.
	// On pre-R3 code, replacing the target-ownership check in the no-row fallback with true fails this test.
	t.Run("L3_no_row_target_owned_by_other_agent_is_untrusted", func(t *testing.T) {
		raw, _ := signDoc(regMal, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-l3-target-mismatch",
			Issuer:       malDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-l3-no-row-target-beta",
				WorkflowID:  "wf-l3-no-row",
				Caller:      types.VCCaller{DID: malDID, Type: "agent", AgentNodeDID: malDID},
				Target:      types.VCTarget{DID: betaQuoteDID, AgentNodeDID: betaDID, FunctionName: "quote"},
				Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
			},
		})
		assertUntrusted(t, raw)
	})

	// M2 case 1: real stored old caller-signed receipt (alpha called beta; alpha signed it).
	t.Run("M2_stored_old_caller_signed_receipt_is_trusted", func(t *testing.T) {
		callerDocBytes, callerSig := signDoc(regAlpha, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-m2-caller-1",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-m2-caller-signed",
				WorkflowID:  "wf-m2-caller-signed",
				Caller:      types.VCCaller{DID: alphaDID, Type: "agent", AgentNodeDID: alphaDID},
				Target:      types.VCTarget{DID: betaQuoteDID, AgentNodeDID: betaDID, FunctionName: "quote"},
				Execution:   types.VCExecution{InputHash: "in-c", OutputHash: "out-c", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
				Audit:       types.VCAudit{InputDataHash: "in-c", OutputDataHash: "out-c", Metadata: map[string]interface{}{"vc_version": "1.0"}},
			},
		})
		require.NoError(t, srv.storage.StoreExecutionVC(
			ctx, "vc-m2-caller-1", "exec-m2-caller-signed", "wf-m2-caller-signed", "",
			alphaDID, betaQuoteDID, alphaDID, "in-c", "out-c", "succeeded",
			callerDocBytes, callerSig, "", int64(len(callerDocBytes)),
		))
		require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   "exec-m2-caller-signed",
			RunID:         "wf-m2-caller-signed",
			AgentNodeID:   "agent-beta-old",
			ReasonerID:    "quote",
			NodeID:        "agent-beta-old",
			CallerDID:     alphaDID,
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(`{"q":1}`),
			ResultPayload: json.RawMessage(`{"price":99}`),
			StartedAt:     now,
			CompletedAt:   &now,
		}))

		// Pretty-printed bare VC document must also match via canonical JSON hash.
		var prettyBuf bytes.Buffer
		require.NoError(t, json.Indent(&prettyBuf, callerDocBytes, "", "  "))
		for _, path := range []string{"/api/v1/did/verify-audit", "/api/ui/v1/did/verify-audit"} {
			res := postVerifyAudit(path, prettyBuf.Bytes())
			require.True(t, res.Valid, "%s: real stored caller-signed receipt must verify: %+v", path, res.Comprehensive)
			require.True(t, res.SignatureValid)
			require.True(t, res.IssuerTrusted)
			require.Equal(t, 100.0, res.Comprehensive.OverallScore)
		}

		// L1: near-copies with identical vc_id, issuer, and signature must be caught by the whole-document digest.
		// 1. Unknown top-level field added (signature still verifies, digest differs).
		var withExtra map[string]any
		require.NoError(t, json.Unmarshal(callerDocBytes, &withExtra))
		withExtra["extra_unsigned_field"] = "tampered"
		extraBytes, err := json.Marshal(withExtra)
		require.NoError(t, err)
		extraRes := postVerifyAudit("/api/v1/did/verify-audit", extraBytes)
		require.False(t, extraRes.Valid, "near-copy with unknown field must fail digest check")
		require.True(t, extraRes.SignatureValid)
		require.False(t, extraRes.IssuerTrusted)

		// 2. Unsigned proof.created altered (signature still verifies, digest differs).
		var withChangedProof map[string]any
		require.NoError(t, json.Unmarshal(callerDocBytes, &withChangedProof))
		proofMap := withChangedProof["proof"].(map[string]any)
		proofMap["created"] = "2099-01-01T00:00:00Z"
		changedProofBytes, err := json.Marshal(withChangedProof)
		require.NoError(t, err)
		changedProofRes := postVerifyAudit("/api/v1/did/verify-audit", changedProofBytes)
		require.False(t, changedProofRes.Valid, "near-copy with altered proof.created must fail digest check")
		require.True(t, changedProofRes.SignatureValid)
		require.False(t, changedProofRes.IssuerTrusted)
	})

	// M3: unstored agent-signed workflow VCs are untrusted by verify-audit, while re-exported
	// chains (CP-signed workflow VC over stored old components) verify on verify-audit and
	// old exported chains still verify offline when pinned to the agent DID.
	t.Run("M3_old_chain_workflow_vc_must_be_cp_signed_or_exact_stored_match", func(t *testing.T) {
		const wfID = "wf-m2-old-agent-chain"
		compDocBytes, compSig := signDoc(regAlpha, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-m2-chain-comp-1",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-m2-chain-1",
				WorkflowID:  wfID,
				Caller:      types.VCCaller{DID: alphaDID, Type: "agent", AgentNodeDID: alphaDID},
				Target:      types.VCTarget{DID: betaQuoteDID, AgentNodeDID: betaDID, FunctionName: "quote"},
				Execution:   types.VCExecution{InputHash: "in-1", OutputHash: "out-1", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
				Audit:       types.VCAudit{InputDataHash: "in-1", OutputDataHash: "out-1", Metadata: map[string]interface{}{"vc_version": "1.0"}},
			},
		})
		require.NoError(t, srv.storage.StoreExecutionVC(
			ctx, "vc-m2-chain-comp-1", "exec-m2-chain-1", wfID, "",
			alphaDID, betaQuoteDID, alphaDID, "in-1", "out-1", "succeeded",
			compDocBytes, compSig, "", int64(len(compDocBytes)),
		))

		endTime := now.Format(time.RFC3339)
		wfDocBytes, wfSig := signWorkflowDoc(regAlpha, types.WorkflowVCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/workflow/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldWorkflowCredential"},
			ID:           "urn:agentfield:workflow-vc:wvc-m2-old-1",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.WorkflowVCCredentialSubject{
				WorkflowID:     wfID,
				ComponentVCIDs: []string{"vc-m2-chain-comp-1"},
				TotalSteps:     1,
				CompletedSteps: 1,
				Status:         "succeeded",
				StartTime:      now.Format(time.RFC3339),
				EndTime:        &endTime,
				SnapshotTime:   now.Format(time.RFC3339),
				Orchestrator:   types.VCCaller{DID: alphaDID, Type: "agentfield_server", AgentNodeDID: alphaDID},
			},
		})

		oldChain := types.WorkflowVCChainResponse{
			WorkflowID: wfID,
			ComponentVCs: []types.ExecutionVC{{
				VCID:        "vc-m2-chain-comp-1",
				ExecutionID: "exec-m2-chain-1",
				WorkflowID:  wfID,
				IssuerDID:   alphaDID,
				TargetDID:   betaQuoteDID,
				CallerDID:   alphaDID,
				VCDocument:  compDocBytes,
				Signature:   compSig,
				InputHash:   "in-1",
				OutputHash:  "out-1",
				Status:      "succeeded",
				CreatedAt:   now,
			}},
			WorkflowVC: types.WorkflowVC{
				WorkflowID:     wfID,
				ComponentVCs:   []string{"vc-m2-chain-comp-1"},
				WorkflowVCID:   "wvc-m2-old-1",
				Status:         "succeeded",
				StartTime:      now,
				EndTime:        &now,
				TotalSteps:     1,
				CompletedSteps: 1,
				VCDocument:     wfDocBytes,
				Signature:      wfSig,
				IssuerDID:      alphaDID,
				SnapshotTime:   now,
			},
			TotalSteps: 1,
			Status:     "succeeded",
			Verifiable: true,
		}
		chainBytes, err := json.Marshal(oldChain)
		require.NoError(t, err)

		for _, path := range []string{"/api/v1/did/verify-audit", "/api/ui/v1/did/verify-audit"} {
			res := postVerifyAudit(path, chainBytes)
			require.False(t, res.Valid, "%s: unstored agent-signed workflow VC must be untrusted", path)
			require.True(t, res.SignatureValid)
			require.False(t, res.IssuerTrusted)
			require.Len(t, res.ComponentResults, 1)
			require.True(t, res.ComponentResults[0].IssuerTrusted, "stored old component receipt stays trusted")
			require.NotNil(t, res.Comprehensive.WorkflowVerification)
			require.False(t, res.Comprehensive.WorkflowVerification.IssuerTrusted)
		}

		// Offline CLI verification pinned to alphaDID still verifies the old exported chain.
		offlinePinned := cli.VerifyProvenanceJSON(chainBytes, cli.VerifyOptions{TrustedIssuers: []string{alphaDID}})
		require.True(t, offlinePinned.Valid, "%+v", offlinePinned.Comprehensive)
		require.True(t, offlinePinned.IssuerTrusted)

		// Re-exporting the workflow chain from the control plane signs the workflow VC with cpDID,
		// so the chain (CP-signed workflow VC + stored old agent-signed component) verifies on verify-audit.
		reExportReq := httptest.NewRequest(http.MethodGet, "/api/v1/did/workflow/"+wfID+"/vc-chain", nil)
		reExportRec := httptest.NewRecorder()
		srv.Router.ServeHTTP(reExportRec, reExportReq)
		require.Equal(t, http.StatusOK, reExportRec.Code, reExportRec.Body.String())
		for _, path := range []string{"/api/v1/did/verify-audit", "/api/ui/v1/did/verify-audit"} {
			res := postVerifyAudit(path, reExportRec.Body.Bytes())
			require.True(t, res.Valid, "%s: re-exported old workflow chain must verify: %+v", path, res.Comprehensive)
			require.True(t, res.SignatureValid)
			require.True(t, res.IssuerTrusted)
			require.Equal(t, 100.0, res.Comprehensive.OverallScore)
		}

		// Negative check: an agent-signed workflow VC alone (no stored component receipts) is untrusted.
		orphanChain := oldChain
		orphanChain.ComponentVCs = nil
		orphanBytes, err := json.Marshal(orphanChain)
		require.NoError(t, err)
		orphanRes := postVerifyAudit("/api/v1/did/verify-audit", orphanBytes)
		require.False(t, orphanRes.Valid)
		require.False(t, orphanRes.IssuerTrusted)
	})

	// M3: a truncated workflow summary hiding a failed step, signed by a component's issuer,
	// must be untrusted because the store does not hold that exact workflow VC.
	t.Run("M3_truncated_old_workflow_vc_hiding_failed_step_is_untrusted", func(t *testing.T) {
		const wfID = "wf-m3-truncated-old"
		okDocBytes, okSig := signDoc(regAlpha, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-m3-ok",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-m3-ok",
				WorkflowID:  wfID,
				Caller:      types.VCCaller{DID: alphaDID, Type: "agent", AgentNodeDID: alphaDID},
				Target:      types.VCTarget{DID: betaQuoteDID, AgentNodeDID: betaDID, FunctionName: "quote"},
				Execution:   types.VCExecution{InputHash: "in-ok", OutputHash: "out-ok", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
				Audit:       types.VCAudit{InputDataHash: "in-ok", OutputDataHash: "out-ok", Metadata: map[string]interface{}{"vc_version": "1.0"}},
			},
		})
		require.NoError(t, srv.storage.StoreExecutionVC(
			ctx, "vc-m3-ok", "exec-m3-ok", wfID, "",
			alphaDID, betaQuoteDID, alphaDID, "in-ok", "out-ok", "succeeded",
			okDocBytes, okSig, "", int64(len(okDocBytes)),
		))

		failDocBytes, failSig := signDoc(regAlpha, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-m3-fail",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-m3-fail",
				WorkflowID:  wfID,
				Caller:      types.VCCaller{DID: alphaDID, Type: "agent", AgentNodeDID: alphaDID},
				Target:      types.VCTarget{DID: betaQuoteDID, AgentNodeDID: betaDID, FunctionName: "quote"},
				Execution:   types.VCExecution{InputHash: "in-fail", OutputHash: "out-fail", Timestamp: now.Format(time.RFC3339), Status: "failed"},
				Audit:       types.VCAudit{InputDataHash: "in-fail", OutputDataHash: "out-fail", Metadata: map[string]interface{}{"vc_version": "1.0"}},
			},
		})
		require.NoError(t, srv.storage.StoreExecutionVC(
			ctx, "vc-m3-fail", "exec-m3-fail", wfID, "",
			alphaDID, betaQuoteDID, alphaDID, "in-fail", "out-fail", "failed",
			failDocBytes, failSig, "", int64(len(failDocBytes)),
		))

		// Component issuer alpha signs a truncated workflow summary omitting vc-m3-fail.
		endTime := now.Format(time.RFC3339)
		truncWFBytes, truncWFSig := signWorkflowDoc(regAlpha, types.WorkflowVCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/workflow/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldWorkflowCredential"},
			ID:           "urn:agentfield:workflow-vc:wvc-m3-truncated",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.WorkflowVCCredentialSubject{
				WorkflowID:     wfID,
				ComponentVCIDs: []string{"vc-m3-ok"},
				TotalSteps:     1,
				CompletedSteps: 1,
				Status:         "succeeded",
				StartTime:      now.Format(time.RFC3339),
				EndTime:        &endTime,
				SnapshotTime:   now.Format(time.RFC3339),
				Orchestrator:   types.VCCaller{DID: alphaDID, Type: "agentfield_server", AgentNodeDID: alphaDID},
			},
		})

		truncatedChain := types.WorkflowVCChainResponse{
			WorkflowID: wfID,
			ComponentVCs: []types.ExecutionVC{{
				VCID:        "vc-m3-ok",
				ExecutionID: "exec-m3-ok",
				WorkflowID:  wfID,
				IssuerDID:   alphaDID,
				TargetDID:   betaQuoteDID,
				CallerDID:   alphaDID,
				VCDocument:  okDocBytes,
				Signature:   okSig,
				InputHash:   "in-ok",
				OutputHash:  "out-ok",
				Status:      "succeeded",
				CreatedAt:   now,
			}},
			WorkflowVC: types.WorkflowVC{
				WorkflowID:     wfID,
				ComponentVCs:   []string{"vc-m3-ok"},
				WorkflowVCID:   "wvc-m3-truncated",
				Status:         "succeeded",
				StartTime:      now,
				EndTime:        &now,
				TotalSteps:     1,
				CompletedSteps: 1,
				VCDocument:     truncWFBytes,
				Signature:      truncWFSig,
				IssuerDID:      alphaDID,
				SnapshotTime:   now,
			},
			TotalSteps: 1,
			Status:     "succeeded",
			Verifiable: true,
		}
		truncBytes, err := json.Marshal(truncatedChain)
		require.NoError(t, err)

		for _, path := range []string{"/api/v1/did/verify-audit", "/api/ui/v1/did/verify-audit"} {
			res := postVerifyAudit(path, truncBytes)
			require.False(t, res.Valid, "%s: truncated agent-signed workflow summary must be untrusted", path)
			require.True(t, res.SignatureValid, path)
			require.False(t, res.IssuerTrusted, path)
			require.NotNil(t, res.Comprehensive.WorkflowVerification, path)
			require.False(t, res.Comprehensive.WorkflowVerification.IssuerTrusted, path)
			require.Less(t, res.Comprehensive.OverallScore, 100.0, path)
		}
	})

	// Stored-match test for workflow VCs persisted in LocalStorage via StoreWorkflowVCRecord.
	// Note: exports made before this version did not persist workflow VC documents, so their
	// non-control-plane workflow summary is reported as untrusted while per-step receipts are
	// still checked; this subtest exercises the exact-match path when a full document is stored,
	// and confirms truncated summaries and near-copies still fail.
	t.Run("L1_exact_stored_old_workflow_vc_verifies_on_real_local_storage", func(t *testing.T) {
		ls, ok := srv.storage.(*storage.LocalStorage)
		require.True(t, ok, "server test must use real LocalStorage")

		const wfID = "wf-l1-real-local-stored"
		sDocBytes, sSig := signDoc(regAlpha, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-l1-s",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-l1-s",
				WorkflowID:  wfID,
				SessionID:   "sess-l1",
				Caller:      types.VCCaller{DID: alphaDID, Type: "agent", AgentNodeDID: alphaDID},
				Target:      types.VCTarget{DID: betaQuoteDID, AgentNodeDID: betaDID, FunctionName: "quote"},
				Execution:   types.VCExecution{InputHash: "in-s", OutputHash: "out-s", Timestamp: now.Format(time.RFC3339), Status: "succeeded"},
				Audit:       types.VCAudit{InputDataHash: "in-s", OutputDataHash: "out-s", Metadata: map[string]interface{}{"vc_version": "1.0"}},
			},
		})
		require.NoError(t, ls.StoreExecutionVC(
			ctx, "vc-l1-s", "exec-l1-s", wfID, "sess-l1",
			alphaDID, betaQuoteDID, alphaDID, "in-s", "out-s", "succeeded",
			sDocBytes, sSig, "", int64(len(sDocBytes)),
		))

		tDocBytes, tSig := signDoc(regAlpha, types.VCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
			ID:           "urn:agentfield:vc:vc-l1-t",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.VCCredentialSubject{
				ExecutionID: "exec-l1-t",
				WorkflowID:  wfID,
				SessionID:   "sess-l1",
				Caller:      types.VCCaller{DID: alphaDID, Type: "agent", AgentNodeDID: alphaDID},
				Target:      types.VCTarget{DID: betaQuoteDID, AgentNodeDID: betaDID, FunctionName: "quote"},
				Execution:   types.VCExecution{InputHash: "in-t", OutputHash: "out-t", Timestamp: now.Format(time.RFC3339), Status: "failed"},
				Audit:       types.VCAudit{InputDataHash: "in-t", OutputDataHash: "out-t", Metadata: map[string]interface{}{"vc_version": "1.0"}},
			},
		})
		require.NoError(t, ls.StoreExecutionVC(
			ctx, "vc-l1-t", "exec-l1-t", wfID, "sess-l1",
			alphaDID, betaQuoteDID, alphaDID, "in-t", "out-t", "failed",
			tDocBytes, tSig, "", int64(len(tDocBytes)),
		))

		endTime := now.Format(time.RFC3339)
		exactWFBytes, exactWFSig := signWorkflowDoc(regAlpha, types.WorkflowVCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/workflow/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldWorkflowCredential"},
			ID:           "urn:agentfield:workflow-vc:wvc-l1-exact",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.WorkflowVCCredentialSubject{
				WorkflowID:     wfID,
				SessionID:      "sess-l1",
				ComponentVCIDs: []string{"vc-l1-s", "vc-l1-t"},
				TotalSteps:     2,
				CompletedSteps: 1,
				Status:         "failed",
				StartTime:      now.Format(time.RFC3339),
				EndTime:        &endTime,
				SnapshotTime:   now.Format(time.RFC3339),
				Orchestrator:   types.VCCaller{DID: alphaDID, Type: "agentfield_server", AgentNodeDID: alphaDID},
			},
		})

		storedWorkflowVC := &types.WorkflowVC{
			WorkflowID:     wfID,
			SessionID:      "sess-l1",
			ComponentVCs:   []string{"vc-l1-s", "vc-l1-t"},
			WorkflowVCID:   "wvc-l1-exact",
			Status:         "failed",
			StartTime:      now,
			EndTime:        &now,
			TotalSteps:     2,
			CompletedSteps: 1,
			VCDocument:     exactWFBytes,
			Signature:      exactWFSig,
			IssuerDID:      alphaDID,
			SnapshotTime:   now,
		}
		require.NoError(t, ls.StoreWorkflowVCRecord(ctx, storedWorkflowVC))

		exactChain := types.WorkflowVCChainResponse{
			WorkflowID: wfID,
			ComponentVCs: []types.ExecutionVC{
				{
					VCID: "vc-l1-s", ExecutionID: "exec-l1-s", WorkflowID: wfID, SessionID: "sess-l1",
					IssuerDID: alphaDID, TargetDID: betaQuoteDID, CallerDID: alphaDID,
					VCDocument: sDocBytes, Signature: sSig, InputHash: "in-s", OutputHash: "out-s",
					Status: "succeeded", CreatedAt: now,
				},
				{
					VCID: "vc-l1-t", ExecutionID: "exec-l1-t", WorkflowID: wfID, SessionID: "sess-l1",
					IssuerDID: alphaDID, TargetDID: betaQuoteDID, CallerDID: alphaDID,
					VCDocument: tDocBytes, Signature: tSig, InputHash: "in-t", OutputHash: "out-t",
					Status: "failed", CreatedAt: now,
				},
			},
			WorkflowVC: *storedWorkflowVC,
			TotalSteps: 2,
			Status:     "failed",
			Verifiable: true,
		}
		exactBytes, err := json.Marshal(exactChain)
		require.NoError(t, err)

		// 1. Exact stored agent-signed workflow VC verifies on real LocalStorage across both audit endpoints.
		for _, path := range []string{"/api/v1/did/verify-audit", "/api/ui/v1/did/verify-audit"} {
			res := postVerifyAudit(path, exactBytes)
			require.True(t, res.Valid, "%s: exact stored old workflow VC must verify on real LocalStorage: %+v", path, res.Comprehensive)
			require.True(t, res.SignatureValid, path)
			require.True(t, res.IssuerTrusted, path)
			require.Equal(t, 100.0, res.Comprehensive.OverallScore, path)
			require.NotNil(t, res.Comprehensive.WorkflowVerification, path)
			require.True(t, res.Comprehensive.WorkflowVerification.IssuerTrusted, path)
		}

		// 2. Truncated agent-signed workflow VC (hiding vc-l1-t) STILL fails against real LocalStorage.
		truncWFBytes, truncWFSig := signWorkflowDoc(regAlpha, types.WorkflowVCDocument{
			Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/workflow/v1"},
			Type:         []string{"VerifiableCredential", "AgentFieldWorkflowCredential"},
			ID:           "urn:agentfield:workflow-vc:wvc-l1-exact",
			Issuer:       alphaDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.WorkflowVCCredentialSubject{
				WorkflowID:     wfID,
				SessionID:      "sess-l1",
				ComponentVCIDs: []string{"vc-l1-s"},
				TotalSteps:     1,
				CompletedSteps: 1,
				Status:         "succeeded",
				StartTime:      now.Format(time.RFC3339),
				EndTime:        &endTime,
				SnapshotTime:   now.Format(time.RFC3339),
				Orchestrator:   types.VCCaller{DID: alphaDID, Type: "agentfield_server", AgentNodeDID: alphaDID},
			},
		})
		truncChain := exactChain
		truncChain.ComponentVCs = exactChain.ComponentVCs[:1]
		truncChain.WorkflowVC.ComponentVCs = []string{"vc-l1-s"}
		truncChain.WorkflowVC.TotalSteps = 1
		truncChain.WorkflowVC.CompletedSteps = 1
		truncChain.WorkflowVC.Status = "succeeded"
		truncChain.WorkflowVC.VCDocument = truncWFBytes
		truncChain.WorkflowVC.Signature = truncWFSig
		truncBytes, err := json.Marshal(truncChain)
		require.NoError(t, err)
		truncRes := postVerifyAudit("/api/v1/did/verify-audit", truncBytes)
		require.False(t, truncRes.Valid, "truncated agent-signed workflow VC must still fail")
		require.True(t, truncRes.SignatureValid)
		require.False(t, truncRes.IssuerTrusted)

		// 3. Near-copy (altered unsigned proof.created) fails whole-document digest check.
		var alteredWF map[string]any
		require.NoError(t, json.Unmarshal(exactWFBytes, &alteredWF))
		alteredWF["proof"].(map[string]any)["created"] = "2099-01-01T00:00:00Z"
		alteredWFBytes, err := json.Marshal(alteredWF)
		require.NoError(t, err)
		alteredChain := exactChain
		alteredChain.WorkflowVC.VCDocument = alteredWFBytes
		alteredChainBytes, err := json.Marshal(alteredChain)
		require.NoError(t, err)
		alteredRes := postVerifyAudit("/api/v1/did/verify-audit", alteredChainBytes)
		require.False(t, alteredRes.Valid, "near-copy workflow VC with altered proof.created must fail")
		require.True(t, alteredRes.SignatureValid)
		require.False(t, alteredRes.IssuerTrusted)
	})

	// Control-plane receipt stays trusted by signature (even when not stored in execution_vcs).
	t.Run("control_plane_receipt_is_trusted_by_signature", func(t *testing.T) {
		require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   "exec-cp-trusted-r3",
			RunID:         "wf-cp-trusted-r3",
			AgentNodeID:   "agent-beta-old",
			ReasonerID:    "quote",
			NodeID:        "agent-beta-old",
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(`{"cp":1}`),
			ResultPayload: json.RawMessage(`{"cp":2}`),
			StartedAt:     now,
			CompletedAt:   &now,
		}))
		cpVC, err := srv.vcService.IssueExecutionReceipt(ctx, "exec-cp-trusted-r3")
		require.NoError(t, err)
		require.Equal(t, cpDID, cpVC.IssuerDID)

		res := postVerifyAudit("/api/v1/did/verify-audit", cpVC.VCDocument)
		require.True(t, res.Valid, "%+v", res.Comprehensive)
		require.True(t, res.SignatureValid)
		require.True(t, res.IssuerTrusted)
		require.Equal(t, 100.0, res.Comprehensive.OverallScore)
	})
}

func TestExecutionReceipt_ExportIncludesInformationalControlPlaneDIDAndDocs(t *testing.T) {
	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.UI.Enabled = true
	})
	ctx := context.Background()

	cpDID, err := srv.didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	// GET /api/v1/did/issuer-public-key returns issuer_did == cpDID.
	pubReq := httptest.NewRequest(http.MethodGet, "/api/v1/did/issuer-public-key", nil)
	pubRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(pubRec, pubReq)
	require.Equal(t, http.StatusOK, pubRec.Code, pubRec.Body.String())
	var pubResp struct {
		IssuerDID string `json:"issuer_did"`
	}
	require.NoError(t, json.Unmarshal(pubRec.Body.Bytes(), &pubResp))
	require.Equal(t, cpDID, pubResp.IssuerDID)

	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:        "m3-export-agent",
		BaseURL:   "http://127.0.0.1:9539",
		Reasoners: []types.ReasonerDefinition{{ID: "step"}},
	}))
	now := time.Now().UTC().Truncate(time.Second)
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-m3-export",
		RunID:         "wf-m3-export",
		AgentNodeID:   "m3-export-agent",
		ReasonerID:    "step",
		NodeID:        "m3-export-agent",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"in":1}`),
		ResultPayload: json.RawMessage(`{"out":2}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))
	_, err = srv.vcService.IssueExecutionReceipt(ctx, "exec-m3-export")
	require.NoError(t, err)

	// Exported workflow chain fills verification_metadata.control_plane_did.
	chainReq := httptest.NewRequest(http.MethodGet, "/api/v1/did/workflow/wf-m3-export/vc-chain", nil)
	chainRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(chainRec, chainReq)
	require.Equal(t, http.StatusOK, chainRec.Code, chainRec.Body.String())

	var rawChain struct {
		VerificationMetadata struct {
			ControlPlaneDID string `json:"control_plane_did"`
			TotalSignatures int    `json:"total_signatures"`
		} `json:"verification_metadata"`
	}
	require.NoError(t, json.Unmarshal(chainRec.Body.Bytes(), &rawChain))
	require.Equal(t, cpDID, rawChain.VerificationMetadata.ControlPlaneDID)
	require.Equal(t, 2, rawChain.VerificationMetadata.TotalSignatures)

	// Informational only: unpinned offline verification passes signature/integrity with a warning,
	// while issuer_trusted remains false until pinned with --issuer.
	unpinned := cli.VerifyProvenanceJSON(chainRec.Body.Bytes(), cli.VerifyOptions{})
	require.True(t, unpinned.Valid)
	require.True(t, unpinned.SignatureValid)
	require.False(t, unpinned.IssuerTrusted)
	require.Empty(t, unpinned.Error)
	require.NotEmpty(t, unpinned.Warnings)
	require.Contains(t, unpinned.Warnings[0], "issuer not pinned:")

	pinned := cli.VerifyProvenanceJSON(chainRec.Body.Bytes(), cli.VerifyOptions{TrustedIssuers: []string{pubResp.IssuerDID}})
	require.True(t, pinned.Valid, "%+v", pinned.Comprehensive)
	require.True(t, pinned.IssuerTrusted)

	// Export endpoints also surface verification_metadata.control_plane_did.
	for _, exportPath := range []string{"/api/v1/did/export/vcs?workflow_id=wf-m3-export", "/api/ui/v1/did/export/vcs?workflow_id=wf-m3-export"} {
		req := httptest.NewRequest(http.MethodGet, exportPath, nil)
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, "%s: %s", exportPath, rec.Body.String())
		var exported struct {
			VerificationMetadata struct {
				ControlPlaneDID string `json:"control_plane_did"`
			} `json:"verification_metadata"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &exported))
		require.Equal(t, cpDID, exported.VerificationMetadata.ControlPlaneDID, exportPath)
	}

	// Knowledgebase articles document --issuer, GET /api/v1/did/issuer-public-key, issuer_did,
	// trusted-channel pin acquisition (not from the server being verified), and exact issuer string matching.
	kb := knowledgebase.New()
	knowledgebase.LoadDefaultContent(kb)
	for _, id := range []string{"identity/vc-audit", "identity/offline-verification"} {
		art := kb.Get(id)
		require.NotNil(t, art, id)
		require.Contains(t, art.Content, "--issuer", id)
		require.Contains(t, art.Content, "/api/v1/did/issuer-public-key", id)
		require.Contains(t, art.Content, "issuer_did", id)
		lower := strings.ToLower(art.Content)
		require.Contains(t, lower, "pin", id)
		require.Contains(t, lower, "channel you trust", id)
		require.Contains(t, lower, "not from the server", id)
		require.Contains(t, lower, "match the receipt's issuer string exactly", id)
		require.Contains(t, art.Content, "caller_reported_facts", id)
	}
	didAuthArt := kb.Get("identity/did-auth")
	require.NotNil(t, didAuthArt)
	require.Contains(t, strings.ToLower(didAuthArt.Content), "consistency check")
	require.Contains(t, strings.ToLower(didAuthArt.Content), "verified caller")
	vcAuditArt := kb.Get("identity/vc-audit")
	require.NotNil(t, vcAuditArt)
	require.Contains(t, vcAuditArt.Content, "POST /api/v1/did/workflow/:workflow_id/vc")
	require.Contains(t, strings.ToLower(vcAuditArt.Content), "404")
}

func TestVerifyAudit_RejectsOversizedDIDKeyQuickly(t *testing.T) {
	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.UI.Enabled = true
	})

	// M1: 80 KB attacker-supplied did:key issuer in verify-audit must be refused quickly.
	oversizedDID := "did:key:z" + strings.Repeat("6", 80*1024)
	body, err := json.Marshal(types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1"},
		Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
		ID:           "urn:agentfield:vc:oversized-verify-audit",
		Issuer:       oversizedDID,
		IssuanceDate: "2026-01-02T03:04:05Z",
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-oversized-audit",
			WorkflowID:  "wf-oversized-audit",
		},
		Proof: types.VCProof{
			Type:               "Ed25519Signature2020",
			VerificationMethod: oversizedDID + "#key-1",
			ProofPurpose:       "assertionMethod",
			ProofValue:         "AAAA",
		},
	})
	require.NoError(t, err)

	for _, path := range []string{"/api/v1/did/verify-audit", "/api/ui/v1/did/verify-audit"} {
		start := time.Now()
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		elapsed := time.Since(start)

		require.Equal(t, http.StatusOK, rec.Code, "%s: %s", path, rec.Body.String())
		var res cli.VCVerificationResult
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &res))
		require.False(t, res.Valid, "%s: oversized did:key must fail verification", path)
		require.False(t, res.SignatureValid, "%s: oversized did:key must fail signature verification", path)
		require.Less(t, elapsed, 250*time.Millisecond, "%s: 80 KB did:key must be refused quickly, took %v", path, elapsed)
	}
}

func TestExecutionReceipt_M2_OutsiderRefusedAndFactsSourceReported(t *testing.T) {
	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.UI.Enabled = true
	})
	ctx := context.Background()

	cpDID, err := srv.didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	regAlpha, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "alpha-m2",
		Reasoners:   []types.ReasonerDefinition{{ID: "call"}, {ID: "helper"}},
	})
	require.NoError(t, err)
	regBeta, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "beta-m2",
		Reasoners:   []types.ReasonerDefinition{{ID: "quote"}},
	})
	require.NoError(t, err)
	regOutsider, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "outsider-m2",
		Reasoners:   []types.ReasonerDefinition{{ID: "inject"}},
	})
	require.NoError(t, err)

	for _, node := range []*types.AgentNode{
		{ID: "alpha-m2", BaseURL: "http://127.0.0.1:9411", Reasoners: []types.ReasonerDefinition{{ID: "call"}, {ID: "helper"}}},
		{ID: "beta-m2", BaseURL: "http://127.0.0.1:9412", Reasoners: []types.ReasonerDefinition{{ID: "quote"}}},
		{ID: "outsider-m2", BaseURL: "http://127.0.0.1:9413", Reasoners: []types.ReasonerDefinition{{ID: "inject"}}},
	} {
		require.NoError(t, srv.storage.RegisterAgent(ctx, node))
	}

	alphaDID := regAlpha.IdentityPackage.AgentDID.DID
	alphaHelperDID := regAlpha.IdentityPackage.ReasonerDIDs["helper"].DID
	betaDID := regBeta.IdentityPackage.AgentDID.DID
	betaQuoteDID := regBeta.IdentityPackage.ReasonerDIDs["quote"].DID
	outsiderDID := regOutsider.IdentityPackage.AgentDID.DID
	outsiderStepDID := regOutsider.IdentityPackage.ReasonerDIDs["inject"].DID

	now := time.Now().UTC().Truncate(time.Second)
	const wfID = "wf-m2-victim-run"
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-m2-alpha-observed",
		RunID:         wfID,
		AgentNodeID:   "alpha-m2",
		ReasonerID:    "call",
		NodeID:        "alpha-m2",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"in":"real"}`),
		ResultPayload: json.RawMessage(`{"out":"real"}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))
	observedVC, err := srv.vcService.IssueExecutionReceipt(ctx, "exec-m2-alpha-observed")
	require.NoError(t, err)
	require.NotNil(t, observedVC)

	postExecutionVC := func(execID, workflowID, callerDID, targetDID, agentNodeDID string) *httptest.ResponseRecorder {
		body, err := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   execID,
				"workflow_id":    workflowID,
				"session_id":     "sess-m2",
				"caller_did":     callerDID,
				"target_did":     targetDID,
				"agent_node_did": agentNodeDID,
				"timestamp":      now.Format(time.RFC3339),
			},
			"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"x":1}`)),
			"output_data": base64.StdEncoding.EncodeToString([]byte(`{"y":2}`)),
			"status":      "succeeded",
			"duration_ms": 15,
		})
		require.NoError(t, err)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		return rec
	}

	// Reviewer repro: posting a new execution_id under wf-W naming beta (who has no stored execution in wf-W)
	// with caller alpha must be refused with 403 and must not join wf-W's chain.
	t.Run("reviewer_repro_cross_agent_under_stored_run_refused_403", func(t *testing.T) {
		rec := postExecutionVC("ex-fake-under-W", wfID, alphaDID, betaQuoteDID, betaDID)
		require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())
		require.Contains(t, rec.Body.String(), "consistency check, not authentication")

		// Also refused when outsider posts as itself under someone else's stored run.
		rec2 := postExecutionVC("ex-outsider-under-W", wfID, outsiderDID, outsiderStepDID, outsiderDID)
		require.Equal(t, http.StatusForbidden, rec2.Code, rec2.Body.String())
		require.Contains(t, rec2.Body.String(), "consistency check, not authentication")

		// Chain for wf-W must still contain only the real observed execution.
		chain, err := srv.vcService.GetWorkflowVCChain(wfID)
		require.NoError(t, err)
		require.Len(t, chain.ComponentVCs, 1)
		require.Equal(t, "exec-m2-alpha-observed", chain.ComponentVCs[0].ExecutionID)
	})

	// Agent's own local sub-call inside wf-W (where alpha already has a stored execution) still succeeds
	// with facts_source="request", and BOTH verifiers report facts_source, "facts reported by the caller",
	// and a score below 100.
	t.Run("agent_local_subcall_succeeds_and_verifiers_report_facts_source", func(t *testing.T) {
		rec := postExecutionVC("ex-alpha-local-sub", wfID, alphaDID, alphaHelperDID, alphaDID)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		var issued struct {
			VCID       string          `json:"vc_id"`
			IssuerDID  string          `json:"issuer_did"`
			VCDocument json.RawMessage `json:"vc_document"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &issued))
		require.Equal(t, cpDID, issued.IssuerDID)

		// Verify bare request-sourced receipt via verify-audit (public & UI) and offline CLI.
		checkRequestSourcedResult := func(label string, rawJSON []byte, expectedComponents int) {
			var m map[string]any
			require.NoError(t, json.Unmarshal(rawJSON, &m), label)
			require.Equal(t, true, m["valid"], "%s: %s", label, string(rawJSON))
			require.Equal(t, true, m["signature_valid"], label)
			require.Equal(t, true, m["issuer_trusted"], label)
			require.Equal(t, true, m["caller_reported_facts"], "%s: expected caller_reported_facts=true in %s", label, string(rawJSON))
			require.Contains(t, m["message"], "facts reported by the caller", "%s: message must flag caller-reported facts", label)

			comps, ok := m["component_results"].([]any)
			require.True(t, ok, label)
			require.Len(t, comps, expectedComponents, label)
			foundRequest := false
			for _, rawComp := range comps {
				comp := rawComp.(map[string]any)
				fs, hasFS := comp["facts_source"].(string)
				require.True(t, hasFS && fs != "", "%s: every component must report facts_source: %+v", label, comp)
				if comp["execution_id"] == "ex-alpha-local-sub" {
					require.Equal(t, "request", fs, label)
					require.Equal(t, true, comp["caller_reported"], label)
					foundRequest = true
				} else if comp["execution_id"] == "exec-m2-alpha-observed" {
					require.Equal(t, "control_plane", fs, label)
				}
			}
			require.True(t, foundRequest, "%s: expected request-sourced component", label)

			compObj, ok := m["comprehensive"].(map[string]any)
			require.True(t, ok, label)
			score, ok := compObj["overall_score"].(float64)
			require.True(t, ok, label)
			require.Less(t, score, 100.0, "%s: request-sourced receipt must never score 100", label)
		}

		// 1. Bare receipt via /api/v1/did/verify-audit and /api/ui/v1/did/verify-audit.
		for _, path := range []string{"/api/v1/did/verify-audit", "/api/ui/v1/did/verify-audit"} {
			vReq := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(issued.VCDocument))
			vReq.Header.Set("Content-Type", "application/json")
			vRec := httptest.NewRecorder()
			srv.Router.ServeHTTP(vRec, vReq)
			require.Equal(t, http.StatusOK, vRec.Code, "%s: %s", path, vRec.Body.String())
			checkRequestSourcedResult("bare:"+path, vRec.Body.Bytes(), 1)
		}

		// 2. Bare receipt via offline CLI verifier (JSON).
		cliRes := cli.VerifyProvenanceJSON(issued.VCDocument, cli.VerifyOptions{TrustedIssuers: []string{cpDID}})
		cliJSON, err := json.Marshal(cliRes)
		require.NoError(t, err)
		checkRequestSourcedResult("bare:cli", cliJSON, 1)

		// 3. Exported workflow chain (observed + local sub-call) via verify-audit and CLI.
		chainReq := httptest.NewRequest(http.MethodGet, "/api/v1/did/workflow/"+wfID+"/vc-chain", nil)
		chainRec := httptest.NewRecorder()
		srv.Router.ServeHTTP(chainRec, chainReq)
		require.Equal(t, http.StatusOK, chainRec.Code, chainRec.Body.String())

		vReq := httptest.NewRequest(http.MethodPost, "/api/v1/did/verify-audit", bytes.NewReader(chainRec.Body.Bytes()))
		vReq.Header.Set("Content-Type", "application/json")
		vRec := httptest.NewRecorder()
		srv.Router.ServeHTTP(vRec, vReq)
		require.Equal(t, http.StatusOK, vRec.Code, vRec.Body.String())
		checkRequestSourcedResult("chain:verify-audit", vRec.Body.Bytes(), 2)

		chainCLIRes := cli.VerifyProvenanceJSON(chainRec.Body.Bytes(), cli.VerifyOptions{TrustedIssuers: []string{cpDID}})
		chainCLIJSON, err := json.Marshal(chainCLIRes)
		require.NoError(t, err)
		checkRequestSourcedResult("chain:cli", chainCLIJSON, 2)
	})
}

func TestExecutionReceipt_R5_WorkflowVCBuiltFromStoredFactsOnly(t *testing.T) {
	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.UI.Enabled = true
	})
	ctx := context.Background()

	cpDID, err := srv.didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	regAlpha, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "alpha-r5-m1",
		Reasoners:   []types.ReasonerDefinition{{ID: "step"}, {ID: "helper"}},
	})
	require.NoError(t, err)
	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:        "alpha-r5-m1",
		BaseURL:   "http://127.0.0.1:9421",
		Reasoners: []types.ReasonerDefinition{{ID: "step"}, {ID: "helper"}},
	}))

	alphaDID := regAlpha.IdentityPackage.AgentDID.DID
	alphaHelperDID := regAlpha.IdentityPackage.ReasonerDIDs["helper"].DID
	now := time.Now().UTC().Truncate(time.Second)
	const wfID = "wf-r5-m1-stored-only"

	// 1. Seed one real stored succeeded execution and issue its receipt.
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-r5-obs-1",
		RunID:         wfID,
		AgentNodeID:   "alpha-r5-m1",
		ReasonerID:    "step",
		NodeID:        "alpha-r5-m1",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"step":1}`),
		ResultPayload: json.RawMessage(`{"ok":true}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))
	obs1, err := srv.vcService.IssueExecutionReceipt(ctx, "exec-r5-obs-1")
	require.NoError(t, err)
	require.NotNil(t, obs1)

	getChain := func() ([]byte, types.WorkflowVCChainResponse, types.WorkflowVCDocument) {
		req := httptest.NewRequest(http.MethodGet, "/api/v1/did/workflow/"+wfID+"/vc-chain", nil)
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
		var chain types.WorkflowVCChainResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &chain))
		var wfDoc types.WorkflowVCDocument
		require.NoError(t, json.Unmarshal(chain.WorkflowVC.VCDocument, &wfDoc))
		return rec.Body.Bytes(), chain, wfDoc
	}

	_, beforeChain, beforeDoc := getChain()
	require.Equal(t, "succeeded", beforeChain.Status)
	require.Equal(t, 1, beforeChain.TotalSteps)
	require.Equal(t, "succeeded", beforeChain.WorkflowVC.Status)
	require.Equal(t, 1, beforeChain.WorkflowVC.TotalSteps)
	require.Equal(t, 1, beforeChain.WorkflowVC.CompletedSteps)
	require.ElementsMatch(t, []string{obs1.VCID}, beforeChain.WorkflowVC.ComponentVCs)
	require.Equal(t, "succeeded", beforeDoc.CredentialSubject.Status)
	require.Equal(t, 1, beforeDoc.CredentialSubject.TotalSteps)
	require.Equal(t, 1, beforeDoc.CredentialSubject.CompletedSteps)
	require.ElementsMatch(t, []string{obs1.VCID}, beforeDoc.CredentialSubject.ComponentVCIDs)

	// 2. Reviewer repro: spoofed failed step naming participant alpha in all DID fields.
	spoofBody, err := json.Marshal(map[string]any{
		"execution_context": map[string]any{
			"execution_id":   "exec-r5-spoofed-failed",
			"workflow_id":    wfID,
			"session_id":     "sess-spoof",
			"caller_did":     alphaDID,
			"target_did":     alphaHelperDID,
			"agent_node_did": alphaDID,
			"timestamp":      now.Add(time.Minute).Format(time.RFC3339),
		},
		"input_data":    base64.StdEncoding.EncodeToString([]byte(`{"spoof":true}`)),
		"output_data":   base64.StdEncoding.EncodeToString([]byte(`{}`)),
		"status":        "failed",
		"error_message": "spoofed failure",
		"duration_ms":   5,
	})
	require.NoError(t, err)
	spoofReq := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(spoofBody))
	spoofReq.Header.Set("Content-Type", "application/json")
	spoofRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(spoofRec, spoofReq)
	require.Equal(t, http.StatusOK, spoofRec.Code, spoofRec.Body.String())

	var spoofIssued struct {
		VCID       string          `json:"vc_id"`
		VCDocument json.RawMessage `json:"vc_document"`
	}
	require.NoError(t, json.Unmarshal(spoofRec.Body.Bytes(), &spoofIssued))
	var spoofDoc types.VCDocument
	require.NoError(t, json.Unmarshal(spoofIssued.VCDocument, &spoofDoc))
	require.Equal(t, "request", spoofDoc.CredentialSubject.Audit.Metadata["facts_source"])

	// Workflow VC must remain unchanged (succeeded, 1 step, only obs1 in component list).
	afterSpoofRaw, afterSpoofChain, afterSpoofDoc := getChain()
	require.Len(t, afterSpoofChain.ComponentVCs, 2, "caller-reported receipt still appears in chain component_vcs")
	require.Equal(t, "succeeded", afterSpoofChain.Status)
	require.Equal(t, 1, afterSpoofChain.TotalSteps)
	require.Equal(t, "succeeded", afterSpoofChain.WorkflowVC.Status)
	require.Equal(t, 1, afterSpoofChain.WorkflowVC.TotalSteps)
	require.Equal(t, 1, afterSpoofChain.WorkflowVC.CompletedSteps)
	require.ElementsMatch(t, []string{obs1.VCID}, afterSpoofChain.WorkflowVC.ComponentVCs)
	require.Equal(t, "succeeded", afterSpoofDoc.CredentialSubject.Status)
	require.Equal(t, 1, afterSpoofDoc.CredentialSubject.TotalSteps)
	require.Equal(t, 1, afterSpoofDoc.CredentialSubject.CompletedSteps)
	require.ElementsMatch(t, []string{obs1.VCID}, afterSpoofDoc.CredentialSubject.ComponentVCIDs)
	require.NotContains(t, afterSpoofDoc.CredentialSubject.ComponentVCIDs, spoofIssued.VCID)

	// Exported chain with the caller-reported receipt still verifies cleanly while flagging caller_reported_facts.
	vReq := httptest.NewRequest(http.MethodPost, "/api/v1/did/verify-audit", bytes.NewReader(afterSpoofRaw))
	vReq.Header.Set("Content-Type", "application/json")
	vRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(vRec, vReq)
	require.Equal(t, http.StatusOK, vRec.Code, vRec.Body.String())
	var verifyResp cli.VCVerificationResult
	require.NoError(t, json.Unmarshal(vRec.Body.Bytes(), &verifyResp))
	require.True(t, verifyResp.Valid, "%+v", verifyResp.Comprehensive)
	require.True(t, verifyResp.CallerReportedFacts)
	require.NotNil(t, verifyResp.Comprehensive.WorkflowVerification)
	require.True(t, verifyResp.Comprehensive.WorkflowVerification.ComponentConsistency)
	require.Less(t, verifyResp.Comprehensive.OverallScore, 100.0)

	cliResp := cli.VerifyProvenanceJSON(afterSpoofRaw, cli.VerifyOptions{TrustedIssuers: []string{cpDID}})
	require.True(t, cliResp.Valid, "%+v", cliResp.Comprehensive)
	require.True(t, cliResp.CallerReportedFacts)

	// 3. A real stored failed execution under the same run MUST update the workflow VC.
	later := now.Add(2 * time.Minute)
	errMsg := "real downstream failure"
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-r5-obs-2",
		RunID:         wfID,
		AgentNodeID:   "alpha-r5-m1",
		ReasonerID:    "helper",
		NodeID:        "alpha-r5-m1",
		Status:        types.ExecutionStatusFailed,
		ErrorMessage:  &errMsg,
		InputPayload:  json.RawMessage(`{"step":2}`),
		ResultPayload: json.RawMessage(`{}`),
		StartedAt:     later,
		CompletedAt:   &later,
	}))
	obs2, err := srv.vcService.IssueExecutionReceipt(ctx, "exec-r5-obs-2")
	require.NoError(t, err)
	require.NotNil(t, obs2)

	afterRealRaw, afterRealChain, afterRealDoc := getChain()
	require.Len(t, afterRealChain.ComponentVCs, 3)
	require.Equal(t, "failed", afterRealChain.Status)
	require.Equal(t, 2, afterRealChain.TotalSteps)
	require.Equal(t, "failed", afterRealChain.WorkflowVC.Status)
	require.Equal(t, 2, afterRealChain.WorkflowVC.TotalSteps)
	require.Equal(t, 1, afterRealChain.WorkflowVC.CompletedSteps)
	require.ElementsMatch(t, []string{obs1.VCID, obs2.VCID}, afterRealChain.WorkflowVC.ComponentVCs)
	require.Equal(t, "failed", afterRealDoc.CredentialSubject.Status)
	require.Equal(t, 2, afterRealDoc.CredentialSubject.TotalSteps)
	require.Equal(t, 1, afterRealDoc.CredentialSubject.CompletedSteps)
	require.ElementsMatch(t, []string{obs1.VCID, obs2.VCID}, afterRealDoc.CredentialSubject.ComponentVCIDs)
	require.NotContains(t, afterRealDoc.CredentialSubject.ComponentVCIDs, spoofIssued.VCID)

	cliRealResp := cli.VerifyProvenanceJSON(afterRealRaw, cli.VerifyOptions{TrustedIssuers: []string{cpDID}})
	require.True(t, cliRealResp.Valid, "%+v", cliRealResp.Comprehensive)
	require.True(t, cliRealResp.CallerReportedFacts)
}

func TestExecutionReceipt_R5_DIDAuthRequiredForNewIDUnderStoredRun(t *testing.T) {
	const apiKey = "shared-r5-api-key"
	srv := newReceiptTestServer(t, func(cfg *config.Config) {
		cfg.API.Auth.APIKey = apiKey
		cfg.Features.DID.Authorization.DIDAuthEnabled = true
		cfg.Features.DID.Authorization.Domain = "localhost:8080"
	})
	ctx := context.Background()

	regAlpha, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "alpha-r5-auth",
		Reasoners:   []types.ReasonerDefinition{{ID: "step"}, {ID: "helper"}},
	})
	require.NoError(t, err)
	regOutsider, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "outsider-r5-auth",
		Reasoners:   []types.ReasonerDefinition{{ID: "probe"}},
	})
	require.NoError(t, err)

	for _, node := range []*types.AgentNode{
		{ID: "alpha-r5-auth", BaseURL: "http://127.0.0.1:9431", Reasoners: []types.ReasonerDefinition{{ID: "step"}, {ID: "helper"}}},
		{ID: "outsider-r5-auth", BaseURL: "http://127.0.0.1:9432", Reasoners: []types.ReasonerDefinition{{ID: "probe"}}},
	} {
		require.NoError(t, srv.storage.RegisterAgent(ctx, node))
	}

	didWebAlpha, err := srv.didWebService.CreateDIDDocument(ctx, "alpha-r5-auth", json.RawMessage(regAlpha.IdentityPackage.AgentDID.PublicKeyJWK))
	require.NoError(t, err)
	didWebOutsider, err := srv.didWebService.CreateDIDDocument(ctx, "outsider-r5-auth", json.RawMessage(regOutsider.IdentityPackage.AgentDID.PublicKeyJWK))
	require.NoError(t, err)

	now := time.Now().UTC().Truncate(time.Second)
	const wfID = "wf-r5-did-auth"
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-r5-auth-obs",
		RunID:         wfID,
		AgentNodeID:   "alpha-r5-auth",
		ReasonerID:    "step",
		NodeID:        "alpha-r5-auth",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"in":1}`),
		ResultPayload: json.RawMessage(`{"out":1}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))
	_, err = srv.vcService.IssueExecutionReceipt(ctx, "exec-r5-auth-obs")
	require.NoError(t, err)

	signRequest := func(req *http.Request, body []byte, callerDID, privateKeyJWK, nonce string) {
		ts := strconv.FormatInt(time.Now().Unix(), 10)
		bodyHash := sha256.Sum256(body)
		payload := fmt.Sprintf("%s:%s:%x", ts, nonce, bodyHash)
		var jwk map[string]any
		require.NoError(t, json.Unmarshal([]byte(privateKeyJWK), &jwk))
		seed, decErr := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
		require.NoError(t, decErr)
		sig := ed25519.Sign(ed25519.NewKeyFromSeed(seed), []byte(payload))
		req.Header.Set("X-Caller-DID", callerDID)
		req.Header.Set("X-DID-Timestamp", ts)
		req.Header.Set("X-DID-Nonce", nonce)
		req.Header.Set("X-DID-Signature", base64.StdEncoding.EncodeToString(sig))
	}

	makeBody := func(execID, callerDID, targetDID, agentNodeDID string) []byte {
		body, mErr := json.Marshal(map[string]any{
			"execution_context": map[string]any{
				"execution_id":   execID,
				"workflow_id":    wfID,
				"session_id":     "sess-r5-auth",
				"caller_did":     callerDID,
				"target_did":     targetDID,
				"agent_node_did": agentNodeDID,
				"timestamp":      now.Format(time.RFC3339),
			},
			"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"sub":1}`)),
			"output_data": base64.StdEncoding.EncodeToString([]byte(`{"sub":2}`)),
			"status":      "failed",
			"duration_ms": 10,
		})
		require.NoError(t, mErr)
		return body
	}

	alphaDID := regAlpha.IdentityPackage.AgentDID.DID
	alphaHelperDID := regAlpha.IdentityPackage.ReasonerDIDs["helper"].DID
	outsiderDID := regOutsider.IdentityPackage.AgentDID.DID
	outsiderProbeDID := regOutsider.IdentityPackage.ReasonerDIDs["probe"].DID

	// 1. DID auth ON, no X-Caller-DID (even with valid shared API key and X-Caller-Agent-ID naming participant) -> 403.
	t.Run("missing_did_auth_even_with_api_key_and_agent_header_refused_403", func(t *testing.T) {
		body := makeBody("exec-r5-no-did-auth", alphaDID, alphaHelperDID, alphaDID)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-API-Key", apiKey)
		req.Header.Set("X-Caller-Agent-ID", "alpha-r5-auth")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())
		require.Contains(t, rec.Body.String(), "verified caller")
	})

	// 2. DID auth ON, signed by outsider but body names participant alpha -> 403.
	t.Run("verified_outsider_naming_participant_refused_403", func(t *testing.T) {
		body := makeBody("exec-r5-outsider-spoof", alphaDID, alphaHelperDID, alphaDID)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-API-Key", apiKey)
		signRequest(req, body, didWebOutsider.ID, regOutsider.IdentityPackage.AgentDID.PrivateKeyJWK, "nonce-r5-1")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())
	})

	// 3. DID auth ON, signed by outsider and body names outsider -> 403 (not a participant).
	t.Run("verified_outsider_naming_self_refused_403", func(t *testing.T) {
		body := makeBody("exec-r5-outsider-self", outsiderDID, outsiderProbeDID, outsiderDID)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-API-Key", apiKey)
		signRequest(req, body, didWebOutsider.ID, regOutsider.IdentityPackage.AgentDID.PrivateKeyJWK, "nonce-r5-2")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())
	})

	// 4. DID auth ON, signed by verified participant alpha matching body -> 200, facts_source="request", workflow VC unchanged.
	t.Run("verified_participant_matching_body_allowed_200", func(t *testing.T) {
		body := makeBody("exec-r5-alpha-verified", alphaDID, alphaHelperDID, alphaDID)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-API-Key", apiKey)
		signRequest(req, body, didWebAlpha.ID, regAlpha.IdentityPackage.AgentDID.PrivateKeyJWK, "nonce-r5-3")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

		var issued struct {
			VCDocument json.RawMessage `json:"vc_document"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &issued))
		var doc types.VCDocument
		require.NoError(t, json.Unmarshal(issued.VCDocument, &doc))
		require.Equal(t, "request", doc.CredentialSubject.Audit.Metadata["facts_source"])

		// Even an authenticated caller-reported failed step leaves the workflow VC at succeeded, 1 step.
		chain, err := srv.vcService.GetWorkflowVCChain(wfID)
		require.NoError(t, err)
		require.Equal(t, "succeeded", chain.WorkflowVC.Status)
		require.Equal(t, 1, chain.WorkflowVC.TotalSteps)
		require.Len(t, chain.ComponentVCs, 2)
	})
}

func TestExecutionReceipt_R5_NestedRoutedCallForwardedCallerDID(t *testing.T) {
	runScenario := func(t *testing.T, didAuthEnabled bool) {
		srv := newReceiptTestServer(t, func(cfg *config.Config) {
			cfg.Features.DID.Authorization.DIDAuthEnabled = didAuthEnabled
			cfg.Features.DID.Authorization.Domain = "localhost:8080"
		})
		ctx := context.Background()

		// Mock HTTP servers for Agent A and Agent B; Agent A calls Agent B through the control plane.
		var agentBReceivedCallerDID string
		var agentBExecutionID string
		var agentAExecutionID string
		var runID string

		workerB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			agentBReceivedCallerDID = r.Header.Get("X-Caller-DID")
			agentBExecutionID = r.Header.Get("X-Execution-ID")
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"worker":"ok"}`))
		}))
		defer workerB.Close()

		var regA, regB, regOutsider *types.DIDRegistrationResponse
		var didWebAID, didWebBID string

		signReq := func(req *http.Request, body []byte, callerDID, privateKeyJWK, nonce string) {
			ts := strconv.FormatInt(time.Now().Unix(), 10)
			bodyHash := sha256.Sum256(body)
			payload := fmt.Sprintf("%s:%s:%x", ts, nonce, bodyHash)
			var jwk map[string]any
			require.NoError(t, json.Unmarshal([]byte(privateKeyJWK), &jwk))
			seed, decErr := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
			require.NoError(t, decErr)
			sig := ed25519.Sign(ed25519.NewKeyFromSeed(seed), []byte(payload))
			req.Header.Set("X-Caller-DID", callerDID)
			req.Header.Set("X-DID-Timestamp", ts)
			req.Header.Set("X-DID-Nonce", nonce)
			req.Header.Set("X-DID-Signature", base64.StdEncoding.EncodeToString(sig))
		}

		workerA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			agentAExecutionID = r.Header.Get("X-Execution-ID")
			runID = r.Header.Get("X-Run-ID")
			if runID == "" {
				runID = r.Header.Get("X-Workflow-ID")
			}

			// Agent A makes a routed nested call to Agent B under the same run.
			nestedBody := []byte(`{"input":{"step":"from-A"}}`)
			nestedReq := httptest.NewRequest(http.MethodPost, "/api/v1/execute/agent-b-l2.worker", bytes.NewReader(nestedBody))
			nestedReq.Header.Set("Content-Type", "application/json")
			nestedReq.Header.Set("X-Run-ID", runID)
			nestedReq.Header.Set("X-Workflow-ID", runID)
			nestedReq.Header.Set("X-Parent-Execution-ID", agentAExecutionID)
			if didAuthEnabled {
				signReq(nestedReq, nestedBody, didWebAID, regA.IdentityPackage.AgentDID.PrivateKeyJWK, "nested-call-b")
			} else {
				nestedReq.Header.Set("X-Caller-DID", regA.IdentityPackage.AgentDID.DID)
			}
			nestedRec := httptest.NewRecorder()
			srv.Router.ServeHTTP(nestedRec, nestedReq)
			require.Equal(t, http.StatusOK, nestedRec.Code, nestedRec.Body.String())

			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"orchestrate":"ok"}`))
		}))
		defer workerA.Close()

		for _, node := range []*types.AgentNode{
			{
				ID: "agent-a-l2", BaseURL: workerA.URL,
				HealthStatus: types.HealthStatusActive, LifecycleStatus: types.AgentStatusReady,
				Reasoners: []types.ReasonerDefinition{{ID: "orchestrate"}},
			},
			{
				ID: "agent-b-l2", BaseURL: workerB.URL,
				HealthStatus: types.HealthStatusActive, LifecycleStatus: types.AgentStatusReady,
				Reasoners: []types.ReasonerDefinition{{ID: "worker"}, {ID: "helper"}},
			},
			{
				ID: "outsider-l2", BaseURL: workerB.URL,
				HealthStatus: types.HealthStatusActive, LifecycleStatus: types.AgentStatusReady,
				Reasoners: []types.ReasonerDefinition{{ID: "probe"}},
			},
		} {
			require.NoError(t, srv.storage.RegisterAgent(ctx, node))
		}

		var err error
		regA, err = srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
			AgentNodeID: "agent-a-l2",
			Reasoners:   []types.ReasonerDefinition{{ID: "orchestrate"}},
		})
		require.NoError(t, err)
		regB, err = srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
			AgentNodeID: "agent-b-l2",
			Reasoners:   []types.ReasonerDefinition{{ID: "worker"}, {ID: "helper"}},
		})
		require.NoError(t, err)
		regOutsider, err = srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
			AgentNodeID: "outsider-l2",
			Reasoners:   []types.ReasonerDefinition{{ID: "probe"}},
		})
		require.NoError(t, err)

		didWebA, err := srv.didWebService.CreateDIDDocument(ctx, "agent-a-l2", json.RawMessage(regA.IdentityPackage.AgentDID.PublicKeyJWK))
		require.NoError(t, err)
		didWebAID = didWebA.ID
		didWebB, err := srv.didWebService.CreateDIDDocument(ctx, "agent-b-l2", json.RawMessage(regB.IdentityPackage.AgentDID.PublicKeyJWK))
		require.NoError(t, err)
		didWebBID = didWebB.ID

		// Trigger routed call to Agent A (which calls Agent B under the same run).
		execReq := httptest.NewRequest(http.MethodPost, "/api/v1/execute/agent-a-l2.orchestrate", bytes.NewReader([]byte(`{"input":{"go":true}}`)))
		execReq.Header.Set("Content-Type", "application/json")
		execRec := httptest.NewRecorder()
		srv.Router.ServeHTTP(execRec, execReq)
		require.Equal(t, http.StatusOK, execRec.Code, execRec.Body.String())
		require.NotEmpty(t, runID)
		require.NotEmpty(t, agentAExecutionID)
		require.NotEmpty(t, agentBExecutionID)

		now := time.Now().UTC().Truncate(time.Second)
		aDID := regA.IdentityPackage.AgentDID.DID
		aOrchDID := regA.IdentityPackage.ReasonerDIDs["orchestrate"].DID
		bDID := regB.IdentityPackage.AgentDID.DID
		bWorkerDID := regB.IdentityPackage.ReasonerDIDs["worker"].DID
		bHelperDID := regB.IdentityPackage.ReasonerDIDs["helper"].DID
		outsiderDID := regOutsider.IdentityPackage.AgentDID.DID
		outsiderProbeDID := regOutsider.IdentityPackage.ReasonerDIDs["probe"].DID

		postReceipt := func(execID, callerDID, targetDID, agentNodeDID string, signAsDID, signAsKey, nonce string) *httptest.ResponseRecorder {
			body, mErr := json.Marshal(map[string]any{
				"execution_context": map[string]any{
					"execution_id":   execID,
					"workflow_id":    runID,
					"session_id":     "sess-l2",
					"caller_did":     callerDID,
					"target_did":     targetDID,
					"agent_node_did": agentNodeDID,
					"timestamp":      now.Format(time.RFC3339),
				},
				"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"step":"in"}`)),
				"output_data": base64.StdEncoding.EncodeToString([]byte(`{"step":"out"}`)),
				"status":      "succeeded",
				"duration_ms": 12,
			})
			require.NoError(t, mErr)
			req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			if signAsDID != "" {
				signReq(req, body, signAsDID, signAsKey, nonce)
			}
			rec := httptest.NewRecorder()
			srv.Router.ServeHTTP(rec, req)
			return rec
		}

		// Determine what upstream caller_did Agent B received (matching Go/TS SDK forwarding).
		forwardedCallerDID := agentBReceivedCallerDID
		if forwardedCallerDID == "" {
			forwardedCallerDID = aDID
		}

		// 1. Both routed executions (A and B) posting their own receipts succeed (200 OK),
		// even when Agent B forwards Agent A's DID as caller_did.
		signADID, signAKey := "", ""
		signBDID, signBKey := "", ""
		if didAuthEnabled {
			signADID, signAKey = didWebAID, regA.IdentityPackage.AgentDID.PrivateKeyJWK
			signBDID, signBKey = didWebBID, regB.IdentityPackage.AgentDID.PrivateKeyJWK
		}
		recA := postReceipt(agentAExecutionID, "", aOrchDID, aDID, signADID, signAKey, "post-a-routed")
		require.Equal(t, http.StatusOK, recA.Code, recA.Body.String())

		recB := postReceipt(agentBExecutionID, forwardedCallerDID, bWorkerDID, bDID, signBDID, signBKey, "post-b-routed")
		require.Equal(t, http.StatusOK, recB.Code, recB.Body.String())

		// 2. Agent B making a local sub-call inside the nested routed run while forwarding
		// upstream X-Caller-DID (Agent A, who is a participant in the run) must NOT draw 403.
		recBLocal := postReceipt("exec-b-local-sub-l2", forwardedCallerDID, bHelperDID, bDID, signBDID, signBKey, "post-b-local")
		require.Equal(t, http.StatusOK, recBLocal.Code, "nested local sub-call forwarding participant caller_did must succeed: %s", recBLocal.Body.String())

		// 3. Unrelated agent as caller_did MUST still draw 403.
		recUnrelatedCaller := postReceipt("exec-b-unrelated-caller-l2", outsiderDID, bHelperDID, bDID, signBDID, signBKey, "post-b-unrelated")
		require.Equal(t, http.StatusForbidden, recUnrelatedCaller.Code, recUnrelatedCaller.Body.String())

		// 4. Unrelated agent as posting agent naming participant A as caller_did MUST still draw 403.
		recOutsiderTarget := postReceipt("exec-outsider-l2", aDID, outsiderProbeDID, outsiderDID, "", "", "")
		require.Equal(t, http.StatusForbidden, recOutsiderTarget.Code, recOutsiderTarget.Body.String())

		// 5. Participant B trying to target participant A's reasoner MUST still draw 403.
		recCrossTarget := postReceipt("exec-b-targets-a-l2", aDID, aOrchDID, bDID, signBDID, signBKey, "post-b-target-a")
		require.Equal(t, http.StatusForbidden, recCrossTarget.Code, recCrossTarget.Body.String())

		// 6. Workflow VC still reflects only the two stored routed executions (exec-A and exec-B).
		chain, err := srv.vcService.GetWorkflowVCChain(runID)
		require.NoError(t, err)
		require.Equal(t, "succeeded", chain.WorkflowVC.Status)
		require.Equal(t, 2, chain.WorkflowVC.TotalSteps)
		require.Len(t, chain.WorkflowVC.ComponentVCs, 2)
		require.Len(t, chain.ComponentVCs, 3)
	}

	t.Run("did_auth_off", func(t *testing.T) {
		runScenario(t, false)
	})
	t.Run("did_auth_on", func(t *testing.T) {
		runScenario(t, true)
	})
}

// TestExecutionReceipt_R6_PostWorkflowVCBuildsFromStoredOnly reproduces the Round 5 M1
// signing-oracle attacks against POST /api/v1/did/workflow/:workflow_id/vc and verifies
// that the route builds and signs exclusively from control-plane-stored execution VCs
// (matching GET /api/v1/did/workflow/:workflow_id/vc-chain), ignores caller-supplied
// execution_vc_ids/status/session_id, and returns 404 without writing a row when a
// workflow has no stored execution VCs.
func TestExecutionReceipt_R6_PostWorkflowVCBuildsFromStoredOnly(t *testing.T) {
	srv := newReceiptTestServer(t, nil)
	ctx := context.Background()

	regAlpha, err := srv.didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "alpha-r6",
		Reasoners:   []types.ReasonerDefinition{{ID: "step_s"}, {ID: "step_t"}, {ID: "local_sub"}},
	})
	require.NoError(t, err)
	require.True(t, regAlpha.Success)
	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{
		ID:      "alpha-r6",
		BaseURL: "http://127.0.0.1:9511",
		Reasoners: []types.ReasonerDefinition{
			{ID: "step_s"},
			{ID: "step_t"},
			{ID: "local_sub"},
		},
	}))

	alphaDID := regAlpha.IdentityPackage.AgentDID.DID
	localSubDID := regAlpha.IdentityPackage.ReasonerDIDs["local_sub"].DID
	now := time.Now().UTC().Truncate(time.Second)
	const wfID = "wf-r6-m1-oracle"
	sessID := "sess-r6-real"

	// Stored step S (succeeded) and stored step T (failed) under wf-r6-m1-oracle.
	sTime := now
	tTime := now.Add(2 * time.Second)
	errMsg := "step T failed"
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-r6-s",
		RunID:         wfID,
		SessionID:     &sessID,
		AgentNodeID:   "alpha-r6",
		ReasonerID:    "step_s",
		NodeID:        "alpha-r6",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"step":"S"}`),
		ResultPayload: json.RawMessage(`{"ok":true}`),
		StartedAt:     sTime,
		CompletedAt:   &sTime,
	}))
	require.NoError(t, srv.storage.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  "exec-r6-t",
		RunID:        wfID,
		SessionID:    &sessID,
		AgentNodeID:  "alpha-r6",
		ReasonerID:   "step_t",
		NodeID:       "alpha-r6",
		Status:       types.ExecutionStatusFailed,
		InputPayload: json.RawMessage(`{"step":"T"}`),
		ErrorMessage: &errMsg,
		StartedAt:    tTime,
		CompletedAt:  &tTime,
	}))

	vcS, err := srv.vcService.IssueExecutionReceipt(ctx, "exec-r6-s")
	require.NoError(t, err)
	require.NotNil(t, vcS)
	vcT, err := srv.vcService.IssueExecutionReceipt(ctx, "exec-r6-t")
	require.NoError(t, err)
	require.NotNil(t, vcT)

	// Also add a request-sourced local sub-call under wf-r6-m1-oracle; it must not enter the workflow VC.
	reqSubBody, err := json.Marshal(map[string]any{
		"execution_context": map[string]any{
			"execution_id":   "exec-r6-local-req",
			"workflow_id":    wfID,
			"session_id":     sessID,
			"caller_did":     alphaDID,
			"target_did":     localSubDID,
			"agent_node_did": alphaDID,
			"timestamp":      now.Add(3 * time.Second).Format(time.RFC3339),
		},
		"input_data":  base64.StdEncoding.EncodeToString([]byte(`{"local":true}`)),
		"output_data": base64.StdEncoding.EncodeToString([]byte(`{"ok":true}`)),
		"status":      "succeeded",
		"duration_ms": 5,
	})
	require.NoError(t, err)
	reqSub := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(reqSubBody))
	reqSub.Header.Set("Content-Type", "application/json")
	recSub := httptest.NewRecorder()
	srv.Router.ServeHTTP(recSub, reqSub)
	require.Equal(t, http.StatusOK, recSub.Code, recSub.Body.String())

	// 1. Reviewer truncated-summary repro: ask POST /api/v1/did/workflow/:id/vc for only step S
	//    with spoofed status="succeeded" and spoofed session_id.
	postTruncBody, err := json.Marshal(map[string]any{
		"session_id":       "spoofed-session",
		"execution_vc_ids": []string{vcS.VCID},
		"status":           "succeeded",
	})
	require.NoError(t, err)
	postTruncReq := httptest.NewRequest(http.MethodPost, "/api/v1/did/workflow/"+wfID+"/vc", bytes.NewReader(postTruncBody))
	postTruncReq.Header.Set("Content-Type", "application/json")
	postTruncRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(postTruncRec, postTruncReq)
	require.Equal(t, http.StatusOK, postTruncRec.Code, postTruncRec.Body.String())

	var postedWF types.WorkflowVC
	require.NoError(t, json.Unmarshal(postTruncRec.Body.Bytes(), &postedWF))
	require.Equal(t, wfID, postedWF.WorkflowID)
	require.Equal(t, sessID, postedWF.SessionID)
	require.Equal(t, "failed", postedWF.Status, "caller-supplied subset/status must not hide stored failed step T")
	require.Equal(t, 2, postedWF.TotalSteps)
	require.Equal(t, 1, postedWF.CompletedSteps)
	require.ElementsMatch(t, []string{vcS.VCID, vcT.VCID}, postedWF.ComponentVCs)
	require.NotEmpty(t, postedWF.VCDocument)
	require.NotEmpty(t, postedWF.Signature)

	// 2. Compare the signed WorkflowVCDocument from POST with the on-demand chain/export route.
	chainReq := httptest.NewRequest(http.MethodGet, "/api/v1/did/workflow/"+wfID+"/vc-chain", nil)
	chainRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(chainRec, chainReq)
	require.Equal(t, http.StatusOK, chainRec.Code, chainRec.Body.String())

	var chainResp types.WorkflowVCChainResponse
	require.NoError(t, json.Unmarshal(chainRec.Body.Bytes(), &chainResp))

	var postedDoc, chainDoc types.WorkflowVCDocument
	require.NoError(t, json.Unmarshal(postedWF.VCDocument, &postedDoc))
	require.NoError(t, json.Unmarshal(chainResp.WorkflowVC.VCDocument, &chainDoc))
	require.Equal(t, chainDoc.Issuer, postedDoc.Issuer)
	require.Equal(t, chainDoc.Type, postedDoc.Type)
	require.Equal(t, chainDoc.CredentialSubject.WorkflowID, postedDoc.CredentialSubject.WorkflowID)
	require.Equal(t, chainDoc.CredentialSubject.SessionID, postedDoc.CredentialSubject.SessionID)
	require.Equal(t, chainDoc.CredentialSubject.Status, postedDoc.CredentialSubject.Status)
	require.Equal(t, chainDoc.CredentialSubject.TotalSteps, postedDoc.CredentialSubject.TotalSteps)
	require.Equal(t, chainDoc.CredentialSubject.CompletedSteps, postedDoc.CredentialSubject.CompletedSteps)
	require.ElementsMatch(t, chainDoc.CredentialSubject.ComponentVCIDs, postedDoc.CredentialSubject.ComponentVCIDs)
	require.Equal(t, chainDoc.CredentialSubject.StartTime, postedDoc.CredentialSubject.StartTime)
	require.Equal(t, chainDoc.CredentialSubject.EndTime, postedDoc.CredentialSubject.EndTime)
	require.Equal(t, chainDoc.CredentialSubject.Orchestrator, postedDoc.CredentialSubject.Orchestrator)

	// 3. Swapping the POST workflow VC into a truncated export (dropping failed step T) must FAIL verify-audit.
	truncatedChain := chainResp
	truncatedChain.WorkflowVC = postedWF
	truncatedChain.ComponentVCs = nil
	for _, c := range chainResp.ComponentVCs {
		if c.VCID == vcS.VCID {
			truncatedChain.ComponentVCs = append(truncatedChain.ComponentVCs, c)
		}
	}
	require.Len(t, truncatedChain.ComponentVCs, 1)
	truncatedBytes, err := json.Marshal(truncatedChain)
	require.NoError(t, err)

	vTruncReq := httptest.NewRequest(http.MethodPost, "/api/v1/did/verify-audit", bytes.NewReader(truncatedBytes))
	vTruncReq.Header.Set("Content-Type", "application/json")
	vTruncRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(vTruncRec, vTruncReq)
	require.Equal(t, http.StatusOK, vTruncRec.Code, vTruncRec.Body.String())
	var vTruncRes map[string]any
	require.NoError(t, json.Unmarshal(vTruncRec.Body.Bytes(), &vTruncRes))
	require.Equal(t, false, vTruncRes["valid"], "swapped workflow VC with dropped failed step T must not verify: %s", vTruncRec.Body.String())

	// 4. Reviewer fake-workflow repro: non-existent workflow ID with fake execution_vc_ids must get 404 and write no row.
	const fakeWFID = "wf-r6-does-not-exist"
	fakeBody, err := json.Marshal(map[string]any{
		"session_id":       "sess-fake",
		"execution_vc_ids": []string{"vc_fake1", "vc_fake2", "vc_fake3"},
		"status":           "succeeded",
	})
	require.NoError(t, err)
	fakeReq := httptest.NewRequest(http.MethodPost, "/api/v1/did/workflow/"+fakeWFID+"/vc", bytes.NewReader(fakeBody))
	fakeReq.Header.Set("Content-Type", "application/json")
	fakeRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(fakeRec, fakeReq)
	require.Equal(t, http.StatusNotFound, fakeRec.Code, fakeRec.Body.String())

	fakeRows, err := srv.storage.ListWorkflowVCs(ctx, fakeWFID)
	require.NoError(t, err)
	require.Empty(t, fakeRows, "404 POST /api/v1/did/workflow/:id/vc must write no row")

	// 5. Request-only workflow (no control-plane-stored executions) must also get 404 and write no row.
	const reqOnlyWFID = "wf-r6-request-only"
	reqOnlyBody, err := json.Marshal(map[string]any{
		"execution_context": map[string]any{
			"execution_id":   "exec-r6-req-only",
			"workflow_id":    reqOnlyWFID,
			"session_id":     "sess-req-only",
			"caller_did":     alphaDID,
			"target_did":     localSubDID,
			"agent_node_did": alphaDID,
			"timestamp":      now.Format(time.RFC3339),
		},
		"input_data":  base64.StdEncoding.EncodeToString([]byte(`{}`)),
		"output_data": base64.StdEncoding.EncodeToString([]byte(`{}`)),
		"status":      "succeeded",
		"duration_ms": 1,
	})
	require.NoError(t, err)
	postReqOnly := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(reqOnlyBody))
	postReqOnly.Header.Set("Content-Type", "application/json")
	recReqOnly := httptest.NewRecorder()
	srv.Router.ServeHTTP(recReqOnly, postReqOnly)
	require.Equal(t, http.StatusOK, recReqOnly.Code, recReqOnly.Body.String())

	wfReqOnlyPost := httptest.NewRequest(http.MethodPost, "/api/v1/did/workflow/"+reqOnlyWFID+"/vc", strings.NewReader(`{"status":"succeeded"}`))
	wfReqOnlyPost.Header.Set("Content-Type", "application/json")
	wfReqOnlyRec := httptest.NewRecorder()
	srv.Router.ServeHTTP(wfReqOnlyRec, wfReqOnlyPost)
	require.Equal(t, http.StatusNotFound, wfReqOnlyRec.Code, wfReqOnlyRec.Body.String())

	reqOnlyRows, err := srv.storage.ListWorkflowVCs(ctx, reqOnlyWFID)
	require.NoError(t, err)
	require.Empty(t, reqOnlyRows, "request-only workflow POST must write no row")
}
