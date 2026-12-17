package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// pendingResponseExistingKeys are the keys the SDK endpoint has always
// returned for a run that has not ended; the pending markers are additive.
var pendingResponseExistingKeys = []string{
	"vc_id", "execution_id", "workflow_id", "session_id", "issuer_did",
	"target_did", "caller_did", "vc_document", "signature", "input_hash",
	"output_hash", "status", "created_at",
}

func postExecutionVC(t *testing.T, h *DIDHandlers, execID, callerDID string, ts time.Time) map[string]any {
	t.Helper()
	router := gin.New()
	router.POST("/api/v1/execution/vc", h.CreateExecutionVC)

	body, err := json.Marshal(map[string]any{
		"execution_context": map[string]any{
			"execution_id": execID,
			"workflow_id":  "wf-pending",
			"session_id":   "sess-pending",
			"caller_did":   callerDID,
			"timestamp":    ts.Format(time.RFC3339),
		},
		"input_data":  "eyJpbiI6MX0=",
		"output_data": "eyJvdXQiOjJ9",
		"status":      "running",
		"duration_ms": 0,
	})
	require.NoError(t, err)

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execution/vc", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	var resp map[string]any
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
	return resp
}

func requirePendingResponse(t *testing.T, resp map[string]any, execID string) {
	t.Helper()
	require.Equal(t, true, resp["pending"], "a run that has not ended must be marked pending")
	require.Equal(t, "control_plane", resp["issued_by"], "the receipt is issued by the control plane")
	for _, key := range pendingResponseExistingKeys {
		require.Contains(t, resp, key, "existing response key %q must be kept", key)
	}
	require.Equal(t, "", resp["vc_id"], "nothing is signed or persisted while the run is pending")
	require.Equal(t, execID, resp["execution_id"])
}

// TestExecutionReceipt_PendingReceipt_FromPlaceholder verifies the response the
// real VCService builds from the control plane's record for a non-terminal run.
func TestExecutionReceipt_PendingReceipt_FromPlaceholder(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, didSvc, vcSvc, _ := setupHandlerReceiptEnv(t)
	ctx := context.Background()

	reg, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-pending",
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-pending",
		BaseURL:   "http://127.0.0.1:9202",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))

	now := time.Now().UTC()
	execID := "exec-pending-response"
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  execID,
		RunID:        "wf-pending",
		AgentNodeID:  "node-pending",
		ReasonerID:   "work",
		NodeID:       "node-pending",
		CallerDID:    reg.IdentityPackage.AgentDID.DID,
		Status:       types.ExecutionStatusRunning,
		InputPayload: json.RawMessage(`{"in":1}`),
		StartedAt:    now,
	}))

	h := NewDIDHandlers(didSvc, vcSvc)
	h.SetExecutionStore(ls)

	resp := postExecutionVC(t, h, execID, reg.IdentityPackage.AgentDID.DID, now)
	requirePendingResponse(t, resp, execID)
	require.Equal(t, reg.IdentityPackage.AgentDID.DID, resp["caller_did"])

	// Nothing may be persisted for a pending run.
	vcs, err := ls.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &execID})
	require.NoError(t, err)
	require.Empty(t, vcs)
}

// thinVCService is a VCService without the control-plane record enforcement
// (no IsExecutionVCEnabled), so the handler answers from its own placeholder.
type thinVCService struct{}

func (thinVCService) VerifyVC(json.RawMessage) (*types.VCVerificationResponse, error) {
	return nil, nil
}
func (thinVCService) GetWorkflowVCChain(string) (*types.WorkflowVCChainResponse, error) {
	return nil, nil
}
func (thinVCService) CreateWorkflowVC(string, string, []string) (*types.WorkflowVC, error) {
	return nil, nil
}
func (thinVCService) GenerateExecutionVC(*types.ExecutionContext, []byte, []byte, string, *string, int) (*types.ExecutionVC, error) {
	return nil, nil
}
func (thinVCService) QueryExecutionVCs(*types.VCFilters) ([]types.ExecutionVC, error) {
	return nil, nil
}
func (thinVCService) ListWorkflowVCs() ([]*types.WorkflowVC, error) {
	return nil, nil
}
func (thinVCService) GetExecutionVCByExecutionID(string) (*types.ExecutionVC, error) {
	return nil, nil
}
func (thinVCService) ListAgentTagVCs() ([]*types.AgentTagVCRecord, error) {
	return nil, nil
}

// TestExecutionReceipt_PendingReceipt_ThinVCService covers the handler's own
// placeholder branch (vcService is a thin mock without record enforcement).
func TestExecutionReceipt_PendingReceipt_ThinVCService(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ls, _, _, _ := setupHandlerReceiptEnv(t)
	ctx := context.Background()

	now := time.Now().UTC()
	execID := "exec-pending-thin"
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  execID,
		RunID:        "wf-pending",
		AgentNodeID:  "node-pending",
		ReasonerID:   "work",
		NodeID:       "node-pending",
		CallerDID:    "did:key:caller",
		Status:       types.ExecutionStatusRunning,
		InputPayload: json.RawMessage(`{"in":1}`),
		StartedAt:    now,
	}))

	h := NewDIDHandlers(nil, thinVCService{})
	h.SetExecutionStore(ls)

	resp := postExecutionVC(t, h, execID, "did:key:caller", now)
	requirePendingResponse(t, resp, execID)
	require.Equal(t, "did:key:caller", resp["caller_did"])
}
