package handlers

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// After an admin rejects an agent's tags, GET /api/v1/nodes/:id must expose the
// rejection reason and the rejected tags so the agent process can report why it
// was rejected. The values are read from what RejectAgentTags already persists
// on the node record; no new storage is involved.
func TestGetNodeHandler_ExposesTagRejectionReasonAfterReject(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "reject.db"), filepath.Join(tmpDir, "reject.bolt"))

	const nodeID = "rejected-node"
	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              nodeID,
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:1",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusPendingApproval,
		Reasoners:       []types.ReasonerDefinition{{ID: "run", Tags: []string{"root"}}},
		ProposedTags:    []string{"root"},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	tagApproval := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	require.NoError(t, tagApproval.RejectAgentTags(ctx, nodeID, "admin", "Forbidden tag: root"))

	// Before the rejection is persisted on the node, the detail response has no reason.
	// (After the fix this same read carries it.)
	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.GET("/api/v1/nodes/:node_id", GetNodeHandler(store))

	req := httptest.NewRequest(http.MethodGet, "/api/v1/nodes/"+nodeID, nil)
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, "body=%s", rec.Body.String())

	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
	require.Equal(t, "offline", body["lifecycle_status"], "rejection should take the node offline")
	require.Equal(t, "Forbidden tag: root", body["tag_rejection_reason"], "body=%s", rec.Body.String())
	require.Equal(t, []interface{}{"root"}, body["rejected_tags"], "body=%s", rec.Body.String())
}

// A node that was never rejected must not carry a stale rejection reason.
func TestGetNodeHandler_NoTagRejectionReasonWhenNotRejected(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "clean.db"), filepath.Join(tmpDir, "clean.bolt"))

	const nodeID = "clean-node"
	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              nodeID,
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:1",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.GET("/api/v1/nodes/:node_id", GetNodeHandler(store))

	req := httptest.NewRequest(http.MethodGet, "/api/v1/nodes/"+nodeID, nil)
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, "body=%s", rec.Body.String())
	require.NotContains(t, rec.Body.String(), "tag_rejection_reason", "unrejected node must not carry a reason")
	require.NotContains(t, rec.Body.String(), "rejected_tags", "unrejected node must not carry rejected tags")
}
