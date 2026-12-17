package middleware

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type versionedPermissionResolver struct {
	agents   map[string]*types.AgentNode
	versions map[string][]*types.AgentNode
}

func (r *versionedPermissionResolver) GetAgent(_ context.Context, agentID string) (*types.AgentNode, error) {
	if a, ok := r.agents[agentID]; ok {
		return a, nil
	}
	return nil, errors.New("not found")
}

func (r *versionedPermissionResolver) ListAgentVersions(_ context.Context, agentID string) ([]*types.AgentNode, error) {
	return r.versions[agentID], nil
}

func TestPermissionMiddleware_VersionedFallbackAndHelpers(t *testing.T) {
	gin.SetMode(gin.TestMode)

	// Helper defaults on empty context.
	recEmpty := httptest.NewRecorder()
	cEmpty, _ := gin.CreateTestContext(recEmpty)
	require.False(t, IsTargetPendingApproval(cEmpty))
	require.Nil(t, GetDeferredAccessEvaluator(cEmpty))

	// selectVersionedAgentForPermission priority order:
	// 1. Suspended version wins first
	suspV := &types.AgentNode{ID: "n", Version: "1", Suspension: &types.NodeSuspensionInfo{Reason: "ops"}}
	readyV := &types.AgentNode{ID: "n", Version: "2", HealthStatus: types.HealthStatusActive, LifecycleStatus: types.AgentStatusReady}
	startingV := &types.AgentNode{ID: "n", Version: "3", HealthStatus: types.HealthStatusUnknown, LifecycleStatus: types.AgentStatusStarting}
	pendingV := &types.AgentNode{ID: "n", Version: "4", HealthStatus: types.HealthStatusInactive, LifecycleStatus: types.AgentStatusPendingApproval}
	offlineV := &types.AgentNode{ID: "n", Version: "5", HealthStatus: types.HealthStatusInactive, LifecycleStatus: types.AgentStatusOffline}

	require.Equal(t, suspV, selectVersionedAgentForPermission([]*types.AgentNode{readyV, suspV}))
	require.Equal(t, readyV, selectVersionedAgentForPermission([]*types.AgentNode{startingV, readyV}))
	require.Equal(t, startingV, selectVersionedAgentForPermission([]*types.AgentNode{pendingV, startingV}))
	require.Equal(t, pendingV, selectVersionedAgentForPermission([]*types.AgentNode{offlineV, pendingV}))
	require.Equal(t, offlineV, selectVersionedAgentForPermission([]*types.AgentNode{offlineV}))

	// Middleware resolves versioned pending_approval target via ListAgentVersions, sets deferred evaluator & flag.
	resolver := &versionedPermissionResolver{
		versions: map[string][]*types.AgentNode{
			"ver-pending": {offlineV, pendingV},
			"ver-ready":   {readyV},
		},
	}

	var gotDeferred bool
	var gotEvalNonNil bool
	r := gin.New()
	r.Use(PermissionCheckMiddleware(
		&testPolicyService{result: &types.PolicyEvaluationResult{Matched: true, Allowed: true}},
		nil,
		resolver,
		&permissionDIDResolverStub{},
		PermissionConfig{
			Enabled:             true,
			HoldPendingApproval: true,
		},
	))
	r.POST("/api/v1/execute/:target", func(c *gin.Context) {
		gotDeferred = IsTargetPendingApproval(c)
		gotEvalNonNil = GetDeferredAccessEvaluator(c) != nil
		c.JSON(http.StatusOK, gin.H{"ok": true})
	})

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/ver-pending.run", bytes.NewBufferString(`{"input":{}}`))
	r.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	require.True(t, gotDeferred)
	require.True(t, gotEvalNonNil)

	// Empty request body on ready target restores empty body cleanly (line 284).
	recEmptyBody := httptest.NewRecorder()
	reqEmptyBody := httptest.NewRequest(http.MethodPost, "/api/v1/execute/ver-ready.run", bytes.NewBuffer(nil))
	r.ServeHTTP(recEmptyBody, reqEmptyBody)
	require.Equal(t, http.StatusOK, recEmptyBody.Code)
	require.False(t, gotDeferred)
}
