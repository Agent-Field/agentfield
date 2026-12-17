package admin

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestNodeSuspensionHandlers_OnSuspendCallbackInvoked(t *testing.T) {
	gin.SetMode(gin.TestMode)
	now := time.Now().UTC().Truncate(time.Second)

	store := &stubSuspensionStorage{
		suspendFn: func(_ context.Context, nodeID, reason, actor string) (*types.SuspendedNode, bool, error) {
			return &types.SuspendedNode{
				NodeID:      nodeID,
				Reason:      reason,
				Actor:       actor,
				SuspendedAt: now,
			}, true, nil
		},
	}

	h := NewNodeSuspensionHandlers(store)
	var gotNodeID, gotReason string
	var callCount int
	h.SetOnSuspendCallback(func(_ context.Context, nodeID, reason string) {
		callCount++
		gotNodeID = nodeID
		gotReason = reason
	})

	r := gin.New()
	h.RegisterRoutes(r.Group("/api/v1"))

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(
		http.MethodPost,
		"/api/v1/admin/nodes/node-42/suspend",
		bytes.NewBufferString(`{"reason":"security review","actor":"ops"}`),
	)
	req.Header.Set("Content-Type", "application/json")
	r.ServeHTTP(rec, req)

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, 1, callCount)
	require.Equal(t, "node-42", gotNodeID)
	require.Equal(t, "security review", gotReason)
}
