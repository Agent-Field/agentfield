package admin

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// serveSuspensionWithNodeID invokes a handler with an explicit node_id param, so
// empty and whitespace-only values (which the :node_id route could never match)
// can be exercised directly.
func serveSuspensionWithNodeID(t *testing.T, h gin.HandlerFunc, nodeID, body string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/x/suspend", bytes.NewBufferString(body))
	c.Request.Header.Set("Content-Type", "application/json")
	c.Params = gin.Params{{Key: "node_id", Value: nodeID}}
	h(c)
	return rec
}

// API contract:
// A missing or whitespace-only node_id is rejected with 400 missing_node_id
// before storage is touched, for both suspend and resume.
func TestNodeSuspensionHandlers_MissingNodeID(t *testing.T) {
	gin.SetMode(gin.TestMode)

	t.Run("suspend rejects empty and blank node_id", func(t *testing.T) {
		called := false
		store := &stubSuspensionStorage{
			suspendFn: func(_ context.Context, _, _, _ string) (*types.SuspendedNode, bool, error) {
				called = true
				return nil, false, nil
			},
		}
		h := NewNodeSuspensionHandlers(store)
		for _, nodeID := range []string{"", "   ", "\t\n"} {
			rec := serveSuspensionWithNodeID(t, h.SuspendNode, nodeID, `{"reason":"r","actor":"a"}`)
			require.Equal(t, http.StatusBadRequest, rec.Code, "node_id=%q body=%s", nodeID, rec.Body.String())
			var body map[string]interface{}
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
			require.Equal(t, "missing_node_id", body["error"])
			require.Equal(t, "node_id is required", body["message"])
		}
		require.False(t, called, "storage must not be consulted for a missing node_id")
	})

	t.Run("resume rejects empty and blank node_id", func(t *testing.T) {
		called := false
		store := &stubSuspensionStorage{
			resumeFn: func(_ context.Context, _ string) (bool, error) {
				called = true
				return false, nil
			},
		}
		h := NewNodeSuspensionHandlers(store)
		for _, nodeID := range []string{"", "   "} {
			rec := serveSuspensionWithNodeID(t, h.ResumeNode, nodeID, `{"actor":"a"}`)
			require.Equal(t, http.StatusBadRequest, rec.Code, "node_id=%q body=%s", nodeID, rec.Body.String())
			var body map[string]interface{}
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
			require.Equal(t, "missing_node_id", body["error"])
			require.Equal(t, "node_id is required", body["message"])
		}
		require.False(t, called, "storage must not be consulted for a missing node_id")
	})
}

// API contract:
// Resuming a node that was actually suspended publishes node_resumed with the
// request's reason and actor, and reports suspended=false.
func TestNodeSuspensionHandlers_ResumePublishesEvent(t *testing.T) {
	gin.SetMode(gin.TestMode)

	store := &stubSuspensionStorage{
		resumeFn: func(_ context.Context, nodeID string) (bool, error) {
			require.Equal(t, "node-resume-1", nodeID)
			return true, nil
		},
	}
	r := gin.New()
	NewNodeSuspensionHandlers(store).RegisterRoutes(r.Group("/api/v1"))

	subID := "test-admin-resume-event"
	evCh := events.GlobalNodeEventBus.Subscribe(subID)
	defer events.GlobalNodeEventBus.Unsubscribe(subID)

	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/node-resume-1/resume",
		bytes.NewBufferString(`{"reason":"all-clear","actor":"ops"}`)))
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.JSONEq(t, `{"node_id":"node-resume-1","suspended":false}`, rec.Body.String())

	select {
	case ev := <-evCh:
		require.Equal(t, events.NodeResumed, ev.Type)
		require.Equal(t, map[string]interface{}{"node_id": "node-resume-1", "reason": "all-clear", "actor": "ops"}, ev.Data)
	case <-time.After(2 * time.Second):
		t.Fatal("expected node_resumed event")
	}

	// Resuming a node that was not suspended is a no-op: no event is published.
	store.resumeFn = func(_ context.Context, _ string) (bool, error) { return false, nil }
	rec = httptest.NewRecorder()
	r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/node-resume-1/resume",
		bytes.NewBufferString(`{"actor":"ops"}`)))
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	select {
	case unexpected := <-evCh:
		t.Fatalf("expected no event when nothing was resumed, got %+v", unexpected)
	case <-time.After(50 * time.Millisecond):
	}
}

// API contract:
// Suspend reports the created suspension, publishes node_suspended only on the
// first transition, and carries the request reason and actor through.
func TestNodeSuspensionHandlers_SuspendCreatedAndEcho(t *testing.T) {
	gin.SetMode(gin.TestMode)
	now := time.Now().UTC().Truncate(time.Second)

	created := true
	store := &stubSuspensionStorage{
		suspendFn: func(_ context.Context, nodeID, reason, actor string) (*types.SuspendedNode, bool, error) {
			return &types.SuspendedNode{NodeID: nodeID, Reason: reason, Actor: actor, SuspendedAt: now}, created, nil
		},
	}
	r := gin.New()
	NewNodeSuspensionHandlers(store).RegisterRoutes(r.Group("/api/v1"))

	subID := "test-admin-suspend-echo"
	evCh := events.GlobalNodeEventBus.Subscribe(subID)
	defer events.GlobalNodeEventBus.Unsubscribe(subID)

	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/node-echo/suspend",
		bytes.NewBufferString(`{"reason":"drain","actor":"alice"}`)))
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.JSONEq(t, `{"node_id":"node-echo","suspended":true,"reason":"drain","actor":"alice","suspended_at":"`+now.Format(time.RFC3339)+`"}`, rec.Body.String())
	select {
	case ev := <-evCh:
		require.Equal(t, events.NodeSuspended, ev.Type)
		require.Equal(t, map[string]interface{}{"node_id": "node-echo", "reason": "drain", "actor": "alice"}, ev.Data)
	case <-time.After(2 * time.Second):
		t.Fatal("expected node_suspended event")
	}

	// Idempotent re-suspend (created=false) still echoes the record but publishes nothing.
	created = false
	rec = httptest.NewRecorder()
	r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/node-echo/suspend",
		bytes.NewBufferString(`{"reason":"drain-2","actor":"bob"}`)))
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.JSONEq(t, `{"node_id":"node-echo","suspended":true,"reason":"drain-2","actor":"bob","suspended_at":"`+now.Format(time.RFC3339)+`"}`, rec.Body.String())
	select {
	case unexpected := <-evCh:
		t.Fatalf("expected no event on re-suspend, got %+v", unexpected)
	case <-time.After(50 * time.Millisecond):
	}
}
