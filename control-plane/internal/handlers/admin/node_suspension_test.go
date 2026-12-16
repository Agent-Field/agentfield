package admin

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type stubSuspensionStorage struct {
	storage.StorageProvider
	suspendFn func(ctx context.Context, nodeID, reason, actor string) (*types.SuspendedNode, bool, error)
	resumeFn  func(ctx context.Context, nodeID string) (bool, error)
	listFn    func(ctx context.Context) ([]*types.SuspendedNode, error)
}

func (s *stubSuspensionStorage) SuspendNode(ctx context.Context, nodeID, reason, actor string) (*types.SuspendedNode, bool, error) {
	return s.suspendFn(ctx, nodeID, reason, actor)
}

func (s *stubSuspensionStorage) ResumeNode(ctx context.Context, nodeID string) (bool, error) {
	return s.resumeFn(ctx, nodeID)
}

func (s *stubSuspensionStorage) ListSuspendedNodes(ctx context.Context) ([]*types.SuspendedNode, error) {
	return s.listFn(ctx)
}

// API contract:
// Admin suspension handlers validate malformed JSON, allow empty bodies, return 404
// on unknown nodes, and return 500 on storage errors.
func TestNodeSuspensionHandlers_EdgeCases(t *testing.T) {
	gin.SetMode(gin.TestMode)
	now := time.Now().UTC().Truncate(time.Second)

	t.Run("empty body allowed on suspend and resume", func(t *testing.T) {
		store := &stubSuspensionStorage{
			suspendFn: func(_ context.Context, nodeID, reason, actor string) (*types.SuspendedNode, bool, error) {
				return &types.SuspendedNode{NodeID: nodeID, Reason: reason, Actor: actor, SuspendedAt: now}, true, nil
			},
			resumeFn: func(_ context.Context, _ string) (bool, error) {
				return false, nil
			},
			listFn: func(_ context.Context) ([]*types.SuspendedNode, error) {
				return nil, nil
			},
		}
		r := gin.New()
		NewNodeSuspensionHandlers(store).RegisterRoutes(r.Group("/api/v1"))

		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/n1/suspend", nil))
		require.Equal(t, http.StatusOK, rec.Code)

		rec = httptest.NewRecorder()
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/n1/resume", nil))
		require.Equal(t, http.StatusOK, rec.Code)

		rec = httptest.NewRecorder()
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/v1/admin/nodes/suspended", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		require.JSONEq(t, `{"suspended":[]}`, rec.Body.String())
	})

	t.Run("malformed JSON returns 400", func(t *testing.T) {
		store := &stubSuspensionStorage{}
		r := gin.New()
		NewNodeSuspensionHandlers(store).RegisterRoutes(r.Group("/api/v1"))

		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/n1/suspend", bytes.NewBufferString(`{bad`)))
		require.Equal(t, http.StatusBadRequest, rec.Code)

		rec = httptest.NewRecorder()
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/n1/resume", bytes.NewBufferString(`{bad`)))
		require.Equal(t, http.StatusBadRequest, rec.Code)
	})

	t.Run("not found returns 404 and storage errors return 500", func(t *testing.T) {
		store := &stubSuspensionStorage{
			suspendFn: func(_ context.Context, nodeID, _, _ string) (*types.SuspendedNode, bool, error) {
				if nodeID == "missing" {
					return nil, false, storage.ErrNodeNotFound
				}
				return nil, false, errors.New("db down")
			},
			resumeFn: func(_ context.Context, _ string) (bool, error) {
				return false, errors.New("db down")
			},
			listFn: func(_ context.Context) ([]*types.SuspendedNode, error) {
				return nil, errors.New("db down")
			},
		}
		r := gin.New()
		NewNodeSuspensionHandlers(store).RegisterRoutes(r.Group("/api/v1"))

		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/missing/suspend", bytes.NewBufferString(`{}`)))
		require.Equal(t, http.StatusNotFound, rec.Code)
		var notFoundBody map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &notFoundBody))
		require.Equal(t, "node_not_found", notFoundBody["error"])

		rec = httptest.NewRecorder()
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/n1/suspend", bytes.NewBufferString(`{}`)))
		require.Equal(t, http.StatusInternalServerError, rec.Code)

		rec = httptest.NewRecorder()
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/n1/resume", bytes.NewBufferString(`{}`)))
		require.Equal(t, http.StatusInternalServerError, rec.Code)

		rec = httptest.NewRecorder()
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/v1/admin/nodes/suspended", nil))
		require.Equal(t, http.StatusInternalServerError, rec.Code)
	})
}
