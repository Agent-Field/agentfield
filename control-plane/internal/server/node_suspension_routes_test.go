package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func newSuspensionTestServer(t *testing.T, apiKey, adminToken string, didAuthEnabled bool) (*AgentFieldServer, *storage.LocalStorage) {
	t.Helper()
	gin.SetMode(gin.TestMode)

	tmpDir := t.TempDir()
	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	err := ls.Initialize(context.Background(), storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tmpDir, "srv.db"),
			KVStorePath:  filepath.Join(tmpDir, "srv.bolt"),
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	t.Cleanup(func() { _ = ls.Close(context.Background()) })

	cfg := &config.Config{
		API: config.APIConfig{
			Auth: config.AuthConfig{
				APIKey: apiKey,
			},
		},
		Features: config.FeatureConfig{
			DID: config.DIDConfig{
				Authorization: config.AuthorizationConfig{
					Enabled:    didAuthEnabled,
					AdminToken: adminToken,
				},
			},
		},
	}

	srv := &AgentFieldServer{
		Router:  gin.New(),
		storage: ls,
		config:  cfg,
	}
	srv.applyGlobalMiddleware()
	apiV1 := srv.Router.Group("/api/v1")
	srv.registerCoreRoutes(apiV1)
	srv.registerAdminRoutes(apiV1)
	return srv, ls
}

// Validation contract item 8 & API contract:
// The three admin node suspension routes are ALWAYS mounted (even when DID
// authorization is disabled), protected by AdminTokenAuth (falling back to APIKeyAuth),
// and return the exact API contract JSON shapes.
func TestAdminNodeSuspensionRoutes_AuthAndContract(t *testing.T) {
	t.Run("contract 8: mounted with DID auth disabled and gated by AdminTokenAuth", func(t *testing.T) {
		srv, ls := newSuspensionTestServer(t, "api-secret", "admin-secret", false)
		require.NoError(t, ls.RegisterAgent(context.Background(), &types.AgentNode{
			ID:              "node-auth-1",
			TeamID:          "team-1",
			BaseURL:         "http://127.0.0.1:9200",
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}))

		routes := []struct {
			method string
			path   string
			body   string
		}{
			{http.MethodPost, "/api/v1/admin/nodes/node-auth-1/suspend", `{"reason":"r","actor":"a"}`},
			{http.MethodPost, "/api/v1/admin/nodes/node-auth-1/resume", `{"actor":"a"}`},
			{http.MethodGet, "/api/v1/admin/nodes/suspended", ""},
		}

		// Without API key -> 401
		for _, r := range routes {
			req := httptest.NewRequest(r.method, r.path, bytes.NewBufferString(r.body))
			rec := httptest.NewRecorder()
			srv.Router.ServeHTTP(rec, req)
			require.Equal(t, http.StatusUnauthorized, rec.Code, "expected 401 for %s %s without API key", r.method, r.path)
		}

		// With API key but without AdminToken -> 403
		for _, r := range routes {
			req := httptest.NewRequest(r.method, r.path, bytes.NewBufferString(r.body))
			req.Header.Set("X-API-Key", "api-secret")
			rec := httptest.NewRecorder()
			srv.Router.ServeHTTP(rec, req)
			require.Equal(t, http.StatusForbidden, rec.Code, "expected 403 for %s %s without admin token", r.method, r.path)
		}

		// With API key and wrong AdminToken -> 403
		for _, r := range routes {
			req := httptest.NewRequest(r.method, r.path, bytes.NewBufferString(r.body))
			req.Header.Set("X-API-Key", "api-secret")
			req.Header.Set("X-Admin-Token", "wrong-token")
			rec := httptest.NewRecorder()
			srv.Router.ServeHTTP(rec, req)
			require.Equal(t, http.StatusForbidden, rec.Code, "expected 403 for %s %s with wrong admin token", r.method, r.path)
		}

		// Unknown node -> 404 on suspend
		req := httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/missing-node/suspend", bytes.NewBufferString(`{"reason":"x","actor":"ops"}`))
		req.Header.Set("X-API-Key", "api-secret")
		req.Header.Set("X-Admin-Token", "admin-secret")
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusNotFound, rec.Code)

		// Suspend -> 200 with exact contract shape
		req = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/node-auth-1/suspend", bytes.NewBufferString(`{"reason":"incident","actor":"alice"}`))
		req.Header.Set("X-API-Key", "api-secret")
		req.Header.Set("X-Admin-Token", "admin-secret")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)

		var suspResp map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &suspResp))
		require.Equal(t, "node-auth-1", suspResp["node_id"])
		require.Equal(t, true, suspResp["suspended"])
		require.Equal(t, "incident", suspResp["reason"])
		require.Equal(t, "alice", suspResp["actor"])
		firstSuspendedAt, ok := suspResp["suspended_at"].(string)
		require.True(t, ok && firstSuspendedAt != "")

		// Idempotent re-suspend updates reason/actor and keeps suspended_at
		time.Sleep(5 * time.Millisecond)
		req = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/node-auth-1/suspend", bytes.NewBufferString(`{"reason":"updated","actor":"bob"}`))
		req.Header.Set("X-API-Key", "api-secret")
		req.Header.Set("X-Admin-Token", "admin-secret")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)
		var suspResp2 map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &suspResp2))
		require.Equal(t, "updated", suspResp2["reason"])
		require.Equal(t, "bob", suspResp2["actor"])
		require.Equal(t, firstSuspendedAt, suspResp2["suspended_at"])

		// GET /api/v1/admin/nodes/suspended
		req = httptest.NewRequest(http.MethodGet, "/api/v1/admin/nodes/suspended", nil)
		req.Header.Set("X-API-Key", "api-secret")
		req.Header.Set("X-Admin-Token", "admin-secret")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)
		var listResp struct {
			Suspended []map[string]interface{} `json:"suspended"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &listResp))
		require.Len(t, listResp.Suspended, 1)
		require.Equal(t, "node-auth-1", listResp.Suspended[0]["node_id"])
		require.Equal(t, "updated", listResp.Suspended[0]["reason"])
		require.Equal(t, "bob", listResp.Suspended[0]["actor"])
		require.Equal(t, firstSuspendedAt, listResp.Suspended[0]["suspended_at"])

		// GET /api/v1/nodes/:node_id and GET /api/v1/nodes include suspension object
		req = httptest.NewRequest(http.MethodGet, "/api/v1/nodes/node-auth-1", nil)
		req.Header.Set("X-API-Key", "api-secret")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)
		var nodeDetail map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &nodeDetail))
		suspField, ok := nodeDetail["suspension"].(map[string]interface{})
		require.True(t, ok, "expected suspension object on GET /api/v1/nodes/:node_id")
		require.Equal(t, "updated", suspField["reason"])
		require.Equal(t, "bob", suspField["actor"])
		require.Equal(t, firstSuspendedAt, suspField["suspended_at"])

		req = httptest.NewRequest(http.MethodGet, "/api/v1/nodes", nil)
		req.Header.Set("X-API-Key", "api-secret")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)
		var nodeList struct {
			Nodes []map[string]interface{} `json:"nodes"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &nodeList))
		require.Len(t, nodeList.Nodes, 1)
		listSusp, ok := nodeList.Nodes[0]["suspension"].(map[string]interface{})
		require.True(t, ok, "expected suspension object on GET /api/v1/nodes")
		require.Equal(t, "updated", listSusp["reason"])

		// Resume -> 200 {"node_id","suspended":false}
		req = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/node-auth-1/resume", bytes.NewBufferString(`{"actor":"bob"}`))
		req.Header.Set("X-API-Key", "api-secret")
		req.Header.Set("X-Admin-Token", "admin-secret")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)
		var resumeResp map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resumeResp))
		require.Equal(t, "node-auth-1", resumeResp["node_id"])
		require.Equal(t, false, resumeResp["suspended"])

		// Resume again when not suspended -> 200 no-op
		req = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/node-auth-1/resume", bytes.NewBufferString(`{"actor":"bob"}`))
		req.Header.Set("X-API-Key", "api-secret")
		req.Header.Set("X-Admin-Token", "admin-secret")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)

		// GET /api/v1/nodes/:node_id omits suspension when not suspended
		req = httptest.NewRequest(http.MethodGet, "/api/v1/nodes/node-auth-1", nil)
		req.Header.Set("X-API-Key", "api-secret")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)
		var nodeAfter map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &nodeAfter))
		_, hasSusp := nodeAfter["suspension"]
		require.False(t, hasSusp, "suspension should be omitted when node is not suspended")

		// GET /api/v1/admin/nodes/suspended returns empty array [] (not null)
		req = httptest.NewRequest(http.MethodGet, "/api/v1/admin/nodes/suspended", nil)
		req.Header.Set("X-API-Key", "api-secret")
		req.Header.Set("X-Admin-Token", "admin-secret")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)
		require.JSONEq(t, `{"suspended":[]}`, rec.Body.String())
	})

	t.Run("contract 8 & review fix 3: without admin token, suspend/resume return 403 admin_token_required while list falls back to APIKeyAuth", func(t *testing.T) {
		srv, ls := newSuspensionTestServer(t, "api-only-key", "", false)
		require.NoError(t, ls.RegisterAgent(context.Background(), &types.AgentNode{
			ID:              "node-no-admin-token",
			TeamID:          "team-1",
			BaseURL:         "http://127.0.0.1:9201",
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}))

		// List stays protected by APIKeyAuth fallback (401 without key, 200 with key).
		req := httptest.NewRequest(http.MethodGet, "/api/v1/admin/nodes/suspended", nil)
		rec := httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusUnauthorized, rec.Code)

		req = httptest.NewRequest(http.MethodGet, "/api/v1/admin/nodes/suspended", nil)
		req.Header.Set("X-API-Key", "api-only-key")
		rec = httptest.NewRecorder()
		srv.Router.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)

		// Suspend and resume MUST fail closed with 403 {"error":"admin_token_required"}
		// even for valid API-key holders so a suspended agent cannot resume itself.
		for _, path := range []string{
			"/api/v1/admin/nodes/node-no-admin-token/suspend",
			"/api/v1/admin/nodes/node-no-admin-token/resume",
		} {
			req = httptest.NewRequest(http.MethodPost, path, bytes.NewBufferString(`{"actor":"self"}`))
			req.Header.Set("X-API-Key", "api-only-key")
			rec = httptest.NewRecorder()
			srv.Router.ServeHTTP(rec, req)
			require.Equal(t, http.StatusForbidden, rec.Code, "path=%s body=%s", path, rec.Body.String())
			var body map[string]interface{}
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
			require.Equal(t, "admin_token_required", body["error"])
		}
	})
}
