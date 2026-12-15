package server

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"
)

// Validation contract items 1 & 2 (plus admin-token auth):
// With only env vars set (no config file, no API call), a fresh control plane delivers
// signed batches with X-AgentField-Signature: sha256=<hmac> and configured headers,
// reports managed_by_config: true without the secret on GET, rejects POST/DELETE with 409,
// and enforces X-Admin-Token on settings routes when configured.
func TestObservabilityWebhook_EnvOnlyFreshServerAndAdminAuth(t *testing.T) {
	t.Cleanup(func() {
		services.SetWebhookAllowedHosts(nil)
	})

	const secret = "env-test-webhook-secret"
	var mu sync.Mutex
	var gotBody []byte
	var gotSig string
	var gotCustomHeader string
	var gotAuthHeader string

	receiver := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		gotBody = body
		gotSig = r.Header.Get("X-AgentField-Signature")
		gotCustomHeader = r.Header.Get("X-Custom-Feed")
		gotAuthHeader = r.Header.Get("Authorization")
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer receiver.Close()

	// Configure purely via environment variables (no config file, no API call)
	t.Setenv("AGENTFIELD_WEBHOOK_ALLOWED_HOSTS", "127.0.0.1")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", receiver.URL)
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET", secret)
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", `{"X-Custom-Feed":"env-feed","Authorization":"Bearer collector-tok"}`)
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "")
	t.Setenv("AGENTFIELD_API_KEY", "test-api-key")
	t.Setenv("AGENTFIELD_AUTHORIZATION_ADMIN_TOKEN", "test-admin-token")
	t.Setenv("AGENTFIELD_TELEMETRY_ENABLED", "false")

	tempDir := t.TempDir()
	t.Setenv("AGENTFIELD_HOME", tempDir)

	cfg := &config.Config{
		AgentField: config.AgentFieldConfig{Port: 0},
		Storage: storage.StorageConfig{
			Mode: "local",
			Local: storage.LocalStorageConfig{
				DatabasePath: filepath.Join(tempDir, "cp.db"),
				KVStorePath:  filepath.Join(tempDir, "cp.bolt"),
			},
		},
		UI: config.UIConfig{Enabled: false},
	}
	config.ApplyDefaults(cfg)
	config.ApplyEnvOverrides(cfg)

	srv, err := NewAgentFieldServer(cfg)
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	srv.setupRoutes()
	t.Cleanup(func() {
		_ = srv.Stop()
	})

	// Item 1: Fresh control plane delivers signed batch with configured headers (no API call)
	events.PublishExecutionStarted("exec-env-1", "wf-env-1", "node-env-1", map[string]any{
		"parent_execution_id": "exec-parent-0",
	})

	require.Eventually(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(gotBody) > 0
	}, 5*time.Second, 50*time.Millisecond)

	mu.Lock()
	bodyCopy := append([]byte(nil), gotBody...)
	sig := gotSig
	customHdr := gotCustomHeader
	authHdr := gotAuthHeader
	mu.Unlock()

	// Verify HMAC-SHA256 signature
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write(bodyCopy)
	expectedSig := "sha256=" + hex.EncodeToString(mac.Sum(nil))
	require.Equal(t, expectedSig, sig)
	require.Equal(t, "env-feed", customHdr)
	require.Equal(t, "Bearer collector-tok", authHdr)

	var batch types.ObservabilityEventBatch
	require.NoError(t, json.Unmarshal(bodyCopy, &batch))
	require.NotEmpty(t, batch.Events)
	for _, ev := range batch.Events {
		_, err := uuid.Parse(ev.EventID)
		require.NoError(t, err, "every delivered event must have a UUID event_id")
	}

	// Admin token enforcement on observability webhook settings routes:
	// API key alone without X-Admin-Token must be rejected with 403.
	reqNoAdmin := httptest.NewRequest(http.MethodGet, "/api/v1/settings/observability-webhook", nil)
	reqNoAdmin.Header.Set("X-API-Key", "test-api-key")
	recNoAdmin := httptest.NewRecorder()
	srv.Router.ServeHTTP(recNoAdmin, reqNoAdmin)
	require.Equal(t, http.StatusForbidden, recNoAdmin.Code)

	// Item 2: With X-Admin-Token, GET reports managed_by_config: true and never returns secret or raw header values
	reqGet := httptest.NewRequest(http.MethodGet, "/api/v1/settings/observability-webhook", nil)
	reqGet.Header.Set("X-API-Key", "test-api-key")
	reqGet.Header.Set("X-Admin-Token", "test-admin-token")
	recGet := httptest.NewRecorder()
	srv.Router.ServeHTTP(recGet, reqGet)
	require.Equal(t, http.StatusOK, recGet.Code)
	require.NotContains(t, recGet.Body.String(), secret)
	require.NotContains(t, recGet.Body.String(), "collector-tok")
	require.NotContains(t, recGet.Body.String(), "env-feed")

	var getResp types.ObservabilityWebhookConfigResponse
	require.NoError(t, json.Unmarshal(recGet.Body.Bytes(), &getResp))
	require.True(t, getResp.Configured)
	require.True(t, getResp.ManagedByConfig)
	require.NotNil(t, getResp.Config)
	require.Equal(t, receiver.URL, getResp.Config.URL)
	require.True(t, getResp.Config.HasSecret)
	require.Nil(t, getResp.Config.Secret)
	require.Equal(t, "***", getResp.Config.Headers["Authorization"])
	require.Equal(t, "***", getResp.Config.Headers["X-Custom-Feed"])

	// Item 2: POST and DELETE return 409 Conflict when managed by config
	reqPost := httptest.NewRequest(http.MethodPost, "/api/v1/settings/observability-webhook", bytes.NewBufferString(`{"url":"https://other.example.test/hook"}`))
	reqPost.Header.Set("Content-Type", "application/json")
	reqPost.Header.Set("X-API-Key", "test-api-key")
	reqPost.Header.Set("X-Admin-Token", "test-admin-token")
	recPost := httptest.NewRecorder()
	srv.Router.ServeHTTP(recPost, reqPost)
	require.Equal(t, http.StatusConflict, recPost.Code)

	reqDel := httptest.NewRequest(http.MethodDelete, "/api/v1/settings/observability-webhook", nil)
	reqDel.Header.Set("X-API-Key", "test-api-key")
	reqDel.Header.Set("X-Admin-Token", "test-admin-token")
	recDel := httptest.NewRecorder()
	srv.Router.ServeHTTP(recDel, reqDel)
	require.Equal(t, http.StatusConflict, recDel.Code)
}

// Admin token requirement: without an admin token configured, observability settings routes
// continue to work with API-key auth only (unchanged behavior).
func TestObservabilityWebhook_WithoutAdminTokenUnchanged(t *testing.T) {
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET", "")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", "")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "")
	t.Setenv("AGENTFIELD_AUTHORIZATION_ADMIN_TOKEN", "")
	t.Setenv("AGENTFIELD_API_KEY", "api-key-only")
	t.Setenv("AGENTFIELD_TELEMETRY_ENABLED", "false")

	tempDir := t.TempDir()
	t.Setenv("AGENTFIELD_HOME", tempDir)

	cfg := &config.Config{
		AgentField: config.AgentFieldConfig{Port: 0},
		Storage: storage.StorageConfig{
			Mode: "local",
			Local: storage.LocalStorageConfig{
				DatabasePath: filepath.Join(tempDir, "cp-noadmin.db"),
				KVStorePath:  filepath.Join(tempDir, "cp-noadmin.bolt"),
			},
		},
		UI: config.UIConfig{Enabled: false},
	}
	config.ApplyDefaults(cfg)
	config.ApplyEnvOverrides(cfg)

	srv, err := NewAgentFieldServer(cfg)
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	srv.setupRoutes()
	t.Cleanup(func() {
		_ = srv.Stop()
	})

	req := httptest.NewRequest(http.MethodGet, "/api/v1/settings/observability-webhook", nil)
	req.Header.Set("X-API-Key", "api-key-only")
	rec := httptest.NewRecorder()
	srv.Router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	var getResp types.ObservabilityWebhookConfigResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &getResp))
	require.False(t, getResp.Configured)
	require.False(t, getResp.ManagedByConfig)
}
