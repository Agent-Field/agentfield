package ui

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// Validation contract item 2: With the webhook managed by config, GET shows it as managed
// without the secret, and POST/DELETE are refused with 409; API-managed path behaves as before.
func TestObservabilityWebhookHandler_ManagedByConfig(t *testing.T) {
	_, _, handler, router := setupTestEnvironment(t)

	secret := "super-secret-signing-key"
	handler.SetManagedConfig(&types.ObservabilityWebhookConfig{
		ID:        "global",
		URL:       "https://collector.example.test/events",
		Secret:    &secret,
		HasSecret: true,
		Headers:   map[string]string{"X-Env": "prod"},
		Enabled:   true,
	})

	t.Run("GET reports managed_by_config true without exposing secret", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/v1/settings/observability-webhook", nil)
		resp := httptest.NewRecorder()
		router.ServeHTTP(resp, req)

		require.Equal(t, http.StatusOK, resp.Code)
		rawBody := resp.Body.String()
		require.NotContains(t, rawBody, secret, "secret must never be returned by GET")
		require.NotContains(t, rawBody, "prod", "header values must be masked in GET responses")

		var body map[string]any
		require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &body))
		require.Equal(t, true, body["configured"])
		require.Equal(t, true, body["managed_by_config"])

		cfg, ok := body["config"].(map[string]any)
		require.True(t, ok)
		require.Equal(t, "https://collector.example.test/events", cfg["url"])
		require.Equal(t, true, cfg["has_secret"])
		require.Equal(t, true, cfg["enabled"])
		headers, ok := cfg["headers"].(map[string]any)
		require.True(t, ok)
		require.Equal(t, "***", headers["X-Env"])
		_, hasSecretField := cfg["secret"]
		require.False(t, hasSecretField, "secret field must not be present")
	})

	t.Run("POST returns 409 conflict with clear message", func(t *testing.T) {
		payload := []byte(`{"url":"https://other.example.test/hook","enabled":true}`)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/settings/observability-webhook", bytes.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		resp := httptest.NewRecorder()
		router.ServeHTTP(resp, req)

		require.Equal(t, http.StatusConflict, resp.Code)
		var body map[string]any
		require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &body))
		require.Equal(t, "managed_by_config", body["error"])
		require.NotEmpty(t, body["message"])
	})

	t.Run("DELETE returns 409 conflict with clear message", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodDelete, "/api/v1/settings/observability-webhook", nil)
		resp := httptest.NewRecorder()
		router.ServeHTTP(resp, req)

		require.Equal(t, http.StatusConflict, resp.Code)
		var body map[string]any
		require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &body))
		require.Equal(t, "managed_by_config", body["error"])
		require.NotEmpty(t, body["message"])
	})
}

// Validation contract item 2: API-managed path behaves as before when no config is set.
func TestObservabilityWebhookHandler_APIManagedUnchanged(t *testing.T) {
	_, _, _, router := setupTestEnvironment(t)

	// GET when unconfigured reports managed_by_config: false
	req := httptest.NewRequest(http.MethodGet, "/api/v1/settings/observability-webhook", nil)
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)
	require.Equal(t, http.StatusOK, resp.Code)

	var uncfg types.ObservabilityWebhookConfigResponse
	require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &uncfg))
	require.False(t, uncfg.Configured)
	require.False(t, uncfg.ManagedByConfig)

	// DELETE still succeeds
	delReq := httptest.NewRequest(http.MethodDelete, "/api/v1/settings/observability-webhook", nil)
	delResp := httptest.NewRecorder()
	router.ServeHTTP(delResp, delReq)
	require.Equal(t, http.StatusOK, delResp.Code)
}
