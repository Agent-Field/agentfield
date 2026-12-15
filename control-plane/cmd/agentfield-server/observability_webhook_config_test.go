package main

import (
	"testing"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/require"
)

// Validation contract item 1: env vars work even with AGENTFIELD_CONFIG_FILE=/dev/null.
func TestLoadConfig_ObservabilityWebhookEnvWithDevNull(t *testing.T) {
	viper.Reset()
	t.Cleanup(viper.Reset)

	t.Setenv("AGENTFIELD_HOME", t.TempDir())
	t.Setenv("AGENTFIELD_CONFIG_FILE", "/dev/null")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "https://events.example.test/ingest")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET", "env-hmac-secret")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", `{"X-Tenant":"t1","X-Custom":"v2"}`)
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "")

	cfg, err := loadConfig("")
	require.NoError(t, err)
	require.True(t, cfg.Observability.Webhook.IsConfigured())
	require.True(t, cfg.Observability.Webhook.IsEnabled())
	require.Equal(t, "https://events.example.test/ingest", cfg.Observability.Webhook.URL)
	require.Equal(t, "env-hmac-secret", cfg.Observability.Webhook.Secret)
	require.Equal(t, map[string]string{
		"X-Tenant": "t1",
		"X-Custom": "v2",
	}, cfg.Observability.Webhook.Headers)
}

// Fix item 8: invalid AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED or _HEADERS fails startup cleanly.
func TestLoadConfig_ObservabilityWebhookInvalidEnvErrors(t *testing.T) {
	t.Run("invalid enabled value rejected", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)

		t.Setenv("AGENTFIELD_HOME", t.TempDir())
		t.Setenv("AGENTFIELD_CONFIG_FILE", "/dev/null")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "https://events.example.test/ingest")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "yes")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", "")

		_, err := loadConfig("")
		require.Error(t, err)
	})

	t.Run("invalid headers JSON rejected", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)

		t.Setenv("AGENTFIELD_HOME", t.TempDir())
		t.Setenv("AGENTFIELD_CONFIG_FILE", "/dev/null")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "https://events.example.test/ingest")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "true")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", `{not-valid-json`)

		_, err := loadConfig("")
		require.Error(t, err)
		require.Contains(t, err.Error(), "AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS")
	})
}
