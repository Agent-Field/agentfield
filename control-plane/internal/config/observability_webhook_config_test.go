package config

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// Validation contract item 1: YAML + env loading for observability.webhook.{enabled,url,secret,headers}.
func TestObservabilityWebhookConfig_YAMLAndEnv(t *testing.T) {
	t.Run("env only defaults enabled to true when url is set", func(t *testing.T) {
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "https://collector.example.test/events")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET", "top-secret-hmac")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", `{"Authorization":"Bearer tok","X-Env":"prod"}`)
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "")

		var cfg Config
		ApplyDefaults(&cfg)
		ApplyEnvOverrides(&cfg)

		require.True(t, cfg.Observability.Webhook.IsConfigured())
		require.True(t, cfg.Observability.Webhook.IsEnabled())
		require.Equal(t, "https://collector.example.test/events", cfg.Observability.Webhook.URL)
		require.Equal(t, "top-secret-hmac", cfg.Observability.Webhook.Secret)
		require.Equal(t, map[string]string{
			"Authorization": "Bearer tok",
			"X-Env":         "prod",
		}, cfg.Observability.Webhook.Headers)

		runtimeCfg := cfg.Observability.Webhook.ToTypesConfig()
		require.NotNil(t, runtimeCfg)
		require.True(t, runtimeCfg.Enabled)
		require.True(t, runtimeCfg.HasSecret)
		require.NotNil(t, runtimeCfg.Secret)
		require.Equal(t, "top-secret-hmac", *runtimeCfg.Secret)
		require.Equal(t, "Bearer tok", runtimeCfg.Headers["Authorization"])
	})

	t.Run("explicit enabled false keeps webhook configured but disabled", func(t *testing.T) {
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "https://collector.example.test/events")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "false")

		var cfg Config
		ApplyEnvOverrides(&cfg)

		require.True(t, cfg.Observability.Webhook.IsConfigured())
		require.False(t, cfg.Observability.Webhook.IsEnabled())
		runtimeCfg := cfg.Observability.Webhook.ToTypesConfig()
		require.NotNil(t, runtimeCfg)
		require.False(t, runtimeCfg.Enabled)
	})

	t.Run("yaml config loads and env overrides it", func(t *testing.T) {
		dir := t.TempDir()
		yamlPath := filepath.Join(dir, "agentfield.yaml")
		yamlContent := `
observability:
  webhook:
    enabled: true
    url: "https://yaml.example.test/hook"
    secret: "yaml-secret"
    headers:
      X-Source: "yaml"
`
		require.NoError(t, os.WriteFile(yamlPath, []byte(yamlContent), 0o600))

		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "")

		cfg, err := LoadConfig(yamlPath)
		require.NoError(t, err)
		require.Equal(t, "https://yaml.example.test/hook", cfg.Observability.Webhook.URL)
		require.Equal(t, "yaml-secret", cfg.Observability.Webhook.Secret)
		require.Equal(t, map[string]string{"X-Source": "yaml"}, cfg.Observability.Webhook.Headers)
		require.True(t, cfg.Observability.Webhook.IsEnabled())

		// Env overrides YAML values
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "https://env.example.test/hook")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", `{"X-Source":"env","X-Extra":"1"}`)
		cfg, err = LoadConfig(yamlPath)
		require.NoError(t, err)
		require.Equal(t, "https://env.example.test/hook", cfg.Observability.Webhook.URL)
		require.Equal(t, map[string]string{"X-Source": "env", "X-Extra": "1"}, cfg.Observability.Webhook.Headers)
	})

	t.Run("unconfigured returns nil runtime config", func(t *testing.T) {
		var cfg Config
		require.False(t, cfg.Observability.Webhook.IsConfigured())
		require.False(t, cfg.Observability.Webhook.IsEnabled())
		require.Nil(t, cfg.Observability.Webhook.ToTypesConfig())
		require.NoError(t, cfg.Observability.Webhook.Validate())
	})

	// Fix item 8: AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED accepts only true/false/1/0; rejects anything else.
	t.Run("enabled accepts true false 1 0 and rejects invalid values", func(t *testing.T) {
		for _, tc := range []struct {
			val  string
			want bool
		}{
			{"true", true},
			{"TRUE", true},
			{"1", true},
			{"false", false},
			{"FALSE", false},
			{"0", false},
		} {
			t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "https://collector.example.test/events")
			t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", tc.val)
			t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", "")

			var cfg Config
			ApplyEnvOverrides(&cfg)
			require.NoError(t, cfg.Observability.Webhook.Validate(), "value %q should be valid", tc.val)
			require.Equal(t, tc.want, cfg.Observability.Webhook.IsEnabled(), "value %q", tc.val)
		}

		for _, bad := range []string{"yes", "no", "on", "off", "enabled", "t", "f", "maybe"} {
			t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "https://collector.example.test/events")
			t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", bad)
			t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", "")

			var cfg Config
			ApplyEnvOverrides(&cfg)
			err := cfg.Observability.Webhook.Validate()
			require.Error(t, err, "value %q must be rejected", bad)
			require.Contains(t, err.Error(), "AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED")
		}
	})

	// Fix item 8: invalid AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS JSON is a startup error.
	t.Run("invalid headers JSON fails validation and LoadConfig", func(t *testing.T) {
		dir := t.TempDir()
		yamlPath := filepath.Join(dir, "agentfield.yaml")
		require.NoError(t, os.WriteFile(yamlPath, []byte("agentfield:\n  port: 8080\n"), 0o600))

		for _, bad := range []string{"{not-json", "null", `["a","b"]`, `"plain"`} {
			t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "https://collector.example.test/events")
			t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", bad)
			t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "")

			_, err := LoadConfig(yamlPath)
			require.Error(t, err, "headers %q must fail LoadConfig", bad)
			require.Contains(t, err.Error(), "AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS")
		}
	})
}
