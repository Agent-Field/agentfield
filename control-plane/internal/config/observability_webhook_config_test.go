package config

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// YAML + env loading for observability.webhook.{enabled,url,secret,headers}.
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

	// AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED accepts only true/false/1/0; rejects anything else.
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

	// Invalid AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS JSON is a startup error.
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

	t.Run("auto_redrive defaults to true and supports YAML and env overrides", func(t *testing.T) {
		var defaultCfg Config
		require.True(t, defaultCfg.Observability.Webhook.IsAutoRedriveEnabled())

		dir := t.TempDir()
		yamlPath := filepath.Join(dir, "agentfield.yaml")
		yamlContent := `
observability:
  webhook:
    url: "https://yaml.example.test/hook"
    auto_redrive: false
`
		require.NoError(t, os.WriteFile(yamlPath, []byte(yamlContent), 0o600))
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE", "")

		cfg, err := LoadConfig(yamlPath)
		require.NoError(t, err)
		require.False(t, cfg.Observability.Webhook.IsAutoRedriveEnabled())

		// Env overrides YAML
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE", "true")
		cfg, err = LoadConfig(yamlPath)
		require.NoError(t, err)
		require.True(t, cfg.Observability.Webhook.IsAutoRedriveEnabled())

		// Env false works even without static webhook URL
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE", "0")
		var envOnly Config
		ApplyEnvOverrides(&envOnly)
		require.NoError(t, envOnly.Observability.Webhook.Validate())
		require.False(t, envOnly.Observability.Webhook.IsAutoRedriveEnabled())

		// Invalid value rejected
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE", "sometimes")
		var badCfg Config
		ApplyEnvOverrides(&badCfg)
		err = badCfg.Observability.Webhook.Validate()
		require.Error(t, err)
		require.Contains(t, err.Error(), "AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE")
	})

	t.Run("auto_redrive_interval and auto_redrive_max_retries defaults, YAML, env, and validation", func(t *testing.T) {
		var defaultCfg Config
		require.Equal(t, time.Minute, defaultCfg.Observability.Webhook.GetAutoRedriveInterval())
		require.Equal(t, 10, defaultCfg.Observability.Webhook.GetAutoRedriveMaxRetries())
		require.NoError(t, defaultCfg.Observability.Webhook.Validate())

		dir := t.TempDir()
		yamlPath := filepath.Join(dir, "agentfield.yaml")
		yamlContent := `
observability:
  webhook:
    url: "https://yaml.example.test/hook"
    auto_redrive_interval: "45s"
    auto_redrive_max_retries: 7
`
		require.NoError(t, os.WriteFile(yamlPath, []byte(yamlContent), 0o600))
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_INTERVAL", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES", "")

		cfg, err := LoadConfig(yamlPath)
		require.NoError(t, err)
		require.Equal(t, 45*time.Second, cfg.Observability.Webhook.GetAutoRedriveInterval())
		require.Equal(t, 7, cfg.Observability.Webhook.GetAutoRedriveMaxRetries())

		// Env overrides YAML
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_INTERVAL", "2m")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES", "15")
		cfg, err = LoadConfig(yamlPath)
		require.NoError(t, err)
		require.Equal(t, 2*time.Minute, cfg.Observability.Webhook.GetAutoRedriveInterval())
		require.Equal(t, 15, cfg.Observability.Webhook.GetAutoRedriveMaxRetries())

		// Invalid interval rejected
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_INTERVAL", "-5s")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES", "")
		var badInterval Config
		ApplyEnvOverrides(&badInterval)
		err = badInterval.Observability.Webhook.Validate()
		require.Error(t, err)
		require.Contains(t, err.Error(), "AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_INTERVAL")

		// Invalid max retries rejected via env
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_INTERVAL", "")
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES", "0")
		var badRetries Config
		ApplyEnvOverrides(&badRetries)
		err = badRetries.Observability.Webhook.Validate()
		require.Error(t, err)
		require.Contains(t, err.Error(), "AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES")

		// Values below 1 rejected via YAML as well
		t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES", "")
		for _, badVal := range []string{"0", "-1"} {
			badYAMLPath := filepath.Join(dir, "bad_max_retries_"+badVal+".yaml")
			require.NoError(t, os.WriteFile(badYAMLPath, []byte("observability:\n  webhook:\n    url: \"https://yaml.example.test/hook\"\n    auto_redrive_max_retries: "+badVal+"\n"), 0o600))
			_, err = LoadConfig(badYAMLPath)
			require.Error(t, err, "auto_redrive_max_retries=%s must be refused", badVal)
			require.Contains(t, err.Error(), "auto_redrive_max_retries")
		}

		// Minimum valid value (1) accepted via YAML
		minYAMLPath := filepath.Join(dir, "min_max_retries.yaml")
		require.NoError(t, os.WriteFile(minYAMLPath, []byte("observability:\n  webhook:\n    url: \"https://yaml.example.test/hook\"\n    auto_redrive_max_retries: 1\n"), 0o600))
		cfg, err = LoadConfig(minYAMLPath)
		require.NoError(t, err)
		require.Equal(t, 1, cfg.Observability.Webhook.GetAutoRedriveMaxRetries())
	})
}

// A negative interval that arrives through YAML (where no env parser runs and
// so envErr stays nil) must be rejected by Validate itself, naming the field.
func TestObservabilityWebhookConfig_NegativeIntervalRejectedViaYAML(t *testing.T) {
	dir := t.TempDir()
	yamlPath := filepath.Join(dir, "negative_interval.yaml")
	require.NoError(t, os.WriteFile(yamlPath, []byte(`
observability:
  webhook:
    url: "https://yaml.example.test/hook"
    auto_redrive_interval: "-30s"
`), 0o600))
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL", "")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET", "")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS", "")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED", "")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE", "")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_INTERVAL", "")
	t.Setenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES", "")

	_, err := LoadConfig(yamlPath)
	require.Error(t, err, "negative auto_redrive_interval must be refused")
	require.Contains(t, err.Error(), "auto_redrive_interval must be positive")
	require.Contains(t, err.Error(), "-30s")

	// Validate is the gate: a struct carrying a negative interval and no env
	// error must surface the field error, not nil.
	direct := ObservabilityWebhookConfig{AutoRedriveInterval: -time.Second}
	err = direct.Validate()
	require.Error(t, err)
	require.Contains(t, err.Error(), "observability.webhook.auto_redrive_interval must be positive")
	require.Contains(t, err.Error(), "-1s")

	// Zero is allowed (it means "use the default") ...
	require.NoError(t, ObservabilityWebhookConfig{}.Validate())
	require.NoError(t, ObservabilityWebhookConfig{AutoRedriveInterval: time.Second}.Validate())
	// ... and the max-retries check still runs after a valid interval.
	zero := 0
	err = ObservabilityWebhookConfig{AutoRedriveInterval: time.Second, AutoRedriveMaxRetries: &zero}.Validate()
	require.Error(t, err)
	require.Contains(t, err.Error(), "auto_redrive_max_retries must be >= 1")
}
