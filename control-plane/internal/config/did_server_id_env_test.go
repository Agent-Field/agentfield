package config

import (
	"testing"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/require"
)

// AGENTFIELD_DID_SERVER_ID is the only documented server-ID variable. The
// AGENTFIELD_FEATURES_DID_SERVER_ID spelling is not a supported surface: it
// must not set features.did.server_id through either the env-override pass or
// the Viper binding used by both server entry points.
func TestApplyEnvOverrides_ServerID(t *testing.T) {
	t.Run("AGENTFIELD_FEATURES_DID_SERVER_ID does not set the server ID", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_FEATURES_DID_SERVER_ID", "  features-set-id  ")
		t.Setenv("AGENTFIELD_DID_SERVER_ID", "")

		cfg := &Config{}
		ApplyEnvOverrides(cfg)

		require.Empty(t, cfg.Features.DID.ServerID,
			"the undocumented AGENTFIELD_FEATURES_DID_SERVER_ID must not set features.did.server_id")
	})

	t.Run("AGENTFIELD_DID_SERVER_ID is trimmed and applied", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_DID_SERVER_ID", "  doc-id  ")
		t.Setenv("AGENTFIELD_FEATURES_DID_SERVER_ID", "")

		cfg := &Config{}
		ApplyEnvOverrides(cfg)

		require.Equal(t, "doc-id", cfg.Features.DID.ServerID)
	})

	t.Run("both set: the documented variable wins", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_DID_SERVER_ID", "doc-id")
		t.Setenv("AGENTFIELD_FEATURES_DID_SERVER_ID", "features-set-id")

		cfg := &Config{}
		ApplyEnvOverrides(cfg)

		require.Equal(t, "doc-id", cfg.Features.DID.ServerID)
	})

	t.Run("Viper binding does not map AGENTFIELD_FEATURES_DID_SERVER_ID", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_FEATURES_DID_SERVER_ID", "features-set-id")
		t.Setenv("AGENTFIELD_DID_SERVER_ID", "")

		v := viper.New()
		v.AutomaticEnv()
		BindDIDEnvVars(v)

		var cfg Config
		require.NoError(t, v.Unmarshal(&cfg))
		require.Empty(t, cfg.Features.DID.ServerID,
			"features.did.server_id must have no AGENTFIELD_FEATURES_DID_SERVER_ID binding")
	})

	t.Run("LoadConfig leaves the server ID empty with only AGENTFIELD_FEATURES_DID_SERVER_ID", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_FEATURES_DID_SERVER_ID", "  features-set-id  ")
		t.Setenv("AGENTFIELD_DID_SERVER_ID", "")
		path := writeTempYAML(t, "agentfield:\n  port: 8080\n")

		cfg, err := LoadConfig(path)
		require.NoError(t, err)

		require.Empty(t, cfg.Features.DID.ServerID)
	})
}
