package main

import (
	"testing"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/require"
)

func TestAFServer_DIDDefaultsWhenOmitted(t *testing.T) {
	t.Run("no config file (/dev/null)", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_HOME", t.TempDir())
		t.Setenv("AGENTFIELD_CONFIG_FILE", "")

		cfg, err := loadConfig("/dev/null")
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.Equal(t, "did:key", cfg.Features.DID.Method)
		require.Equal(t, "./data/keys", cfg.Features.DID.Keystore.Path)
		require.True(t, cfg.Features.DID.Keystore.BackupEnabled)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
		require.True(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForRegistration)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForCrossAgent)
		require.True(t, cfg.Features.DID.VCRequirements.HashSensitiveData)
		require.Equal(t, "inline", cfg.Features.DID.VCRequirements.StorageMode)
	})

	t.Run("minimal YAML without features.did", func(t *testing.T) {
		cmd := serverCommandWithConfig(t, "agentfield:\n  port: 8080\n")
		cfg, err := loadServerConfig(cmd)
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
		require.True(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
	})
}

func TestAFServer_DIDExplicitFalseInYAML(t *testing.T) {
	t.Run("features.did.enabled false", func(t *testing.T) {
		cmd := serverCommandWithConfig(t, "features:\n  did:\n    enabled: false\n")
		cfg, err := loadServerConfig(cmd)
		require.NoError(t, err)
		require.False(t, cfg.Features.DID.Enabled)
	})

	t.Run("require_vc_execution false", func(t *testing.T) {
		cmd := serverCommandWithConfig(t, "features:\n  did:\n    vc_requirements:\n      require_vc_execution: false\n")
		cfg, err := loadServerConfig(cmd)
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
		require.True(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
	})
}

func TestAFServer_DIDEnvVars(t *testing.T) {
	t.Run("AGENTFIELD_FEATURES_DID_ENABLED=false disables DID", func(t *testing.T) {
		t.Setenv("AGENTFIELD_FEATURES_DID_ENABLED", "false")
		cmd := serverCommandWithConfig(t, "agentfield:\n  port: 8080\n")
		cfg, err := loadServerConfig(cmd)
		require.NoError(t, err)
		require.False(t, cfg.Features.DID.Enabled)
	})

	t.Run("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION=true keeps receipts on", func(t *testing.T) {
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION", "true")
		cmd := serverCommandWithConfig(t, "agentfield:\n  port: 8080\n")
		cfg, err := loadServerConfig(cmd)
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	})

	t.Run("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION=false turns receipts off", func(t *testing.T) {
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION", "false")
		cmd := serverCommandWithConfig(t, "agentfield:\n  port: 8080\n")
		cfg, err := loadServerConfig(cmd)
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	})
}

func TestAFServer_NoVCExecutionFlag(t *testing.T) {
	cmd := serverCommandWithConfig(t, "agentfield:\n  port: 8080\n", "--no-vc-execution")
	cfg, err := loadServerConfig(cmd)
	require.NoError(t, err)
	require.True(t, cfg.Features.DID.Enabled)
	require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	require.False(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
}

// --vc-execution re-apply must touch only the DID block: a value that
// ApplyDefaults would reset (an explicit agent call timeout of 0) is kept.
func TestAFServer_VCExecutionFlagKeepsNonDIDValues(t *testing.T) {
	viper.Reset()
	t.Cleanup(viper.Reset)
	t.Setenv("AGENTFIELD_HOME", t.TempDir())
	t.Setenv("AGENTFIELD_CONFIG_FILE", "")
	t.Setenv("AGENTFIELD_AGENT_CALL_TIMEOUT", "0")

	cmd := serverCommandWithConfig(t, "agentfield:\n  port: 8080\n", "--vc-execution")
	cfg, err := loadServerConfig(cmd)
	require.NoError(t, err)

	require.Zero(t, cfg.AgentField.ExecutionQueue.AgentCallTimeout,
		"--vc-execution must not reset the agent call timeout to the default")
	require.True(t, cfg.Features.DID.Enabled)
	require.True(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	require.True(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
}
