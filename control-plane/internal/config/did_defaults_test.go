package config

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func writeTempYAML(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "agentfield.yaml")
	require.NoError(t, os.WriteFile(path, []byte(content), 0o644))
	return path
}

func TestLoadConfig_DIDDefaultsWhenOmitted(t *testing.T) {
	path := writeTempYAML(t, "agentfield:\n  port: 8080\n")

	cfg, err := LoadConfig(path)
	require.NoError(t, err)

	require.True(t, cfg.Features.DID.Enabled, "DID should default to enabled when omitted")
	require.Equal(t, "did:key", cfg.Features.DID.Method)
	require.Equal(t, "Ed25519", cfg.Features.DID.KeyAlgorithm)
	require.Equal(t, "BIP32", cfg.Features.DID.DerivationMethod)
	require.Equal(t, 90, cfg.Features.DID.KeyRotationDays)

	require.True(t, cfg.Features.DID.VCRequirements.RequireVCForRegistration)
	require.True(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	require.True(t, cfg.Features.DID.VCRequirements.RequireVCForCrossAgent)
	require.False(t, cfg.Features.DID.VCRequirements.StoreInputOutput)
	require.True(t, cfg.Features.DID.VCRequirements.HashSensitiveData)
	require.True(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
	require.Equal(t, "inline", cfg.Features.DID.VCRequirements.StorageMode)

	require.Equal(t, "local", cfg.Features.DID.Keystore.Type)
	require.Equal(t, "./data/keys", cfg.Features.DID.Keystore.Path)
	require.Equal(t, "AES-256-GCM", cfg.Features.DID.Keystore.Encryption)
	require.True(t, cfg.Features.DID.Keystore.BackupEnabled)
	require.Equal(t, "24h", cfg.Features.DID.Keystore.BackupInterval)
}

func TestLoadConfig_DIDExplicitFalseInYAML(t *testing.T) {
	t.Run("features.did.enabled false disables DID", func(t *testing.T) {
		path := writeTempYAML(t, "features:\n  did:\n    enabled: false\n")
		cfg, err := LoadConfig(path)
		require.NoError(t, err)
		require.False(t, cfg.Features.DID.Enabled)
	})

	t.Run("explicit false on individual VC and keystore bools is preserved", func(t *testing.T) {
		path := writeTempYAML(t, `features:
  did:
    vc_requirements:
      require_vc_execution: false
      persist_execution_vc: false
    keystore:
      backup_enabled: false
`)
		cfg, err := LoadConfig(path)
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled, "omitted features.did.enabled must still default to true")
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
		require.False(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForRegistration)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForCrossAgent)
		require.True(t, cfg.Features.DID.VCRequirements.HashSensitiveData)
		require.False(t, cfg.Features.DID.Keystore.BackupEnabled)
	})
}

func TestLoadConfig_DIDEnvVars(t *testing.T) {
	t.Run("AGENTFIELD_FEATURES_DID_ENABLED=false disables DID", func(t *testing.T) {
		t.Setenv("AGENTFIELD_FEATURES_DID_ENABLED", "false")
		path := writeTempYAML(t, "agentfield:\n  port: 8080\n")

		cfg, err := LoadConfig(path)
		require.NoError(t, err)
		require.False(t, cfg.Features.DID.Enabled)
	})

	t.Run("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION=false disables execution receipts", func(t *testing.T) {
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION", "false")
		path := writeTempYAML(t, "agentfield:\n  port: 8080\n")

		cfg, err := LoadConfig(path)
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
		require.True(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
	})

	t.Run("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION=true keeps execution receipts on", func(t *testing.T) {
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION", "true")
		path := writeTempYAML(t, "agentfield:\n  port: 8080\n")

		cfg, err := LoadConfig(path)
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	})

	t.Run("AGENTFIELD_FEATURES_DID_ENABLED=true overrides YAML false and applies sub-defaults", func(t *testing.T) {
		t.Setenv("AGENTFIELD_FEATURES_DID_ENABLED", "true")
		path := writeTempYAML(t, "features:\n  did:\n    enabled: false\n")

		cfg, err := LoadConfig(path)
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.Equal(t, "did:key", cfg.Features.DID.Method)
		require.Equal(t, "./data/keys", cfg.Features.DID.Keystore.Path)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	})
}

// ApplyDIDDefaults must fill only the DID block: a caller that has already
// decided the rest of its configuration (the --vc-execution flag branches of
// both server entry points) must not have unrelated zero values rewritten the
// way ApplyDefaults would rewrite them.
func TestApplyDIDDefaults_FillsOnlyDIDBlock(t *testing.T) {
	cfg := &Config{}
	cfg.AgentField.ExecutionQueue.AgentCallTimeout = 0

	ApplyDIDDefaults(cfg)

	require.Zero(t, cfg.AgentField.ExecutionQueue.AgentCallTimeout,
		"an explicit agent_call_timeout of 0 must be kept, not reset to the default")
	require.Empty(t, cfg.Logging.Level, "non-DID defaults must not be applied")
	require.Nil(t, cfg.AgentField.NodeHealth.AgentOrphanReapEnabled, "non-DID defaults must not be applied")

	require.True(t, cfg.Features.DID.Enabled)
	require.Equal(t, "did:key", cfg.Features.DID.Method)
	require.Equal(t, "Ed25519", cfg.Features.DID.KeyAlgorithm)
	require.Equal(t, "BIP32", cfg.Features.DID.DerivationMethod)
	require.Equal(t, 90, cfg.Features.DID.KeyRotationDays)
	require.Equal(t, "local", cfg.Features.DID.Keystore.Type)
	require.Equal(t, "./data/keys", cfg.Features.DID.Keystore.Path)
	require.Equal(t, "AES-256-GCM", cfg.Features.DID.Keystore.Encryption)
	require.True(t, cfg.Features.DID.Keystore.BackupEnabled)
	require.Equal(t, "24h", cfg.Features.DID.Keystore.BackupInterval)
	require.True(t, cfg.Features.DID.VCRequirements.RequireVCForRegistration)
	require.True(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	require.True(t, cfg.Features.DID.VCRequirements.RequireVCForCrossAgent)
	require.True(t, cfg.Features.DID.VCRequirements.HashSensitiveData)
	require.True(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
}

func TestApplyDIDDefaults_ExplicitlyDisabledStaysOff(t *testing.T) {
	cfg := &Config{}
	cfg.Features.DID.enabledSet = true
	cfg.Features.DID.Enabled = false

	ApplyDIDDefaults(cfg)

	require.False(t, cfg.Features.DID.Enabled, "an explicit enabled: false must stay off")
	require.Empty(t, cfg.Features.DID.Method, "sub-defaults must not be filled for a disabled DID block")
	require.Empty(t, cfg.Features.DID.Keystore.Path)
	require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	require.False(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
}

func TestApplyDIDDefaults_NilSafe(t *testing.T) {
	require.NotPanics(t, func() { ApplyDIDDefaults(nil) })
}
