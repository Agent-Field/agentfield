package config

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestDIDConfig_UnmarshalYAML_Errors(t *testing.T) {
	t.Run("DIDConfig rejects non-bool enabled", func(t *testing.T) {
		var cfg DIDConfig
		err := yaml.Unmarshal([]byte("enabled: [1, 2]\n"), &cfg)
		require.Error(t, err)
		require.False(t, cfg.enabledSet)
	})

	t.Run("VCRequirements rejects non-bool require_vc_registration", func(t *testing.T) {
		var req VCRequirements
		err := yaml.Unmarshal([]byte("require_vc_registration: [1, 2]\n"), &req)
		require.Error(t, err)
		require.False(t, req.requireVCForRegistrationSet)
	})

	t.Run("KeystoreConfig rejects non-bool backup_enabled", func(t *testing.T) {
		var ks KeystoreConfig
		err := yaml.Unmarshal([]byte("backup_enabled: {nested: true}\n"), &ks)
		require.Error(t, err)
		require.False(t, ks.backupEnabledSet)
	})
}

func TestLoadConfig_VCRequirementsAllExplicitFalseInYAML(t *testing.T) {
	path := writeTempYAML(t, `features:
  did:
    vc_requirements:
      require_vc_registration: false
      require_vc_execution: false
      require_vc_cross_agent: false
      store_input_output: true
      hash_sensitive_data: false
      persist_execution_vc: false
      storage_mode: external
    keystore:
      backup_enabled: false
`)
	cfg, err := LoadConfig(path)
	require.NoError(t, err)

	require.True(t, cfg.Features.DID.Enabled)
	require.False(t, cfg.Features.DID.VCRequirements.RequireVCForRegistration)
	require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	require.False(t, cfg.Features.DID.VCRequirements.RequireVCForCrossAgent)
	require.True(t, cfg.Features.DID.VCRequirements.StoreInputOutput)
	require.False(t, cfg.Features.DID.VCRequirements.HashSensitiveData)
	require.False(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
	require.Equal(t, "external", cfg.Features.DID.VCRequirements.StorageMode)
	require.False(t, cfg.Features.DID.Keystore.BackupEnabled)
}

func TestBindDIDEnvVars_NilAndAllBindings(t *testing.T) {
	require.NotPanics(t, func() { BindDIDEnvVars(nil) })

	t.Setenv("AGENTFIELD_FEATURES_DID_ENABLED", "true")
	t.Setenv("AGENTFIELD_FEATURES_DID_METHOD", "did:web")
	t.Setenv("AGENTFIELD_FEATURES_DID_KEY_ALGORITHM", "Secp256k1")
	t.Setenv("AGENTFIELD_FEATURES_DID_DERIVATION_METHOD", "SLIP10")
	t.Setenv("AGENTFIELD_FEATURES_DID_KEY_ROTATION_DAYS", "30")
	t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_REGISTRATION", "false")
	t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION", "false")
	t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_CROSS_AGENT", "false")
	t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORE_INPUT_OUTPUT", "true")
	t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_HASH_SENSITIVE_DATA", "false")
	t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_PERSIST_EXECUTION_VC", "false")
	t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORAGE_MODE", "external")
	t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_TYPE", "memory")
	t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_PATH", "/tmp/bound-keys")
	t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION", "ChaCha20-Poly1305")
	t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION_PASSPHRASE", "bound-pass")
	t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_ENABLED", "false")
	t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_INTERVAL", "6h")

	v := viper.New()
	v.AutomaticEnv()
	BindDIDEnvVars(v)

	var cfg Config
	require.NoError(t, v.Unmarshal(&cfg))
	MarkDIDConfigIfSet(v, &cfg)
	ApplyDefaults(&cfg)

	require.True(t, cfg.Features.DID.Enabled)
	require.Equal(t, "did:web", cfg.Features.DID.Method)
	require.Equal(t, "Secp256k1", cfg.Features.DID.KeyAlgorithm)
	require.Equal(t, "SLIP10", cfg.Features.DID.DerivationMethod)
	require.Equal(t, 30, cfg.Features.DID.KeyRotationDays)
	require.False(t, cfg.Features.DID.VCRequirements.RequireVCForRegistration)
	require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
	require.False(t, cfg.Features.DID.VCRequirements.RequireVCForCrossAgent)
	require.True(t, cfg.Features.DID.VCRequirements.StoreInputOutput)
	require.False(t, cfg.Features.DID.VCRequirements.HashSensitiveData)
	require.False(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
	require.Equal(t, "external", cfg.Features.DID.VCRequirements.StorageMode)
	require.Equal(t, "memory", cfg.Features.DID.Keystore.Type)
	require.Equal(t, "/tmp/bound-keys", cfg.Features.DID.Keystore.Path)
	require.Equal(t, "ChaCha20-Poly1305", cfg.Features.DID.Keystore.Encryption)
	require.Equal(t, "bound-pass", cfg.Features.DID.Keystore.EncryptionPassphrase)
	require.False(t, cfg.Features.DID.Keystore.BackupEnabled)
	require.Equal(t, "6h", cfg.Features.DID.Keystore.BackupInterval)
}

func TestMarkDIDConfigIfSet_NilSafeAndExplicitFalsePreserved(t *testing.T) {
	require.NotPanics(t, func() {
		MarkDIDConfigIfSet(nil, nil)
		MarkDIDConfigIfSet(nil, &Config{})
		MarkDIDConfigIfSet(viper.New(), nil)
	})

	t.Run("preserves explicit enabled=false through Viper", func(t *testing.T) {
		path := writeTempYAML(t, "features:\n  did:\n    enabled: false\n")
		v := viper.New()
		v.SetConfigFile(path)
		require.NoError(t, v.ReadInConfig())

		var cfg Config
		require.NoError(t, v.Unmarshal(&cfg))
		MarkDIDConfigIfSet(v, &cfg)
		ApplyDefaults(&cfg)

		require.False(t, cfg.Features.DID.Enabled)
	})

	t.Run("preserves explicit false on all VC and keystore bools through Viper", func(t *testing.T) {
		path := writeTempYAML(t, `features:
  did:
    enabled: true
    vc_requirements:
      require_vc_registration: false
      require_vc_execution: false
      require_vc_cross_agent: false
      hash_sensitive_data: false
      persist_execution_vc: false
    keystore:
      backup_enabled: false
`)
		v := viper.New()
		v.SetConfigFile(path)
		require.NoError(t, v.ReadInConfig())

		var cfg Config
		require.NoError(t, v.Unmarshal(&cfg))
		MarkDIDConfigIfSet(v, &cfg)
		ApplyDIDDefaults(&cfg)

		require.True(t, cfg.Features.DID.Enabled)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForRegistration)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForCrossAgent)
		require.False(t, cfg.Features.DID.VCRequirements.HashSensitiveData)
		require.False(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
		require.False(t, cfg.Features.DID.Keystore.BackupEnabled)
	})
}

func TestApplyEnvOverrides_AllDIDEnvVarsAndInvalidInputs(t *testing.T) {
	t.Run("valid DID env vars override defaults and preserve explicit false", func(t *testing.T) {
		t.Setenv("AGENTFIELD_FEATURES_DID_METHOD", "did:web")
		t.Setenv("AGENTFIELD_FEATURES_DID_KEY_ALGORITHM", "Secp256k1")
		t.Setenv("AGENTFIELD_FEATURES_DID_DERIVATION_METHOD", "SLIP10")
		t.Setenv("AGENTFIELD_FEATURES_DID_KEY_ROTATION_DAYS", "180")
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_REGISTRATION", "false")
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION", "false")
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_CROSS_AGENT", "false")
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORE_INPUT_OUTPUT", "true")
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_HASH_SENSITIVE_DATA", "false")
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_PERSIST_EXECUTION_VC", "false")
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORAGE_MODE", "external")
		t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_TYPE", "memory")
		customKeyDir := filepath.Join(t.TempDir(), "keys")
		t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_PATH", customKeyDir)
		t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION", "ChaCha20-Poly1305")
		t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION_PASSPHRASE", "override-pass")
		t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_ENABLED", "false")
		t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_INTERVAL", "12h")

		cfg := &Config{}
		ApplyDefaults(cfg)
		ApplyEnvOverrides(cfg)
		// Re-running ApplyDIDDefaults verifies explicit-false tracking sticks.
		ApplyDIDDefaults(cfg)

		require.True(t, cfg.Features.DID.Enabled)
		require.Equal(t, "did:web", cfg.Features.DID.Method)
		require.Equal(t, "Secp256k1", cfg.Features.DID.KeyAlgorithm)
		require.Equal(t, "SLIP10", cfg.Features.DID.DerivationMethod)
		require.Equal(t, 180, cfg.Features.DID.KeyRotationDays)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForRegistration)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForCrossAgent)
		require.True(t, cfg.Features.DID.VCRequirements.StoreInputOutput)
		require.False(t, cfg.Features.DID.VCRequirements.HashSensitiveData)
		require.False(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
		require.Equal(t, "external", cfg.Features.DID.VCRequirements.StorageMode)
		require.Equal(t, "memory", cfg.Features.DID.Keystore.Type)
		require.Equal(t, customKeyDir, cfg.Features.DID.Keystore.Path)
		require.Equal(t, "ChaCha20-Poly1305", cfg.Features.DID.Keystore.Encryption)
		require.Equal(t, "override-pass", cfg.Features.DID.Keystore.EncryptionPassphrase)
		require.False(t, cfg.Features.DID.Keystore.BackupEnabled)
		require.Equal(t, "12h", cfg.Features.DID.Keystore.BackupInterval)
	})

	t.Run("invalid bool, int, and duration env vars keep existing values", func(t *testing.T) {
		t.Setenv("AGENTFIELD_FEATURES_DID_ENABLED", "not-a-bool")
		t.Setenv("AGENTFIELD_FEATURES_DID_KEY_ROTATION_DAYS", "not-an-int")
		t.Setenv("AGENTFIELD_EXECUTION_RETRY_BACKOFF", "not-a-duration")

		cfg := &Config{}
		ApplyDefaults(cfg)
		cfg.AgentField.ExecutionCleanup.RetryBackoff = 5 * time.Second
		ApplyEnvOverrides(cfg)

		require.True(t, cfg.Features.DID.Enabled)
		require.Equal(t, 90, cfg.Features.DID.KeyRotationDays)
		require.Equal(t, 5*time.Second, cfg.AgentField.ExecutionCleanup.RetryBackoff)
	})
}
