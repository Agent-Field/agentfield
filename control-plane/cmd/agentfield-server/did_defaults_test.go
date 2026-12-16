package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/require"
)

func TestAgentFieldServer_DIDEnvVarBindings(t *testing.T) {
	t.Run("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION=true stays true", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_HOME", t.TempDir())
		t.Setenv("AGENTFIELD_CONFIG_FILE", "")
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION", "true")

		cfg, err := loadConfig("/dev/null")
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.True(t, cfg.Features.DID.VCRequirements.RequireVCForExecution,
			"setting AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION=true must not silently turn receipts off")
	})

	t.Run("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION=false disables execution receipts", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_HOME", t.TempDir())
		t.Setenv("AGENTFIELD_CONFIG_FILE", "")
		t.Setenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION", "false")

		cfg, err := loadConfig("/dev/null")
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
		require.True(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
	})

	t.Run("AGENTFIELD_FEATURES_DID_ENABLED=false disables DID", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_HOME", t.TempDir())
		t.Setenv("AGENTFIELD_CONFIG_FILE", "")
		t.Setenv("AGENTFIELD_FEATURES_DID_ENABLED", "false")

		cfg, err := loadConfig("/dev/null")
		require.NoError(t, err)
		require.False(t, cfg.Features.DID.Enabled)
	})

	t.Run("AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_ENABLED=true stays true", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_HOME", t.TempDir())
		t.Setenv("AGENTFIELD_CONFIG_FILE", "")
		t.Setenv("AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_ENABLED", "true")

		cfg, err := loadConfig("/dev/null")
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Keystore.BackupEnabled)
	})

	t.Run("explicit false in YAML turns off require_vc_execution while DID defaults on", func(t *testing.T) {
		viper.Reset()
		t.Cleanup(viper.Reset)
		t.Setenv("AGENTFIELD_HOME", t.TempDir())
		t.Setenv("AGENTFIELD_CONFIG_FILE", "")

		file := filepath.Join(t.TempDir(), "agentfield.yaml")
		require.NoError(t, os.WriteFile(file, []byte("features:\n  did:\n    vc_requirements:\n      require_vc_execution: false\n"), 0o644))

		cfg, err := loadConfig(file)
		require.NoError(t, err)
		require.True(t, cfg.Features.DID.Enabled)
		require.False(t, cfg.Features.DID.VCRequirements.RequireVCForExecution)
		require.True(t, cfg.Features.DID.VCRequirements.PersistExecutionVC)
	})
}
