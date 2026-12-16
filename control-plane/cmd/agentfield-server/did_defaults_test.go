package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/server"
	"github.com/spf13/cobra"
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

// runServerWithoutServer drives runServer through its injection points and
// returns the config the server was created with, without starting a server.
// It waits for the start goroutine before returning so the injection points
// are never restored while that goroutine can still read them.
func runServerWithoutServer(t *testing.T, cfg *config.Config, flags map[string]string) *config.Config {
	t.Helper()

	loadOrig := loadConfigFunc
	newOrig := newAgentFieldServerFunc
	buildOrig := buildUIFunc
	openOrig := openBrowserFunc
	sleepOrig := sleepFunc
	waitOrig := waitForShutdownFunc
	startOrig := startAgentFieldServerFunc
	t.Cleanup(func() {
		loadConfigFunc = loadOrig
		newAgentFieldServerFunc = newOrig
		buildUIFunc = buildOrig
		openBrowserFunc = openOrig
		sleepFunc = sleepOrig
		waitForShutdownFunc = waitOrig
		startAgentFieldServerFunc = startOrig
	})
	loadConfigFunc = func(string) (*config.Config, error) { return cfg, nil }

	var gotCfg *config.Config
	newAgentFieldServerFunc = func(c *config.Config) (*server.AgentFieldServer, error) {
		gotCfg = c
		return &server.AgentFieldServer{}, nil
	}
	buildUIFunc = func(*config.Config) error { return nil }
	openBrowserFunc = func(string) {}
	sleepFunc = func(time.Duration) {}
	waitForShutdownFunc = func() {}

	started := make(chan struct{})
	startAgentFieldServerFunc = func(*server.AgentFieldServer) error {
		close(started)
		return nil
	}

	cmd := &cobra.Command{}
	cmd.Flags().String("config", "", "")
	cmd.Flags().String("storage-mode", "", "")
	cmd.Flags().String("postgres-url", "", "")
	cmd.Flags().Int("port", 0, "")
	cmd.Flags().String("host", "", "")
	cmd.Flags().Bool("backend-only", false, "")
	cmd.Flags().Bool("ui-dev", false, "")
	cmd.Flags().Bool("open", true, "")
	cmd.Flags().Bool("no-vc-execution", false, "")
	cmd.Flags().Bool("vc-execution", false, "")
	if err := cmd.Flags().Set("host", "127.0.0.1"); err != nil {
		t.Fatal(err)
	}
	if err := cmd.Flags().Set("backend-only", "true"); err != nil {
		t.Fatal(err)
	}
	for name, value := range flags {
		if err := cmd.Flags().Set(name, value); err != nil {
			t.Fatalf("failed to set --%s: %v", name, err)
		}
	}

	runServer(cmd, nil)
	<-started

	if gotCfg == nil {
		t.Fatal("expected server creation to be invoked")
	}
	return gotCfg
}

// The execution-VC flags must be testable without starting a server: both
// branches only edit the loaded config, and every step past config loading is
// an injection point.
func TestAgentFieldServer_VCExecutionFlags(t *testing.T) {
	t.Run("--vc-execution keeps a value ApplyDefaults would reset", func(t *testing.T) {
		// An explicit agent call timeout of 0 (AGENTFIELD_AGENT_CALL_TIMEOUT=0s
		// in the environment) means "no timeout"; ApplyDefaults would replace
		// it with the default. --vc-execution re-applies only the DID defaults.
		// Start from DID off so the flag branch is what turns it on.
		cfg := &config.Config{}
		cfg.AgentField.ExecutionQueue.AgentCallTimeout = 0

		got := runServerWithoutServer(t, cfg, map[string]string{"vc-execution": "true"})

		require.Zero(t, got.AgentField.ExecutionQueue.AgentCallTimeout,
			"--vc-execution must not reset the agent call timeout to the default")
		require.True(t, got.Features.DID.Enabled)
		require.True(t, got.Features.DID.VCRequirements.RequireVCForExecution)
		require.True(t, got.Features.DID.VCRequirements.PersistExecutionVC)
		// The DID defaults were applied, so the flag branch did run.
		require.Equal(t, "did:key", got.Features.DID.Method)
	})

	t.Run("--no-vc-execution turns execution receipts off and leaves DID on", func(t *testing.T) {
		cfg := &config.Config{}
		cfg.Features.DID.Enabled = true
		cfg.Features.DID.VCRequirements.RequireVCForExecution = true
		cfg.Features.DID.VCRequirements.PersistExecutionVC = true
		cfg.AgentField.ExecutionQueue.AgentCallTimeout = 0

		got := runServerWithoutServer(t, cfg, map[string]string{"no-vc-execution": "true"})

		require.False(t, got.Features.DID.VCRequirements.RequireVCForExecution,
			"--no-vc-execution must disable the VC requirement for execution")
		require.False(t, got.Features.DID.VCRequirements.PersistExecutionVC,
			"--no-vc-execution must disable execution VC persistence")
		require.True(t, got.Features.DID.Enabled, "--no-vc-execution must not disable the DID system")
		require.Zero(t, got.AgentField.ExecutionQueue.AgentCallTimeout,
			"--no-vc-execution must not re-apply defaults")
	})

	t.Run("--no-vc-execution wins over --vc-execution", func(t *testing.T) {
		cfg := &config.Config{}
		cfg.Features.DID.Enabled = true
		cfg.Features.DID.VCRequirements.RequireVCForExecution = true
		cfg.Features.DID.VCRequirements.PersistExecutionVC = true

		got := runServerWithoutServer(t, cfg, map[string]string{"no-vc-execution": "true", "vc-execution": "true"})

		require.False(t, got.Features.DID.VCRequirements.RequireVCForExecution)
		require.False(t, got.Features.DID.VCRequirements.PersistExecutionVC)
	})
}
