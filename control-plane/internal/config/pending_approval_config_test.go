package config

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestAuthorizationConfig_PendingApprovalDefaultsAndEnvOverrides(t *testing.T) {
	t.Run("zero struct effective defaults", func(t *testing.T) {
		var cfg AuthorizationConfig
		require.Equal(t, "wait", cfg.EffectivePendingApprovalPolicy())
		require.True(t, cfg.HoldPendingApprovalEnabled())
		require.Equal(t, 30*time.Minute, cfg.EffectivePendingApprovalWaitTimeout())
		require.Equal(t, 100, cfg.EffectiveMaxPendingApprovalCallsPerAgent())
		require.Equal(t, 1000, cfg.EffectiveMaxPendingApprovalCallsTotal())
		require.Equal(t, 15*time.Second, cfg.EffectivePostApprovalReadyGrace())
	})

	t.Run("non-positive wait timeout normalizes to 30m in YAML and env", func(t *testing.T) {
		tmp := t.TempDir()
		yamlPath := filepath.Join(tmp, "agentfield.yaml")
		require.NoError(t, os.WriteFile(yamlPath, []byte(`
features:
  did:
    authorization:
      enabled: true
      pending_approval_policy: "wait"
      pending_approval_wait_timeout: "-5s"
      max_pending_approval_calls_per_agent: 42
      max_pending_approval_calls_total: 420
      post_approval_ready_grace: "20s"
`), 0o600))

		loaded, err := LoadConfig(yamlPath)
		require.NoError(t, err)
		auth := loaded.Features.DID.Authorization
		require.Equal(t, "wait", auth.PendingApprovalPolicy)
		require.Equal(t, 30*time.Minute, auth.PendingApprovalWaitTimeout)
		require.Equal(t, 42, auth.MaxPendingApprovalCallsPerAgent)
		require.Equal(t, 420, auth.MaxPendingApprovalCallsTotal)
		require.Equal(t, 20*time.Second, auth.PostApprovalReadyGrace)

		t.Setenv("AGENTFIELD_AUTHORIZATION_PENDING_APPROVAL_POLICY", "reject")
		t.Setenv("AGENTFIELD_AUTHORIZATION_PENDING_APPROVAL_WAIT_TIMEOUT", "0s")
		t.Setenv("AGENTFIELD_AUTHORIZATION_MAX_PENDING_APPROVAL_CALLS_PER_AGENT", "55")
		t.Setenv("AGENTFIELD_AUTHORIZATION_MAX_PENDING_APPROVAL_CALLS_TOTAL", "550")
		t.Setenv("AGENTFIELD_AUTHORIZATION_POST_APPROVAL_READY_GRACE", "25s")

		ApplyEnvOverrides(loaded)
		auth = loaded.Features.DID.Authorization
		require.Equal(t, "reject", auth.PendingApprovalPolicy)
		require.False(t, auth.HoldPendingApprovalEnabled())
		require.Equal(t, 30*time.Minute, auth.PendingApprovalWaitTimeout)
		require.Equal(t, 55, auth.MaxPendingApprovalCallsPerAgent)
		require.Equal(t, 550, auth.MaxPendingApprovalCallsTotal)
		require.Equal(t, 25*time.Second, auth.PostApprovalReadyGrace)
	})

	t.Run("unknown policy string fails safe to reject and invalid timeout env is ignored", func(t *testing.T) {
		cfg := AuthorizationConfig{PendingApprovalPolicy: "rejct"}
		require.Equal(t, "reject", cfg.EffectivePendingApprovalPolicy())
		require.False(t, cfg.HoldPendingApprovalEnabled())

		full := &Config{}
		ApplyDefaults(full)
		full.Features.DID.Authorization.PendingApprovalWaitTimeout = 10 * time.Minute
		t.Setenv("AGENTFIELD_AUTHORIZATION_PENDING_APPROVAL_POLICY", "rejct")
		t.Setenv("AGENTFIELD_AUTHORIZATION_PENDING_APPROVAL_WAIT_TIMEOUT", "not-a-duration")
		ApplyEnvOverrides(full)
		require.Equal(t, "reject", full.Features.DID.Authorization.PendingApprovalPolicy)
		require.Equal(t, 10*time.Minute, full.Features.DID.Authorization.PendingApprovalWaitTimeout)
	})
}
