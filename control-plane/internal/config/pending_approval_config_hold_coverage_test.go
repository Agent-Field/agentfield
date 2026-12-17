package config

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestPendingApprovalConfig_AdditionalCoverage(t *testing.T) {
	// EffectivePendingApprovalWaitTimeout returns positive configured value.
	auth := AuthorizationConfig{PendingApprovalWaitTimeout: 45 * time.Second}
	require.Equal(t, 45*time.Second, auth.EffectivePendingApprovalWaitTimeout())

	// applyDefaults logs warning and normalizes unknown pending_approval_policy to "reject".
	cfg := &Config{}
	cfg.Features.DID.Authorization.PendingApprovalPolicy = "bogus-policy"
	ApplyDefaults(cfg)
	require.Equal(t, "reject", cfg.Features.DID.Authorization.PendingApprovalPolicy)

	// ApplyEnvOverrides accepts "WAIT" (case-insensitive) and sets DefaultPendingApprovalPolicy.
	t.Setenv("AGENTFIELD_AUTHORIZATION_PENDING_APPROVAL_POLICY", "WAIT")
	cfgEnv := &Config{}
	cfgEnv.Features.DID.Authorization.PendingApprovalPolicy = "reject"
	ApplyEnvOverrides(cfgEnv)
	require.Equal(t, DefaultPendingApprovalPolicy, cfgEnv.Features.DID.Authorization.PendingApprovalPolicy)
}
