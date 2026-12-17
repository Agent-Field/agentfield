package storage

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestLocalStorage_AgentTagVCSentinels(t *testing.T) {
	ls, ctx := setupTestStorage(t)
	defer ls.Close(ctx)

	_, err := ls.GetAgentTagVC(ctx, "missing-agent")
	require.ErrorIs(t, err, ErrAgentTagVCNotFound)
	require.EqualError(t, err, "agent tag VC not found for agent missing-agent")

	err = ls.RevokeAgentTagVC(ctx, "missing-agent")
	require.ErrorIs(t, err, ErrNoActiveAgentTagVC)
	require.EqualError(t, err, "no active agent tag VC found for agent missing-agent")

	require.NoError(t, ls.StoreAgentTagVC(ctx, "agent-sentinel", "did:key:z1", "vc-1", `{}`, "sig", time.Now().UTC(), nil))
	require.NoError(t, ls.RevokeAgentTagVC(ctx, "agent-sentinel"))

	// Revoking an already-revoked VC returns ErrNoActiveAgentTagVC.
	err = ls.RevokeAgentTagVC(ctx, "agent-sentinel")
	require.ErrorIs(t, err, ErrNoActiveAgentTagVC)

	// Cancelled context returns a non-sentinel error.
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	err = ls.RevokeAgentTagVC(cancelled, "agent-sentinel")
	require.Error(t, err)
	require.NotErrorIs(t, err, ErrNoActiveAgentTagVC)
}
