package services

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func newRejectionReasonStore(t *testing.T) *storage.LocalStorage {
	t.Helper()
	ctx := context.Background()
	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(t.TempDir(), "rejection-reason.db"),
			KVStorePath:  filepath.Join(t.TempDir(), "rejection-reason.bolt"),
		},
	}))
	t.Cleanup(func() { _ = ls.Close(ctx) })
	return ls
}

// RejectAgentTags persists the administrator's reason and the rejected tags on
// the agent row (in its existing metadata), so a fresh read of the node sees them.
func TestRejectAgentTags_PersistsReasonAndRejectedTags(t *testing.T) {
	ctx := context.Background()
	ls := newRejectionReasonStore(t)
	now := time.Now().UTC()

	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "agent-rejected",
		Version:         "1.0.0",
		TeamID:          "default",
		BaseURL:         "http://127.0.0.1:9403",
		LifecycleStatus: types.AgentStatusPendingApproval,
		HealthStatus:    types.HealthStatusActive,
		ProposedTags:    []string{"root", "finance"},
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))

	svc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, ls)
	require.NoError(t, svc.RejectAgentTags(ctx, "agent-rejected", "admin", "root is not allowed here"))

	stored, err := ls.GetAgent(ctx, "agent-rejected")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusOffline, stored.LifecycleStatus)

	TagRejectionFromMetadata(stored)
	require.Equal(t, "root is not allowed here", stored.TagRejectionReason)
	require.Equal(t, []string{"root", "finance"}, stored.RejectedTags)
}

// A later approval or revocation moves the agent to a new approval state and
// must not leave a stale rejection reason behind.
func TestRejectAgentTags_ReasonClearedOnLaterApprovalAndRevocation(t *testing.T) {
	ctx := context.Background()
	ls := newRejectionReasonStore(t)
	now := time.Now().UTC()

	for _, id := range []string{"agent-then-approved", "agent-then-revoked"} {
		require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
			ID:              id,
			Version:         "1.0.0",
			TeamID:          "default",
			BaseURL:         "http://127.0.0.1:9403",
			LifecycleStatus: types.AgentStatusPendingApproval,
			HealthStatus:    types.HealthStatusActive,
			ProposedTags:    []string{"root"},
			RegisteredAt:    now,
			LastHeartbeat:   now,
		}))
	}
	svc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, ls)

	// Approval path: reject, re-register as pending, approve.
	require.NoError(t, svc.RejectAgentTags(ctx, "agent-then-approved", "admin", "first attempt"))
	require.NoError(t, ls.UpdateAgentLifecycleStatus(ctx, "agent-then-approved", types.AgentStatusPendingApproval))
	require.NoError(t, svc.ApproveAgentTags(ctx, "agent-then-approved", []string{"root"}, "admin"))
	approved, err := ls.GetAgent(ctx, "agent-then-approved")
	require.NoError(t, err)
	TagRejectionFromMetadata(approved)
	require.Empty(t, approved.TagRejectionReason, "approval must clear the stored rejection reason")
	require.Empty(t, approved.RejectedTags, "approval must clear the stored rejected tags")

	// Revocation path: reject, re-register as pending, approve, then revoke.
	require.NoError(t, svc.RejectAgentTags(ctx, "agent-then-revoked", "admin", "second attempt"))
	require.NoError(t, ls.UpdateAgentLifecycleStatus(ctx, "agent-then-revoked", types.AgentStatusPendingApproval))
	require.NoError(t, svc.ApproveAgentTags(ctx, "agent-then-revoked", []string{"root"}, "admin"))
	require.NoError(t, svc.RevokeAgentTags(ctx, "agent-then-revoked", "admin", "rotate"))
	revoked, err := ls.GetAgent(ctx, "agent-then-revoked")
	require.NoError(t, err)
	TagRejectionFromMetadata(revoked)
	require.Empty(t, revoked.TagRejectionReason, "revocation must clear the stored rejection reason")
	require.Empty(t, revoked.RejectedTags, "revocation must clear the stored rejected tags")
}
