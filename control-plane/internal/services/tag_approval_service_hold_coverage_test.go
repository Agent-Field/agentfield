package services

import (
	"context"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestTagApprovalService_ApproveAndRejectCallbacks(t *testing.T) {
	ctx := context.Background()

	t.Run("ApproveAgentTags invokes onApprove callback", func(t *testing.T) {
		store := newMockTagApprovalStorage()
		store.agents["agent-approve"] = &types.AgentNode{
			ID:              "agent-approve",
			LifecycleStatus: types.AgentStatusPendingApproval,
			ProposedTags:    []string{"finance", "pii"},
			Reasoners: []types.ReasonerDefinition{
				{ID: "r1", ProposedTags: []string{"finance"}},
			},
		}
		svc := NewTagApprovalService(testApprovalConfig(), store)
		var approvedAgent string
		svc.SetOnApproveCallback(func(_ context.Context, agentID string) {
			approvedAgent = agentID
		})

		err := svc.ApproveAgentTags(ctx, "agent-approve", []string{"finance"}, "admin-1")
		require.NoError(t, err)
		require.Equal(t, "agent-approve", approvedAgent)
		require.Equal(t, types.AgentStatusStarting, store.agents["agent-approve"].LifecycleStatus)
	})

	t.Run("ApproveAgentTagsPerSkill invokes onApprove callback", func(t *testing.T) {
		store := newMockTagApprovalStorage()
		store.agents["agent-skill-approve"] = &types.AgentNode{
			ID:              "agent-skill-approve",
			LifecycleStatus: types.AgentStatusPendingApproval,
			ProposedTags:    []string{"billing"},
			Reasoners: []types.ReasonerDefinition{
				{ID: "r1", ProposedTags: []string{"billing"}},
			},
			Skills: []types.SkillDefinition{
				{ID: "s1", ProposedTags: []string{"read"}},
			},
		}
		svc := NewTagApprovalService(testApprovalConfig(), store)
		var approvedAgent string
		svc.SetOnApproveCallback(func(_ context.Context, agentID string) {
			approvedAgent = agentID
		})

		err := svc.ApproveAgentTagsPerSkill(
			ctx,
			"agent-skill-approve",
			map[string][]string{"s1": {"read"}},
			map[string][]string{"r1": {"billing"}},
			nil,
			"admin-2",
		)
		require.NoError(t, err)
		require.Equal(t, "agent-skill-approve", approvedAgent)
	})

	t.Run("RejectAgentTags invokes onReject callback and publishes reason", func(t *testing.T) {
		subID := "tag-reject-cb-test"
		ch := events.GlobalIdentityEventBus.Subscribe(subID)
		t.Cleanup(func() { events.GlobalIdentityEventBus.Unsubscribe(subID) })

		store := newMockTagApprovalStorage()
		store.agents["agent-reject"] = &types.AgentNode{
			ID:              "agent-reject",
			LifecycleStatus: types.AgentStatusPendingApproval,
			ProposedTags:    []string{"restricted"},
		}
		svc := NewTagApprovalService(testApprovalConfig(), store)
		var rejectedAgent, rejectedReason string
		svc.SetOnRejectCallback(func(_ context.Context, agentID, reason string) {
			rejectedAgent = agentID
			rejectedReason = reason
		})

		err := svc.RejectAgentTags(ctx, "agent-reject", "admin-3", "unverified scope")
		require.NoError(t, err)
		require.Equal(t, "agent-reject", rejectedAgent)
		require.Equal(t, "unverified scope", rejectedReason)

		select {
		case ev := <-ch:
			require.Equal(t, events.AgentTagsRejected, ev.Type)
			require.Equal(t, "agent-reject", ev.NodeID)
			require.Equal(t, "unverified scope", ev.Reason)
			require.Equal(t, "admin-3", ev.Actor)
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for AgentTagsRejected identity event")
		}
	})
}
