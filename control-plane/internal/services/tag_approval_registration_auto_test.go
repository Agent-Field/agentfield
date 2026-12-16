package services

import (
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// TestProcessRegistrationTags_AutoDefaultNoRulesApprovesProposedTags covers the
// configuration that reports IsEnabled() == false but still needs the
// registration path to approve tags: default_mode "auto" with no rules.
func TestProcessRegistrationTags_AutoDefaultNoRulesApprovesProposedTags(t *testing.T) {
	service := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "auto"}, newMockTagApprovalStorage())
	require.False(t, service.IsEnabled())

	agent := &types.AgentNode{
		ID:              "agent-1",
		LifecycleStatus: types.AgentStatusStarting,
		ProposedTags:    []string{"Alpha-Role"},
		Skills:          []types.SkillDefinition{{ID: "s1", ProposedTags: []string{"alpha-role"}}},
	}

	result := service.ProcessRegistrationTags(agent)
	require.True(t, result.AllAutoApproved)
	require.Equal(t, []string{"alpha-role"}, result.AutoApproved)
	require.Equal(t, []string{"alpha-role"}, agent.ApprovedTags)
	require.Equal(t, []string{"alpha-role"}, agent.Skills[0].ApprovedTags)
	require.Equal(t, types.AgentStatusStarting, agent.LifecycleStatus)
	require.Equal(t, []string{"alpha-role"}, CanonicalAgentTags(agent))
}
