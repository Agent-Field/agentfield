package services

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestProcessRegistrationTags_PreservesExistingApprovalWhenCovered(t *testing.T) {
	service := NewTagApprovalService(config.TagApprovalRulesConfig{
		DefaultMode: "manual",
		Rules: []config.TagApprovalRule{
			{Tags: []string{"finance"}, Approval: "manual"},
		},
	}, newMockTagApprovalStorage())

	agent := &types.AgentNode{
		ID:              "agent-1",
		LifecycleStatus: types.AgentStatusReady,
		ApprovedTags:    []string{"finance"},
		Skills:          []types.SkillDefinition{{ID: "s1", Tags: []string{"finance"}}},
	}

	result := service.ProcessRegistrationTags(agent)
	require.False(t, result.AllAutoApproved)
	require.Equal(t, []string{"finance"}, result.ManualReview)
	require.Equal(t, types.AgentStatusReady, agent.LifecycleStatus)
	require.Equal(t, []string{"finance"}, agent.ApprovedTags)
}

func TestProcessRegistrationTags_MergesExistingApprovalWithNewAutoApprovedTags(t *testing.T) {
	service := NewTagApprovalService(config.TagApprovalRulesConfig{
		DefaultMode: "manual",
		Rules: []config.TagApprovalRule{
			{Tags: []string{"finance"}, Approval: "manual"},
			{Tags: []string{"beta"}, Approval: "auto"},
			{Tags: []string{"security"}, Approval: "manual"},
		},
	}, newMockTagApprovalStorage())

	agent := &types.AgentNode{
		ID:              "agent-1",
		LifecycleStatus: types.AgentStatusReady,
		ApprovedTags:    []string{"finance"},
		Skills: []types.SkillDefinition{
			{ID: "s1", Tags: []string{"finance", "beta", "security"}},
		},
	}

	result := service.ProcessRegistrationTags(agent)
	require.False(t, result.AllAutoApproved)
	require.Equal(t, []string{"beta"}, result.AutoApproved)
	require.Equal(t, []string{"finance", "security"}, result.ManualReview)
	require.Equal(t, types.AgentStatusPendingApproval, agent.LifecycleStatus)
	require.ElementsMatch(t, []string{"finance", "beta"}, agent.ApprovedTags)
	require.ElementsMatch(t, []string{"finance", "beta"}, agent.Skills[0].ApprovedTags)
}

func TestProcessRegistrationTags_AddsNewAutoApprovedTagsWhenManualAlreadyCovered(t *testing.T) {
	service := NewTagApprovalService(config.TagApprovalRulesConfig{
		DefaultMode: "auto",
		Rules: []config.TagApprovalRule{
			{Tags: []string{"finance"}, Approval: "manual"},
		},
	}, newMockTagApprovalStorage())

	agent := &types.AgentNode{
		ID:              "agent-1",
		LifecycleStatus: types.AgentStatusStarting,
		ApprovedTags:    []string{"finance"},
		Reasoners:       []types.ReasonerDefinition{{ID: "r1", Tags: []string{"finance", "marketing"}}},
		Skills:          []types.SkillDefinition{{ID: "s1", Tags: []string{"marketing"}}},
		Sessions:        []types.SessionDefinition{{Name: "voice", Tags: []string{"finance", "marketing"}}},
	}

	result := service.ProcessRegistrationTags(agent)
	require.False(t, result.AllAutoApproved)
	require.Equal(t, []string{"finance"}, result.ManualReview)
	require.Equal(t, []string{"marketing"}, result.AutoApproved)
	require.Equal(t, types.AgentStatusStarting, agent.LifecycleStatus)
	require.ElementsMatch(t, []string{"finance", "marketing"}, agent.ApprovedTags)
	require.ElementsMatch(t, []string{"finance", "marketing"}, agent.Reasoners[0].ApprovedTags)
	require.Equal(t, []string{"marketing"}, agent.Skills[0].ApprovedTags)
	require.ElementsMatch(t, []string{"finance", "marketing"}, agent.Sessions[0].ApprovedTags)
}

func TestSyncAgentTagVC_RevokesWhenVCServiceUnavailableOrEmpty(t *testing.T) {
	ctx := t.Context()
	store := newMockTagApprovalStorage()
	require.NoError(t, store.StoreAgentTagVC(ctx, "agent-1", "did:key:z1", "vc-1", `{}`, "sig", time.Now(), nil))

	svc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
	// No vcService configured: SyncAgentTagVC with non-empty narrowed tags falls back to revoking the stale VC.
	svc.SyncAgentTagVC(ctx, "agent-1", []string{"shared"})
	require.NotContains(t, store.tagVCs, "agent-1")

	// Nil storage is a safe no-op.
	nilStoreSvc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, nil)
	nilStoreSvc.SyncAgentTagVC(ctx, "agent-1", nil)
}

func TestPendingApprovalSourceHelpers(t *testing.T) {
	require.False(t, IsRegistrationPendingApproval(nil))
	MarkRegistrationPendingApproval(nil)
	ClearPendingApprovalSource(nil)

	agent := &types.AgentNode{ID: "agent-1"}
	require.False(t, IsRegistrationPendingApproval(agent))
	ClearPendingApprovalSource(agent)

	MarkRegistrationPendingApproval(agent)
	require.True(t, IsRegistrationPendingApproval(agent))

	ClearPendingApprovalSource(agent)
	require.False(t, IsRegistrationPendingApproval(agent))
}

func TestPendingApprovalSourceClearedOnApproveAndReject(t *testing.T) {
	ctx := t.Context()

	t.Run("ApproveAgentTags clears marker", func(t *testing.T) {
		store := newMockTagApprovalStorage()
		agent := &types.AgentNode{
			ID:              "agent-approve",
			LifecycleStatus: types.AgentStatusPendingApproval,
			ProposedTags:    []string{"finance"},
		}
		MarkRegistrationPendingApproval(agent)
		store.agents[agent.ID] = agent

		svc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
		require.NoError(t, svc.ApproveAgentTags(ctx, agent.ID, []string{"finance"}, "admin"))
		require.False(t, IsRegistrationPendingApproval(store.agents[agent.ID]))
	})

	t.Run("ApproveAgentTagsPerSkill clears marker", func(t *testing.T) {
		store := newMockTagApprovalStorage()
		agent := &types.AgentNode{
			ID:              "agent-approve-skill",
			LifecycleStatus: types.AgentStatusPendingApproval,
			Skills:          []types.SkillDefinition{{ID: "s1", ProposedTags: []string{"finance"}}},
		}
		MarkRegistrationPendingApproval(agent)
		store.agents[agent.ID] = agent

		svc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
		require.NoError(t, svc.ApproveAgentTagsPerSkill(ctx, agent.ID, map[string][]string{"s1": {"finance"}}, nil, nil, "admin"))
		require.False(t, IsRegistrationPendingApproval(store.agents[agent.ID]))
	})

	t.Run("RejectAgentTags clears marker", func(t *testing.T) {
		store := newMockTagApprovalStorage()
		agent := &types.AgentNode{
			ID:              "agent-reject",
			LifecycleStatus: types.AgentStatusPendingApproval,
			ProposedTags:    []string{"finance"},
		}
		MarkRegistrationPendingApproval(agent)
		store.agents[agent.ID] = agent

		svc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, store)
		require.NoError(t, svc.RejectAgentTags(ctx, agent.ID, "admin", "denied"))
		require.False(t, IsRegistrationPendingApproval(store.agents[agent.ID]))
	})
}

type failingTagVCStorage struct {
	*mockTagApprovalStorage
	getTagVCErr    error
	revokeTagVCErr error
	getAgentErr    error
}

func (f *failingTagVCStorage) GetAgentTagVC(ctx context.Context, agentID string) (*types.AgentTagVCRecord, error) {
	if f.getTagVCErr != nil {
		return nil, f.getTagVCErr
	}
	return f.mockTagApprovalStorage.GetAgentTagVC(ctx, agentID)
}

func (f *failingTagVCStorage) RevokeAgentTagVC(ctx context.Context, agentID string) error {
	if f.revokeTagVCErr != nil {
		return f.revokeTagVCErr
	}
	return f.mockTagApprovalStorage.RevokeAgentTagVC(ctx, agentID)
}

func (f *failingTagVCStorage) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	if f.getAgentErr != nil {
		return nil, f.getAgentErr
	}
	return f.mockTagApprovalStorage.GetAgent(ctx, id)
}

func TestReconcileAgentTagVC_EdgeCases(t *testing.T) {
	ctx := t.Context()

	// Helper checks
	require.False(t, isTagSubset(nil, []string{"a"}))
	require.False(t, isTagSubset([]string{"a", "b"}, []string{"a"}))
	require.True(t, isTagSubset([]string{" A "}, []string{"a", "b"}))
	require.False(t, tagSetsEqual([]string{"a"}, []string{"a", "b"}))
	require.False(t, tagSetsEqual([]string{"a"}, []string{"b"}))
	require.True(t, tagSetsEqual([]string{" A ", "b"}, []string{"b", "a"}))

	// Nil storage safe no-ops
	nilSvc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, nil)
	require.Nil(t, nilSvc.CaptureActiveTagVCProvenance(ctx, "agent-1"))
	nilSvc.revokeTagVCWithLogging(ctx, "agent-1", "test")

	// Matching active VC skips reissue even when VCService is unavailable
	base := newMockTagApprovalStorage()
	vcDoc := `{"credentialSubject":{"permissions":{"tags":["alpha-role","shared-role"]},"approved_by":"admin","approved_at":"2026-01-01T00:00:00Z"}}`
	require.NoError(t, base.StoreAgentTagVC(ctx, "agent-1", "did:key:z1", "vc-keep", vcDoc, "sig", time.Now(), nil))

	svc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, base)
	prov := svc.CaptureActiveTagVCProvenance(ctx, "agent-1")
	require.NotNil(t, prov)
	require.Equal(t, "admin", prov.ApprovedBy)

	svc.ReconcileAgentTagVC(ctx, "agent-1", []string{" SHARED-ROLE ", "alpha-role"}, "", nil)
	rec, err := base.GetAgentTagVC(ctx, "agent-1")
	require.NoError(t, err)
	require.Equal(t, "vc-keep", rec.VCID, "matching active VC must not be revoked or replaced")

	// Malformed VC document fails closed when reissue is unavailable
	require.NoError(t, base.StoreAgentTagVC(ctx, "agent-bad", "did:key:z2", "vc-bad", `{not-json`, "sig", time.Now(), nil))
	require.Nil(t, svc.CaptureActiveTagVCProvenance(ctx, "agent-bad"))
	svc.ReconcileAgentTagVC(ctx, "agent-bad", []string{"shared-role"}, "", nil)
	_, err = base.GetAgentTagVC(ctx, "agent-bad")
	require.ErrorIs(t, err, storage.ErrAgentTagVCNotFound)

	// Storage errors are handled without panicking and attempt fail-closed revocation
	errStore := &failingTagVCStorage{
		mockTagApprovalStorage: newMockTagApprovalStorage(),
		getTagVCErr:            errors.New("db read error"),
		revokeTagVCErr:         errors.New("db write error"),
	}
	errSvc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, errStore)
	require.Nil(t, errSvc.CaptureActiveTagVCProvenance(ctx, "agent-err"))
	errSvc.ReconcileAgentTagVC(ctx, "agent-err", nil, "", nil)
	errSvc.ReconcileAgentTagVC(ctx, "agent-err", []string{"shared-role"}, "", nil)
}
