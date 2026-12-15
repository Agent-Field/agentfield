package services

import (
	"context"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Tests for the pure EvaluatePolicies function and draft ordering used by the
// admin dry-run endpoint (POST /admin/policies/evaluate).

func draft(name string, caller, target []string, action string, priority int, enabled *bool) types.AccessPolicyDraft {
	return types.AccessPolicyDraft{
		Name:       name,
		CallerTags: caller,
		TargetTags: target,
		Action:     action,
		Priority:   priority,
		Enabled:    enabled,
	}
}

// Contract item 2: drafts replace the stored set entirely, get synthetic
// negative ids in input order, and are ordered priority descending with a
// stable sort — so a higher-priority draft deny beats a lower-priority draft
// allow, and on equal priority the FIRST listed draft wins (the rule stored
// policies follow: ascending ids, earliest created first). The test evaluates
// each case against both the stored set and the drafts so the difference is
// what the test checks.
func TestPoliciesFromDrafts_EvaluatesDraftsInsteadOfStored(t *testing.T) {
	storage := &mockAccessPolicyStorage{policies: []*types.AccessPolicy{
		newTestPolicy(1, "stored_allow_everything", []string{"finance"}, []string{"billing"}, "allow", 100),
		newTestPolicy(2, "stored_tie_first_created", []string{"x"}, []string{"y"}, "allow", 5),
		newTestPolicy(3, "stored_tie_last_created", []string{"x"}, []string{"y"}, "deny", 5),
	}}
	svc := NewAccessPolicyService(storage)
	require.NoError(t, svc.Initialize(context.Background()))

	drafts := []types.AccessPolicyDraft{
		draft("draft_allow", []string{"finance"}, []string{"billing"}, "allow", 1, nil),
		draft("draft_deny", []string{"finance"}, []string{"billing"}, "deny", 10, nil),
		draft("draft_tie_first_listed", []string{"x"}, []string{"y"}, "allow", 5, nil),
		draft("draft_tie_last_listed", []string{"x"}, []string{"y"}, "deny", 5, nil),
	}
	policies, err := PoliciesFromDrafts(drafts)
	require.NoError(t, err)

	// Synthetic ids -1, -2, ... in given order; priority descending; equal
	// priority keeps list order (first listed first).
	require.Len(t, policies, 4)
	assert.Equal(t, int64(-2), policies[0].ID) // draft_deny, priority 10
	assert.Equal(t, int64(-3), policies[1].ID) // draft_tie_first_listed, priority 5
	assert.Equal(t, int64(-4), policies[2].ID) // draft_tie_last_listed, priority 5
	assert.Equal(t, int64(-1), policies[3].ID) // draft_allow, priority 1

	// Stored set: the priority-100 allow wins for finance->billing.
	stored := svc.EvaluateAccess([]string{"finance"}, []string{"billing"}, "charge", nil)
	require.True(t, stored.Matched)
	assert.True(t, stored.Allowed)
	assert.Equal(t, "stored_allow_everything", stored.PolicyName)

	// Drafts: the stored allow is not consulted; the draft deny wins.
	res := EvaluatePolicies(policies, []string{"finance"}, []string{"billing"}, "charge", nil)
	assert.True(t, res.Matched)
	assert.False(t, res.Allowed)
	assert.Equal(t, "draft_deny", res.PolicyName)
	assert.Equal(t, int64(-2), res.PolicyID)

	// Tie-break agrees with the stored set: first created / first listed wins.
	res = EvaluatePolicies(policies, []string{"x"}, []string{"y"}, "fn", nil)
	assert.Equal(t, "draft_tie_first_listed", res.PolicyName)
	assert.True(t, res.Allowed)
	stored = svc.EvaluateAccess([]string{"x"}, []string{"y"}, "fn", nil)
	assert.Equal(t, "stored_tie_first_created", stored.PolicyName)
	assert.True(t, stored.Allowed)
}

// Contract item 2 (stored policies ignored with drafts): an empty draft list
// matches nothing, even though stored policies would allow the call.
func TestPoliciesFromDrafts_EmptyListMatchesNothing(t *testing.T) {
	policies, err := PoliciesFromDrafts([]types.AccessPolicyDraft{})
	require.NoError(t, err)
	assert.Empty(t, policies)

	res := EvaluatePolicies(policies, []string{"finance"}, []string{"billing"}, "charge", nil)
	assert.False(t, res.Matched)
}

// Contract item 3: deny functions win over allow functions inside one policy,
// and constraints are evaluated exactly as the live path does (fail closed on
// nil input, missing parameter, and violation).
func TestEvaluatePolicies_DenyFunctionsAndConstraintsBehaveLikeLive(t *testing.T) {
	policy := newTestPolicy(1, "mixed", []string{"finance"}, []string{"billing"}, "allow", 10)
	policy.AllowFunctions = []string{"charge_*", "admin_*"}
	policy.DenyFunctions = []string{"admin_*"}
	policy.Constraints = map[string]types.AccessConstraint{"amount": {Operator: "<=", Value: 100}}

	// Deny list wins over allow list.
	res := EvaluatePolicies([]*types.AccessPolicy{policy}, []string{"finance"}, []string{"billing"}, "admin_purge", nil)
	assert.True(t, res.Matched)
	assert.False(t, res.Allowed)
	assert.Contains(t, res.Reason, `Function "admin_purge" is denied`)

	// Constraint satisfied -> allow.
	res = EvaluatePolicies([]*types.AccessPolicy{policy}, []string{"finance"}, []string{"billing"}, "charge_card", map[string]any{"amount": 50})
	assert.True(t, res.Allowed)

	// Constraint violated -> deny.
	res = EvaluatePolicies([]*types.AccessPolicy{policy}, []string{"finance"}, []string{"billing"}, "charge_card", map[string]any{"amount": 500})
	assert.False(t, res.Allowed)
	assert.Contains(t, res.Reason, "Constraint violation: amount <= 100 (actual: 500)")

	// Constraints with nil input -> fail closed.
	res = EvaluatePolicies([]*types.AccessPolicy{policy}, []string{"finance"}, []string{"billing"}, "charge_card", nil)
	assert.False(t, res.Allowed)
	assert.Contains(t, res.Reason, "no input parameters provided")

	// Constraint on a missing parameter -> fail closed.
	res = EvaluatePolicies([]*types.AccessPolicy{policy}, []string{"finance"}, []string{"billing"}, "charge_card", map[string]any{"other": 1})
	assert.False(t, res.Allowed)
	assert.Contains(t, res.Reason, `parameter "amount" not found`)

	// Function outside the allow list -> this policy does not match.
	res = EvaluatePolicies([]*types.AccessPolicy{policy}, []string{"finance"}, []string{"billing"}, "get_balance", nil)
	assert.False(t, res.Matched)
}

// Disabled drafts are skipped the way disabled stored policies are.
func TestEvaluatePolicies_SkipsDisabledDraft(t *testing.T) {
	off := false
	policies, err := PoliciesFromDrafts([]types.AccessPolicyDraft{
		draft("off", []string{"finance"}, []string{"billing"}, "deny", 10, &off),
		draft("on", []string{"finance"}, []string{"billing"}, "allow", 1, nil),
	})
	require.NoError(t, err)

	res := EvaluatePolicies(policies, []string{"finance"}, []string{"billing"}, "charge", nil)
	assert.True(t, res.Allowed)
	assert.Equal(t, "on", res.PolicyName)
}

// Drafts are validated like stored policies: bad action or operator is an error.
func TestPoliciesFromDrafts_RejectsInvalidDrafts(t *testing.T) {
	_, err := PoliciesFromDrafts([]types.AccessPolicyDraft{draft("bad", []string{"a"}, []string{"b"}, "maybe", 1, nil)})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "must be 'allow' or 'deny'")

	bad := draft("bad", []string{"a"}, []string{"b"}, "allow", 1, nil)
	bad.Constraints = map[string]types.AccessConstraint{"amount": {Operator: "~", Value: 1}}
	_, err = PoliciesFromDrafts([]types.AccessPolicyDraft{bad})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid constraint operator")
}

// Each required-field rule a create request gets (binding:"required" on name,
// caller_tags, target_tags) and the exact-action rule from CreatePolicy apply
// to drafts too; each violation is a validation error naming the draft.
func TestPoliciesFromDrafts_RequiredFields(t *testing.T) {
	valid := func() types.AccessPolicyDraft {
		return draft("ok", []string{"a"}, []string{"b"}, "allow", 1, nil)
	}
	tests := []struct {
		name    string
		mutate  func(*types.AccessPolicyDraft)
		wantErr string
	}{
		{"empty name", func(d *types.AccessPolicyDraft) { d.Name = "" }, "name is required"},
		{"blank name", func(d *types.AccessPolicyDraft) { d.Name = "   " }, "name is required"},
		{"nil caller_tags", func(d *types.AccessPolicyDraft) { d.CallerTags = nil }, "caller_tags is required"},
		{"nil target_tags", func(d *types.AccessPolicyDraft) { d.TargetTags = nil }, "target_tags is required"},
		{"empty action", func(d *types.AccessPolicyDraft) { d.Action = "" }, "must be 'allow' or 'deny'"},
		{"uppercase action", func(d *types.AccessPolicyDraft) { d.Action = "Allow" }, "must be 'allow' or 'deny'"},
		{"padded action", func(d *types.AccessPolicyDraft) { d.Action = " deny " }, "must be 'allow' or 'deny'"},
	}
	for _, tc := range tests {
		d := valid()
		tc.mutate(&d)
		_, err := PoliciesFromDrafts([]types.AccessPolicyDraft{d})
		require.Error(t, err, tc.name)
		assert.Contains(t, err.Error(), tc.wantErr, tc.name)
		assert.Contains(t, err.Error(), "draft policy 0", tc.name)
	}

	// Empty tag lists satisfy "required" the way gin's binding does (non-nil).
	policies, err := PoliciesFromDrafts([]types.AccessPolicyDraft{
		{Name: "wild", CallerTags: []string{}, TargetTags: []string{}, Action: "deny", Priority: 1},
	})
	require.NoError(t, err)
	require.Len(t, policies, 1)

	// The rule is applied to every draft, not just the first.
	bad := valid()
	bad.TargetTags = nil
	_, err = PoliciesFromDrafts([]types.AccessPolicyDraft{valid(), valid(), bad})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "draft policy 2")
}

// A dry run with conflicting drafts must not change what the stored set
// decides: evaluate a stored call, dry-run drafts that would deny it, then
// evaluate the stored call again — same result, same policy.
func TestPoliciesFromDrafts_DoesNotChangeStoredEvaluation(t *testing.T) {
	svc := NewAccessPolicyService(&mockAccessPolicyStorage{policies: []*types.AccessPolicy{
		newTestPolicy(1, "stored_allow", []string{"finance"}, []string{"billing"}, "allow", 1),
	}})
	require.NoError(t, svc.Initialize(context.Background()))

	before := svc.EvaluateAccess([]string{"finance"}, []string{"billing"}, "charge", nil)
	require.True(t, before.Matched)
	assert.True(t, before.Allowed)

	drafts, err := PoliciesFromDrafts([]types.AccessPolicyDraft{
		draft("draft_deny", []string{"finance"}, []string{"billing"}, "deny", 100, nil),
	})
	require.NoError(t, err)
	dry := EvaluatePolicies(drafts, []string{"finance"}, []string{"billing"}, "charge", nil)
	require.True(t, dry.Matched)
	assert.False(t, dry.Allowed)

	after := svc.EvaluateAccess([]string{"finance"}, []string{"billing"}, "charge", nil)
	assert.Equal(t, *before, *after)
	assert.Equal(t, int64(1), after.PolicyID)
	assert.Len(t, svc.CurrentPolicies(), 1)
}

// EvaluatePolicies is pure: it does not reorder or mutate the slice it is given.
func TestEvaluatePolicies_DoesNotMutateInput(t *testing.T) {
	policies := []*types.AccessPolicy{
		newTestPolicy(1, "low", []string{"finance"}, []string{"billing"}, "allow", 1),
		newTestPolicy(2, "high", []string{"finance"}, []string{"billing"}, "deny", 10),
	}
	EvaluatePolicies(policies, []string{"finance"}, []string{"billing"}, "charge", nil)
	assert.Equal(t, int64(1), policies[0].ID)
	assert.Equal(t, int64(2), policies[1].ID)
}
