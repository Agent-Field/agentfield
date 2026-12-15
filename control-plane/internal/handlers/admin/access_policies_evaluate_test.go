package admin

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Tests for POST /api/v1/admin/policies/evaluate (policy dry run).

func setupEvaluateRouter(storage services.AccessPolicyStorage, defaultDeny bool) (*gin.Engine, *services.AccessPolicyService) {
	svc := services.NewAccessPolicyService(storage)
	_ = svc.Initialize(context.Background())
	handlers := NewAccessPolicyHandlers(svc, defaultDeny)

	r := gin.New()
	api := r.Group("/api/v1")
	handlers.RegisterRoutes(api)
	return r, svc
}

func postEvaluate(t *testing.T, router *gin.Engine, body string) (*httptest.ResponseRecorder, types.PolicyEvaluateResponse) {
	t.Helper()
	w := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/api/v1/admin/policies/evaluate", bytes.NewBufferString(body))
	req.Header.Set("Content-Type", "application/json")
	router.ServeHTTP(w, req)

	var resp types.PolicyEvaluateResponse
	if w.Code == http.StatusOK {
		require.NoError(t, json.Unmarshal(w.Body.Bytes(), &resp))
	}
	return w, resp
}

func storedPolicies() []*types.AccessPolicy {
	return []*types.AccessPolicy{
		{ID: 1, Name: "finance_to_billing", CallerTags: []string{"finance"}, TargetTags: []string{"billing"}, Action: "allow", Priority: 10, Enabled: true},
		{ID: 2, Name: "block_support", CallerTags: []string{"support"}, TargetTags: []string{"admin"}, Action: "deny", Priority: 5, Enabled: true},
		{ID: 3, Name: "capped", CallerTags: []string{"finance"}, TargetTags: []string{"billing"}, Action: "allow", Priority: 20, Enabled: true,
			AllowFunctions: []string{"charge_*"}, Constraints: map[string]types.AccessConstraint{"amount": {Operator: "<=", Value: 100}}},
	}
}

// Contract item 1: with no drafts, every case's result equals what
// EvaluateAccess returns for the same inputs, in the same order as the cases.
func TestEvaluatePolicies_StoredPoliciesMatchEvaluateAccess(t *testing.T) {
	router, svc := setupEvaluateRouter(&mockPolicyStorage{policies: storedPolicies()}, false)

	body := `{"cases":[
		{"caller_tags":["finance"],"target_tags":["billing"],"function":"charge_card","input":{"amount":5}},
		{"caller_tags":["finance"],"target_tags":["billing"],"function":"charge_card","input":{"amount":500}},
		{"caller_tags":["support"],"target_tags":["admin"],"function":"delete_user"},
		{"caller_tags":["support"],"target_tags":["billing"],"function":"get_balance"}
	]}`
	w, resp := postEvaluate(t, router, body)
	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, resp.Results, 4)
	assert.False(t, resp.DefaultDeny)

	expect := []struct {
		id       int64
		name     string
		matched  bool
		allowed  bool
		decision string
	}{
		{3, "capped", true, true, "allow"},
		{3, "capped", true, false, "deny"},
		{2, "block_support", true, false, "deny"},
		{0, "", false, false, "allow"},
	}
	for i, e := range expect {
		got := resp.Results[i]
		assert.Equal(t, e.id, got.PolicyID, "case %d policy_id", i)
		assert.Equal(t, e.name, got.PolicyName, "case %d policy_name", i)
		assert.Equal(t, e.matched, got.Matched, "case %d matched", i)
		assert.Equal(t, e.allowed, got.Allowed, "case %d allowed", i)
		assert.Equal(t, e.decision, got.Decision, "case %d decision", i)
	}

	// Cross-check the first three against the live service directly.
	live := svc.EvaluateAccess([]string{"finance"}, []string{"billing"}, "charge_card", map[string]any{"amount": 5})
	assert.Equal(t, live.Allowed, resp.Results[0].Allowed)
	assert.Equal(t, live.PolicyID, resp.Results[0].PolicyID)
	live = svc.EvaluateAccess([]string{"support"}, []string{"admin"}, "delete_user", nil)
	assert.Equal(t, live.Allowed, resp.Results[2].Allowed)
	assert.Equal(t, live.PolicyName, resp.Results[2].PolicyName)
}

// Contract item 2: with drafts, stored policies are ignored and a draft deny
// with higher priority beats a lower-priority allow.
func TestEvaluatePolicies_DraftsIgnoreStoredAndPriorityWins(t *testing.T) {
	router, _ := setupEvaluateRouter(&mockPolicyStorage{policies: storedPolicies()}, false)

	body := `{"cases":[{"caller_tags":["finance"],"target_tags":["billing"],"function":"charge_card","input":{"amount":5}}],
		"policies":[
			{"name":"draft_allow","caller_tags":["finance"],"target_tags":["billing"],"action":"allow","priority":1},
			{"name":"draft_deny","caller_tags":["finance"],"target_tags":["billing"],"action":"deny","priority":10}
		]}`
	w, resp := postEvaluate(t, router, body)
	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, resp.Results, 1)

	got := resp.Results[0]
	assert.True(t, got.Matched)
	assert.False(t, got.Allowed)
	assert.Equal(t, "deny", got.Decision)
	assert.Equal(t, "draft_deny", got.PolicyName)
	assert.Equal(t, int64(-2), got.PolicyID) // second listed draft -> -2
	assert.Contains(t, got.Reason, "draft_deny")

	// Empty draft list: nothing matches even though stored policies would allow.
	w, resp = postEvaluate(t, router, `{"cases":[{"caller_tags":["finance"],"target_tags":["billing"],"function":"charge_card"}],"policies":[]}`)
	require.Equal(t, http.StatusOK, w.Code)
	assert.False(t, resp.Results[0].Matched)
	assert.Equal(t, int64(0), resp.Results[0].PolicyID)
}

// Contract item 3: deny functions win over allow functions in one draft, and
// constraints apply as in the live path (violated and nil-input cases deny).
func TestEvaluatePolicies_DraftDenyFunctionsAndConstraints(t *testing.T) {
	router, _ := setupEvaluateRouter(&mockPolicyStorage{}, false)

	body := `{"cases":[
		{"caller_tags":["finance"],"target_tags":["billing"],"function":"admin_purge"},
		{"caller_tags":["finance"],"target_tags":["billing"],"function":"charge_card","input":{"amount":500}},
		{"caller_tags":["finance"],"target_tags":["billing"],"function":"charge_card"},
		{"caller_tags":["finance"],"target_tags":["billing"],"function":"charge_card","input":{"amount":5}}
	],"policies":[{"name":"mixed","caller_tags":["finance"],"target_tags":["billing"],"action":"allow",
		"allow_functions":["charge_*","admin_*"],"deny_functions":["admin_*"],
		"constraints":{"amount":{"operator":"<=","value":100}}}]}`
	w, resp := postEvaluate(t, router, body)
	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, resp.Results, 4)

	assert.Equal(t, "deny", resp.Results[0].Decision)
	assert.Contains(t, resp.Results[0].Reason, `Function "admin_purge" is denied`)
	assert.Equal(t, "deny", resp.Results[1].Decision)
	assert.Contains(t, resp.Results[1].Reason, "Constraint violation: amount <= 100 (actual: 500)")
	assert.Equal(t, "deny", resp.Results[2].Decision)
	assert.Contains(t, resp.Results[2].Reason, "no input parameters provided")
	assert.Equal(t, "allow", resp.Results[3].Decision)
	for _, r := range resp.Results {
		assert.True(t, r.Matched)
		assert.Equal(t, "mixed", r.PolicyName)
		assert.Equal(t, int64(-1), r.PolicyID)
	}
}

// Contract item 4: an unmatched case's decision follows default_deny, in both
// settings, and the response reports the setting.
func TestEvaluatePolicies_UnmatchedFollowsDefaultDeny(t *testing.T) {
	for _, tc := range []struct {
		defaultDeny  bool
		wantDecision string
	}{
		{false, "allow"},
		{true, "deny"},
	} {
		router, _ := setupEvaluateRouter(&mockPolicyStorage{policies: storedPolicies()}, tc.defaultDeny)
		w, resp := postEvaluate(t, router, `{"cases":[{"caller_tags":["nobody"],"target_tags":["nowhere"],"function":"fn"}]}`)
		require.Equal(t, http.StatusOK, w.Code)
		require.Len(t, resp.Results, 1)
		assert.Equal(t, tc.defaultDeny, resp.DefaultDeny)
		assert.False(t, resp.Results[0].Matched)
		assert.False(t, resp.Results[0].Allowed)
		assert.Equal(t, tc.wantDecision, resp.Results[0].Decision, "default_deny=%v", tc.defaultDeny)
		assert.Equal(t, "No access policy matched", resp.Results[0].Reason)
	}

	// A matched allow is "allow" regardless of default_deny.
	router, _ := setupEvaluateRouter(&mockPolicyStorage{policies: storedPolicies()}, true)
	_, resp := postEvaluate(t, router, `{"cases":[{"caller_tags":["finance"],"target_tags":["billing"],"function":"get_balance"}]}`)
	assert.Equal(t, "allow", resp.Results[0].Decision)
}

// Contract item 5: 0 cases, more than 1000 cases, and malformed JSON are 400.
func TestEvaluatePolicies_BadRequests(t *testing.T) {
	router, _ := setupEvaluateRouter(&mockPolicyStorage{policies: storedPolicies()}, false)

	tests := []struct {
		name string
		body string
	}{
		{"zero cases", `{"cases":[]}`},
		{"missing cases", `{}`},
		{"too many cases", manyCasesBody(1001)},
		{"malformed json", `{"cases":[{"caller_tags":["a"`},
	}
	for _, tc := range tests {
		w, _ := postEvaluate(t, router, tc.body)
		assert.Equal(t, http.StatusBadRequest, w.Code, tc.name)
		assert.Contains(t, w.Body.String(), `"error"`, tc.name)
	}

	// Exactly 1000 cases is accepted.
	w, resp := postEvaluate(t, router, manyCasesBody(1000))
	assert.Equal(t, http.StatusOK, w.Code)
	assert.Len(t, resp.Results, 1000)
}

// manyCasesBody builds an evaluate request with n identical cases.
func manyCasesBody(n int) string {
	var b strings.Builder
	b.WriteString(`{"cases":[`)
	for i := 0; i < n; i++ {
		if i > 0 {
			b.WriteString(",")
		}
		b.WriteString(`{"caller_tags":["a"],"target_tags":["b"],"function":"fn"}`)
	}
	b.WriteString(`]}`)
	return b.String()
}

// Invalid drafts are rejected with 400 rather than evaluated.
func TestEvaluatePolicies_InvalidDraftIs400(t *testing.T) {
	router, _ := setupEvaluateRouter(&mockPolicyStorage{}, false)
	w, _ := postEvaluate(t, router, `{"cases":[{"caller_tags":["a"],"target_tags":["b"],"function":"fn"}],
		"policies":[{"name":"bad","caller_tags":["a"],"target_tags":["b"],"action":"maybe"}]}`)
	assert.Equal(t, http.StatusBadRequest, w.Code)
	assert.Contains(t, w.Body.String(), "invalid_policies")
}

// Disabled drafts are skipped (enabled defaults to true).
func TestEvaluatePolicies_DraftEnabledFlag(t *testing.T) {
	router, _ := setupEvaluateRouter(&mockPolicyStorage{}, false)
	body := `{"cases":[{"caller_tags":["a"],"target_tags":["b"],"function":"fn"}],"policies":[
		{"name":"off","caller_tags":["a"],"target_tags":["b"],"action":"deny","priority":10,"enabled":false},
		{"name":"on","caller_tags":["a"],"target_tags":["b"],"action":"allow","priority":1}]}`
	_, resp := postEvaluate(t, router, body)
	assert.Equal(t, "on", resp.Results[0].PolicyName)
	assert.Equal(t, "allow", resp.Results[0].Decision)
}

// The body is capped at 5 MiB: just under is parsed (and fails on its own
// content), just over is 413 request body too large.
func TestEvaluatePolicies_BodySizeCap(t *testing.T) {
	router, _ := setupEvaluateRouter(&mockPolicyStorage{policies: storedPolicies()}, false)
	oneCase := `{"caller_tags":["a"],"target_tags":["b"],"function":"fn"}`

	// 1000 cases (the max) plus a filler "pad" field; bodyLen picks the total.
	bodyLen := func(total int) string {
		var b strings.Builder
		b.WriteString(`{"cases":[`)
		b.WriteString(strings.Repeat(oneCase+",", 999))
		b.WriteString(oneCase)
		b.WriteString(`],"pad":"`)
		b.WriteString(strings.Repeat("x", total-b.Len()-2))
		b.WriteString(`"}`)
		require.Len(t, b.String(), total)
		return b.String()
	}

	w, _ := postEvaluate(t, router, bodyLen((5<<20)+1))
	assert.Equal(t, http.StatusRequestEntityTooLarge, w.Code)
	assert.Contains(t, w.Body.String(), "request body too large")

	// Exactly at the cap: still parsed (200), and far under as a control.
	w, resp := postEvaluate(t, router, bodyLen(5<<20))
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Len(t, resp.Results, 1000)
	w, resp = postEvaluate(t, router, bodyLen(1<<20))
	require.Equal(t, http.StatusOK, w.Code)
	assert.Len(t, resp.Results, 1000)
}

// At most 200 drafts: 200 is evaluated, 201 is 400 invalid_policies.
func TestEvaluatePolicies_DraftCountCap(t *testing.T) {
	router, _ := setupEvaluateRouter(&mockPolicyStorage{policies: storedPolicies()}, false)

	manyDrafts := func(n int) string {
		var b strings.Builder
		b.WriteString(`{"cases":[{"caller_tags":["a"],"target_tags":["b"],"function":"fn"}],"policies":[`)
		for i := 0; i < n; i++ {
			if i > 0 {
				b.WriteString(",")
			}
			b.WriteString(`{"name":"d","caller_tags":["a"],"target_tags":["b"],"action":"deny","priority":1}`)
		}
		b.WriteString(`]}`)
		return b.String()
	}

	w, resp := postEvaluate(t, router, manyDrafts(200))
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Len(t, resp.Results, 1)
	assert.Equal(t, "deny", resp.Results[0].Decision)

	w, _ = postEvaluate(t, router, manyDrafts(201))
	assert.Equal(t, http.StatusBadRequest, w.Code)
	assert.Contains(t, w.Body.String(), `"invalid_policies"`)
	assert.Contains(t, w.Body.String(), "at most 200")
}

// Drafts must pass the same checks a create does: each missing required field
// and a non-exact action is 400 invalid_policies.
func TestEvaluatePolicies_DraftValidationIs400(t *testing.T) {
	router, _ := setupEvaluateRouter(&mockPolicyStorage{}, false)
	for _, tc := range []struct{ name, policy string }{
		{"empty name", `{"name":"","caller_tags":["a"],"target_tags":["b"],"action":"allow"}`},
		{"missing caller_tags", `{"name":"d","action":"allow","target_tags":["b"]}`},
		{"missing target_tags", `{"name":"d","action":"allow","caller_tags":["a"]}`},
		{"uppercase action", `{"name":"d","caller_tags":["a"],"target_tags":["b"],"action":"Allow"}`},
	} {
		w, _ := postEvaluate(t, router, `{"cases":[{"caller_tags":["a"],"target_tags":["b"],"function":"fn"}],"policies":[`+tc.policy+`]}`)
		assert.Equal(t, http.StatusBadRequest, w.Code, tc.name)
		assert.Contains(t, w.Body.String(), `"invalid_policies"`, tc.name)
	}
}

// Dry run with conflicting drafts leaves stored evaluation unchanged through
// the HTTP surface: stored -> dry-run deny -> stored again is the same allow.
func TestEvaluatePolicies_DryRunLeavesStoredUnchanged(t *testing.T) {
	router, svc := setupEvaluateRouter(&mockPolicyStorage{policies: storedPolicies()}, false)
	caseBody := `{"caller_tags":["finance"],"target_tags":["billing"],"function":"get_balance"}`

	_, first := postEvaluate(t, router, `{"cases":[`+caseBody+`]}`)
	require.Equal(t, "allow", first.Results[0].Decision)
	assert.Equal(t, "finance_to_billing", first.Results[0].PolicyName)

	_, dry := postEvaluate(t, router, `{"cases":[`+caseBody+`],"policies":[
		{"name":"draft_deny","caller_tags":["finance"],"target_tags":["billing"],"action":"deny","priority":1000}]}`)
	require.Equal(t, "deny", dry.Results[0].Decision)
	assert.Equal(t, int64(-1), dry.Results[0].PolicyID)

	_, again := postEvaluate(t, router, `{"cases":[`+caseBody+`]}`)
	assert.Equal(t, first.Results[0], again.Results[0])

	live := svc.EvaluateAccess([]string{"finance"}, []string{"billing"}, "get_balance", nil)
	assert.True(t, live.Allowed)
	assert.Equal(t, "finance_to_billing", live.PolicyName)
	assert.Len(t, svc.CurrentPolicies(), 3)
}
