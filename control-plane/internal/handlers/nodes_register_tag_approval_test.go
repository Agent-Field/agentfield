package handlers

import (
	"net/http"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// registerAgentWithTags drives POST /nodes/register for an agent that proposes
// a top-level tag and returns the persisted node.
func registerAgentWithTags(t *testing.T, tagApprovalService *services.TagApprovalService, proposedTag string) (*types.AgentNode, *httptestRecorder) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	store := &nodeRESTStorageStub{}
	router := gin.New()
	router.POST("/nodes/register", RegisterNodeHandler(store, nil, nil, nil, nil, tagApprovalService))

	body := `{"id":"tagged-agent","base_url":"http://127.0.0.1:9001","version":"1.0.0",
		"proposed_tags":["` + proposedTag + `"],
		"reasoners":[{"id":"r1","name":"r1","proposed_tags":["` + proposedTag + `"]}],
		"skills":[{"id":"s1","name":"s1","proposed_tags":["` + proposedTag + `"]}],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9001"}}`
	rec := registerNodeWithBody(t, router, body)
	var node *types.AgentNode
	if store.registeredAgent != nil {
		node = store.registeredAgent
	}
	return node, &httptestRecorder{Code: rec.Code, Body: rec.Body.String()}
}

type httptestRecorder struct {
	Code int
	Body string
}

// TestRegisterNodeHandler_AutoDefaultNoRulesApprovesProposedTags pins the fix
// for the silent no-op: with default_mode "auto" and no explicit rules, the
// tag approval service reports IsEnabled() == false, and the registration path
// used to skip ProcessRegistrationTags entirely. The agent then landed with
// approved_tags unset and lifecycle_status "ready", so policies never matched
// it and the admin approve endpoint answered 409 not_pending_approval.
func TestRegisterNodeHandler_AutoDefaultNoRulesApprovesProposedTags(t *testing.T) {
	svc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "auto"}, nil)
	require.False(t, svc.IsEnabled(), "precondition: auto + no rules reports disabled")

	node, rec := registerAgentWithTags(t, svc, "alpha-role")

	require.Equal(t, http.StatusCreated, rec.Code)
	assert.Equal(t, []string{"alpha-role"}, node.ApprovedTags, "proposed tags must be auto-approved at registration")
	assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus, "fully auto-approved agent must not be parked in pending_approval")
	assert.Equal(t, []string{"alpha-role"}, node.Reasoners[0].ApprovedTags)
	assert.Equal(t, []string{"alpha-role"}, node.Skills[0].ApprovedTags)
	assert.NotContains(t, rec.Body, "pending_approval")

	// The tags must be visible to tag-based policy evaluation (caller/target).
	assert.Equal(t, []string{"alpha-role"}, services.CanonicalAgentTags(node))
}

// TestRegisterNodeHandler_ManualDefaultStillPendsApproval guards the existing
// behaviour the fix must not change: default_mode "manual" parks the agent in
// pending_approval with no approved tags.
func TestRegisterNodeHandler_ManualDefaultStillPendsApproval(t *testing.T) {
	svc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, nil)

	node, rec := registerAgentWithTags(t, svc, "alpha-role")

	require.Equal(t, http.StatusCreated, rec.Code)
	require.NotNil(t, node)
	assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
	assert.Empty(t, node.ApprovedTags)
	assert.Empty(t, node.Reasoners[0].ApprovedTags)
	assert.Empty(t, node.Skills[0].ApprovedTags)
	assert.Contains(t, rec.Body, "pending_approval")
}

// TestRegisterNodeHandler_ExplicitRulesStillEvaluated guards the explicit-rule
// path: a "forbidden" rule rejects the registration, a "manual" rule parks it.
func TestRegisterNodeHandler_ExplicitRulesStillEvaluated(t *testing.T) {
	svc := services.NewTagApprovalService(config.TagApprovalRulesConfig{
		DefaultMode: "auto",
		Rules:       []config.TagApprovalRule{{Tags: []string{"alpha-role"}, Approval: "forbidden"}},
	}, nil)

	node, rec := registerAgentWithTags(t, svc, "alpha-role")
	require.Equal(t, http.StatusForbidden, rec.Code)
	assert.Contains(t, rec.Body, "forbidden_tags")
	assert.Nil(t, node, "a forbidden registration must not be persisted")

	svc = services.NewTagApprovalService(config.TagApprovalRulesConfig{
		DefaultMode: "auto",
		Rules:       []config.TagApprovalRule{{Tags: []string{"alpha-role"}, Approval: "manual"}},
	}, nil)
	node, _ = registerAgentWithTags(t, svc, "alpha-role")
	require.NotNil(t, node)
	assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
	assert.Empty(t, node.ApprovedTags)
}

// TestRegisterNodeHandler_NoTagApprovalServiceLeavesTagsUnset pins that with
// the service absent (authorization disabled) nothing changes.
func TestRegisterNodeHandler_NoTagApprovalServiceLeavesTagsUnset(t *testing.T) {
	node, rec := registerAgentWithTags(t, nil, "alpha-role")
	require.Equal(t, http.StatusCreated, rec.Code)
	require.NotNil(t, node)
	assert.Empty(t, node.ApprovedTags)
	assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus)
}
