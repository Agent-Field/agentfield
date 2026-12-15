package middleware

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type accessEventTestPolicyStorage struct {
	policies []*types.AccessPolicy
}

func (s *accessEventTestPolicyStorage) GetAccessPolicies(_ context.Context) ([]*types.AccessPolicy, error) {
	return s.policies, nil
}
func (s *accessEventTestPolicyStorage) GetAccessPolicyByID(_ context.Context, id int64) (*types.AccessPolicy, error) {
	for _, p := range s.policies {
		if p.ID == id {
			return p, nil
		}
	}
	return nil, nil
}
func (s *accessEventTestPolicyStorage) CreateAccessPolicy(_ context.Context, policy *types.AccessPolicy) error {
	s.policies = append(s.policies, policy)
	return nil
}
func (s *accessEventTestPolicyStorage) UpdateAccessPolicy(_ context.Context, _ *types.AccessPolicy) error {
	return nil
}
func (s *accessEventTestPolicyStorage) DeleteAccessPolicy(_ context.Context, _ int64) error {
	return nil
}

type mappedDIDResolver struct {
	didToAgent map[string]string
}

func (r *mappedDIDResolver) GenerateDIDWeb(agentID string) string {
	return "did:web:localhost%3A8080:agents:" + agentID
}

func (r *mappedDIDResolver) ResolveAgentIDByDID(_ context.Context, did string) string {
	return r.didToAgent[did]
}

func drainAccessEvents(ch chan events.AccessEvent, wait time.Duration) []events.AccessEvent {
	var collected []events.AccessEvent
	timer := time.NewTimer(wait)
	defer timer.Stop()
	for {
		select {
		case ev := <-ch:
			collected = append(collected, ev)
		case <-timer.C:
			return collected
		}
	}
}

// Validation contract item 4: A call allowed by a policy and a call denied by a policy
// each produce exactly one access_decision event with the right decision, policy id/name,
// caller/target, and (for a constraint failure) the failed constraint. Also covers
// default-allow, default-deny, and lifecycle refusals.
func TestPermissionCheckMiddleware_AccessDecisionEvents(t *testing.T) {
	gin.SetMode(gin.TestMode)

	callerDID := "did:web:localhost%3A8080:agents:caller-node"
	targetDID := "did:web:localhost%3A8080:agents:target-node"

	agentResolver := &testAgentResolver{
		agents: map[string]*types.AgentNode{
			"caller-node": {
				ID:              "caller-node",
				ApprovedTags:    []string{"analytics"},
				LifecycleStatus: types.AgentStatusReady,
			},
			"target-node": {
				ID:              "target-node",
				ApprovedTags:    []string{"data-service"},
				LifecycleStatus: types.AgentStatusReady,
			},
			"pending-node": {
				ID:              "pending-node",
				ApprovedTags:    []string{"data-service"},
				LifecycleStatus: types.AgentStatusPendingApproval,
			},
			"unmatched-node": {
				ID:              "unmatched-node",
				ApprovedTags:    []string{"other"},
				LifecycleStatus: types.AgentStatusReady,
			},
		},
	}
	didResolver := &mappedDIDResolver{
		didToAgent: map[string]string{
			callerDID: "caller-node",
		},
	}

	policyStore := &accessEventTestPolicyStorage{
		policies: []*types.AccessPolicy{
			{
				ID:             42,
				Name:           "analytics-allow-query",
				CallerTags:     []string{"analytics"},
				TargetTags:     []string{"data-service"},
				AllowFunctions: []string{"query_*"},
				DenyFunctions:  []string{"delete_*"},
				Constraints: map[string]types.AccessConstraint{
					"limit": {Operator: "<=", Value: float64(100)},
				},
				Action:   "allow",
				Priority: 100,
				Enabled:  true,
			},
		},
	}
	policySvc := services.NewAccessPolicyService(policyStore)
	require.NoError(t, policySvc.Initialize(context.Background()))

	makeRouter := func(defaultDeny bool) *gin.Engine {
		r := gin.New()
		r.Use(func(c *gin.Context) {
			c.Set(string(VerifiedCallerDIDKey), callerDID)
			c.Next()
		})
		r.POST("/api/v1/execute/:target",
			PermissionCheckMiddleware(policySvc, nil, agentResolver, didResolver, PermissionConfig{
				Enabled:     true,
				DefaultDeny: defaultDeny,
			}),
			func(c *gin.Context) {
				c.JSON(http.StatusOK, gin.H{"ok": true})
			},
		)
		return r
	}

	t.Run("allowed by policy emits exactly one allow event", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := makeRouter(true)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-node.query_users", bytes.NewBufferString(`{"input":{"limit":50}}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Execution-ID", "exec-allow-1")
		req.Header.Set("X-Workflow-ID", "wf-allow-1")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusOK, rec.Code)

		got := drainAccessEvents(ch, 50*time.Millisecond)
		require.Len(t, got, 1)
		ev := got[0]
		require.Equal(t, events.AccessDecision, ev.Type)
		require.Equal(t, "allow", ev.Decision)
		require.Equal(t, int64(42), ev.PolicyID)
		require.Equal(t, "analytics-allow-query", ev.PolicyName)
		require.Equal(t, "caller-node", ev.CallerNodeID)
		require.Equal(t, callerDID, ev.CallerDID)
		require.Equal(t, "target-node", ev.TargetNodeID)
		require.Equal(t, targetDID, ev.TargetDID)
		require.Equal(t, "query_users", ev.Function)
		require.Equal(t, "exec-allow-1", ev.ExecutionID)
		require.Equal(t, "wf-allow-1", ev.WorkflowID)
		require.Nil(t, ev.FailedConstraint)
	})

	t.Run("denied by policy deny_functions emits exactly one deny event", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := makeRouter(true)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-node.delete_users", bytes.NewBufferString(`{"input":{"limit":10}}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusForbidden, rec.Code)

		got := drainAccessEvents(ch, 50*time.Millisecond)
		require.Len(t, got, 1)
		ev := got[0]
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, int64(42), ev.PolicyID)
		require.Equal(t, "analytics-allow-query", ev.PolicyName)
		require.Equal(t, "delete_users", ev.Function)
		require.Nil(t, ev.FailedConstraint)
	})

	t.Run("denied by constraint failure emits exactly one deny event with failed_constraint", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := makeRouter(true)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-node.query_users", bytes.NewBufferString(`{"input":{"limit":500}}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Run-ID", "run-constraint-1")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusForbidden, rec.Code)

		got := drainAccessEvents(ch, 50*time.Millisecond)
		require.Len(t, got, 1)
		ev := got[0]
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, int64(42), ev.PolicyID)
		require.Equal(t, "analytics-allow-query", ev.PolicyName)
		require.Equal(t, "run-constraint-1", ev.WorkflowID)
		require.NotNil(t, ev.FailedConstraint)
		require.Equal(t, "limit", ev.FailedConstraint.Param)
		require.Equal(t, "<=", ev.FailedConstraint.Operator)
		require.Equal(t, float64(100), ev.FailedConstraint.Expected)
		require.Equal(t, float64(500), ev.FailedConstraint.Actual)
	})

	t.Run("default-deny emits exactly one deny event", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := makeRouter(true)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/unmatched-node.do_work", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusForbidden, rec.Code)

		got := drainAccessEvents(ch, 50*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "deny", got[0].Decision)
		require.Equal(t, "no_policy_matched", got[0].Reason)
		require.Equal(t, "unmatched-node", got[0].TargetNodeID)
	})

	t.Run("default-allow emits exactly one allow event", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := makeRouter(false)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/unmatched-node.do_work", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusOK, rec.Code)

		got := drainAccessEvents(ch, 50*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "allow", got[0].Decision)
		require.Equal(t, "default_allow", got[0].Reason)
	})

	t.Run("lifecycle refusal pending_approval emits exactly one deny event", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := makeRouter(false)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/pending-node.query_users", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusServiceUnavailable, rec.Code)

		got := drainAccessEvents(ch, 50*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "deny", got[0].Decision)
		require.Equal(t, "agent_pending_approval", got[0].Reason)
		require.Equal(t, "pending-node", got[0].TargetNodeID)
		require.Equal(t, "caller-node", got[0].CallerNodeID)
		require.Equal(t, callerDID, got[0].CallerDID)
	})
}
