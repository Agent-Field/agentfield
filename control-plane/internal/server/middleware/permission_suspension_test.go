package middleware

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type permissionSuspensionResolverStub struct {
	agents             map[string]*types.AgentNode
	suspensions        map[string]*types.SuspendedNode
	executions         map[string]*types.Execution
	suspensionErr      error
	executionErr       error
	getAgentCalls      int
	getSuspensionCalls int
}

func (s *permissionSuspensionResolverStub) GetAgent(_ context.Context, agentID string) (*types.AgentNode, error) {
	s.getAgentCalls++
	return s.agents[agentID], nil
}

func (s *permissionSuspensionResolverStub) GetNodeSuspension(_ context.Context, nodeID string) (*types.SuspendedNode, error) {
	s.getSuspensionCalls++
	if s.suspensionErr != nil {
		return nil, s.suspensionErr
	}
	return s.suspensions[nodeID], nil
}

func (s *permissionSuspensionResolverStub) GetExecutionRecord(_ context.Context, executionID string) (*types.Execution, error) {
	if s.executionErr != nil {
		return nil, s.executionErr
	}
	return s.executions[executionID], nil
}

func (s *permissionSuspensionResolverStub) GetWorkflowExecution(_ context.Context, _ string) (*types.WorkflowExecution, error) {
	return nil, nil
}

// Validation contract items 1, 2, 9 & review fixes 4, 5:
// PermissionCheckMiddleware refuses suspended targets/callers without echoing
// operator reasons, skips redundant target lookups, uses primary-key suspension
// lookup for callers, and fails closed with 503 suspension_check_failed on DB errors.
func TestPermissionCheckMiddleware_SuspensionEnforcement(t *testing.T) {
	gin.SetMode(gin.TestMode)

	allowAllPolicy := &permissionPolicyCapture{
		evaluate: func(_, _ []string, _ string, _ map[string]any) *types.PolicyEvaluationResult {
			return &types.PolicyEvaluationResult{Matched: true, Allowed: true}
		},
	}

	didResolver := &permissionDIDResolverStub{
		dids: map[string]string{
			"did:web:example.com:agents:caller-node": "caller-node",
		},
	}

	t.Run("contract 1 & fix 5: suspended target returns 403 without echoing operator reason or extra DB lookup", func(t *testing.T) {
		called := false
		resolver := &permissionSuspensionResolverStub{
			agents: map[string]*types.AgentNode{
				"target-node": {
					ID:              "target-node",
					LifecycleStatus: types.AgentStatusReady,
					Suspension: &types.NodeSuspensionInfo{
						Reason:      "secret-operator-note",
						Actor:       "ops",
						SuspendedAt: time.Now().UTC(),
					},
				},
			},
			suspensions: map[string]*types.SuspendedNode{
				"target-node": {NodeID: "target-node", Reason: "secret-operator-note", Actor: "ops", SuspendedAt: time.Now().UTC()},
			},
		}

		router := setupPermissionRouter("", allowAllPolicy, nil, resolver, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})

		req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.False(t, called)
		require.Equal(t, http.StatusForbidden, rec.Code)
		var body map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, "agent_suspended", body["error"])
		require.Equal(t, "target-node", body["node_id"])
		require.Equal(t, "agent is suspended", body["message"])
		require.NotContains(t, rec.Body.String(), "secret-operator-note")
		require.Equal(t, 0, resolver.getSuspensionCalls, "target check must use joined agent.Suspension without extra lookup")
	})

	t.Run("contract 2a & fix 4: suspended caller via verified DID uses GetNodeSuspension (not GetAgent)", func(t *testing.T) {
		called := false
		resolver := &permissionSuspensionResolverStub{
			agents: map[string]*types.AgentNode{
				"target-node": {ID: "target-node", LifecycleStatus: types.AgentStatusReady},
				"caller-node": {ID: "caller-node", LifecycleStatus: types.AgentStatusReady},
			},
			suspensions: map[string]*types.SuspendedNode{
				"caller-node": {NodeID: "caller-node", Reason: "internal-quarantine-note", Actor: "ops", SuspendedAt: time.Now().UTC()},
			},
		}

		router := setupPermissionRouter("did:web:example.com:agents:caller-node", allowAllPolicy, nil, resolver, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})

		req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.False(t, called)
		require.Equal(t, http.StatusForbidden, rec.Code)
		var body map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, "agent_suspended", body["error"])
		require.Equal(t, "caller-node", body["node_id"])
		require.Equal(t, "agent is suspended", body["message"])
		require.NotContains(t, rec.Body.String(), "internal-quarantine-note")
		require.Equal(t, 1, resolver.getAgentCalls, "only target GetAgent should be called")
		require.Equal(t, 1, resolver.getSuspensionCalls, "caller should use one GetNodeSuspension primary-key lookup")
	})

	t.Run("contract 2b: suspended caller via X-Parent-Execution-ID returns 403 agent_suspended", func(t *testing.T) {
		called := false
		resolver := &permissionSuspensionResolverStub{
			agents: map[string]*types.AgentNode{
				"target-node": {ID: "target-node", LifecycleStatus: types.AgentStatusReady},
				"caller-node": {ID: "caller-node", LifecycleStatus: types.AgentStatusReady},
			},
			suspensions: map[string]*types.SuspendedNode{
				"caller-node": {NodeID: "caller-node", Reason: "halted", Actor: "ops", SuspendedAt: time.Now().UTC()},
			},
			executions: map[string]*types.Execution{
				"exec-parent-1": {ExecutionID: "exec-parent-1", AgentNodeID: "caller-node"},
			},
		}

		router := setupPermissionRouter("", allowAllPolicy, nil, resolver, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})

		req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Parent-Execution-ID", "exec-parent-1")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.False(t, called)
		require.Equal(t, http.StatusForbidden, rec.Code)
		var body map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, "agent_suspended", body["error"])
		require.Equal(t, "caller-node", body["node_id"])
		require.Equal(t, "agent is suspended", body["message"])
	})

	t.Run("fix 4: fail closed with 503 suspension_check_failed on storage errors", func(t *testing.T) {
		called := false
		resolver := &permissionSuspensionResolverStub{
			agents: map[string]*types.AgentNode{
				"target-node": {ID: "target-node", LifecycleStatus: types.AgentStatusReady},
				"caller-node": {ID: "caller-node", LifecycleStatus: types.AgentStatusReady},
			},
			suspensionErr: errors.New("database unreachable"),
		}

		router := setupPermissionRouter("did:web:example.com:agents:caller-node", allowAllPolicy, nil, resolver, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})

		req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.False(t, called)
		require.Equal(t, http.StatusServiceUnavailable, rec.Code)
		var body map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, "suspension_check_failed", body["error"])

		// Parent execution lookup error also fails closed with 503 suspension_check_failed.
		resolver2 := &permissionSuspensionResolverStub{
			agents: map[string]*types.AgentNode{
				"target-node": {ID: "target-node", LifecycleStatus: types.AgentStatusReady},
			},
			executionErr: errors.New("db timeout"),
		}
		router2 := setupPermissionRouter("", allowAllPolicy, nil, resolver2, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})
		req = httptest.NewRequest(http.MethodPost, "/execute/target-node.run", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Parent-Execution-ID", "exec-parent-1")
		rec = httptest.NewRecorder()
		router2.ServeHTTP(rec, req)

		require.False(t, called)
		require.Equal(t, http.StatusServiceUnavailable, rec.Code)
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, "suspension_check_failed", body["error"])
	})

	t.Run("contract 9: unsuspended nodes proceed unchanged", func(t *testing.T) {
		called := false
		resolver := &permissionSuspensionResolverStub{
			agents: map[string]*types.AgentNode{
				"target-node": {ID: "target-node", LifecycleStatus: types.AgentStatusReady},
				"caller-node": {ID: "caller-node", LifecycleStatus: types.AgentStatusReady},
			},
		}

		router := setupPermissionRouter("did:web:example.com:agents:caller-node", allowAllPolicy, nil, resolver, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})

		req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.True(t, called)
		require.Equal(t, http.StatusOK, rec.Code)
	})
}
