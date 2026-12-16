package middleware

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// permissionGetAgentOnlyStub implements only AgentResolverInterface: it carries
// neither nodeSuspensionLookup nor executionLookup, so checkAgentSuspended must
// fall back to GetAgent and resolveParentExecutionNodeID must return no node.
type permissionGetAgentOnlyStub struct {
	agents        map[string]*types.AgentNode
	err           error
	getAgentCalls int
}

func (s *permissionGetAgentOnlyStub) GetAgent(_ context.Context, agentID string) (*types.AgentNode, error) {
	s.getAgentCalls++
	if s.err != nil {
		return nil, s.err
	}
	return s.agents[agentID], nil
}

// permissionWorkflowExecResolverStub resolves executions and workflow
// executions independently so each branch of resolveParentExecutionNodeID can
// be driven on its own.
type permissionWorkflowExecResolverStub struct {
	exec        *types.Execution
	execErr     error
	wfExec      *types.WorkflowExecution
	wfExecErr   error
	execCalls   int
	wfExecCalls int
}

func (s *permissionWorkflowExecResolverStub) GetAgent(_ context.Context, _ string) (*types.AgentNode, error) {
	return nil, nil
}

func (s *permissionWorkflowExecResolverStub) GetExecutionRecord(_ context.Context, _ string) (*types.Execution, error) {
	s.execCalls++
	if s.execErr != nil {
		return nil, s.execErr
	}
	return s.exec, nil
}

func (s *permissionWorkflowExecResolverStub) GetWorkflowExecution(_ context.Context, _ string) (*types.WorkflowExecution, error) {
	s.wfExecCalls++
	if s.wfExecErr != nil {
		return nil, s.wfExecErr
	}
	return s.wfExec, nil
}

func suspendedAgent(id string) *types.AgentNode {
	return &types.AgentNode{
		ID:              id,
		LifecycleStatus: types.AgentStatusReady,
		Suspension: &types.NodeSuspensionInfo{
			Reason:      "ops-halt",
			Actor:       "ops",
			SuspendedAt: time.Now().UTC(),
		},
	}
}

func readyAgent(id string) *types.AgentNode {
	return &types.AgentNode{ID: id, LifecycleStatus: types.AgentStatusReady}
}

func TestCheckAgentSuspended(t *testing.T) {
	ctx := context.Background()

	t.Run("empty node id is never suspended", func(t *testing.T) {
		resolver := &permissionSuspensionResolverStub{}
		suspended, err := checkAgentSuspended(ctx, resolver, "", nil)
		require.NoError(t, err)
		require.False(t, suspended)
		require.Equal(t, 0, resolver.getSuspensionCalls, "no lookup for an empty node id")
	})

	t.Run("nil resolver with a node id cannot look anything up", func(t *testing.T) {
		suspended, err := checkAgentSuspended(ctx, nil, "some-node", nil)
		require.NoError(t, err)
		require.False(t, suspended)
	})

	t.Run("preloaded agent is used without any lookup", func(t *testing.T) {
		resolver := &permissionGetAgentOnlyStub{}
		suspended, err := checkAgentSuspended(ctx, resolver, "some-node", suspendedAgent("some-node"))
		require.NoError(t, err)
		require.True(t, suspended)

		suspended, err = checkAgentSuspended(ctx, resolver, "some-node", readyAgent("some-node"))
		require.NoError(t, err)
		require.False(t, suspended)
		require.Equal(t, 0, resolver.getAgentCalls, "preloaded agent short-circuits the resolver")
	})

	t.Run("resolver without suspension lookup falls back to GetAgent", func(t *testing.T) {
		resolver := &permissionGetAgentOnlyStub{agents: map[string]*types.AgentNode{"some-node": suspendedAgent("some-node")}}
		suspended, err := checkAgentSuspended(ctx, resolver, "some-node", nil)
		require.NoError(t, err)
		require.True(t, suspended)
		require.Equal(t, 1, resolver.getAgentCalls)
	})

	t.Run("resolver without suspension lookup, active agent via GetAgent", func(t *testing.T) {
		resolver := &permissionGetAgentOnlyStub{agents: map[string]*types.AgentNode{"some-node": readyAgent("some-node")}}
		suspended, err := checkAgentSuspended(ctx, resolver, "some-node", nil)
		require.NoError(t, err)
		require.False(t, suspended)
	})

	t.Run("resolver without suspension lookup, GetAgent error propagates", func(t *testing.T) {
		resolver := &permissionGetAgentOnlyStub{err: errors.New("database unavailable")}
		suspended, err := checkAgentSuspended(ctx, resolver, "some-node", nil)
		require.Error(t, err)
		require.False(t, suspended)
	})

	t.Run("resolver without suspension lookup, missing agent is not suspended", func(t *testing.T) {
		resolver := &permissionGetAgentOnlyStub{agents: map[string]*types.AgentNode{}}
		suspended, err := checkAgentSuspended(ctx, resolver, "ghost-node", nil)
		require.NoError(t, err)
		require.False(t, suspended)
	})

	t.Run("resolver with suspension lookup prefers GetNodeSuspension", func(t *testing.T) {
		resolver := &permissionSuspensionResolverStub{
			agents:      map[string]*types.AgentNode{"some-node": readyAgent("some-node")},
			suspensions: map[string]*types.SuspendedNode{"some-node": {NodeID: "some-node"}},
		}
		suspended, err := checkAgentSuspended(ctx, resolver, "some-node", nil)
		require.NoError(t, err)
		require.True(t, suspended)
		require.Equal(t, 1, resolver.getSuspensionCalls)
		require.Equal(t, 0, resolver.getAgentCalls, "GetNodeSuspension must win over GetAgent")
	})
}

func TestResolveParentExecutionNodeID(t *testing.T) {
	ctx := context.Background()

	t.Run("resolver without execution lookup returns no node", func(t *testing.T) {
		resolver := &permissionGetAgentOnlyStub{}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "", nodeID)
		require.Equal(t, 0, resolver.getAgentCalls)
	})

	t.Run("empty parent execution id returns no node", func(t *testing.T) {
		resolver := &permissionWorkflowExecResolverStub{exec: &types.Execution{AgentNodeID: "some-node"}}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "")
		require.NoError(t, err)
		require.Equal(t, "", nodeID)
		require.Equal(t, 0, resolver.execCalls)
	})

	t.Run("execution record AgentNodeID wins", func(t *testing.T) {
		resolver := &permissionWorkflowExecResolverStub{exec: &types.Execution{ExecutionID: "exec-1", AgentNodeID: "parent-node", NodeID: "other-node"}}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "parent-node", nodeID)
		require.Equal(t, 0, resolver.wfExecCalls, "no workflow lookup once the execution record resolves")
	})

	t.Run("execution record falls back to NodeID when AgentNodeID is blank", func(t *testing.T) {
		resolver := &permissionWorkflowExecResolverStub{exec: &types.Execution{ExecutionID: "exec-1", AgentNodeID: "   ", NodeID: "parent-node"}}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "parent-node", nodeID)
		require.Equal(t, 0, resolver.wfExecCalls)
	})

	t.Run("execution record lookup error propagates", func(t *testing.T) {
		resolver := &permissionWorkflowExecResolverStub{execErr: errors.New("exec store down")}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "exec-1")
		require.Error(t, err)
		require.Equal(t, "", nodeID)
		require.Equal(t, 0, resolver.wfExecCalls)
	})

	t.Run("missing execution record falls through to workflow execution", func(t *testing.T) {
		resolver := &permissionWorkflowExecResolverStub{wfExec: &types.WorkflowExecution{AgentNodeID: "wf-node"}}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "wf-node", nodeID)
		require.Equal(t, 1, resolver.execCalls)
		require.Equal(t, 1, resolver.wfExecCalls)
	})

	t.Run("execution record without node ids falls through to workflow execution", func(t *testing.T) {
		resolver := &permissionWorkflowExecResolverStub{
			exec:   &types.Execution{ExecutionID: "exec-1"},
			wfExec: &types.WorkflowExecution{AgentNodeID: "wf-node"},
		}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "wf-node", nodeID)
	})

	t.Run("workflow execution lookup error propagates", func(t *testing.T) {
		resolver := &permissionWorkflowExecResolverStub{wfExecErr: errors.New("workflow store down")}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "exec-1")
		require.Error(t, err)
		require.Equal(t, "", nodeID)
	})

	t.Run("no execution record and no workflow execution yields no node", func(t *testing.T) {
		resolver := &permissionWorkflowExecResolverStub{}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "", nodeID)
		require.Equal(t, 1, resolver.wfExecCalls)
	})

	t.Run("workflow execution with blank AgentNodeID yields no node", func(t *testing.T) {
		resolver := &permissionWorkflowExecResolverStub{wfExec: &types.WorkflowExecution{AgentNodeID: "  "}}
		nodeID, err := resolveParentExecutionNodeID(ctx, resolver, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "", nodeID)
	})
}

// The parent-execution path through the middleware: a parent node that differs
// from the verified caller is checked for suspension on its own, and a lookup
// failure for that parent fails closed with 503 suspension_check_failed.
func TestPermissionCheckMiddleware_ParentExecutionSuspensionLookup(t *testing.T) {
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

	newResolver := func(suspensionErr error) *permissionSuspensionResolverStub {
		return &permissionSuspensionResolverStub{
			agents: map[string]*types.AgentNode{
				"target-node": {ID: "target-node", LifecycleStatus: types.AgentStatusReady},
				"caller-node": {ID: "caller-node", LifecycleStatus: types.AgentStatusReady},
			},
			executions: map[string]*types.Execution{
				"exec-parent-1": {ExecutionID: "exec-parent-1", AgentNodeID: "parent-node"},
			},
			suspensionErr: suspensionErr,
		}
	}

	t.Run("parent lookup error fails closed with 503 suspension_check_failed", func(t *testing.T) {
		called := false
		resolver := newResolver(errors.New("database unreachable"))

		router := setupPermissionRouter("", allowAllPolicy, nil, resolver, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})

		req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", strings.NewReader(`{"input":{}}`))
		req.Header.Set("X-Parent-Execution-ID", "exec-parent-1")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.False(t, called)
		require.Equal(t, http.StatusServiceUnavailable, rec.Code)
		var body map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, "suspension_check_failed", body["error"])
		require.Equal(t, "unable to verify suspension state", body["message"])
		require.Equal(t, 1, resolver.getSuspensionCalls, "one lookup for the parent node")
	})

	t.Run("suspended parent node refuses the call with 403 agent_suspended for the parent", func(t *testing.T) {
		called := false
		resolver := newResolver(nil)
		resolver.suspensions = map[string]*types.SuspendedNode{
			"parent-node": {NodeID: "parent-node", Reason: "operator-suspension-reason", Actor: "ops"},
		}

		router := setupPermissionRouter("", allowAllPolicy, nil, resolver, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})

		req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", strings.NewReader(`{"input":{}}`))
		req.Header.Set("X-Parent-Execution-ID", "exec-parent-1")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.False(t, called)
		require.Equal(t, http.StatusForbidden, rec.Code)
		var body map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, "agent_suspended", body["error"])
		require.Equal(t, "parent-node", body["node_id"], "refusal names the parent node, not the caller")
		require.Equal(t, "agent is suspended", body["message"])
		require.NotContains(t, rec.Body.String(), "operator-suspension-reason")
		require.Equal(t, 1, resolver.getSuspensionCalls)
	})

	t.Run("verified caller whose parent is a different, active node proceeds", func(t *testing.T) {
		called := false
		resolver := newResolver(nil)

		router := setupPermissionRouter("did:web:example.com:agents:caller-node", allowAllPolicy, nil, resolver, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})

		req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", strings.NewReader(`{"input":{}}`))
		req.Header.Set("X-Parent-Execution-ID", "exec-parent-1")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.True(t, called)
		require.Equal(t, http.StatusOK, rec.Code)
		require.Equal(t, 2, resolver.getSuspensionCalls, "caller and parent are each checked once")
	})

	t.Run("parent lookup error with a verified caller also fails closed", func(t *testing.T) {
		called := false
		resolver := newResolver(errors.New("database unreachable"))

		router := setupPermissionRouter("did:web:example.com:agents:caller-node", allowAllPolicy, nil, resolver, didResolver, func(c *gin.Context) {
			called = true
			c.Status(http.StatusOK)
		})

		req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", strings.NewReader(`{"input":{}}`))
		req.Header.Set("X-Parent-Execution-ID", "exec-parent-1")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.False(t, called)
		require.Equal(t, http.StatusServiceUnavailable, rec.Code)
		var body map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, "suspension_check_failed", body["error"])
		require.Equal(t, 1, resolver.getSuspensionCalls, "the caller lookup fails first; the parent is never checked")
	})
}
