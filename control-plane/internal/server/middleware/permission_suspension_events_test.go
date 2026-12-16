package middleware

import (
	"bytes"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// Every refusal because an agent is suspended, or because its suspension state
// could not be read, publishes exactly one deny access_decision event, so the
// event feed shows it. A call with no verified caller is attributed to the
// parent execution's agent; a verified caller is never replaced by it.
func TestPermissionCheckMiddleware_SuspensionRefusalsPublishAccessDecisions(t *testing.T) {
	gin.SetMode(gin.TestMode)

	allowAllPolicy := &permissionPolicyCapture{
		evaluate: func(_, _ []string, _ string, _ map[string]any) *types.PolicyEvaluationResult {
			return &types.PolicyEvaluationResult{Matched: true, Allowed: true}
		},
	}
	const callerDID = "did:web:example.com:agents:caller-node"
	didResolver := &permissionDIDResolverStub{
		dids: map[string]string{callerDID: "caller-node"},
	}
	suspended := func(id string) *types.SuspendedNode {
		return &types.SuspendedNode{NodeID: id, Reason: "halted", Actor: "ops", SuspendedAt: time.Now().UTC()}
	}
	ready := func(id string) *types.AgentNode {
		return &types.AgentNode{ID: id, LifecycleStatus: types.AgentStatusReady}
	}
	suspendedTarget := &types.AgentNode{ID: "target-node", LifecycleStatus: types.AgentStatusReady,
		Suspension: &types.NodeSuspensionInfo{Reason: "halted", Actor: "ops", SuspendedAt: time.Now().UTC()}}
	parentRun := map[string]*types.Execution{
		"exec-parent-1": {ExecutionID: "exec-parent-1", AgentNodeID: "parent-node"},
	}

	cases := []struct {
		name          string
		callerDID     string
		parentExec    string
		resolver      *permissionSuspensionResolverStub
		wantStatus    int
		wantReason    string
		wantCaller    string
		wantCallerDID string
	}{
		{
			name: "suspended target, no verified caller",
			resolver: &permissionSuspensionResolverStub{
				agents: map[string]*types.AgentNode{"target-node": suspendedTarget},
			},
			wantStatus: http.StatusForbidden, wantReason: "agent_suspended",
		},
		{
			name:      "suspended target, verified caller",
			callerDID: callerDID,
			resolver: &permissionSuspensionResolverStub{
				agents: map[string]*types.AgentNode{"target-node": suspendedTarget, "caller-node": ready("caller-node")},
			},
			wantStatus: http.StatusForbidden, wantReason: "agent_suspended",
			wantCaller: "caller-node", wantCallerDID: callerDID,
		},
		{
			name:      "suspended verified caller",
			callerDID: callerDID,
			resolver: &permissionSuspensionResolverStub{
				agents:      map[string]*types.AgentNode{"target-node": ready("target-node"), "caller-node": ready("caller-node")},
				suspensions: map[string]*types.SuspendedNode{"caller-node": suspended("caller-node")},
			},
			wantStatus: http.StatusForbidden, wantReason: "agent_suspended",
			wantCaller: "caller-node", wantCallerDID: callerDID,
		},
		{
			name:       "suspended parent execution agent, no verified caller",
			parentExec: "exec-parent-1",
			resolver: &permissionSuspensionResolverStub{
				agents:      map[string]*types.AgentNode{"target-node": ready("target-node"), "parent-node": ready("parent-node")},
				suspensions: map[string]*types.SuspendedNode{"parent-node": suspended("parent-node")},
				executions:  parentRun,
			},
			wantStatus: http.StatusForbidden, wantReason: "agent_suspended",
			wantCaller: "parent-node",
		},
		{
			name:       "suspended parent execution agent keeps the verified caller",
			callerDID:  callerDID,
			parentExec: "exec-parent-1",
			resolver: &permissionSuspensionResolverStub{
				agents: map[string]*types.AgentNode{
					"target-node": ready("target-node"), "caller-node": ready("caller-node"), "parent-node": ready("parent-node"),
				},
				suspensions: map[string]*types.SuspendedNode{"parent-node": suspended("parent-node")},
				executions:  parentRun,
			},
			wantStatus: http.StatusForbidden, wantReason: "agent_suspended",
			wantCaller: "caller-node", wantCallerDID: callerDID,
		},
		{
			name:      "caller suspension lookup fails",
			callerDID: callerDID,
			resolver: &permissionSuspensionResolverStub{
				agents:        map[string]*types.AgentNode{"target-node": ready("target-node"), "caller-node": ready("caller-node")},
				suspensionErr: errors.New("storage unavailable"),
			},
			wantStatus: http.StatusServiceUnavailable, wantReason: "suspension_check_failed",
			wantCaller: "caller-node", wantCallerDID: callerDID,
		},
		{
			name:       "parent execution lookup fails",
			parentExec: "exec-parent-1",
			resolver: &permissionSuspensionResolverStub{
				agents:       map[string]*types.AgentNode{"target-node": ready("target-node")},
				executionErr: errors.New("storage unavailable"),
			},
			wantStatus: http.StatusServiceUnavailable, wantReason: "suspension_check_failed",
		},
		{
			name:       "parent suspension lookup fails, no verified caller",
			parentExec: "exec-parent-1",
			resolver: &permissionSuspensionResolverStub{
				agents:        map[string]*types.AgentNode{"target-node": ready("target-node"), "parent-node": ready("parent-node")},
				executions:    parentRun,
				suspensionErr: errors.New("storage unavailable"),
			},
			wantStatus: http.StatusServiceUnavailable, wantReason: "suspension_check_failed",
			wantCaller: "parent-node",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ch := events.GlobalAccessEventBus.Subscribe(t.Name())
			defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

			router := setupPermissionRouter(tc.callerDID, allowAllPolicy, nil, tc.resolver, didResolver, func(c *gin.Context) {
				c.Status(http.StatusOK)
			})
			req := httptest.NewRequest(http.MethodPost, "/execute/target-node.run", bytes.NewBufferString(`{"input":{}}`))
			if tc.parentExec != "" {
				req.Header.Set("X-Parent-Execution-ID", tc.parentExec)
			}
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			require.Equal(t, tc.wantStatus, rec.Code)

			got := drainAccessEvents(ch, 50*time.Millisecond)
			require.Len(t, got, 1, "one access decision per refused call")
			ev := got[0]
			require.Equal(t, events.AccessDecision, ev.Type)
			require.Equal(t, "deny", ev.Decision)
			require.Equal(t, tc.wantReason, ev.Reason)
			require.Equal(t, "target-node", ev.TargetNodeID)
			require.Equal(t, "did:web:example.com:agents:target-node", ev.TargetDID)
			require.Equal(t, "run", ev.Function)
			require.Equal(t, tc.wantCaller, ev.CallerNodeID)
			require.Equal(t, tc.wantCallerDID, ev.CallerDID)
			require.Zero(t, ev.PolicyID)
			require.Empty(t, ev.PolicyName)
		})
	}
}
