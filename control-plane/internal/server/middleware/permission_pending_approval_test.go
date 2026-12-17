package middleware

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type pendingApprovalTestResolver struct {
	agents      map[string]*types.AgentNode
	suspensions map[string]*types.SuspendedNode
	executions  map[string]*types.Execution
}

func (r *pendingApprovalTestResolver) GetAgent(_ context.Context, agentID string) (*types.AgentNode, error) {
	return r.agents[agentID], nil
}

func (r *pendingApprovalTestResolver) GetNodeSuspension(_ context.Context, nodeID string) (*types.SuspendedNode, error) {
	return r.suspensions[nodeID], nil
}

func (r *pendingApprovalTestResolver) GetExecutionRecord(_ context.Context, executionID string) (*types.Execution, error) {
	return r.executions[executionID], nil
}

func (r *pendingApprovalTestResolver) GetWorkflowExecution(_ context.Context, _ string) (*types.WorkflowExecution, error) {
	return nil, nil
}

func TestPermissionMiddleware_PendingApprovalWaitMode_DefersDecisionAndEnforcesCallerSuspension(t *testing.T) {
	gin.SetMode(gin.TestMode)

	const (
		callerDID          = "did:web:localhost:agents:caller-node"
		suspendedCallerDID = "did:web:localhost:agents:suspended-caller"
	)

	resolver := &pendingApprovalTestResolver{
		agents: map[string]*types.AgentNode{
			"pending-node": {
				ID:              "pending-node",
				LifecycleStatus: types.AgentStatusPendingApproval,
			},
			"suspended-pending-node": {
				ID:              "suspended-pending-node",
				LifecycleStatus: types.AgentStatusPendingApproval,
				Suspension:      &types.NodeSuspensionInfo{Reason: "security"},
			},
		},
		suspensions: map[string]*types.SuspendedNode{
			"suspended-caller": {NodeID: "suspended-caller", Reason: "abuse"},
			"suspended-parent": {NodeID: "suspended-parent", Reason: "abuse"},
		},
		executions: map[string]*types.Execution{
			"exec-parent-suspended": {ExecutionID: "exec-parent-suspended", AgentNodeID: "suspended-parent"},
		},
	}

	didResolver := &permissionDIDResolverStub{
		dids: map[string]string{
			callerDID:          "caller-node",
			suspendedCallerDID: "suspended-caller",
		},
	}

	makeRouter := func(verifiedCaller string, handler func(*gin.Context)) *gin.Engine {
		r := gin.New()
		r.Use(func(c *gin.Context) {
			if verifiedCaller != "" {
				c.Set(string(VerifiedCallerDIDKey), verifiedCaller)
			}
			c.Next()
		})
		r.Use(PermissionCheckMiddleware(
			&testPolicyService{result: &types.PolicyEvaluationResult{Matched: true, Allowed: false, Reason: "policy_deny"}},
			nil,
			resolver,
			didResolver,
			PermissionConfig{Enabled: true, DefaultDeny: true, HoldPendingApproval: true},
		))
		r.POST("/api/v1/execute/:target", handler)
		return r
	}

	t.Run("defers policy evaluation and emits zero access events at intake", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		var reached bool
		var pendingFlag bool
		var targetDID string
		router := makeRouter(callerDID, func(c *gin.Context) {
			reached = true
			pendingFlag = IsTargetPendingApproval(c)
			targetDID = GetTargetDID(c)
			c.Status(http.StatusAccepted)
		})

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/pending-node.charge", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusAccepted, rec.Code)
		require.True(t, reached, "handler must be reached so it can hold the call")
		require.True(t, pendingFlag, "TargetPendingApprovalKey must be true")
		require.NotEmpty(t, targetDID)
		require.Empty(t, drainAccessEvents(ch, 50*time.Millisecond), "wait mode must emit zero AccessEvents at intake")
	})

	t.Run("suspended target still fails immediately with 403", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := makeRouter(callerDID, func(c *gin.Context) {
			t.Fatal("handler must not run for suspended target")
		})
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/suspended-pending-node.charge", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusForbidden, rec.Code)
		require.Contains(t, rec.Body.String(), "agent_suspended")
		got := drainAccessEvents(ch, 50*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "agent_suspended", got[0].Reason)
	})

	t.Run("suspended verified caller fails immediately with 403 even when target is pending_approval", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := makeRouter(suspendedCallerDID, func(c *gin.Context) {
			t.Fatal("handler must not run for suspended caller")
		})
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/pending-node.charge", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusForbidden, rec.Code)
		require.Contains(t, rec.Body.String(), "agent_suspended")
		got := drainAccessEvents(ch, 50*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "agent_suspended", got[0].Reason)
	})

	t.Run("suspended parent execution caller fails immediately with 403 even when target is pending_approval", func(t *testing.T) {
		ch := events.GlobalAccessEventBus.Subscribe(t.Name())
		defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

		router := makeRouter("", func(c *gin.Context) {
			t.Fatal("handler must not run for suspended parent execution")
		})
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/pending-node.charge", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Parent-Execution-ID", "exec-parent-suspended")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)

		require.Equal(t, http.StatusForbidden, rec.Code)
		require.Contains(t, rec.Body.String(), "agent_suspended")
		got := drainAccessEvents(ch, 50*time.Millisecond)
		require.Len(t, got, 1)
		require.Equal(t, "agent_suspended", got[0].Reason)
		require.Equal(t, "suspended-parent", got[0].CallerNodeID)
	})
}

func TestPermissionMiddleware_PendingApprovalRejectModeAndHeaderOptOut_Returns503(t *testing.T) {
	gin.SetMode(gin.TestMode)

	resolver := &pendingApprovalTestResolver{
		agents: map[string]*types.AgentNode{
			"pending-node": {
				ID:              "pending-node",
				LifecycleStatus: types.AgentStatusPendingApproval,
			},
		},
	}

	cases := []struct {
		name         string
		holdEnabled  bool
		headerValue  string
		routePattern string
		reqPath      string
	}{
		{
			name:         "reject policy mode",
			holdEnabled:  false,
			routePattern: "/api/v1/execute/:target",
			reqPath:      "/api/v1/execute/pending-node.work",
		},
		{
			name:         "wait mode with per-request reject header opt-out",
			holdEnabled:  true,
			headerValue:  "reject",
			routePattern: "/api/v1/execute/:target",
			reqPath:      "/api/v1/execute/pending-node.work",
		},
		{
			name:         "session start always rejects",
			holdEnabled:  false,
			routePattern: "/api/v1/session-targets/:target/start",
			reqPath:      "/api/v1/session-targets/pending-node.chat/start",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ch := events.GlobalAccessEventBus.Subscribe(t.Name())
			defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

			r := gin.New()
			r.Use(PermissionCheckMiddleware(
				&testPolicyService{},
				nil,
				resolver,
				&permissionDIDResolverStub{},
				PermissionConfig{Enabled: true, HoldPendingApproval: tc.holdEnabled},
			))
			r.POST(tc.routePattern, func(c *gin.Context) {
				t.Fatal("handler must not be reached when rejecting pending approval")
			})

			req := httptest.NewRequest(http.MethodPost, tc.reqPath, bytes.NewBufferString(`{}`))
			if tc.headerValue != "" {
				req.Header.Set(PendingApprovalHeader, tc.headerValue)
			}
			rec := httptest.NewRecorder()
			r.ServeHTTP(rec, req)

			require.Equal(t, http.StatusServiceUnavailable, rec.Code)
			require.Contains(t, rec.Body.String(), "agent_pending_approval")

			got := drainAccessEvents(ch, 50*time.Millisecond)
			require.Len(t, got, 1)
			require.Equal(t, "deny", got[0].Decision)
			require.Equal(t, "agent_pending_approval", got[0].Reason)
		})
	}
}

func TestPermissionMiddleware_RejectMode_MatchesPreExistingOrderAndLegacyCompat(t *testing.T) {
	gin.SetMode(gin.TestMode)

	const suspendedCallerDID = "did:web:localhost:agents:suspended-caller"

	resolver := &pendingApprovalTestResolver{
		agents: map[string]*types.AgentNode{
			"ready-node": {
				ID:              "ready-node",
				LifecycleStatus: types.AgentStatusReady,
				ApprovedTags:    []string{"payments"},
			},
			"pending-node": {
				ID:              "pending-node",
				LifecycleStatus: types.AgentStatusPendingApproval,
			},
		},
		suspensions: map[string]*types.SuspendedNode{
			"suspended-caller": {NodeID: "suspended-caller", Reason: "abuse"},
		},
	}
	didResolver := &permissionDIDResolverStub{
		dids: map[string]string{
			suspendedCallerDID: "suspended-caller",
		},
	}

	t.Run("legacy reasoner and skill routes keep pre-existing middleware passthrough", func(t *testing.T) {
		r := gin.New()
		mw := PermissionCheckMiddleware(
			&testPolicyService{result: &types.PolicyEvaluationResult{Matched: true, Allowed: false, PolicyID: 7, PolicyName: "deny-payments", Reason: "denied"}},
			nil,
			resolver,
			didResolver,
			PermissionConfig{Enabled: true, DefaultDeny: true, HoldPendingApproval: true},
		)
		r.POST("/api/v1/reasoners/:reasoner_id", mw, func(c *gin.Context) {
			c.JSON(http.StatusOK, gin.H{"passed": true})
		})
		r.POST("/api/v1/skills/:skill_id", mw, func(c *gin.Context) {
			c.JSON(http.StatusOK, gin.H{"passed": true})
		})
		for _, path := range []string{"/api/v1/reasoners/ready-node.charge", "/api/v1/skills/ready-node.refund"} {
			req := httptest.NewRequest(http.MethodPost, path, bytes.NewBufferString(`{"input":{}}`))
			rec := httptest.NewRecorder()
			r.ServeHTTP(rec, req)
			require.Equal(t, http.StatusOK, rec.Code, path)
		}
	})

	t.Run("reject mode checks pending_approval before suspended caller (origin/main order)", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			holdEnabled bool
			header      string
		}{
			{name: "reject policy", holdEnabled: false},
			{name: "wait policy with reject header", holdEnabled: true, header: "reject"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				ch := events.GlobalAccessEventBus.Subscribe(t.Name())
				defer events.GlobalAccessEventBus.Unsubscribe(t.Name())

				r := gin.New()
				r.Use(func(c *gin.Context) {
					c.Set(string(VerifiedCallerDIDKey), suspendedCallerDID)
					c.Next()
				})
				r.Use(PermissionCheckMiddleware(
					&testPolicyService{},
					nil,
					resolver,
					didResolver,
					PermissionConfig{Enabled: true, HoldPendingApproval: tc.holdEnabled},
				))
				r.POST("/api/v1/execute/:target", func(c *gin.Context) {
					t.Fatal("handler must not run in reject mode")
				})

				req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/pending-node.work", bytes.NewBufferString(`{}`))
				if tc.header != "" {
					req.Header.Set(PendingApprovalHeader, tc.header)
				}
				rec := httptest.NewRecorder()
				r.ServeHTTP(rec, req)

				require.Equal(t, http.StatusServiceUnavailable, rec.Code)
				require.Contains(t, rec.Body.String(), `"error":"agent_pending_approval"`)
				require.Contains(t, rec.Body.String(), `"target_agent_id":"pending-node"`)

				got := drainAccessEvents(ch, 50*time.Millisecond)
				require.Len(t, got, 1)
				require.Equal(t, "deny", got[0].Decision)
				require.Equal(t, "agent_pending_approval", got[0].Reason)
			})
		}
	})
}
