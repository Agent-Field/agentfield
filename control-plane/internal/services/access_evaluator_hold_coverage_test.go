package services

import (
	"context"
	"errors"
	"net/http"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

type fakeAccessPolicyEvaluator struct {
	lastCallerTags []string
	lastTargetTags []string
	lastFn         string
	lastInput      map[string]any
	result         *types.PolicyEvaluationResult
}

func (f *fakeAccessPolicyEvaluator) EvaluateAccess(callerTags, targetTags []string, functionName string, inputParams map[string]any) *types.PolicyEvaluationResult {
	f.lastCallerTags = append([]string(nil), callerTags...)
	f.lastTargetTags = append([]string(nil), targetTags...)
	f.lastFn = functionName
	f.lastInput = inputParams
	return f.result
}

type fakeAccessTagVCVerifier struct {
	doc *types.AgentTagVCDocument
	err error
}

func (f *fakeAccessTagVCVerifier) VerifyAgentTagVC(_ context.Context, _ string) (*types.AgentTagVCDocument, error) {
	return f.doc, f.err
}

type fakeAccessDIDResolver struct {
	byDID map[string]string
}

func (f *fakeAccessDIDResolver) GenerateDIDWeb(agentID string) string {
	return "did:web:test.local:agents:" + agentID
}

func (f *fakeAccessDIDResolver) ResolveAgentIDByDID(_ context.Context, did string) string {
	return f.byDID[did]
}

// basicAgentResolver only implements AccessAgentResolver (not suspension/execution lookup).
type basicAgentResolver struct {
	agents map[string]*types.AgentNode
	err    error
}

func (r *basicAgentResolver) GetAgent(_ context.Context, agentID string) (*types.AgentNode, error) {
	if r.err != nil {
		return nil, r.err
	}
	return r.agents[agentID], nil
}

// fullAccessResolver implements AccessAgentResolver, accessNodeSuspensionLookup, and accessExecutionLookup.
type fullAccessResolver struct {
	agents       map[string]*types.AgentNode
	agentErr     error
	suspensions  map[string]*types.SuspendedNode
	suspErrFor   map[string]error
	execs        map[string]*types.Execution
	execErr      error
	wfExecs      map[string]*types.WorkflowExecution
	wfExecErr    error
}

func (r *fullAccessResolver) GetAgent(_ context.Context, agentID string) (*types.AgentNode, error) {
	if r.agentErr != nil {
		return nil, r.agentErr
	}
	return r.agents[agentID], nil
}

func (r *fullAccessResolver) GetNodeSuspension(_ context.Context, nodeID string) (*types.SuspendedNode, error) {
	if err, ok := r.suspErrFor[nodeID]; ok && err != nil {
		return nil, err
	}
	return r.suspensions[nodeID], nil
}

func (r *fullAccessResolver) GetExecutionRecord(_ context.Context, executionID string) (*types.Execution, error) {
	if r.execErr != nil {
		return nil, r.execErr
	}
	return r.execs[executionID], nil
}

func (r *fullAccessResolver) GetWorkflowExecution(_ context.Context, executionID string) (*types.WorkflowExecution, error) {
	if r.wfExecErr != nil {
		return nil, r.wfExecErr
	}
	return r.wfExecs[executionID], nil
}

func subscribeAccessEvents(t *testing.T, subID string) chan events.AccessEvent {
	t.Helper()
	ch := events.GlobalAccessEventBus.Subscribe(subID)
	t.Cleanup(func() {
		events.GlobalAccessEventBus.Unsubscribe(subID)
	})
	return ch
}

func readAccessEvent(t *testing.T, ch <-chan events.AccessEvent) events.AccessEvent {
	t.Helper()
	select {
	case ev := <-ch:
		return ev
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for AccessEvent")
		return events.AccessEvent{}
	}
}

func TestAccessEvaluator_ResolveIdentities(t *testing.T) {
	ctx := context.Background()
	didResolver := &fakeAccessDIDResolver{
		byDID: map[string]string{
			"did:key:caller-1": "caller-node-1",
		},
	}
	eval := NewAccessEvaluator(nil, nil, nil, didResolver, false)

	// Resolves caller node ID from DID and generates target DID from TargetAgentID.
	callerID, targetDID := eval.ResolveIdentities(ctx, CallAuthInput{
		CallerDID:     "did:key:caller-1",
		TargetAgentID: "target-a",
	})
	require.Equal(t, "caller-node-1", callerID)
	require.Equal(t, "did:web:test.local:agents:target-a", targetDID)

	// Unresolved caller DID logs warning and yields anonymous caller.
	callerID, targetDID = eval.ResolveIdentities(ctx, CallAuthInput{
		CallerDID:     "did:key:unknown",
		TargetAgentID: "target-a",
		TargetDID:     "  did:web:explicit  ",
	})
	require.Empty(t, callerID)
	require.Equal(t, "did:web:explicit", targetDID)

	// Explicit CallerNodeID is trimmed and takes precedence over DID resolution.
	callerID, targetDID = eval.ResolveIdentities(ctx, CallAuthInput{
		CallerNodeID: "  explicit-node  ",
		CallerDID:    "did:key:unknown",
	})
	require.Equal(t, "explicit-node", callerID)
	require.Empty(t, targetDID)
}

func TestAccessEvaluator_CheckAccessAgentSuspendedAndParentLookup(t *testing.T) {
	ctx := context.Background()

	// Empty node ID returns false, nil.
	susp, err := CheckAccessAgentSuspended(ctx, nil, "", nil)
	require.NoError(t, err)
	require.False(t, susp)

	// Cached agent branch.
	susp, err = CheckAccessAgentSuspended(ctx, nil, "n1", &types.AgentNode{
		ID:         "n1",
		Suspension: &types.NodeSuspensionInfo{Reason: "manual"},
	})
	require.NoError(t, err)
	require.True(t, susp)

	susp, err = CheckAccessAgentSuspended(ctx, nil, "n1", &types.AgentNode{ID: "n1"})
	require.NoError(t, err)
	require.False(t, susp)

	// Resolver implementing accessNodeSuspensionLookup.
	full := &fullAccessResolver{
		suspensions: map[string]*types.SuspendedNode{
			"n-susp": {NodeID: "n-susp", Reason: "manual"},
		},
		suspErrFor: map[string]error{
			"n-err": errors.New("db down"),
		},
	}
	susp, err = CheckAccessAgentSuspended(ctx, full, "n-susp", nil)
	require.NoError(t, err)
	require.True(t, susp)

	susp, err = CheckAccessAgentSuspended(ctx, full, "n-ok", nil)
	require.NoError(t, err)
	require.False(t, susp)

	_, err = CheckAccessAgentSuspended(ctx, full, "n-err", nil)
	require.Error(t, err)

	// Resolver implementing only AccessAgentResolver.
	basic := &basicAgentResolver{
		agents: map[string]*types.AgentNode{
			"n-susp": {ID: "n-susp", Suspension: &types.NodeSuspensionInfo{Reason: "manual"}},
			"n-ok":   {ID: "n-ok"},
		},
	}
	susp, err = CheckAccessAgentSuspended(ctx, basic, "n-susp", nil)
	require.NoError(t, err)
	require.True(t, susp)

	susp, err = CheckAccessAgentSuspended(ctx, basic, "n-ok", nil)
	require.NoError(t, err)
	require.False(t, susp)

	basicErr := &basicAgentResolver{err: errors.New("agent lookup failed")}
	_, err = CheckAccessAgentSuspended(ctx, basicErr, "n-any", nil)
	require.Error(t, err)

	// Nil resolver returns false, nil.
	susp, err = CheckAccessAgentSuspended(ctx, nil, "n-any", nil)
	require.NoError(t, err)
	require.False(t, susp)

	// ResolveAccessParentExecutionNodeID cases.
	id, err := ResolveAccessParentExecutionNodeID(ctx, basic, "exec-1")
	require.NoError(t, err)
	require.Empty(t, id)

	id, err = ResolveAccessParentExecutionNodeID(ctx, full, "")
	require.NoError(t, err)
	require.Empty(t, id)

	full.execs = map[string]*types.Execution{
		"e-agent": {ExecutionID: "e-agent", AgentNodeID: " node-from-agent "},
		"e-node":  {ExecutionID: "e-node", NodeID: " node-from-node "},
		"e-empty": {ExecutionID: "e-empty"},
	}
	full.wfExecs = map[string]*types.WorkflowExecution{
		"e-empty": {ExecutionID: "e-empty", AgentNodeID: " wf-node "},
	}

	id, err = ResolveAccessParentExecutionNodeID(ctx, full, "e-agent")
	require.NoError(t, err)
	require.Equal(t, "node-from-agent", id)

	id, err = ResolveAccessParentExecutionNodeID(ctx, full, "e-node")
	require.NoError(t, err)
	require.Equal(t, "node-from-node", id)

	id, err = ResolveAccessParentExecutionNodeID(ctx, full, "e-empty")
	require.NoError(t, err)
	require.Equal(t, "wf-node", id)

	id, err = ResolveAccessParentExecutionNodeID(ctx, full, "e-missing")
	require.NoError(t, err)
	require.Empty(t, id)

	full.wfExecErr = errors.New("wf lookup error")
	_, err = ResolveAccessParentExecutionNodeID(ctx, full, "e-missing")
	require.Error(t, err)
	full.wfExecErr = nil

	full.execErr = errors.New("exec lookup error")
	_, err = ResolveAccessParentExecutionNodeID(ctx, full, "e-agent")
	require.Error(t, err)
}

func TestAccessEvaluator_CheckCallerSuspension(t *testing.T) {
	ctx := context.Background()
	didResolver := &fakeAccessDIDResolver{
		byDID: map[string]string{
			"did:key:c1": "caller-1",
			"did:key:c2": "caller-2",
		},
	}

	t.Run("caller suspended returns 403 and emits deny event", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-susp-caller")
		resolver := &fullAccessResolver{
			suspensions: map[string]*types.SuspendedNode{
				"caller-1": {NodeID: "caller-1", Reason: "policy"},
			},
		}
		eval := NewAccessEvaluator(nil, nil, resolver, didResolver, false)
		out := eval.CheckCallerSuspension(ctx, CallAuthInput{
			CallerDID:     "did:key:c1",
			TargetAgentID: "target-1",
			FunctionName:  "run",
			ExecutionID:   "exec-1",
			WorkflowID:    "wf-1",
		})
		require.NotNil(t, out)
		require.False(t, out.Allowed)
		require.Equal(t, http.StatusForbidden, out.HTTPStatus)
		require.Equal(t, "agent_suspended", out.ErrorCode)
		require.Equal(t, "caller-1", out.NodeID)

		ev := readAccessEvent(t, ch)
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, "agent_suspended", ev.Reason)
		require.Equal(t, "caller-1", ev.CallerNodeID)
		require.Equal(t, "target-1", ev.TargetNodeID)
	})

	t.Run("caller suspension lookup error returns 503", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-susp-caller-err")
		resolver := &fullAccessResolver{
			suspErrFor: map[string]error{"caller-1": errors.New("db error")},
		}
		eval := NewAccessEvaluator(nil, nil, resolver, didResolver, false)
		out := eval.CheckCallerSuspension(ctx, CallAuthInput{
			CallerDID:     "did:key:c1",
			TargetAgentID: "target-1",
		})
		require.NotNil(t, out)
		require.Equal(t, http.StatusServiceUnavailable, out.HTTPStatus)
		require.Equal(t, "suspension_check_failed", out.ErrorCode)

		ev := readAccessEvent(t, ch)
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, "suspension_check_failed", ev.Reason)
	})

	t.Run("parent execution lookup error returns 503", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-susp-parent-lookup-err")
		resolver := &fullAccessResolver{
			execErr: errors.New("exec store down"),
		}
		eval := NewAccessEvaluator(nil, nil, resolver, didResolver, false)
		out := eval.CheckCallerSuspension(ctx, CallAuthInput{
			ParentExecutionID: "parent-exec-1",
			TargetAgentID:     "target-1",
		})
		require.NotNil(t, out)
		require.Equal(t, http.StatusServiceUnavailable, out.HTTPStatus)
		require.Equal(t, "suspension_check_failed", out.ErrorCode)

		ev := readAccessEvent(t, ch)
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, "suspension_check_failed", ev.Reason)
	})

	t.Run("parent node suspended with anonymous caller attributes event to parent", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-susp-parent-anon")
		resolver := &fullAccessResolver{
			execs: map[string]*types.Execution{
				"parent-exec-1": {ExecutionID: "parent-exec-1", AgentNodeID: "parent-node"},
			},
			suspensions: map[string]*types.SuspendedNode{
				"parent-node": {NodeID: "parent-node"},
			},
		}
		eval := NewAccessEvaluator(nil, nil, resolver, didResolver, false)
		out := eval.CheckCallerSuspension(ctx, CallAuthInput{
			ParentExecutionID: "parent-exec-1",
			TargetAgentID:     "target-1",
		})
		require.NotNil(t, out)
		require.Equal(t, http.StatusForbidden, out.HTTPStatus)
		require.Equal(t, "agent_suspended", out.ErrorCode)
		require.Equal(t, "parent-node", out.NodeID)

		ev := readAccessEvent(t, ch)
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, "parent-node", ev.CallerNodeID)
	})

	t.Run("parent node suspension check error with authenticated caller keeps caller identity", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-susp-parent-check-err")
		resolver := &fullAccessResolver{
			execs: map[string]*types.Execution{
				"parent-exec-1": {ExecutionID: "parent-exec-1", AgentNodeID: "parent-node"},
			},
			suspErrFor: map[string]error{
				"parent-node": errors.New("parent susp err"),
			},
		}
		eval := NewAccessEvaluator(nil, nil, resolver, didResolver, false)
		out := eval.CheckCallerSuspension(ctx, CallAuthInput{
			CallerDID:         "did:key:c2",
			ParentExecutionID: "parent-exec-1",
			TargetAgentID:     "target-1",
		})
		require.NotNil(t, out)
		require.Equal(t, http.StatusServiceUnavailable, out.HTTPStatus)
		require.Equal(t, "suspension_check_failed", out.ErrorCode)

		ev := readAccessEvent(t, ch)
		require.Equal(t, "caller-2", ev.CallerNodeID)
		require.Equal(t, "did:key:c2", ev.CallerDID)
		require.Equal(t, "suspension_check_failed", ev.Reason)
	})

	t.Run("clear caller and clear parent return nil", func(t *testing.T) {
		resolver := &fullAccessResolver{
			execs: map[string]*types.Execution{
				"parent-exec-1": {ExecutionID: "parent-exec-1", AgentNodeID: "parent-node"},
			},
		}
		eval := NewAccessEvaluator(nil, nil, resolver, didResolver, false)
		out := eval.CheckCallerSuspension(ctx, CallAuthInput{
			CallerDID:         "did:key:c2",
			ParentExecutionID: "parent-exec-1",
			TargetAgentID:     "target-1",
		})
		require.Nil(t, out)
	})
}

func TestAccessEvaluator_EvaluatePolicyAndEvaluateCall(t *testing.T) {
	ctx := context.Background()
	didResolver := &fakeAccessDIDResolver{
		byDID: map[string]string{"did:key:caller": "caller-a"},
	}
	targetAgent := &types.AgentNode{
		ID:           "target-a",
		ApprovedTags: []string{"finance"},
	}

	t.Run("matched allow using verified tag VC", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-pol-allow")
		policy := &fakeAccessPolicyEvaluator{
			result: &types.PolicyEvaluationResult{
				Matched:    true,
				Allowed:    true,
				PolicyID:   42,
				PolicyName: "allow-finance",
				Reason:     "tag_match",
			},
		}
		verifier := &fakeAccessTagVCVerifier{
			doc: &types.AgentTagVCDocument{
				CredentialSubject: types.AgentTagVCCredentialSubject{
					Permissions: types.AgentTagVCPermissions{
						Tags: []string{"billing"},
					},
				},
			},
		}
		eval := NewAccessEvaluator(policy, verifier, nil, didResolver, true)
		out := eval.EvaluateCall(ctx, CallAuthInput{
			CallerDID:     "did:key:caller",
			TargetAgent:   targetAgent,
			TargetAgentID: "target-a",
			FunctionName:  "pay",
			InputParams:   map[string]any{"amount": 10},
			ExecutionID:   "exec-allow",
			WorkflowID:    "wf-allow",
		})
		require.True(t, out.Allowed)
		require.True(t, out.RequiresPermission)
		require.Equal(t, http.StatusOK, out.HTTPStatus)
		require.Equal(t, int64(42), out.PolicyID)
		require.Equal(t, "allow-finance", out.PolicyName)
		require.Equal(t, []string{"billing"}, policy.lastCallerTags)
		require.Equal(t, []string{"finance"}, policy.lastTargetTags)

		ev := readAccessEvent(t, ch)
		require.Equal(t, "allow", ev.Decision)
		require.Equal(t, int64(42), ev.PolicyID)
		require.Equal(t, "allow-finance", ev.PolicyName)
	})

	t.Run("matched deny with failed constraint", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-pol-deny")
		fc := &types.FailedConstraint{Param: "amount", Operator: "<=", Expected: 100, Actual: 500}
		policy := &fakeAccessPolicyEvaluator{
			result: &types.PolicyEvaluationResult{
				Matched:          true,
				Allowed:          false,
				PolicyID:         7,
				PolicyName:       "limit-amount",
				Reason:           "constraint_failed",
				FailedConstraint: fc,
			},
		}
		// No VC returned (nil, nil): falls back to registration tags via AgentResolver.
		resolver := &basicAgentResolver{
			agents: map[string]*types.AgentNode{
				"caller-a": {ID: "caller-a", ApprovedTags: []string{"ops"}},
			},
		}
		eval := NewAccessEvaluator(policy, &fakeAccessTagVCVerifier{}, resolver, didResolver, false)
		out := eval.EvaluatePolicy(ctx, CallAuthInput{
			CallerDID:     "did:key:caller",
			TargetAgent:   targetAgent,
			TargetAgentID: "target-a",
			FunctionName:  "pay",
		})
		require.False(t, out.Allowed)
		require.True(t, out.RequiresPermission)
		require.Equal(t, http.StatusForbidden, out.HTTPStatus)
		require.Equal(t, "access_denied", out.ErrorCode)
		require.Equal(t, fc, out.FailedConstraint)
		require.Equal(t, []string{"ops"}, policy.lastCallerTags)

		ev := readAccessEvent(t, ch)
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, int64(7), ev.PolicyID)
		require.Equal(t, fc, ev.FailedConstraint)
	})

	t.Run("VC verification error fails closed with empty caller tags", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-pol-vc-fail")
		policy := &fakeAccessPolicyEvaluator{
			result: &types.PolicyEvaluationResult{Matched: false},
		}
		resolver := &basicAgentResolver{
			agents: map[string]*types.AgentNode{
				"caller-a": {ID: "caller-a", ApprovedTags: []string{"should-not-use"}},
			},
		}
		eval := NewAccessEvaluator(
			policy,
			&fakeAccessTagVCVerifier{err: errors.New("revoked vc")},
			resolver,
			didResolver,
			true,
		)
		out := eval.EvaluatePolicy(ctx, CallAuthInput{
			CallerDID:     "did:key:caller",
			TargetAgent:   targetAgent,
			TargetAgentID: "target-a",
			FunctionName:  "pay",
		})
		require.False(t, out.Allowed)
		require.Equal(t, http.StatusForbidden, out.HTTPStatus)
		require.Equal(t, "no_policy_matched", out.ErrorCode)
		require.Empty(t, policy.lastCallerTags, "failed VC verification must not fall back to registration tags")

		ev := readAccessEvent(t, ch)
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, "no_policy_matched", ev.Reason)
	})

	t.Run("no policy matched with default allow and nil policy service", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-pol-default-allow")
		policy := &fakeAccessPolicyEvaluator{
			result: &types.PolicyEvaluationResult{Matched: false},
		}
		eval := NewAccessEvaluator(policy, nil, nil, didResolver, false)
		out := eval.EvaluatePolicy(ctx, CallAuthInput{
			TargetAgent:   targetAgent,
			TargetAgentID: "target-a",
		})
		require.True(t, out.Allowed)
		require.Equal(t, "default_allow", out.Reason)
		ev := readAccessEvent(t, ch)
		require.Equal(t, "allow", ev.Decision)
		require.Equal(t, "default_allow", ev.Reason)

		evalNil := NewAccessEvaluator(nil, nil, nil, didResolver, true)
		outNil := evalNil.EvaluatePolicy(ctx, CallAuthInput{TargetAgentID: "target-a"})
		require.True(t, outNil.Allowed)
		require.Equal(t, "default_allow", outNil.Reason)
		evNil := readAccessEvent(t, ch)
		require.Equal(t, "allow", evNil.Decision)
	})

	t.Run("EvaluateCall denies suspended target agent before caller/policy checks", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-call-target-susp")
		eval := NewAccessEvaluator(nil, nil, nil, didResolver, false)
		out := eval.EvaluateCall(ctx, CallAuthInput{
			CallerDID:     "did:key:caller",
			TargetAgent:   &types.AgentNode{ID: "target-s", Suspension: &types.NodeSuspensionInfo{Reason: "manual"}},
			TargetAgentID: "target-s",
			FunctionName:  "run",
		})
		require.False(t, out.Allowed)
		require.Equal(t, http.StatusForbidden, out.HTTPStatus)
		require.Equal(t, "agent_suspended", out.ErrorCode)
		require.Equal(t, "target-s", out.NodeID)

		ev := readAccessEvent(t, ch)
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, "agent_suspended", ev.Reason)
		require.Equal(t, "target-s", ev.TargetNodeID)
	})

	t.Run("EvaluateCall denies suspended caller before policy evaluation", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-call-caller-susp")
		resolver := &fullAccessResolver{
			suspensions: map[string]*types.SuspendedNode{
				"caller-a": {NodeID: "caller-a"},
			},
		}
		eval := NewAccessEvaluator(nil, nil, resolver, didResolver, false)
		out := eval.EvaluateCall(ctx, CallAuthInput{
			CallerDID:     "did:key:caller",
			TargetAgent:   targetAgent,
			TargetAgentID: "target-a",
		})
		require.False(t, out.Allowed)
		require.Equal(t, "agent_suspended", out.ErrorCode)
		require.Equal(t, "caller-a", out.NodeID)

		ev := readAccessEvent(t, ch)
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, "caller-a", ev.CallerNodeID)
	})

	t.Run("PublishHoldTerminalDenial emits deny event with resolved identities", func(t *testing.T) {
		ch := subscribeAccessEvents(t, "acc-hold-terminal")
		eval := NewAccessEvaluator(nil, nil, nil, didResolver, false)
		eval.PublishHoldTerminalDenial(ctx, CallAuthInput{
			CallerDID:     "did:key:caller",
			TargetAgentID: "target-a",
			FunctionName:  "pay",
			ExecutionID:   "exec-term",
			WorkflowID:    "wf-term",
		}, "agent_approval_rejected")

		ev := readAccessEvent(t, ch)
		require.Equal(t, "deny", ev.Decision)
		require.Equal(t, "agent_approval_rejected", ev.Reason)
		require.Equal(t, "caller-a", ev.CallerNodeID)
		require.Equal(t, "did:web:test.local:agents:target-a", ev.TargetDID)
		require.Equal(t, "exec-term", ev.ExecutionID)
		require.Equal(t, "wf-term", ev.WorkflowID)
	})
}
