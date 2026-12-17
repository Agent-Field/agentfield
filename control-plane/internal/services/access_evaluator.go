package services

import (
	"context"
	"net/http"
	"strings"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// AccessPolicyEvaluator evaluates tag-based access policies.
type AccessPolicyEvaluator interface {
	EvaluateAccess(callerTags, targetTags []string, functionName string, inputParams map[string]any) *types.PolicyEvaluationResult
}

// AccessTagVCVerifier verifies Agent Tag VCs for caller tag resolution.
type AccessTagVCVerifier interface {
	VerifyAgentTagVC(ctx context.Context, agentID string) (*types.AgentTagVCDocument, error)
}

// AccessAgentResolver resolves agent nodes for authorization checks.
type AccessAgentResolver interface {
	GetAgent(ctx context.Context, agentID string) (*types.AgentNode, error)
}

// AccessDIDResolver resolves DIDs to/from agent IDs.
type AccessDIDResolver interface {
	GenerateDIDWeb(agentID string) string
	ResolveAgentIDByDID(ctx context.Context, did string) string
}

type accessNodeSuspensionLookup interface {
	GetNodeSuspension(ctx context.Context, nodeID string) (*types.SuspendedNode, error)
}

type accessExecutionLookup interface {
	GetExecutionRecord(ctx context.Context, executionID string) (*types.Execution, error)
	GetWorkflowExecution(ctx context.Context, executionID string) (*types.WorkflowExecution, error)
}

// CallAuthInput carries all context needed to evaluate a cross-agent or API call.
type CallAuthInput struct {
	CallerDID         string
	CallerNodeID      string
	ParentExecutionID string
	TargetAgent       *types.AgentNode
	TargetAgentID     string
	TargetDID         string
	FunctionName      string
	InputParams       map[string]any
	ExecutionID       string
	WorkflowID        string
}

// CallAuthOutcome is the result of evaluating authorization for a call.
type CallAuthOutcome struct {
	Allowed            bool
	RequiresPermission bool
	HTTPStatus         int
	ErrorCode          string
	Message            string
	NodeID             string
	PolicyID           int64
	PolicyName         string
	Reason             string
	FailedConstraint   *types.FailedConstraint
	CallerNodeID       string
	TargetDID          string
}

// AccessEvaluator encapsulates tag-based policy evaluation, suspension checks,
// and single-emission access decision auditing so HTTP middleware and the
// approval hold manager share one authoritative implementation.
type AccessEvaluator struct {
	PolicyService AccessPolicyEvaluator
	TagVCVerifier AccessTagVCVerifier
	AgentResolver AccessAgentResolver
	DIDResolver   AccessDIDResolver
	DefaultDeny   bool
}

// NewAccessEvaluator constructs a shared AccessEvaluator.
func NewAccessEvaluator(
	policyService AccessPolicyEvaluator,
	tagVCVerifier AccessTagVCVerifier,
	agentResolver AccessAgentResolver,
	didResolver AccessDIDResolver,
	defaultDeny bool,
) *AccessEvaluator {
	return &AccessEvaluator{
		PolicyService: policyService,
		TagVCVerifier: tagVCVerifier,
		AgentResolver: agentResolver,
		DIDResolver:   didResolver,
		DefaultDeny:   defaultDeny,
	}
}

// ResolveIdentities resolves caller node ID (from verified CallerDID) and target DID.
func (e *AccessEvaluator) ResolveIdentities(ctx context.Context, input CallAuthInput) (callerNodeID, targetDID string) {
	callerNodeID = strings.TrimSpace(input.CallerNodeID)
	if callerNodeID == "" && input.CallerDID != "" && e.DIDResolver != nil {
		callerNodeID = e.DIDResolver.ResolveAgentIDByDID(ctx, input.CallerDID)
		if callerNodeID == "" {
			logger.Logger.Warn().
				Str("caller_did", input.CallerDID).
				Msg("Access evaluator: verified caller DID did not resolve to an agent ID, treating caller as anonymous")
		}
	}
	targetDID = strings.TrimSpace(input.TargetDID)
	if targetDID == "" && input.TargetAgentID != "" && e.DIDResolver != nil {
		targetDID = e.DIDResolver.GenerateDIDWeb(input.TargetAgentID)
	}
	return callerNodeID, targetDID
}

// CheckCallerSuspension checks whether the verified caller or parent execution's
// node is suspended. Returns a non-nil denial outcome (having already published
// one deny AccessEvent) if blocked, or nil if clear.
func (e *AccessEvaluator) CheckCallerSuspension(ctx context.Context, input CallAuthInput) *CallAuthOutcome {
	callerNodeID, targetDID := e.ResolveIdentities(ctx, input)
	emitAs := func(callerNode, callerNodeDID, reason string) {
		events.PublishAccessDecision(events.AccessEvent{
			Decision:     "deny",
			Reason:       reason,
			CallerNodeID: callerNode,
			CallerDID:    callerNodeDID,
			TargetNodeID: input.TargetAgentID,
			TargetDID:    targetDID,
			Function:     input.FunctionName,
			ExecutionID:  input.ExecutionID,
			WorkflowID:   input.WorkflowID,
		})
	}

	if callerNodeID != "" {
		suspended, suspErr := CheckAccessAgentSuspended(ctx, e.AgentResolver, callerNodeID, nil)
		if suspErr != nil {
			emitAs(callerNodeID, input.CallerDID, "suspension_check_failed")
			return &CallAuthOutcome{
				Allowed:      false,
				HTTPStatus:   http.StatusServiceUnavailable,
				ErrorCode:    "suspension_check_failed",
				Message:      "unable to verify suspension state",
				Reason:       "suspension_check_failed",
				CallerNodeID: callerNodeID,
				TargetDID:    targetDID,
			}
		}
		if suspended {
			emitAs(callerNodeID, input.CallerDID, "agent_suspended")
			return &CallAuthOutcome{
				Allowed:      false,
				HTTPStatus:   http.StatusForbidden,
				ErrorCode:    "agent_suspended",
				Message:      "agent is suspended",
				NodeID:       callerNodeID,
				Reason:       "agent_suspended",
				CallerNodeID: callerNodeID,
				TargetDID:    targetDID,
			}
		}
	}

	if parentExecID := strings.TrimSpace(input.ParentExecutionID); parentExecID != "" {
		parentNodeID, parentErr := ResolveAccessParentExecutionNodeID(ctx, e.AgentResolver, parentExecID)
		if parentErr != nil {
			emitAs(callerNodeID, input.CallerDID, "suspension_check_failed")
			return &CallAuthOutcome{
				Allowed:      false,
				HTTPStatus:   http.StatusServiceUnavailable,
				ErrorCode:    "suspension_check_failed",
				Message:      "unable to verify suspension state",
				Reason:       "suspension_check_failed",
				CallerNodeID: callerNodeID,
				TargetDID:    targetDID,
			}
		}
		if parentNodeID != "" && parentNodeID != callerNodeID {
			emitParent := func(reason string) {
				if callerNodeID == "" && input.CallerDID == "" {
					emitAs(parentNodeID, "", reason)
					return
				}
				emitAs(callerNodeID, input.CallerDID, reason)
			}
			suspended, suspErr := CheckAccessAgentSuspended(ctx, e.AgentResolver, parentNodeID, nil)
			if suspErr != nil {
				emitParent("suspension_check_failed")
				return &CallAuthOutcome{
					Allowed:      false,
					HTTPStatus:   http.StatusServiceUnavailable,
					ErrorCode:    "suspension_check_failed",
					Message:      "unable to verify suspension state",
					Reason:       "suspension_check_failed",
					CallerNodeID: callerNodeID,
					TargetDID:    targetDID,
				}
			}
			if suspended {
				emitParent("agent_suspended")
				return &CallAuthOutcome{
					Allowed:      false,
					HTTPStatus:   http.StatusForbidden,
					ErrorCode:    "agent_suspended",
					Message:      "agent is suspended",
					NodeID:       parentNodeID,
					Reason:       "agent_suspended",
					CallerNodeID: callerNodeID,
					TargetDID:    targetDID,
				}
			}
		}
	}

	return nil
}

// EvaluatePolicy evaluates tag-based access policies for a call whose target
// and caller suspension checks have already passed. Emits exactly one AccessEvent.
func (e *AccessEvaluator) EvaluatePolicy(ctx context.Context, input CallAuthInput) CallAuthOutcome {
	callerNodeID, targetDID := e.ResolveIdentities(ctx, input)
	emit := func(decision string, policyID int64, policyName, reason string, failedConstraint *types.FailedConstraint) {
		events.PublishAccessDecision(events.AccessEvent{
			Decision:         decision,
			PolicyID:         policyID,
			PolicyName:       policyName,
			Reason:           reason,
			CallerNodeID:     callerNodeID,
			CallerDID:        input.CallerDID,
			TargetNodeID:     input.TargetAgentID,
			TargetDID:        targetDID,
			Function:         input.FunctionName,
			FailedConstraint: failedConstraint,
			ExecutionID:      input.ExecutionID,
			WorkflowID:       input.WorkflowID,
		})
	}

	targetTags := CanonicalAgentTags(input.TargetAgent)

	if e.PolicyService != nil {
		var callerTags []string
		if callerNodeID != "" {
			vcChecked := false
			if e.TagVCVerifier != nil {
				tagVC, vcErr := e.TagVCVerifier.VerifyAgentTagVC(ctx, callerNodeID)
				if vcErr == nil && tagVC != nil {
					callerTags = tagVC.CredentialSubject.Permissions.Tags
					vcChecked = true
				} else if vcErr != nil {
					// VC exists but verification failed (revoked, expired, invalid signature).
					// Fail closed: use empty tags so policies requiring caller tags won't match.
					logger.Logger.Warn().Err(vcErr).Str("caller_agent_id", callerNodeID).Msg("Caller tag VC verification failed, using empty tags (fail-closed)")
					vcChecked = true
				}
			}
			// Fall back to registration tags only when no VC was found at all.
			if !vcChecked && len(callerTags) == 0 && e.AgentResolver != nil {
				if callerAgent, agentErr := e.AgentResolver.GetAgent(ctx, callerNodeID); agentErr == nil && callerAgent != nil {
					callerTags = CanonicalAgentTags(callerAgent)
				}
			}
		}

		logger.Logger.Debug().
			Str("target_agent_id", input.TargetAgentID).
			Str("function", input.FunctionName).
			Str("caller_did", input.CallerDID).
			Str("caller_agent_id", callerNodeID).
			Strs("caller_tags", callerTags).
			Strs("target_tags", targetTags).
			Msg("Access evaluator: evaluating policy")

		policyResult := e.PolicyService.EvaluateAccess(callerTags, targetTags, input.FunctionName, input.InputParams)
		if policyResult.Matched {
			if !policyResult.Allowed {
				emit("deny", policyResult.PolicyID, policyResult.PolicyName, policyResult.Reason, policyResult.FailedConstraint)
				return CallAuthOutcome{
					Allowed:            false,
					RequiresPermission: true,
					HTTPStatus:         http.StatusForbidden,
					ErrorCode:          "access_denied",
					Message:            "Access denied by policy",
					PolicyID:           policyResult.PolicyID,
					PolicyName:         policyResult.PolicyName,
					Reason:             policyResult.Reason,
					FailedConstraint:   policyResult.FailedConstraint,
					CallerNodeID:       callerNodeID,
					TargetDID:          targetDID,
				}
			}

			emit("allow", policyResult.PolicyID, policyResult.PolicyName, policyResult.Reason, nil)
			return CallAuthOutcome{
				Allowed:            true,
				RequiresPermission: true,
				HTTPStatus:         http.StatusOK,
				PolicyID:           policyResult.PolicyID,
				PolicyName:         policyResult.PolicyName,
				Reason:             policyResult.Reason,
				CallerNodeID:       callerNodeID,
				TargetDID:          targetDID,
			}
		}

		logger.Logger.Debug().
			Str("target_agent_id", input.TargetAgentID).
			Str("function", input.FunctionName).
			Strs("caller_tags", callerTags).
			Strs("target_tags", targetTags).
			Msg("Access evaluator: no policy matched")

		if e.DefaultDeny {
			emit("deny", 0, "", "no_policy_matched", nil)
			return CallAuthOutcome{
				Allowed:      false,
				HTTPStatus:   http.StatusForbidden,
				ErrorCode:    "no_policy_matched",
				Message:      "no access policy matches this request; see server logs for the unmatched tuple",
				Reason:       "no_policy_matched",
				CallerNodeID: callerNodeID,
				TargetDID:    targetDID,
			}
		}
	}

	emit("allow", 0, "", "default_allow", nil)
	return CallAuthOutcome{
		Allowed:      true,
		HTTPStatus:   http.StatusOK,
		Reason:       "default_allow",
		CallerNodeID: callerNodeID,
		TargetDID:    targetDID,
	}
}

// EvaluateCall performs full post-approval authorization (target suspension,
// caller/parent suspension, and tag policy evaluation), emitting exactly one AccessEvent.
func (e *AccessEvaluator) EvaluateCall(ctx context.Context, input CallAuthInput) CallAuthOutcome {
	callerNodeID, targetDID := e.ResolveIdentities(ctx, input)
	input.CallerNodeID = callerNodeID
	input.TargetDID = targetDID

	if input.TargetAgent != nil && input.TargetAgent.Suspension != nil {
		events.PublishAccessDecision(events.AccessEvent{
			Decision:     "deny",
			Reason:       "agent_suspended",
			CallerNodeID: callerNodeID,
			CallerDID:    input.CallerDID,
			TargetNodeID: input.TargetAgentID,
			TargetDID:    targetDID,
			Function:     input.FunctionName,
			ExecutionID:  input.ExecutionID,
			WorkflowID:   input.WorkflowID,
		})
		return CallAuthOutcome{
			Allowed:      false,
			HTTPStatus:   http.StatusForbidden,
			ErrorCode:    "agent_suspended",
			Message:      "agent is suspended",
			NodeID:       input.TargetAgentID,
			Reason:       "agent_suspended",
			CallerNodeID: callerNodeID,
			TargetDID:    targetDID,
		}
	}

	if denied := e.CheckCallerSuspension(ctx, input); denied != nil {
		return *denied
	}

	return e.EvaluatePolicy(ctx, input)
}

// PublishHoldTerminalDenial emits exactly one deny AccessEvent when a held call
// terminates before policy evaluation (e.g., agent_approval_rejected,
// agent_approval_timeout, agent_removed, agent_suspended).
func (e *AccessEvaluator) PublishHoldTerminalDenial(ctx context.Context, input CallAuthInput, reason string) {
	callerNodeID, targetDID := e.ResolveIdentities(ctx, input)
	events.PublishAccessDecision(events.AccessEvent{
		Decision:     "deny",
		Reason:       reason,
		CallerNodeID: callerNodeID,
		CallerDID:    input.CallerDID,
		TargetNodeID: input.TargetAgentID,
		TargetDID:    targetDID,
		Function:     input.FunctionName,
		ExecutionID:  input.ExecutionID,
		WorkflowID:   input.WorkflowID,
	})
}

// CheckAccessAgentSuspended checks whether nodeID is suspended using the cached agent or resolver.
func CheckAccessAgentSuspended(ctx context.Context, resolver AccessAgentResolver, nodeID string, agent *types.AgentNode) (bool, error) {
	if nodeID == "" {
		return false, nil
	}
	if agent != nil {
		return agent.Suspension != nil, nil
	}
	if lookup, ok := resolver.(accessNodeSuspensionLookup); ok {
		susp, err := lookup.GetNodeSuspension(ctx, nodeID)
		if err != nil {
			return false, err
		}
		return susp != nil, nil
	}
	if resolver != nil {
		fetched, err := resolver.GetAgent(ctx, nodeID)
		if err != nil {
			return false, err
		}
		return fetched != nil && fetched.Suspension != nil, nil
	}
	return false, nil
}

// ResolveAccessParentExecutionNodeID resolves the node ID owning parentExecID.
func ResolveAccessParentExecutionNodeID(ctx context.Context, resolver AccessAgentResolver, parentExecID string) (string, error) {
	lookup, ok := resolver.(accessExecutionLookup)
	if !ok || parentExecID == "" {
		return "", nil
	}
	exec, err := lookup.GetExecutionRecord(ctx, parentExecID)
	if err != nil {
		return "", err
	}
	if exec != nil {
		if id := strings.TrimSpace(exec.AgentNodeID); id != "" {
			return id, nil
		}
		if id := strings.TrimSpace(exec.NodeID); id != "" {
			return id, nil
		}
	}
	wfExec, err := lookup.GetWorkflowExecution(ctx, parentExecID)
	if err != nil {
		return "", err
	}
	if wfExec != nil {
		if id := strings.TrimSpace(wfExec.AgentNodeID); id != "" {
			return id, nil
		}
	}
	return "", nil
}
