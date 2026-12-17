package middleware

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
)

// agentVersionLister is an optional extension implemented by storage backends to
// resolve versioned-only targets when GetAgent (version=”) returns not found.
type agentVersionLister interface {
	ListAgentVersions(ctx context.Context, agentID string) ([]*types.AgentNode, error)
}

// AgentResolverInterface provides methods for resolving agent information.
type AgentResolverInterface interface {
	GetAgent(ctx context.Context, agentID string) (*types.AgentNode, error)
}

// DIDResolverInterface provides methods for resolving agent DIDs.
type DIDResolverInterface interface {
	GenerateDIDWeb(agentID string) string
	// ResolveAgentIDByDID looks up the agent ID associated with a DID.
	// Returns empty string if the DID cannot be resolved.
	ResolveAgentIDByDID(ctx context.Context, did string) string
}

// AccessPolicyServiceInterface defines the methods required for tag-based policy evaluation.
type AccessPolicyServiceInterface interface {
	EvaluateAccess(callerTags, targetTags []string, functionName string, inputParams map[string]any) *types.PolicyEvaluationResult
}

// TagVCVerifierInterface defines the methods required for verifying Agent Tag VCs.
type TagVCVerifierInterface interface {
	VerifyAgentTagVC(ctx context.Context, agentID string) (*types.AgentTagVCDocument, error)
}

// PermissionConfig holds configuration for permission checking.
type PermissionConfig struct {
	// Enabled determines if permission checking is active
	Enabled bool
	// DefaultDeny returns 403 instead of allowing fall-through when no
	// access policy matches. Default false preserves backward compat.
	DefaultDeny bool
	// HoldPendingApproval defers tag-policy evaluation and allows calls targeting
	// pending_approval agents to proceed into the handler's hold queue instead of
	// immediately returning HTTP 503. Can be overridden per request with
	// X-AgentField-Pending-Approval: reject.
	HoldPendingApproval bool
}

// PendingApprovalHeader allows callers to opt out of waiting on a per-request basis.
const PendingApprovalHeader = "X-AgentField-Pending-Approval"

// PermissionCheckResult contains the result of a permission check.
type PermissionCheckResult struct {
	Allowed            bool
	RequiresPermission bool
	Error              error
}

const (
	// PermissionCheckResultKey is the context key for storing permission check results.
	PermissionCheckResultKey ContextKey = "permission_check_result"
	// TargetAgentKey is the context key for storing the resolved target agent.
	TargetAgentKey ContextKey = "target_agent"
	// TargetDIDKey is the context key for storing the target agent's DID.
	TargetDIDKey ContextKey = "target_did"
	// TargetPendingApprovalKey is set to true when the target agent is pending_approval
	// and permission evaluation has been deferred to the approval hold manager.
	TargetPendingApprovalKey ContextKey = "target_pending_approval"
	// DeferredAccessEvaluatorKey stores the AccessEvaluator configured for the
	// middleware when TargetPendingApprovalKey is set so downstream handlers can
	// enforce the exact same policy if the target leaves pending_approval before
	// admission or if a replay hit bypasses holding.
	DeferredAccessEvaluatorKey ContextKey = "deferred_access_evaluator"
)

// PermissionCheckMiddleware creates a middleware that checks permissions before allowing
// requests to protected agents.
//
// This middleware should be applied AFTER DIDAuthMiddleware so that the verified
// caller DID is available in the context.
//
// The middleware:
//  1. Extracts the verified caller DID from context (set by DIDAuthMiddleware)
//  2. Resolves the target agent from the request path
//  3. Evaluates access policies based on caller/target tags
//  4. If a policy denies access, returns 403 Forbidden
//  5. If no policy matches and DefaultDeny is false, allows the request
//     (backward compat for untagged agents). When DefaultDeny is true,
//     returns HTTP 403 with an opaque error. The unmatched
//     (caller_tags, target_tags, function) tuple is logged at DEBUG in
//     both modes; it is not included in the response body to avoid
//     leaking tag taxonomy to denied callers.
func PermissionCheckMiddleware(
	policyService AccessPolicyServiceInterface,
	tagVCVerifier TagVCVerifierInterface,
	agentResolver AgentResolverInterface,
	didResolver DIDResolverInterface,
	config PermissionConfig,
) gin.HandlerFunc {
	return func(c *gin.Context) {
		// Skip if permission checking is disabled
		if !config.Enabled {
			c.Next()
			return
		}

		// Extract target from path parameter (e.g., "/execute/:target").
		// Legacy /reasoners/:reasoner_id and /skills/:skill_id keep their pre-existing
		// behavior here so enabling hold mode does not alter policy outside the hold path.
		target := c.Param("target")
		if target == "" {
			// No target specified - let the handler deal with it
			c.Next()
			return
		}

		// Parse target (format: "agent_id.reasoner_name")
		agentID, functionName, err := parseTargetParam(target)
		if err != nil {
			c.Next()
			return
		}

		ctx := c.Request.Context()

		executionID := strings.TrimSpace(c.GetHeader("X-Execution-ID"))
		workflowID := strings.TrimSpace(c.GetHeader("X-Workflow-ID"))
		if workflowID == "" {
			workflowID = strings.TrimSpace(c.GetHeader("X-Run-ID"))
		}

		// Extract verified caller DID and resolve caller agent identity from it.
		// Caller identity headers are client-controlled and must not influence authorization.
		callerDID := GetVerifiedCallerDID(c)
		if callerDID == "" && (c.GetHeader("X-Caller-Agent-ID") != "" || c.GetHeader("X-Agent-Node-ID") != "") {
			logger.Logger.Warn().
				Bool("x_caller_agent_id_present", c.GetHeader("X-Caller-Agent-ID") != "").
				Bool("x_agent_node_id_present", c.GetHeader("X-Agent-Node-ID") != "").
				Msg("Permission middleware: caller identity headers ignored without a verified DID, treating caller as anonymous")
		}

		evaluator := services.NewAccessEvaluator(policyService, tagVCVerifier, agentResolver, didResolver, config.DefaultDeny)
		baseInput := services.CallAuthInput{
			CallerDID:         callerDID,
			ParentExecutionID: strings.TrimSpace(c.GetHeader("X-Parent-Execution-ID")),
			TargetAgentID:     agentID,
			FunctionName:      functionName,
			ExecutionID:       executionID,
			WorkflowID:        workflowID,
		}
		callerAgentID, targetDID := evaluator.ResolveIdentities(ctx, baseInput)
		baseInput.CallerNodeID = callerAgentID
		baseInput.TargetDID = targetDID

		emitDecision := func(decision string, policyID int64, policyName, reason string, failedConstraint *types.FailedConstraint) {
			events.PublishAccessDecision(events.AccessEvent{
				Decision:         decision,
				PolicyID:         policyID,
				PolicyName:       policyName,
				Reason:           reason,
				CallerNodeID:     callerAgentID,
				CallerDID:        callerDID,
				TargetNodeID:     agentID,
				TargetDID:        targetDID,
				Function:         functionName,
				FailedConstraint: failedConstraint,
				ExecutionID:      executionID,
				WorkflowID:       workflowID,
			})
		}

		// Resolve the target agent (with versioned-only fallback when supported by resolver).
		agent, err := agentResolver.GetAgent(ctx, agentID)
		if err != nil {
			if vl, ok := agentResolver.(agentVersionLister); ok {
				if versions, listErr := vl.ListAgentVersions(ctx, agentID); listErr == nil && len(versions) > 0 {
					agent = selectVersionedAgentForPermission(versions)
					err = nil
				}
			}
		}
		if err != nil {
			emitDecision("deny", 0, "", "target_resolution_failed", nil)
			// Fail closed if target resolution fails to avoid bypass on transient backend errors.
			c.AbortWithStatusJSON(http.StatusForbidden, gin.H{
				"error":           "target_resolution_failed",
				"message":         "Unable to resolve target agent for permission enforcement",
				"target_agent_id": agentID,
			})
			return
		}
		if agent == nil {
			// Agent not found - let the handler deal with the error
			c.Next()
			return
		}

		// Store the resolved agent in context for downstream use
		c.Set(string(TargetAgentKey), agent)
		baseInput.TargetAgent = agent

		// Block calls to suspended target agents before caller/pending_approval/policy checks.
		if agent.Suspension != nil {
			emitDecision("deny", 0, "", "agent_suspended", nil)
			c.AbortWithStatusJSON(http.StatusForbidden, gin.H{
				"error":   "agent_suspended",
				"node_id": agentID,
				"message": "agent is suspended",
			})
			return
		}

		// Handle agents in pending_approval status:
		// - In reject mode (or X-AgentField-Pending-Approval: reject), preserve the exact
		//   pre-existing ordering: return 503 agent_pending_approval before caller-suspension
		//   checks.
		// - In wait mode, enforce caller/parent suspension before deferring to the hold
		//   queue so suspended callers fail fast with 403.
		if agent.LifecycleStatus == types.AgentStatusPendingApproval {
			headerReject := strings.EqualFold(strings.TrimSpace(c.GetHeader(PendingApprovalHeader)), "reject")
			if !config.HoldPendingApproval || headerReject {
				emitDecision("deny", 0, "", "agent_pending_approval", nil)
				c.AbortWithStatusJSON(http.StatusServiceUnavailable, gin.H{
					"error":           "agent_pending_approval",
					"message":         "Target agent is awaiting tag approval and cannot receive calls",
					"target_agent_id": agentID,
				})
				return
			}
			if denied := evaluator.CheckCallerSuspension(ctx, baseInput); denied != nil {
				body := gin.H{
					"error":   denied.ErrorCode,
					"message": denied.Message,
				}
				if denied.NodeID != "" {
					body["node_id"] = denied.NodeID
				}
				c.AbortWithStatusJSON(denied.HTTPStatus, body)
				return
			}
			c.Set(string(TargetPendingApprovalKey), true)
			c.Set(string(DeferredAccessEvaluatorKey), evaluator)
			c.Set(string(TargetDIDKey), targetDID)
			c.Next()
			return
		}

		// Store target DID in context
		c.Set(string(TargetDIDKey), targetDID)

		// Block calls from a known suspended caller (verified DID or parent execution context).
		if denied := evaluator.CheckCallerSuspension(ctx, baseInput); denied != nil {
			body := gin.H{
				"error":   denied.ErrorCode,
				"message": denied.Message,
			}
			if denied.NodeID != "" {
				body["node_id"] = denied.NodeID
			}
			c.AbortWithStatusJSON(denied.HTTPStatus, body)
			return
		}

		// Peek input params from request body without consuming it.
		var inputParams map[string]any
		if policyService != nil && c.Request.Body != nil {
			body, readErr := io.ReadAll(c.Request.Body)
			if readErr == nil && len(body) > 0 {
				c.Request.Body = io.NopCloser(bytes.NewBuffer(body))
				json.Unmarshal(body, &inputParams) //nolint:errcheck
			} else if readErr == nil {
				c.Request.Body = io.NopCloser(bytes.NewBuffer(body))
			}
		}
		if nested, ok := inputParams["input"].(map[string]any); ok {
			inputParams = nested
		}
		baseInput.InputParams = inputParams

		outcome := evaluator.EvaluatePolicy(ctx, baseInput)
		c.Set(string(PermissionCheckResultKey), &PermissionCheckResult{
			Allowed:            outcome.Allowed,
			RequiresPermission: outcome.RequiresPermission,
		})
		if !outcome.Allowed {
			c.AbortWithStatusJSON(outcome.HTTPStatus, gin.H{
				"error":   outcome.ErrorCode,
				"message": outcome.Message,
			})
			return
		}
		c.Next()
	}
}

// IsTargetPendingApproval reports whether the permission middleware deferred
// evaluation because the target agent is awaiting tag approval.
func IsTargetPendingApproval(c *gin.Context) bool {
	if v, exists := c.Get(string(TargetPendingApprovalKey)); exists {
		if b, ok := v.(bool); ok {
			return b
		}
	}
	return false
}

// GetDeferredAccessEvaluator returns the AccessEvaluator attached by the permission
// middleware when it deferred evaluation for a pending_approval target.
func GetDeferredAccessEvaluator(c *gin.Context) *services.AccessEvaluator {
	if v, exists := c.Get(string(DeferredAccessEvaluatorKey)); exists {
		if eval, ok := v.(*services.AccessEvaluator); ok {
			return eval
		}
	}
	return nil
}

func selectVersionedAgentForPermission(versions []*types.AgentNode) *types.AgentNode {
	for _, v := range versions {
		if v != nil && v.Suspension != nil {
			return v
		}
	}
	for _, v := range versions {
		if v != nil && v.HealthStatus == types.HealthStatusActive && v.LifecycleStatus == types.AgentStatusReady {
			return v
		}
	}
	for _, v := range versions {
		if v != nil && v.LifecycleStatus != types.AgentStatusOffline && v.LifecycleStatus != types.AgentStatusPendingApproval {
			return v
		}
	}
	for _, v := range versions {
		if v != nil && v.LifecycleStatus == types.AgentStatusPendingApproval {
			return v
		}
	}
	return versions[0]
}

// GetPermissionCheckResult extracts the permission check result from the gin context.
func GetPermissionCheckResult(c *gin.Context) *PermissionCheckResult {
	if result, exists := c.Get(string(PermissionCheckResultKey)); exists {
		if r, ok := result.(*PermissionCheckResult); ok {
			return r
		}
	}
	return nil
}

// GetTargetAgent extracts the resolved target agent from the gin context.
func GetTargetAgent(c *gin.Context) *types.AgentNode {
	if agent, exists := c.Get(string(TargetAgentKey)); exists {
		if a, ok := agent.(*types.AgentNode); ok {
			return a
		}
	}
	return nil
}

// GetTargetDID extracts the target DID from the gin context.
func GetTargetDID(c *gin.Context) string {
	if did, exists := c.Get(string(TargetDIDKey)); exists {
		if d, ok := did.(string); ok {
			return d
		}
	}
	return ""
}

// parseTargetParam parses a target parameter in the format "agent_id.reasoner_name".
func parseTargetParam(target string) (agentID, reasonerName string, err error) {
	for i := 0; i < len(target); i++ {
		if target[i] == '.' {
			return target[:i], target[i+1:], nil
		}
	}
	return target, "", nil
}

func checkAgentSuspended(ctx context.Context, resolver AgentResolverInterface, nodeID string, agent *types.AgentNode) (bool, error) {
	return services.CheckAccessAgentSuspended(ctx, resolver, nodeID, agent)
}

func resolveParentExecutionNodeID(ctx context.Context, resolver AgentResolverInterface, parentExecID string) (string, error) {
	return services.ResolveAccessParentExecutionNodeID(ctx, resolver, parentExecID)
}
