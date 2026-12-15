package admin

import (
	"errors"
	"net/http"
	"strconv"

	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
)

// maxPolicyEvaluateCases bounds how many cases one dry-run request may carry.
const maxPolicyEvaluateCases = 1000

// maxPolicyEvaluateDrafts bounds how many draft policies one dry-run request
// may carry.
const maxPolicyEvaluateDrafts = 200

// maxPolicyEvaluateRequestBytes bounds the dry-run request body (5 MiB).
const maxPolicyEvaluateRequestBytes = 5 << 20

// AccessPolicyHandlers handles admin access policy HTTP requests.
type AccessPolicyHandlers struct {
	policyService *services.AccessPolicyService
	// defaultDeny mirrors the permission middleware setting so the dry-run
	// endpoint can report the final decision for cases no policy matches.
	defaultDeny bool
}

// NewAccessPolicyHandlers creates a new access policy admin handlers instance.
// defaultDeny is the value the permission middleware enforces for unmatched
// calls (features.did.authorization.default_deny).
func NewAccessPolicyHandlers(policyService *services.AccessPolicyService, defaultDeny bool) *AccessPolicyHandlers {
	return &AccessPolicyHandlers{
		policyService: policyService,
		defaultDeny:   defaultDeny,
	}
}

// ListPolicies returns all access policies.
// GET /api/v1/admin/policies
func (h *AccessPolicyHandlers) ListPolicies(c *gin.Context) {
	policies, err := h.policyService.ListPolicies(c.Request.Context())
	if err != nil {
		logger.Logger.Error().Err(err).Msg("Failed to list access policies")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "list_failed",
			"message": "Failed to list access policies",
		})
		return
	}

	c.JSON(http.StatusOK, types.AccessPolicyListResponse{
		Policies: policies,
		Total:    len(policies),
	})
}

// CreatePolicy creates a new access policy.
// POST /api/v1/admin/policies
func (h *AccessPolicyHandlers) CreatePolicy(c *gin.Context) {
	var req types.AccessPolicyRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_request",
			"message": "Invalid JSON: " + err.Error(),
		})
		return
	}

	if req.Action != "allow" && req.Action != "deny" {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_action",
			"message": "Action must be 'allow' or 'deny'",
		})
		return
	}

	policy, err := h.policyService.AddPolicy(c.Request.Context(), &req)
	if err != nil {
		logger.Logger.Error().Err(err).Str("name", req.Name).Msg("Failed to create access policy")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "create_failed",
			"message": "Failed to create access policy: " + err.Error(),
		})
		return
	}

	c.JSON(http.StatusCreated, policy)
}

// GetPolicy returns a single access policy by ID.
// GET /api/v1/admin/policies/:id
func (h *AccessPolicyHandlers) GetPolicy(c *gin.Context) {
	id, err := strconv.ParseInt(c.Param("id"), 10, 64)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_id",
			"message": "Policy ID must be a number",
		})
		return
	}

	policy, err := h.policyService.GetPolicyByID(c.Request.Context(), id)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{
			"error":   "not_found",
			"message": "Access policy not found",
		})
		return
	}

	c.JSON(http.StatusOK, policy)
}

// UpdatePolicy updates an existing access policy.
// PUT /api/v1/admin/policies/:id
func (h *AccessPolicyHandlers) UpdatePolicy(c *gin.Context) {
	id, err := strconv.ParseInt(c.Param("id"), 10, 64)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_id",
			"message": "Policy ID must be a number",
		})
		return
	}

	var req types.AccessPolicyRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_request",
			"message": "Invalid JSON: " + err.Error(),
		})
		return
	}

	if req.Action != "allow" && req.Action != "deny" {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_action",
			"message": "Action must be 'allow' or 'deny'",
		})
		return
	}

	policy, err := h.policyService.UpdatePolicy(c.Request.Context(), id, &req)
	if err != nil {
		logger.Logger.Error().Err(err).Int64("id", id).Msg("Failed to update access policy")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "update_failed",
			"message": "Failed to update access policy: " + err.Error(),
		})
		return
	}

	c.JSON(http.StatusOK, policy)
}

// DeletePolicy deletes an access policy.
// DELETE /api/v1/admin/policies/:id
func (h *AccessPolicyHandlers) DeletePolicy(c *gin.Context) {
	id, err := strconv.ParseInt(c.Param("id"), 10, 64)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_id",
			"message": "Policy ID must be a number",
		})
		return
	}

	if err := h.policyService.RemovePolicy(c.Request.Context(), id); err != nil {
		logger.Logger.Error().Err(err).Int64("id", id).Msg("Failed to delete access policy")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "delete_failed",
			"message": "Failed to delete access policy: " + err.Error(),
		})
		return
	}

	c.JSON(http.StatusOK, gin.H{
		"success": true,
		"message": "Access policy deleted",
	})
}

// EvaluatePolicies dry-runs access policies against a list of cases without
// making the calls. It uses the same evaluation as the live permission check.
// Without "policies" the stored set is used; a present (even empty) "policies"
// list is evaluated instead of the stored set, with drafts ordered by
// priority descending and, on equal priority, the first listed wins (the
// same first-created-wins rule stored policies follow).
// POST /api/v1/admin/policies/evaluate
func (h *AccessPolicyHandlers) EvaluatePolicies(c *gin.Context) {
	c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, maxPolicyEvaluateRequestBytes)
	var req types.PolicyEvaluateRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			c.JSON(http.StatusRequestEntityTooLarge, gin.H{"error": "request body too large"})
			return
		}
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_request",
			"message": "Invalid JSON: " + err.Error(),
		})
		return
	}

	if len(req.Cases) == 0 || len(req.Cases) > maxPolicyEvaluateCases {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_cases",
			"message": "cases must contain between 1 and 1000 items",
		})
		return
	}

	if len(req.Policies) > maxPolicyEvaluateDrafts {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "invalid_policies",
			"message": "policies must contain at most 200 items",
		})
		return
	}

	var policies []*types.AccessPolicy
	if req.Policies == nil {
		policies = h.policyService.CurrentPolicies()
	} else {
		var err error
		policies, err = services.PoliciesFromDrafts(req.Policies)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{
				"error":   "invalid_policies",
				"message": "Invalid draft policies: " + err.Error(),
			})
			return
		}
	}

	results := make([]types.PolicyEvaluateCaseResult, 0, len(req.Cases))
	for _, tc := range req.Cases {
		res := services.EvaluatePolicies(policies, tc.CallerTags, tc.TargetTags, tc.Function, tc.Input)
		results = append(results, toPolicyEvaluateCaseResult(res, h.defaultDeny))
	}

	c.JSON(http.StatusOK, types.PolicyEvaluateResponse{
		DefaultDeny: h.defaultDeny,
		Results:     results,
	})
}

// toPolicyEvaluateCaseResult turns an evaluation result into the final
// decision: a matched policy decides; an unmatched case is denied only when
// default_deny is on.
func toPolicyEvaluateCaseResult(res *types.PolicyEvaluationResult, defaultDeny bool) types.PolicyEvaluateCaseResult {
	decision := "allow"
	if res.Matched {
		if !res.Allowed {
			decision = "deny"
		}
	} else if defaultDeny {
		decision = "deny"
	}
	return types.PolicyEvaluateCaseResult{
		Allowed:    res.Allowed,
		Matched:    res.Matched,
		PolicyID:   res.PolicyID,
		PolicyName: res.PolicyName,
		Reason:     res.Reason,
		Decision:   decision,
	}
}

// RegisterRoutes registers the access policy admin routes.
func (h *AccessPolicyHandlers) RegisterRoutes(router gin.IRouter) {
	adminGroup := router.Group("/admin")
	{
		policiesGroup := adminGroup.Group("/policies")
		{
			policiesGroup.GET("", h.ListPolicies)
			policiesGroup.POST("", h.CreatePolicy)
			policiesGroup.POST("/evaluate", h.EvaluatePolicies)
			policiesGroup.GET("/:id", h.GetPolicy)
			policiesGroup.PUT("/:id", h.UpdatePolicy)
			policiesGroup.DELETE("/:id", h.DeletePolicy)
		}
	}
}
