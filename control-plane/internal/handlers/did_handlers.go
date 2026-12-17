package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"
	"unicode"

	"github.com/gin-gonic/gin"

	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/server/middleware"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// normalizeDIDWeb re-encodes port separators that Gin URL-decoded in did:web identifiers.
// Gin decodes %3A → : in path params, but the database stores the canonical form with %3A.
// e.g. did:web:localhost:8080:agents:foo → did:web:localhost%3A8080:agents:foo
func normalizeDIDWeb(did string) string {
	if !strings.HasPrefix(did, "did:web:") {
		return did
	}
	parts := strings.Split(did, ":")
	// Canonical: ["did", "web", "domain%3Aport", "agents", "id"] → 5 parts
	// Decoded:   ["did", "web", "domain", "port", "agents", "id"] → 6+ parts
	if len(parts) >= 6 && isAllDigits(parts[3]) {
		parts[2] = parts[2] + "%3A" + parts[3]
		parts = append(parts[:3], parts[4:]...)
	}
	return strings.Join(parts, ":")
}

func isAllDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !unicode.IsDigit(r) {
			return false
		}
	}
	return true
}

// DIDService defines the DID operations required by handlers.
type DIDService interface {
	RegisterAgent(req *types.DIDRegistrationRequest) (*types.DIDRegistrationResponse, error)
	ResolveDID(did string) (*types.DIDIdentity, error)
	ListAllAgentDIDs() ([]string, error)
	RotateAgentX25519Key(did string) (newPubJWK string, newEpoch int, err error)
}

// VCService defines the VC operations required by handlers.
type VCService interface {
	VerifyVC(vcDocument json.RawMessage) (*types.VCVerificationResponse, error)
	GetWorkflowVCChain(workflowID string) (*types.WorkflowVCChainResponse, error)
	CreateWorkflowVC(workflowID, sessionID string, executionVCIDs []string) (*types.WorkflowVC, error)
	GenerateExecutionVC(ctx *types.ExecutionContext, inputData, outputData []byte, status string, errorMessage *string, durationMS int) (*types.ExecutionVC, error)
	QueryExecutionVCs(filters *types.VCFilters) ([]types.ExecutionVC, error)
	ListWorkflowVCs() ([]*types.WorkflowVC, error)
	GetExecutionVCByExecutionID(executionID string) (*types.ExecutionVC, error)
	ListAgentTagVCs() ([]*types.AgentTagVCRecord, error)
}

// DIDWebResolverService defines did:web resolution operations.
type DIDWebResolverService interface {
	ResolveDID(ctx context.Context, did string) (*types.DIDResolutionResult, error)
}

// ExecutionRecordReader looks up persisted executions for authoritative caller DID resolution.
type ExecutionRecordReader interface {
	GetExecutionRecord(ctx context.Context, executionID string) (*types.Execution, error)
}

// DIDHandlers handles DID-related HTTP requests.
type DIDHandlers struct {
	didService     DIDService
	vcService      VCService
	didWebService  DIDWebResolverService
	executionStore ExecutionRecordReader
}

// NewDIDHandlers creates a new DID handlers instance.
func NewDIDHandlers(didService DIDService, vcService VCService) *DIDHandlers {
	return &DIDHandlers{
		didService: didService,
		vcService:  vcService,
	}
}

// SetDIDWebService sets the did:web resolver for hybrid DID resolution.
func (h *DIDHandlers) SetDIDWebService(svc DIDWebResolverService) {
	h.didWebService = svc
}

// SetExecutionStore attaches execution storage so POST /api/v1/execution/vc
// resolves the authoritative caller DID recorded by the control plane.
func (h *DIDHandlers) SetExecutionStore(store ExecutionRecordReader) {
	h.executionStore = store
}

// RegisterAgent handles agent DID registration requests.
// POST /api/v1/did/register
func (h *DIDHandlers) RegisterAgent(c *gin.Context) {
	logger.Logger.Debug().Msg("🔍 DID registration endpoint called")

	var req types.DIDRegistrationRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid request body"})
		return
	}

	if req.AgentNodeID == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "agent_node_id is required"})
		return
	}

	response, err := h.didService.RegisterAgent(&req)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to register agent"})
		return
	}

	c.JSON(http.StatusOK, response)
}

// ResolveDID handles DID resolution requests.
// GET /api/v1/did/resolve/:did
func (h *DIDHandlers) ResolveDID(c *gin.Context) {
	did := normalizeDIDWeb(c.Param("did"))
	if did == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "DID parameter is required"})
		return
	}

	// Try did:web resolution first (database-stored documents)
	if h.didWebService != nil && strings.HasPrefix(did, "did:web:") {
		result, err := h.didWebService.ResolveDID(c.Request.Context(), did)
		if err == nil && result.DIDDocument != nil {
			c.JSON(http.StatusOK, gin.H{
				"did":            result.DIDDocument.ID,
				"did_document":   result.DIDDocument,
				"component_type": "agent_node",
			})
			return
		}
		if err == nil && result.DIDResolutionMetadata.Error == "deactivated" {
			c.JSON(http.StatusGone, gin.H{"error": "DID has been revoked"})
			return
		}
	}

	// Fall back to did:key resolution (in-memory registry)
	identity, err := h.didService.ResolveDID(did)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": "DID not found"})
		return
	}

	resp := gin.H{
		"did":             identity.DID,
		"public_key_jwk":  identity.PublicKeyJWK,
		"component_type":  identity.ComponentType,
		"function_name":   identity.FunctionName,
		"derivation_path": identity.DerivationPath,
	}

	// Expose the X25519 keyAgreement public key as a parsed JSON object so callers
	// can encrypt payloads to this DID (mirrors how did:key resolve responses are
	// consumed by the SDK crypto layer).
	if identity.X25519PublicKeyJWK != "" {
		var keyAgreementJWK map[string]interface{}
		if err := json.Unmarshal([]byte(identity.X25519PublicKeyJWK), &keyAgreementJWK); err == nil {
			resp["key_agreement"] = keyAgreementJWK
		} else {
			logger.Logger.Warn().Err(err).Str("did", identity.DID).Msg("Failed to parse X25519 keyAgreement JWK for resolve response")
		}
	}

	c.JSON(http.StatusOK, resp)
}

// RotateX25519Key rotates an agent's X25519 keyAgreement (encryption) key.
// POST /api/v1/did/key-agreement/rotate  body: {"did": "<did>"}
//
// On success it returns the NEW keyAgreement public key as a parsed JSON object
// (mirroring the `key_agreement` shape of the resolve response) plus the new
// rotation epoch. The private scalar is never returned.
func (h *DIDHandlers) RotateX25519Key(c *gin.Context) {
	var req struct {
		DID string `json:"did"`
	}
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid request body"})
		return
	}
	if req.DID == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "did is required"})
		return
	}

	newPubJWK, newEpoch, err := h.didService.RotateAgentX25519Key(req.DID)
	if err != nil {
		logger.Logger.Warn().Err(err).Str("did", req.DID).Msg("Failed to rotate X25519 keyAgreement key")
		c.JSON(http.StatusBadRequest, gin.H{"error": "Failed to rotate keyAgreement key", "details": err.Error()})
		return
	}

	resp := gin.H{
		"did":   req.DID,
		"epoch": newEpoch,
	}

	// Surface the new public key as a parsed JSON object, matching how the
	// resolve handler emits `key_agreement`.
	var keyAgreementJWK map[string]interface{}
	if err := json.Unmarshal([]byte(newPubJWK), &keyAgreementJWK); err == nil {
		resp["x25519_public_key_jwk"] = keyAgreementJWK
	} else {
		logger.Logger.Warn().Err(err).Str("did", req.DID).Msg("Failed to parse rotated X25519 keyAgreement JWK for response")
		resp["x25519_public_key_jwk"] = newPubJWK
	}

	c.JSON(http.StatusOK, resp)
}

// VerifyVC handles VC verification requests.
// POST /api/v1/did/verify
func (h *DIDHandlers) VerifyVC(c *gin.Context) {
	var req types.VCVerificationRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid request body"})
		return
	}

	response, err := h.vcService.VerifyVC(req.VCDocument)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to verify VC"})
		return
	}

	c.JSON(http.StatusOK, response)
}

// VerifyAuditBundle verifies exported provenance JSON (same logic as `af vc verify`).
// POST /api/v1/did/verify-audit
// Query: resolve_web=true, did_resolver=<url>, verbose=true
func (h *DIDHandlers) VerifyAuditBundle(c *gin.Context) {
	HandleVerifyAuditBundleWithTrust(c, h.didService, h.executionStore)
}

// VCChainVerifiableHeader is set to "false" on VC chain responses that cannot
// be fully verified because some referenced DIDs could not be resolved. The
// status code stays 200 so existing clients keep working.
const VCChainVerifiableHeader = "X-AgentField-VC-Chain-Verifiable"

// SetVCChainVerifiabilityHeader marks an unverifiable VC chain response.
func SetVCChainVerifiabilityHeader(c *gin.Context, chain *types.WorkflowVCChainResponse) {
	if chain == nil {
		return
	}
	if !chain.Verifiable || len(chain.UnresolvedDIDs) > 0 {
		c.Header(VCChainVerifiableHeader, "false")
	}
}

// GetWorkflowVCChain handles workflow VC chain requests.
// GET /api/v1/did/workflow/:workflow_id/vc-chain
func (h *DIDHandlers) GetWorkflowVCChain(c *gin.Context) {
	workflowID := c.Param("workflow_id")
	logger.Logger.Debug().Msgf("🔍 GetWorkflowVCChain endpoint called for workflow: %s", workflowID)

	if workflowID == "" {
		logger.Logger.Debug().Msg("🔍 Missing workflow_id parameter")
		c.JSON(http.StatusBadRequest, gin.H{
			"error": "workflow_id parameter is required",
		})
		return
	}

	logger.Logger.Debug().Msgf("🔍 Calling VCService.GetWorkflowVCChain for workflow: %s", workflowID)
	// Get workflow VC chain
	response, err := h.vcService.GetWorkflowVCChain(workflowID)
	if err != nil {
		logger.Logger.Debug().Err(err).Msg("🔍 VCService.GetWorkflowVCChain failed")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "Failed to get workflow VC chain",
			"details": err.Error(),
		})
		return
	}

	logger.Logger.Debug().Msg("🔍 Successfully retrieved workflow VC chain, returning response")
	SetVCChainVerifiabilityHeader(c, response)
	c.JSON(http.StatusOK, response)
}

// CreateWorkflowVC handles workflow VC creation requests.
// POST /api/v1/did/workflow/:workflow_id/vc
//
// The workflow VC is built and signed exclusively from the control-plane-stored
// execution VCs for workflow_id (reusing the same builder as the chain/export
// route). Request body fields (session_id, execution_vc_ids, status) are
// accepted for API compatibility and ignored for what gets signed. Returns 404
// without storing a row when the workflow has no stored execution VCs.
func (h *DIDHandlers) CreateWorkflowVC(c *gin.Context) {
	workflowID := c.Param("workflow_id")
	if workflowID == "" {
		c.JSON(http.StatusBadRequest, gin.H{
			"error": "workflow_id parameter is required",
		})
		return
	}

	var req struct {
		// Accepted for API compatibility; ignored when building the signed VC.
		SessionID      string   `json:"session_id"`
		ExecutionVCIDs []string `json:"execution_vc_ids"`
		Status         string   `json:"status"`
	}

	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "Invalid request body",
			"details": err.Error(),
		})
		return
	}

	// Create workflow VC from stored execution VCs only.
	workflowVC, err := h.vcService.CreateWorkflowVC(workflowID, req.SessionID, req.ExecutionVCIDs)
	if err != nil {
		if errors.Is(err, services.ErrWorkflowNotFound) {
			c.JSON(http.StatusNotFound, gin.H{
				"error":   "Workflow has no stored execution VCs",
				"details": err.Error(),
			})
			return
		}
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "Failed to create workflow VC",
			"details": err.Error(),
		})
		return
	}

	c.JSON(http.StatusOK, workflowVC)
}

// GetDIDStatus handles DID system status requests.
// GET /api/v1/did/status
func (h *DIDHandlers) GetDIDStatus(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"status":    "active",
		"message":   "DID system is operational",
		"timestamp": time.Now().UTC().Format(time.RFC3339),
	})
}

// CreateExecutionVC handles execution VC creation requests from Python SDK.
// POST /api/v1/execution/vc
func (h *DIDHandlers) CreateExecutionVC(c *gin.Context) {
	logger.Logger.Debug().Msg("🔍 DEBUG: CreateExecutionVC handler called")

	var req struct {
		ExecutionContext struct {
			ExecutionID  string `json:"execution_id"`
			WorkflowID   string `json:"workflow_id"`
			SessionID    string `json:"session_id"`
			CallerDID    string `json:"caller_did"`
			TargetDID    string `json:"target_did"`
			AgentNodeDID string `json:"agent_node_did"`
			Timestamp    string `json:"timestamp"`
			ParentVCID   string `json:"parent_vc_id,omitempty"`
		} `json:"execution_context"`
		InputData    []byte  `json:"input_data"`
		OutputData   []byte  `json:"output_data"`
		Status       string  `json:"status"`
		ErrorMessage *string `json:"error_message"`
		DurationMS   int     `json:"duration_ms"`
	}

	logger.Logger.Debug().Msg("🔍 DEBUG: About to parse JSON request body")
	if err := c.ShouldBindJSON(&req); err != nil {
		logger.Logger.Error().Err(err).Msg("🔍 DEBUG: JSON binding failed in CreateExecutionVC")
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "Invalid request body",
			"details": err.Error(),
		})
		return
	}

	logger.Logger.Debug().
		Str("execution_id", req.ExecutionContext.ExecutionID).
		Str("workflow_id", req.ExecutionContext.WorkflowID).
		Str("caller_did", req.ExecutionContext.CallerDID).
		Str("target_did", req.ExecutionContext.TargetDID).
		Str("status", req.Status).
		Int("duration_ms", req.DurationMS).
		Msg("🔍 DEBUG: Successfully parsed VC creation request")

	// Parse timestamp
	timestamp, err := time.Parse(time.RFC3339, req.ExecutionContext.Timestamp)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "Invalid timestamp format",
			"details": err.Error(),
		})
		return
	}

	execCtx := &types.ExecutionContext{
		ExecutionID:            req.ExecutionContext.ExecutionID,
		WorkflowID:             req.ExecutionContext.WorkflowID,
		SessionID:              req.ExecutionContext.SessionID,
		CallerDID:              strings.TrimSpace(req.ExecutionContext.CallerDID),
		TargetDID:              req.ExecutionContext.TargetDID,
		AgentNodeDID:           req.ExecutionContext.AgentNodeDID,
		Timestamp:              timestamp,
		ParentVCID:             req.ExecutionContext.ParentVCID,
		AuthenticatedCallerDID: strings.TrimSpace(middleware.GetVerifiedCallerDID(c)),
	}
	if callerID, exists := c.Get(string(middleware.CallerAgentIDKey)); exists {
		if id, ok := callerID.(string); ok {
			execCtx.AuthenticatedCallerAgentID = strings.TrimSpace(id)
		}
	}
	inputData := req.InputData
	outputData := req.OutputData
	status := req.Status
	errorMessage := req.ErrorMessage
	durationMS := req.DurationMS

	if h.executionStore != nil && req.ExecutionContext.ExecutionID != "" {
		if execRec, recErr := h.executionStore.GetExecutionRecord(c.Request.Context(), req.ExecutionContext.ExecutionID); recErr == nil && execRec != nil {
			recordedCaller := strings.TrimSpace(execRec.CallerDID)
			if execCtx.CallerDID != "" && execCtx.CallerDID != recordedCaller {
				logger.Logger.Debug().
					Str("execution_id", req.ExecutionContext.ExecutionID).
					Str("request_caller_did", execCtx.CallerDID).
					Str("recorded_caller_did", recordedCaller).
					Msg("POST /api/v1/execution/vc caller_did disagrees with execution's recorded caller; using recorded caller")
			}

			sessionID := ""
			if execRec.SessionID != nil {
				sessionID = *execRec.SessionID
			}
			// If the execution is not terminal yet and vcService is a thin mock
			// without control-plane record enforcement, return an unpersisted
			// response matching the SDK shape without persisting the body.
			if !types.IsTerminalExecutionStatus(execRec.Status) {
				if _, aware := h.vcService.(interface{ IsExecutionVCEnabled() bool }); !aware {
					c.JSON(http.StatusOK, executionVCResponse(&types.ExecutionVC{
						VCID:        "",
						ExecutionID: execRec.ExecutionID,
						WorkflowID:  execRec.RunID,
						SessionID:   sessionID,
						IssuerDID:   "",
						TargetDID:   "",
						CallerDID:   recordedCaller,
						VCDocument:  json.RawMessage(`{}`),
						Signature:   "",
						Status:      types.NormalizeExecutionStatus(execRec.Status),
						CreatedAt:   time.Now().UTC(),
						Pending:     true,
						IssuedBy:    "control_plane",
					}))
					return
				}
			}

			// Override all execution facts from the control plane's record,
			// never from the request body.
			ts := execRec.StartedAt
			if execRec.CompletedAt != nil && !execRec.CompletedAt.IsZero() {
				ts = execRec.CompletedAt.UTC()
			}
			recDuration := 0
			if execRec.DurationMS != nil {
				recDuration = int(*execRec.DurationMS)
			} else if execRec.CompletedAt != nil && !execRec.StartedAt.IsZero() {
				if d := int(execRec.CompletedAt.Sub(execRec.StartedAt).Milliseconds()); d > 0 {
					recDuration = d
				}
			}
			execCtx.WorkflowID = execRec.RunID
			execCtx.SessionID = sessionID
			execCtx.CallerDID = recordedCaller
			execCtx.Timestamp = ts
			execCtx.ParentVCID = ""
			inputData = []byte(execRec.InputPayload)
			outputData = []byte(execRec.ResultPayload)
			status = execRec.Status
			errorMessage = execRec.ErrorMessage
			durationMS = recDuration
		}
	}

	// Generate execution VC
	executionVC, err := h.vcService.GenerateExecutionVC(
		execCtx,
		inputData,
		outputData,
		status,
		errorMessage,
		durationMS,
	)
	if err != nil {
		if errors.Is(err, services.ErrExecutionConflict) {
			c.JSON(http.StatusConflict, gin.H{
				"error":   "Conflict with stored execution",
				"details": err.Error(),
			})
			return
		}
		if errors.Is(err, services.ErrWorkflowExecutionForbidden) {
			c.JSON(http.StatusForbidden, gin.H{
				"error":   "Forbidden: execution receipt rejected for stored workflow (requires a verified caller matching a participating agent when DID auth is enabled; with DID auth off this is a body/header consistency check, not authentication)",
				"details": err.Error(),
			})
			return
		}
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "Failed to generate execution VC",
			"details": err.Error(),
		})
		return
	}

	// If VC generation is disabled by config, return appropriate response
	if executionVC == nil {
		c.JSON(http.StatusOK, gin.H{
			"message":      "VC generation is disabled by configuration",
			"execution_id": req.ExecutionContext.ExecutionID,
			"workflow_id":  req.ExecutionContext.WorkflowID,
		})
		return
	}

	// Return the VC data
	c.JSON(http.StatusOK, executionVCResponse(executionVC))
}

// executionVCResponse is the SDK-facing shape of POST /api/v1/execution/vc.
// A run that has not ended carries "pending": true and "issued_by":
// "control_plane" on top of the existing keys; a receipt that was signed and
// persisted carries neither marker.
func executionVCResponse(executionVC *types.ExecutionVC) gin.H {
	resp := gin.H{
		"vc_id":        executionVC.VCID,
		"execution_id": executionVC.ExecutionID,
		"workflow_id":  executionVC.WorkflowID,
		"session_id":   executionVC.SessionID,
		"issuer_did":   executionVC.IssuerDID,
		"target_did":   executionVC.TargetDID,
		"caller_did":   executionVC.CallerDID,
		"vc_document":  executionVC.VCDocument,
		"signature":    executionVC.Signature,
		"input_hash":   executionVC.InputHash,
		"output_hash":  executionVC.OutputHash,
		"status":       executionVC.Status,
		"created_at":   executionVC.CreatedAt.Format(time.RFC3339),
	}
	if executionVC.Pending {
		resp["pending"] = true
		resp["issued_by"] = executionVC.IssuedBy
	}
	return resp
}

// ExportVCs handles VC export requests for external verification.
// GET /api/v1/did/export/vcs
func (h *DIDHandlers) ExportVCs(c *gin.Context) {

	// Parse query parameters for filtering
	var filters types.VCFilters

	if workflowID := c.Query("workflow_id"); workflowID != "" {
		filters.WorkflowID = &workflowID
	}
	if sessionID := c.Query("session_id"); sessionID != "" {
		filters.SessionID = &sessionID
	}
	if issuerDID := c.Query("issuer_did"); issuerDID != "" {
		filters.IssuerDID = &issuerDID
	}
	if status := c.Query("status"); status != "" {
		filters.Status = &status
	}

	// Set default limit if not provided
	if filters.Limit == 0 {
		filters.Limit = 100
	}

	// Query execution VCs
	executionVCs, err := h.vcService.QueryExecutionVCs(&filters)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "Failed to query execution VCs",
			"details": err.Error(),
		})
		return
	}

	// Query workflow VCs
	workflowVCs, err := h.vcService.ListWorkflowVCs()
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "Failed to query workflow VCs",
			"details": err.Error(),
		})
		return
	}

	// Get all registered agent DIDs from the DID service
	agentDIDs, err := h.didService.ListAllAgentDIDs()
	if err != nil {
		logger.Logger.Debug().Err(err).Msg("🔍 Failed to list agent DIDs")
		// Continue with empty list rather than failing the entire request
		agentDIDs = []string{}
	}

	// Convert execution VCs to export format
	var executionVCsExport []map[string]interface{}
	for _, vc := range executionVCs {
		// Convert execution VC to export format
		executionVCsExport = append(executionVCsExport, map[string]interface{}{
			"vc_id":        vc.VCID,
			"execution_id": vc.ExecutionID,
			"workflow_id":  vc.WorkflowID,
			"session_id":   vc.SessionID,
			"issuer_did":   vc.IssuerDID,
			"target_did":   vc.TargetDID,
			"caller_did":   vc.CallerDID,
			"status":       vc.Status,
			"created_at":   vc.CreatedAt.Format(time.RFC3339),
		})
	}

	// Query agent tag VCs
	agentTagVCs, err := h.vcService.ListAgentTagVCs()
	if err != nil {
		logger.Logger.Debug().Err(err).Msg("Failed to list agent tag VCs")
		agentTagVCs = []*types.AgentTagVCRecord{}
	}

	controlPlaneDID := ""
	if cpProvider, ok := h.didService.(controlPlaneIssuerDIDProvider); ok {
		if cpDID, cpErr := cpProvider.GetControlPlaneIssuerDID(); cpErr == nil {
			controlPlaneDID = strings.TrimSpace(cpDID)
		}
	}

	resp := gin.H{
		"agent_dids":      agentDIDs,
		"execution_vcs":   executionVCsExport,
		"workflow_vcs":    workflowVCs,
		"agent_tag_vcs":   agentTagVCs,
		"total_count":     len(executionVCs) + len(workflowVCs) + len(agentTagVCs),
		"filters_applied": filters,
	}
	if controlPlaneDID != "" {
		resp["verification_metadata"] = types.VerificationMetadata{
			ExportVersion:   "1.0",
			TotalSignatures: len(executionVCs) + len(workflowVCs),
			ExportTimestamp: time.Now().UTC().Format(time.RFC3339),
			ControlPlaneDID: controlPlaneDID,
		}
	}
	c.JSON(http.StatusOK, resp)
}

// GetDIDDocument handles DID document requests (W3C DID standard).
// GET /api/v1/did/document/:did
func (h *DIDHandlers) GetDIDDocument(c *gin.Context) {
	did := normalizeDIDWeb(c.Param("did"))
	if did == "" {
		c.JSON(http.StatusBadRequest, gin.H{
			"error": "DID parameter is required",
		})
		return
	}

	// Try did:web resolution first (database-stored documents)
	if h.didWebService != nil && strings.HasPrefix(did, "did:web:") {
		result, err := h.didWebService.ResolveDID(c.Request.Context(), did)
		if err == nil && result.DIDDocument != nil {
			c.JSON(http.StatusOK, result.DIDDocument)
			return
		}
		if err == nil && result.DIDResolutionMetadata.Error == "deactivated" {
			c.JSON(http.StatusGone, gin.H{"error": "DID has been revoked"})
			return
		}
	}

	// Fall back to did:key resolution (in-memory registry)
	identity, err := h.didService.ResolveDID(did)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{
			"error":   "DID not found",
			"details": err.Error(),
		})
		return
	}

	// Parse public key JWK
	var publicKeyJWK map[string]interface{}
	if err := json.Unmarshal([]byte(identity.PublicKeyJWK), &publicKeyJWK); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "Failed to parse public key",
			"details": err.Error(),
		})
		return
	}

	// W3C contexts. Add the X25519-2020 suite context only when the document
	// actually carries a keyAgreement key.
	contexts := []string{
		"https://www.w3.org/ns/did/v1",
		"https://w3id.org/security/suites/ed25519-2020/v1",
	}

	// Create W3C DID Document
	didDocument := map[string]interface{}{
		"id": did,
		"verificationMethod": []map[string]interface{}{
			{
				"id":           did + "#key-1",
				"type":         "Ed25519VerificationKey2020",
				"controller":   did,
				"publicKeyJwk": publicKeyJWK,
			},
		},
		"authentication": []string{
			did + "#key-1",
		},
		"assertionMethod": []string{
			did + "#key-1",
		},
		"service": []map[string]interface{}{
			{
				"id":              did + "#agentfield-service",
				"type":            "AgentFieldAgentService",
				"serviceEndpoint": "https://agentfield.example.com/api/v1",
				"description":     "AgentField Agent Platform Service",
			},
		},
	}

	// Add the X25519 keyAgreement verification method when present so callers can
	// encrypt payloads to this DID.
	if identity.X25519PublicKeyJWK != "" {
		var keyAgreementJWK map[string]interface{}
		if err := json.Unmarshal([]byte(identity.X25519PublicKeyJWK), &keyAgreementJWK); err == nil {
			contexts = append(contexts, "https://w3id.org/security/suites/x25519-2020/v1")
			didDocument["keyAgreement"] = []map[string]interface{}{
				{
					"id":           did + "#key-agreement-1",
					"type":         "X25519KeyAgreementKey2020",
					"controller":   did,
					"publicKeyJwk": keyAgreementJWK,
				},
			}
		} else {
			logger.Logger.Warn().Err(err).Str("did", did).Msg("Failed to parse X25519 keyAgreement JWK for DID document")
		}
	}

	didDocument["@context"] = contexts

	c.JSON(http.StatusOK, didDocument)
}

// RegisterRoutes registers all DID-related routes.
func (h *DIDHandlers) RegisterRoutes(router gin.IRouter) {
	didGroup := router.Group("/did")
	{
		didGroup.POST("/register", h.RegisterAgent)
		didGroup.GET("/resolve/:did", h.ResolveDID)
		didGroup.POST("/key-agreement/rotate", h.RotateX25519Key)
		didGroup.POST("/verify", h.VerifyVC)
		didGroup.POST("/verify-audit", h.VerifyAuditBundle)
		didGroup.GET("/workflow/:workflow_id/vc-chain", h.GetWorkflowVCChain)
		didGroup.POST("/workflow/:workflow_id/vc", h.CreateWorkflowVC)
		didGroup.GET("/status", h.GetDIDStatus)
		didGroup.GET("/export/vcs", h.ExportVCs)
		didGroup.GET("/document/:did", h.GetDIDDocument)
	}

	// Execution VC endpoint (separate from DID group to match Python SDK expectations)
	router.POST("/execution/vc", h.CreateExecutionVC)
}
