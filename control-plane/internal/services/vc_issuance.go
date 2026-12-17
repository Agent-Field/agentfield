package services

import (
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/ard"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// GenerateExecutionVC generates a verifiable credential for an execution.
// It is idempotent by execution_id: when a receipt is already persisted for
// ctx.ExecutionID, the stored receipt is returned instead of creating a second one.
//
// When a persisted executions row exists for ctx.ExecutionID, all receipt facts
// (status, caller, target, input/output hashes, error message, timing, and
// trigger provenance) are read from the control plane's record, never from the
// request body; if the execution is not terminal yet, nothing is persisted and
// an unpersisted status placeholder is returned so the control-plane issuer
// signs the run once it finishes. When no execution row exists (local,
// non-routed calls), legacy body-based issuance is preserved.
func (s *VCService) GenerateExecutionVC(ctx *types.ExecutionContext, inputData, outputData []byte, status string, errorMessage *string, durationMS int) (*types.ExecutionVC, error) {
	if !s.config.Enabled {
		return nil, fmt.Errorf("DID system is disabled")
	}
	if !s.config.VCRequirements.RequireVCForExecution {
		// VC generation is disabled by configuration - return nil without error
		return nil, nil
	}

	bgCtx := context.Background()

	// Idempotent fast path: return the already-persisted receipt when one exists.
	if ctx.ExecutionID != "" && s.ShouldPersistExecutionVC() && s.vcStorage != nil {
		if existing, err := s.vcStorage.GetExecutionReceiptByExecutionIDWithContext(bgCtx, ctx.ExecutionID); err == nil && existing != nil {
			return existing, nil
		}
	}

	// When the control plane has an execution record for this execution_id,
	// take all receipt facts exclusively from control-plane state.
	if ctx.ExecutionID != "" && s.vcStorage != nil && s.vcStorage.storageProvider != nil {
		if rec, recErr := s.vcStorage.storageProvider.GetExecutionRecord(bgCtx, ctx.ExecutionID); recErr == nil && rec != nil {
			return s.generateExecutionVCFromRecord(bgCtx, rec, strings.TrimSpace(ctx.CallerDID), strings.TrimSpace(ctx.TargetDID))
		}
	}

	// Standalone / local non-routed call without a persisted execution row:
	// 1. Refuse with 409 if execution_id belongs to a stored execution.
	// 2. If workflow_id belongs to a stored workflow, enforce stored-workflow
	//    participant rules (with DID auth enabled, requires a verified caller DID
	//    matching the posting agent; with DID auth off, consistency check only).
	// 3. Mark the receipt with facts_source="request" so verifiers surface it as
	//    caller-reported rather than control-plane-observed (and workflow VCs
	//    exclude it from status, step counts, and component lists).
	execCtx := *ctx
	if s.config != nil && s.config.Authorization.DIDAuthEnabled {
		execCtx.RequireVerifiedCaller = true
	}
	if s.vcStorage != nil && s.vcStorage.storageProvider != nil {
		if reason, conflict := DetectStoredExecutionConflict(bgCtx, s.vcStorage.storageProvider, execCtx.ExecutionID); conflict {
			return nil, fmt.Errorf("%w: %s", ErrExecutionConflict, reason)
		}
		if err := CheckStoredWorkflowLocalSubCallAuthorization(bgCtx, s.vcStorage.storageProvider, s.didService, &execCtx); err != nil {
			return nil, err
		}
	}
	callerDID := execCtx.CallerDID
	if callerDID == "" {
		callerDID = execCtx.AgentNodeDID
	}
	if callerDID == "" {
		// No DID available at all — skip VC generation gracefully
		return nil, nil
	}
	callerIdentity, err := s.didService.ResolveDID(callerDID)
	if err != nil {
		if !s.isRegisteredDIDDocument(bgCtx, callerDID) {
			return nil, fmt.Errorf("failed to resolve caller DID: %w", err)
		}
		callerIdentity = nil
	} else {
		callerDID = callerIdentity.DID
	}

	issuerIdentity, err := s.resolveControlPlaneIssuer()
	if err != nil {
		return nil, err
	}

	var targetIdentity *types.DIDIdentity
	if execCtx.TargetDID != "" && execCtx.TargetDID != "did:key:" {
		targetIdentity, err = s.didService.ResolveDID(execCtx.TargetDID)
		if err != nil {
			targetIdentity = nil
		}
	}
	targetFuncName := ""
	if targetIdentity != nil && targetIdentity.FunctionName != "" {
		targetFuncName = targetIdentity.FunctionName
	}

	return s.signAndStoreExecutionVC(
		bgCtx,
		&execCtx,
		issuerIdentity,
		callerDID,
		callerIdentity,
		targetIdentity,
		targetFuncName,
		map[string]interface{}{"facts_source": "request"},
		inputData,
		outputData,
		status,
		errorMessage,
		durationMS,
	)
}

// ErrExecutionConflict is returned when a no-execution-row receipt request
// attempts to reuse an execution_id that belongs to a stored execution.
var ErrExecutionConflict = errors.New("execution_id belongs to a stored execution")

// ErrWorkflowExecutionForbidden is returned when a no-execution-row receipt
// request targeting a stored workflow fails verification (with DID auth on) or
// body/header consistency and participation checks (with DID auth off).
var ErrWorkflowExecutionForbidden = errors.New("execution receipt rejected for stored workflow")

// ErrWorkflowNotFound is returned when CreateWorkflowVC is called for a
// workflow that has no control-plane-stored execution VCs.
var ErrWorkflowNotFound = errors.New("no stored execution VCs found for workflow")

// DetectStoredExecutionConflict checks whether executionID belongs to an
// existing stored execution (in executions or workflow_executions).
func DetectStoredExecutionConflict(ctx context.Context, store any, executionID string) (string, bool) {
	if store == nil {
		return "", false
	}
	executionID = strings.TrimSpace(executionID)
	if executionID == "" {
		return "", false
	}

	type execRecordReader interface {
		GetExecutionRecord(ctx context.Context, executionID string) (*types.Execution, error)
	}
	type wfExecReader interface {
		GetWorkflowExecution(ctx context.Context, executionID string) (*types.WorkflowExecution, error)
	}

	if r, ok := store.(execRecordReader); ok {
		if rec, err := r.GetExecutionRecord(ctx, executionID); err == nil && rec != nil {
			return fmt.Sprintf("execution_id %q belongs to a stored execution", executionID), true
		}
	}
	if r, ok := store.(wfExecReader); ok {
		if rec, err := r.GetWorkflowExecution(ctx, executionID); err == nil && rec != nil {
			return fmt.Sprintf("execution_id %q belongs to a stored workflow execution", executionID), true
		}
	}
	return "", false
}

// CheckStoredWorkflowLocalSubCallAuthorization checks a no-execution-row receipt
// request naming an existing stored workflow:
//   - When DID authentication is enabled (execCtx.RequireVerifiedCaller is true),
//     it enforces that a cryptographically verified caller DID is present,
//     resolves to the posting agent matching the request body DIDs, and that
//     agent already has a stored execution in that workflow.
//   - When DID authentication is off (the default), this is a consistency check
//     rather than caller authentication: the posting agent is taken from the
//     unverified X-Caller-Agent-ID / X-Agent-Node-ID header (if set) or the
//     request body's DIDs, and checked for internal consistency and stored
//     participation in that workflow.
func CheckStoredWorkflowLocalSubCallAuthorization(
	ctx context.Context,
	store any,
	didService *DIDService,
	execCtx *types.ExecutionContext,
) error {
	if store == nil || execCtx == nil {
		return nil
	}
	workflowID := strings.TrimSpace(execCtx.WorkflowID)
	if workflowID == "" {
		return nil
	}
	if !isStoredWorkflow(ctx, store, workflowID) {
		return nil
	}

	resolveAgentID := func(did string) string {
		did = strings.TrimSpace(did)
		if did == "" {
			return ""
		}
		if didService != nil {
			if id := strings.TrimSpace(didService.ResolveAgentNodeIDForDID(did)); id != "" {
				return id
			}
		}
		type didDocReader interface {
			GetDIDDocument(ctx context.Context, did string) (*types.DIDDocumentRecord, error)
		}
		if r, ok := store.(didDocReader); ok {
			if doc, err := r.GetDIDDocument(ctx, did); err == nil && doc != nil && !doc.IsRevoked() {
				if id := strings.TrimSpace(doc.AgentID); id != "" {
					return id
				}
			}
		}
		return ""
	}

	consistencyNote := ""
	if !execCtx.RequireVerifiedCaller && strings.TrimSpace(execCtx.AuthenticatedCallerDID) == "" {
		consistencyNote = " (with DID auth off, posting agent comes from the request body or unverified agent header; this is a consistency check, not authentication)"
	}

	var postingAgentID string
	if authDID := strings.TrimSpace(execCtx.AuthenticatedCallerDID); authDID != "" {
		postingAgentID = resolveAgentID(authDID)
		if postingAgentID == "" {
			return fmt.Errorf("%w: verified caller DID %q does not resolve to an active agent", ErrWorkflowExecutionForbidden, authDID)
		}
	} else if execCtx.RequireVerifiedCaller {
		return fmt.Errorf("%w: DID authentication is enabled; a verified caller DID matching the posting agent is required for new execution_ids under stored workflow %q", ErrWorkflowExecutionForbidden, workflowID)
	} else if authAgent := strings.TrimSpace(execCtx.AuthenticatedCallerAgentID); authAgent != "" {
		postingAgentID = authAgent
	} else {
		bodyDID := strings.TrimSpace(execCtx.AgentNodeDID)
		if bodyDID == "" && strings.TrimSpace(execCtx.TargetDID) != "" && strings.TrimSpace(execCtx.TargetDID) != "did:key:" {
			bodyDID = strings.TrimSpace(execCtx.TargetDID)
		}
		if bodyDID == "" {
			bodyDID = strings.TrimSpace(execCtx.CallerDID)
		}
		postingAgentID = resolveAgentID(bodyDID)
		if postingAgentID == "" {
			return fmt.Errorf("%w: could not resolve posting agent from request body for stored workflow %q%s", ErrWorkflowExecutionForbidden, workflowID, consistencyNote)
		}
	}

	// Ensure agent_node_did and target_did belong to the posting agent.
	if nodeDID := strings.TrimSpace(execCtx.AgentNodeDID); nodeDID != "" {
		if resolveAgentID(nodeDID) != postingAgentID {
			return fmt.Errorf("%w: agent_node_did does not belong to posting agent %q%s", ErrWorkflowExecutionForbidden, postingAgentID, consistencyNote)
		}
	}
	if targetDID := strings.TrimSpace(execCtx.TargetDID); targetDID != "" && targetDID != "did:key:" {
		if resolveAgentID(targetDID) != postingAgentID {
			return fmt.Errorf("%w: target_did does not belong to posting agent %q%s", ErrWorkflowExecutionForbidden, postingAgentID, consistencyNote)
		}
	}
	// Ensure caller_did belongs to the posting agent, another participant agent
	// that has a stored execution in this workflow (for Go/TS SDKs forwarding
	// upstream X-Caller-DID on nested routed calls), or the recorded caller DID
	// of one of the posting agent's stored executions in this workflow.
	if callerDID := strings.TrimSpace(execCtx.CallerDID); callerDID != "" {
		callerAgentID := resolveAgentID(callerDID)
		callerAllowed := callerAgentID == postingAgentID
		if !callerAllowed && callerAgentID != "" && agentHasStoredExecutionInWorkflow(ctx, store, workflowID, callerAgentID) {
			callerAllowed = true
		}
		if !callerAllowed && callerDIDRecordedOnAgentWorkflowExecution(ctx, store, workflowID, postingAgentID, callerDID) {
			callerAllowed = true
		}
		if !callerAllowed {
			return fmt.Errorf("%w: caller_did does not belong to posting agent %q or a workflow participant%s", ErrWorkflowExecutionForbidden, postingAgentID, consistencyNote)
		}
	}

	if !agentHasStoredExecutionInWorkflow(ctx, store, workflowID, postingAgentID) {
		return fmt.Errorf("%w: agent %q has no stored execution in workflow %q%s", ErrWorkflowExecutionForbidden, postingAgentID, workflowID, consistencyNote)
	}
	return nil
}

func (s *VCService) isRegisteredDIDDocument(ctx context.Context, did string) bool {
	if s == nil || s.vcStorage == nil || s.vcStorage.storageProvider == nil {
		return false
	}
	did = strings.TrimSpace(did)
	if did == "" {
		return false
	}
	doc, err := s.vcStorage.storageProvider.GetDIDDocument(ctx, did)
	return err == nil && doc != nil && !doc.IsRevoked()
}

func callerDIDRecordedOnAgentWorkflowExecution(ctx context.Context, store any, workflowID, agentNodeID, callerDID string) bool {
	type execQueryReader interface {
		QueryExecutionRecords(ctx context.Context, filter types.ExecutionFilter) ([]*types.Execution, error)
	}
	r, ok := store.(execQueryReader)
	if !ok {
		return false
	}
	runID := workflowID
	agentID := agentNodeID
	recs, err := r.QueryExecutionRecords(ctx, types.ExecutionFilter{
		RunID:           &runID,
		AgentNodeID:     &agentID,
		ExcludePayloads: true,
	})
	if err != nil {
		return false
	}
	for _, rec := range recs {
		if rec != nil && strings.TrimSpace(rec.CallerDID) == callerDID {
			return true
		}
	}
	return false
}

func isStoredWorkflow(ctx context.Context, store any, workflowID string) bool {
	type execQueryReader interface {
		QueryExecutionRecords(ctx context.Context, filter types.ExecutionFilter) ([]*types.Execution, error)
	}
	type wfExecQueryReader interface {
		QueryWorkflowExecutions(ctx context.Context, filters types.WorkflowExecutionFilters) ([]*types.WorkflowExecution, error)
	}
	type wfRunReader interface {
		GetWorkflowRun(ctx context.Context, runID string) (*types.WorkflowRun, error)
	}
	type wfReader interface {
		GetWorkflow(ctx context.Context, workflowID string) (*types.Workflow, error)
	}

	if r, ok := store.(execQueryReader); ok {
		runID := workflowID
		if recs, err := r.QueryExecutionRecords(ctx, types.ExecutionFilter{RunID: &runID, Limit: 1, ExcludePayloads: true}); err == nil && len(recs) > 0 {
			return true
		}
	}
	if r, ok := store.(wfExecQueryReader); ok {
		wfID := workflowID
		if recs, err := r.QueryWorkflowExecutions(ctx, types.WorkflowExecutionFilters{WorkflowID: &wfID, Limit: 1}); err == nil && len(recs) > 0 {
			return true
		}
	}
	if r, ok := store.(wfRunReader); ok {
		if run, err := r.GetWorkflowRun(ctx, workflowID); err == nil && run != nil {
			return true
		}
	}
	if r, ok := store.(wfReader); ok {
		if wf, err := r.GetWorkflow(ctx, workflowID); err == nil && wf != nil {
			return true
		}
	}
	return false
}

func agentHasStoredExecutionInWorkflow(ctx context.Context, store any, workflowID, agentNodeID string) bool {
	type execQueryReader interface {
		QueryExecutionRecords(ctx context.Context, filter types.ExecutionFilter) ([]*types.Execution, error)
	}
	type wfExecQueryReader interface {
		QueryWorkflowExecutions(ctx context.Context, filters types.WorkflowExecutionFilters) ([]*types.WorkflowExecution, error)
	}

	if r, ok := store.(execQueryReader); ok {
		runID := workflowID
		agentID := agentNodeID
		if recs, err := r.QueryExecutionRecords(ctx, types.ExecutionFilter{
			RunID:           &runID,
			AgentNodeID:     &agentID,
			Limit:           1,
			ExcludePayloads: true,
		}); err == nil && len(recs) > 0 {
			return true
		}
	}
	if r, ok := store.(wfExecQueryReader); ok {
		wfID := workflowID
		agentID := agentNodeID
		if recs, err := r.QueryWorkflowExecutions(ctx, types.WorkflowExecutionFilters{
			WorkflowID:  &wfID,
			AgentNodeID: &agentID,
			Limit:       1,
		}); err == nil && len(recs) > 0 {
			return true
		}
	}
	return false
}

func (s *VCService) resolveControlPlaneIssuer() (*types.DIDIdentity, error) {
	if s.didService == nil {
		return nil, fmt.Errorf("DID service not configured")
	}
	cpDID, err := s.didService.GetControlPlaneIssuerDID()
	if err != nil {
		return nil, fmt.Errorf("failed to get control plane issuer DID: %w", err)
	}
	issuerIdentity, err := s.didService.ResolveDID(cpDID)
	if err != nil {
		return nil, fmt.Errorf("failed to resolve control plane issuer DID: %w", err)
	}
	return issuerIdentity, nil
}

// generateExecutionVCFromRecord constructs (and for terminal runs, signs and
// persists) an execution receipt solely from the control plane's stored
// execution record. Never uses request-body facts.
func (s *VCService) generateExecutionVCFromRecord(
	goCtx context.Context,
	execRec *types.Execution,
	requestedCallerDID string,
	requestedTargetDID string,
) (*types.ExecutionVC, error) {
	recordedCaller := strings.TrimSpace(execRec.CallerDID)
	if requestedCallerDID != "" && requestedCallerDID != recordedCaller {
		logger.Logger.Debug().
			Str("execution_id", execRec.ExecutionID).
			Str("request_caller_did", requestedCallerDID).
			Str("recorded_caller_did", recordedCaller).
			Msg("Request caller_did disagrees with execution's recorded caller; using recorded caller")
	}

	sessionID := ""
	if execRec.SessionID != nil {
		sessionID = *execRec.SessionID
	}

	isExternalARD := execRec.AgentNodeID == "external"

	// Non-terminal execution: never persist or sign the request body's version;
	// the control-plane issuer will sign and persist once the run reaches a
	// terminal status. Return an unpersisted placeholder matching the SDK schema.
	if !types.IsTerminalExecutionStatus(execRec.Status) {
		targetDID := ""
		if !isExternalARD && execRec.AgentNodeID != "" && s.didService != nil {
			if existing, err := s.didService.GetExistingAgentDID(execRec.AgentNodeID); err == nil && existing != nil {
				targetDID = targetDIDForExecution(existing, execRec.ReasonerID)
			}
		}
		return &types.ExecutionVC{
			VCID:         "",
			ExecutionID:  execRec.ExecutionID,
			WorkflowID:   execRec.RunID,
			SessionID:    sessionID,
			IssuerDID:    "",
			TargetDID:    targetDID,
			CallerDID:    recordedCaller,
			VCDocument:   json.RawMessage(`{}`),
			Signature:    "",
			DocumentSize: 0,
			Pending:      true,
			IssuedBy:     "control_plane",
			InputHash:    s.hashData(marshalDataOrNull([]byte(execRec.InputPayload))),
			OutputHash:   "",
			Status:       types.NormalizeExecutionStatus(execRec.Status),
			CreatedAt:    time.Now().UTC(),
			Kind:         types.ExecutionVCKindExecution,
		}, nil
	}

	ts := execRec.StartedAt
	if execRec.CompletedAt != nil && !execRec.CompletedAt.IsZero() {
		ts = execRec.CompletedAt.UTC()
	} else if !ts.IsZero() {
		ts = ts.UTC()
	} else {
		ts = time.Now().UTC()
	}
	durationMS := 0
	if execRec.DurationMS != nil {
		durationMS = int(*execRec.DurationMS)
	} else if execRec.CompletedAt != nil && !execRec.StartedAt.IsZero() {
		if d := int(execRec.CompletedAt.Sub(execRec.StartedAt).Milliseconds()); d > 0 {
			durationMS = d
		}
	}

	execCtx := types.ExecutionContext{
		ExecutionID: execRec.ExecutionID,
		WorkflowID:  execRec.RunID,
		SessionID:   sessionID,
		CallerDID:   recordedCaller,
		Timestamp:   ts,
		ParentVCID:  s.resolveParentVCIDForExecution(goCtx, execRec),
	}

	issuerIdentity, err := s.resolveControlPlaneIssuer()
	if err != nil {
		return nil, err
	}

	var (
		callerDID      string
		callerIdentity *types.DIDIdentity
		targetIdentity *types.DIDIdentity
		targetFuncName string
		extraMetadata  map[string]interface{}
	)

	callerDID = recordedCaller
	if callerDID != "" {
		if resolved, rErr := s.didService.ResolveDID(callerDID); rErr == nil && resolved != nil {
			callerIdentity = resolved
			callerDID = resolved.DID
		}
	}

	if isExternalARD {
		ardTargetID := "external." + execRec.ReasonerID
		ardTargetURL := s.resolveExternalARDTargetURL(goCtx, ardTargetID)
		targetFuncName = ardTargetURL
		if targetFuncName == "" {
			targetFuncName = ardTargetID
		}
		execCtx.TargetDID = ""
		execCtx.AgentNodeDID = ""

		extraMetadata = map[string]interface{}{
			"issuer_type":   "control_plane",
			"external_ard":  true,
			"ard_target_id": ardTargetID,
		}
		if ardTargetURL != "" {
			extraMetadata["ard_target_url"] = ardTargetURL
		}
	} else {
		if execRec.AgentNodeID != "" && s.didService != nil && s.vcStorage != nil && s.vcStorage.storageProvider != nil {
			ensured, ensureErr := s.ensureNodeDIDForExecution(goCtx, execRec.AgentNodeID)
			if ensureErr != nil {
				if !errors.Is(ensureErr, ErrAgentIdentityQuarantined) {
					return nil, fmt.Errorf("ensure agent DID for %s: %w", execRec.AgentNodeID, ensureErr)
				}
				logger.Logger.Warn().
					Err(ensureErr).
					Str("execution_id", execCtx.ExecutionID).
					Str("agent_node_id", execRec.AgentNodeID).
					Msg("Failed to ensure agent DID before execution VC issuance (quarantined identity); issuing control-plane receipt without target DID")
			} else if ensured != nil && ensured.DID != "" {
				execCtx.AgentNodeDID = ensured.DID
				authoritativeTarget := targetDIDForExecution(ensured, execRec.ReasonerID)
				if requestedTargetDID != "" && requestedTargetDID != authoritativeTarget {
					logger.Logger.Debug().
						Str("execution_id", execCtx.ExecutionID).
						Str("request_target_did", requestedTargetDID).
						Str("resolved_target_did", authoritativeTarget).
						Msg("Request target_did disagrees with execution target node; using target node DID")
				}
				execCtx.TargetDID = authoritativeTarget
			}
		}

		if execCtx.TargetDID == "" && execRec.AgentNodeID != "" {
			extraMetadata = map[string]interface{}{
				"agent_node_id": execRec.AgentNodeID,
			}
		}

		if execCtx.TargetDID != "" && execCtx.TargetDID != "did:key:" {
			targetIdentity, err = s.didService.ResolveDID(execCtx.TargetDID)
			if err != nil {
				targetIdentity = nil
			}
		}
		if targetIdentity != nil && targetIdentity.FunctionName != "" {
			targetFuncName = targetIdentity.FunctionName
		} else {
			targetFuncName = execRec.ReasonerID
		}
	}

	return s.signAndStoreExecutionVC(
		goCtx,
		&execCtx,
		issuerIdentity,
		callerDID,
		callerIdentity,
		targetIdentity,
		targetFuncName,
		extraMetadata,
		[]byte(execRec.InputPayload),
		[]byte(execRec.ResultPayload),
		execRec.Status,
		execRec.ErrorMessage,
		durationMS,
	)
}

func (s *VCService) signAndStoreExecutionVC(
	goCtx context.Context,
	execCtx *types.ExecutionContext,
	issuerIdentity *types.DIDIdentity,
	callerDID string,
	callerIdentity *types.DIDIdentity,
	targetIdentity *types.DIDIdentity,
	targetFuncName string,
	extraMetadata map[string]interface{},
	inputData, outputData []byte,
	status string,
	errorMessage *string,
	durationMS int,
) (*types.ExecutionVC, error) {
	processedInputData := marshalDataOrNull(inputData)
	processedOutputData := marshalDataOrNull(outputData)

	var processedErrorMessage *string
	if errorMessage != nil {
		msg := *errorMessage
		if len(msg) > 500 {
			msg = msg[:500] + "...[truncated]"
		}
		processedErrorMessage = &msg
	}

	inputHash := s.hashData(processedInputData)
	outputHash := s.hashData(processedOutputData)

	vcDoc := s.createVCDocument(execCtx, issuerIdentity, callerDID, callerIdentity, targetIdentity, targetFuncName, extraMetadata, inputHash, outputHash, status, processedErrorMessage, durationMS)

	signature, err := s.signVC(vcDoc, issuerIdentity)
	if err != nil {
		return nil, fmt.Errorf("failed to sign VC: %w", err)
	}

	vcDoc.Proof = types.VCProof{
		Type:               "Ed25519Signature2020",
		Created:            time.Now().UTC().Format(time.RFC3339),
		VerificationMethod: fmt.Sprintf("%s#key-1", issuerIdentity.DID),
		ProofPurpose:       "assertionMethod",
		ProofValue:         signature,
	}

	vcDocBytes, err := json.Marshal(vcDoc)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal VC document: %w", err)
	}

	dbStatus := types.NormalizeExecutionStatus(status)

	var parentPtr *string
	if execCtx.ParentVCID != "" {
		p := execCtx.ParentVCID
		parentPtr = &p
	}
	executionVC := &types.ExecutionVC{
		VCID:         s.generateVCID(),
		ExecutionID:  execCtx.ExecutionID,
		WorkflowID:   execCtx.WorkflowID,
		SessionID:    execCtx.SessionID,
		IssuerDID:    issuerIdentity.DID,
		TargetDID:    execCtx.TargetDID,
		CallerDID:    callerDID,
		VCDocument:   json.RawMessage(vcDocBytes),
		Signature:    signature,
		StorageURI:   "",
		DocumentSize: int64(len(vcDocBytes)),
		InputHash:    inputHash,
		OutputHash:   outputHash,
		Status:       dbStatus,
		CreatedAt:    time.Now(),
		Kind:         types.ExecutionVCKindExecution,
		ParentVCID:   parentPtr,
	}

	if s.ShouldPersistExecutionVC() {
		inserted, err := s.vcStorage.StoreExecutionVCIfAbsent(goCtx, executionVC)
		if err != nil {
			return nil, fmt.Errorf("failed to store execution VC: %w", err)
		}
		if !inserted {
			if existing, loadErr := s.vcStorage.GetExecutionReceiptByExecutionIDWithContext(goCtx, executionVC.ExecutionID); loadErr == nil && existing != nil {
				return existing, nil
			}
			return nil, fmt.Errorf("execution VC for %s already exists but could not be reloaded", executionVC.ExecutionID)
		}
	} else {
		logger.Logger.Debug().Str("execution_id", execCtx.ExecutionID).Msg("Execution VC persistence skipped by policy")
	}

	subjectDID := executionVC.TargetDID
	if subjectDID == "" {
		subjectDID = execCtx.AgentNodeDID
	}
	events.PublishExecutionCredentialIssued(
		executionVC.VCID,
		executionVC.ExecutionID,
		executionVC.WorkflowID,
		executionVC.IssuerDID,
		subjectDID,
		executionVC.CreatedAt.UTC(),
	)

	return executionVC, nil
}

// resolveParentVCIDForExecution links a trigger-dispatched run's root execution
// receipt back to the inbound trigger_event VC so TriggerForExecution resolves
// trigger provenance even when the control plane issues the receipt first.
func (s *VCService) resolveParentVCIDForExecution(ctx context.Context, execRec *types.Execution) string {
	if execRec == nil || s.vcStorage == nil || s.vcStorage.storageProvider == nil {
		return ""
	}
	if execRec.ParentExecutionID != nil && strings.TrimSpace(*execRec.ParentExecutionID) != "" {
		return ""
	}
	runID := strings.TrimSpace(execRec.RunID)
	if runID == "" {
		return ""
	}

	ev, err := s.vcStorage.storageProvider.GetInboundEventByWorkflowID(ctx, runID)
	if err != nil || ev == nil {
		return ""
	}
	if vcID := strings.TrimSpace(ev.VCID); vcID != "" {
		return vcID
	}
	// Fallback when the trigger_event VC was persisted before MarkInboundEventProcessed
	// wrote ev.VCID back onto inbound_events (or when the dispatch failed).
	eventID := strings.TrimSpace(ev.ID)
	if eventID == "" {
		return ""
	}
	vcs, err := s.vcStorage.storageProvider.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &eventID})
	if err != nil {
		return ""
	}
	for _, vc := range vcs {
		if vc != nil && vc.Kind == types.ExecutionVCKindTriggerEvent && strings.TrimSpace(vc.VCID) != "" {
			return strings.TrimSpace(vc.VCID)
		}
	}
	return ""
}

// IssueExecutionReceipt issues and persists an execution receipt for a terminal
// execution directly from the control plane's stored execution record. It is
// idempotent: if a receipt already exists for executionID, it returns it.
func (s *VCService) IssueExecutionReceipt(ctx context.Context, executionID string) (*types.ExecutionVC, error) {
	if s == nil || !s.IsExecutionVCEnabled() || !s.ShouldPersistExecutionVC() {
		return nil, nil
	}
	executionID = strings.TrimSpace(executionID)
	if executionID == "" {
		return nil, nil
	}
	if s.vcStorage == nil || s.vcStorage.storageProvider == nil {
		return nil, fmt.Errorf("storage provider not configured for execution receipt issuance")
	}
	if ctx == nil {
		ctx = context.Background()
	}

	if existing, err := s.vcStorage.GetExecutionReceiptByExecutionIDWithContext(ctx, executionID); err == nil && existing != nil {
		return existing, nil
	}

	execRec, err := s.vcStorage.storageProvider.GetExecutionRecord(ctx, executionID)
	if err != nil {
		return nil, fmt.Errorf("load execution %s: %w", executionID, err)
	}
	if execRec == nil || !types.IsTerminalExecutionStatus(execRec.Status) {
		return nil, nil
	}

	return s.generateExecutionVCFromRecord(ctx, execRec, "", "")
}

func (s *VCService) ensureNodeDIDForExecution(ctx context.Context, agentNodeID string) (*types.AgentDIDInfo, error) {
	if s.didService == nil {
		return nil, fmt.Errorf("DID service not configured")
	}
	var (
		reasoners []types.ReasonerDefinition
		skills    []types.SkillDefinition
	)
	if s.vcStorage != nil && s.vcStorage.storageProvider != nil {
		if node, err := s.vcStorage.storageProvider.GetAgent(ctx, agentNodeID); err == nil && node != nil {
			reasoners = node.Reasoners
			skills = node.Skills
		} else if versions, vErr := s.vcStorage.storageProvider.ListAgentVersions(ctx, agentNodeID); vErr == nil && len(versions) > 0 && versions[0] != nil {
			reasoners = versions[0].Reasoners
			skills = versions[0].Skills
		}
	}
	return s.didService.EnsureAgentDID(ctx, agentNodeID, reasoners, skills)
}

func targetDIDForExecution(ensured *types.AgentDIDInfo, reasonerID string) string {
	if ensured == nil {
		return ""
	}
	if reasonerID != "" {
		if comp, ok := ensured.Reasoners[reasonerID]; ok && comp.DID != "" {
			return comp.DID
		}
		if comp, ok := ensured.Skills[reasonerID]; ok && comp.DID != "" {
			return comp.DID
		}
	}
	return ensured.DID
}

func (s *VCService) resolveExternalARDTargetURL(ctx context.Context, localTarget string) string {
	if s.vcStorage == nil || s.vcStorage.storageProvider == nil {
		return ""
	}
	reader, ok := s.vcStorage.storageProvider.(ard.StateReader)
	if !ok {
		return ""
	}
	state, err := ard.LoadStateReadOnly(ctx, reader)
	if err != nil {
		return ""
	}
	for entryID, binding := range state.Bindings {
		if strings.TrimSpace(binding.LocalTarget) != localTarget {
			continue
		}
		for i := range state.Imports {
			if state.Imports[i].ID == entryID || state.Imports[i].ID == binding.ExternalEntryID {
				return strings.TrimSpace(state.Imports[i].URL)
			}
		}
	}
	return ""
}

// CreateWorkflowVC creates, signs, and stores a workflow-level VC built solely
// from the control-plane-stored execution VCs for workflowID, reusing the same
// generateWorkflowVCDocument builder used by the chain/export path.
//
// The sessionID and executionVCIDs parameters are accepted for API compatibility
// and ignored for what gets signed: component IDs, status, step counts, session,
// and timestamps come exclusively from stored execution VCs (with request-sourced
// facts_source="request" receipts excluded). Returns ErrWorkflowNotFound and
// writes no row when workflowID has no stored execution VCs.
func (s *VCService) CreateWorkflowVC(workflowID, sessionID string, executionVCIDs []string) (*types.WorkflowVC, error) {
	if !s.config.Enabled {
		return nil, fmt.Errorf("DID system is disabled")
	}
	if s.vcStorage == nil {
		return nil, fmt.Errorf("VC storage is not initialized")
	}

	executionVCs, err := s.vcStorage.GetExecutionVCsByWorkflow(workflowID)
	if err != nil {
		return nil, fmt.Errorf("failed to get execution VCs: %w", err)
	}
	storedVCs := filterStoredExecutionVCs(executionVCs)
	if len(storedVCs) == 0 {
		return nil, fmt.Errorf("%w: %s", ErrWorkflowNotFound, workflowID)
	}

	// Reuse the chain/export builder so POST /api/v1/did/workflow/:id/vc signs
	// the exact same workflow summary as GET /api/v1/did/workflow/:id/vc-chain.
	workflowVC, err := s.generateWorkflowVCDocument(workflowID, storedVCs)
	if err != nil {
		return nil, fmt.Errorf("failed to generate workflow VC: %w", err)
	}

	// Store workflow VC
	if s.ShouldPersistExecutionVC() {
		ctx := context.Background()
		if err := s.vcStorage.StoreWorkflowVC(ctx, workflowVC); err != nil {
			return nil, fmt.Errorf("failed to store workflow VC: %w", err)
		}
	} else {
		logger.Logger.Debug().Str("workflow_id", workflowID).Msg("Workflow VC persistence skipped by policy")
	}

	issuerDID := workflowVC.IssuerDID
	if issuerDID == "" && s.didService != nil {
		if rootDID, err := s.didService.GetControlPlaneIssuerDID(); err == nil {
			issuerDID = rootDID
		}
	}
	issuedAt := time.Now().UTC()
	if workflowVC.EndTime != nil {
		issuedAt = workflowVC.EndTime.UTC()
	}
	events.PublishWorkflowCredentialIssued(
		workflowVC.WorkflowVCID,
		workflowVC.WorkflowID,
		issuerDID,
		"",
		issuedAt,
	)

	return workflowVC, nil
}

// createVCDocument creates a VC document for an execution.
func (s *VCService) createVCDocument(
	ctx *types.ExecutionContext,
	issuerIdentity *types.DIDIdentity,
	callerDID string,
	callerIdentity, targetIdentity *types.DIDIdentity,
	targetFunctionName string,
	extraMetadata map[string]interface{},
	inputHash, outputHash, status string,
	errorMessage *string,
	durationMS int,
) *types.VCDocument {
	vcID := s.generateVCID()

	callerType := ""
	callerAgentNodeDID := ""
	if callerIdentity != nil {
		callerType = callerIdentity.ComponentType
		if callerIdentity.ComponentType == "agent" {
			callerAgentNodeDID = callerIdentity.DID
		} else {
			callerAgentNodeDID = ctx.AgentNodeDID
		}
	} else if callerDID != "" {
		callerType = "agent"
	}

	if targetFunctionName == "" && targetIdentity != nil {
		targetFunctionName = targetIdentity.FunctionName
	}

	metadata := map[string]interface{}{
		"agentfield_version": "1.0.0",
		"vc_version":         "1.0",
		"issuer_type":        "control_plane",
	}
	for k, v := range extraMetadata {
		metadata[k] = v
	}

	credentialSubject := types.VCCredentialSubject{
		ExecutionID: ctx.ExecutionID,
		WorkflowID:  ctx.WorkflowID,
		SessionID:   ctx.SessionID,
		Caller: types.VCCaller{
			DID:          callerDID,
			Type:         callerType,
			AgentNodeDID: callerAgentNodeDID,
		},
		Target: types.VCTarget{
			DID:          ctx.TargetDID,
			AgentNodeDID: ctx.AgentNodeDID,
			FunctionName: targetFunctionName,
		},
		Execution: types.VCExecution{
			InputHash:  inputHash,
			OutputHash: outputHash,
			Timestamp:  formatVCDateTime(ctx.Timestamp),
			DurationMS: durationMS,
			Status:     status,
		},
		Audit: types.VCAudit{
			InputDataHash:  inputHash,
			OutputDataHash: outputHash,
			Metadata:       metadata,
		},
	}

	if errorMessage != nil {
		credentialSubject.Execution.ErrorMessage = *errorMessage
	}

	return &types.VCDocument{
		Context: []string{
			"https://www.w3.org/2018/credentials/v1",
			"https://agentfield.example.com/contexts/execution/v1",
		},
		Type: []string{
			"VerifiableCredential",
			"AgentFieldExecutionCredential",
		},
		ID:                fmt.Sprintf("urn:agentfield:vc:%s", vcID),
		Issuer:            issuerIdentity.DID,
		IssuanceDate:      formatVCDateTime(time.Now()),
		CredentialSubject: credentialSubject,
	}
}

// requireSigningKey fails when identity carries no private key. ResolveDID only
// returns private keys for the active registry, so an identity resolved from an
// inactive registry can be verified but never used to sign.
func requireSigningKey(identity *types.DIDIdentity) error {
	if identity == nil {
		return fmt.Errorf("cannot sign: no DID identity")
	}
	if identity.PrivateKeyJWK == "" {
		return fmt.Errorf("DID %s cannot sign: no private key available (identity belongs to an inactive registry)", identity.DID)
	}
	return nil
}

// signVC signs a VC document using the issuer's private key.
func (s *VCService) signVC(vcDoc *types.VCDocument, issuerIdentity *types.DIDIdentity) (string, error) {
	if err := requireSigningKey(issuerIdentity); err != nil {
		return "", err
	}
	// Create canonical representation for signing
	vcCopy := *vcDoc
	vcCopy.Proof = types.VCProof{} // Remove proof for signing

	canonicalBytes, err := json.Marshal(vcCopy)
	if err != nil {
		return "", fmt.Errorf("failed to marshal VC for signing: %w", err)
	}

	// Parse private key from JWK
	var jwk map[string]interface{}
	if err := json.Unmarshal([]byte(issuerIdentity.PrivateKeyJWK), &jwk); err != nil {
		return "", fmt.Errorf("failed to parse private key JWK: %w", err)
	}

	dValue, ok := jwk["d"].(string)
	if !ok {
		return "", fmt.Errorf("invalid private key JWK: missing 'd' parameter")
	}

	privateKeySeed, err := base64.RawURLEncoding.DecodeString(dValue)
	if err != nil {
		return "", fmt.Errorf("failed to decode private key seed: %w", err)
	}

	if len(privateKeySeed) != ed25519.SeedSize {
		return "", fmt.Errorf("invalid private key seed length: got %d, want %d", len(privateKeySeed), ed25519.SeedSize)
	}

	privateKey := ed25519.NewKeyFromSeed(privateKeySeed)

	// Sign the canonical representation
	signature := ed25519.Sign(privateKey, canonicalBytes)

	return base64.RawURLEncoding.EncodeToString(signature), nil
}

// SignAgentTagVC signs an AgentTagVCDocument using the control plane's issuer DID.
// Returns the signed proof to be set on the VC document.
func (s *VCService) SignAgentTagVC(vc *types.AgentTagVCDocument) (*types.VCProof, error) {
	// Resolve the issuer's identity (control plane DID)
	issuerIdentity, err := s.didService.ResolveDID(vc.Issuer)
	if err != nil {
		return nil, fmt.Errorf("cannot resolve issuer DID %s for agent tag VC signing: %w", vc.Issuer, err)
	}
	if err := requireSigningKey(issuerIdentity); err != nil {
		return nil, err
	}

	// Create canonical representation (without proof) for signing
	vcCopy := *vc
	vcCopy.Proof = nil
	canonicalBytes, err := json.Marshal(vcCopy)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal agent tag VC for signing: %w", err)
	}

	// Parse private key from JWK
	var jwk map[string]interface{}
	if err := json.Unmarshal([]byte(issuerIdentity.PrivateKeyJWK), &jwk); err != nil {
		return nil, fmt.Errorf("failed to parse issuer private key JWK: %w", err)
	}

	dValue, ok := jwk["d"].(string)
	if !ok {
		return nil, fmt.Errorf("invalid issuer private key JWK: missing 'd' parameter")
	}

	privateKeySeed, err := base64.RawURLEncoding.DecodeString(dValue)
	if err != nil {
		return nil, fmt.Errorf("failed to decode issuer private key seed: %w", err)
	}

	if len(privateKeySeed) != ed25519.SeedSize {
		return nil, fmt.Errorf("invalid issuer private key seed length: got %d, want %d", len(privateKeySeed), ed25519.SeedSize)
	}

	privateKey := ed25519.NewKeyFromSeed(privateKeySeed)
	signature := ed25519.Sign(privateKey, canonicalBytes)

	return &types.VCProof{
		Type:               "Ed25519Signature2020",
		Created:            time.Now().UTC().Format(time.RFC3339),
		VerificationMethod: fmt.Sprintf("%s#key-1", vc.Issuer),
		ProofPurpose:       "assertionMethod",
		ProofValue:         base64.RawURLEncoding.EncodeToString(signature),
	}, nil
}

// isRequestSourcedExecutionVC reports whether an execution VC was issued from
// caller-supplied request facts (audit.metadata.facts_source == "request")
// rather than from an execution record stored by the control plane.
func isRequestSourcedExecutionVC(vc types.ExecutionVC) bool {
	if len(vc.VCDocument) == 0 {
		return false
	}
	var doc types.VCDocument
	if err := json.Unmarshal(vc.VCDocument, &doc); err != nil {
		return false
	}
	raw, ok := doc.CredentialSubject.Audit.Metadata["facts_source"].(string)
	return ok && strings.TrimSpace(raw) == "request"
}

// filterStoredExecutionVCs returns only execution VCs whose facts came from
// control-plane-stored executions (excluding facts_source="request" receipts).
func filterStoredExecutionVCs(executionVCs []types.ExecutionVC) []types.ExecutionVC {
	stored := make([]types.ExecutionVC, 0, len(executionVCs))
	for _, vc := range executionVCs {
		if isRequestSourcedExecutionVC(vc) {
			continue
		}
		stored = append(stored, vc)
	}
	return stored
}

// generateWorkflowVCDocument creates a WorkflowVC document on-demand using only
// execution VCs whose facts were stored by the control plane (excluding
// caller-reported facts_source="request" receipts).
func (s *VCService) generateWorkflowVCDocument(workflowID string, executionVCs []types.ExecutionVC) (*types.WorkflowVC, error) {
	if !s.config.Enabled {
		return nil, fmt.Errorf("DID system is disabled")
	}

	storedVCs := filterStoredExecutionVCs(executionVCs)

	// Determine workflow status based on control-plane-stored execution VCs only.
	status := s.determineWorkflowStatus(storedVCs)

	// Extract component VC IDs from stored execution VCs only.
	componentVCIDs := make([]string, len(storedVCs))
	for i, vc := range storedVCs {
		componentVCIDs[i] = vc.VCID
	}
	completedSteps := s.countCompletedSteps(storedVCs)

	// Determine session ID from first stored execution VC.
	sessionID := ""
	if len(storedVCs) > 0 {
		sessionID = storedVCs[0].SessionID
	}

	// Calculate start and end times from stored execution VCs only.
	var startTime time.Time
	var endTime *time.Time
	if len(storedVCs) > 0 {
		startTime = storedVCs[0].CreatedAt
		latestTime := storedVCs[0].CreatedAt
		for _, vc := range storedVCs {
			if vc.CreatedAt.Before(startTime) {
				startTime = vc.CreatedAt
			}
			if vc.CreatedAt.After(latestTime) {
				latestTime = vc.CreatedAt
			}
		}
		if types.IsTerminalExecutionStatus(status) {
			endTime = &latestTime
		}
	} else {
		startTime = time.Now()
	}

	// Always sign the workflow VC with the control plane's root DID,
	// regardless of what issued individual (including historical) components.
	issuerIdentity, err := s.resolveControlPlaneIssuer()
	if err != nil {
		return nil, err
	}
	issuerDID := issuerIdentity.DID

	workflowVCID := s.generateVCID()
	workflowVCDoc := s.createWorkflowVCDocument(workflowVCID, workflowID, sessionID, componentVCIDs, completedSteps, status, startTime, endTime, issuerDID)

	// Sign the WorkflowVC
	signature, err := s.signWorkflowVC(workflowVCDoc, issuerIdentity)
	if err != nil {
		return nil, fmt.Errorf("failed to sign workflow VC: %w", err)
	}

	// Add proof to VC document
	workflowVCDoc.Proof = types.VCProof{
		Type:               "Ed25519Signature2020",
		Created:            time.Now().UTC().Format(time.RFC3339),
		VerificationMethod: fmt.Sprintf("%s#key-1", issuerDID),
		ProofPurpose:       "assertionMethod",
		ProofValue:         signature,
	}

	// Serialize VC document
	vcDocBytes, err := json.Marshal(workflowVCDoc)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal workflow VC document: %w", err)
	}

	// Create WorkflowVC
	workflowVC := &types.WorkflowVC{
		WorkflowID:     workflowID,
		SessionID:      sessionID,
		ComponentVCs:   componentVCIDs,
		WorkflowVCID:   workflowVCID,
		Status:         status,
		StartTime:      startTime,
		EndTime:        endTime,
		TotalSteps:     len(storedVCs),
		CompletedSteps: completedSteps,
		VCDocument:     json.RawMessage(vcDocBytes),
		Signature:      signature,
		IssuerDID:      issuerDID,
		SnapshotTime:   time.Now(),
		StorageURI:     "",
		DocumentSize:   int64(len(vcDocBytes)),
	}

	return workflowVC, nil
}

// createWorkflowVCDocument creates a WorkflowVC document.
func (s *VCService) createWorkflowVCDocument(vcID, workflowID, sessionID string, componentVCIDs []string, completedSteps int, status string, startTime time.Time, endTime *time.Time, issuerDID string) *types.WorkflowVCDocument {
	if vcID == "" {
		vcID = s.generateVCID()
	}

	credentialSubject := types.WorkflowVCCredentialSubject{
		WorkflowID:     workflowID,
		SessionID:      sessionID,
		ComponentVCIDs: componentVCIDs,
		TotalSteps:     len(componentVCIDs),
		CompletedSteps: completedSteps,
		Status:         status,
		StartTime:      startTime.UTC().Format(time.RFC3339),
		SnapshotTime:   time.Now().UTC().Format(time.RFC3339),
		Orchestrator: types.VCCaller{
			DID:          issuerDID,
			Type:         "agentfield_server",
			AgentNodeDID: issuerDID,
		},
		Audit: types.VCAudit{
			InputDataHash:  "", // Workflow-level doesn't have specific input/output
			OutputDataHash: "",
			Metadata: map[string]interface{}{
				"agentfield_version": "1.0.0",
				"vc_version":         "1.0",
				"workflow_type":      "agent_execution_chain",
				"total_executions":   len(componentVCIDs),
			},
		},
	}

	if endTime != nil {
		endTimeStr := endTime.UTC().Format(time.RFC3339)
		credentialSubject.EndTime = &endTimeStr
	}

	return &types.WorkflowVCDocument{
		Context: []string{
			"https://www.w3.org/2018/credentials/v1",
			"https://agentfield.example.com/contexts/workflow/v1",
		},
		Type: []string{
			"VerifiableCredential",
			"AgentFieldWorkflowCredential",
		},
		ID:                fmt.Sprintf("urn:agentfield:workflow-vc:%s", vcID),
		Issuer:            issuerDID,
		IssuanceDate:      time.Now().UTC().Format(time.RFC3339),
		CredentialSubject: credentialSubject,
	}
}

// signWorkflowVC signs a WorkflowVC document.
func (s *VCService) signWorkflowVC(vcDoc *types.WorkflowVCDocument, issuerIdentity *types.DIDIdentity) (string, error) {
	if err := requireSigningKey(issuerIdentity); err != nil {
		return "", err
	}
	// Create canonical representation for signing
	vcCopy := *vcDoc
	vcCopy.Proof = types.VCProof{} // Remove proof for signing

	canonicalBytes, err := json.Marshal(vcCopy)
	if err != nil {
		return "", fmt.Errorf("failed to marshal workflow VC for signing: %w", err)
	}

	// Parse private key from JWK
	var jwk map[string]interface{}
	if err := json.Unmarshal([]byte(issuerIdentity.PrivateKeyJWK), &jwk); err != nil {
		return "", fmt.Errorf("failed to parse private key JWK: %w", err)
	}

	dValue, ok := jwk["d"].(string)
	if !ok {
		return "", fmt.Errorf("invalid private key JWK: missing 'd' parameter")
	}

	privateKeySeed, err := base64.RawURLEncoding.DecodeString(dValue)
	if err != nil {
		return "", fmt.Errorf("failed to decode private key seed: %w", err)
	}

	if len(privateKeySeed) != ed25519.SeedSize {
		return "", fmt.Errorf("invalid private key seed length: got %d, want %d", len(privateKeySeed), ed25519.SeedSize)
	}

	privateKey := ed25519.NewKeyFromSeed(privateKeySeed)

	// Sign the canonical representation
	signature := ed25519.Sign(privateKey, canonicalBytes)

	return base64.RawURLEncoding.EncodeToString(signature), nil
}

// determineWorkflowStatus determines the overall status of a workflow based on
// control-plane-stored execution VCs only (ignoring facts_source="request").
func (s *VCService) determineWorkflowStatus(executionVCs []types.ExecutionVC) string {
	storedVCs := filterStoredExecutionVCs(executionVCs)
	if len(storedVCs) == 0 {
		return string(types.ExecutionStatusPending)
	}

	hasRunning := false
	hasQueued := false
	hasPending := false
	hasFailed := false
	hasCancelled := false
	hasTimeout := false
	hasUnknown := false

	for _, vc := range storedVCs {
		normalized := types.NormalizeExecutionStatus(vc.Status)
		switch normalized {
		case string(types.ExecutionStatusFailed):
			hasFailed = true
		case string(types.ExecutionStatusCancelled):
			hasCancelled = true
		case string(types.ExecutionStatusTimeout):
			hasTimeout = true
		case string(types.ExecutionStatusRunning):
			hasRunning = true
		case string(types.ExecutionStatusQueued):
			hasQueued = true
		case string(types.ExecutionStatusPending):
			hasPending = true
		case string(types.ExecutionStatusUnknown):
			hasUnknown = true
		}
	}

	switch {
	case hasFailed:
		return string(types.ExecutionStatusFailed)
	case hasTimeout:
		return string(types.ExecutionStatusTimeout)
	case hasCancelled:
		return string(types.ExecutionStatusCancelled)
	case hasRunning:
		return string(types.ExecutionStatusRunning)
	case hasQueued:
		return string(types.ExecutionStatusQueued)
	case hasPending:
		return string(types.ExecutionStatusPending)
	case hasUnknown:
		return string(types.ExecutionStatusUnknown)
	default:
		return string(types.ExecutionStatusSucceeded)
	}
}

// countCompletedSteps counts the number of completed control-plane-stored execution VCs.
func (s *VCService) countCompletedSteps(executionVCs []types.ExecutionVC) int {
	count := 0
	for _, vc := range executionVCs {
		if isRequestSourcedExecutionVC(vc) {
			continue
		}
		if types.NormalizeExecutionStatus(vc.Status) == string(types.ExecutionStatusSucceeded) {
			count++
		}
	}
	return count
}
