package services

import (
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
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
			return s.generateExecutionVCFromRecord(bgCtx, rec, strings.TrimSpace(ctx.CallerDID), strings.TrimSpace(ctx.TargetDID), false)
		}
	}

	// Standalone / local non-routed call without a persisted execution row:
	// preserve legacy body-based resolution.
	execCtx := *ctx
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
		return nil, fmt.Errorf("failed to resolve caller DID: %w", err)
	}
	callerDID = callerIdentity.DID
	issuerIdentity := callerIdentity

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
		nil,
		inputData,
		outputData,
		status,
		errorMessage,
		durationMS,
	)
}

// generateExecutionVCFromRecord constructs (and for terminal runs, signs and
// persists) an execution receipt solely from the control plane's stored
// execution record. Never uses request-body facts.
func (s *VCService) generateExecutionVCFromRecord(
	goCtx context.Context,
	execRec *types.Execution,
	requestedCallerDID string,
	requestedTargetDID string,
	failOnEnsureErr bool,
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

	var (
		callerDID      string
		callerIdentity *types.DIDIdentity
		issuerIdentity *types.DIDIdentity
		targetIdentity *types.DIDIdentity
		targetFuncName string
		extraMetadata  map[string]interface{}
		err            error
	)

	if isExternalARD {
		cpDID, cpErr := s.didService.GetControlPlaneIssuerDID()
		if cpErr != nil {
			return nil, fmt.Errorf("failed to get control plane issuer DID for external ARD execution: %w", cpErr)
		}
		issuerIdentity, err = s.didService.ResolveDID(cpDID)
		if err != nil {
			return nil, fmt.Errorf("failed to resolve control plane issuer DID: %w", err)
		}

		callerDID = recordedCaller
		if callerDID != "" {
			if resolved, rErr := s.didService.ResolveDID(callerDID); rErr == nil && resolved != nil {
				callerIdentity = resolved
				callerDID = resolved.DID
			}
		}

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
				if failOnEnsureErr {
					return nil, fmt.Errorf("ensure agent DID for %s: %w", execRec.AgentNodeID, ensureErr)
				}
				logger.Logger.Warn().
					Err(ensureErr).
					Str("execution_id", execCtx.ExecutionID).
					Str("agent_node_id", execRec.AgentNodeID).
					Msg("Failed to ensure missing agent DID before execution VC issuance")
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

		callerDID = recordedCaller
		if callerDID != "" {
			if resolved, rErr := s.didService.ResolveDID(callerDID); rErr == nil && resolved != nil {
				callerIdentity = resolved
				callerDID = resolved.DID
			}
		}
		switch {
		case callerIdentity != nil && requireSigningKey(callerIdentity) == nil:
			issuerIdentity = callerIdentity
		case execCtx.AgentNodeDID != "":
			issuerIdentity, err = s.didService.ResolveDID(execCtx.AgentNodeDID)
			if err != nil {
				return nil, fmt.Errorf("failed to resolve issuer DID: %w", err)
			}
		case execRec.AgentNodeID != "":
			// EnsureAgentDID failed above and no usable signing DID exists.
			return nil, nil
		default:
			cpDID, cpErr := s.didService.GetControlPlaneIssuerDID()
			if cpErr != nil {
				return nil, fmt.Errorf("failed to get control plane issuer DID: %w", cpErr)
			}
			issuerIdentity, err = s.didService.ResolveDID(cpDID)
			if err != nil {
				return nil, fmt.Errorf("failed to resolve control plane issuer DID: %w", err)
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
	if subjectDID == "" {
		subjectDID = executionVC.CallerDID
	}
	if subjectDID == "" {
		subjectDID = executionVC.IssuerDID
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

	return s.generateExecutionVCFromRecord(ctx, execRec, "", "", true)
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

// CreateWorkflowVC creates a workflow-level VC that aggregates execution VCs.
func (s *VCService) CreateWorkflowVC(workflowID, sessionID string, executionVCIDs []string) (*types.WorkflowVC, error) {
	if !s.config.Enabled {
		return nil, fmt.Errorf("DID system is disabled")
	}

	// Derive start time from the first execution VC if available.
	startTime := time.Now()
	if len(executionVCIDs) > 0 {
		if firstVC, err := s.vcStorage.GetExecutionVC(executionVCIDs[0]); err == nil {
			startTime = firstVC.CreatedAt
		}
	}

	workflowVC := &types.WorkflowVC{
		WorkflowID:     workflowID,
		SessionID:      sessionID,
		ComponentVCs:   executionVCIDs,
		WorkflowVCID:   s.generateVCID(),
		Status:         string(types.ExecutionStatusSucceeded),
		StartTime:      startTime,
		EndTime:        &[]time.Time{time.Now()}[0],
		TotalSteps:     len(executionVCIDs),
		CompletedSteps: len(executionVCIDs),
		StorageURI:     "",
		DocumentSize:   0,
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

// signVC signs a VC document using the caller's private key.
func (s *VCService) signVC(vcDoc *types.VCDocument, callerIdentity *types.DIDIdentity) (string, error) {
	if err := requireSigningKey(callerIdentity); err != nil {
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
	if err := json.Unmarshal([]byte(callerIdentity.PrivateKeyJWK), &jwk); err != nil {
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

// generateWorkflowVCDocument creates a WorkflowVC document on-demand.
func (s *VCService) generateWorkflowVCDocument(workflowID string, executionVCs []types.ExecutionVC) (*types.WorkflowVC, error) {
	if !s.config.Enabled {
		return nil, fmt.Errorf("DID system is disabled")
	}

	// Determine workflow status based on execution VCs
	status := s.determineWorkflowStatus(executionVCs)

	// Extract component VC IDs
	componentVCIDs := make([]string, len(executionVCs))
	for i, vc := range executionVCs {
		componentVCIDs[i] = vc.VCID
	}

	// Determine session ID from first execution VC
	sessionID := ""
	if len(executionVCs) > 0 {
		sessionID = executionVCs[0].SessionID
	}

	// Calculate start and end times
	var startTime time.Time
	var endTime *time.Time
	if len(executionVCs) > 0 {
		startTime = executionVCs[0].CreatedAt
		latestTime := executionVCs[0].CreatedAt
		for _, vc := range executionVCs {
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

	// Get af server DID as issuer using dynamic resolution
	agentfieldServerID, err := s.didService.GetAgentFieldServerID()
	if err != nil {
		return nil, fmt.Errorf("failed to get af server ID: %w", err)
	}

	registry, err := s.didService.GetRegistry(agentfieldServerID)
	if err != nil {
		return nil, fmt.Errorf("failed to get af server DID: %w", err)
	}

	issuerDID := registry.RootDID
	if len(executionVCs) > 0 {
		issuerDID = executionVCs[0].IssuerDID
	}
	issuerIdentity, err := s.didService.ResolveDID(issuerDID)
	if err != nil || issuerIdentity == nil || issuerIdentity.PrivateKeyJWK == "" {
		// Historical execution issuers may be retired or public-only. The
		// active root signs the new wrapper without changing those executions.
		issuerDID = registry.RootDID
		issuerIdentity, err = s.didService.ResolveDID(issuerDID)
	}

	workflowVCDoc := s.createWorkflowVCDocument(workflowID, sessionID, componentVCIDs, status, startTime, endTime, issuerDID)

	// Sign the WorkflowVC
	if err != nil {
		return nil, fmt.Errorf("failed to resolve issuer DID: %w", err)
	}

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
		WorkflowVCID:   s.generateVCID(),
		Status:         status,
		StartTime:      startTime,
		EndTime:        endTime,
		TotalSteps:     len(executionVCs),
		CompletedSteps: s.countCompletedSteps(executionVCs),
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
func (s *VCService) createWorkflowVCDocument(workflowID, sessionID string, componentVCIDs []string, status string, startTime time.Time, endTime *time.Time, issuerDID string) *types.WorkflowVCDocument {
	vcID := s.generateVCID()

	credentialSubject := types.WorkflowVCCredentialSubject{
		WorkflowID:     workflowID,
		SessionID:      sessionID,
		ComponentVCIDs: componentVCIDs,
		TotalSteps:     len(componentVCIDs),
		CompletedSteps: len(componentVCIDs), // For now, assume all are completed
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

// determineWorkflowStatus determines the overall status of a workflow based on execution VCs.
func (s *VCService) determineWorkflowStatus(executionVCs []types.ExecutionVC) string {
	if len(executionVCs) == 0 {
		return string(types.ExecutionStatusPending)
	}

	hasRunning := false
	hasQueued := false
	hasPending := false
	hasFailed := false
	hasCancelled := false
	hasTimeout := false
	hasUnknown := false

	for _, vc := range executionVCs {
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

// countCompletedSteps counts the number of completed execution VCs.
func (s *VCService) countCompletedSteps(executionVCs []types.ExecutionVC) int {
	count := 0
	for _, vc := range executionVCs {
		if types.NormalizeExecutionStatus(vc.Status) == string(types.ExecutionStatusSucceeded) {
			count++
		}
	}
	return count
}
