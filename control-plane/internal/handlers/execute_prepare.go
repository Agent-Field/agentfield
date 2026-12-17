package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/internal/server/middleware"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/internal/utils"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"

	"github.com/gin-gonic/gin"
)

func (c *executionController) prepareExecution(ctx context.Context, ginCtx *gin.Context) (*preparedExecution, error) {
	return c.prepareExecutionWithAdmission(ctx, ginCtx, true)
}

func (c *executionController) prepareAsyncExecution(ctx context.Context, ginCtx *gin.Context) (*preparedExecution, error) {
	return c.prepareExecutionWithAdmissionAndStatus(ctx, ginCtx, true, types.ExecutionStatusQueued)
}

func (c *executionController) prepareExecutionWithAdmission(ctx context.Context, ginCtx *gin.Context, acquireSlot bool) (*preparedExecution, error) {
	return c.prepareExecutionWithAdmissionAndStatus(ctx, ginCtx, acquireSlot, types.ExecutionStatusRunning)
}

func (c *executionController) prepareExecutionWithAdmissionAndStatus(ctx context.Context, ginCtx *gin.Context, acquireSlot bool, initialStatus types.ExecutionStatus) (*preparedExecution, error) {
	targetParam := ginCtx.Param("target")
	var req ExecuteRequest
	if err := ginCtx.ShouldBindJSON(&req); err != nil {
		return nil, fmt.Errorf("invalid request body: %w", err)
	}
	return c.prepareExecutionForTargetWithAdmissionAndStatus(
		ctx,
		targetParam,
		req,
		readExecutionHeaders(ginCtx),
		middleware.GetVerifiedCallerDID(ginCtx),
		middleware.GetTargetDID(ginCtx),
		acquireSlot,
		initialStatus,
	)
}

func (c *executionController) prepareExecutionForTargetWithAdmission(ctx context.Context, targetParam string, req ExecuteRequest, headers executionHeaders, callerDID, targetDID string, acquireSlot bool) (*preparedExecution, error) {
	return c.prepareExecutionForTargetWithAdmissionAndStatus(ctx, targetParam, req, headers, callerDID, targetDID, acquireSlot, types.ExecutionStatusRunning)
}

func (c *executionController) prepareExecutionForTargetWithAdmissionAndStatus(ctx context.Context, targetParam string, req ExecuteRequest, headers executionHeaders, callerDID, targetDID string, acquireSlot bool, initialStatus types.ExecutionStatus) (*preparedExecution, error) {
	target, err := parseTarget(targetParam)
	if err != nil {
		return nil, fmt.Errorf("invalid target: %w", err)
	}

	// Allow empty input for skills/reasoners that take no parameters (issue #196).
	if req.Input == nil {
		req.Input = map[string]interface{}{}
	}
	if req.RunMetadata != nil && headers.parentExecutionID == nil {
		if _, err := applyRunMetadataInput(types.RunMetadata{}, *req.RunMetadata); err != nil {
			return nil, fmt.Errorf("invalid run_metadata: %w", err)
		}
		if _, err := normalizeRunMetadataActor(pointerValue(headers.actorID)); err != nil {
			return nil, fmt.Errorf("invalid run_metadata: %w", err)
		}
	}

	var (
		sanitizedWebhook *normalizedWebhookConfig
		webhookError     *string
	)

	if req.Webhook != nil {
		cfg, err := normalizeWebhookRequest(req.Webhook)
		if err != nil {
			errMsg := err.Error()
			webhookError = &errMsg
		} else if cfg != nil {
			sanitizedWebhook = cfg
		}
	}

	// Version-aware agent resolution:
	// 1. Try GetAgent (default unversioned agent, version='')
	// 2. If not found, fall back to ListAgentVersions and select via weighted round-robin
	var agent *types.AgentNode
	var routedVersion string

	agent, err = c.store.GetAgent(ctx, target.NodeID)
	if err != nil {
		// GetAgent returns error for "not found" — check if versioned agents exist
		versions, listErr := c.store.ListAgentVersions(ctx, target.NodeID)
		if listErr != nil || len(versions) == 0 {
			return nil, fmt.Errorf("agent '%s' not found", target.NodeID)
		}
		// Refuse calls to a suspended target before selecting a version so any
		// versioned node (even if currently unhealthy) fails with 403 agent_suspended.
		if suspErr := checkTargetSuspension(ctx, c.store, target.NodeID, versions[0]); suspErr != nil {
			return nil, suspErr
		}
		// Filter to healthy nodes; if none are healthy and holding is enabled, check if
		// any version is pending_approval so multi-version targets awaiting tag approval
		// enter the hold flow instead of 400. In reject mode, preserve pre-existing 400.
		agent, routedVersion = selectVersionedAgent(versions)
		if agent == nil && shouldHoldPendingApproval(headers) {
			for _, v := range versions {
				if v != nil && v.LifecycleStatus == types.AgentStatusPendingApproval {
					agent = v
					routedVersion = v.Version
					break
				}
			}
		}
		if agent == nil {
			return nil, fmt.Errorf("agent '%s' has no healthy versioned nodes", target.NodeID)
		}
	}

	// If the permission middleware deferred policy evaluation because the target was
	// pending_approval, and the target is no longer pending_approval (e.g. approved in
	// the window between middleware and handler), evaluate the policy now so calls can
	// never bypass authorization on the approval race.
	deferredChecked := false
	if headers.deferredPermissionCheck && agent.LifecycleStatus != types.AgentStatusPendingApproval {
		if err := c.evaluateDeferredPermission(ctx, headers, callerDID, targetDID, target, agent, req.Input); err != nil {
			return nil, err
		}
		deferredChecked = true
	}

	// Block calls to suspended target nodes (any version, reasoner, or skill)
	// before any further precondition check, replay, or execution persistence.
	if suspErr := checkTargetSuspension(ctx, c.store, target.NodeID, agent); suspErr != nil {
		return nil, suspErr
	}

	// Block calls from known suspended caller nodes (verified DID or parent execution context).
	if suspErr := checkCallerSuspension(ctx, c.store, callerDID, headers.parentExecutionID, req.Context); suspErr != nil {
		return nil, suspErr
	}

	// Handle agents that are pending tag approval: either reject immediately (reject policy or
	// per-request X-AgentField-Pending-Approval: reject header) or hold in waiting status.
	holdingForApproval := false
	if agent.LifecycleStatus == types.AgentStatusPendingApproval {
		if !shouldHoldPendingApproval(headers) {
			if headers.deferredPermissionCheck {
				c.publishDeferredPendingApprovalDenial(ctx, headers, callerDID, targetDID, target)
			}
			return nil, &executionPreconditionError{
				code:      http.StatusServiceUnavailable,
				message:   fmt.Sprintf("agent node '%s' is awaiting tag approval and cannot execute", target.NodeID),
				category:  ErrorCategoryAgentError,
				errorCode: "agent_pending_approval",
			}
		}
		holdingForApproval = true
	}

	if agent.DeploymentType == "" && agent.Metadata.Custom != nil {
		if v, ok := agent.Metadata.Custom["serverless"]; ok && fmt.Sprint(v) == "true" {
			agent.DeploymentType = "serverless"
		}
	}

	// Reject a call to a node we already know is down BEFORE the execution
	// record is created. Dispatching into a dead node would persist a row and
	// then fail it, charging the caller for a failed execution when nothing
	// was ever attempted. See execute_agent_restart.go.
	//
	// Pending-approval nodes are exempt because the agent SDK has not started
	// its heartbeat loop yet while awaiting approval.
	// Serverless nodes are exempt: they have no heartbeat loop and the health
	// monitor never polls them, so the presence sweep marks every serverless
	// node inactive shortly after registration — their recorded health says
	// nothing about whether an invocation would succeed. Replay requests are
	// also exempt: a replay hit is served from the recorded run without ever
	// contacting the agent, so the node being down must not reject it (a
	// replay miss simply dials and fails exactly as it did before this gate).
	if !holdingForApproval && agent.DeploymentType != "serverless" && strings.TrimSpace(headers.replaySourceRunID) == "" && !agenturl.HasInstances(agent.ID) {
		if agentIsDraining(agent) {
			agent, err = c.waitForDrainingAgent(ctx, agent, target.NodeID)
			if err != nil {
				return nil, err
			}
			if suspErr := checkTargetSuspension(ctx, c.store, target.NodeID, agent); suspErr != nil {
				return nil, suspErr
			}
		}
		if err := ensureAgentDispatchable(agent, target.NodeID); err != nil {
			return nil, err
		}
	}

	if agent.DeploymentType == "serverless" && (agent.InvocationURL == nil || *agent.InvocationURL == "") {
		endpoint, err := agenturl.ForNode(agent.ID, agent.BaseURL, "execute")
		if err != nil {
			return nil, err
		}
		invocationURL := endpoint.String()
		agent.InvocationURL = &invocationURL
	}

	targetType, err := determineTargetType(agent, target.TargetName)
	if err != nil {
		return nil, err
	}
	target.TargetType = targetType
	if _, err := checkedAgentURL(agent, target); err != nil {
		return nil, err
	}

	storedPayload, err := json.Marshal(buildClientPayload(req))
	if err != nil {
		return nil, fmt.Errorf("encode execution payload: %w", err)
	}

	hit, err := c.findReplayHit(ctx, headers, target, storedPayload)
	if err != nil {
		return nil, err
	}
	// Replay hits are completed inline and never contact the target agent or wait for approval.
	if hit != nil {
		holdingForApproval = false
		initialStatus = types.ExecutionStatusRunning
	}

	// If the permission middleware deferred evaluation and this call will NOT be held
	// (for example, a replay hit cleared holdingForApproval), evaluate policy before
	// persisting or serving anything.
	if !holdingForApproval && headers.deferredPermissionCheck && !deferredChecked {
		if err := c.evaluateDeferredPermission(ctx, headers, callerDID, targetDID, target, agent, req.Input); err != nil {
			return nil, err
		}
		deferredChecked = true
	}

	// Enforce hold store availability and per-agent / global hold queue caps before creating
	// any execution record. Authoritative atomic cap enforcement happens inside
	// CreateExecutionWithPendingApprovalCall; the pre-check below is a fast path.
	var (
		authCfg       config.AuthorizationConfig
		waitTimeout   time.Duration
		maxPerAgent   int
		maxTotal      int
		holdStore     storage.PendingApprovalCallStore
		requestedSync = initialStatus == types.ExecutionStatusRunning
	)
	if holdingForApproval {
		var hasHoldStore bool
		holdStore, hasHoldStore = c.store.(storage.PendingApprovalCallStore)
		if !hasHoldStore {
			// Store does not support durable holds; fall back to the pre-existing 503 behavior.
			if headers.deferredPermissionCheck {
				c.publishDeferredPendingApprovalDenial(ctx, headers, callerDID, targetDID, target)
			}
			return nil, &executionPreconditionError{
				code:      http.StatusServiceUnavailable,
				message:   fmt.Sprintf("agent node '%s' is awaiting tag approval and cannot execute", target.NodeID),
				category:  ErrorCategoryAgentError,
				errorCode: "agent_pending_approval",
			}
		}
		authCfg = GetPendingApprovalConfig()
		waitTimeout = authCfg.EffectivePendingApprovalWaitTimeout()
		maxPerAgent = authCfg.EffectiveMaxPendingApprovalCallsPerAgent()
		maxTotal = authCfg.EffectiveMaxPendingApprovalCallsTotal()

		cnt, cntErr := holdStore.CountActivePendingApprovalCalls(ctx, agent.ID)
		if cntErr != nil {
			return nil, fmt.Errorf("check pending approval queue cap: %w", cntErr)
		}
		if cnt >= maxPerAgent {
			return nil, &executionPreconditionError{
				code:       http.StatusServiceUnavailable,
				message:    fmt.Sprintf("pending approval hold queue for agent '%s' is full (%d/%d); retry later", agent.ID, cnt, maxPerAgent),
				category:   ErrorCategoryConcurrencyLimit,
				errorCode:  "agent_approval_queue_full",
				nodeID:     agent.ID,
				retryAfter: 5,
			}
		}
		totalCnt, totalErr := holdStore.CountTotalActivePendingApprovalCalls(ctx)
		if totalErr != nil {
			return nil, fmt.Errorf("check global pending approval queue cap: %w", totalErr)
		}
		if totalCnt >= maxTotal {
			return nil, &executionPreconditionError{
				code:       http.StatusServiceUnavailable,
				message:    fmt.Sprintf("global pending approval hold queue is full (%d/%d); retry later", totalCnt, maxTotal),
				category:   ErrorCategoryConcurrencyLimit,
				errorCode:  "agent_approval_queue_full",
				nodeID:     agent.ID,
				retryAfter: 5,
			}
		}
		initialStatus = types.ExecutionStatusWaiting
	}

	runID := headers.runID
	if runID == "" {
		runID = utils.GenerateRunID()
	}

	llmEndpoint := extractRequestedLLMEndpoint(req)
	slotAcquired := false
	slotTransferred := false
	if acquireSlot && hit == nil && !holdingForApproval {
		if err := CheckExecutionPreconditions(target.NodeID, llmEndpoint); err != nil {
			logger.Logger.Warn().
				Str("node_id", target.NodeID).
				Str("error_category", string(classifyExecutionError(err))).
				Str("run_id", runID).
				Msg("execution rejected by admission gate")
			return nil, err
		}
		slotAcquired = true
		defer func() {
			// Gin recovers handler panics. Do not strand a slot when persistence or
			// another preparation dependency panics before a plan takes ownership.
			if slotAcquired && !slotTransferred {
				ReleaseExecutionSlot(target.NodeID)
			}
		}()
	}

	executionID := utils.GenerateExecutionID()
	now := time.Now().UTC()

	var statusReason *string
	if holdingForApproval {
		statusReason = pointerString(types.ExecutionReasonWaitingForAgentApproval)
	}

	exec := &types.Execution{
		ExecutionID:       executionID,
		RunID:             runID,
		ParentExecutionID: headers.parentExecutionID,
		AgentNodeID:       agent.ID,
		InstanceID:        agent.InstanceID,
		ReasonerID:        target.TargetName,
		NodeID:            target.NodeID,
		CallerDID:         strings.TrimSpace(callerDID),
		Status:            initialStatus,
		StatusReason:      statusReason,
		InputPayload:      json.RawMessage(storedPayload),
		StartedAt:         now,
		CreatedAt:         now,
		UpdatedAt:         now,
	}

	if hit == nil && !holdingForApproval {
		instance, endpoint, assignErr := agenturl.AssignExecution(ctx, exec)
		if assignErr != nil {
			return nil, assignErr
		}
		exec.InstanceID = instance
		if endpoint != "" {
			copyAgent := *agent
			copyAgent.BaseURL = endpoint
			agent = &copyAgent
		}
		defer func() {
			if !slotTransferred {
				agenturl.ReleaseAssignment(ctx, exec.AgentNodeID, exec.ExecutionID)
			}
		}()
	}
	agentPayload := make(map[string]interface{}, len(req.Input))
	for key, value := range req.Input {
		agentPayload[key] = value
	}

	var agentPayloadBytes []byte
	if agent.DeploymentType == "serverless" {
		agentPayloadBytes, err = json.Marshal(buildServerlessPayload(target, exec, headers, agentPayload))
	} else {
		agentPayloadBytes, err = json.Marshal(agentPayload)
	}
	if err != nil {
		return nil, fmt.Errorf("encode agent payload: %w", err)
	}

	inputURI := c.savePayload(ctx, storedPayload)
	exec.InputURI = inputURI

	if headers.sessionID != nil {
		exec.SessionID = headers.sessionID
	}
	if headers.actorID != nil {
		exec.ActorID = headers.actorID
	}

	// A nested execution inherits the run's owner. Check a root's claim
	// before writing its execution and use only the caller-supplied run ID.
	owners, _ := c.store.(runOwnerSetter)
	claimsOwner := owners != nil && headers.runOwner != "" && headers.parentExecutionID == nil
	if claimsOwner {
		if err := runOwnerPolicy.Load().Check(headers.runOwner, headers.runOwnerProof, nodelink.ScopeOwn, headers.runID); err != nil {
			return nil, err
		}
	}
	var holdExpiresAt time.Time
	if holdingForApproval {
		holdExpiresAt = now.Add(waitTimeout)
		holdKind := headers.pendingApprovalKind
		if holdKind == "" {
			holdKind = types.PendingApprovalCallKindExecute
		}
		execMode := "async"
		if requestedSync {
			execMode = "sync"
		}
		hold := &types.PendingApprovalCall{
			ExecutionID:             exec.ExecutionID,
			AgentNodeID:             agent.ID,
			Kind:                    holdKind,
			State:                   types.PendingApprovalCallStateHeld,
			CallerDID:               callerDID,
			TargetDID:               targetDID,
			TargetType:              targetType,
			ExecutionMode:           execMode,
			RoutedVersion:           routedVersion,
			ReplaySourceRunID:       headers.replaySourceRunID,
			ReplayBeforeExecutionID: headers.replayBeforeExecutionID,
			ReplayMode:              headers.replayMode,
			HeldAt:                  now,
			ExpiresAt:               holdExpiresAt,
		}
		if err := holdStore.CreateExecutionWithPendingApprovalCall(ctx, exec, hold, maxPerAgent, maxTotal); err != nil {
			if errors.Is(err, storage.ErrPendingApprovalAgentCapExceeded) {
				return nil, &executionPreconditionError{
					code:       http.StatusServiceUnavailable,
					message:    fmt.Sprintf("pending approval hold queue for agent '%s' is full (cap %d); retry later", agent.ID, maxPerAgent),
					category:   ErrorCategoryConcurrencyLimit,
					errorCode:  "agent_approval_queue_full",
					nodeID:     agent.ID,
					retryAfter: 5,
				}
			}
			if errors.Is(err, storage.ErrPendingApprovalTotalCapExceeded) {
				return nil, &executionPreconditionError{
					code:       http.StatusServiceUnavailable,
					message:    fmt.Sprintf("global pending approval hold queue is full (cap %d); retry later", maxTotal),
					category:   ErrorCategoryConcurrencyLimit,
					errorCode:  "agent_approval_queue_full",
					nodeID:     agent.ID,
					retryAfter: 5,
				}
			}
			return nil, fmt.Errorf("persist pending approval hold: %w", err)
		}
	} else {
		if err := c.store.CreateExecutionRecord(ctx, exec); err != nil {
			return nil, fmt.Errorf("create execution record: %w", err)
		}
	}
	// The node that started a run owns it. Only a root records it: a nested
	// call joins its parent's run, which already has its owner, and the
	// first owner wins anyway (storage/relay.go).
	if claimsOwner {
		if err := owners.SetRunOwner(ctx, runID, headers.runOwner); err != nil {
			logger.Logger.Warn().Err(err).Str("run_id", runID).Msg("failed to record the run's owner")
		}
	}
	if headers.parentExecutionID == nil && req.RunMetadata != nil {
		c.persistExecuteRunMetadata(ctx, runID, *req.RunMetadata, headers.actorID)
	}

	var webhookRegistered bool
	if sanitizedWebhook != nil && webhookError == nil {
		registration := &types.ExecutionWebhook{
			ExecutionID:   executionID,
			URL:           sanitizedWebhook.URL,
			Headers:       sanitizedWebhook.Headers,
			Status:        types.ExecutionWebhookStatusPending,
			AttemptCount:  0,
			NextAttemptAt: pointerTime(now),
		}
		if sanitizedWebhook.Secret != nil {
			registration.Secret = sanitizedWebhook.Secret
		}
		if err := c.store.RegisterExecutionWebhook(ctx, registration); err != nil {
			logger.Logger.Error().Err(err).Str("execution_id", executionID).Msg("failed to register execution webhook")
			errMsg := err.Error()
			webhookError = &errMsg
		} else {
			webhookRegistered = true
			exec.WebhookRegistered = true
		}
	}

	if !webhookRegistered {
		exec.WebhookRegistered = false
	}

	c.ensureWorkflowExecutionRecord(ctx, exec, target, storedPayload)
	recordExecutionDIDs(exec.ExecutionID, callerDID, targetDID)

	if holdingForApproval {
		pendingTags := services.CollectAllProposedTags(agent)
		waitingReason := types.ExecutionReasonWaitingForAgentApproval
		waitingStatus := types.ExecutionStatusWaiting
		eventPayload, _ := json.Marshal(map[string]interface{}{
			"status_reason":  waitingReason,
			"wait_kind":      "agent_approval",
			"target_node_id": agent.ID,
			"pending_tags":   pendingTags,
			"expires_at":     holdExpiresAt.Format(time.RFC3339),
		})
		_ = c.store.StoreWorkflowExecutionEvent(ctx, &types.WorkflowExecutionEvent{
			ExecutionID:  exec.ExecutionID,
			WorkflowID:   exec.RunID,
			RunID:        &exec.RunID,
			EventType:    "execution.waiting",
			Status:       &waitingStatus,
			StatusReason: &waitingReason,
			Payload:      eventPayload,
			EmittedAt:    now,
		})
		busData := map[string]interface{}{
			"status_reason":  waitingReason,
			"wait_kind":      "agent_approval",
			"target_node_id": agent.ID,
			"pending_tags":   pendingTags,
			"expires_at":     holdExpiresAt.Format(time.RFC3339),
		}
		if callerDID != "" {
			busData["caller_did"] = callerDID
		}
		if targetDID != "" {
			busData["target_did"] = targetDID
		}
		if bus := c.store.GetExecutionEventBus(); bus != nil && bus != events.GlobalExecutionEventBus {
			bus.Publish(events.ExecutionEvent{
				Type:        events.ExecutionWaiting,
				ExecutionID: exec.ExecutionID,
				WorkflowID:  exec.RunID,
				AgentNodeID: exec.AgentNodeID,
				Status:      types.ExecutionStatusWaiting,
				Timestamp:   now,
				Data:        busData,
			})
		}
		events.PublishExecutionWaiting(exec.ExecutionID, exec.RunID, exec.AgentNodeID, busData)

		// TOCTOU post-insert re-check: if the agent left pending_approval while we
		// were persisting the hold row, trigger settlement immediately so the call
		// is never stranded.
		c.recheckPendingApprovalTOCTOU(ctx, agent.ID)
	}

	plan := &preparedExecution{
		exec:                    exec,
		requestBody:             agentPayloadBytes,
		agent:                   agent,
		target:                  target,
		targetType:              targetType,
		llmEndpoint:             llmEndpoint,
		slotHeld:                slotAcquired,
		webhookRegistered:       webhookRegistered,
		webhookError:            webhookError,
		callerDID:               callerDID,
		targetDID:               targetDID,
		routedVersion:           routedVersion,
		replaySourceRunID:       headers.replaySourceRunID,
		replayBeforeExecutionID: headers.replayBeforeExecutionID,
		replayMode:              headers.replayMode,
		replayHit:               hit,
		heldForApproval:         holdingForApproval,
	}
	slotTransferred = true
	return plan, nil
}

func shouldHoldPendingApproval(headers executionHeaders) bool {
	if strings.EqualFold(strings.TrimSpace(headers.pendingApprovalHeader), "reject") {
		return false
	}
	return GetPendingApprovalConfig().HoldPendingApprovalEnabled()
}

func (c *executionController) resolveDeferredAccessEvaluator(headers executionHeaders) *services.AccessEvaluator {
	if headers.deferredAccessEvaluator != nil {
		return headers.deferredAccessEvaluator
	}
	if mgr := GetApprovalHoldManager(); mgr != nil && mgr.authConfig.Enabled && mgr.accessEvaluator != nil {
		return mgr.accessEvaluator
	}
	return nil
}

func (c *executionController) evaluateDeferredPermission(
	ctx context.Context,
	headers executionHeaders,
	callerDID, targetDID string,
	target *parsedTarget,
	agent *types.AgentNode,
	input map[string]interface{},
) error {
	eval := c.resolveDeferredAccessEvaluator(headers)
	if eval == nil {
		// Fail closed if the middleware deferred evaluation but no evaluator is available.
		return &executionPreconditionError{
			code:      http.StatusForbidden,
			message:   "Unable to evaluate deferred access policy",
			category:  ErrorCategoryAgentError,
			errorCode: "access_denied",
		}
	}
	workflowID := headers.workflowIDHeader
	if workflowID == "" {
		workflowID = headers.runID
	}
	outcome := eval.EvaluateCall(ctx, services.CallAuthInput{
		CallerDID:         callerDID,
		ParentExecutionID: pointerValue(headers.parentExecutionID),
		TargetAgent:       agent,
		TargetAgentID:     target.NodeID,
		TargetDID:         targetDID,
		FunctionName:      target.TargetName,
		InputParams:       input,
		ExecutionID:       headers.executionIDHeader,
		WorkflowID:        workflowID,
	})
	if !outcome.Allowed {
		status := outcome.HTTPStatus
		if status == 0 {
			status = http.StatusForbidden
		}
		errCode := outcome.ErrorCode
		if errCode == "" {
			errCode = "access_denied"
		}
		msg := outcome.Message
		if msg == "" {
			msg = "Access denied by policy"
		}
		return &executionPreconditionError{
			code:      status,
			message:   msg,
			category:  ErrorCategoryAgentError,
			errorCode: errCode,
			nodeID:    outcome.NodeID,
		}
	}
	return nil
}

func (c *executionController) publishDeferredPendingApprovalDenial(
	ctx context.Context,
	headers executionHeaders,
	callerDID, targetDID string,
	target *parsedTarget,
) {
	eval := c.resolveDeferredAccessEvaluator(headers)
	if eval == nil {
		return
	}
	workflowID := headers.workflowIDHeader
	if workflowID == "" {
		workflowID = headers.runID
	}
	eval.PublishHoldTerminalDenial(ctx, services.CallAuthInput{
		CallerDID:         callerDID,
		ParentExecutionID: pointerValue(headers.parentExecutionID),
		TargetAgentID:     target.NodeID,
		TargetDID:         targetDID,
		FunctionName:      target.TargetName,
		ExecutionID:       headers.executionIDHeader,
		WorkflowID:        workflowID,
	}, "agent_pending_approval")
}

func (c *executionController) recheckPendingApprovalTOCTOU(ctx context.Context, agentID string) {
	mgr := GetApprovalHoldManager()
	if mgr == nil {
		return
	}
	refreshed, err := c.store.GetAgent(ctx, agentID)
	if err != nil || refreshed == nil {
		if versions, listErr := c.store.ListAgentVersions(ctx, agentID); listErr == nil && len(versions) > 0 {
			allPending := true
			for _, v := range versions {
				if v != nil && v.LifecycleStatus != types.AgentStatusPendingApproval {
					allPending = false
					break
				}
			}
			if !allPending {
				mgr.NotifyApproved(agentID)
			}
			return
		}
		mgr.NotifyApproved(agentID)
		return
	}
	if refreshed.LifecycleStatus != types.AgentStatusPendingApproval || refreshed.Suspension != nil {
		mgr.NotifyApproved(agentID)
	}
}

// buildClientPayload builds the blob persisted as executions.input_payload,
// which canonicalReplayPayload then hashes into the replay dedupe key.
//
// Only input and context belong in it. run_metadata is deliberately excluded:
// it names the run for humans and has no bearing on what the reasoner is asked
// to compute, so two executes that differ only in run_metadata must still
// replay-match each other. Adding a field here changes the dedupe key for every
// caller and silently turns existing replay hits into misses.
func buildClientPayload(req ExecuteRequest) map[string]interface{} {
	payload := map[string]interface{}{
		"input": req.Input,
	}
	if len(req.Context) > 0 {
		payload["context"] = req.Context
	}
	return payload
}

// persistExecuteRunMetadata stores the run_metadata a root execute carried, by
// merging it into the run's "run" namespace. Best effort on purpose: an execute
// must not fail because a display name could not be recorded, so a failure is
// logged and swallowed — the same contract persistRestartRunMetadata uses for
// the lineage seed. Callers must have already checked that this is a root
// execute; only the run root establishes run identity.
func (c *executionController) persistExecuteRunMetadata(ctx context.Context, runID string, input RunMetadataInput, actorID *string) {
	writer, ok := c.store.(workflowRunMetadataWriter)
	if !ok {
		return
	}
	actor, err := normalizeRunMetadataActor(pointerValue(actorID))
	if err != nil {
		logger.Logger.Warn().Err(err).Str("run_id", runID).Msg("failed to persist execute run metadata")
		return
	}
	if err := writer.UpdateWorkflowRunMetadata(ctx, runID, func(namespaces map[string]json.RawMessage) error {
		current := types.RunMetadata{}
		if raw := namespaces[types.RunMetadataNamespace]; raw != nil {
			_ = json.Unmarshal(raw, &current)
		}
		merged, err := applyRunMetadataInput(current, input)
		if err != nil {
			return err
		}
		merged.SetBy = actor
		merged.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
		namespaces[types.RunMetadataNamespace], err = json.Marshal(merged)
		return err
	}); err != nil {
		logger.Logger.Warn().Err(err).Str("run_id", runID).Msg("failed to persist execute run metadata")
	}
}

func pointerValue(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}

// findReplayHit returns a previously-succeeded child output to reuse for the
// current app.call, or nil to run it normally. Only child executions (those with
// a parent) are eligible — the restarted root always re-runs.
//
// Matching is keyed solely on (node id, reasoner id, canonical input+context);
// among matches the earliest-started succeeded source execution wins. This is
// intentionally position- and ordering-agnostic, so two calls to the same
// reasoner with identical input+context within a run will both reuse the first
// source result. That is correct for deterministic graphs; callers that need a
// distinct result per identical call should vary the input/context or restart
// with reuse=none.
func (c *executionController) findReplayHit(ctx context.Context, headers executionHeaders, target *parsedTarget, storedPayload []byte) (*replayHit, error) {
	if target == nil || headers.parentExecutionID == nil {
		return nil, nil
	}
	sourceRunID := strings.TrimSpace(headers.replaySourceRunID)
	if sourceRunID == "" {
		return nil, nil
	}
	mode := strings.TrimSpace(headers.replayMode)
	if mode == "" {
		mode = "succeeded-before"
	}
	if mode == "none" {
		return nil, nil
	}
	if mode != "succeeded-before" && mode != "all-succeeded" {
		return nil, fmt.Errorf("unsupported replay mode %q", mode)
	}

	executions, err := c.store.QueryExecutionRecords(ctx, types.ExecutionFilter{
		RunID:          &sourceRunID,
		SortBy:         "started_at",
		SortDescending: false,
	})
	if err != nil {
		return nil, fmt.Errorf("query replay source run: %w", err)
	}
	if len(executions) == 0 {
		return nil, nil
	}

	var beforeTime *time.Time
	if mode == "succeeded-before" && strings.TrimSpace(headers.replayBeforeExecutionID) != "" {
		for _, exec := range executions {
			if exec != nil && exec.ExecutionID == headers.replayBeforeExecutionID {
				t := exec.StartedAt
				beforeTime = &t
				break
			}
		}
		if beforeTime == nil {
			return nil, nil
		}
	}

	newKey, ok := canonicalReplayPayload(storedPayload)
	if !ok {
		return nil, nil
	}
	for _, exec := range executions {
		if exec == nil {
			continue
		}
		if beforeTime != nil && !exec.StartedAt.Before(*beforeTime) {
			continue
		}
		if exec.Status != types.ExecutionStatusSucceeded {
			continue
		}
		if exec.NodeID != target.NodeID || exec.ReasonerID != target.TargetName {
			continue
		}
		if len(exec.ResultPayload) == 0 {
			continue
		}
		oldKey, oldOK := canonicalReplayPayload(exec.InputPayload)
		if !oldOK || oldKey != newKey {
			continue
		}
		return &replayHit{
			SourceExecutionID: exec.ExecutionID,
			SourceRunID:       exec.RunID,
			Result:            json.RawMessage(cloneBytes(exec.ResultPayload)),
		}, nil
	}
	return nil, nil
}

func canonicalReplayPayload(raw []byte) (string, bool) {
	if len(raw) == 0 {
		return "", false
	}
	var v interface{}
	if err := json.Unmarshal(raw, &v); err != nil {
		return "", false
	}
	encoded, err := json.Marshal(v)
	if err != nil {
		return "", false
	}
	return string(encoded), true
}

func (c *executionController) completeReplayHit(ctx context.Context, plan *preparedExecution) error {
	if plan == nil || plan.exec == nil || plan.replayHit == nil {
		return fmt.Errorf("missing replay execution plan")
	}
	reason := "replayed_from_execution:" + plan.replayHit.SourceExecutionID
	now := time.Now().UTC()
	duration := int64(0)
	result := cloneBytes(plan.replayHit.Result)
	resultURI := c.savePayload(ctx, result)

	updated, err := c.store.UpdateExecutionRecord(ctx, plan.exec.ExecutionID, func(current *types.Execution) (*types.Execution, error) {
		if current == nil {
			return nil, fmt.Errorf("execution %s not found", plan.exec.ExecutionID)
		}
		current.Status = types.ExecutionStatusSucceeded
		current.StatusReason = &reason
		current.ResultPayload = json.RawMessage(result)
		current.ResultURI = resultURI
		current.ErrorMessage = nil
		current.CompletedAt = &now
		current.DurationMS = &duration
		current.UpdatedAt = now
		return current, nil
	})
	if err != nil {
		return err
	}

	c.updateWorkflowExecutionFinalState(ctx, plan.exec.ExecutionID, types.ExecutionStatusSucceeded, result, 0, nil)
	c.updateWorkflowExecutionStatus(ctx, plan.exec.ExecutionID, types.ExecutionStatusSucceeded, &reason)
	if plan.webhookRegistered || (updated != nil && updated.WebhookRegistered) {
		c.triggerWebhook(plan.exec.ExecutionID)
	}

	eventData := map[string]interface{}{
		"target_type":       plan.targetType,
		"execution_mode":    plan.executionMode,
		"transition_source": "replay",
		"replay": map[string]interface{}{
			"source_execution_id": plan.replayHit.SourceExecutionID,
			"source_run_id":       plan.replayHit.SourceRunID,
		},
	}
	attachPlanDIDs(eventData, plan)
	if !c.redactPayloads {
		eventData["result"] = decodeJSON(result)
		if inputPayload := decodeJSON(plan.exec.InputPayload); inputPayload != nil {
			eventData["input"] = inputPayload
		}
	}
	c.publishExecutionEventWithReasonerInfo(updated, string(types.ExecutionStatusSucceeded), eventData, plan.agent, &plan.target.TargetName)
	return nil
}

func extractRequestedLLMEndpoint(req ExecuteRequest) string {
	for _, key := range []string{"llm_endpoint", "llm_backend", "backend", "provider", "model_provider"} {
		if value, ok := req.Context[key]; ok {
			if endpoint := strings.TrimSpace(fmt.Sprint(value)); endpoint != "" {
				return endpoint
			}
		}
	}
	return ""
}
