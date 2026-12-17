package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time" // Added for time.Now()

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/internal/server/middleware"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/internal/utils" // Added for ID generation
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"      // Added for new types

	"github.com/gin-gonic/gin"
)

// ExecuteReasonerRequest represents a request to execute a reasoner
type ExecuteReasonerRequest struct {
	Input   map[string]interface{} `json:"input"`
	Context map[string]interface{} `json:"context,omitempty"`
}

// legacyPersistTimeout bounds the final writes of a legacy call.
const legacyPersistTimeout = 5 * time.Second

// legacyPersistContext returns the context for the final writes of a legacy
// call. It keeps the request's values but not its cancellation: a caller that
// hangs up after dispatch must not leave the execution running with no
// completion time.
func legacyPersistContext(ctx context.Context) (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.WithoutCancel(ctx), legacyPersistTimeout)
}

func persistWorkflowExecution(ctx context.Context, storageProvider storage.StorageProvider, execution *types.WorkflowExecution) {
	persistCtx, cancel := legacyPersistContext(ctx)
	defer cancel()
	if err := storageProvider.StoreWorkflowExecution(persistCtx, execution); err != nil {
		logger.Logger.Error().
			Err(err).
			Str("execution_id", execution.ExecutionID).
			Msg("failed to persist workflow execution state")
	}
	finalizeLegacyExecutionRecord(persistCtx, storageProvider, execution)
}

// persistLegacyAcknowledgement records a legacy call the agent answered with
// HTTP 202. The reasoner is still running in the background and its status
// callback or workflow event completes the execution later, so neither row
// is made terminal here.
func persistLegacyAcknowledgement(ctx context.Context, storageProvider storage.StorageProvider, execution *types.WorkflowExecution) {
	persistCtx, cancel := legacyPersistContext(ctx)
	defer cancel()
	if err := storageProvider.StoreWorkflowExecution(persistCtx, execution); err != nil {
		logger.Logger.Error().
			Err(err).
			Str("execution_id", execution.ExecutionID).
			Msg("failed to persist workflow execution state")
		return
	}

	// A callback that landed before the 202 found no workflow row to update.
	// Copy its outcome over now, so the row just written is not left running.
	current, err := storageProvider.GetExecutionRecord(persistCtx, execution.ExecutionID)
	if err != nil || current == nil || !types.IsTerminalExecutionStatus(current.Status) {
		return
	}
	if err := storageProvider.UpdateWorkflowExecution(persistCtx, execution.ExecutionID, func(wf *types.WorkflowExecution) (*types.WorkflowExecution, error) {
		if wf == nil {
			return nil, fmt.Errorf("workflow execution %s not found", execution.ExecutionID)
		}
		if types.IsTerminalExecutionStatus(wf.Status) {
			return wf, nil
		}
		wf.Status = current.Status
		wf.StatusReason = current.StatusReason
		wf.ErrorMessage = current.ErrorMessage
		wf.OutputData = current.ResultPayload
		wf.OutputSize = len(current.ResultPayload)
		wf.CompletedAt = current.CompletedAt
		wf.DurationMS = current.DurationMS
		wf.UpdatedAt = time.Now()
		return wf, nil
	}); err != nil {
		logger.Logger.Warn().
			Err(err).
			Str("execution_id", execution.ExecutionID).
			Msg("failed to sync workflow execution with an early status callback")
	}
}

// createLegacyExecutionRecord writes the executions row for a legacy
// /reasoners or /skills call before it is dispatched, so the agent's
// status callback (POST /api/v1/executions/:id/status) finds it.
func createLegacyExecutionRecord(ctx context.Context, storageProvider storage.StorageProvider, wfExec *types.WorkflowExecution, callerDID string) error {
	exec := &types.Execution{
		ExecutionID:       wfExec.ExecutionID,
		RunID:             wfExec.WorkflowID,
		ParentExecutionID: wfExec.ParentExecutionID,
		AgentNodeID:       wfExec.AgentNodeID,
		ReasonerID:        wfExec.ReasonerID,
		NodeID:            wfExec.AgentNodeID,
		CallerDID:         strings.TrimSpace(callerDID),
		Status:            string(types.ExecutionStatusRunning),
		InputPayload:      json.RawMessage(wfExec.InputData),
		SessionID:         wfExec.SessionID,
		ActorID:           wfExec.ActorID,
		StartedAt:         wfExec.StartedAt,
		CreatedAt:         wfExec.CreatedAt,
		UpdatedAt:         wfExec.UpdatedAt,
	}
	if err := storageProvider.CreateExecutionRecord(ctx, exec); err != nil {
		logger.Logger.Error().
			Err(err).
			Str("execution_id", wfExec.ExecutionID).
			Msg("failed to create execution record for legacy call")
		return err
	}
	return nil
}

// finalizeLegacyExecutionRecord copies the outcome of a legacy call onto its
// executions row, unless the agent's own status callback already made it terminal.
func finalizeLegacyExecutionRecord(ctx context.Context, storageProvider storage.StorageProvider, wfExec *types.WorkflowExecution) {
	_, err := storageProvider.UpdateExecutionRecord(ctx, wfExec.ExecutionID, func(current *types.Execution) (*types.Execution, error) {
		if current == nil || types.IsTerminalExecutionStatus(current.Status) {
			// Returning nil leaves the row as it is.
			return nil, nil
		}
		current.Status = wfExec.Status
		current.ErrorMessage = wfExec.ErrorMessage
		current.ResultPayload = wfExec.OutputData
		current.CompletedAt = wfExec.CompletedAt
		current.DurationMS = wfExec.DurationMS
		current.UpdatedAt = time.Now()
		return current, nil
	})
	if err != nil {
		logger.Logger.Warn().
			Err(err).
			Str("execution_id", wfExec.ExecutionID).
			Msg("failed to finalize execution record for legacy call")
	}
}

// ExecuteReasonerResponse represents the response from executing a reasoner
type ExecuteReasonerResponse struct {
	Result    interface{} `json:"result"`
	NodeID    string      `json:"node_id"`
	Duration  int64       `json:"duration_ms"`
	Timestamp string      `json:"timestamp"`
}

// ExecuteReasonerHandler handles execution of reasoners with full tracking
func ExecuteReasonerHandler(storageProvider storage.StorageProvider) gin.HandlerFunc {
	client := agenturl.NewClient(0)
	var watchedRuns sync.Map
	return func(c *gin.Context) {
		ctx := c.Request.Context()
		startTime := time.Now()

		// Generate AgentField Request ID
		agentfieldRequestID := utils.GenerateAgentFieldRequestID()

		// Extract headers
		workflowID := c.GetHeader("X-Workflow-ID")
		sessionID := c.GetHeader("X-Session-ID")
		actorID := c.GetHeader("X-Actor-ID")
		parentWorkflowID := c.GetHeader("X-Parent-Workflow-ID")
		parentExecutionID := c.GetHeader("X-Parent-Execution-ID")
		rootWorkflowID := c.GetHeader("X-Root-Workflow-ID")
		workflowName := c.GetHeader("X-Workflow-Name")
		workflowTagsHeader := c.GetHeader("X-Workflow-Tags")
		callerDID := c.GetHeader("X-Caller-DID")
		targetDID := c.GetHeader("X-Target-DID")
		agentNodeDID := c.GetHeader("X-Agent-Node-DID")

		// Generate Workflow ID if not provided
		if workflowID == "" {
			workflowID = utils.GenerateWorkflowID()
		}

		// Validate Workflow ID
		if !utils.ValidateWorkflowID(workflowID) {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invalid workflow_id format"})
			return
		}

		// Generate Execution ID
		executionID := utils.GenerateExecutionID()

		// Parse reasoner ID from URL
		reasonerID := c.Param("reasoner_id")
		if reasonerID == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "reasoner_id is required"})
			return
		}

		// Split node_id and reasoner_name
		parts := strings.Split(reasonerID, ".")
		if len(parts) != 2 {
			c.JSON(http.StatusBadRequest, gin.H{
				"error": "reasoner_id must be in format 'node_id.reasoner_name'",
			})
			return
		}

		nodeID := parts[0]
		reasonerName := parts[1]

		// Parse request body
		var req ExecuteReasonerRequest
		if err := c.ShouldBindJSON(&req); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		// Allow empty input for reasoners that take no parameters.
		if req.Input == nil {
			req.Input = map[string]interface{}{}
		}

		// Find the agent node
		targetNode, err := storageProvider.GetAgent(ctx, nodeID)
		if err != nil {
			c.JSON(http.StatusNotFound, gin.H{
				"error": fmt.Sprintf("node '%s' not found", nodeID),
			})
			return
		}

		if suspErr := checkTargetSuspension(ctx, storageProvider, nodeID, targetNode); suspErr != nil {
			writeExecutionError(c, suspErr)
			return
		}
		var parentExecPtr *string
		if trimmedParent := strings.TrimSpace(parentExecutionID); trimmedParent != "" {
			parentExecPtr = &trimmedParent
		}
		if suspErr := checkCallerSuspension(ctx, storageProvider, middleware.GetVerifiedCallerDID(c), parentExecPtr, req.Context); suspErr != nil {
			writeExecutionError(c, suspErr)
			return
		}

		// In wait mode, hold calls targeting pending_approval agents before health checks
		// (pending agents do not heartbeat). In reject mode, preserve the exact pre-existing
		// check order: HealthStatusInactive, AgentStatusOffline, then AgentStatusPendingApproval.
		headers := readExecutionHeaders(c)
		if targetNode.LifecycleStatus == types.AgentStatusPendingApproval && shouldHoldPendingApproval(headers) {
			// Verify reasoner exists before holding.
			reasonerExists := false
			for _, reasoner := range targetNode.Reasoners {
				if reasoner.ID == reasonerName {
					reasonerExists = true
					break
				}
			}
			if !reasonerExists {
				c.JSON(http.StatusNotFound, gin.H{
					"error": fmt.Sprintf("reasoner '%s' not found on node '%s'", reasonerName, nodeID),
				})
				return
			}
			handleLegacyPendingApprovalHold(c, storageProvider, reasonerID, ExecuteRequest{
				Input:   req.Input,
				Context: req.Context,
			}, headers, types.PendingApprovalCallKindLegacyReasoner)
			return
		}

		// Block agents that are known to be unreachable.
		// "unknown" (no heartbeat yet) and "active" are allowed through;
		// only "inactive" is definitively unreachable.
		if targetNode.HealthStatus == types.HealthStatusInactive {
			c.JSON(http.StatusServiceUnavailable, gin.H{
				"error": fmt.Sprintf("agent node '%s' is not healthy (status: %s)", nodeID, targetNode.HealthStatus),
			})
			return
		}
		if targetNode.LifecycleStatus == types.AgentStatusOffline {
			c.JSON(http.StatusServiceUnavailable, gin.H{
				"error": fmt.Sprintf("agent node '%s' is offline", nodeID),
			})
			return
		}
		if targetNode.LifecycleStatus == types.AgentStatusPendingApproval {
			c.JSON(http.StatusServiceUnavailable, gin.H{
				"error":   "agent_pending_approval",
				"message": fmt.Sprintf("agent node '%s' is awaiting tag approval and cannot execute", nodeID),
			})
			return
		}

		// Check if reasoner exists on the node
		reasonerExists := false
		for _, reasoner := range targetNode.Reasoners {
			if reasoner.ID == reasonerName {
				reasonerExists = true
				break
			}
		}

		if !reasonerExists {
			c.JSON(http.StatusNotFound, gin.H{
				"error": fmt.Sprintf("reasoner '%s' not found on node '%s'", reasonerName, nodeID),
			})
			return
		}

		// Create workflow execution record
		workflowExecution := &types.WorkflowExecution{
			WorkflowID:          workflowID,
			ExecutionID:         executionID,
			AgentFieldRequestID: agentfieldRequestID,
			AgentNodeID:         nodeID,
			ReasonerID:          reasonerName,
			Status:              "running",
			StartedAt:           startTime,
			CreatedAt:           startTime,
			UpdatedAt:           startTime,
		}

		// Set optional fields
		if sessionID != "" {
			workflowExecution.SessionID = &sessionID
		}
		if actorID != "" {
			workflowExecution.ActorID = &actorID
		}
		if parentWorkflowID != "" {
			workflowExecution.ParentWorkflowID = &parentWorkflowID
		}
		if parentExecutionID != "" {
			workflowExecution.ParentExecutionID = &parentExecutionID
		}
		if rootWorkflowID != "" {
			workflowExecution.RootWorkflowID = &rootWorkflowID
		}
		if workflowName != "" {
			workflowExecution.WorkflowName = &workflowName
		}

		// Parse workflow tags
		if workflowTagsHeader != "" {
			tags := strings.Split(workflowTagsHeader, ",")
			for i, tag := range tags {
				tags[i] = strings.TrimSpace(tag)
			}
			workflowExecution.WorkflowTags = tags
		}

		// Store input data
		inputJSON, err := json.Marshal(req.Input)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to marshal input"})
			return
		}
		workflowExecution.InputData = inputJSON
		workflowExecution.InputSize = len(inputJSON)
		owners, _ := storageProvider.(runOwnerSetter)
		runOwner := strings.TrimSpace(c.GetHeader(RunOwnerHeader))
		claimsOwner := owners != nil && runOwner != "" && parentExecutionID == ""
		if claimsOwner {
			proof := strings.TrimSpace(c.GetHeader(RunOwnerProofHeader))
			run := strings.TrimSpace(c.GetHeader("X-Run-ID"))
			// The legacy workflow ID also identifies the stored run. A proof
			// restricted to a different run cannot authorize this claim.
			if run != workflowID {
				run = ""
			}
			if err := runOwnerPolicy.Load().Check(runOwner, proof, nodelink.ScopeOwn, run); err != nil {
				pipeRefusal(c, err)
				return
			}
		}
		if err := createLegacyExecutionRecord(ctx, storageProvider, workflowExecution, middleware.GetVerifiedCallerDID(c)); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to create execution record"})
			return
		}
		if claimsOwner {
			if err := owners.SetRunOwner(ctx, workflowID, runOwner); err != nil {
				logger.Logger.Warn().Err(err).Str("run_id", workflowID).Msg("failed to record the run's owner")
			}
		}

		agentURL, endpointErr := checkedAgentURL(targetNode, &parsedTarget{TargetName: reasonerName, TargetType: "reasoner"})
		if endpointErr != nil {
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMessage := fmt.Sprintf("failed to create agent request: %v", endpointErr)
			workflowExecution.ErrorMessage = &errorMessage
			endTime := time.Now()
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)
			c.JSON(http.StatusInternalServerError, gin.H{"error": errorMessage})
			return
		}

		// Prepare request to agent node with workflow context propagation

		agentBody := inputJSON

		if targetNode.DeploymentType == "serverless" {
			target := &parsedTarget{
				NodeID:     nodeID,
				TargetName: reasonerName,
				TargetType: "reasoner",
			}
			var parentPtr, sessionPtr, actorPtr *string
			if parentExecutionID != "" {
				parentPtr = &parentExecutionID
			}
			if sessionID != "" {
				sessionPtr = &sessionID
			}
			if actorID != "" {
				actorPtr = &actorID
			}
			headers := executionHeaders{
				runID:             workflowID,
				parentExecutionID: parentPtr,
				sessionID:         sessionPtr,
				actorID:           actorPtr,
			}
			now := time.Now().UTC()
			exec := &types.Execution{
				ExecutionID:       executionID,
				RunID:             workflowID,
				ParentExecutionID: parentPtr,
				AgentNodeID:       nodeID,
				ReasonerID:        reasonerName,
				NodeID:            nodeID,
				Status:            types.ExecutionStatusRunning,
				StartedAt:         now,
				CreatedAt:         now,
				UpdatedAt:         now,
			}

			serverlessPayload, err := json.Marshal(buildServerlessPayload(target, exec, headers, req.Input))
			if err != nil {
				endTime := time.Now()
				workflowExecution.Status = types.ExecutionStatusFailed
				errorMsg := fmt.Sprintf("failed to encode serverless payload: %v", err)
				workflowExecution.ErrorMessage = &errorMsg
				workflowExecution.CompletedAt = &endTime
				duration := endTime.Sub(startTime).Milliseconds()
				workflowExecution.DurationMS = &duration
				workflowExecution.UpdatedAt = endTime
				persistWorkflowExecution(ctx, storageProvider, workflowExecution)

				c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to encode serverless payload"})
				return
			}
			agentBody = serverlessPayload
		}

		agentReq, err := http.NewRequestWithContext(ctx, http.MethodPost, agentURL, bytes.NewBuffer(agentBody))
		if err != nil {
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMessage := fmt.Sprintf("failed to create agent request: %v", err)
			workflowExecution.ErrorMessage = &errorMessage
			endTime := time.Now()
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to create agent request"})
			return
		}

		agentReq.Header.Set("Content-Type", "application/json")
		agentReq.Header.Set("X-Workflow-ID", workflowID)
		agentReq.Header.Set("X-Execution-ID", executionID)
		agentReq.Header.Set("X-AgentField-Request-ID", agentfieldRequestID)
		if lookupRunWatched(ctx, storageProvider, &watchedRuns, workflowID) {
			agentReq.Header.Set(RunWatchedHeader, "1")
		}
		if targetNode.DeploymentType == "serverless" {
			agentReq.Header.Set("X-Run-ID", workflowID)
		}
		if parentWorkflowID != "" {
			agentReq.Header.Set("X-Parent-Workflow-ID", parentWorkflowID)
		}
		if parentExecutionID != "" {
			agentReq.Header.Set("X-Parent-Execution-ID", parentExecutionID)
		}
		if rootWorkflowID != "" {
			agentReq.Header.Set("X-Root-Workflow-ID", rootWorkflowID)
		}
		if sessionID != "" {
			agentReq.Header.Set("X-Session-ID", sessionID)
		}
		if actorID != "" {
			agentReq.Header.Set("X-Actor-ID", actorID)
		}
		if workflowName != "" {
			agentReq.Header.Set("X-Workflow-Name", workflowName)
		}
		if workflowTagsHeader != "" {
			agentReq.Header.Set("X-Workflow-Tags", workflowTagsHeader)
		}
		if callerDID != "" {
			agentReq.Header.Set("X-Caller-DID", callerDID)
		}
		if targetDID != "" {
			agentReq.Header.Set("X-Target-DID", targetDID)
		}
		if agentNodeDID != "" {
			agentReq.Header.Set("X-Agent-Node-DID", agentNodeDID)
		}

		// Make HTTP request to agent node
		resp, err := client.Do(agentReq)
		agenturl.WarnNode(targetNode.ID, err)
		if err != nil {
			// Update execution with error
			endTime := time.Now()
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMessage := err.Error()
			workflowExecution.ErrorMessage = &errorMessage
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime

			// Store execution record
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)

			c.JSON(http.StatusServiceUnavailable, gin.H{
				"error": fmt.Sprintf("failed to call agent node: %v", err),
			})
			return
		}
		defer resp.Body.Close()

		// Read response from agent node
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			// Update execution with error
			endTime := time.Now()
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMsg := "failed to read agent response"
			workflowExecution.ErrorMessage = &errorMsg
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime

			// Store execution record
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)

			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to read agent response"})
			return
		}

		// Parse agent response
		var result interface{}
		if err := json.Unmarshal(body, &result); err != nil {
			annotateBodyForLog(
				logger.Logger.Error().
					Err(err).
					Str("agent", nodeID).
					Str("agent_url", agentURL),
				resp.Header.Get("Content-Type"),
				body,
				defaultRedactPayloads,
			).Msg("failed to decode agent response")
			// Update execution with error
			endTime := time.Now()
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMsg := "failed to parse agent response"
			workflowExecution.ErrorMessage = &errorMsg
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime

			// Store execution record
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)

			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to parse agent response"})
			return
		}

		endTime := time.Now()
		duration := endTime.Sub(startTime).Milliseconds()
		if resp.StatusCode == http.StatusAccepted {
			// The agent acknowledged an async execution ("status":
			// "processing"). The body is not the result; keep the
			// execution running until the agent reports completion.
			workflowExecution.UpdatedAt = endTime
			persistLegacyAcknowledgement(ctx, storageProvider, workflowExecution)
		} else {
			// Update execution with success
			workflowExecution.Status = types.ExecutionStatusSucceeded
			workflowExecution.OutputData = body
			workflowExecution.OutputSize = len(body)
			workflowExecution.CompletedAt = &endTime
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime

			// Store execution record
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)
		}

		// Set response headers
		c.Header("X-Workflow-ID", workflowID)
		c.Header("X-Execution-ID", executionID)
		c.Header("X-AgentField-Request-ID", agentfieldRequestID)
		c.Header("X-Agent-Node-ID", nodeID)
		c.Header("X-Duration-MS", fmt.Sprintf("%d", duration))

		// Return successful response
		c.JSON(http.StatusOK, ExecuteReasonerResponse{
			Result:    result,
			NodeID:    nodeID,
			Duration:  duration,
			Timestamp: endTime.Format(time.RFC3339),
		})
	}
}

// ExecuteSkillHandler handles execution of skills via AgentField server
func ExecuteSkillHandler(storageProvider storage.StorageProvider) gin.HandlerFunc {
	client := agenturl.NewClient(0)
	var watchedRuns sync.Map
	return func(c *gin.Context) {
		ctx := c.Request.Context()
		startTime := time.Now()

		// Generate AgentField Request ID
		agentfieldRequestID := utils.GenerateAgentFieldRequestID()

		// Extract headers
		workflowID := c.GetHeader("X-Workflow-ID")
		sessionID := c.GetHeader("X-Session-ID")
		actorID := c.GetHeader("X-Actor-ID")
		parentWorkflowID := c.GetHeader("X-Parent-Workflow-ID")
		parentExecutionID := c.GetHeader("X-Parent-Execution-ID")
		rootWorkflowID := c.GetHeader("X-Root-Workflow-ID")
		workflowName := c.GetHeader("X-Workflow-Name")
		workflowTagsHeader := c.GetHeader("X-Workflow-Tags")
		callerDID := c.GetHeader("X-Caller-DID")
		targetDID := c.GetHeader("X-Target-DID")
		agentNodeDID := c.GetHeader("X-Agent-Node-DID")

		// Generate Workflow ID if not provided
		if workflowID == "" {
			workflowID = utils.GenerateWorkflowID()
		}

		// Validate Workflow ID
		if !utils.ValidateWorkflowID(workflowID) {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invalid workflow_id format"})
			return
		}

		// Generate Execution ID
		executionID := utils.GenerateExecutionID()

		// Parse skill ID from URL: node_id.skill_name
		skillID := c.Param("skill_id")
		if skillID == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "skill_id is required"})
			return
		}

		// Split node_id and skill_name
		parts := strings.Split(skillID, ".")
		if len(parts) != 2 {
			c.JSON(http.StatusBadRequest, gin.H{
				"error": "skill_id must be in format 'node_id.skill_name'",
			})
			return
		}

		nodeID := parts[0]
		skillName := parts[1]

		// Parse request body
		var req ExecuteReasonerRequest
		if err := c.ShouldBindJSON(&req); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		// Allow empty input for skills that take no parameters.
		if req.Input == nil {
			req.Input = map[string]interface{}{}
		}

		// Find the agent node
		targetNode, err := storageProvider.GetAgent(ctx, nodeID)
		if err != nil {
			c.JSON(http.StatusNotFound, gin.H{
				"error": fmt.Sprintf("node '%s' not found", nodeID),
			})
			return
		}

		if suspErr := checkTargetSuspension(ctx, storageProvider, nodeID, targetNode); suspErr != nil {
			writeExecutionError(c, suspErr)
			return
		}
		var skillParentExecPtr *string
		if trimmedParent := strings.TrimSpace(parentExecutionID); trimmedParent != "" {
			skillParentExecPtr = &trimmedParent
		}
		if suspErr := checkCallerSuspension(ctx, storageProvider, middleware.GetVerifiedCallerDID(c), skillParentExecPtr, req.Context); suspErr != nil {
			writeExecutionError(c, suspErr)
			return
		}

		// In wait mode, hold calls targeting pending_approval agents before health checks
		// (pending agents do not heartbeat). In reject mode, preserve the exact pre-existing
		// check order: HealthStatusInactive, AgentStatusOffline, then AgentStatusPendingApproval.
		headers := readExecutionHeaders(c)
		if targetNode.LifecycleStatus == types.AgentStatusPendingApproval && shouldHoldPendingApproval(headers) {
			skillExists := false
			for _, skill := range targetNode.Skills {
				if skill.ID == skillName {
					skillExists = true
					break
				}
			}
			if !skillExists {
				c.JSON(http.StatusNotFound, gin.H{
					"error": fmt.Sprintf("skill '%s' not found on node '%s'", skillName, nodeID),
				})
				return
			}
			handleLegacyPendingApprovalHold(c, storageProvider, skillID, ExecuteRequest{
				Input:   req.Input,
				Context: req.Context,
			}, headers, types.PendingApprovalCallKindLegacySkill)
			return
		}

		// Block agents that are known to be unreachable.
		if targetNode.HealthStatus == types.HealthStatusInactive {
			c.JSON(http.StatusServiceUnavailable, gin.H{
				"error": fmt.Sprintf("agent node '%s' is not healthy (status: %s)", nodeID, targetNode.HealthStatus),
			})
			return
		}
		if targetNode.LifecycleStatus == types.AgentStatusOffline {
			c.JSON(http.StatusServiceUnavailable, gin.H{
				"error": fmt.Sprintf("agent node '%s' is offline", nodeID),
			})
			return
		}
		if targetNode.LifecycleStatus == types.AgentStatusPendingApproval {
			c.JSON(http.StatusServiceUnavailable, gin.H{
				"error":   "agent_pending_approval",
				"message": fmt.Sprintf("agent node '%s' is awaiting tag approval and cannot execute", nodeID),
			})
			return
		}

		// Check if skill exists on the node
		skillExists := false
		for _, skill := range targetNode.Skills {
			if skill.ID == skillName {
				skillExists = true
				break
			}
		}

		if !skillExists {
			c.JSON(http.StatusNotFound, gin.H{
				"error": fmt.Sprintf("skill '%s' not found on node '%s'", skillName, nodeID),
			})
			return
		}

		// Create workflow execution record
		workflowExecution := &types.WorkflowExecution{
			WorkflowID:          workflowID,
			ExecutionID:         executionID,
			AgentFieldRequestID: agentfieldRequestID,
			AgentNodeID:         nodeID,
			ReasonerID:          skillName, // For skills, ReasonerID will store skillName
			Status:              "running",
			StartedAt:           startTime,
			CreatedAt:           startTime,
			UpdatedAt:           startTime,
		}

		// Set optional fields
		if sessionID != "" {
			workflowExecution.SessionID = &sessionID
		}
		if actorID != "" {
			workflowExecution.ActorID = &actorID
		}
		if parentWorkflowID != "" {
			workflowExecution.ParentWorkflowID = &parentWorkflowID
		}
		if parentExecutionID != "" {
			workflowExecution.ParentExecutionID = &parentExecutionID
		}
		if rootWorkflowID != "" {
			workflowExecution.RootWorkflowID = &rootWorkflowID
		}
		if workflowName != "" {
			workflowExecution.WorkflowName = &workflowName
		}

		// Parse workflow tags
		if workflowTagsHeader != "" {
			tags := strings.Split(workflowTagsHeader, ",")
			for i, tag := range tags {
				tags[i] = strings.TrimSpace(tag)
			}
			workflowExecution.WorkflowTags = tags
		}

		// Store input data
		inputJSON, err := json.Marshal(req.Input)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to marshal input"})
			return
		}
		workflowExecution.InputData = inputJSON
		workflowExecution.InputSize = len(inputJSON)
		owners, _ := storageProvider.(runOwnerSetter)
		runOwner := strings.TrimSpace(c.GetHeader(RunOwnerHeader))
		claimsOwner := owners != nil && runOwner != "" && parentExecutionID == ""
		if claimsOwner {
			proof := strings.TrimSpace(c.GetHeader(RunOwnerProofHeader))
			run := strings.TrimSpace(c.GetHeader("X-Run-ID"))
			// The legacy workflow ID also identifies the stored run. A proof
			// restricted to a different run cannot authorize this claim.
			if run != workflowID {
				run = ""
			}
			if err := runOwnerPolicy.Load().Check(runOwner, proof, nodelink.ScopeOwn, run); err != nil {
				pipeRefusal(c, err)
				return
			}
		}
		if err := createLegacyExecutionRecord(ctx, storageProvider, workflowExecution, middleware.GetVerifiedCallerDID(c)); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to create execution record"})
			return
		}
		if claimsOwner {
			if err := owners.SetRunOwner(ctx, workflowID, runOwner); err != nil {
				logger.Logger.Warn().Err(err).Str("run_id", workflowID).Msg("failed to record the run's owner")
			}
		}

		agentURL, endpointErr := checkedAgentURL(targetNode, &parsedTarget{TargetName: skillName, TargetType: "skill"})
		if endpointErr != nil {
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMessage := fmt.Sprintf("failed to create agent request: %v", endpointErr)
			workflowExecution.ErrorMessage = &errorMessage
			endTime := time.Now()
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)
			c.JSON(http.StatusInternalServerError, gin.H{"error": errorMessage})
			return
		}

		// Prepare request to agent node with workflow context propagation

		agentReq, err := http.NewRequestWithContext(ctx, http.MethodPost, agentURL, bytes.NewBuffer(inputJSON))
		if err != nil {
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMessage := fmt.Sprintf("failed to create agent request: %v", err)
			workflowExecution.ErrorMessage = &errorMessage
			endTime := time.Now()
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to create agent request"})
			return
		}

		agentReq.Header.Set("Content-Type", "application/json")
		agentReq.Header.Set("X-Workflow-ID", workflowID)
		agentReq.Header.Set("X-Execution-ID", executionID)
		agentReq.Header.Set("X-AgentField-Request-ID", agentfieldRequestID)
		if lookupRunWatched(ctx, storageProvider, &watchedRuns, workflowID) {
			agentReq.Header.Set(RunWatchedHeader, "1")
		}
		if parentWorkflowID != "" {
			agentReq.Header.Set("X-Parent-Workflow-ID", parentWorkflowID)
		}
		if parentExecutionID != "" {
			agentReq.Header.Set("X-Parent-Execution-ID", parentExecutionID)
		}
		if rootWorkflowID != "" {
			agentReq.Header.Set("X-Root-Workflow-ID", rootWorkflowID)
		}
		if sessionID != "" {
			agentReq.Header.Set("X-Session-ID", sessionID)
		}
		if actorID != "" {
			agentReq.Header.Set("X-Actor-ID", actorID)
		}
		if workflowName != "" {
			agentReq.Header.Set("X-Workflow-Name", workflowName)
		}
		if workflowTagsHeader != "" {
			agentReq.Header.Set("X-Workflow-Tags", workflowTagsHeader)
		}
		if callerDID != "" {
			agentReq.Header.Set("X-Caller-DID", callerDID)
		}
		if targetDID != "" {
			agentReq.Header.Set("X-Target-DID", targetDID)
		}
		if agentNodeDID != "" {
			agentReq.Header.Set("X-Agent-Node-DID", agentNodeDID)
		}

		// Make HTTP request to agent node
		resp, err := client.Do(agentReq)
		agenturl.WarnNode(targetNode.ID, err)
		if err != nil {
			// Update execution with error
			endTime := time.Now()
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMessage := err.Error()
			workflowExecution.ErrorMessage = &errorMessage
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime

			// Store execution record
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)

			c.JSON(http.StatusServiceUnavailable, gin.H{
				"error": fmt.Sprintf("failed to call agent node: %v", err),
			})
			return
		}
		defer resp.Body.Close()

		// Read response from agent node
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			// Update execution with error
			endTime := time.Now()
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMsg := "failed to read agent response"
			workflowExecution.ErrorMessage = &errorMsg
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime

			// Store execution record
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)

			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to read agent response"})
			return
		}

		// Parse agent response
		var result interface{}
		if err := json.Unmarshal(body, &result); err != nil {
			// Update execution with error
			endTime := time.Now()
			workflowExecution.Status = types.ExecutionStatusFailed
			errorMsg := "failed to parse agent response"
			workflowExecution.ErrorMessage = &errorMsg
			workflowExecution.CompletedAt = &endTime
			duration := endTime.Sub(startTime).Milliseconds()
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime

			// Store execution record
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)

			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to parse agent response"})
			return
		}

		endTime := time.Now()
		duration := endTime.Sub(startTime).Milliseconds()
		if resp.StatusCode == http.StatusAccepted {
			// The agent acknowledged an async execution ("status":
			// "processing"). The body is not the result; keep the
			// execution running until the agent reports completion.
			workflowExecution.UpdatedAt = endTime
			persistLegacyAcknowledgement(ctx, storageProvider, workflowExecution)
		} else {
			// Update execution with success
			workflowExecution.Status = types.ExecutionStatusSucceeded
			workflowExecution.OutputData = body
			workflowExecution.OutputSize = len(body)
			workflowExecution.CompletedAt = &endTime
			workflowExecution.DurationMS = &duration
			workflowExecution.UpdatedAt = endTime

			// Store execution record
			persistWorkflowExecution(ctx, storageProvider, workflowExecution)
		}

		// Set response headers
		c.Header("X-Workflow-ID", workflowID)
		c.Header("X-Execution-ID", executionID)
		c.Header("X-AgentField-Request-ID", agentfieldRequestID)
		c.Header("X-Agent-Node-ID", nodeID)
		c.Header("X-Duration-MS", fmt.Sprintf("%d", duration))

		// Return successful response
		c.JSON(http.StatusOK, ExecuteReasonerResponse{
			Result:    result,
			NodeID:    nodeID,
			Duration:  duration,
			Timestamp: endTime.Format(time.RFC3339),
		})
	}
}

func handleLegacyPendingApprovalHold(
	c *gin.Context,
	storageProvider storage.StorageProvider,
	target string,
	req ExecuteRequest,
	headers executionHeaders,
	holdKind string,
) {
	reqCtx := c.Request.Context()
	headers.pendingApprovalKind = holdKind

	timeout := config.DefaultAgentCallTimeout
	internalToken := ""
	var payloads services.PayloadStore
	var webhooks services.WebhookDispatcher
	if mgr := GetApprovalHoldManager(); mgr != nil {
		if mgr.agentCallTimeout > 0 {
			timeout = mgr.agentCallTimeout
		}
		internalToken = mgr.internalToken
		payloads = mgr.payloads
		webhooks = mgr.webhooks
		if mgr.authConfig.Enabled && mgr.accessEvaluator != nil {
			headers.deferredPermissionCheck = true
			headers.deferredAccessEvaluator = mgr.accessEvaluator
		}
	}

	controller := newExecutionController(storageProvider, payloads, webhooks, timeout, internalToken)
	plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
		reqCtx,
		target,
		req,
		headers,
		middleware.GetVerifiedCallerDID(c),
		middleware.GetTargetDID(c),
		true,
		types.ExecutionStatusRunning,
	)
	if err != nil {
		writeExecutionError(c, err)
		return
	}
	plan.executionMode = "sync"
	defer plan.releaseSlot()

	if !plan.heldForApproval {
		// Agent transitioned out of pending_approval between lookup and prepare;
		// execute synchronously through the controller.
		controller.publishExecutionStartedEvent(plan)
		resultBody, elapsed, asyncAccepted, callErr := controller.callAgent(reqCtx, plan)
		if callErr == nil && asyncAccepted {
			exec, waitErr := controller.waitForExecutionCompletion(reqCtx, plan.exec.ExecutionID, controller.timeout)
			controller.writeWaitedExecutionResponse(c, reqCtx, plan, exec, waitErr)
			return
		}
		job := completionJob{
			controller: controller,
			plan:       plan,
			result:     resultBody,
			elapsed:    elapsed,
			callErr:    callErr,
			done:       make(chan error, 1),
		}
		if err := enqueueCompletion(job); err != nil {
			writeExecutionError(c, err)
			return
		}
		if err := <-job.done; err != nil {
			writeExecutionError(c, err)
			return
		}
		if callErr != nil {
			writeExecutionError(c, callErr)
			return
		}
		c.Header("X-Execution-ID", plan.exec.ExecutionID)
		c.Header("X-Run-ID", plan.exec.RunID)
		c.JSON(http.StatusOK, ExecuteResponse{
			ExecutionID:       plan.exec.ExecutionID,
			RunID:             plan.exec.RunID,
			Status:            types.ExecutionStatusSucceeded,
			Result:            decodeJSON(resultBody),
			DurationMS:        elapsed.Milliseconds(),
			FinishedAt:        time.Now().UTC().Format(time.RFC3339),
			WebhookRegistered: plan.webhookRegistered,
		})
		return
	}

	exec, waitErr := controller.waitForExecutionCompletion(reqCtx, plan.exec.ExecutionID, controller.timeout)
	controller.writeWaitedExecutionResponse(c, reqCtx, plan, exec, waitErr)
}
