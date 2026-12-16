package handlers

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
)

// WorkflowExecutionEventRequest describes the payload emitted by agents when a reasoner
// starts, completes, or fails inside an existing workflow run.
type WorkflowExecutionEventRequest struct {
	ExecutionID       string                 `json:"execution_id" binding:"required"`
	WorkflowID        string                 `json:"workflow_id"`
	RunID             string                 `json:"run_id"`
	ReasonerID        string                 `json:"reasoner_id"`
	Type              string                 `json:"type"`
	AgentNodeID       string                 `json:"agent_node_id"`
	Status            string                 `json:"status"`
	ParentExecutionID *string                `json:"parent_execution_id"`
	ParentWorkflowID  *string                `json:"parent_workflow_id"`
	InputData         map[string]interface{} `json:"input_data"`
	Result            interface{}            `json:"result"`
	Error             string                 `json:"error"`
	DurationMS        *int64                 `json:"duration_ms"`
}

// WorkflowExecutionEventHandler ingests workflow step events emitted by agents and mirrors
// them into the executions table so the UI can render full DAGs, even when steps are executed
// locally within the same process.
func WorkflowExecutionEventHandler(store ExecutionStore, resumeDependencies ...InterruptedRunResumeDependencies) gin.HandlerFunc {
	var resumeController *executionController
	if len(resumeDependencies) > 0 {
		deps := resumeDependencies[0]
		resumeController = newExecutionController(store, deps.Payloads, deps.Webhooks, deps.Timeout, deps.InternalToken)
	}
	return func(c *gin.Context) {
		var req WorkflowExecutionEventRequest
		if err := c.ShouldBindJSON(&req); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("invalid payload: %v", err)})
			return
		}

		ctx := c.Request.Context()
		now := time.Now().UTC()

		// Events for the same execution_id are not strictly ordered and may
		// arrive concurrently (the Go SDK ships span "running" events from an
		// async queue while terminal events are sent synchronously). Two such
		// requests can both observe "no row" and race to insert; the loser
		// must re-read and merge via the update path rather than fail — a
		// dropped terminal event would leave the node dangling in "running"
		// forever. Bounded retry: each iteration either creates, merges, or
		// observes the racing writer's row on the next read.
		var lastErr error
		for attempt := 0; attempt < 3; attempt++ {
			existing, err := store.GetExecutionRecord(ctx, req.ExecutionID)
			if err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": fmt.Sprintf("failed to load execution: %v", err)})
				return
			}

			if existing == nil {
				created := buildExecutionRecordFromEvent(&req, now)
				if err := store.CreateExecutionRecord(ctx, created); err != nil {
					// Likely a unique-constraint loss to a concurrent event
					// for the same execution_id — re-read and merge.
					lastErr = err
					continue
				}
				// Also ensure a workflow_executions record exists so that
				// approval endpoints (which query workflow_executions) work
				// for executions reported through this event-based path.
				wfExec := buildWorkflowExecutionFromEvent(&req, now)
				mirrorTerminalExecution(wfExec, created)
				if storeErr := store.StoreWorkflowExecution(ctx, wfExec); storeErr != nil {
					if types.IsTerminalExecutionStatus(created.Status) {
						lastErr = storeErr
						continue
					}
					// Non-fatal: the lightweight record was already created.
					// Log but don't fail the request.
					fmt.Printf("WARN: failed to create workflow execution record for %s: %v\n", req.ExecutionID, storeErr)
				}
				writeWorkflowExecutionEventSuccess(c, gin.H{"success": true, "created": true}, resumeController, created)
				return
			}

			rowVanished := false
			var becameTerminal bool
			updated, err := store.UpdateExecutionRecord(ctx, req.ExecutionID, func(current *types.Execution) (*types.Execution, error) {
				if current == nil {
					// Row deleted between read and update (e.g. cleanup) —
					// UpdateExecutionRecord's UPDATE would affect zero rows,
					// so signal the outer loop to re-create instead.
					rowVanished = true
					return nil, nil
				}
				// The status callback may have won since GetExecutionRecord.
				wasTerminal := types.IsTerminalExecutionStatus(current.Status)
				applyEventToExecution(current, &req, now)
				becameTerminal = !wasTerminal && types.IsTerminalExecutionStatus(current.Status)
				return current, nil
			})
			if err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": fmt.Sprintf("failed to update execution: %v", err)})
				return
			}
			if rowVanished {
				lastErr = fmt.Errorf("execution %s disappeared during update", req.ExecutionID)
				continue
			}
			if becameTerminal && updated != nil {
				// The row has committed. Projection retries and later errors must
				// still publish this transition, even if the handler returns 500.
				defer publishWorkflowTerminalEvent(store, resumeController, updated, &req)
			}

			// Keep the workflow projection in sync for events received after the
			// execution row was created. The normal execution path creates the
			// workflow row before the agent can emit events, but event delivery is
			// asynchronous and the status callback is not a reliable replacement
			// for this projection update.
			if err := store.UpdateWorkflowExecution(ctx, req.ExecutionID, func(current *types.WorkflowExecution) (*types.WorkflowExecution, error) {
				if current == nil {
					return nil, fmt.Errorf("workflow execution %s not found", req.ExecutionID)
				}
				applyEventToWorkflowExecution(current, &req, now)
				mirrorTerminalExecution(current, updated)
				return current, nil
			}); err != nil {
				if strings.Contains(strings.ToLower(err.Error()), "not found") {
					projection := buildWorkflowExecutionFromEvent(&req, now)
					mirrorTerminalExecution(projection, updated)
					if storeErr := store.StoreWorkflowExecution(ctx, projection); storeErr != nil {
						lastErr = storeErr
						continue
					}
				} else {
					lastErr = fmt.Errorf("failed to update workflow execution: %w", err)
					continue
				}
			}

			writeWorkflowExecutionEventSuccess(c, gin.H{"success": true, "updated": true}, resumeController, updated)
			return
		}

		c.JSON(http.StatusInternalServerError, gin.H{"error": fmt.Sprintf("failed to persist execution event after retries: %v", lastErr)})
	}
}

func publishWorkflowTerminalEvent(store ExecutionStore, controller *executionController, exec *types.Execution, req *WorkflowExecutionEventRequest) {
	if controller == nil {
		controller = newExecutionController(store, nil, nil, 0, "")
	}
	data := map[string]interface{}{
		"error":             req.Error,
		"progress":          nil,
		"transition_source": "workflow_event",
	}
	if !controller.redactPayloads {
		data["result"] = req.Result
		if input := decodeJSON(exec.InputPayload); input != nil {
			data["input"] = input
		}
	}
	controller.publishExecutionEvent(exec, exec.Status, data)
}

// The execution row commits first. Replays and late starts must project that
// persisted terminal outcome, including its original completion timestamp.
func mirrorTerminalExecution(projection *types.WorkflowExecution, execution *types.Execution) {
	if execution == nil || !types.IsTerminalExecutionStatus(execution.Status) {
		return
	}
	projection.Status = execution.Status
	projection.StatusReason = execution.StatusReason
	projection.StartedAt = execution.StartedAt
	projection.CompletedAt = execution.CompletedAt
	projection.DurationMS = execution.DurationMS
	projection.OutputData = execution.ResultPayload
	projection.OutputSize = len(execution.ResultPayload)
	projection.ErrorMessage = execution.ErrorMessage
}

func writeWorkflowExecutionEventSuccess(c *gin.Context, response gin.H, resumeController *executionController, persisted *types.Execution) {
	c.JSON(http.StatusOK, response)
	if resumeController == nil || persisted == nil || !types.IsTerminalExecutionStatus(persisted.Status) || persisted.StatusReason == nil {
		return
	}

	// The SDK treats this lifecycle stream as fire-and-forget. Schedule the
	// handoff after writing the established response so a restart failure or
	// slow dispatch cannot change or delay the endpoint.
	snapshot := *persisted
	resumeController.scheduleInterruptedRunHandoff(&snapshot)
}

func applyEventToWorkflowExecution(current *types.WorkflowExecution, req *WorkflowExecutionEventRequest, now time.Time) {
	if types.IsTerminalExecutionStatus(current.Status) {
		current.UpdatedAt = now
		return
	}

	current.Status = types.NormalizeExecutionStatus(req.Status)
	current.UpdatedAt = now
	if reason := workflowEventInterruptionReason(current.Status, req.Error); reason != nil {
		current.StatusReason = reason
	}
	if current.StartedAt.IsZero() {
		current.StartedAt = now
	}
	if req.DurationMS != nil {
		current.DurationMS = req.DurationMS
	}
	if result := marshalJSON(req.Result); len(result) > 0 {
		current.OutputData = result
		current.OutputSize = len(result)
	}
	if req.Error != "" {
		errCopy := req.Error
		current.ErrorMessage = &errCopy
	} else if types.IsTerminalExecutionStatus(current.Status) {
		current.ErrorMessage = nil
	}
	if types.IsTerminalExecutionStatus(current.Status) {
		completed := now
		current.CompletedAt = &completed
	}
}

func buildExecutionRecordFromEvent(req *WorkflowExecutionEventRequest, now time.Time) *types.Execution {
	runID := firstNonEmpty(req.RunID, req.WorkflowID, req.ExecutionID)
	agentNodeID := req.AgentNodeID
	if agentNodeID == "" {
		agentNodeID = req.Type
	}

	reasonerID := firstNonEmpty(req.ReasonerID, req.Type, "reasoner")
	status := types.NormalizeExecutionStatus(req.Status)
	inputPayload := marshalJSON(req.InputData)
	resultPayload := marshalJSON(req.Result)

	exec := &types.Execution{
		ExecutionID:       req.ExecutionID,
		RunID:             runID,
		ParentExecutionID: req.ParentExecutionID,
		AgentNodeID:       agentNodeID,
		NodeID:            agentNodeID,
		ReasonerID:        reasonerID,
		Status:            status,
		StatusReason:      workflowEventInterruptionReason(status, req.Error),
		InputPayload:      inputPayload,
		ResultPayload:     resultPayload,
		StartedAt:         now,
		CreatedAt:         now,
		UpdatedAt:         now,
	}

	if req.DurationMS != nil {
		exec.DurationMS = req.DurationMS
	}

	if req.Error != "" {
		errCopy := req.Error
		exec.ErrorMessage = &errCopy
	}

	if types.IsTerminalExecutionStatus(status) {
		completed := now
		exec.CompletedAt = &completed
		// A node created from its terminal event alone (start event shed or
		// lost) would otherwise get StartedAt == CompletedAt — a zero-width
		// timeline bar sorted by arrival rather than by when the work began.
		// The terminal event carries the measured duration, so backdate.
		if req.DurationMS != nil && *req.DurationMS > 0 {
			exec.StartedAt = now.Add(-time.Duration(*req.DurationMS) * time.Millisecond)
		}
	}

	return exec
}

func applyEventToExecution(current *types.Execution, req *WorkflowExecutionEventRequest, now time.Time) {
	incomingStatus := types.NormalizeExecutionStatus(req.Status)

	// Terminal-state regression guard. Fire-and-forget workflow events from
	// the SDK are not strictly ordered — a late "running" event can race past
	// a "failed"/"succeeded" event for the same execution_id (e.g. when the
	// outer reasoner errors while inner reasoners are still emitting). Once
	// an execution has reached a terminal state, treat the row as immutable
	// for status/result/error/completion purposes; the UI and callers polling
	// /api/v1/executions/:id will keep seeing the correct terminal status
	// instead of a phantom "running".
	if types.IsTerminalExecutionStatus(current.Status) {
		current.UpdatedAt = now
		return
	}

	current.Status = incomingStatus
	current.UpdatedAt = now
	if reason := workflowEventInterruptionReason(incomingStatus, req.Error); reason != nil {
		current.StatusReason = reason
	}

	if current.StartedAt.IsZero() {
		current.StartedAt = now
	}

	if req.ParentExecutionID != nil {
		current.ParentExecutionID = req.ParentExecutionID
	}

	if current.AgentNodeID == "" {
		current.AgentNodeID = firstNonEmpty(req.AgentNodeID, req.Type)
		current.NodeID = current.AgentNodeID
	}
	if current.ReasonerID == "" {
		current.ReasonerID = firstNonEmpty(req.ReasonerID, req.Type, "reasoner")
	}
	if req.RunID != "" || req.WorkflowID != "" {
		current.RunID = firstNonEmpty(req.RunID, req.WorkflowID, current.RunID)
	}

	// Gateway-created executions already contain the authoritative persisted
	// request envelope (input plus optional context). SDK lifecycle events carry
	// only the reasoner's raw input, so replacing a non-empty payload here loses
	// context and makes later restart/replay matching impossible. Event-created
	// executions still receive their input in buildExecutionRecordFromEvent.
	if payload := marshalJSON(req.InputData); len(current.InputPayload) == 0 && len(payload) > 0 {
		current.InputPayload = payload
	}
	if result := marshalJSON(req.Result); len(result) > 0 {
		current.ResultPayload = result
	}

	if req.DurationMS != nil {
		current.DurationMS = req.DurationMS
	}

	if req.Error != "" {
		errCopy := req.Error
		current.ErrorMessage = &errCopy
	} else if incomingStatus == string(types.ExecutionStatusSucceeded) {
		current.ErrorMessage = nil
	}

	if types.IsTerminalExecutionStatus(incomingStatus) {
		completed := now
		current.CompletedAt = &completed
	}
}

func buildWorkflowExecutionFromEvent(req *WorkflowExecutionEventRequest, now time.Time) *types.WorkflowExecution {
	runID := firstNonEmpty(req.RunID, req.WorkflowID, req.ExecutionID)
	agentNodeID := firstNonEmpty(req.AgentNodeID, req.Type)
	reasonerID := firstNonEmpty(req.ReasonerID, req.Type, "reasoner")
	status := types.NormalizeExecutionStatus(req.Status)
	inputPayload := marshalJSON(req.InputData)
	outputPayload := marshalJSON(req.Result)
	workflowName := fmt.Sprintf("%s.%s", agentNodeID, reasonerID)

	wfExec := &types.WorkflowExecution{
		WorkflowID:   runID,
		ExecutionID:  req.ExecutionID,
		RunID:        &runID,
		AgentNodeID:  agentNodeID,
		ReasonerID:   reasonerID,
		Status:       status,
		StatusReason: workflowEventInterruptionReason(status, req.Error),
		InputData:    inputPayload,
		OutputData:   outputPayload,
		StartedAt:    now,
		CreatedAt:    now,
		UpdatedAt:    now,
		WorkflowName: &workflowName,
	}

	if req.ParentExecutionID != nil {
		wfExec.ParentExecutionID = req.ParentExecutionID
	}
	if req.ParentWorkflowID != nil {
		wfExec.ParentWorkflowID = req.ParentWorkflowID
	}
	if req.Error != "" {
		errCopy := req.Error
		wfExec.ErrorMessage = &errCopy
	}
	if types.IsTerminalExecutionStatus(status) {
		completed := now
		wfExec.CompletedAt = &completed
	}

	return wfExec
}

func workflowEventInterruptionReason(status, eventError string) *string {
	if status != string(types.ExecutionStatusCancelled) || eventError != types.AgentShutdownCancellationError {
		return nil
	}
	reason := types.ExecutionReasonAgentShutdownCancelled
	return &reason
}

func marshalJSON(value interface{}) json.RawMessage {
	if value == nil {
		return nil
	}
	bytes, err := json.Marshal(value)
	if err != nil || len(bytes) == 0 || string(bytes) == "null" {
		return nil
	}
	return json.RawMessage(bytes)
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			return trimmed
		}
	}
	return ""
}
