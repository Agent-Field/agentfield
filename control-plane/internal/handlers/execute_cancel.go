package handlers

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"

	"github.com/gin-gonic/gin"
)

type cancelExecutionRequest struct {
	Reason string `json:"reason"`
}

type cancelExecutionResponse struct {
	ExecutionID    string  `json:"execution_id"`
	PreviousStatus string  `json:"previous_status"`
	Status         string  `json:"status"`
	Reason         *string `json:"reason,omitempty"`
	CancelledAt    string  `json:"cancelled_at"`
}

func CancelExecutionHandler(store ExecutionStore) gin.HandlerFunc {
	return func(c *gin.Context) {
		executionID := strings.TrimSpace(c.Param("execution_id"))
		if executionID == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "execution_id is required"})
			return
		}

		var req cancelExecutionRequest
		if err := c.ShouldBindJSON(&req); err != nil && !errors.Is(err, io.EOF) {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("invalid request body: %v", err)})
			return
		}

		reason := strings.TrimSpace(req.Reason)
		var reasonPtr *string
		if reason != "" {
			reasonPtr = &reason
		}

		reqCtx := c.Request.Context()
		exec, err := store.GetExecutionRecord(reqCtx, executionID)
		if err != nil {
			logger.Logger.Error().Err(err).Str("execution_id", executionID).Msg("failed to get execution record for cancellation")
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to look up execution"})
			return
		}
		if exec == nil {
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("execution %s not found", executionID)})
			return
		}

		// workflow_executions may not exist for simple async executions;
		// treat a nil result as non-fatal.
		wfExec, err := store.GetWorkflowExecution(reqCtx, executionID)
		if err != nil {
			logger.Logger.Warn().Err(err).Str("execution_id", executionID).Msg("workflow execution lookup failed (non-fatal)")
		}

		now := time.Now().UTC()

		var previousStatus string
		var previousStatusReason string
		exec, err = store.UpdateExecutionRecord(reqCtx, executionID, func(current *types.Execution) (*types.Execution, error) {
			if current == nil {
				return nil, fmt.Errorf("execution %s not found", executionID)
			}
			if types.IsTerminalExecutionStatus(current.Status) {
				return nil, fmt.Errorf("execution is in terminal state '%s'", current.Status)
			}
			previousStatus = current.Status
			if current.StatusReason != nil {
				previousStatusReason = *current.StatusReason
			}
			current.Status = types.ExecutionStatusCancelled
			current.StatusReason = cancelStatusReason(reasonPtr)
			return current, nil
		})
		if err != nil {
			errMsg := err.Error()
			if strings.Contains(errMsg, "terminal state") || strings.Contains(errMsg, "invalid execution state transition") {
				c.JSON(http.StatusConflict, gin.H{
					"error":   "invalid_state",
					"message": errMsg,
				})
				return
			}
			logger.Logger.Error().Err(err).Str("execution_id", executionID).Msg("failed to update execution record for cancellation")
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to cancel execution"})
			return
		}

		// Keep workflow_executions in sync when the row exists.
		if wfExec != nil {
			err = store.UpdateWorkflowExecution(reqCtx, executionID, func(current *types.WorkflowExecution) (*types.WorkflowExecution, error) {
				if current == nil {
					return nil, fmt.Errorf("execution %s not found", executionID)
				}
				current.Status = types.ExecutionStatusCancelled
				current.StatusReason = cancelStatusReason(reasonPtr)
				return current, nil
			})
			if err != nil {
				logger.Logger.Warn().Err(err).Str("execution_id", executionID).Msg("failed to update workflow execution for cancellation (non-fatal)")
			}
		}

		// If this execution was held waiting for agent tag approval, mark the
		// hold row cancelled and trigger any registered completion webhook.
		if previousStatus == types.ExecutionStatusWaiting && previousStatusReason == types.ExecutionReasonWaitingForAgentApproval {
			if holdStore, ok := store.(storage.PendingApprovalCallStore); ok {
				if settleErr := holdStore.SettlePendingApprovalCall(reqCtx, executionID, types.PendingApprovalCallStateCancelled, now); settleErr != nil {
					logger.Logger.Warn().Err(settleErr).Str("execution_id", executionID).Msg("failed to settle cancelled pending approval call (non-fatal)")
				}
			}
			if hasWH, whErr := store.HasExecutionWebhook(reqCtx, executionID); whErr == nil && hasWH {
				if mgr := GetApprovalHoldManager(); mgr != nil {
					mgr.TriggerWebhook(executionID)
				}
			}
		}

		eventData := map[string]interface{}{
			"reason":            reason,
			"transition_source": "cancel_api",
		}
		enrichExecutionLifecycleData(eventData, exec, string(types.ExecutionStatusCancelled))
		if wfExec != nil {
			eventData["workflow_depth"] = wfExec.WorkflowDepth
		}
		publishExecutionCancelled(store, exec, eventData)

		payload, marshalErr := json.Marshal(map[string]interface{}{
			"reason": reason,
		})
		if marshalErr != nil {
			payload = json.RawMessage(`{"reason":""}`)
		}

		// Derive event metadata from workflow_executions when available,
		// otherwise fall back to the execution record.
		workflowID := exec.RunID
		runID := &exec.RunID
		if wfExec != nil {
			workflowID = wfExec.WorkflowID
			runID = wfExec.RunID
		}

		cancelledStatus := types.ExecutionStatusCancelled
		workflowEvent := &types.WorkflowExecutionEvent{
			ExecutionID:  executionID,
			WorkflowID:   workflowID,
			RunID:        runID,
			EventType:    "execution.cancelled",
			Status:       &cancelledStatus,
			StatusReason: reasonPtr,
			Payload:      payload,
			EmittedAt:    now,
		}
		if eventErr := store.StoreWorkflowExecutionEvent(reqCtx, workflowEvent); eventErr != nil {
			logger.Logger.Warn().Err(eventErr).Str("execution_id", executionID).Msg("failed to store execution cancelled event (non-fatal)")
		}

		response := cancelExecutionResponse{
			ExecutionID:    executionID,
			PreviousStatus: previousStatus,
			Status:         types.ExecutionStatusCancelled,
			Reason:         reasonPtr,
			CancelledAt:    now.Format(time.RFC3339),
		}
		c.JSON(http.StatusOK, response)
	}
}

// Cancellation must reach both storage-scoped consumers (the cancel dispatcher
// and instance load accounting) and global consumers (the run owner's pipe).
func publishExecutionCancelled(store ExecutionStore, exec *types.Execution, data map[string]interface{}) {
	if data == nil {
		data = make(map[string]interface{})
	}
	if exec != nil {
		if exec.ParentExecutionID != nil && strings.TrimSpace(*exec.ParentExecutionID) != "" {
			data["parent_execution_id"] = strings.TrimSpace(*exec.ParentExecutionID)
		}
		callerDID, targetDID := lookupExecutionDIDs(exec.ExecutionID, true)
		if callerDID != "" {
			data["caller_did"] = callerDID
		}
		if targetDID != "" {
			data["target_did"] = targetDID
		}
	}
	event := events.ExecutionEvent{
		Type:        events.ExecutionCancelledEvent,
		ExecutionID: exec.ExecutionID,
		WorkflowID:  exec.RunID,
		AgentNodeID: exec.AgentNodeID,
		Status:      types.ExecutionStatusCancelled,
		Timestamp:   time.Now().UTC(),
		Data:        data,
	}
	if bus := store.GetExecutionEventBus(); bus != nil && bus != events.GlobalExecutionEventBus {
		bus.Publish(event)
	}
	events.GlobalExecutionEventBus.Publish(event)
}

// cancelStatusReason is the status_reason a cancelled execution carries: the
// caller's reason, or ExecutionReasonCancelled. NEVER the reason it had
// before, which describes something that is no longer true.
func cancelStatusReason(reason *string) *string {
	if reason != nil && strings.TrimSpace(*reason) != "" {
		return reason
	}
	r := types.ExecutionReasonCancelled
	return &r
}
