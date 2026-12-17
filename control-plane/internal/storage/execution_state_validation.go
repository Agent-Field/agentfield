package storage

import (
	"fmt"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

type InvalidExecutionStateTransitionError struct {
	ExecutionID  string
	CurrentState string
	NewState     string
	Reason       string
}

func (e *InvalidExecutionStateTransitionError) Error() string {
	return fmt.Sprintf("invalid execution state transition for %s: cannot change from %s to %s - %s",
		e.ExecutionID, e.CurrentState, e.NewState, e.Reason)
}

func validateExecutionStateTransition(currentStatus, newStatus string) error {
	currentStatus = types.NormalizeExecutionStatus(currentStatus)
	newStatus = types.NormalizeExecutionStatus(newStatus)

	validTransitions := map[string][]string{
		string(types.ExecutionStatusUnknown): {string(types.ExecutionStatusPending)},
		string(types.ExecutionStatusPending): {string(types.ExecutionStatusQueued), string(types.ExecutionStatusRunning), string(types.ExecutionStatusCancelled)},
		// The queued -> running workflow projection update is best-effort, so a
		// projection still in queued must reach every state its dispatched
		// running counterpart could, as well as running itself.
		string(types.ExecutionStatusQueued):    {string(types.ExecutionStatusRunning), string(types.ExecutionStatusWaiting), string(types.ExecutionStatusPaused), string(types.ExecutionStatusSucceeded), string(types.ExecutionStatusFailed), string(types.ExecutionStatusCancelled), string(types.ExecutionStatusTimeout)},
		string(types.ExecutionStatusWaiting):   {string(types.ExecutionStatusQueued), string(types.ExecutionStatusRunning), string(types.ExecutionStatusCancelled), string(types.ExecutionStatusFailed), string(types.ExecutionStatusTimeout)},
		string(types.ExecutionStatusRunning):   {string(types.ExecutionStatusWaiting), string(types.ExecutionStatusPaused), string(types.ExecutionStatusSucceeded), string(types.ExecutionStatusFailed), string(types.ExecutionStatusCancelled), string(types.ExecutionStatusTimeout)},
		string(types.ExecutionStatusPaused):    {string(types.ExecutionStatusRunning), string(types.ExecutionStatusCancelled)},
		string(types.ExecutionStatusSucceeded): {},
		string(types.ExecutionStatusFailed):    {},
		string(types.ExecutionStatusCancelled): {},
		string(types.ExecutionStatusTimeout):   {string(types.ExecutionStatusRunning), string(types.ExecutionStatusCancelled)},
	}

	allowedStates, exists := validTransitions[currentStatus]
	if !exists {
		return fmt.Errorf("unknown current status: %s", currentStatus)
	}

	for _, allowed := range allowedStates {
		if newStatus == allowed {
			return nil
		}
	}

	if currentStatus == newStatus {
		return nil
	}

	return &InvalidExecutionStateTransitionError{
		CurrentState: currentStatus,
		NewState:     newStatus,
		Reason:       "transition not allowed by workflow execution state machine",
	}
}
