package storage

import (
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestExecutionStateValidation_WaitingToQueuedAndTimeout(t *testing.T) {
	require.NoError(t, validateExecutionStateTransition(string(types.ExecutionStatusWaiting), string(types.ExecutionStatusQueued)))
	require.NoError(t, validateExecutionStateTransition(string(types.ExecutionStatusWaiting), string(types.ExecutionStatusTimeout)))
}

func TestMarkStaleWorkflowExecutions_SkipsWaitingForAgentApproval(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	defer ls.Close(ctx)

	old := time.Now().UTC().Add(-2 * time.Hour)
	reason := types.ExecutionReasonWaitingForAgentApproval
	runID := "run-stale-approval"

	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  "exec-waiting-approval",
		RunID:        runID,
		AgentNodeID:  "node-pending",
		ReasonerID:   "work",
		NodeID:       "node-pending",
		Status:       types.ExecutionStatusWaiting,
		StatusReason: &reason,
		StartedAt:    old,
		CreatedAt:    old,
		UpdatedAt:    old,
	}))
	require.NoError(t, ls.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID:          runID,
		ExecutionID:         "exec-waiting-approval",
		AgentFieldRequestID: "req-1",
		RunID:               &runID,
		AgentNodeID:         "node-pending",
		ReasonerID:          "work",
		Status:              types.ExecutionStatusWaiting,
		StatusReason:        &reason,
		StartedAt:           old,
		CreatedAt:           old,
		UpdatedAt:           old,
	}))

	// Force old updated_at in both tables so the stale cutoff clearly passes.
	_, err := ls.db.ExecContext(ctx, `UPDATE executions SET updated_at = ?, created_at = ? WHERE execution_id = ?`, old, old, "exec-waiting-approval")
	require.NoError(t, err)
	_, err = ls.db.ExecContext(ctx, `UPDATE workflow_executions SET updated_at = ?, created_at = ? WHERE execution_id = ?`, old, old, "exec-waiting-approval")
	require.NoError(t, err)

	marked, err := ls.MarkStaleWorkflowExecutions(ctx, 30*time.Minute, 100)
	require.NoError(t, err)
	require.Equal(t, 0, marked, "waiting_for_agent_approval execution must not be reaped by stale workflow sweep")

	wf, err := ls.GetWorkflowExecution(ctx, "exec-waiting-approval")
	require.NoError(t, err)
	require.NotNil(t, wf)
	require.Equal(t, types.ExecutionStatusWaiting, wf.Status)
}

func TestMarkStaleExecutions_WaitingChildShieldsParent(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	defer ls.Close(ctx)

	old := time.Now().UTC().Add(-2 * time.Hour)
	parentID := "exec-parent-running"
	childReason := types.ExecutionReasonWaitingForAgentApproval

	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: parentID,
		RunID:       "run-shield",
		AgentNodeID: "node-caller",
		ReasonerID:  "orchestrate",
		NodeID:      "node-caller",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   old,
		CreatedAt:   old,
		UpdatedAt:   old,
	}))
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:       "exec-child-waiting",
		RunID:             "run-shield",
		ParentExecutionID: &parentID,
		AgentNodeID:       "node-pending",
		ReasonerID:        "work",
		NodeID:            "node-pending",
		Status:            types.ExecutionStatusWaiting,
		StatusReason:      &childReason,
		StartedAt:         old,
		CreatedAt:         old,
		UpdatedAt:         old,
	}))

	_, err := ls.db.ExecContext(ctx, `UPDATE executions SET updated_at = ?, created_at = ? WHERE execution_id IN (?, ?)`, old, old, parentID, "exec-child-waiting")
	require.NoError(t, err)

	marked, err := ls.MarkStaleExecutions(ctx, 30*time.Minute, 100)
	require.NoError(t, err)
	require.Equal(t, 0, marked, "parent execution with a waiting child must be shielded from stale reaping")

	parent, err := ls.GetExecutionRecord(ctx, parentID)
	require.NoError(t, err)
	require.NotNil(t, parent)
	require.Equal(t, types.ExecutionStatusRunning, parent.Status)
}

func TestMarkAgentExecutionsOrphaned_SkipsWaitingForAgentApproval(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	defer ls.Close(ctx)

	now := time.Now().UTC()
	reason := types.ExecutionReasonWaitingForAgentApproval
	runID := "run-orphan-approval"

	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  "exec-held-for-approval",
		RunID:        runID,
		AgentNodeID:  "node-pending",
		ReasonerID:   "work",
		NodeID:       "node-pending",
		Status:       types.ExecutionStatusWaiting,
		StatusReason: &reason,
		StartedAt:    now,
		CreatedAt:    now,
		UpdatedAt:    now,
	}))
	require.NoError(t, ls.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID:          runID,
		ExecutionID:         "exec-held-for-approval",
		AgentFieldRequestID: "req-orphan-1",
		RunID:               &runID,
		AgentNodeID:         "node-pending",
		ReasonerID:          "work",
		Status:              types.ExecutionStatusWaiting,
		StatusReason:        &reason,
		StartedAt:           now,
		CreatedAt:           now,
		UpdatedAt:           now,
	}))

	reaped, err := ls.MarkAgentExecutionsOrphaned(ctx, "node-pending", "agent_restart_orphaned")
	require.NoError(t, err)
	require.Equal(t, 0, reaped, "waiting_for_agent_approval executions must not be reaped on agent re-registration")

	execRec, err := ls.GetExecutionRecord(ctx, "exec-held-for-approval")
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusWaiting, execRec.Status)

	wfRec, err := ls.GetWorkflowExecution(ctx, "exec-held-for-approval")
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusWaiting, wfRec.Status)
}
