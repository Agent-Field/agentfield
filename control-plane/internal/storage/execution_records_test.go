package storage

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestQueryRunSummariesParsesTextTimestamps(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	const runID = "run-test-aggregate"
	base := time.Date(2024, 1, 2, 15, 4, 5, 0, time.UTC)

	executions := []*types.Execution{
		{
			ExecutionID: "exec-a",
			RunID:       runID,
			AgentNodeID: "agent-1",
			ReasonerID:  "reasoner.a",
			NodeID:      "node-a",
			Status:      string(types.ExecutionStatusSucceeded),
			StartedAt:   base.Add(-3 * time.Minute),
			CompletedAt: pointerTime(base.Add(-2 * time.Minute)),
			CreatedAt:   base.Add(-3 * time.Minute),
			UpdatedAt:   base.Add(-2 * time.Minute),
		},
		{
			ExecutionID: "exec-b",
			RunID:       runID,
			AgentNodeID: "agent-1",
			ReasonerID:  "reasoner.b",
			NodeID:      "node-b",
			Status:      string(types.ExecutionStatusRunning),
			StartedAt:   base.Add(-1 * time.Minute),
			CreatedAt:   base.Add(-1 * time.Minute),
			UpdatedAt:   base.Add(-30 * time.Second),
		},
	}

	for _, exec := range executions {
		require.NoError(t, ls.CreateExecutionRecord(ctx, exec))
	}
	results, _, err := ls.QueryRunSummaries(ctx, types.ExecutionFilter{})
	require.NoError(t, err)
	require.Len(t, results, 1)

	summary := results[0]
	require.Equal(t, runID, summary.RunID)
	require.Equal(t, 2, summary.TotalExecutions)
	require.False(t, summary.EarliestStarted.IsZero(), "earliest started should be parsed from TEXT timestamps")
	require.False(t, summary.LatestStarted.IsZero(), "latest started should be parsed from TEXT timestamps")
	require.Equal(t, summary.EarliestStarted, base.Add(-3*time.Minute))
	// LatestStarted comes from MAX(COALESCE(updated_at, started_at)).
	// CreateExecutionRecord always overwrites updated_at with time.Now(),
	// so LatestStarted will be approximately now, not the test's started_at.
	require.True(t, summary.LatestStarted.After(base), "latest started should be after the test base time")
}

func TestExecutionRestartedAsPersistsAcrossBothLocalReadModels(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	now := time.Now().UTC()
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "source-forward-pointer", RunID: "source-run", AgentNodeID: "node",
		NodeID: "node", ReasonerID: "reasoner", Status: types.ExecutionStatusFailed,
		StartedAt: now, CreatedAt: now, UpdatedAt: now,
	}))
	runID := "source-run"
	require.NoError(t, ls.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID: "source-run", ExecutionID: "source-forward-pointer", AgentFieldRequestID: "request",
		RunID: &runID, AgentNodeID: "node", ReasonerID: "reasoner", Status: string(types.ExecutionStatusFailed),
		StartedAt: now, CreatedAt: now, UpdatedAt: now,
	}))

	require.NoError(t, ls.SetExecutionRestartedAs(ctx, "source-forward-pointer", "successor-forward-pointer"))
	execution, err := ls.GetExecutionRecord(ctx, "source-forward-pointer")
	require.NoError(t, err)
	require.NotNil(t, execution.RestartedAsExecutionID)
	require.Equal(t, "successor-forward-pointer", *execution.RestartedAsExecutionID)
	workflow, err := ls.GetWorkflowExecution(ctx, "source-forward-pointer")
	require.NoError(t, err)
	require.NotNil(t, workflow.RestartedAsExecutionID)
	require.Equal(t, "successor-forward-pointer", *workflow.RestartedAsExecutionID)
}

func TestQueryExecutionRecordsFiltersInterruptedRoots(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	now := time.Now().UTC()
	orphan := "agent_restart_orphaned: old instance"
	shutdown := "control_plane_shutdown"
	other := "agent_error"
	parent := "root-orphan"
	restartedAs := "successor"
	rows := []*types.Execution{
		{ExecutionID: "root-orphan", RunID: "run-orphan", AgentNodeID: "node", NodeID: "node", ReasonerID: "reasoner", Status: types.ExecutionStatusFailed, StatusReason: &orphan, StartedAt: now},
		{ExecutionID: "root-shutdown", RunID: "run-shutdown", AgentNodeID: "node", NodeID: "node", ReasonerID: "reasoner", Status: types.ExecutionStatusFailed, StatusReason: &shutdown, StartedAt: now},
		{ExecutionID: "child-orphan", RunID: "run-orphan", ParentExecutionID: &parent, AgentNodeID: "node", NodeID: "node", ReasonerID: "reasoner", Status: types.ExecutionStatusFailed, StatusReason: &orphan, StartedAt: now},
		{ExecutionID: "root-other", RunID: "run-other", AgentNodeID: "node", NodeID: "node", ReasonerID: "reasoner", Status: types.ExecutionStatusFailed, StatusReason: &other, StartedAt: now},
		{ExecutionID: "root-already-restarted", RunID: "run-restarted", RestartedAsExecutionID: &restartedAs, AgentNodeID: "node", NodeID: "node", ReasonerID: "reasoner", Status: types.ExecutionStatusFailed, StatusReason: &orphan, StartedAt: now},
	}
	for _, row := range rows {
		require.NoError(t, ls.CreateExecutionRecord(ctx, row))
	}
	cutoff := now.Add(-time.Minute)
	got, err := ls.QueryExecutionRecords(ctx, types.ExecutionFilter{
		UpdatedAfter: &cutoff, TerminalOnly: true, RootOnly: true, WithoutRestartedAs: true,
		StatusReasons: []string{shutdown}, StatusReasonPrefixes: []string{"agent_restart_orphaned"},
		SortBy: "updated_at", Limit: 25,
	})
	require.NoError(t, err)
	require.Len(t, got, 2)
	ids := []string{got[0].ExecutionID, got[1].ExecutionID}
	require.ElementsMatch(t, []string{"root-orphan", "root-shutdown"}, ids)
}

func TestQueryRunSummariesSearchFilter(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	base := time.Date(2024, 1, 2, 15, 4, 5, 0, time.UTC)

	// Three runs with distinguishable run_id, agent_node_id and reasoner_id
	// so we can target each column of the LIKE search independently.
	executions := []*types.Execution{
		{
			ExecutionID: "exec-alpha",
			RunID:       "run-alpha",
			AgentNodeID: "billing-agent",
			ReasonerID:  "reasoner.charge",
			NodeID:      "node-a",
			Status:      string(types.ExecutionStatusSucceeded),
			StartedAt:   base,
			CreatedAt:   base,
			UpdatedAt:   base,
		},
		{
			ExecutionID: "exec-beta",
			RunID:       "run-beta",
			AgentNodeID: "shipping-agent",
			ReasonerID:  "reasoner.dispatch",
			NodeID:      "node-b",
			Status:      string(types.ExecutionStatusRunning),
			StartedAt:   base.Add(time.Minute),
			CreatedAt:   base.Add(time.Minute),
			UpdatedAt:   base.Add(time.Minute),
		},
		{
			ExecutionID: "exec-gamma",
			RunID:       "run-gamma",
			AgentNodeID: "notify-agent",
			ReasonerID:  "reasoner.charge-refund",
			NodeID:      "node-c",
			Status:      string(types.ExecutionStatusSucceeded),
			StartedAt:   base.Add(2 * time.Minute),
			CreatedAt:   base.Add(2 * time.Minute),
			UpdatedAt:   base.Add(2 * time.Minute),
		},
	}
	for _, exec := range executions {
		require.NoError(t, ls.CreateExecutionRecord(ctx, exec))
	}
	require.NoError(t, ls.UpdateWorkflowRunMetadata(ctx, "run-beta", func(namespaces map[string]json.RawMessage) error {
		namespaces[types.RunMetadataNamespace] = json.RawMessage(`{
			"display_name":"Outbound Release",
			"labels":["priority-customer","fulfillment"],
			"links":[{"label":"Do not search links","url":"https://metadata-link-only.test"}]
		}`)
		return nil
	}))
	require.NoError(t, ls.StoreWorkflowRun(ctx, &types.WorkflowRun{
		RunID: "run-alpha", RootWorkflowID: "run-alpha", Status: "succeeded",
		Metadata: json.RawMessage(`not-json`), CreatedAt: base, UpdatedAt: base,
	}))
	require.NoError(t, ls.StoreWorkflowRun(ctx, &types.WorkflowRun{
		RunID: "run-gamma", RootWorkflowID: "run-gamma", Status: "succeeded",
		Metadata: json.RawMessage(`{"run":{"labels":"legacy-wrong-shape"}}`), CreatedAt: base, UpdatedAt: base,
	}))

	// Sanity: no filter returns all three runs.
	all, _, err := ls.QueryRunSummaries(ctx, types.ExecutionFilter{})
	require.NoError(t, err)
	require.Len(t, all, 3)

	runIDs := func(rows []*RunSummaryAggregation) []string {
		out := make([]string, 0, len(rows))
		for _, r := range rows {
			out = append(out, r.RunID)
		}
		return out
	}

	// Match on run_id.
	term := "alpha"
	got, total, err := ls.QueryRunSummaries(ctx, types.ExecutionFilter{Search: &term})
	require.NoError(t, err)
	require.Equal(t, 1, total)
	require.ElementsMatch(t, []string{"run-alpha"}, runIDs(got))

	// Match on agent_node_id.
	term = "shipping"
	got, total, err = ls.QueryRunSummaries(ctx, types.ExecutionFilter{Search: &term})
	require.NoError(t, err)
	require.Equal(t, 1, total)
	require.ElementsMatch(t, []string{"run-beta"}, runIDs(got))

	// Match on reasoner_id — should return both "charge" and "charge-refund" runs.
	term = "charge"
	got, total, err = ls.QueryRunSummaries(ctx, types.ExecutionFilter{Search: &term})
	require.NoError(t, err)
	require.Equal(t, 2, total)
	require.ElementsMatch(t, []string{"run-alpha", "run-gamma"}, runIDs(got))

	// Match on the client-settable display name.
	term = "Outbound Release"
	got, total, err = ls.QueryRunSummaries(ctx, types.ExecutionFilter{Search: &term})
	require.NoError(t, err)
	require.Equal(t, 1, total)
	require.ElementsMatch(t, []string{"run-beta"}, runIDs(got))

	// Match on a client-settable label.
	term = "priority-customer"
	got, total, err = ls.QueryRunSummaries(ctx, types.ExecutionFilter{Search: &term})
	require.NoError(t, err)
	require.Equal(t, 1, total)
	require.ElementsMatch(t, []string{"run-beta"}, runIDs(got))

	// Links and provenance are intentionally not part of identity search.
	term = "metadata-link-only"
	got, total, err = ls.QueryRunSummaries(ctx, types.ExecutionFilter{Search: &term})
	require.NoError(t, err)
	require.Zero(t, total)
	require.Empty(t, got)

	// No match → empty result set, not an error.
	term = "nonexistent-needle"
	got, total, err = ls.QueryRunSummaries(ctx, types.ExecutionFilter{Search: &term})
	require.NoError(t, err)
	require.Equal(t, 0, total)
	require.Empty(t, got)
}

func TestRunMetadataSearchPredicatesCoverSQLiteAndPostgres(t *testing.T) {
	sqlitePredicate := runMetadataSearchPredicate("local")
	require.Contains(t, sqlitePredicate, "json_valid")
	require.Contains(t, sqlitePredicate, "json_each")
	require.NotContains(t, sqlitePredicate, "jsonb_array_elements_text")
	require.Equal(t, 2, strings.Count(sqlitePredicate, "?"))

	postgresPredicate := runMetadataSearchPredicate("postgres")
	require.Contains(t, postgresPredicate, "metadata->'run'->>'display_name'")
	require.Contains(t, postgresPredicate, "jsonb_array_elements_text")
	require.Contains(t, postgresPredicate, "jsonb_typeof")
	require.NotContains(t, postgresPredicate, "json_each")
	require.Equal(t, 2, strings.Count(postgresPredicate, "?"))
}

func TestQueryRunSummariesIncludesRootErrorFields(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	runID := "run-root-error-fields"
	base := time.Date(2024, 2, 10, 9, 0, 0, 0, time.UTC)
	rootCategory := "concurrency_limit"
	rootMessage := "agent test-slow has reached max concurrent executions (3)"
	rootExecutionID := "exec-root"

	root := &types.Execution{
		ExecutionID:  rootExecutionID,
		RunID:        runID,
		AgentNodeID:  "test-slow",
		ReasonerID:   "slow_task",
		NodeID:       "node-root",
		Status:       string(types.ExecutionStatusFailed),
		StatusReason: &rootCategory,
		ErrorMessage: &rootMessage,
		StartedAt:    base,
		CreatedAt:    base,
		UpdatedAt:    base,
	}
	child := &types.Execution{
		ExecutionID:       "exec-child",
		RunID:             runID,
		ParentExecutionID: &rootExecutionID,
		AgentNodeID:       "test-slow",
		ReasonerID:        "child_task",
		NodeID:            "node-child",
		Status:            string(types.ExecutionStatusFailed),
		StartedAt:         base.Add(1 * time.Second),
		CreatedAt:         base.Add(1 * time.Second),
		UpdatedAt:         base.Add(1 * time.Second),
	}

	require.NoError(t, ls.CreateExecutionRecord(ctx, root))
	require.NoError(t, ls.CreateExecutionRecord(ctx, child))

	results, total, err := ls.QueryRunSummaries(ctx, types.ExecutionFilter{})
	require.NoError(t, err)
	require.Equal(t, 1, total)
	require.Len(t, results, 1)
	require.Equal(t, runID, results[0].RunID)
	require.NotNil(t, results[0].RootErrorCategory)
	require.Equal(t, rootCategory, *results[0].RootErrorCategory)
	require.NotNil(t, results[0].RootErrorMessage)
	require.Equal(t, rootMessage, *results[0].RootErrorMessage)
}

func TestGetRunAggregationIncludesRootErrorFields(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	runID := "run-root-error-get-aggregation"
	base := time.Date(2024, 2, 10, 10, 0, 0, 0, time.UTC)
	rootCategory := "concurrency_limit"
	rootMessage := "agent test-slow has reached max concurrent executions (3)"

	root := &types.Execution{
		ExecutionID:  "exec-root",
		RunID:        runID,
		AgentNodeID:  "test-slow",
		ReasonerID:   "slow_task",
		NodeID:       "node-root",
		Status:       string(types.ExecutionStatusFailed),
		StatusReason: &rootCategory,
		ErrorMessage: &rootMessage,
		StartedAt:    base,
		CreatedAt:    base,
		UpdatedAt:    base,
	}

	require.NoError(t, ls.CreateExecutionRecord(ctx, root))

	agg, err := ls.getRunAggregation(ctx, runID)
	require.NoError(t, err)
	require.NotNil(t, agg)
	require.NotNil(t, agg.RootErrorCategory)
	require.Equal(t, rootCategory, *agg.RootErrorCategory)
	require.NotNil(t, agg.RootErrorMessage)
	require.Equal(t, rootMessage, *agg.RootErrorMessage)
}

func TestQueryRunSummariesActiveOnly(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	base := time.Date(2024, 3, 1, 8, 0, 0, 0, time.UTC)
	rootActive := "exec-active-root"

	executions := []*types.Execution{
		// Run with one running root and one succeeded child → active.
		{
			ExecutionID: rootActive,
			RunID:       "run-active",
			AgentNodeID: "agent-x",
			ReasonerID:  "review",
			NodeID:      "node-x",
			Status:      string(types.ExecutionStatusRunning),
			StartedAt:   base,
			CreatedAt:   base,
			UpdatedAt:   base,
		},
		{
			ExecutionID:       "exec-active-child",
			RunID:             "run-active",
			ParentExecutionID: &rootActive,
			AgentNodeID:       "agent-x",
			ReasonerID:        "intake_phase",
			NodeID:            "node-x",
			Status:            string(types.ExecutionStatusSucceeded),
			StartedAt:         base.Add(time.Second),
			CreatedAt:         base.Add(time.Second),
			UpdatedAt:         base.Add(time.Second),
		},
		// Fully terminal run → excluded.
		{
			ExecutionID: "exec-done",
			RunID:       "run-done",
			AgentNodeID: "agent-x",
			ReasonerID:  "review",
			NodeID:      "node-x",
			Status:      string(types.ExecutionStatusSucceeded),
			StartedAt:   base,
			CreatedAt:   base,
			UpdatedAt:   base,
		},
		// Queued-only run → active. A Status="running" pre-filter would miss
		// this one; ActiveOnly must not.
		{
			ExecutionID: "exec-queued",
			RunID:       "run-queued",
			AgentNodeID: "agent-y",
			ReasonerID:  "plan",
			NodeID:      "node-y",
			Status:      string(types.ExecutionStatusQueued),
			StartedAt:   base,
			CreatedAt:   base,
			UpdatedAt:   base,
		},
		// Paused-only run → active. Paused is non-terminal; a pause-wedged
		// run vanishing from the in-flight view was the original bug this
		// surface exists to expose.
		{
			ExecutionID: "exec-paused",
			RunID:       "run-paused",
			AgentNodeID: "agent-x",
			ReasonerID:  "plan",
			NodeID:      "node-x",
			Status:      string(types.ExecutionStatusPaused),
			StartedAt:   base,
			CreatedAt:   base,
			UpdatedAt:   base,
		},
	}
	crossRoot := "exec-cross-root"
	executions = append(executions,
		// Cross-agent run: running root on agent-x, terminal child on
		// agent-y. The agent-y filter must still return this run — with the
		// agent-x rows in its counts and the agent-x root fields intact.
		&types.Execution{
			ExecutionID: crossRoot,
			RunID:       "run-cross",
			AgentNodeID: "agent-x",
			ReasonerID:  "orchestrate",
			NodeID:      "node-x",
			Status:      string(types.ExecutionStatusRunning),
			StartedAt:   base,
			CreatedAt:   base,
			UpdatedAt:   base,
		},
		&types.Execution{
			ExecutionID:       "exec-cross-child",
			RunID:             "run-cross",
			ParentExecutionID: &crossRoot,
			AgentNodeID:       "agent-y",
			ReasonerID:        "summarize",
			NodeID:            "node-y",
			Status:            string(types.ExecutionStatusSucceeded),
			StartedAt:         base.Add(time.Second),
			CreatedAt:         base.Add(time.Second),
			UpdatedAt:         base.Add(time.Second),
		},
	)
	for _, exec := range executions {
		require.NoError(t, ls.CreateExecutionRecord(ctx, exec))
	}

	results, total, err := ls.QueryRunSummaries(ctx, types.ExecutionFilter{ActiveOnly: true})
	require.NoError(t, err)
	require.Equal(t, 4, total)
	require.Len(t, results, 4)

	byRunID := map[string]*RunSummaryAggregation{}
	for _, r := range results {
		byRunID[r.RunID] = r
	}
	require.Contains(t, byRunID, "run-active")
	require.Contains(t, byRunID, "run-queued")
	require.Contains(t, byRunID, "run-paused")
	require.Contains(t, byRunID, "run-cross")
	require.NotContains(t, byRunID, "run-done")

	// ActiveOnly filters whole runs, not rows: the surviving run's terminal
	// children must still be counted.
	active := byRunID["run-active"]
	require.Equal(t, 2, active.TotalExecutions)
	require.Equal(t, 1, active.StatusCounts[string(types.ExecutionStatusSucceeded)])
	require.Equal(t, 1, active.StatusCounts[string(types.ExecutionStatusRunning)])
	require.Equal(t, 1, active.ActiveExecutions)

	// AgentNodeID keeps whole runs that touched the agent — including
	// run-cross, whose only agent-y execution is already terminal, and whose
	// counts and root fields must reflect ALL rows, not just agent-y's.
	agent := "agent-y"
	results, total, err = ls.QueryRunSummaries(ctx, types.ExecutionFilter{ActiveOnly: true, AgentNodeID: &agent})
	require.NoError(t, err)
	require.Equal(t, 2, total)
	require.Len(t, results, 2)
	byRunID = map[string]*RunSummaryAggregation{}
	for _, r := range results {
		byRunID[r.RunID] = r
	}
	require.Contains(t, byRunID, "run-queued")
	cross := byRunID["run-cross"]
	require.NotNil(t, cross)
	require.Equal(t, 2, cross.TotalExecutions)
	require.Equal(t, 1, cross.StatusCounts[string(types.ExecutionStatusRunning)])
	require.Equal(t, 1, cross.StatusCounts[string(types.ExecutionStatusSucceeded)])
	require.Equal(t, crossRoot, derefOrEmptyTest(cross.RootExecutionID))
	require.Equal(t, "agent-x", derefOrEmptyTest(cross.RootAgentNodeID))
}

func derefOrEmptyTest(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}

// TestQueryRunSummariesSessionRunMembership reproduces the live wedge-heuristic
// false alarm: a session-scoped /executions/active poll must count a run's
// in-process child executions even though only the root row carries session_id.
// Child records created through the workflow-execution-events path (SDK
// CallLocal) are persisted without a session_id, so a row-level session_id = ?
// filter collapsed the whole run to its root alone (total/active stuck at 1,
// latest_activity frozen at dispatch). The filter is run-level membership.
func TestQueryRunSummariesSessionRunMembership(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	base := time.Date(2024, 4, 1, 8, 0, 0, 0, time.UTC)
	session := "claude-subharness-test"
	rootID := "exec-session-root"

	sessionRun := []*types.Execution{
		// Root carries the session id (set by the dispatch path).
		{
			ExecutionID: rootID,
			RunID:       "run-session",
			AgentNodeID: "pr-af-go",
			ReasonerID:  "review",
			NodeID:      "pr-af-go",
			Status:      string(types.ExecutionStatusRunning),
			SessionID:   &session,
			StartedAt:   base,
			CreatedAt:   base,
			UpdatedAt:   base,
		},
	}
	// Two in-process child calls with NO session_id — the shape the
	// workflow-execution-events path persists. One still running, one done.
	childStatuses := []string{
		string(types.ExecutionStatusSucceeded),
		string(types.ExecutionStatusRunning),
	}
	for i, status := range childStatuses {
		child := &types.Execution{
			ExecutionID:       "exec-session-child-" + string(rune('a'+i)),
			RunID:             "run-session",
			ParentExecutionID: &rootID,
			AgentNodeID:       "pr-af-go",
			ReasonerID:        "verify_obligation",
			NodeID:            "pr-af-go",
			Status:            status,
			// SessionID deliberately nil.
			StartedAt: base.Add(time.Duration(i+1) * time.Minute),
			CreatedAt: base.Add(time.Duration(i+1) * time.Minute),
			UpdatedAt: base.Add(time.Duration(i+1) * time.Minute),
		}
		sessionRun = append(sessionRun, child)
	}
	// A second run in a different session that must NOT leak into the results.
	otherSession := "someone-else"
	sessionRun = append(sessionRun, &types.Execution{
		ExecutionID: "exec-other-root",
		RunID:       "run-other",
		AgentNodeID: "pr-af-go",
		ReasonerID:  "review",
		NodeID:      "pr-af-go",
		Status:      string(types.ExecutionStatusRunning),
		SessionID:   &otherSession,
		StartedAt:   base,
		CreatedAt:   base,
		UpdatedAt:   base,
	})
	for _, exec := range sessionRun {
		require.NoError(t, ls.CreateExecutionRecord(ctx, exec))
	}

	results, total, err := ls.QueryRunSummaries(ctx, types.ExecutionFilter{
		ActiveOnly: true,
		SessionID:  &session,
	})
	require.NoError(t, err)
	require.Equal(t, 1, total)
	require.Len(t, results, 1)

	run := results[0]
	require.Equal(t, "run-session", run.RunID)
	// Root + both children counted — not collapsed to the root alone.
	require.Equal(t, 3, run.TotalExecutions)
	require.Equal(t, 2, run.StatusCounts[string(types.ExecutionStatusRunning)])
	require.Equal(t, 1, run.StatusCounts[string(types.ExecutionStatusSucceeded)])
	require.Equal(t, 2, run.ActiveExecutions)
	// Run's session id is still reported from the root row.
	require.Equal(t, session, derefOrEmptyTest(run.SessionID))

	// The other session's run must not appear.
	other, otherTotal, err := ls.QueryRunSummaries(ctx, types.ExecutionFilter{
		ActiveOnly: true,
		SessionID:  &otherSession,
	})
	require.NoError(t, err)
	require.Equal(t, 1, otherTotal)
	require.Len(t, other, 1)
	require.Equal(t, "run-other", other[0].RunID)
	require.Equal(t, 1, other[0].TotalExecutions)
}

func TestQueryRunSummariesClampsLimit(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	base := time.Date(2024, 3, 1, 8, 0, 0, 0, time.UTC)
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-clamp",
		RunID:       "run-clamp",
		AgentNodeID: "agent-x",
		ReasonerID:  "review",
		NodeID:      "node-x",
		Status:      string(types.ExecutionStatusSucceeded),
		StartedAt:   base,
		CreatedAt:   base,
		UpdatedAt:   base,
	}))

	// Limit pre-sizes the result slices; without the maxRunSummaryLimit clamp
	// this request would attempt a multi-gigabyte allocation before reading a
	// single row.
	results, total, err := ls.QueryRunSummaries(ctx, types.ExecutionFilter{Limit: math.MaxInt32})
	require.NoError(t, err)
	require.Equal(t, 1, total)
	require.Len(t, results, 1)
	require.Equal(t, "run-clamp", results[0].RunID)
}

// Contract: a page past the last run is an empty page with the true total,
// whatever the offset is, and answering it never sizes an allocation from the
// offset. The runs API derives offset from an unbounded page number
// ((page-1)*page_size), and an offset of 80 billion used to be a fatal
// "runtime: out of memory" in the activity-index page path, which no
// recover() catches, so one request took the control plane down.
func TestQueryRunSummariesOffsetPastLastRunIsAnEmptyPage(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	base := time.Date(2024, 3, 1, 8, 0, 0, 0, time.UTC)
	statuses := []types.ExecutionStatus{
		types.ExecutionStatusSucceeded,
		types.ExecutionStatusFailed,
		types.ExecutionStatusRunning,
	}
	for i, status := range statuses {
		at := base.Add(time.Duration(i) * time.Minute)
		require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID: fmt.Sprintf("exec-past-%d", i),
			RunID:       fmt.Sprintf("run-past-%d", i),
			AgentNodeID: "agent-x",
			ReasonerID:  "review",
			NodeID:      "node-x",
			Status:      string(status),
			StartedAt:   at,
			CreatedAt:   at,
			UpdatedAt:   at,
		}))
	}

	succeeded := string(types.ExecutionStatusSucceeded)
	filters := map[string]struct {
		filter types.ExecutionFilter
		total  int
	}{
		// Unfiltered newest-first: the activity-index path.
		"newest-first": {types.ExecutionFilter{SortBy: "updated_at", SortDescending: true}, 3},
		"default":      {types.ExecutionFilter{}, 3},
		// Other orders and filtered lists take the grouped page query.
		"oldest-first": {types.ExecutionFilter{SortBy: "updated_at"}, 3},
		"by-status":    {types.ExecutionFilter{Status: &succeeded}, 1},
		"active-only":  {types.ExecutionFilter{ActiveOnly: true}, 1},
	}
	offsets := []int{3, 4, 1000, math.MaxInt32, 80_000_000_000, math.MaxInt - 100, math.MaxInt}

	for name, tc := range filters {
		for _, offset := range offsets {
			f := tc.filter
			f.Limit = 200
			f.Offset = offset
			results, total, err := ls.QueryRunSummaries(ctx, f)
			require.NoError(t, err, "%s offset %d", name, offset)
			require.Equal(t, tc.total, total, "%s offset %d", name, offset)
			require.Empty(t, results, "%s offset %d", name, offset)
		}
	}

	// The last run is still reachable at the largest in-range offset, and one
	// past it is empty.
	last, total, err := ls.QueryRunSummaries(ctx, types.ExecutionFilter{
		SortBy: "updated_at", SortDescending: true, Limit: 200, Offset: 2,
	})
	require.NoError(t, err)
	require.Equal(t, 3, total)
	require.Len(t, last, 1)
	require.Equal(t, "run-past-0", last[0].RunID)

	// The page scan is safe on its own too, for a caller that skips
	// QueryRunSummaries' bound.
	ids, err := ls.recentRunIDsByActivity(ctx, 80_000_000_000, 200)
	require.NoError(t, err)
	require.Empty(t, ids)
}

func pointerTime(t time.Time) *time.Time {
	return &t
}

func TestGetExecutionRecordsBatch(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	base := time.Date(2024, 3, 4, 5, 6, 7, 0, time.UTC)

	seeded := []*types.Execution{
		{
			ExecutionID: "batch-exec-1",
			RunID:       "run-batch",
			AgentNodeID: "agent-1",
			ReasonerID:  "reasoner.a",
			NodeID:      "node-1",
			Status:      string(types.ExecutionStatusSucceeded),
			StartedAt:   base,
			CreatedAt:   base,
			UpdatedAt:   base,
		},
		{
			ExecutionID: "batch-exec-2",
			RunID:       "run-batch",
			AgentNodeID: "agent-1",
			ReasonerID:  "reasoner.b",
			NodeID:      "node-1",
			Status:      string(types.ExecutionStatusRunning),
			StartedAt:   base.Add(time.Minute),
			CreatedAt:   base.Add(time.Minute),
			UpdatedAt:   base.Add(time.Minute),
		},
		{
			ExecutionID: "batch-exec-3",
			RunID:       "run-batch",
			AgentNodeID: "agent-1",
			ReasonerID:  "reasoner.c",
			NodeID:      "node-1",
			Status:      string(types.ExecutionStatusFailed),
			StartedAt:   base.Add(2 * time.Minute),
			CreatedAt:   base.Add(2 * time.Minute),
			UpdatedAt:   base.Add(2 * time.Minute),
		},
	}
	for _, exec := range seeded {
		require.NoError(t, ls.CreateExecutionRecord(ctx, exec))
	}

	// Mixed list: existing + missing IDs.
	requested := []string{"batch-exec-2", "batch-exec-missing", "batch-exec-1", "also-missing"}
	result, err := ls.GetExecutionRecordsBatch(ctx, requested)
	require.NoError(t, err)
	require.Len(t, result, 2)
	require.Contains(t, result, "batch-exec-1")
	require.Contains(t, result, "batch-exec-2")
	require.NotContains(t, result, "batch-exec-missing")
	require.Equal(t, "reasoner.b", result["batch-exec-2"].ReasonerID)

	// Empty input is a no-op.
	empty, err := ls.GetExecutionRecordsBatch(ctx, nil)
	require.NoError(t, err)
	require.NotNil(t, empty)
	require.Empty(t, empty)

	// Over-sized batch is rejected without hitting the DB.
	oversized := make([]string, maxBatchExecutionIDs+1)
	for i := range oversized {
		oversized[i] = "x"
	}
	_, err = ls.GetExecutionRecordsBatch(ctx, oversized)
	require.Error(t, err)
}

// A parent marked awaiting_child (the awaiter-status cascade) must not keep
// that marker once a completion writer moves it to a terminal status. The
// completion paths set Status without touching StatusReason, so the clear
// lives in UpdateExecutionRecord itself rather than at each call site.
func TestUpdateExecutionRecordClearsAwaitingChildReasonOnTerminalStatus(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	now := time.Now().UTC()
	reason := types.ExecutionReasonAwaitingChild
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-awaiter-parent", RunID: "run-awaiter", AgentNodeID: "node",
		NodeID: "node", ReasonerID: "reasoner", Status: types.ExecutionStatusRunning,
		StatusReason: &reason, StartedAt: now, CreatedAt: now, UpdatedAt: now,
	}))

	// The shape of completeExecution: terminal status, StatusReason untouched.
	updated, err := ls.UpdateExecutionRecord(ctx, "exec-awaiter-parent", func(current *types.Execution) (*types.Execution, error) {
		current.Status = types.ExecutionStatusSucceeded
		return current, nil
	})
	require.NoError(t, err)
	assert.Nil(t, updated.StatusReason, "the returned record must not carry the awaiter marker")
	exec, err := ls.GetExecutionRecord(ctx, "exec-awaiter-parent")
	require.NoError(t, err)
	assert.Equal(t, types.ExecutionStatusSucceeded, exec.Status)
	assert.Nil(t, exec.StatusReason, "the persisted row must not carry the awaiter marker")
}

// The workflow-execution mirror is marked by the same awaiter handler and has
// its own RMW seam; it must clear the marker the same way.
func TestUpdateWorkflowExecutionClearsAwaitingChildReasonOnTerminalStatus(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	now := time.Now().UTC()
	reason := types.ExecutionReasonAwaitingChild
	// Seeded RUNNING with the marker still set: the awaiter's RUNNING flip
	// clears the executions row, but a writer that mirrors the row without
	// the reason (e.g. shutdown reconciliation) can leave the marker here.
	require.NoError(t, ls.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID: "wf-awaiter", ExecutionID: "exec-awaiter-wf", AgentNodeID: "node",
		RunID: ptrString("run-awaiter"), Status: string(types.ExecutionStatusRunning),
		StatusReason: &reason, StartedAt: now, CreatedAt: now, UpdatedAt: now,
	}))

	// The shape of updateWorkflowExecutionFinalState: terminal status, reason untouched.
	require.NoError(t, ls.UpdateWorkflowExecution(ctx, "exec-awaiter-wf", func(current *types.WorkflowExecution) (*types.WorkflowExecution, error) {
		current.Status = string(types.ExecutionStatusSucceeded)
		return current, nil
	}))
	wf, err := ls.GetWorkflowExecution(ctx, "exec-awaiter-wf")
	require.NoError(t, err)
	require.NotNil(t, wf)
	assert.Equal(t, string(types.ExecutionStatusSucceeded), wf.Status)
	assert.Nil(t, wf.StatusReason, "the workflow-execution mirror must not carry the awaiter marker")
}

func TestUpdateExecutionRecordKeepsAwaitingChildReasonWhileNonTerminal(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	now := time.Now().UTC()
	reason := types.ExecutionReasonAwaitingChild
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-awaiter-live", RunID: "run-awaiter", AgentNodeID: "node",
		NodeID: "node", ReasonerID: "reasoner", Status: types.ExecutionStatusWaiting,
		StatusReason: &reason, StartedAt: now, CreatedAt: now, UpdatedAt: now,
	}))

	// A non-terminal write must leave the marker alone: the parent is still
	// waiting, and the awaiter handler's RUNNING flip keys off this value.
	_, err := ls.UpdateExecutionRecord(ctx, "exec-awaiter-live", func(current *types.Execution) (*types.Execution, error) {
		current.Status = types.ExecutionStatusWaiting
		return current, nil
	})
	require.NoError(t, err)
	exec, err := ls.GetExecutionRecord(ctx, "exec-awaiter-live")
	require.NoError(t, err)
	require.NotNil(t, exec.StatusReason)
	assert.Equal(t, types.ExecutionReasonAwaitingChild, *exec.StatusReason)
}

func TestUpdateExecutionRecordKeepsOwnReasonOnTerminalStatus(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	now := time.Now().UTC()
	own := "child_call_failed"
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-own-reason", RunID: "run-awaiter", AgentNodeID: "node",
		NodeID: "node", ReasonerID: "reasoner", Status: types.ExecutionStatusRunning,
		StatusReason: &own, StartedAt: now, CreatedAt: now, UpdatedAt: now,
	}))

	_, err := ls.UpdateExecutionRecord(ctx, "exec-own-reason", func(current *types.Execution) (*types.Execution, error) {
		current.Status = types.ExecutionStatusFailed
		return current, nil
	})
	require.NoError(t, err)
	exec, err := ls.GetExecutionRecord(ctx, "exec-own-reason")
	require.NoError(t, err)
	require.NotNil(t, exec.StatusReason, "a reason that describes the outcome must be kept")
	assert.Equal(t, own, *exec.StatusReason)
}
