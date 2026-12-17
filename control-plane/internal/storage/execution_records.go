package storage

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// staleTimestampExpr returns the SQL expression used to compare an execution's
// most recent activity timestamp against the stale cutoff.
//
// SQLite stores timestamps as text and compares them lexically. When a host
// runs in a non-UTC timezone, time.Now() persists values carrying a local zone
// offset (e.g. "...-05:00"), and a fresh local value can sort BEFORE a UTC
// cutoff even though its instant is newer, wrongly reaping active executions
// (#1040). Wrapping the value in julianday() forces an instant-aware numeric
// comparison that is offset-correct.
//
// Postgres columns are timestamptz and already compare by instant, and
// julianday() does not exist there, so Postgres keeps the plain expression.
func (ls *LocalStorage) staleTimestampExpr(col string) string {
	if ls.requireSQLDB().Mode() == "postgres" {
		return col
	}
	return "julianday(" + col + ")"
}

// childTerminalRecencyExpr returns an expression for "the later of a child's
// control-plane record time (updated_at) and its agent-reported completion
// time (completed_at)". completed_at is stored verbatim from the agent, so on a
// skewed agent clock or a callback that took a while to land it can already be
// older than the cutoff at the moment the control plane writes the terminal row
// (issue #1059 review). updated_at is the control plane's own write clock, so
// taking the maximum shields the parent whenever EITHER clock says the child
// finished after the cutoff. On the executions table a terminal row's
// updated_at is frozen (terminal->terminal is rejected), so this cannot shield
// indefinitely.
func (ls *LocalStorage) childTerminalRecencyExpr() string {
	if ls.requireSQLDB().Mode() == "postgres" {
		return "GREATEST(COALESCE(c.completed_at, c.updated_at), COALESCE(c.updated_at, c.completed_at))"
	}
	return "MAX(julianday(COALESCE(c.completed_at, c.updated_at)), julianday(COALESCE(c.updated_at, c.completed_at)))"
}

// maxNodesForDepthCalc caps the number of executions for which we compute DAG depth to avoid heavy queries.
const maxNodesForDepthCalc = 1000

// CreateExecutionRecord inserts a new execution row using the simplified schema.
func (ls *LocalStorage) CreateExecutionRecord(ctx context.Context, exec *types.Execution) error {
	if exec == nil {
		return fmt.Errorf("nil execution payload")
	}

	db := ls.requireSQLDB()

	now := time.Now().UTC()
	if exec.StartedAt.IsZero() {
		exec.StartedAt = now
	}
	exec.CreatedAt = now
	exec.UpdatedAt = now

	insert := `
		INSERT INTO executions (
			execution_id, run_id, parent_execution_id,
			agent_node_id, instance_id, restarted_as_execution_id, reasoner_id, node_id, caller_did,
			status, status_reason, input_payload, result_payload, error_message,
			input_uri, result_uri,
			session_id, actor_id,
			started_at, completed_at, duration_ms,
			notes,
			created_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`

	// Serialize notes to JSON
	var notesJSON []byte
	if len(exec.Notes) > 0 {
		var err error
		notesJSON, err = json.Marshal(exec.Notes)
		if err != nil {
			return fmt.Errorf("marshal notes: %w", err)
		}
	}

	_, err := db.ExecContext(
		ctx,
		insert,
		exec.ExecutionID,
		exec.RunID,
		exec.ParentExecutionID,
		exec.AgentNodeID,
		exec.InstanceID,
		exec.RestartedAsExecutionID,
		exec.ReasonerID,
		exec.NodeID,
		exec.CallerDID,
		exec.Status,
		exec.StatusReason,
		bytesOrNil(exec.InputPayload),
		bytesOrNil(exec.ResultPayload),
		exec.ErrorMessage,
		exec.InputURI,
		exec.ResultURI,
		exec.SessionID,
		exec.ActorID,
		// started_at is stored in UTC: SQLite compares it as stored text,
		// so a row written in another zone would sort and filter by the
		// wrong instant.
		exec.StartedAt.UTC(),
		utcTimePtr(exec.CompletedAt),
		exec.DurationMS,
		notesJSON,
		exec.CreatedAt,
		exec.UpdatedAt,
	)
	if err != nil {
		return fmt.Errorf("insert execution: %w", err)
	}

	if types.IsTerminalExecutionStatus(exec.Status) {
		ls.notifyExecutionTerminal(exec.ExecutionID)
	}

	return nil
}

// GetExecutionRecord fetches a single execution row by execution_id.
func (ls *LocalStorage) GetExecutionRecord(ctx context.Context, executionID string) (*types.Execution, error) {
	query := `
		SELECT execution_id, run_id, parent_execution_id,
		       agent_node_id, COALESCE(instance_id, ''), restarted_as_execution_id, reasoner_id, node_id, COALESCE(caller_did, ''),
		       status, status_reason, input_payload, result_payload, error_message,
		       input_uri, result_uri,
		       session_id, actor_id,
		       started_at, completed_at, duration_ms,
		       notes,
		       created_at, updated_at
		FROM executions
	WHERE execution_id = ?`

	db := ls.requireSQLDB()
	row := db.QueryRowContext(ctx, query, executionID)
	exec, err := scanExecution(row)
	if err != nil || exec == nil {
		return exec, err
	}

	ls.enrichExecutionWebhook(ctx, exec, true)
	return exec, nil
}

// maxBatchExecutionIDs caps the number of execution IDs a single batch
// fetch may query, guarding against unbounded IN-clause expansion.
const maxBatchExecutionIDs = 500

// GetExecutionRecordsBatch fetches multiple execution rows by execution_id in
// a single query. IDs that do not exist are simply absent from the returned
// map. An empty input returns an empty (non-nil) map without hitting the DB.
func (ls *LocalStorage) GetExecutionRecordsBatch(ctx context.Context, executionIDs []string) (map[string]*types.Execution, error) {
	result := make(map[string]*types.Execution, len(executionIDs))
	if len(executionIDs) == 0 {
		return result, nil
	}
	if len(executionIDs) > maxBatchExecutionIDs {
		return nil, fmt.Errorf("batch fetch supports at most %d execution IDs, got %d", maxBatchExecutionIDs, len(executionIDs))
	}

	db := ls.requireSQLDB()

	placeholders := strings.TrimSuffix(strings.Repeat("?,", len(executionIDs)), ",")
	query := fmt.Sprintf(`
		SELECT execution_id, run_id, parent_execution_id,
		       agent_node_id, COALESCE(instance_id, ''), restarted_as_execution_id, reasoner_id, node_id, COALESCE(caller_did, ''),
		       status, status_reason, input_payload, result_payload, error_message,
		       input_uri, result_uri,
		       session_id, actor_id,
		       started_at, completed_at, duration_ms,
		       notes,
		       created_at, updated_at
		FROM executions
		WHERE execution_id IN (%s)`, placeholders)

	args := make([]interface{}, len(executionIDs))
	for i, id := range executionIDs {
		args[i] = id
	}

	rows, err := db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("batch query executions: %w", err)
	}
	defer rows.Close()

	for rows.Next() {
		exec, err := scanExecution(rows)
		if err != nil {
			return nil, err
		}
		result[exec.ExecutionID] = exec
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate batch executions: %w", err)
	}

	// Reuse the batched webhook-registration lookup so we don't issue one
	// HasExecutionWebhook query per execution (the same N+1 we're fixing).
	found := make([]*types.Execution, 0, len(result))
	for _, exec := range result {
		found = append(found, exec)
	}
	ls.populateWebhookRegistration(ctx, found)

	return result, nil
}

// UpdateExecutionRecord applies an update callback atomically. The callback mutates a
// types.Execution copy and the result gets persisted.
func (ls *LocalStorage) UpdateExecutionRecord(ctx context.Context, executionID string, updater func(*types.Execution) (*types.Execution, error)) (*types.Execution, error) {
	if updater == nil {
		return nil, fmt.Errorf("nil updater")
	}

	db := ls.requireSQLDB()
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return nil, fmt.Errorf("begin transaction: %w", err)
	}
	defer rollbackTx(tx, "UpdateExecutionRecord:"+executionID)

	// Lock the row for the duration of the read-modify-write (postgres only;
	// see forUpdate). A concurrent updater blocks here until this transaction
	// commits, then re-reads the committed row instead of a stale snapshot.
	row := tx.QueryRowContext(ctx, `
		SELECT execution_id, run_id, parent_execution_id,
		       agent_node_id, COALESCE(instance_id, ''), restarted_as_execution_id, reasoner_id, node_id, COALESCE(caller_did, ''),
		       status, status_reason, input_payload, result_payload, error_message,
		       input_uri, result_uri,
		       session_id, actor_id,
		       started_at, completed_at, duration_ms,
		       notes,
		       created_at, updated_at
		FROM executions
		WHERE execution_id = ?`+tx.forUpdate(), executionID)

	current, err := scanExecution(row)
	if err != nil {
		return nil, err
	}
	wasTerminal := current != nil && types.IsTerminalExecutionStatus(current.Status)

	updated, err := updater(current)
	if err != nil {
		return nil, err
	}
	if updated == nil {
		if err := tx.Commit(); err != nil {
			return nil, fmt.Errorf("commit execution update: %w", err)
		}
		ls.enrichExecutionWebhook(ctx, current, true)
		return current, nil
	}
	updated.UpdatedAt = time.Now().UTC()
	// A terminal row must not keep the awaiter-cascade marker (it described
	// the wait, not the outcome). Done here so every completion path gets it.
	updated.StatusReason = types.ClearAwaitingChildReasonOnTerminalStatus(updated.Status, updated.StatusReason)

	// Serialize notes to JSON
	var notesJSON []byte
	if len(updated.Notes) > 0 {
		notesJSON, err = json.Marshal(updated.Notes)
		if err != nil {
			return nil, fmt.Errorf("marshal notes: %w", err)
		}
	}

	update := `
		UPDATE executions SET
			run_id = ?,
			parent_execution_id = ?,
			agent_node_id = ?,
			instance_id = ?,
			restarted_as_execution_id = ?,
			reasoner_id = ?,
			node_id = ?,
			caller_did = ?,
			status = ?,
			status_reason = ?,
			input_payload = ?,
			result_payload = ?,
			error_message = ?,
			input_uri = ?,
			result_uri = ?,
			session_id = ?,
			actor_id = ?,
			started_at = ?,
			completed_at = ?,
			duration_ms = ?,
			notes = ?,
			updated_at = ?
		WHERE execution_id = ?`

	_, err = tx.ExecContext(
		ctx,
		update,
		updated.RunID,
		updated.ParentExecutionID,
		updated.AgentNodeID,
		updated.InstanceID,
		updated.RestartedAsExecutionID,
		updated.ReasonerID,
		updated.NodeID,
		updated.CallerDID,
		updated.Status,
		updated.StatusReason,
		bytesOrNil(updated.InputPayload),
		bytesOrNil(updated.ResultPayload),
		updated.ErrorMessage,
		updated.InputURI,
		updated.ResultURI,
		updated.SessionID,
		updated.ActorID,
		updated.StartedAt.UTC(),
		utcTimePtr(updated.CompletedAt),
		updated.DurationMS,
		notesJSON,
		updated.UpdatedAt,
		updated.ExecutionID,
	)
	if err != nil {
		return nil, fmt.Errorf("update execution: %w", err)
	}

	if err := tx.Commit(); err != nil {
		return nil, fmt.Errorf("commit execution update: %w", err)
	}

	if !wasTerminal && types.IsTerminalExecutionStatus(updated.Status) {
		ls.notifyExecutionTerminal(updated.ExecutionID)
	}

	ls.enrichExecutionWebhook(ctx, updated, true)
	return updated, nil
}

// QueryExecutionRecords runs a filtered query returning all matching executions.
func (ls *LocalStorage) QueryExecutionRecords(ctx context.Context, filter types.ExecutionFilter) ([]*types.Execution, error) {
	var (
		where []string
		args  []interface{}
	)

	if filter.ExecutionID != nil {
		where = append(where, "execution_id = ?")
		args = append(args, *filter.ExecutionID)
	}
	if filter.RunID != nil {
		where = append(where, "run_id = ?")
		args = append(args, *filter.RunID)
	}
	if filter.ParentExecutionID != nil {
		where = append(where, "parent_execution_id = ?")
		args = append(args, *filter.ParentExecutionID)
	}
	if filter.AgentNodeID != nil {
		where = append(where, "agent_node_id = ?")
		args = append(args, *filter.AgentNodeID)
	}
	if filter.ReasonerID != nil {
		where = append(where, "reasoner_id = ?")
		args = append(args, *filter.ReasonerID)
	}
	if filter.Status != nil {
		where = append(where, "status = ?")
		args = append(args, *filter.Status)
	}
	if filter.SessionID != nil {
		where = append(where, "session_id = ?")
		args = append(args, *filter.SessionID)
	}
	if filter.ActorID != nil {
		where = append(where, "actor_id = ?")
		args = append(args, *filter.ActorID)
	}
	if filter.StartTime != nil {
		where = append(where, "started_at >= ?")
		args = append(args, filter.StartTime.UTC())
	}
	if filter.EndTime != nil {
		where = append(where, "started_at <= ?")
		args = append(args, filter.EndTime.UTC())
	}
	if filter.UpdatedAfter != nil {
		where = append(where, "updated_at >= ?")
		args = append(args, filter.UpdatedAfter.UTC())
	}
	if filter.UpdatedBefore != nil {
		where = append(where, "updated_at <= ?")
		args = append(args, filter.UpdatedBefore.UTC())
	}
	if filter.TerminalOnly {
		where = append(where, "status IN ('succeeded', 'failed', 'cancelled', 'timeout')")
	}
	if filter.RootOnly {
		where = append(where, "COALESCE(parent_execution_id, '') = ''")
	}
	if filter.WithoutRestartedAs {
		where = append(where, "COALESCE(restarted_as_execution_id, '') = ''")
	}
	if len(filter.StatusReasons) > 0 || len(filter.StatusReasonPrefixes) > 0 {
		var reasonPredicates []string
		for _, reason := range filter.StatusReasons {
			reasonPredicates = append(reasonPredicates, "status_reason = ?")
			args = append(args, reason)
		}
		for _, prefix := range filter.StatusReasonPrefixes {
			reasonPredicates = append(reasonPredicates, "substr(status_reason, 1, ?) = ?")
			args = append(args, len(prefix), prefix)
		}
		where = append(where, "("+strings.Join(reasonPredicates, " OR ")+")")
	}

	queryBuilder := strings.Builder{}
	// Omit large TOAST columns when the caller signals payloads are not needed.
	// NULL placeholders keep the column count identical so scanExecution still works.
	payloadCols := "input_payload, result_payload"
	if filter.ExcludePayloads {
		payloadCols = "NULL AS input_payload, NULL AS result_payload"
	}
	queryBuilder.WriteString(`
		SELECT execution_id, run_id, parent_execution_id,
		       agent_node_id, COALESCE(instance_id, ''), restarted_as_execution_id, reasoner_id, node_id, COALESCE(caller_did, ''),
		       status, status_reason, ` + payloadCols + `, error_message,
		       input_uri, result_uri,
		       session_id, actor_id,
		       started_at, completed_at, duration_ms,
		       notes,
		       created_at, updated_at
		FROM executions`)

	if len(where) > 0 {
		queryBuilder.WriteString(" WHERE ")
		queryBuilder.WriteString(strings.Join(where, " AND "))
	}
	orderColumn := "started_at"
	switch filter.SortBy {
	case "status":
		orderColumn = "status"
	case "duration_ms":
		orderColumn = "duration_ms"
	case "agent_node_id":
		orderColumn = "agent_node_id"
	case "reasoner_id":
		orderColumn = "reasoner_id"
	case "execution_id":
		orderColumn = "execution_id"
	case "run_id":
		orderColumn = "run_id"
	case "created_at":
		orderColumn = "created_at"
	case "updated_at":
		orderColumn = "updated_at"
	}
	orderDirection := "DESC"
	if !filter.SortDescending {
		orderDirection = "ASC"
	}
	queryBuilder.WriteString(" ORDER BY " + orderColumn + " " + orderDirection)

	if filter.Limit > 0 {
		queryBuilder.WriteString(fmt.Sprintf(" LIMIT %d", filter.Limit))
	}
	if filter.Offset > 0 {
		queryBuilder.WriteString(fmt.Sprintf(" OFFSET %d", filter.Offset))
	}

	db := ls.requireSQLDB()
	rows, err := db.QueryContext(ctx, queryBuilder.String(), args...)
	if err != nil {
		return nil, fmt.Errorf("query executions: %w", err)
	}
	defer rows.Close()

	var executions []*types.Execution
	for rows.Next() {
		exec, err := scanExecution(rows)
		if err != nil {
			return nil, err
		}
		executions = append(executions, exec)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate executions: %w", err)
	}

	ls.populateWebhookRegistration(ctx, executions)

	return executions, nil
}

// maxRunSummaryLimit caps filter.Limit in QueryRunSummaries. The limit
// pre-sizes result slices, so an unchecked request-supplied value would let
// one call allocate gigabytes up front (CodeQL go/uncontrolled-allocation-size).
const maxRunSummaryLimit = 1000

// QueryRunSummaries returns aggregated statistics for workflow runs without fetching all execution records.
// The implementation uses a single GROUP BY query plus a lightweight COUNT for total runs to stay fast even
// when page_size is large.
func (ls *LocalStorage) QueryRunSummaries(ctx context.Context, filter types.ExecutionFilter) ([]*RunSummaryAggregation, int, error) {
	var (
		where []string
		args  []interface{}
	)

	// Build WHERE clause from filter (excluding execution-specific filters)
	if filter.RunID != nil {
		where = append(where, "run_id = ?")
		args = append(args, *filter.RunID)
	}
	if filter.AgentNodeID != nil {
		// Run-level membership: keep every row of any run that touched this
		// agent. A plain agent_node_id = ? here would drop other agents' rows
		// before GROUP BY, corrupting a cross-agent run's status_counts and
		// losing its root fields when the root ran elsewhere.
		where = append(where, "run_id IN (SELECT run_id FROM executions WHERE agent_node_id = ?)")
		args = append(args, *filter.AgentNodeID)
	}
	if filter.Status != nil {
		where = append(where, "status = ?")
		args = append(args, *filter.Status)
	}
	if filter.SessionID != nil {
		// Run-level membership: keep every row of any run whose root is in this
		// session. Only the root execution carries session_id — child records
		// created through the workflow-execution-events path (SDK CallLocal /
		// in-process composition) are persisted without one. A plain
		// session_id = ? here would drop all those children before GROUP BY,
		// collapsing a session-scoped active run to its root alone:
		// total_/active_executions stuck at 1 and latest_activity frozen at the
		// root's dispatch time for the whole run, false-alarming the wedge
		// heuristic on every legitimate long run.
		where = append(where, "run_id IN (SELECT run_id FROM executions WHERE session_id = ?)")
		args = append(args, *filter.SessionID)
	}
	if filter.ActorID != nil {
		where = append(where, "actor_id = ?")
		args = append(args, *filter.ActorID)
	}
	if filter.StartTime != nil {
		where = append(where, "started_at >= ?")
		args = append(args, filter.StartTime.UTC())
	}
	if filter.EndTime != nil {
		where = append(where, "started_at <= ?")
		args = append(args, filter.EndTime.UTC())
	}
	if filter.Search != nil {
		searchTerm := "%" + *filter.Search + "%"
		where = append(where, "(run_id LIKE ? OR agent_node_id LIKE ? OR reasoner_id LIKE ? OR "+runMetadataSearchPredicate(ls.mode)+")")
		args = append(args, searchTerm, searchTerm, searchTerm, searchTerm, searchTerm)
	}

	whereClause := ""
	if len(where) > 0 {
		whereClause = " WHERE " + strings.Join(where, " AND ")
	}

	// ActiveOnly filters at the run level (post-aggregation) so terminal
	// children still contribute to status_counts — a Status="running" filter
	// would instead drop those rows before grouping and also miss runs whose
	// only in-flight executions are queued/pending/waiting. The set matches
	// types.IsTerminalExecutionStatus: every canonical non-terminal status
	// counts as in flight, including paused (a pause-wedged run must not
	// vanish from af ps) and unknown. Deliberately wider than the query's
	// active_executions column, whose narrower pre-existing set the UI's
	// status derivation depends on.
	havingClause := ""
	if filter.ActiveOnly {
		havingClause = " HAVING SUM(CASE WHEN LOWER(status) IN ('running','pending','queued','waiting','paused','unknown') THEN 1 ELSE 0 END) > 0"
	}

	db := ls.requireSQLDB()

	// Query total run count up front so pagination metadata is accurate without extra round trips.
	countQuery := "SELECT COUNT(DISTINCT run_id) FROM executions" + whereClause
	if filter.ActiveOnly {
		countQuery = "SELECT COUNT(*) FROM (SELECT run_id FROM executions" + whereClause + " GROUP BY run_id" + havingClause + ") active_runs"
	}
	var totalRuns int
	if err := db.QueryRowContext(ctx, countQuery, args...).Scan(&totalRuns); err != nil {
		return nil, 0, fmt.Errorf("count run_ids: %w", err)
	}
	if totalRuns == 0 {
		return []*RunSummaryAggregation{}, 0, nil
	}

	// Every API caller clamps its page size (UI ≤200, agentic ≤100, af ps
	// ≤200), but limit sizes the result pre-allocations below, so the
	// storage layer enforces its own ceiling rather than trusting callers.
	limit := filter.Limit
	if limit <= 0 {
		limit = 20
	}
	if limit > maxRunSummaryLimit {
		limit = maxRunSummaryLimit
	}
	offset := filter.Offset
	if offset < 0 {
		offset = 0
	}
	// Offset comes from the caller's page number and is not clamped like
	// limit. A page past the last run holds no rows, and answering it here
	// keeps the offset out of every allocation below: the activity-index scan
	// sizes its buffers from offset+limit, so a request for page 400000000
	// would otherwise ask the allocator for terabytes (a fatal runtime error
	// that no recover() catches) instead of returning an empty page.
	if offset >= totalRuns {
		return []*RunSummaryAggregation{}, totalRuns, nil
	}

	orderColumn := mapRunSummarySortColumn(filter.SortBy)
	orderDirection := "DESC"
	if !filter.SortDescending {
		orderDirection = "ASC"
	}

	// Phase one picks the page: the run_ids of the requested slice, in order,
	// computing only the sort key per run. Phase two aggregates every summary
	// column for those runs alone. Aggregating all columns for every run and
	// then keeping one page of them cost the whole table on every list
	// request, which is most of what a polled Runs page paid for.
	var pageRunIDs []string
	var err error
	// The activity walk stops once it has found offset+limit runs. A page that
	// asks for more runs than exist (a short list, or its last page) would read
	// the whole table through the walk's widening windows, so it takes the
	// grouped query instead, which aggregates in the database and returns only
	// the few run_ids there are.
	if runSummaryFilterIsEmpty(filter) && orderColumn == "latest_activity" && orderDirection == "DESC" && offset+limit <= totalRuns {
		pageRunIDs, err = ls.recentRunIDsByActivity(ctx, offset, limit)
	} else {
		pageRunIDs, err = ls.runSummaryPageRunIDs(ctx, whereClause, havingClause, args, orderColumn, orderDirection, limit, offset)
	}
	if err != nil {
		return nil, 0, err
	}
	if len(pageRunIDs) == 0 {
		return []*RunSummaryAggregation{}, totalRuns, nil
	}

	pagePlaceholders := strings.TrimSuffix(strings.Repeat("?,", len(pageRunIDs)), ",")
	pageArgs := make([]interface{}, 0, len(pageRunIDs)+len(args))
	for _, runID := range pageRunIDs {
		pageArgs = append(pageArgs, runID)
	}
	pageArgs = append(pageArgs, args...)
	pageWhere := " WHERE run_id IN (" + pagePlaceholders + ")"
	if len(where) > 0 {
		pageWhere += " AND " + strings.Join(where, " AND ")
	}

	query := fmt.Sprintf(`
		SELECT
			run_id,
			%s AS earliest_started,
			%s AS latest_activity,
			%s AS total_executions,
			SUM(CASE WHEN LOWER(status) = 'succeeded' THEN 1 ELSE 0 END) AS succeeded_count,
			%s AS failed_count,
			SUM(CASE WHEN LOWER(status) = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_count,
			SUM(CASE WHEN LOWER(status) = 'timeout' THEN 1 ELSE 0 END) AS timeout_count,
			SUM(CASE WHEN LOWER(status) = 'running' THEN 1 ELSE 0 END) AS running_count,
			SUM(CASE WHEN LOWER(status) = 'paused' THEN 1 ELSE 0 END) AS paused_count,
			SUM(CASE WHEN LOWER(status) = 'pending' THEN 1 ELSE 0 END) AS pending_count,
			SUM(CASE WHEN LOWER(status) = 'queued' THEN 1 ELSE 0 END) AS queued_count,
			SUM(CASE WHEN LOWER(status) = 'waiting' THEN 1 ELSE 0 END) AS waiting_count,
			%s AS active_executions,
			MAX(CASE WHEN parent_execution_id IS NULL OR parent_execution_id = '' THEN execution_id END) AS root_execution_id,
			MAX(CASE WHEN parent_execution_id IS NULL OR parent_execution_id = '' THEN status END) AS root_status,
			MAX(CASE WHEN parent_execution_id IS NULL OR parent_execution_id = '' THEN status_reason END) AS root_error_category,
			MAX(CASE WHEN parent_execution_id IS NULL OR parent_execution_id = '' THEN error_message END) AS root_error_message,
			MAX(CASE WHEN parent_execution_id IS NULL OR parent_execution_id = '' THEN agent_node_id END) AS root_agent_node_id,
			MAX(CASE WHEN parent_execution_id IS NULL OR parent_execution_id = '' THEN reasoner_id END) AS root_reasoner_id,
			MAX(session_id) AS session_id,
			MAX(actor_id) AS actor_id,
			%s AS status_rank
		FROM executions
		%s
		GROUP BY run_id`,
		runSummarySortExpressions["earliest_started"],
		runSummarySortExpressions["latest_activity"],
		runSummarySortExpressions["total_executions"],
		runSummarySortExpressions["failed_count"],
		runSummarySortExpressions["active_executions"],
		runSummarySortExpressions["status_rank"],
		pageWhere)

	logger.Logger.Debug().
		Str("query", query).
		Interface("args", pageArgs).
		Int("total_runs", totalRuns).
		Msg("Executing run summary aggregation query")

	rows, err := db.QueryContext(ctx, query, pageArgs...)
	if err != nil {
		return nil, 0, fmt.Errorf("query run summaries: %w", err)
	}
	defer rows.Close()

	// Capacity hint bounded by what the query can actually return (the DB's
	// own run count) and the page ceiling — deliberately not by the
	// request-supplied limit, so allocation size never depends on caller
	// input (CodeQL go/uncontrolled-allocation-size; the reassignment-style
	// clamp above is not recognized as a sanitizer).
	capHint := totalRuns
	if capHint > maxRunSummaryLimit {
		capHint = maxRunSummaryLimit
	}

	summaries := make([]*RunSummaryAggregation, 0, capHint)
	runIDsForDepth := make([]string, 0, capHint)
	summaryByRunID := make(map[string]*RunSummaryAggregation, capHint)

	for rows.Next() {
		var (
			runID              string
			earliestStartedVal interface{}
			latestActivityVal  interface{}
			totalExecutions    int
			succeededCount     int
			failedCount        int
			cancelledCount     int
			timeoutCount       int
			runningCount       int
			pausedCount        int
			pendingCount       int
			queuedCount        int
			waitingCount       int
			activeExecutions   int
			rootExecutionID    sql.NullString
			rootStatus         sql.NullString
			rootErrorCategory  sql.NullString
			rootErrorMessage   sql.NullString
			rootAgentNodeID    sql.NullString
			rootReasonerID     sql.NullString
			sessionID          sql.NullString
			actorID            sql.NullString
			statusRank         int
		)

		if err := rows.Scan(
			&runID,
			&earliestStartedVal,
			&latestActivityVal,
			&totalExecutions,
			&succeededCount,
			&failedCount,
			&cancelledCount,
			&timeoutCount,
			&runningCount,
			&pausedCount,
			&pendingCount,
			&queuedCount,
			&waitingCount,
			&activeExecutions,
			&rootExecutionID,
			&rootStatus,
			&rootErrorCategory,
			&rootErrorMessage,
			&rootAgentNodeID,
			&rootReasonerID,
			&sessionID,
			&actorID,
			&statusRank,
		); err != nil {
			return nil, 0, fmt.Errorf("scan run summary: %w", err)
		}
		_ = statusRank

		summary := &RunSummaryAggregation{
			RunID:           runID,
			TotalExecutions: totalExecutions,
			StatusCounts: map[string]int{
				string(types.ExecutionStatusSucceeded): succeededCount,
				string(types.ExecutionStatusFailed):    failedCount,
				string(types.ExecutionStatusCancelled): cancelledCount,
				string(types.ExecutionStatusTimeout):   timeoutCount,
				string(types.ExecutionStatusRunning):   runningCount,
				string(types.ExecutionStatusPaused):    pausedCount,
				string(types.ExecutionStatusWaiting):   waitingCount,
				string(types.ExecutionStatusPending):   pendingCount,
				string(types.ExecutionStatusQueued):    queuedCount,
			},
			ActiveExecutions: activeExecutions,
			// MaxDepth is calculated separately for eligible runs after the aggregation query.
			MaxDepth: -1,
		}

		if err := assignTimeValue(&summary.EarliestStarted, earliestStartedVal); err != nil {
			logger.Logger.Warn().
				Str("run_id", runID).
				Interface("value", earliestStartedVal).
				Err(err).
				Msg("failed to parse earliest_started for run summary; using current time as fallback")
			summary.EarliestStarted = time.Now().UTC()
		}

		if err := assignTimeValue(&summary.LatestStarted, latestActivityVal); err != nil {
			logger.Logger.Warn().
				Str("run_id", runID).
				Interface("value", latestActivityVal).
				Err(err).
				Msg("failed to parse latest_activity for run summary; using earliest_started as fallback")
			summary.LatestStarted = summary.EarliestStarted
		}

		if rootExecutionID.Valid && rootExecutionID.String != "" {
			summary.RootExecutionID = &rootExecutionID.String
		}
		if rootStatus.Valid && rootStatus.String != "" {
			normalized := types.NormalizeExecutionStatus(rootStatus.String)
			summary.RootStatus = &normalized
		}
		if rootErrorCategory.Valid && rootErrorCategory.String != "" {
			summary.RootErrorCategory = &rootErrorCategory.String
		}
		if rootErrorMessage.Valid && rootErrorMessage.String != "" {
			summary.RootErrorMessage = &rootErrorMessage.String
		}
		if rootAgentNodeID.Valid && rootAgentNodeID.String != "" {
			summary.RootAgentNodeID = &rootAgentNodeID.String
		}
		if rootReasonerID.Valid && rootReasonerID.String != "" {
			summary.RootReasonerID = &rootReasonerID.String
		}
		if sessionID.Valid && sessionID.String != "" {
			summary.SessionID = &sessionID.String
		}
		if actorID.Valid && actorID.String != "" {
			summary.ActorID = &actorID.String
		}

		summaryByRunID[runID] = summary
	}
	if err := rows.Err(); err != nil {
		return nil, 0, fmt.Errorf("iterate run summaries: %w", err)
	}

	// Phase two returns groups in no particular order; the page order is
	// phase one's. A run removed between the two phases is simply absent.
	for _, runID := range pageRunIDs {
		summary, ok := summaryByRunID[runID]
		if !ok {
			continue
		}
		summaries = append(summaries, summary)
		if summary.TotalExecutions <= maxNodesForDepthCalc {
			runIDsForDepth = append(runIDsForDepth, runID)
		}
	}

	if len(runIDsForDepth) > 0 {
		placeholders := strings.TrimSuffix(strings.Repeat("?,", len(runIDsForDepth)), ",")
		depthQuery := fmt.Sprintf(`
			SELECT run_id, execution_id, parent_execution_id
			FROM executions
			WHERE run_id IN (%s)`, placeholders)

		depthArgs := make([]interface{}, len(runIDsForDepth))
		for i, runID := range runIDsForDepth {
			depthArgs[i] = runID
		}

		depthRows, err := db.QueryContext(ctx, depthQuery, depthArgs...)
		if err != nil {
			return nil, 0, fmt.Errorf("query depth info: %w", err)
		}
		defer depthRows.Close()

		execInfosByRun := make(map[string][]execDepthInfo, len(runIDsForDepth))

		for depthRows.Next() {
			var (
				runID    string
				execID   string
				parentID sql.NullString
			)
			if err := depthRows.Scan(&runID, &execID, &parentID); err != nil {
				return nil, 0, fmt.Errorf("scan depth info: %w", err)
			}
			var parentPtr *string
			if parentID.Valid && parentID.String != "" {
				parentPtr = &parentID.String
			}
			execInfosByRun[runID] = append(execInfosByRun[runID], execDepthInfo{
				executionID:       execID,
				parentExecutionID: parentPtr,
			})
		}
		if err := depthRows.Err(); err != nil {
			return nil, 0, fmt.Errorf("iterate depth info: %w", err)
		}

		for _, runID := range runIDsForDepth {
			if summary, ok := summaryByRunID[runID]; ok {
				summary.MaxDepth = computeMaxDepth(execInfosByRun[runID])
			}
		}
	}

	return summaries, totalRuns, nil
}

// runMetadataSearchPredicate adds only the client-facing run display name and
// labels to run search. The workflow_runs metadata column is JSONB in
// PostgreSQL and JSON text in SQLite, so each backend needs its own JSON table
// function. Both variants guard legacy/malformed namespace shapes rather than
// letting one bad metadata row fail the whole runs list.
func runMetadataSearchPredicate(mode string) string {
	if mode == "postgres" {
		return `run_id IN (
			SELECT wr.run_id
			FROM workflow_runs wr
			WHERE wr.metadata->'run'->>'display_name' LIKE ?
			   OR EXISTS (
				SELECT 1
				FROM jsonb_array_elements_text(
					CASE
						WHEN jsonb_typeof(wr.metadata->'run'->'labels') = 'array'
						THEN wr.metadata->'run'->'labels'
						ELSE '[]'::jsonb
					END
				) AS run_label(value)
				WHERE run_label.value LIKE ?
			)
		)`
	}
	return `run_id IN (
		SELECT wr.run_id
		FROM workflow_runs wr
		WHERE CASE
				WHEN json_valid(wr.metadata) THEN json_extract(wr.metadata, '$.run.display_name')
			END LIKE ?
		   OR EXISTS (
			SELECT 1
			FROM json_each(
				CASE
					WHEN json_valid(wr.metadata) THEN
						CASE
							WHEN json_type(wr.metadata, '$.run.labels') = 'array'
							THEN json_extract(wr.metadata, '$.run.labels')
							ELSE '[]'
						END
					ELSE '[]'
				END
			) AS run_label
			WHERE CAST(run_label.value AS TEXT) LIKE ?
		)
	)`
}

// mapRunSummarySortColumn restricts ORDER BY to vetted columns to avoid SQL injection and
// to map friendly sort keys to the aggregated column names.
func mapRunSummarySortColumn(sortBy string) string {
	switch strings.ToLower(strings.TrimSpace(sortBy)) {
	case "started_at", "created_at":
		return "earliest_started"
	case "status":
		return "status_rank"
	case "total_steps", "total_executions", "nodes":
		return "total_executions"
	case "failed_steps", "failed":
		return "failed_count"
	case "active_executions", "active":
		return "active_executions"
	case "updated_at", "latest_activity", "latest":
		return "latest_activity"
	default:
		return "latest_activity"
	}
}

// runSummarySortExpressions are the per-run aggregates the runs list can sort
// by, keyed by the column names mapRunSummarySortColumn returns. The page
// query and the summary query both read them from here, so the order a page
// was chosen in and the values it then shows cannot drift apart.
var runSummarySortExpressions = map[string]string{
	"latest_activity":   "MAX(COALESCE(updated_at, started_at))",
	"earliest_started":  "MIN(started_at)",
	"total_executions":  "COUNT(*)",
	"failed_count":      "SUM(CASE WHEN LOWER(status) = 'failed' THEN 1 ELSE 0 END)",
	"active_executions": "SUM(CASE WHEN LOWER(status) IN ('running','pending','queued','waiting') THEN 1 ELSE 0 END)",
	"status_rank": `CASE
				WHEN SUM(CASE WHEN LOWER(status) IN ('failed','cancelled','timeout') THEN 1 ELSE 0 END) > 0 THEN 2
				WHEN SUM(CASE WHEN LOWER(status) IN ('running','pending','queued','waiting') THEN 1 ELSE 0 END) > 0 THEN 1
				ELSE 0
			END`,
}

// runSummaryFilterIsEmpty reports whether filter narrows the runs list in any
// way QueryRunSummaries applies. Only an unfiltered list can be paged from the
// activity index, because a row filter changes which rows a run's latest
// activity is taken over.
func runSummaryFilterIsEmpty(filter types.ExecutionFilter) bool {
	return filter.RunID == nil &&
		filter.AgentNodeID == nil &&
		filter.Status == nil &&
		filter.SessionID == nil &&
		filter.ActorID == nil &&
		filter.StartTime == nil &&
		filter.EndTime == nil &&
		filter.Search == nil &&
		!filter.ActiveOnly
}

// runSummaryPageRunIDs returns one page of run_ids in list order, computing
// only the sort key for each run. run_id breaks ties in the sort direction so
// a page boundary falls in the same place on every request.
func (ls *LocalStorage) runSummaryPageRunIDs(
	ctx context.Context,
	whereClause, havingClause string,
	args []interface{},
	orderColumn, orderDirection string,
	limit, offset int,
) ([]string, error) {
	sortExpr, ok := runSummarySortExpressions[orderColumn]
	if !ok {
		sortExpr = runSummarySortExpressions["latest_activity"]
	}
	query := fmt.Sprintf(`
		SELECT run_id, %s AS sort_key
		FROM executions
		%s
		GROUP BY run_id%s
		ORDER BY sort_key %s, run_id %s
		LIMIT %d OFFSET %d`,
		sortExpr, whereClause, havingClause, orderDirection, orderDirection, limit, offset)

	rows, err := ls.requireSQLDB().QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("query run summary page: %w", err)
	}
	defer rows.Close()

	// No capacity hint from limit: allocation size must not depend on caller
	// input (CodeQL go/uncontrolled-allocation-size), and a page is small
	// enough that append's growth costs nothing measurable.
	var runIDs []string
	for rows.Next() {
		var (
			runID   string
			sortKey interface{}
		)
		if err := rows.Scan(&runID, &sortKey); err != nil {
			return nil, fmt.Errorf("scan run summary page: %w", err)
		}
		runIDs = append(runIDs, runID)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate run summary page: %w", err)
	}
	return runIDs, nil
}

// runActivityScanMinRows is the smallest window recentRunIDsByActivity reads
// before it widens; a page of 25 runs whose recent steps are interleaved is
// usually found in the first few hundred rows.
const runActivityScanMinRows = 512

// runActivityScanMaxHint caps the capacity hint recentRunIDsByActivity gives
// its result slice and seen-set. A page is small, so growth by append costs
// nothing measurable, and the hint must not depend on the request's offset.
const runActivityScanMaxHint = 1024

// recentRunIDsByActivity returns the run_ids of runs offset..offset+limit
// ordered by latest activity, newest first, run_id descending on ties — the
// same order the grouped page query produces for an unfiltered list.
//
// It walks idx_executions_run_activity newest first. A run's first row in
// that walk carries its latest activity, so the order in which run_ids first
// appear is exactly the list order, and the walk can stop as soon as the page
// is complete instead of grouping every execution in the table. The window is
// bounded with LIMIT and widened when it holds too few distinct runs, so no
// driver ever has to drain an unbounded result after the early stop.
func (ls *LocalStorage) recentRunIDsByActivity(ctx context.Context, offset, limit int) ([]string, error) {
	need := offset + limit
	window := need * 16
	if window < runActivityScanMinRows {
		window = runActivityScanMinRows
	}
	db := ls.requireSQLDB()
	for {
		runIDs, rowsRead, err := scanDistinctRecentRunIDs(ctx, db, need, window)
		if err != nil {
			return nil, err
		}
		if len(runIDs) >= need || rowsRead < window {
			if offset >= len(runIDs) {
				return nil, nil
			}
			return runIDs[offset:], nil
		}
		window *= 4
	}
}

func scanDistinctRecentRunIDs(ctx context.Context, db *sqlDatabase, need, window int) ([]string, int, error) {
	rows, err := db.QueryContext(ctx, `
		SELECT run_id
		FROM executions
		ORDER BY COALESCE(updated_at, started_at) DESC, run_id DESC
		LIMIT ?`, window)
	if err != nil {
		return nil, 0, fmt.Errorf("query recent runs: %w", err)
	}
	defer rows.Close()

	// need is offset+limit, so it follows the request's page number. The
	// buffers grow as distinct runs are found; the hint is capped so a deep
	// page never pre-allocates more than a small constant (the early return
	// in QueryRunSummaries keeps need within the table's run count, this keeps
	// a direct caller with a huge offset safe too).
	hint := need
	if hint > runActivityScanMaxHint {
		hint = runActivityScanMaxHint
	}
	if hint < 0 {
		hint = 0
	}
	runIDs := make([]string, 0, hint)
	seen := make(map[string]struct{}, hint)
	rowsRead := 0
	for rows.Next() {
		rowsRead++
		var runID string
		if err := rows.Scan(&runID); err != nil {
			return nil, 0, fmt.Errorf("scan recent runs: %w", err)
		}
		if _, ok := seen[runID]; ok {
			continue
		}
		seen[runID] = struct{}{}
		runIDs = append(runIDs, runID)
		if len(runIDs) == need {
			break
		}
	}
	if err := rows.Err(); err != nil {
		return nil, 0, fmt.Errorf("iterate recent runs: %w", err)
	}
	return runIDs, rowsRead, nil
}

// getRunAggregation computes aggregated statistics for a single run using efficient SQL queries
func (ls *LocalStorage) getRunAggregation(ctx context.Context, runID string) (*RunSummaryAggregation, error) {
	db := ls.requireSQLDB()

	summary := &RunSummaryAggregation{
		RunID:        runID,
		StatusCounts: make(map[string]int),
	}

	// Query 1: Get overall statistics and root execution info
	statsQuery := `
		SELECT
			COUNT(*) as total_executions,
			MIN(started_at) as earliest_started,
			MAX(started_at) as latest_started
		FROM executions
		WHERE run_id = ?`

	var earliestVal interface{}
	var latestVal interface{}
	err := db.QueryRowContext(ctx, statsQuery, runID).Scan(
		&summary.TotalExecutions,
		&earliestVal,
		&latestVal,
	)
	if err != nil {
		return nil, fmt.Errorf("query run stats for %s: %w", runID, err)
	}

	if err := assignTimeValue(&summary.EarliestStarted, earliestVal); err != nil {
		logger.Logger.Warn().
			Str("run_id", runID).
			Interface("value", earliestVal).
			Err(err).
			Msg("failed to parse earliest_started for run summary; using current time as fallback")
		summary.EarliestStarted = time.Now().UTC()
	}

	if err := assignTimeValue(&summary.LatestStarted, latestVal); err != nil {
		logger.Logger.Warn().
			Str("run_id", runID).
			Interface("value", latestVal).
			Err(err).
			Msg("failed to parse latest_started for run summary; using current time as fallback")
		summary.LatestStarted = time.Now().UTC()
	}

	// Query 2: Get status counts
	statusQuery := `
		SELECT status, COUNT(*) as count
		FROM executions
		WHERE run_id = ?
		GROUP BY status`

	statusRows, err := db.QueryContext(ctx, statusQuery, runID)
	if err != nil {
		return nil, fmt.Errorf("query status counts: %w", err)
	}
	defer statusRows.Close()

	activeCount := 0
	for statusRows.Next() {
		var status string
		var count int
		if err := statusRows.Scan(&status, &count); err != nil {
			return nil, fmt.Errorf("scan status count: %w", err)
		}
		normalized := types.NormalizeExecutionStatus(status)
		summary.StatusCounts[normalized] = count

		// Count active executions
		if normalized == string(types.ExecutionStatusRunning) ||
			normalized == string(types.ExecutionStatusWaiting) ||
			normalized == string(types.ExecutionStatusPending) ||
			normalized == string(types.ExecutionStatusQueued) {
			activeCount += count
		}
	}
	summary.ActiveExecutions = activeCount

	// Query 3: Get root execution info (execution with no parent)
	rootQuery := `
		SELECT execution_id, status, status_reason, error_message, agent_node_id, reasoner_id, session_id, actor_id
		FROM executions
		WHERE run_id = ? AND (parent_execution_id IS NULL OR parent_execution_id = '')
		ORDER BY started_at ASC
		LIMIT 1`

	var rootExecID, rootStatus, rootErrorCategory, rootErrorMessage, rootAgentNodeID, rootReasonerID sql.NullString
	var sessionID, actorID sql.NullString
	err = db.QueryRowContext(ctx, rootQuery, runID).Scan(
		&rootExecID,
		&rootStatus,
		&rootErrorCategory,
		&rootErrorMessage,
		&rootAgentNodeID,
		&rootReasonerID,
		&sessionID,
		&actorID,
	)
	if err != nil && err != sql.ErrNoRows {
		return nil, fmt.Errorf("query root execution: %w", err)
	}

	if rootExecID.Valid {
		summary.RootExecutionID = &rootExecID.String
	}
	if rootStatus.Valid && rootStatus.String != "" {
		normalized := types.NormalizeExecutionStatus(rootStatus.String)
		summary.RootStatus = &normalized
	}
	if rootErrorCategory.Valid && rootErrorCategory.String != "" {
		summary.RootErrorCategory = &rootErrorCategory.String
	}
	if rootErrorMessage.Valid && rootErrorMessage.String != "" {
		summary.RootErrorMessage = &rootErrorMessage.String
	}
	if rootAgentNodeID.Valid {
		summary.RootAgentNodeID = &rootAgentNodeID.String
	}
	if rootReasonerID.Valid {
		summary.RootReasonerID = &rootReasonerID.String
	}
	if sessionID.Valid && sessionID.String != "" {
		summary.SessionID = &sessionID.String
	}
	if actorID.Valid && actorID.String != "" {
		summary.ActorID = &actorID.String
	}

	// Query 4: Calculate max depth (this is more expensive but still better than fetching all records)
	// For workflows with > 1k nodes, skip depth calculation to avoid memory issues
	if summary.TotalExecutions > maxNodesForDepthCalc {
		// For very large workflows, estimate depth or skip it
		// TODO: Consider storing depth in the database for efficiency
		summary.MaxDepth = -1 // Indicates depth was not calculated
		logger.Logger.Debug().
			Str("run_id", runID).
			Int("total_executions", summary.TotalExecutions).
			Msg("skipping depth calculation for large workflow")
	} else {
		// We'll use a recursive approach or compute it from parent relationships
		// For simplicity, we'll fetch just parent_execution_id and execution_id to build depth map
		depthQuery := `
			SELECT execution_id, parent_execution_id
			FROM executions
			WHERE run_id = ?`

		depthRows, err := db.QueryContext(ctx, depthQuery, runID)
		if err != nil {
			return nil, fmt.Errorf("query depth info: %w", err)
		}
		defer depthRows.Close()

		var execInfos []execDepthInfo

		for depthRows.Next() {
			var execID string
			var parentID sql.NullString
			if err := depthRows.Scan(&execID, &parentID); err != nil {
				return nil, fmt.Errorf("scan depth info: %w", err)
			}
			var parentPtr *string
			if parentID.Valid && parentID.String != "" {
				parentPtr = &parentID.String
			}
			execInfos = append(execInfos, execDepthInfo{
				executionID:       execID,
				parentExecutionID: parentPtr,
			})
		}

		// Compute max depth
		summary.MaxDepth = computeMaxDepth(execInfos)
	}

	return summary, nil
}

type execDepthInfo struct {
	executionID       string
	parentExecutionID *string
}

// computeMaxDepth calculates the maximum depth from parent-child relationships
func computeMaxDepth(execInfos []execDepthInfo) int {
	if len(execInfos) == 0 {
		return 0
	}

	// Build a map for quick lookup
	depthMap := make(map[string]int)

	// Build parent-to-children mapping
	childrenMap := make(map[string][]string)
	var roots []string

	for _, info := range execInfos {
		if info.parentExecutionID == nil || *info.parentExecutionID == "" {
			roots = append(roots, info.executionID)
			depthMap[info.executionID] = 0
		} else {
			parent := *info.parentExecutionID
			childrenMap[parent] = append(childrenMap[parent], info.executionID)
		}
	}

	// BFS to compute depths
	queue := make([]string, len(roots))
	copy(queue, roots)
	maxDepth := 0

	for len(queue) > 0 {
		current := queue[0]
		queue = queue[1:]

		currentDepth := depthMap[current]
		if currentDepth > maxDepth {
			maxDepth = currentDepth
		}

		for _, child := range childrenMap[current] {
			depthMap[child] = currentDepth + 1
			queue = append(queue, child)
		}
	}

	return maxDepth
}

// assignTimeValue parses diverse database timestamp encodings into a time.Time.
func assignTimeValue(dest *time.Time, value interface{}) error {
	if dest == nil {
		return fmt.Errorf("nil destination provided for time assignment")
	}
	parsed, err := parseDBTime(value)
	if err != nil {
		return err
	}
	*dest = parsed
	return nil
}

// parseDBTime normalizes the common representations emitted by SQLite and Postgres drivers.
func parseDBTime(value interface{}) (time.Time, error) {
	switch v := value.(type) {
	case nil:
		return time.Time{}, nil
	case time.Time:
		return v.UTC(), nil
	case string:
		return parseTimeString(v)
	case []byte:
		return parseTimeString(string(v))
	case sql.NullTime:
		if v.Valid {
			return v.Time.UTC(), nil
		}
		return time.Time{}, nil
	case sql.NullString:
		if v.Valid {
			return parseTimeString(v.String)
		}
		return time.Time{}, nil
	default:
		return time.Time{}, fmt.Errorf("unsupported time value type %T", value)
	}
}

var supportedTimeLayouts = []string{
	time.RFC3339Nano,
	time.RFC3339,
	"2006-01-02T15:04:05.999999999",
	"2006-01-02T15:04:05",
	"2006-01-02 15:04:05.999999999-07:00", // PostgreSQL timestamp with timezone
	"2006-01-02 15:04:05.999999999",
	"2006-01-02 15:04:05-07:00", // PostgreSQL timestamp with timezone (no microseconds)
	"2006-01-02 15:04:05",
}

func parseTimeString(value string) (time.Time, error) {
	value = strings.TrimSpace(value)
	if value == "" {
		return time.Time{}, nil
	}

	for _, layout := range supportedTimeLayouts {
		if t, err := time.Parse(layout, value); err == nil {
			return t.UTC(), nil
		}
	}

	// Some SQLite builds omit the trailing Z on RFC3339 timestamps.
	if !strings.HasSuffix(value, "Z") && strings.Contains(value, "T") && !strings.ContainsAny(value, "+-") {
		if t, err := time.Parse(time.RFC3339Nano, value+"Z"); err == nil {
			return t.UTC(), nil
		}
	}

	return time.Time{}, fmt.Errorf("unable to parse time value %q", value)
}

// MarkStaleExecutions updates executions stuck in non-terminal states beyond the provided timeout.
// Staleness is determined by updated_at (last activity) rather than started_at, so legitimately
// long-running executions that are still making progress are not incorrectly timed out.
//
// INVARIANT: callers must ensure updated_at is bumped on every meaningful execution activity.
// If updated_at is not maintained, active executions may be incorrectly reaped.
// Uses COALESCE(updated_at, created_at, started_at) to handle rows where updated_at may be NULL.
//
// An execution that is merely BLOCKED ON A CHILD is not stale, so rows with a
// non-terminal child are skipped. A parent's own updated_at stops moving while
// it waits, so without this a long child call — one agent doing many minutes of
// work in a single request — reaps its whole ancestor chain even though real
// work is happening.
//
// A child that reached a terminal state after the cutoff also shields its parent
// for one stale window, covering the brief gap between a child reporting success
// and the parent posting its own result (issue #1059). timeout children are
// excluded from this so the reaper's own kills cannot perpetuate a shield.
// Consequence: a non-timeout child that just finished delays its parent's reap
// by up to one stale window, so the bottom-up chain unwind can take a stale
// window per level rather than a single sweep. Nothing is stuck forever — a
// child that finished before the cutoff no longer shields, so the chain always
// drains.
// The conditional UPDATE re-evaluates the staleness predicates so a row that
// gains activity after selection is left alone.
//
// A row held for its offline node (status_reason node_offline, offline_hold.go)
// is never stale: its node said it would come back for it, and the hold has
// its own endings. The workflow sweep and the retry sweep skip it the same way.
func (ls *LocalStorage) MarkStaleExecutions(ctx context.Context, staleAfter time.Duration, limit int) (int, error) {
	return ls.markStaleExecutions(ctx, staleAfter, limit, nil)
}

func (ls *LocalStorage) markStaleExecutions(ctx context.Context, staleAfter time.Duration, limit int, afterCandidateSelection func()) (int, error) {
	if limit <= 0 {
		return 0, nil
	}
	if err := ctx.Err(); err != nil {
		return 0, fmt.Errorf("context cancelled before marking stale executions: %w", err)
	}

	cutoff := time.Now().UTC().Add(-staleAfter)

	db := ls.requireSQLDB()
	tsExpr := ls.staleTimestampExpr("COALESCE(updated_at, created_at, started_at)")
	executionUpdateTSExpr := ls.staleTimestampExpr("COALESCE(e.updated_at, e.created_at, e.started_at)")
	cutoffExpr := ls.staleTimestampExpr("?")
	// A child that reached a terminal state after the cutoff also shields its
	// parent. When a child finishes, the parent needs a brief window (~50-600ms)
	// to receive the result and post its own status; the parent's own updated_at
	// does not move while it waits. Without this the reaper can time the parent
	// out in that window, and the parent's real success callback then gets a 409.
	// A child that finished long before the cutoff no longer shields the parent,
	// so a genuinely stuck parent is still reaped (see issue #1059).
	childRecencyTSExpr := ls.childTerminalRecencyExpr()
	rows, err := db.QueryContext(ctx, `
		SELECT execution_id, started_at
		FROM executions e
		WHERE status IN ('running', 'pending', 'queued')
		  AND `+tsExpr+` <= `+cutoffExpr+`
		  AND COALESCE(e.status_reason, '') <> `+heldReasonSQL+`
		  AND NOT EXISTS (
		      SELECT 1 FROM executions c
		      WHERE c.parent_execution_id = e.execution_id
		        AND (
		            c.status IN ('running', 'pending', 'queued')
		            OR (c.status = 'waiting' AND COALESCE(c.status_reason, '') = '`+types.ExecutionReasonWaitingForAgentApproval+`')
		            OR (c.status != 'timeout' AND `+childRecencyTSExpr+` > `+cutoffExpr+`)
		        )
		  )
		ORDER BY `+tsExpr+` ASC
		LIMIT ?`, cutoff, cutoff, limit)
	if err != nil {
		return 0, fmt.Errorf("query stale executions: %w", err)
	}
	defer rows.Close()

	type staleRecord struct {
		id        string
		startedAt time.Time
	}

	var stale []staleRecord
	for rows.Next() {
		var rec staleRecord
		if err := rows.Scan(&rec.id, &rec.startedAt); err != nil {
			return 0, fmt.Errorf("scan stale execution: %w", err)
		}
		stale = append(stale, rec)
	}
	if err := rows.Err(); err != nil {
		return 0, fmt.Errorf("iterate stale executions: %w", err)
	}

	if len(stale) == 0 {
		return 0, nil
	}

	// Package tests use this seam to make the candidate-selection-to-update
	// interleaving deterministic; production callers leave it nil.
	if afterCandidateSelection != nil {
		afterCandidateSelection()
	}

	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return 0, fmt.Errorf("begin stale execution transaction: %w", err)
	}
	defer rollbackTx(tx, "MarkStaleExecutions")

	updateStmt, err := tx.PrepareContext(ctx, `
		UPDATE executions AS e
		SET status = ?, error_message = ?, completed_at = ?, duration_ms = ?, updated_at = ?,
		    status_reason = CASE WHEN status_reason = '`+types.ExecutionReasonAwaitingChild+`' THEN NULL ELSE status_reason END
		WHERE e.execution_id = ?
		  AND e.status IN ('running', 'pending', 'queued')
		  AND `+executionUpdateTSExpr+` <= `+cutoffExpr+`
		  AND COALESCE(e.status_reason, '') <> `+heldReasonSQL+`
		  AND NOT EXISTS (
		      SELECT 1 FROM executions c
		      WHERE c.parent_execution_id = e.execution_id
		        AND (
		            c.status IN ('running', 'pending', 'queued')
		            OR (c.status = 'waiting' AND COALESCE(c.status_reason, '') = '`+types.ExecutionReasonWaitingForAgentApproval+`')
		            OR (c.status != 'timeout' AND `+childRecencyTSExpr+` > `+cutoffExpr+`)
		        )
		  )`)
	if err != nil {
		return 0, fmt.Errorf("prepare stale execution update: %w", err)
	}
	defer updateStmt.Close()

	now := time.Now().UTC()
	timeoutMessage := "execution timed out (no activity)"

	updated := 0
	var reapedIDs []string
	for _, rec := range stale {
		duration := now.Sub(rec.startedAt)
		if duration < 0 {
			duration = 0
		}
		durationMS := duration.Milliseconds()
		if durationMS < 0 {
			durationMS = 0
		}

		result, err := updateStmt.ExecContext(
			ctx,
			types.ExecutionStatusTimeout,
			timeoutMessage,
			now,
			durationMS,
			now,
			rec.id,
			cutoff,
			cutoff,
		)
		if err != nil {
			return 0, fmt.Errorf("update stale execution %s: %w", rec.id, err)
		}

		rowsAffected, err := result.RowsAffected()
		if err != nil {
			return 0, fmt.Errorf("rows affected for execution %s: %w", rec.id, err)
		}
		if rowsAffected > 0 {
			updated++
			reapedIDs = append(reapedIDs, rec.id)
		}
	}

	if err := tx.Commit(); err != nil {
		return 0, fmt.Errorf("commit stale execution transaction: %w", err)
	}

	for _, id := range reapedIDs {
		ls.notifyExecutionTerminal(id)
	}

	return updated, nil
}

// MarkStaleWorkflowExecutions updates workflow executions stuck in non-terminal states
// when both the workflow and its paired execution activity timestamps exceed the
// staleAfter threshold. This catches orphaned child executions whose parent failed
// without cascading cancellation while allowing activity recorded in either table
// to keep the execution alive.
//
// See MarkStaleExecutions for the updated_at invariant, the COALESCE fallback
// rationale, and why a row with a non-terminal child is skipped rather than reaped.
func (ls *LocalStorage) MarkStaleWorkflowExecutions(ctx context.Context, staleAfter time.Duration, limit int) (int, error) {
	return ls.markStaleWorkflowExecutions(ctx, staleAfter, limit, nil)
}

func (ls *LocalStorage) markStaleWorkflowExecutions(ctx context.Context, staleAfter time.Duration, limit int, afterCandidateSelection func()) (int, error) {
	if limit <= 0 {
		return 0, nil
	}
	if err := ctx.Err(); err != nil {
		return 0, fmt.Errorf("context cancelled before marking stale workflow executions: %w", err)
	}

	cutoff := time.Now().UTC().Add(-staleAfter)

	db := ls.requireSQLDB()
	workflowTSExpr := ls.staleTimestampExpr("COALESCE(w.updated_at, w.created_at, w.started_at)")
	executionTSExpr := ls.staleTimestampExpr("COALESCE(e.updated_at, e.created_at, e.started_at)")
	cutoffExpr := ls.staleTimestampExpr("?")
	// A child workflow that reached a terminal state after the cutoff also
	// shields its parent, covering the brief window between a child reporting
	// success and the parent posting its own result (see issue #1059). A child
	// that finished long before the cutoff no longer shields the parent, so a
	// genuinely stuck parent workflow is still reaped.
	childRecencyTSExpr := ls.childTerminalRecencyExpr()
	// The legacy reaper runs first and makes its row terminal while updating
	// updated_at. Terminal rows must not shield their still-active workflow row
	// from this reaper, or the two tables could remain out of sync forever.
	rows, err := db.QueryContext(ctx, `
		SELECT w.execution_id, w.started_at
		FROM workflow_executions w
		LEFT JOIN executions e
		  ON e.execution_id = w.execution_id
		 AND e.status IN ('running', 'pending', 'queued', 'waiting')
		WHERE w.status IN ('running', 'pending', 'queued', 'waiting')
		  AND `+workflowTSExpr+` <= `+cutoffExpr+`
		  AND (e.execution_id IS NULL OR `+executionTSExpr+` <= `+cutoffExpr+`)
		  AND COALESCE(w.approval_status, '') != 'pending'
		  AND COALESCE(w.status_reason, '') NOT IN (`+heldReasonSQL+`, '`+types.ExecutionReasonWaitingForAgentApproval+`')
		  AND NOT EXISTS (
		      SELECT 1 FROM workflow_executions c
		      WHERE c.parent_execution_id = w.execution_id
		        AND (
		            c.status IN ('running', 'pending', 'queued', 'waiting')
		            OR (c.status != 'timeout' AND `+childRecencyTSExpr+` > `+cutoffExpr+`)
		        )
		  )
		ORDER BY `+workflowTSExpr+` ASC
		LIMIT ?`, cutoff, cutoff, cutoff, limit)
	if err != nil {
		return 0, fmt.Errorf("query stale workflow executions: %w", err)
	}
	defer rows.Close()

	type staleRecord struct {
		id        string
		startedAt time.Time
	}

	var stale []staleRecord
	for rows.Next() {
		var rec staleRecord
		if err := rows.Scan(&rec.id, &rec.startedAt); err != nil {
			return 0, fmt.Errorf("scan stale workflow execution: %w", err)
		}
		stale = append(stale, rec)
	}
	if err := rows.Err(); err != nil {
		return 0, fmt.Errorf("iterate stale workflow executions: %w", err)
	}

	if len(stale) == 0 {
		return 0, nil
	}

	// Package tests use this seam to make the candidate-selection-to-update
	// interleaving deterministic; production callers leave it nil.
	if afterCandidateSelection != nil {
		afterCandidateSelection()
	}

	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return 0, fmt.Errorf("begin stale workflow execution transaction: %w", err)
	}
	defer rollbackTx(tx, "MarkStaleWorkflowExecutions")

	updateStmt, err := tx.PrepareContext(ctx, `
		UPDATE workflow_executions AS w
		SET status = ?, error_message = ?, completed_at = ?, duration_ms = ?, updated_at = ?,
		    status_reason = CASE WHEN status_reason = '`+types.ExecutionReasonAwaitingChild+`' THEN NULL ELSE status_reason END
		WHERE w.execution_id = ?
		  AND w.status IN ('running', 'pending', 'queued', 'waiting')
		  AND `+workflowTSExpr+` <= `+cutoffExpr+`
		  AND (
		      NOT EXISTS (
		          SELECT 1 FROM executions e
		          WHERE e.execution_id = w.execution_id
		            AND e.status IN ('running', 'pending', 'queued', 'waiting')
		      )
		      OR EXISTS (
		          SELECT 1 FROM executions e
		          WHERE e.execution_id = w.execution_id
		            AND e.status IN ('running', 'pending', 'queued', 'waiting')
		            AND `+executionTSExpr+` <= `+cutoffExpr+`
		      )
		  )
		  AND COALESCE(w.approval_status, '') != 'pending'
		  AND COALESCE(w.status_reason, '') NOT IN (`+heldReasonSQL+`, '`+types.ExecutionReasonWaitingForAgentApproval+`')
		  AND NOT EXISTS (
		      SELECT 1 FROM workflow_executions c
		      WHERE c.parent_execution_id = w.execution_id
		        AND (
		            c.status IN ('running', 'pending', 'queued', 'waiting')
		            OR (c.status != 'timeout' AND `+childRecencyTSExpr+` > `+cutoffExpr+`)
		        )
		  )`)
	if err != nil {
		return 0, fmt.Errorf("prepare stale workflow execution update: %w", err)
	}
	defer updateStmt.Close()

	// Also sync the executions table so both tables stay consistent.
	syncExecStmt, err := tx.PrepareContext(ctx, `
		UPDATE executions
		SET status = ?, error_message = ?, completed_at = ?, duration_ms = ?, updated_at = ?,
		    status_reason = CASE WHEN status_reason = '`+types.ExecutionReasonAwaitingChild+`' THEN NULL ELSE status_reason END
		WHERE execution_id = ? AND status IN ('running', 'pending', 'queued', 'waiting')`)
	if err != nil {
		return 0, fmt.Errorf("prepare stale execution sync update: %w", err)
	}
	defer syncExecStmt.Close()

	now := time.Now().UTC()
	timeoutMessage := "execution timed out (no activity)"

	updated := 0
	var reapedIDs []string
	for _, rec := range stale {
		duration := now.Sub(rec.startedAt)
		if duration < 0 {
			duration = 0
		}
		durationMS := int(duration.Milliseconds())
		if durationMS < 0 {
			durationMS = 0
		}

		result, err := updateStmt.ExecContext(
			ctx,
			types.ExecutionStatusTimeout,
			timeoutMessage,
			now,
			durationMS,
			now,
			rec.id,
			cutoff,
			cutoff,
			cutoff,
		)
		if err != nil {
			return 0, fmt.Errorf("update stale workflow execution %s: %w", rec.id, err)
		}

		rowsAffected, err := result.RowsAffected()
		if err != nil {
			return 0, fmt.Errorf("rows affected for workflow execution %s: %w", rec.id, err)
		}
		if rowsAffected > 0 {
			// Keep executions table in sync.
			_, _ = syncExecStmt.ExecContext(
				ctx,
				types.ExecutionStatusTimeout,
				timeoutMessage,
				now,
				durationMS,
				now,
				rec.id,
			)
			updated++
			reapedIDs = append(reapedIDs, rec.id)
		}
	}

	if err := tx.Commit(); err != nil {
		return 0, fmt.Errorf("commit stale workflow execution transaction: %w", err)
	}

	for _, id := range reapedIDs {
		ls.notifyExecutionTerminal(id)
	}

	return updated, nil
}

// MarkAgentExecutionsOrphaned fails every still-running execution and workflow
// execution owned by the given agent_node_id. This is invoked when an agent
// re-registers with a new instance_id — the previous OS process is gone, and
// any cross-agent `Agent.call` that was in its `wait_for_execution_result`
// loop has lost its in-memory state with that process. Leaving those rows in
// `running` strands the parent reasoner indefinitely (this is exactly the
// run_1778004368903_9345a88f case observed in production), so we fail them
// up-front the moment we detect the restart.
//
// reasonMessage is written to error_message AND status_reason. The terminal
// status used is "failed" (the agent restarted mid-execution; the work was
// not completed and was not a deadline timeout).
//
// Executions marked ExecutionReasonAwaitingAgentRestart are deliberately
// exempt: those are the ones the dispatcher is holding open ACROSS this very
// restart and is about to re-send. Reaping them would fail the run that the
// restart-absorbing retry exists to save.
//
// Two single bulk UPDATEs — workflow_executions is the source of truth for
// the DAG UI; the legacy `executions` table is mirrored best-effort so any
// older code path reading it sees a consistent picture. We deliberately do
// not write duration_ms here: the row's started_at is preserved, so consumers
// that need the runtime can compute completed_at - started_at directly.
func (ls *LocalStorage) MarkAgentExecutionsOrphaned(ctx context.Context, agentNodeID, reasonMessage string) (int, error) {
	return ls.markAgentExecutionsOrphaned(ctx, agentNodeID, "*", reasonMessage, time.Time{})
}

// MarkAgentInstanceExecutionsOrphaned limits restart cleanup to the departing
// process plus legacy rows which predate per-execution instance stamping. A
// non-zero createdBefore boundary excludes executions created after the
// replacement registered; a zero boundary preserves the historical behavior.
func (ls *LocalStorage) MarkAgentInstanceExecutionsOrphaned(ctx context.Context, agentNodeID, departingInstanceID, reasonMessage string, createdBefore time.Time) (int, error) {
	return ls.markAgentExecutionsOrphaned(ctx, agentNodeID, departingInstanceID, reasonMessage, createdBefore)
}

// SetExecutionRestartedAs records the forward restart pointer on both
// execution representations. The lightweight executions row is required; the
// workflow row is updated when present for read-model parity.
func (ls *LocalStorage) SetExecutionRestartedAs(ctx context.Context, sourceExecutionID, newExecutionID string) error {
	sourceExecutionID = strings.TrimSpace(sourceExecutionID)
	newExecutionID = strings.TrimSpace(newExecutionID)
	if sourceExecutionID == "" || newExecutionID == "" {
		return fmt.Errorf("source and successor execution_id are required")
	}

	db := ls.requireSQLDB()
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("begin restarted_as update: %w", err)
	}
	defer rollbackTx(tx, "SetExecutionRestartedAs:"+sourceExecutionID)

	result, err := tx.ExecContext(ctx, `UPDATE executions SET restarted_as_execution_id = ?, updated_at = ? WHERE execution_id = ?`, newExecutionID, time.Now().UTC(), sourceExecutionID)
	if err != nil {
		return fmt.Errorf("update execution restarted_as: %w", err)
	}
	if affected, rowsErr := result.RowsAffected(); rowsErr == nil && affected == 0 {
		return fmt.Errorf("execution %s not found", sourceExecutionID)
	}
	if _, err := tx.ExecContext(ctx, `UPDATE workflow_executions SET restarted_as_execution_id = ?, updated_at = ? WHERE execution_id = ?`, newExecutionID, time.Now().UTC(), sourceExecutionID); err != nil {
		return fmt.Errorf("update workflow execution restarted_as: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit restarted_as update: %w", err)
	}
	return nil
}

func (ls *LocalStorage) markAgentExecutionsOrphaned(ctx context.Context, agentNodeID, departingInstanceID, reasonMessage string, createdBefore time.Time) (int, error) {
	if strings.TrimSpace(agentNodeID) == "" {
		return 0, fmt.Errorf("agent_node_id is required")
	}
	if strings.TrimSpace(reasonMessage) == "" {
		reasonMessage = "agent_restart_orphaned"
	}

	db := ls.requireSQLDB()
	now := time.Now().UTC()
	createdBeforeClause := ""
	if !createdBefore.IsZero() {
		createdBeforeClause = " AND " + ls.staleTimestampExpr("created_at") + " < " + ls.staleTimestampExpr("?")
		createdBefore = createdBefore.UTC()
	}
	workflowArgs := []interface{}{
		types.ExecutionStatusFailed, reasonMessage, reasonMessage, now, now, agentNodeID, departingInstanceID, departingInstanceID,
		types.ExecutionReasonAwaitingAgentRestart, types.ExecutionReasonWaitingForAgentApproval,
	}
	if createdBeforeClause != "" {
		workflowArgs = append(workflowArgs, createdBefore)
	}

	res, err := db.ExecContext(ctx, `
		UPDATE workflow_executions
		SET status = ?, status_reason = ?, error_message = ?, completed_at = ?, updated_at = ?
		WHERE agent_node_id = ?
		  AND (? = '*' OR COALESCE(instance_id, '') = '' OR instance_id = ?)
		  AND status IN ('running', 'pending', 'queued', 'waiting')
		  AND COALESCE(status_reason, '') NOT IN (?, ?)`+createdBeforeClause,
		workflowArgs...)
	if err != nil {
		return 0, fmt.Errorf("update orphaned workflow executions: %w", err)
	}
	affected, _ := res.RowsAffected()

	var orphanedIDs []string
	if ls.hasExecutionTerminalHooks() {
		selectArgs := []interface{}{
			agentNodeID, departingInstanceID, departingInstanceID,
			types.ExecutionReasonAwaitingAgentRestart, types.ExecutionReasonWaitingForAgentApproval,
		}
		if createdBeforeClause != "" {
			selectArgs = append(selectArgs, createdBefore)
		}
		if rows, selErr := db.QueryContext(ctx, `
			SELECT execution_id
			FROM executions
			WHERE agent_node_id = ?
			  AND (? = '*' OR COALESCE(instance_id, '') = '' OR instance_id = ?)
			  AND status IN ('running', 'pending', 'queued', 'waiting')
			  AND COALESCE(status_reason, '') NOT IN (?, ?)`+createdBeforeClause,
			selectArgs...); selErr == nil {
			for rows.Next() {
				var id string
				if scanErr := rows.Scan(&id); scanErr == nil && id != "" {
					orphanedIDs = append(orphanedIDs, id)
				}
			}
			_ = rows.Close()
		}
	}

	// Best-effort sync to the legacy `executions` table. Errors are
	// intentionally swallowed: workflow_executions is the source of truth,
	// and the legacy mirror is allowed to lag without blocking restart
	// recovery.
	executionArgs := append([]interface{}(nil), workflowArgs...)
	_, _ = db.ExecContext(ctx, `
		UPDATE executions
		SET status = ?, status_reason = ?, error_message = ?, completed_at = ?, updated_at = ?
		WHERE agent_node_id = ?
		  AND (? = '*' OR COALESCE(instance_id, '') = '' OR instance_id = ?)
		  AND status IN ('running', 'pending', 'queued', 'waiting')
		  AND COALESCE(status_reason, '') NOT IN (?, ?)`+createdBeforeClause,
		executionArgs...)

	for _, id := range orphanedIDs {
		ls.notifyExecutionTerminal(id)
	}

	return int(affected), nil
}

// RetryStaleWorkflowExecutions finds stale workflow executions that haven't exceeded
// maxRetries and resets both workflow_executions and executions back to "pending"
// so the paired records stay in sync for the retry path. The candidate predicates
// are repeated in both conditional updates, so activity after selection — including
// a heartbeat landing between the workflow and execution statements — prevents a retry.
// A candidate is only committed and reported as retried when both records move.
func (ls *LocalStorage) RetryStaleWorkflowExecutions(ctx context.Context, staleAfter time.Duration, maxRetries int, limit int) ([]string, error) {
	return ls.retryStaleWorkflowExecutions(ctx, staleAfter, maxRetries, limit, nil)
}

func (ls *LocalStorage) retryStaleWorkflowExecutions(ctx context.Context, staleAfter time.Duration, maxRetries int, limit int, afterCandidateSelection func()) ([]string, error) {
	if limit <= 0 || maxRetries <= 0 {
		return nil, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("context cancelled: %w", err)
	}

	cutoff := time.Now().UTC().Add(-staleAfter)
	db := ls.requireSQLDB()
	workflowTSExpr := ls.staleTimestampExpr("COALESCE(w.updated_at, w.created_at, w.started_at)")
	executionTSExpr := ls.staleTimestampExpr("COALESCE(e.updated_at, e.created_at, e.started_at)")
	cutoffExpr := ls.staleTimestampExpr("?")
	// A child that reached a terminal state after the cutoff shields its parent
	// for one stale window, covering the gap between a child reporting success
	// and the parent posting its own result. Without this the retry sweep — which
	// runs before both reapers when max_retries > 0 — resets a live parent to
	// pending mid-flight (issue #1059). timeout children are excluded so the
	// reaper's own kills cannot perpetuate a shield.
	childRecencyTSExpr := ls.childTerminalRecencyExpr()

	rows, err := db.QueryContext(ctx, `
		SELECT w.execution_id
		FROM workflow_executions w
		LEFT JOIN executions e
		  ON e.execution_id = w.execution_id
		 AND e.status IN ('running', 'pending', 'queued', 'waiting')
		WHERE w.status IN ('running', 'pending', 'queued')
		  AND w.retry_count < ?
		  AND `+workflowTSExpr+` <= `+cutoffExpr+`
		  AND (e.execution_id IS NULL OR `+executionTSExpr+` <= `+cutoffExpr+`)
		  AND COALESCE(w.approval_status, '') != 'pending'
		  AND COALESCE(w.status_reason, '') NOT IN (`+heldReasonSQL+`, '`+types.ExecutionReasonWaitingForAgentApproval+`')
		  AND NOT EXISTS (
		      SELECT 1 FROM workflow_executions c
		      WHERE c.parent_execution_id = w.execution_id
		        AND (
		            c.status IN ('running', 'pending', 'queued', 'waiting')
		            OR (c.status != 'timeout' AND `+childRecencyTSExpr+` > `+cutoffExpr+`)
		        )
		  )
		ORDER BY `+workflowTSExpr+` ASC
		LIMIT ?`, maxRetries, cutoff, cutoff, cutoff, limit)
	if err != nil {
		return nil, fmt.Errorf("query retriable workflow executions: %w", err)
	}
	defer rows.Close()

	var ids []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return nil, fmt.Errorf("scan retriable workflow execution: %w", err)
		}
		ids = append(ids, id)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate retriable workflow executions: %w", err)
	}

	if len(ids) == 0 {
		return nil, nil
	}

	// Package tests use this seam to make the candidate-selection-to-update
	// interleaving deterministic; production callers leave it nil.
	if afterCandidateSelection != nil {
		afterCandidateSelection()
	}

	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return nil, fmt.Errorf("begin retry transaction: %w", err)
	}
	defer rollbackTx(tx, "RetryStaleWorkflowExecutions")

	now := time.Now().UTC()
	retryReason := "auto-retry after stale timeout"

	workflowStmt, err := tx.PrepareContext(ctx, `
		UPDATE workflow_executions AS w
		SET status = 'pending',
		    retry_count = retry_count + 1,
		    error_message = ?,
		    completed_at = NULL,
		    updated_at = ?
		WHERE w.execution_id = ?
		  AND w.status IN ('running', 'pending', 'queued')
		  AND w.retry_count < ?
		  AND `+workflowTSExpr+` <= `+cutoffExpr+`
		  AND (
		      NOT EXISTS (
		          SELECT 1 FROM executions e
		          WHERE e.execution_id = w.execution_id
		            AND e.status IN ('running', 'pending', 'queued', 'waiting')
		      )
		      OR EXISTS (
		          SELECT 1 FROM executions e
		          WHERE e.execution_id = w.execution_id
		            AND e.status IN ('running', 'pending', 'queued', 'waiting')
		            AND `+executionTSExpr+` <= `+cutoffExpr+`
		      )
		  )
		  AND COALESCE(w.approval_status, '') != 'pending'
		  AND COALESCE(w.status_reason, '') <> `+heldReasonSQL+`
		  AND NOT EXISTS (
		      SELECT 1 FROM workflow_executions c
		      WHERE c.parent_execution_id = w.execution_id
		        AND (
		            c.status IN ('running', 'pending', 'queued', 'waiting')
		            OR (c.status != 'timeout' AND `+childRecencyTSExpr+` > `+cutoffExpr+`)
		        )
		  )`)
	if err != nil {
		return nil, fmt.Errorf("prepare retry statement: %w", err)
	}
	defer workflowStmt.Close()

	// The execution update repeats the staleness predicate: a heartbeat can
	// land between the workflow guard above and this statement, and the fresh
	// execution must not be dragged back to pending.
	executionStmt, err := tx.PrepareContext(ctx, `
		UPDATE executions AS e
		SET status = 'pending',
		    error_message = ?,
		    completed_at = NULL,
		    duration_ms = NULL,
		    updated_at = ?
		WHERE e.execution_id = ?
		  AND e.status IN ('running', 'pending', 'queued')
		  AND COALESCE(e.status_reason, '') <> `+heldReasonSQL+`
		  AND `+executionTSExpr+` <= `+cutoffExpr)
	if err != nil {
		return nil, fmt.Errorf("prepare execution retry statement: %w", err)
	}
	defer executionStmt.Close()

	// Each candidate is wrapped in a savepoint so it can be undone as a unit:
	// when the paired execution update loses to activity that arrived between
	// the two statements, the workflow half must not be committed either.
	const retryCandidateSavepoint = "retry_stale_candidate"
	releaseCandidate := func() error {
		_, err := tx.ExecContext(ctx, "RELEASE SAVEPOINT "+retryCandidateSavepoint)
		return err
	}

	var retried []string
	for _, id := range ids {
		if _, err := tx.ExecContext(ctx, "SAVEPOINT "+retryCandidateSavepoint); err != nil {
			return retried, fmt.Errorf("savepoint for retry candidate %s: %w", id, err)
		}

		result, err := workflowStmt.ExecContext(ctx, retryReason, now, id, maxRetries, cutoff, cutoff, cutoff)
		if err != nil {
			return retried, fmt.Errorf("retry workflow execution %s: %w", id, err)
		}
		affected, err := result.RowsAffected()
		if err != nil {
			return retried, fmt.Errorf("rows affected for workflow execution %s: %w", id, err)
		}
		if affected == 0 {
			if err := releaseCandidate(); err != nil {
				return retried, fmt.Errorf("release savepoint for workflow execution %s: %w", id, err)
			}
			continue
		}

		execResult, err := executionStmt.ExecContext(ctx, retryReason, now, id, cutoff)
		if err != nil {
			return retried, fmt.Errorf("retry execution %s: %w", id, err)
		}
		execAffected, err := execResult.RowsAffected()
		if err != nil {
			return retried, fmt.Errorf("rows affected for execution %s: %w", id, err)
		}
		if execAffected == 0 {
			// The paired execution did not move. A heartbeat landing between
			// the statements leaves it active but no longer stale, and the
			// workflow half must be rolled back so the candidate stays
			// all-or-nothing. The pre-existing workflow-only paths (no paired
			// row, terminal row, or waiting row) keep their old outcome.
			var wokeBetweenStatements bool
			err = tx.QueryRowContext(ctx, `
				SELECT EXISTS (
				    SELECT 1 FROM executions AS e
				    WHERE e.execution_id = ?
				      AND e.status IN ('running', 'pending', 'queued')
				      AND `+executionTSExpr+` > `+cutoffExpr+`
				)`, id, cutoff).Scan(&wokeBetweenStatements)
			if err != nil {
				return retried, fmt.Errorf("check execution activity for %s: %w", id, err)
			}
			if wokeBetweenStatements {
				if _, err := tx.ExecContext(ctx, "ROLLBACK TO SAVEPOINT "+retryCandidateSavepoint); err != nil {
					return retried, fmt.Errorf("rollback retry candidate %s: %w", id, err)
				}
				if err := releaseCandidate(); err != nil {
					return retried, fmt.Errorf("release rolled-back savepoint for %s: %w", id, err)
				}
				continue
			}
		}

		if err := releaseCandidate(); err != nil {
			return retried, fmt.Errorf("release savepoint for retry candidate %s: %w", id, err)
		}
		retried = append(retried, id)
	}

	if err := tx.Commit(); err != nil {
		return nil, fmt.Errorf("commit retry transaction: %w", err)
	}

	return retried, nil
}

func scanExecution(scanner interface {
	Scan(dest ...interface{}) error
}) (*types.Execution, error) {
	var (
		exec                         types.Execution
		parentExecutionID, sessionID sql.NullString
		actorID                      sql.NullString
		restartedAsExecutionID       sql.NullString
		inputURI                     sql.NullString
		resultURI                    sql.NullString
		statusReason                 sql.NullString
		inputPayload                 []byte
		resultPayload                []byte
		errorMessage                 sql.NullString
		completedAt                  sql.NullTime
		durationMS                   sql.NullInt64
		notesJSON                    []byte
	)

	err := scanner.Scan(
		&exec.ExecutionID,
		&exec.RunID,
		&parentExecutionID,
		&exec.AgentNodeID,
		&exec.InstanceID,
		&restartedAsExecutionID,
		&exec.ReasonerID,
		&exec.NodeID,
		&exec.CallerDID,
		&exec.Status,
		&statusReason,
		&inputPayload,
		&resultPayload,
		&errorMessage,
		&inputURI,
		&resultURI,
		&sessionID,
		&actorID,
		&exec.StartedAt,
		&completedAt,
		&durationMS,
		&notesJSON,
		&exec.CreatedAt,
		&exec.UpdatedAt,
	)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, nil
		}
		return nil, fmt.Errorf("scan execution: %w", err)
	}

	if parentExecutionID.Valid {
		exec.ParentExecutionID = &parentExecutionID.String
	}
	if restartedAsExecutionID.Valid {
		exec.RestartedAsExecutionID = &restartedAsExecutionID.String
	}
	if sessionID.Valid {
		exec.SessionID = &sessionID.String
	}
	if actorID.Valid {
		exec.ActorID = &actorID.String
	}
	if statusReason.Valid {
		exec.StatusReason = &statusReason.String
	}
	exec.InputPayload = append(json.RawMessage(nil), inputPayload...)
	if len(resultPayload) > 0 {
		exec.ResultPayload = append(json.RawMessage(nil), resultPayload...)
	}
	if errorMessage.Valid {
		exec.ErrorMessage = &errorMessage.String
	}
	if inputURI.Valid {
		exec.InputURI = &inputURI.String
	}
	if resultURI.Valid {
		exec.ResultURI = &resultURI.String
	}
	if completedAt.Valid {
		t := completedAt.Time
		exec.CompletedAt = &t
	}
	if durationMS.Valid {
		val := durationMS.Int64
		exec.DurationMS = &val
	}
	if len(notesJSON) > 0 {
		if err := json.Unmarshal(notesJSON, &exec.Notes); err != nil {
			return nil, fmt.Errorf("unmarshal notes: %w", err)
		}
	}

	return &exec, nil
}

func (ls *LocalStorage) enrichExecutionWebhook(ctx context.Context, exec *types.Execution, includeEvents bool) {
	if exec == nil {
		return
	}

	registered, err := ls.HasExecutionWebhook(ctx, exec.ExecutionID)
	if err != nil {
		logger.Logger.Warn().
			Err(err).
			Str("execution_id", exec.ExecutionID).
			Msg("could not determine webhook registration state")
		return
	}

	exec.WebhookRegistered = registered
	if !registered || !includeEvents {
		return
	}

	events, err := ls.ListExecutionWebhookEvents(ctx, exec.ExecutionID)
	if err != nil {
		logger.Logger.Warn().
			Err(err).
			Str("execution_id", exec.ExecutionID).
			Msg("failed to load execution webhook events")
		return
	}
	exec.WebhookEvents = events
}

func (ls *LocalStorage) populateWebhookRegistration(ctx context.Context, executions []*types.Execution) {
	if len(executions) == 0 {
		return
	}

	select {
	case <-ctx.Done():
		return
	default:
	}

	ids := make([]string, 0, len(executions))
	for _, exec := range executions {
		if exec == nil {
			continue
		}
		ids = append(ids, exec.ExecutionID)
	}

	registeredMap, err := ls.ListExecutionWebhooksRegistered(ctx, ids)
	if err != nil {
		logger.Logger.Warn().Err(err).Msg("failed to load webhook registration states")
		return
	}

	for _, exec := range executions {
		if exec == nil {
			continue
		}
		exec.WebhookRegistered = registeredMap[exec.ExecutionID]
	}
}

func bytesOrNil(raw json.RawMessage) interface{} {
	if len(raw) == 0 {
		return nil
	}
	return []byte(raw)
}

func utcTimePtr(t *time.Time) *time.Time {
	if t == nil {
		return nil
	}
	u := t.UTC()
	return &u
}

// ReceiptSweepCursor is the keyset position a receipt sweep resumes from: the
// (COALESCE(completed_at, updated_at), execution_id) of the last row the
// previous sweep page returned. Rows are ordered newest first, so the next
// page continues with rows strictly older than this pair.
type ReceiptSweepCursor struct {
	// CompletedAt is the parsed completion time, for logging and tests.
	CompletedAt time.Time
	// completedAtRaw is the value exactly as the database returned it, bound
	// back verbatim so the keyset comparison sees the same representation
	// the ORDER BY sorts on (SQLite stores timestamps as text in whatever
	// layout the writer used).
	completedAtRaw interface{}
	ExecutionID    string
}

// ListTerminalExecutionsWithoutReceiptsPage returns up to limit execution IDs
// that reached a terminal status at or after since and have no execution
// receipt row (kind = 'execution') in execution_vcs, newest first. When
// cursor is non-nil the page starts strictly after the cursor's
// (completed_at, execution_id) pair, so a caller that remembers the last row
// of each page can walk past executions it cannot issue instead of re-reading
// the newest ones forever. Backed by idx_executions_receipt_sweep, whose
// columns are (status, COALESCE(completed_at, updated_at), execution_id).
func (ls *LocalStorage) ListTerminalExecutionsWithoutReceiptsPage(ctx context.Context, since time.Time, limit int, cursor *ReceiptSweepCursor) ([]string, *ReceiptSweepCursor, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if limit <= 0 {
		limit = 500
	}
	query := `
		SELECT e.execution_id, COALESCE(e.completed_at, e.updated_at) AS completed_at
		FROM executions e
		WHERE e.status IN ('succeeded', 'failed', 'cancelled', 'timeout')
		  AND COALESCE(e.completed_at, e.updated_at) >= ?`
	args := []interface{}{since.UTC()}
	if cursor != nil && cursor.ExecutionID != "" {
		query += `
		  AND (COALESCE(e.completed_at, e.updated_at), e.execution_id) < (?, ?)`
		args = append(args, cursor.completedAtRaw, cursor.ExecutionID)
	}
	query += `
		  AND NOT EXISTS (
		      SELECT 1
		      FROM execution_vcs v
		      WHERE v.execution_id = e.execution_id
		        AND v.kind = 'execution'
		  )
		ORDER BY COALESCE(e.completed_at, e.updated_at) DESC, e.execution_id DESC
		LIMIT ?`
	args = append(args, limit)

	rows, err := ls.requireSQLDB().QueryContext(ctx, query, args...)
	if err != nil {
		return nil, nil, fmt.Errorf("list terminal executions without receipts: %w", err)
	}
	defer rows.Close()

	var ids []string
	var last ReceiptSweepCursor
	for rows.Next() {
		var id string
		var completedAtRaw interface{}
		if err := rows.Scan(&id, &completedAtRaw); err != nil {
			return nil, nil, fmt.Errorf("scan execution_id without receipt: %w", err)
		}
		completedAt, err := parseDBTime(completedAtRaw)
		if err != nil {
			return nil, nil, fmt.Errorf("parse completed_at without receipt: %w", err)
		}
		ids = append(ids, id)
		last = ReceiptSweepCursor{CompletedAt: completedAt, completedAtRaw: completedAtRaw, ExecutionID: id}
	}
	if err := rows.Err(); err != nil {
		return nil, nil, fmt.Errorf("iterate terminal executions without receipts: %w", err)
	}
	if len(ids) == 0 {
		return ids, nil, nil
	}
	return ids, &last, nil
}

// ListTerminalExecutionsWithoutReceipts returns up to limit execution IDs that
// reached a terminal status at or after since and have no execution receipt row
// (kind = 'execution') in execution_vcs, newest first. It is the first page of
// ListTerminalExecutionsWithoutReceiptsPage; sweeps that need to walk past
// unissuable executions use the paged form. Backed by idx_executions_receipt_sweep.
func (ls *LocalStorage) ListTerminalExecutionsWithoutReceipts(ctx context.Context, since time.Time, limit int) ([]string, error) {
	ids, _, err := ls.ListTerminalExecutionsWithoutReceiptsPage(ctx, since, limit, nil)
	return ids, err
}
