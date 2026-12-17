package storage

import (
	"fmt"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// TestExecutionReceipt_StorageSweepQuery_KeysetCursorPages checks the paged
// form of the receipt sweep query: following the returned cursor walks every
// terminal execution without a receipt exactly once, newest first, including
// rows that share a completion time; a cursor past the oldest row returns an
// empty page with no cursor, so the issuer wraps to the newest row. It also
// checks the cursor predicate keeps the sweep index in use on SQLite.
func TestExecutionReceipt_StorageSweepQuery_KeysetCursorPages(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	now := time.Now().UTC()

	// Newest: 600 failing rows, 1 ms apart; older: 5 healthy rows an hour back.
	for n := 0; n < 600; n++ {
		at := now.Add(-time.Duration(n) * time.Millisecond)
		require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID: fmt.Sprintf("exec-cursor-fail-%04d", n),
			RunID:       "wf-cursor",
			AgentNodeID: "node-quarantined",
			ReasonerID:  "work",
			NodeID:      "node-quarantined",
			Status:      types.ExecutionStatusSucceeded,
			StartedAt:   at,
			CompletedAt: &at,
		}))
	}
	// Same completion time for all five: the execution_id tiebreaker must
	// keep the cursor from skipping or repeating rows.
	healthyAt := now.Add(-time.Hour)
	var healthyIDs []string
	for n := 0; n < 5; n++ {
		id := fmt.Sprintf("exec-cursor-healthy-%d", n)
		healthyIDs = append(healthyIDs, id)
		require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID: id,
			RunID:       "wf-cursor",
			AgentNodeID: "node-healthy",
			ReasonerID:  "work",
			NodeID:      "node-healthy",
			Status:      types.ExecutionStatusSucceeded,
			StartedAt:   healthyAt,
			CompletedAt: &healthyAt,
		}))
	}
	// Outside the lookback window: never returned.
	old := now.Add(-30 * 24 * time.Hour)
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-cursor-too-old",
		RunID:       "wf-cursor",
		AgentNodeID: "node-healthy",
		ReasonerID:  "work",
		NodeID:      "node-healthy",
		Status:      types.ExecutionStatusSucceeded,
		StartedAt:   old,
		CompletedAt: &old,
	}))

	since := now.Add(-7 * 24 * time.Hour)
	const batch = 100
	seen := make(map[string]int)
	var order []string
	var cursor *ReceiptSweepCursor
	pages := 0
	for {
		ids, next, err := ls.ListTerminalExecutionsWithoutReceiptsPage(ctx, since, batch, cursor)
		require.NoError(t, err)
		require.LessOrEqual(t, len(ids), batch)
		for _, id := range ids {
			seen[id]++
			order = append(order, id)
		}
		pages++
		if next == nil {
			break
		}
		cursor = next
		require.Less(t, pages, 20, "cursor did not reach the end of the window")
	}

	require.Len(t, seen, 605)
	require.NotContains(t, seen, "exec-cursor-too-old")
	for id, n := range seen {
		require.Equal(t, 1, n, "%s returned %d times across pages", id, n)
	}
	// Newest first: the failing rows come before the hour-old healthy ones.
	require.Equal(t, "exec-cursor-fail-0000", order[0])
	for _, id := range healthyIDs {
		require.Contains(t, order[len(order)-5:], id, "healthy rows must be reachable by paging")
	}

	// The unpaged form is still the first page.
	first, err := ls.ListTerminalExecutionsWithoutReceipts(ctx, since, batch)
	require.NoError(t, err)
	require.Equal(t, order[:batch], first)

	// The cursor predicate keeps using the sweep index on SQLite.
	rows, err := ls.db.QueryContext(ctx, `
		EXPLAIN QUERY PLAN
		SELECT e.execution_id, COALESCE(e.completed_at, e.updated_at) AS completed_at
		FROM executions e
		WHERE e.status IN ('succeeded', 'failed', 'cancelled', 'timeout')
		  AND COALESCE(e.completed_at, e.updated_at) >= ?
		  AND (COALESCE(e.completed_at, e.updated_at), e.execution_id) < (?, ?)
		  AND NOT EXISTS (
		      SELECT 1
		      FROM execution_vcs v
		      WHERE v.execution_id = e.execution_id
		        AND v.kind = 'execution'
		  )
		ORDER BY COALESCE(e.completed_at, e.updated_at) DESC, e.execution_id DESC
		LIMIT ?`, since, now, "exec-cursor-fail-0000", batch)
	require.NoError(t, err)
	defer rows.Close()
	var planLines []string
	for rows.Next() {
		var id, parent, notused int
		var detail string
		require.NoError(t, rows.Scan(&id, &parent, &notused, &detail))
		planLines = append(planLines, detail)
	}
	require.NoError(t, rows.Err())
	require.Contains(t, fmt.Sprintf("%v", planLines), "idx_executions_receipt_sweep")
}
