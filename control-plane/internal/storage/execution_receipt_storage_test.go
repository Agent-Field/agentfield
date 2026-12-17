package storage

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	_ "github.com/jackc/pgx/v5/stdlib"
	"github.com/stretchr/testify/require"
)

func TestExecutionCallerDIDAndTerminalHooks(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	var (
		mu       sync.Mutex
		notified []string
	)
	unregister := ls.RegisterExecutionTerminalHook(func(execID string) {
		mu.Lock()
		defer mu.Unlock()
		notified = append(notified, execID)
	})
	defer unregister()

	// Nil hook registration must be a safe no-op.
	noopUnreg := ls.RegisterExecutionTerminalHook(nil)
	noopUnreg()

	now := time.Now().UTC()

	// 1. Create non-terminal execution with CallerDID -> no hook yet; CallerDID persists across Get/Batch/Query/Update.
	exec1 := &types.Execution{
		ExecutionID: "exec-hook-1",
		RunID:       "run-hook-1",
		AgentNodeID: "node-b",
		ReasonerID:  "work",
		NodeID:      "node-b",
		CallerDID:   "did:web:example.com:agents:agent-a",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   now,
	}
	require.NoError(t, ls.CreateExecutionRecord(ctx, exec1))

	got, err := ls.GetExecutionRecord(ctx, exec1.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, "did:web:example.com:agents:agent-a", got.CallerDID)

	batch, err := ls.GetExecutionRecordsBatch(ctx, []string{exec1.ExecutionID})
	require.NoError(t, err)
	require.Equal(t, "did:web:example.com:agents:agent-a", batch[exec1.ExecutionID].CallerDID)

	queried, err := ls.QueryExecutionRecords(ctx, types.ExecutionFilter{ExecutionID: &exec1.ExecutionID})
	require.NoError(t, err)
	require.Len(t, queried, 1)
	require.Equal(t, "did:web:example.com:agents:agent-a", queried[0].CallerDID)

	mu.Lock()
	require.Empty(t, notified)
	mu.Unlock()

	// 2. Update non-terminal -> terminal fires hook once; second terminal write does not re-fire.
	_, err = ls.UpdateExecutionRecord(ctx, exec1.ExecutionID, func(cur *types.Execution) (*types.Execution, error) {
		cur.Status = types.ExecutionStatusSucceeded
		return cur, nil
	})
	require.NoError(t, err)

	_, err = ls.UpdateExecutionRecord(ctx, exec1.ExecutionID, func(cur *types.Execution) (*types.Execution, error) {
		cur.Status = types.ExecutionStatusSucceeded
		return cur, nil
	})
	require.NoError(t, err)

	// 3. Create already-terminal execution fires hook immediately.
	exec2 := &types.Execution{
		ExecutionID: "exec-hook-2",
		RunID:       "run-hook-2",
		AgentNodeID: "node-b",
		ReasonerID:  "work",
		NodeID:      "node-b",
		Status:      types.ExecutionStatusFailed,
		StartedAt:   now,
	}
	require.NoError(t, ls.CreateExecutionRecord(ctx, exec2))

	// 4. Stale execution reaper fires hook.
	exec3 := &types.Execution{
		ExecutionID: "exec-hook-stale",
		RunID:       "run-hook-3",
		AgentNodeID: "node-b",
		ReasonerID:  "work",
		NodeID:      "node-b",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   now.Add(-time.Hour),
	}
	require.NoError(t, ls.CreateExecutionRecord(ctx, exec3))
	time.Sleep(20 * time.Millisecond)
	reaped, err := ls.MarkStaleExecutions(ctx, 10*time.Millisecond, 10)
	require.NoError(t, err)
	require.Equal(t, 1, reaped)

	// 5. Stale workflow execution reaper fires hook.
	exec4ID := "exec-hook-wf-stale"
	require.NoError(t, ls.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID:  "wf-hook-stale",
		ExecutionID: exec4ID,
		AgentNodeID: "node-b",
		ReasonerID:  "work",
		Status:      string(types.ExecutionStatusRunning),
		StartedAt:   now.Add(-time.Hour),
		CreatedAt:   now.Add(-time.Hour),
		UpdatedAt:   now.Add(-time.Hour),
	}))
	time.Sleep(20 * time.Millisecond)
	wfReaped, err := ls.MarkStaleWorkflowExecutions(ctx, 10*time.Millisecond, 10)
	require.NoError(t, err)
	require.Equal(t, 1, wfReaped)

	// 6. Orphaned agent executions reaper fires hook.
	exec5ID := "exec-hook-orphan"
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: exec5ID,
		RunID:       "run-hook-5",
		AgentNodeID: "node-orphan",
		ReasonerID:  "work",
		NodeID:      "node-orphan",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   now,
	}))
	require.NoError(t, ls.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID:  "run-hook-5",
		ExecutionID: exec5ID,
		AgentNodeID: "node-orphan",
		ReasonerID:  "work",
		Status:      string(types.ExecutionStatusRunning),
		StartedAt:   now,
		CreatedAt:   now,
		UpdatedAt:   now,
	}))
	orphaned, err := ls.MarkAgentExecutionsOrphaned(ctx, "node-orphan", "agent_restarted")
	require.NoError(t, err)
	require.Equal(t, 1, orphaned)

	// 7. CreateExecutionWithPendingApprovalCall persists CallerDID on executions table.
	execHeld := &types.Execution{
		ExecutionID: "exec-hook-held",
		RunID:       "run-hook-held",
		AgentNodeID: "node-held",
		ReasonerID:  "work",
		NodeID:      "node-held",
		CallerDID:   "did:key:caller-held",
		Status:      types.ExecutionStatusWaiting,
		StartedAt:   now,
	}
	hold := &types.PendingApprovalCall{
		ExecutionID: execHeld.ExecutionID,
		AgentNodeID: "node-held",
		Kind:        types.PendingApprovalCallKindExecute,
		State:       types.PendingApprovalCallStateHeld,
		CallerDID:   "did:key:caller-held",
		HeldAt:      now,
		ExpiresAt:   now.Add(time.Hour),
	}
	require.NoError(t, ls.CreateExecutionWithPendingApprovalCall(ctx, execHeld, hold, 10, 100))
	gotHeld, err := ls.GetExecutionRecord(ctx, execHeld.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, "did:key:caller-held", gotHeld.CallerDID)

	mu.Lock()
	gotNotified := append([]string(nil), notified...)
	mu.Unlock()

	require.Equal(t, []string{
		"exec-hook-1",
		"exec-hook-2",
		"exec-hook-stale",
		"exec-hook-wf-stale",
		"exec-hook-orphan",
	}, gotNotified)

	// Unregister stops further callbacks.
	unregister()
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-hook-after-unreg",
		RunID:       "run-hook-after",
		AgentNodeID: "node-b",
		ReasonerID:  "work",
		NodeID:      "node-b",
		Status:      types.ExecutionStatusSucceeded,
		StartedAt:   now,
	}))
	mu.Lock()
	require.Len(t, notified, 5)
	mu.Unlock()
}

func TestExecutionVC_StoreIfAbsent_ConcurrentAndDedupeIndex(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	// Error paths: nil VC and cancelled context.
	inserted, err := ls.StoreExecutionVCRecordIfAbsent(ctx, nil)
	require.Error(t, err)
	require.False(t, inserted)

	cancelledCtx, cancel := context.WithCancel(ctx)
	cancel()
	inserted, err = ls.StoreExecutionVCRecordIfAbsent(cancelledCtx, &types.ExecutionVC{VCID: "vc-cancel", ExecutionID: "exec-c"})
	require.Error(t, err)
	require.False(t, inserted)

	// Concurrent pair for same execution_id with distinct vc_id and target_did: exactly one inserts.
	execID := "exec-if-absent-race"
	start := make(chan struct{})
	var (
		wg          sync.WaitGroup
		insertCount int
		mu          sync.Mutex
	)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			vc := &types.ExecutionVC{
				VCID:        "vc-race-" + string(rune('a'+idx)),
				ExecutionID: execID,
				WorkflowID:  "wf-race",
				SessionID:   "sess-race",
				IssuerDID:   "did:key:issuer",
				TargetDID:   "did:key:target-" + string(rune('a'+idx)),
				CallerDID:   "did:key:caller",
				VCDocument:  json.RawMessage(`{"vc":true}`),
				Signature:   "sig",
				InputHash:   "in",
				OutputHash:  "out",
				Status:      string(types.ExecutionStatusSucceeded),
			}
			<-start
			ok, insertErr := ls.StoreExecutionVCRecordIfAbsent(ctx, vc)
			require.NoError(t, insertErr)
			if ok {
				mu.Lock()
				insertCount++
				mu.Unlock()
			}
		}(i)
	}
	close(start)
	wg.Wait()

	require.Equal(t, 1, insertCount, "only one concurrent writer must win insert-if-absent")
	stored, err := ls.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &execID})
	require.NoError(t, err)
	require.Len(t, stored, 1)

	// Trigger event VC with a different kind may coexist even if execution_id matches.
	ok, err := ls.StoreExecutionVCRecordIfAbsent(ctx, &types.ExecutionVC{
		VCID:        "vc-trigger-same-id",
		ExecutionID: execID,
		WorkflowID:  "wf-race",
		SessionID:   "sess-race",
		IssuerDID:   "did:key:issuer",
		CallerDID:   "did:key:issuer",
		VCDocument:  json.RawMessage(`{"trigger":true}`),
		Signature:   "sig",
		InputHash:   "in",
		OutputHash:  "",
		Status:      string(types.ExecutionStatusSucceeded),
		Kind:        types.ExecutionVCKindTriggerEvent,
	})
	require.NoError(t, err)
	require.True(t, ok)

	// ensureExecutionVCUniqueIndex is idempotent on already-indexed DBs.
	require.NoError(t, ls.ensureExecutionVCUniqueIndex(ctx))
}

func TestExecutionVC_UniqueIndex_PreservesLegacyDuplicatesAndAllowsTriggerEvents(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	// Simulate an upgraded database that does not yet have the execution-receipt
	// unique index and already contains legacy duplicate execution receipts plus
	// multiple trigger-event VCs sharing an event/execution_id.
	_, err := ls.db.ExecContext(ctx, `DROP INDEX IF EXISTS idx_execution_vcs_execution_id_kind`)
	require.NoError(t, err)
	_, err = ls.db.ExecContext(ctx, `DROP INDEX IF EXISTS idx_execution_vcs_execution_receipt_unique`)
	require.NoError(t, err)

	baseTime := time.Now().UTC().Add(-time.Hour).Truncate(time.Second)
	for i, vcID := range []string{"vc-legacy-1", "vc-legacy-2", "vc-legacy-3"} {
		_, err = ls.db.ExecContext(ctx, `
			INSERT INTO execution_vcs (
				vc_id, execution_id, workflow_id, session_id, issuer_did, target_did,
				caller_did, vc_document, signature, storage_uri, document_size_bytes,
				input_hash, output_hash, status, kind, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', 10, 'in', 'out', 'succeeded', 'execution', ?)`,
			vcID, "exec-legacy-dup", "wf-legacy", "sess-legacy", "did:key:issuer",
			"did:key:target-"+vcID, "did:key:caller", `{"vc":true}`, "sig",
			baseTime.Add(time.Duration(i)*time.Second),
		)
		require.NoError(t, err)
	}

	// Two trigger-event VCs for the same event_id (NULL target_did avoids SQLite's legacy
	// (execution_id, issuer_did, target_did) index while exercising our new unique index).
	for _, vcID := range []string{"vc-trig-1", "vc-trig-2"} {
		_, err = ls.db.ExecContext(ctx, `
			INSERT INTO execution_vcs (
				vc_id, execution_id, workflow_id, session_id, issuer_did, target_did,
				caller_did, vc_document, signature, storage_uri, document_size_bytes,
				input_hash, output_hash, status, kind, event_id, created_at
			) VALUES (?, ?, '', '', ?, NULL, ?, ?, 'sig', '', 10, 'in', '', 'succeeded', 'trigger_event', ?, ?)`,
			vcID, "evt-dup-1", "did:key:root", "did:key:root", `{"trigger":true}`, "evt-dup-1", baseTime,
		)
		require.NoError(t, err)
	}

	require.NoError(t, ls.ensureExecutionVCUniqueIndex(ctx))

	// H1: Legacy duplicates must NOT be deleted — all 3 signed rows remain readable.
	var execDupCount int
	require.NoError(t, ls.db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM execution_vcs WHERE execution_id = 'exec-legacy-dup' AND kind = 'execution'`,
	).Scan(&execDupCount))
	require.Equal(t, 3, execDupCount, "boot-time uniqueness setup must keep all legacy duplicate receipts")

	// Future inserts for the same execution_id must still be deduplicated by the partial unique index.
	inserted, err := ls.StoreExecutionVCRecordIfAbsent(ctx, &types.ExecutionVC{
		VCID:        "vc-legacy-4",
		ExecutionID: "exec-legacy-dup",
		WorkflowID:  "wf-legacy",
		SessionID:   "sess-legacy",
		IssuerDID:   "did:key:issuer",
		TargetDID:   "did:key:target-4",
		CallerDID:   "did:key:caller",
		VCDocument:  json.RawMessage(`{"vc":true}`),
		Signature:   "sig",
		InputHash:   "in",
		OutputHash:  "out",
		Status:      string(types.ExecutionStatusSucceeded),
		Kind:        types.ExecutionVCKindExecution,
	})
	require.NoError(t, err)
	require.False(t, inserted, "new receipt for an execution with legacy duplicates must conflict with the kept index entry")

	// L3: Trigger-event VCs must NOT be blocked by the execution-receipt unique index.
	_, err = ls.db.ExecContext(ctx, `
		INSERT INTO execution_vcs (
			vc_id, execution_id, workflow_id, session_id, issuer_did, target_did,
			caller_did, vc_document, signature, storage_uri, document_size_bytes,
			input_hash, output_hash, status, kind, event_id, created_at
		) VALUES ('vc-trig-3', 'evt-dup-1', '', '', 'did:key:root', NULL, 'did:key:root', '{"trigger":true}', 'sig', '', 10, 'in', '', 'succeeded', 'trigger_event', 'evt-dup-1', ?)`,
		baseTime.Add(time.Minute),
	)
	require.NoError(t, err, "trigger-event VCs sharing an event_id must not be rejected by the execution-receipt unique index")

	var trigCount int
	require.NoError(t, ls.db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM execution_vcs WHERE execution_id = 'evt-dup-1' AND kind = 'trigger_event'`,
	).Scan(&trigCount))
	require.Equal(t, 3, trigCount, "all trigger-event VCs must be preserved and new ones allowed")

	// Steady-state catalog check: index exists and re-running is a cheap no-op.
	var idxCount int
	require.NoError(t, ls.db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_execution_vcs_execution_receipt_unique'`,
	).Scan(&idxCount))
	require.Equal(t, 1, idxCount)
	require.NoError(t, ls.ensureExecutionVCUniqueIndex(ctx))
}

func TestExecutionVC_UniqueIndex_Postgres150k(t *testing.T) {
	adminURL := os.Getenv("AF_H1_POSTGRES_URL")
	if adminURL == "" {
		t.Skip("AF_H1_POSTGRES_URL not set, skipping 150k Postgres benchmark test")
	}

	ctx := context.Background()
	parsed, err := url.Parse(adminURL)
	require.NoError(t, err)

	dbName := fmt.Sprintf("af_h1_bench_%d", time.Now().UnixNano())
	adminDB, err := sql.Open("pgx", adminURL)
	require.NoError(t, err)

	_, err = adminDB.ExecContext(ctx, "CREATE DATABASE "+dbName)
	require.NoError(t, err)
	t.Cleanup(func() {
		defer adminDB.Close()
		_, dropErr := adminDB.ExecContext(context.Background(), "DROP DATABASE IF EXISTS "+dbName+" WITH (FORCE)")
		require.NoError(t, dropErr)
	})

	benchURL := *parsed
	benchURL.Path = "/" + dbName

	disabled := false
	ls := NewPostgresStorage(PostgresStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, StorageConfig{
		Mode:     "postgres",
		Postgres: PostgresStorageConfig{DSN: benchURL.String()},
		Vector:   VectorStoreConfig{Enabled: &disabled},
	}))
	t.Cleanup(func() {
		_ = ls.Close(context.Background())
	})

	// Simulate an upgraded database before the unique index existed.
	_, err = ls.db.ExecContext(ctx, `DROP INDEX IF EXISTS idx_execution_vcs_execution_receipt_unique`)
	require.NoError(t, err)
	_, err = ls.db.ExecContext(ctx, `DROP INDEX IF EXISTS idx_execution_vcs_execution_id_kind`)
	require.NoError(t, err)

	// Populate 150,000 rows:
	// - 148,500 distinct execution receipts
	// - 1,000 extra legacy duplicates (2 extra copies each for exec-1..exec-500)
	// - 500 trigger-event VCs (2 copies each for evt-1..evt-250)
	tInsert := time.Now()
	_, err = ls.db.ExecContext(ctx, `
		INSERT INTO execution_vcs (
			vc_id, execution_id, workflow_id, session_id, issuer_did, target_did,
			caller_did, vc_document, signature, storage_uri, document_size_bytes,
			input_hash, output_hash, status, kind, created_at, updated_at
		)
		SELECT
			'vc-uniq-' || g,
			'exec-' || g,
			'wf-' || (g % 1000),
			'sess-' || (g % 100),
			'did:key:issuer-' || (g % 50),
			'did:key:target-' || (g % 50),
			'did:key:caller-' || (g % 50),
			'{"@context":["https://www.w3.org/2018/credentials/v1"],"type":["VerifiableCredential"],"id":"urn:agentfield:vc:' || g || '","proof":{"type":"Ed25519Signature2020"}}',
			'sig-' || g,
			'',
			180,
			'in-' || g,
			'out-' || g,
			'succeeded',
			'execution',
			NOW() - ((150000 - g) * INTERVAL '1 second'),
			NOW()
		FROM generate_series(1, 148500) AS g`)
	require.NoError(t, err)

	_, err = ls.db.ExecContext(ctx, `
		INSERT INTO execution_vcs (
			vc_id, execution_id, workflow_id, session_id, issuer_did, target_did,
			caller_did, vc_document, signature, storage_uri, document_size_bytes,
			input_hash, output_hash, status, kind, created_at, updated_at
		)
		SELECT
			'vc-dup-' || copy_n || '-' || g,
			'exec-' || g,
			'wf-' || (g % 1000),
			'sess-' || (g % 100),
			'did:key:issuer-' || (g % 50),
			'did:key:target-dup-' || copy_n,
			'did:key:caller-' || (g % 50),
			'{"@context":["https://www.w3.org/2018/credentials/v1"],"type":["VerifiableCredential"],"id":"urn:agentfield:vc:dup-' || copy_n || '-' || g || '"}',
			'sig-dup-' || copy_n || '-' || g,
			'',
			160,
			'in-' || g,
			'out-' || g,
			'succeeded',
			'execution',
			NOW() + (copy_n * INTERVAL '1 second'),
			NOW()
		FROM generate_series(1, 500) AS g
		CROSS JOIN generate_series(1, 2) AS copy_n`)
	require.NoError(t, err)

	_, err = ls.db.ExecContext(ctx, `
		INSERT INTO execution_vcs (
			vc_id, execution_id, workflow_id, session_id, issuer_did, target_did,
			caller_did, vc_document, signature, storage_uri, document_size_bytes,
			input_hash, output_hash, status, kind, event_id, created_at, updated_at
		)
		SELECT
			'vc-trig-' || copy_n || '-' || g,
			'evt-' || g,
			'',
			'',
			'did:key:root',
			'',
			'did:key:root',
			'{"trigger":true}',
			'sig-trig-' || copy_n || '-' || g,
			'',
			16,
			'in-trig-' || g,
			'',
			'succeeded',
			'trigger_event',
			'evt-' || g,
			NOW(),
			NOW()
		FROM generate_series(1, 250) AS g
		CROSS JOIN generate_series(1, 2) AS copy_n`)
	require.NoError(t, err)

	_, err = ls.db.ExecContext(ctx, `ANALYZE execution_vcs`)
	require.NoError(t, err)
	t.Logf("seeded 150,000 rows in %s", time.Since(tInsert))

	// Cold boot (index missing): find duplicates with hashed GROUP BY, mark extras, create partial unique index.
	tCold := time.Now()
	require.NoError(t, ls.ensureExecutionVCUniqueIndex(ctx))
	coldDur := time.Since(tCold)
	t.Logf("cold ensureExecutionVCUniqueIndex (150,000 rows, 1,000 legacy duplicates, 500 trigger VCs): %s", coldDur)
	require.Less(t, coldDur, 10*time.Second, "cold boot uniqueness setup must be fast on 150k rows")

	// Verify ZERO rows were deleted and exactly 1,000 legacy duplicates were marked.
	var totalRows, markedRows int
	require.NoError(t, ls.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM execution_vcs`).Scan(&totalRows))
	require.Equal(t, 150000, totalRows, "zero rows may be deleted")
	require.NoError(t, ls.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM execution_vcs WHERE legacy_duplicate = TRUE`).Scan(&markedRows))
	require.Equal(t, 1000, markedRows, "exact extra legacy duplicate count must be excluded from unique index")

	// Steady-state boot (index already present): catalog check only.
	tWarm := time.Now()
	require.NoError(t, ls.ensureExecutionVCUniqueIndex(ctx))
	warmDur := time.Since(tWarm)
	t.Logf("steady-state ensureExecutionVCUniqueIndex (index present): %s", warmDur)
	require.Less(t, warmDur, 100*time.Millisecond, "steady-state catalog check must be sub-100ms")

	// New receipt for an existing execution_id conflicts cleanly without error.
	inserted, err := ls.StoreExecutionVCRecordIfAbsent(ctx, &types.ExecutionVC{
		VCID:        "vc-new-conflict",
		ExecutionID: "exec-1",
		WorkflowID:  "wf-1",
		SessionID:   "sess-1",
		IssuerDID:   "did:key:issuer-1",
		TargetDID:   "did:key:target-new",
		CallerDID:   "did:key:caller-1",
		VCDocument:  json.RawMessage(`{"vc":true}`),
		Signature:   "sig-new",
		InputHash:   "in",
		OutputHash:  "out",
		Status:      string(types.ExecutionStatusSucceeded),
		Kind:        types.ExecutionVCKindExecution,
	})
	require.NoError(t, err)
	require.False(t, inserted, "duplicate execution receipt must conflict against kept earliest row")

	// Another trigger-event VC for an existing event_id is allowed (L3).
	require.NoError(t, ls.StoreExecutionVCRecord(ctx, &types.ExecutionVC{
		VCID:        "vc-trig-3-1",
		ExecutionID: "evt-1",
		IssuerDID:   "did:key:root",
		CallerDID:   "did:key:root",
		VCDocument:  json.RawMessage(`{"trigger":true}`),
		Signature:   "sig-trig-3",
		InputHash:   "in-trig",
		Status:      string(types.ExecutionStatusSucceeded),
		Kind:        types.ExecutionVCKindTriggerEvent,
	}))

	// Verify receipt sweep index and query work cleanly on Postgres.
	var sweepIdxCount int
	require.NoError(t, ls.db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM pg_indexes WHERE indexname = 'idx_executions_receipt_sweep'`,
	).Scan(&sweepIdxCount))
	require.Equal(t, 1, sweepIdxCount)

	now := time.Now().UTC()
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-pg-sweep-missing",
		RunID:       "wf-pg-sweep",
		AgentNodeID: "node-pg",
		ReasonerID:  "work",
		NodeID:      "node-pg",
		Status:      types.ExecutionStatusSucceeded,
		StartedAt:   now.Add(-time.Minute),
		CompletedAt: &now,
	}))
	missing, err := ls.ListTerminalExecutionsWithoutReceipts(ctx, now.Add(-7*24*time.Hour), 10)
	require.NoError(t, err)
	require.Contains(t, missing, "exec-pg-sweep-missing")
}

func TestExecutionReceipt_StorageSweepQuery_IndexedAndWindowed(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	now := time.Now().UTC()
	old := now.Add(-10 * 24 * time.Hour)
	recent := now.Add(-2 * time.Hour)

	// 1. Recent terminal execution without a receipt -> MUST be returned.
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-sweep-missing",
		RunID:       "wf-sweep",
		AgentNodeID: "node-1",
		ReasonerID:  "work",
		NodeID:      "node-1",
		Status:      types.ExecutionStatusSucceeded,
		StartedAt:   recent.Add(-time.Minute),
		CompletedAt: &recent,
	}))

	// 2. Recent terminal execution WITH an execution receipt -> excluded.
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-sweep-has-vc",
		RunID:       "wf-sweep",
		AgentNodeID: "node-1",
		ReasonerID:  "work",
		NodeID:      "node-1",
		Status:      types.ExecutionStatusFailed,
		StartedAt:   recent.Add(-time.Minute),
		CompletedAt: &recent,
	}))
	_, err := ls.StoreExecutionVCRecordIfAbsent(ctx, &types.ExecutionVC{
		VCID:        "vc-sweep-existing",
		ExecutionID: "exec-sweep-has-vc",
		WorkflowID:  "wf-sweep",
		SessionID:   "",
		IssuerDID:   "did:key:issuer",
		TargetDID:   "did:key:target",
		CallerDID:   "",
		VCDocument:  json.RawMessage(`{"vc":true}`),
		Signature:   "sig",
		InputHash:   "in",
		OutputHash:  "out",
		Status:      string(types.ExecutionStatusFailed),
		Kind:        types.ExecutionVCKindExecution,
	})
	require.NoError(t, err)

	// 3. Recent non-terminal execution -> excluded.
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-sweep-running",
		RunID:       "wf-sweep",
		AgentNodeID: "node-1",
		ReasonerID:  "work",
		NodeID:      "node-1",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   recent,
	}))

	// 4. Old terminal execution outside the 7-day lookback window -> excluded.
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-sweep-too-old",
		RunID:       "wf-sweep",
		AgentNodeID: "node-1",
		ReasonerID:  "work",
		NodeID:      "node-1",
		Status:      types.ExecutionStatusTimeout,
		StartedAt:   old.Add(-time.Minute),
		CompletedAt: &old,
	}))

	// 5. Recent terminal execution that has only a trigger_event VC (different kind) -> MUST be returned.
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-sweep-only-trigger-vc",
		RunID:       "wf-sweep",
		AgentNodeID: "node-1",
		ReasonerID:  "work",
		NodeID:      "node-1",
		Status:      types.ExecutionStatusCancelled,
		StartedAt:   recent.Add(-30 * time.Second),
		CompletedAt: &recent,
	}))
	require.NoError(t, ls.StoreExecutionVCRecord(ctx, &types.ExecutionVC{
		VCID:        "vc-sweep-trigger-only",
		ExecutionID: "exec-sweep-only-trigger-vc",
		IssuerDID:   "did:key:root",
		CallerDID:   "did:key:root",
		VCDocument:  json.RawMessage(`{"trigger":true}`),
		Signature:   "sig",
		InputHash:   "in",
		Status:      string(types.ExecutionStatusSucceeded),
		Kind:        types.ExecutionVCKindTriggerEvent,
	}))

	since := now.Add(-7 * 24 * time.Hour)
	ids, err := ls.ListTerminalExecutionsWithoutReceipts(ctx, since, 50)
	require.NoError(t, err)
	require.ElementsMatch(t, []string{"exec-sweep-missing", "exec-sweep-only-trigger-vc"}, ids)

	// Verify SQLite uses the partial expression index idx_executions_receipt_sweep.
	rows, err := ls.db.QueryContext(ctx, `
		EXPLAIN QUERY PLAN
		SELECT e.execution_id
		FROM executions e
		WHERE e.status IN ('succeeded', 'failed', 'cancelled', 'timeout')
		  AND COALESCE(e.completed_at, e.updated_at) >= ?
		  AND NOT EXISTS (
		      SELECT 1 FROM execution_vcs v
		      WHERE v.execution_id = e.execution_id AND v.kind = 'execution'
		  )
		ORDER BY COALESCE(e.completed_at, e.updated_at) DESC
		LIMIT 50`, since.UTC())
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

func TestExecutionReceipt_FailHeldExecutions_FiresTerminalHook(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	var (
		mu       sync.Mutex
		notified []string
	)
	unreg := ls.RegisterExecutionTerminalHook(func(execID string) {
		mu.Lock()
		defer mu.Unlock()
		notified = append(notified, execID)
	})
	defer unreg()

	now := time.Now().UTC()
	heldReason := types.ExecutionReasonNodeOffline

	// 1. Execution released from hold (stays running) -> must NOT fire terminal hook.
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  "exec-held-release",
		RunID:        "wf-held-release",
		AgentNodeID:  "node-held",
		ReasonerID:   "work",
		NodeID:       "node-held",
		Status:       types.ExecutionStatusRunning,
		StatusReason: &heldReason,
		StartedAt:    now,
	}))
	released, err := ls.ReleaseHeldExecutions(ctx, "node-held", []string{"exec-held-release"})
	require.NoError(t, err)
	require.Equal(t, 1, released)

	// 2. Execution failed by FailHeldExecutions -> MUST fire terminal hook after commit.
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  "exec-held-fail",
		RunID:        "wf-held-fail",
		AgentNodeID:  "node-held",
		ReasonerID:   "work",
		NodeID:       "node-held",
		Status:       types.ExecutionStatusRunning,
		StatusReason: &heldReason,
		StartedAt:    now,
	}))
	failed, err := ls.FailHeldExecutions(ctx, []string{"exec-held-fail"}, types.ExecutionReasonNodeLostExecution, "node returned without execution")
	require.NoError(t, err)
	require.Equal(t, 1, failed)

	// 3. Re-failing an already failed execution moves 0 rows -> must NOT re-fire hook.
	failedAgain, err := ls.FailHeldExecutions(ctx, []string{"exec-held-fail"}, types.ExecutionReasonNodeLostExecution, "duplicate")
	require.NoError(t, err)
	require.Equal(t, 0, failedAgain)

	mu.Lock()
	got := append([]string(nil), notified...)
	mu.Unlock()
	require.Equal(t, []string{"exec-held-fail"}, got, "FailHeldExecutions must fire terminal hook for every transitioned execution")
}

func TestExecutionCallerDIDMigrationFile(t *testing.T) {
	raw, err := os.ReadFile("../../migrations/041_execution_caller_did.sql")
	require.NoError(t, err, "numbered SQL migration 041_execution_caller_did.sql must exist")
	sqlText := string(raw)
	require.Contains(t, sqlText, "ALTER TABLE executions ADD COLUMN IF NOT EXISTS caller_did TEXT NOT NULL DEFAULT ''")
	require.Contains(t, sqlText, "ALTER TABLE executions DROP COLUMN IF EXISTS caller_did")
}

func TestExecutionReceipt_PostgresModeHelpersAndEdgePaths(t *testing.T) {
	ctx := context.Background()

	// 1. Postgres steady-state catalog check returns immediately when index exists.
	t.Run("postgres unique index exists fast path", func(t *testing.T) {
		state := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"exists"}, rows: [][]driver.Value{{true}}},
			},
		}
		ls := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, state), "postgres"), mode: "postgres"}
		require.NoError(t, ls.ensureExecutionVCUniqueIndex(ctx))
		state.assertConsumed(t)
	})

	// 2. Postgres cold path: index missing, no duplicates -> takes the advisory
	// lock in a transaction, re-checks the catalog, drops legacy/invalid indexes
	// and creates the unique index.
	t.Run("postgres unique index cold build and error branches", func(t *testing.T) {
		state := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"exists"}, rows: [][]driver.Value{{false}}},
				{columns: []string{"exists"}, rows: [][]driver.Value{{false}}},
				{columns: []string{"execution_id"}, rows: nil},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)}, // pg_advisory_xact_lock
				{result: driver.RowsAffected(0)},
				{result: driver.RowsAffected(0)},
				{result: driver.RowsAffected(0)},
			},
		}
		ls := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, state), "postgres"), mode: "postgres"}
		require.NoError(t, ls.ensureExecutionVCUniqueIndex(ctx))
		state.assertConsumed(t)

		// Catalog check error
		errState := &scriptedSQLState{
			queries: []scriptedQueryResponse{{err: errors.New("catalog fail")}},
		}
		errLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, errState), "postgres"), mode: "postgres"}
		require.Error(t, errLS.ensureExecutionVCUniqueIndex(ctx))

		// Duplicate query error
		dupErrState := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"exists"}, rows: [][]driver.Value{{false}}},
				{err: errors.New("group by fail")},
			},
		}
		dupErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, dupErrState), "postgres"), mode: "postgres"}
		require.Error(t, dupErrLS.ensureExecutionVCUniqueIndex(ctx))

		// Drop/create index errors
		dropErrState := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"exists"}, rows: [][]driver.Value{{false}}},
				{columns: []string{"exists"}, rows: [][]driver.Value{{false}}},
				{columns: []string{"execution_id"}, rows: nil},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)}, // pg_advisory_xact_lock
				{err: errors.New("drop legacy fail")},
			},
		}
		dropErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, dropErrState), "postgres"), mode: "postgres"}
		require.Error(t, dropErrLS.ensureExecutionVCUniqueIndex(ctx))

		dropInvalidErrState := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"exists"}, rows: [][]driver.Value{{false}}},
				{columns: []string{"exists"}, rows: [][]driver.Value{{false}}},
				{columns: []string{"execution_id"}, rows: nil},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)}, // pg_advisory_xact_lock
				{result: driver.RowsAffected(0)},
				{err: errors.New("drop invalid fail")},
			},
		}
		dropInvalidErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, dropInvalidErrState), "postgres"), mode: "postgres"}
		require.Error(t, dropInvalidErrLS.ensureExecutionVCUniqueIndex(ctx))

		createErrState := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"exists"}, rows: [][]driver.Value{{false}}},
				{columns: []string{"exists"}, rows: [][]driver.Value{{false}}},
				{columns: []string{"execution_id"}, rows: nil},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)}, // pg_advisory_xact_lock
				{result: driver.RowsAffected(0)},
				{result: driver.RowsAffected(0)},
				{err: errors.New("create index fail")},
			},
		}
		createErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, createErrState), "postgres"), mode: "postgres"}
		require.Error(t, createErrLS.ensureExecutionVCUniqueIndex(ctx))
	})

	// 3. ensureReceiptSweepIndex in postgres mode (valid, invalid, and exec error).
	t.Run("postgres receipt sweep index branches", func(t *testing.T) {
		state := &scriptedSQLState{
			execs: []scriptedExecResponse{{result: driver.RowsAffected(0)}},
			queries: []scriptedQueryResponse{
				{columns: []string{"exists"}, rows: [][]driver.Value{{true}}},
			},
		}
		ls := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, state), "postgres"), mode: "postgres"}
		ls.ensureReceiptSweepIndex(ctx)
		state.assertConsumed(t)

		errState := &scriptedSQLState{
			execs: []scriptedExecResponse{{err: errors.New("concurrent build error")}},
		}
		errLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, errState), "postgres"), mode: "postgres"}
		errLS.ensureReceiptSweepIndex(ctx)
	})

	// 4. markLegacyDuplicateExecutionReceipts edge/error branches.
	t.Run("mark legacy duplicate edge and error branches", func(t *testing.T) {
		// Only 1 row per execID -> nothing to mark.
		singleState := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"vc_id", "execution_id"}, rows: [][]driver.Value{{"vc-1", "exec-1"}}},
			},
		}
		ls := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, singleState), "postgres"), mode: "postgres"}
		marked, err := ls.markLegacyDuplicateExecutionReceipts(ctx, ls.db, []string{"exec-1"})
		require.NoError(t, err)
		require.Equal(t, 0, marked)

		// Query error
		qErrState := &scriptedSQLState{
			queries: []scriptedQueryResponse{{err: errors.New("load fail")}},
		}
		qErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, qErrState), "postgres"), mode: "postgres"}
		_, err = qErrLS.markLegacyDuplicateExecutionReceipts(ctx, qErrLS.db, []string{"exec-1"})
		require.Error(t, err)

		// BeginTx error
		beginErrState := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"vc_id", "execution_id"}, rows: [][]driver.Value{{"vc-1", "exec-1"}, {"vc-2", "exec-1"}}},
			},
			begin: []error{errors.New("begin fail")},
		}
		beginErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, beginErrState), "postgres"), mode: "postgres"}
		_, err = beginErrLS.markLegacyDuplicateExecutionReceipts(ctx, beginErrLS.db, []string{"exec-1"})
		require.Error(t, err)

		// Update Exec error
		updErrState := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"vc_id", "execution_id"}, rows: [][]driver.Value{{"vc-1", "exec-1"}, {"vc-2", "exec-1"}}},
			},
			execs: []scriptedExecResponse{{err: errors.New("update fail")}},
		}
		updErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, updErrState), "postgres"), mode: "postgres"}
		_, err = updErrLS.markLegacyDuplicateExecutionReceipts(ctx, updErrLS.db, []string{"exec-1"})
		require.Error(t, err)

		// Commit error
		commitErrState := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"vc_id", "execution_id"}, rows: [][]driver.Value{{"vc-1", "exec-1"}, {"vc-2", "exec-1"}}},
			},
			execs:  []scriptedExecResponse{{result: driver.RowsAffected(1)}},
			commit: []error{errors.New("commit fail")},
		}
		commitErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, commitErrState), "postgres"), mode: "postgres"}
		_, err = commitErrLS.markLegacyDuplicateExecutionReceipts(ctx, commitErrLS.db, []string{"exec-1"})
		require.Error(t, err)
	})

	// 5. ListTerminalExecutionsWithoutReceipts cancelled ctx, default limit, query error.
	t.Run("sweep list edge and error branches", func(t *testing.T) {
		cancelled, cancel := context.WithCancel(ctx)
		cancel()
		ls, _ := setupLocalStorage(t)
		_, err := ls.ListTerminalExecutionsWithoutReceipts(cancelled, time.Now().UTC(), 0)
		require.Error(t, err)

		ids, err := ls.ListTerminalExecutionsWithoutReceipts(ctx, time.Now().UTC().Add(-time.Hour), 0)
		require.NoError(t, err)
		require.Empty(t, ids)

		qErrState := &scriptedSQLState{
			queries: []scriptedQueryResponse{{err: errors.New("sweep query fail")}},
		}
		qErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, qErrState), "postgres"), mode: "postgres"}
		_, err = qErrLS.ListTerminalExecutionsWithoutReceipts(ctx, time.Now().UTC(), 10)
		require.Error(t, err)
	})

	// 6. StoreExecutionVCRecordIfAbsent exec error and RowsAffected error.
	t.Run("store if absent error paths", func(t *testing.T) {
		vc := &types.ExecutionVC{VCID: "vc-err", ExecutionID: "exec-err", VCDocument: json.RawMessage(`{}`)}
		execErrState := &scriptedSQLState{
			execs: []scriptedExecResponse{{err: errors.New("insert fail")}},
		}
		execErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, execErrState), "local"), mode: "local"}
		_, err := execErrLS.StoreExecutionVCRecordIfAbsent(ctx, vc)
		require.Error(t, err)

		raErrState := &scriptedSQLState{
			execs: []scriptedExecResponse{{result: rowsAffectedWithErr{err: errors.New("rows affected fail")}}},
		}
		raErrLS := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, raErrState), "local"), mode: "local"}
		_, err = raErrLS.StoreExecutionVCRecordIfAbsent(ctx, vc)
		require.Error(t, err)
	})

	// 7. Nil LocalStorage hook guard helpers.
	var nilLS *LocalStorage
	require.False(t, nilLS.hasExecutionTerminalHooks())
	nilLS.notifyExecutionTerminal("x")
}
