package storage

import (
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// withLocalZone runs the test with time.Local set to a zone west of UTC, the
// case where a timestamp written in the host's zone sorts before a UTC bound
// of an earlier instant.
func withLocalZone(t *testing.T) {
	t.Helper()
	previous := time.Local
	time.Local = time.FixedZone("UTC-5", -5*60*60)
	t.Cleanup(func() { time.Local = previous })
}

func storedExecutionVCCreatedAt(t *testing.T, ls *LocalStorage, vcID string) string {
	t.Helper()
	var raw string
	require.NoError(t, ls.db.QueryRow(`SELECT CAST(created_at AS TEXT) FROM execution_vcs WHERE vc_id = ?`, vcID).Scan(&raw))
	return raw
}

func TestStoreExecutionVCWritesCreatedAtInUTC(t *testing.T) {
	withLocalZone(t)
	ls, ctx := setupLocalStorage(t)

	require.NoError(t, ls.StoreExecutionVC(ctx, "vc-scalar", "exec-1", "wf-1", "sess-1",
		"did:issuer", "did:target", "did:caller", "in", "out", "succeeded",
		[]byte(`{}`), "sig", "", 2))
	require.NoError(t, ls.StoreExecutionVCRecord(ctx, &types.ExecutionVC{
		VCID: "vc-record", ExecutionID: "exec-2", WorkflowID: "wf-1", SessionID: "sess-1",
		IssuerDID: "did:issuer", TargetDID: "did:target", CallerDID: "did:caller",
		VCDocument: []byte(`{}`), Signature: "sig", Status: "succeeded",
		CreatedAt: time.Now(), // in the host's zone, as callers pass it
	}))

	for _, id := range []string{"vc-scalar", "vc-record"} {
		require.True(t, strings.HasSuffix(storedExecutionVCCreatedAt(t, ls, id), "+00:00"),
			"%s created_at stored as %q", id, storedExecutionVCCreatedAt(t, ls, id))
	}

	// A created_after bound a minute in the past must include both VCs.
	after := time.Now().Add(-time.Minute)
	vcs, err := ls.ListExecutionVCs(ctx, types.VCFilters{CreatedAfter: &after})
	require.NoError(t, err)
	require.Len(t, vcs, 2)

	count, err := ls.CountExecutionVCs(ctx, types.VCFilters{CreatedAfter: &after})
	require.NoError(t, err)
	require.Equal(t, 2, count)
}

func TestNormalizeExecutionVCTimestampsRewritesHostZoneRows(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	// Rows an older build wrote in the host's zone: the later instant is
	// spelled with the earlier wall clock, so it sorts first as text.
	older := time.Date(2026, 1, 2, 14, 0, 0, 0, time.UTC)
	newer := time.Date(2026, 1, 2, 10, 30, 0, 0, time.FixedZone("UTC-5", -5*60*60)) // 15:30 UTC
	for id, at := range map[string]time.Time{"vc-older": older, "vc-newer": newer} {
		_, err := ls.db.Exec(`INSERT INTO execution_vcs (vc_id, execution_id, workflow_id, session_id,
			issuer_did, target_did, caller_did, vc_document, signature, input_hash, output_hash, status, created_at)
			VALUES (?, ?, 'wf', 'sess', 'i', 't', 'c', '{}', 'sig', 'in', 'out', 'succeeded', ?)`, id, "exec-"+id, at)
		require.NoError(t, err)
	}
	_, err := ls.db.Exec(`DELETE FROM schema_migrations WHERE version = ?`, executionVCUTCMigration)
	require.NoError(t, err)

	require.NoError(t, ls.normalizeExecutionVCTimestamps(ctx))

	require.True(t, strings.HasSuffix(storedExecutionVCCreatedAt(t, ls, "vc-newer"), "+00:00"))
	vcs, err := ls.ListExecutionVCs(ctx, types.VCFilters{})
	require.NoError(t, err)
	require.Len(t, vcs, 2)
	require.Equal(t, "vc-newer", vcs[0].VCID, "newest VC must sort first")
	require.True(t, vcs[0].CreatedAt.Equal(newer), "rewrite must keep the instant, got %s", vcs[0].CreatedAt)

	// The rewrite runs once.
	var applied int
	require.NoError(t, ls.db.QueryRow(`SELECT COUNT(*) FROM schema_migrations WHERE version = ?`, executionVCUTCMigration).Scan(&applied))
	require.Equal(t, 1, applied)
	require.NoError(t, ls.normalizeExecutionVCTimestamps(ctx))
}

// The cases below fix what the one-time rewrite does when the database will
// not cooperate: it reports the failure instead of starting with timestamps it
// could not fix, and it never marks itself done after a failure.

func insertHostZoneExecutionVC(t *testing.T, ls *LocalStorage, vcID string, createdAt interface{}) {
	t.Helper()
	_, err := ls.db.Exec(`INSERT INTO execution_vcs (vc_id, execution_id, workflow_id, session_id,
		issuer_did, target_did, caller_did, vc_document, signature, input_hash, output_hash, status, created_at)
		VALUES (?, ?, 'wf', 'sess', 'i', 't', 'c', '{}', 'sig', 'in', 'out', 'succeeded', ?)`, vcID, "exec-"+vcID, createdAt)
	require.NoError(t, err)
}

func forgetExecutionVCUTCMigration(t *testing.T, ls *LocalStorage) {
	t.Helper()
	_, err := ls.db.Exec(`DELETE FROM schema_migrations WHERE version = ?`, executionVCUTCMigration)
	require.NoError(t, err)
}

func executionVCUTCMigrationRecorded(t *testing.T, ls *LocalStorage) bool {
	t.Helper()
	var n int
	require.NoError(t, ls.db.QueryRow(`SELECT COUNT(*) FROM schema_migrations WHERE version = ?`, executionVCUTCMigration).Scan(&n))
	return n > 0
}

func TestStoreExecutionVCRecordWithoutCreatedAtStoresNowInUTC(t *testing.T) {
	withLocalZone(t)
	ls, ctx := setupLocalStorage(t)

	before := time.Now().Add(-time.Second)
	require.NoError(t, ls.StoreExecutionVCRecord(ctx, &types.ExecutionVC{
		VCID: "vc-now", ExecutionID: "exec-now", WorkflowID: "wf-1", SessionID: "sess-1",
		IssuerDID: "did:issuer", TargetDID: "did:target", CallerDID: "did:caller",
		VCDocument: []byte(`{}`), Signature: "sig", Status: "succeeded",
	}))

	require.True(t, strings.HasSuffix(storedExecutionVCCreatedAt(t, ls, "vc-now"), "+00:00"))
	vcs, err := ls.ListExecutionVCs(ctx, types.VCFilters{CreatedAfter: &before})
	require.NoError(t, err)
	require.Len(t, vcs, 1, "a VC stored without a time is created now, whatever the host's zone")
}

func TestNormalizeExecutionVCTimestampsReportsAnUnreadableMigrationTable(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	_, err := ls.db.Exec(`DROP TABLE schema_migrations`)
	require.NoError(t, err)

	err = ls.normalizeExecutionVCTimestamps(ctx)
	require.ErrorContains(t, err, "check "+executionVCUTCMigration)
}

func TestNormalizeExecutionVCTimestampsReportsAnUnreadableVCTable(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	forgetExecutionVCUTCMigration(t, ls)
	_, err := ls.db.Exec(`DROP TABLE execution_vcs`)
	require.NoError(t, err)

	err = ls.normalizeExecutionVCTimestamps(ctx)
	require.ErrorContains(t, err, "execution_vcs.created_at")
	require.False(t, executionVCUTCMigrationRecorded(t, ls), "a failed rewrite must not be marked done")
}

func TestNormalizeExecutionVCTimestampsReportsAFailedRewrite(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	insertHostZoneExecutionVC(t, ls, "vc-west", time.Date(2026, 1, 2, 10, 30, 0, 0, time.FixedZone("UTC-5", -5*60*60)))
	forgetExecutionVCUTCMigration(t, ls)
	_, err := ls.db.Exec(`CREATE TRIGGER refuse_vc_update BEFORE UPDATE ON execution_vcs
		BEGIN SELECT RAISE(ABORT, 'updates refused'); END`)
	require.NoError(t, err)

	err = ls.normalizeExecutionVCTimestamps(ctx)
	require.ErrorContains(t, err, "rewrite execution_vcs.created_at")
	require.False(t, executionVCUTCMigrationRecorded(t, ls), "a failed rewrite must not be marked done")
	require.False(t, strings.HasSuffix(storedExecutionVCCreatedAt(t, ls, "vc-west"), "+00:00"),
		"the row the rewrite could not update keeps its value")
}

func TestNormalizeExecutionVCTimestampsReportsAFailureToRecordItself(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	forgetExecutionVCUTCMigration(t, ls)
	_, err := ls.db.Exec(`CREATE TRIGGER refuse_migration_record BEFORE INSERT ON schema_migrations
		WHEN NEW.version = 'execution_vcs_utc_created_at'
		BEGIN SELECT RAISE(ABORT, 'inserts refused'); END`)
	require.NoError(t, err)

	err = ls.normalizeExecutionVCTimestamps(ctx)
	require.ErrorContains(t, err, "record "+executionVCUTCMigration)
}

func TestNormalizeExecutionVCTimestampsLeavesAnUnreadableValueAlone(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	// Only a value no time can be read from: nothing to rewrite, and the
	// rewrite still finishes and records itself.
	insertHostZoneExecutionVC(t, ls, "vc-garbage", "not a time")
	forgetExecutionVCUTCMigration(t, ls)
	require.NoError(t, ls.normalizeExecutionVCTimestamps(ctx))
	require.Equal(t, "not a time", storedExecutionVCCreatedAt(t, ls, "vc-garbage"))
	require.True(t, executionVCUTCMigrationRecorded(t, ls))

	// Next to a row that can be fixed, the value is still left as it is.
	insertHostZoneExecutionVC(t, ls, "vc-west", time.Date(2026, 1, 2, 10, 30, 0, 0, time.FixedZone("UTC-5", -5*60*60)))
	forgetExecutionVCUTCMigration(t, ls)
	require.NoError(t, ls.normalizeExecutionVCTimestamps(ctx))
	require.Equal(t, "not a time", storedExecutionVCCreatedAt(t, ls, "vc-garbage"))
	require.True(t, strings.HasSuffix(storedExecutionVCCreatedAt(t, ls, "vc-west"), "+00:00"))
}

// A failure to build the activity index never fails startup: the runs list
// returns the same page without it, only slower. A database that refuses the
// PostgreSQL statement stands in for one that refuses to build the index.
func TestEnsureRunActivityIndexNeverFailsStartup(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	ls.mode = "postgres"

	require.NotPanics(t, func() { ls.ensureRunActivityIndex(ctx) })

	var indexes int
	require.NoError(t, ls.db.QueryRow(
		`SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_executions_run_activity'`).Scan(&indexes))
	require.Equal(t, 1, indexes, "the index that already exists stays")
}
