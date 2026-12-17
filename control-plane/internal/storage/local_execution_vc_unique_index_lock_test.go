package storage

import (
	"context"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// dropExecutionVCUniqueIndexesForTest simulates an upgraded database that does
// not yet have the execution-receipt unique index.
func dropExecutionVCUniqueIndexesForTest(t *testing.T, db *sqlDatabase) {
	t.Helper()
	_, err := db.ExecContext(context.Background(), `DROP INDEX IF EXISTS idx_execution_vcs_execution_id_kind`)
	require.NoError(t, err)
	_, err = db.ExecContext(context.Background(), `DROP INDEX IF EXISTS `+executionVCReceiptUniqueIndexName)
	require.NoError(t, err)
}

// seedExecutionVCDuplicateForTest inserts two legacy execution receipts sharing
// one execution_id so the cold path has duplicates to mark.
func seedExecutionVCDuplicateForTest(t *testing.T, db *sqlDatabase, execID string) {
	t.Helper()
	for i, suffix := range []string{"a", "b"} {
		_, err := db.ExecContext(context.Background(), `
			INSERT INTO execution_vcs (
				vc_id, execution_id, workflow_id, session_id, issuer_did, target_did,
				caller_did, vc_document, signature, storage_uri, document_size_bytes,
				input_hash, output_hash, status, kind, created_at
			) VALUES (?, ?, 'wf-lock', 'sess-lock', 'did:key:issuer', 'did:key:target',
				'did:key:caller', '{"vc":true}', 'sig', '', 10, 'in', 'out', 'succeeded', 'execution', ?)`,
			fmt.Sprintf("vc-%s-%s", execID, suffix), execID, time.Now().UTC().Add(time.Duration(i)*time.Second))
		require.NoError(t, err)
	}
}

func countExecutionVCUniqueIndexForTest(t *testing.T, db *sqlDatabase, mode string) int {
	t.Helper()
	ctx := context.Background()
	if mode == "postgres" {
		var count int
		require.NoError(t, db.QueryRowContext(ctx, `
			SELECT COUNT(*) FROM pg_class c
			JOIN pg_index i ON i.indexrelid = c.oid
			WHERE c.relname = ? AND i.indrelid = 'execution_vcs'::regclass`, executionVCReceiptUniqueIndexName).Scan(&count))
		return count
	}
	var count int
	require.NoError(t, db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = ?`,
		executionVCReceiptUniqueIndexName).Scan(&count))
	return count
}

// runEnsureExecutionVCUniqueIndexConcurrently starts two callers of the cold
// setup at the same moment on a database without the index and waits for both.
func runEnsureExecutionVCUniqueIndexConcurrently(t *testing.T, ls *LocalStorage) {
	t.Helper()
	start := make(chan struct{})
	errs := make(chan error, 2)
	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			errs <- ls.ensureExecutionVCUniqueIndex(context.Background())
		}()
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
}

func TestEnsureExecutionVCUniqueIndexConcurrentSQLite(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	dropExecutionVCUniqueIndexesForTest(t, ls.db)
	seedExecutionVCDuplicateForTest(t, ls.db, "exec-lock-sqlite")

	runEnsureExecutionVCUniqueIndexConcurrently(t, ls)

	require.Equal(t, 1, countExecutionVCUniqueIndexForTest(t, ls.db, "sqlite"))
	var marked int
	require.NoError(t, ls.db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM execution_vcs WHERE execution_id = ? AND legacy_duplicate = TRUE`, "exec-lock-sqlite").Scan(&marked))
	require.Equal(t, 1, marked)
}

// TestEnsureExecutionVCUniqueIndexConcurrentPostgres seeds the review probe's
// shape (100,000 receipts, 50,000 execution_ids with two receipts each) so the
// two callers genuinely overlap in the marking batch and the index build.
func TestEnsureExecutionVCUniqueIndexConcurrentPostgres(t *testing.T) {
	postgresURL := os.Getenv("POSTGRES_TEST_URL")
	if postgresURL == "" {
		t.Skip("POSTGRES_TEST_URL not set, skipping postgres tests")
	}

	ctx := context.Background()
	disabled := false
	cfg := StorageConfig{
		Mode: "postgres",
		Postgres: PostgresStorageConfig{
			DSN:          postgresURL,
			MaxOpenConns: 10,
			MaxIdleConns: 5,
		},
		Vector: VectorStoreConfig{Enabled: &disabled},
	}

	ls := NewPostgresStorage(PostgresStorageConfig{})
	err := ls.Initialize(ctx, cfg)
	if err != nil {
		msg := err.Error()
		if strings.Contains(msg, "connection refused") ||
			strings.Contains(msg, "does not exist") ||
			strings.Contains(msg, "is not available") ||
			strings.Contains(msg, "could not open extension control file") {
			t.Skipf("PostgreSQL test environment unavailable (%v), skipping test", err)
		}
		require.NoError(t, err)
	}
	// Cleanups run last-in-first-out, so the store is closed after the rows
	// this test seeded have been removed from the shared throwaway database.
	clearExecutionVCLockRowsForTest := func() {
		_, _ = ls.db.ExecContext(context.Background(),
			`DELETE FROM execution_vcs WHERE execution_id LIKE 'exec-lock-%' OR vc_id LIKE 'vc-lock-%'`)
	}
	// Cleanups run last-in-first-out, so the store is closed after the rows
	// this test seeded have been removed from the shared throwaway database.
	t.Cleanup(func() { _ = ls.Close(ctx) })
	t.Cleanup(clearExecutionVCLockRowsForTest)
	// Earlier runs (or a killed run) may have left rows behind; start clean.
	clearExecutionVCLockRowsForTest()

	dropExecutionVCUniqueIndexesForTest(t, ls.db)
	_, err = ls.db.ExecContext(ctx, `
		INSERT INTO execution_vcs (
			vc_id, execution_id, workflow_id, session_id, issuer_did, target_did,
			caller_did, vc_document, signature, storage_uri, document_size_bytes,
			input_hash, output_hash, status, kind, created_at
		)
		SELECT
			'vc-lock-' || g,
			'exec-lock-' || (g % 50000),
			'wf-lock', 'sess-lock', 'did:key:issuer', 'did:key:target',
			'did:key:caller', '{"vc":true}', 'sig', '', 10, 'in', 'out', 'succeeded', 'execution',
			now() - (g || ' seconds')::interval
		FROM generate_series(1, 100000) AS g`)
	require.NoError(t, err)

	runEnsureExecutionVCUniqueIndexConcurrently(t, ls)

	require.Equal(t, 1, countExecutionVCUniqueIndexForTest(t, ls.db, "postgres"))
	var marked int
	require.NoError(t, ls.db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM execution_vcs WHERE execution_id LIKE 'exec-lock-%' AND legacy_duplicate = TRUE`).Scan(&marked))
	require.Equal(t, 50000, marked, "exactly the later copy of each duplicated execution_id is marked")
}
