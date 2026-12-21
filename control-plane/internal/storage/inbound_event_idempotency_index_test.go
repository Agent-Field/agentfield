package storage

import (
	"database/sql"
	"database/sql/driver"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestInboundEventIdempotencyPartialUniqueIndex(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	trig := testTrigger("idem-trig-1", "github", "node-a", "handle")
	require.NoError(t, ls.CreateTrigger(ctx, trig))

	exists, valid, err := ls.inboundEventIdempotencyIndexStatus(ctx, ls.db)
	require.NoError(t, err)
	require.True(t, exists, "idx_inbound_events_idempotency must exist after schema creation")
	require.True(t, valid, "idx_inbound_events_idempotency must be a partial unique index")

	now := time.Now().UTC()
	payload := json.RawMessage(`{"ok":true}`)

	// First insert succeeds.
	require.NoError(t, ls.InsertInboundEvent(ctx, &types.InboundEvent{
		ID:                "ev-1",
		TriggerID:         trig.ID,
		SourceName:        "github",
		EventType:         "push",
		RawPayload:        payload,
		NormalizedPayload: payload,
		IdempotencyKey:    "del-1",
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        now,
	}))

	// Duplicate (source_name, idempotency_key) with non-empty key must fail.
	err = ls.InsertInboundEvent(ctx, &types.InboundEvent{
		ID:                "ev-2",
		TriggerID:         trig.ID,
		SourceName:        "github",
		EventType:         "push",
		RawPayload:        payload,
		NormalizedPayload: payload,
		IdempotencyKey:    "del-1",
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        now,
	})
	require.Error(t, err, "duplicate non-empty (source_name, idempotency_key) must be rejected by the DB unique index")

	events, err := ls.ListInboundEvents(ctx, trig.ID, 10)
	require.NoError(t, err)
	require.Len(t, events, 1)

	// Same idempotency_key under a different source_name must succeed.
	require.NoError(t, ls.InsertInboundEvent(ctx, &types.InboundEvent{
		ID:                "ev-3",
		TriggerID:         trig.ID,
		SourceName:        "stripe",
		EventType:         "payment_intent.succeeded",
		RawPayload:        payload,
		NormalizedPayload: payload,
		IdempotencyKey:    "del-1",
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        now,
	}))

	// Empty idempotency_key must remain unrestricted (replays & synthetic events).
	require.NoError(t, ls.InsertInboundEvent(ctx, &types.InboundEvent{
		ID:                "ev-replay-1",
		TriggerID:         trig.ID,
		SourceName:        "github",
		EventType:         "push",
		RawPayload:        payload,
		NormalizedPayload: payload,
		IdempotencyKey:    "",
		Status:            types.InboundEventStatusReplayed,
		ReceivedAt:        now,
		ReplayOf:          "ev-1",
	}))
	require.NoError(t, ls.InsertInboundEvent(ctx, &types.InboundEvent{
		ID:                "ev-replay-2",
		TriggerID:         trig.ID,
		SourceName:        "github",
		EventType:         "push",
		RawPayload:        payload,
		NormalizedPayload: payload,
		IdempotencyKey:    "",
		Status:            types.InboundEventStatusReplayed,
		ReceivedAt:        now,
		ReplayOf:          "ev-1",
	}))

	// Re-running AutoMigrate + ensureInboundEventIdempotencyIndex preserves uniqueness.
	require.NoError(t, ls.autoMigrateSchema(ctx))
	require.NoError(t, ls.ensureInboundEventIdempotencyIndex(ctx))
	exists, valid, err = ls.inboundEventIdempotencyIndexStatus(ctx, ls.db)
	require.NoError(t, err)
	require.True(t, exists)
	require.True(t, valid)
}

func TestInboundEventIdempotencyConcurrentInsertRace(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	trig := testTrigger("idem-race-trig", "stripe", "node-race", "handle")
	require.NoError(t, ls.CreateTrigger(ctx, trig))

	const workers = 8
	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	payload := json.RawMessage(`{"id":"evt_race_1"}`)
	now := time.Now().UTC()

	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			<-start
			errs <- ls.InsertInboundEvent(ctx, &types.InboundEvent{
				ID:                fmt.Sprintf("ev-race-%d", idx),
				TriggerID:         trig.ID,
				SourceName:        "stripe",
				EventType:         "payment_intent.succeeded",
				RawPayload:        payload,
				NormalizedPayload: payload,
				IdempotencyKey:    "evt_race_1",
				Status:            types.InboundEventStatusReceived,
				ReceivedAt:        now,
			})
		}(i)
	}

	close(start)
	wg.Wait()
	close(errs)

	successes := 0
	failures := 0
	for err := range errs {
		if err == nil {
			successes++
		} else {
			failures++
		}
	}
	require.Equal(t, 1, successes, "exactly one concurrent insert with the same idempotency key must succeed")
	require.Equal(t, workers-1, failures, "all competing concurrent inserts must fail")

	events, err := ls.ListInboundEvents(ctx, trig.ID, 20)
	require.NoError(t, err)
	require.Len(t, events, 1)
}

func TestEnsureInboundEventIdempotencyIndex_UpgradesLegacyNonUniqueIndex(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	trig := testTrigger("idem-upgrade-trig", "linear", "node-up", "handle")
	require.NoError(t, ls.CreateTrigger(ctx, trig))

	_, err := ls.db.ExecContext(ctx, `DROP INDEX IF EXISTS idx_inbound_events_idempotency`)
	require.NoError(t, err)
	_, err = ls.db.ExecContext(ctx, `CREATE INDEX idx_inbound_events_idempotency ON inbound_events(source_name, idempotency_key)`)
	require.NoError(t, err)

	exists, valid, err := ls.inboundEventIdempotencyIndexStatus(ctx, ls.db)
	require.NoError(t, err)
	require.True(t, exists)
	require.False(t, valid)

	require.NoError(t, ls.ensureInboundEventIdempotencyIndex(ctx))

	exists, valid, err = ls.inboundEventIdempotencyIndexStatus(ctx, ls.db)
	require.NoError(t, err)
	require.True(t, exists)
	require.True(t, valid)

	now := time.Now().UTC()
	payload := json.RawMessage(`{"ok":true}`)
	require.NoError(t, ls.InsertInboundEvent(ctx, &types.InboundEvent{
		ID:                "ev-up-1",
		TriggerID:         trig.ID,
		SourceName:        "linear",
		EventType:         "Issue.create",
		RawPayload:        payload,
		NormalizedPayload: payload,
		IdempotencyKey:    "lin-1",
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        now,
	}))
	require.Error(t, ls.InsertInboundEvent(ctx, &types.InboundEvent{
		ID:                "ev-up-2",
		TriggerID:         trig.ID,
		SourceName:        "linear",
		EventType:         "Issue.create",
		RawPayload:        payload,
		NormalizedPayload: payload,
		IdempotencyKey:    "lin-1",
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        now,
	}))
}

func TestEnsureInboundEventIdempotencyIndex_RollsBackOnExistingDuplicates(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	trig := testTrigger("idem-rollback-trig", "github", "node-rb", "handle")
	require.NoError(t, ls.CreateTrigger(ctx, trig))

	_, err := ls.db.ExecContext(ctx, `DROP INDEX IF EXISTS idx_inbound_events_idempotency`)
	require.NoError(t, err)
	_, err = ls.db.ExecContext(ctx, `CREATE INDEX idx_inbound_events_idempotency ON inbound_events(source_name, idempotency_key)`)
	require.NoError(t, err)

	now := time.Now().UTC()
	payload := json.RawMessage(`{"ok":true}`)
	for _, id := range []string{"ev-dup-1", "ev-dup-2"} {
		require.NoError(t, ls.InsertInboundEvent(ctx, &types.InboundEvent{
			ID:                id,
			TriggerID:         trig.ID,
			SourceName:        "github",
			EventType:         "push",
			RawPayload:        payload,
			NormalizedPayload: payload,
			IdempotencyKey:    "dup-key",
			Status:            types.InboundEventStatusReceived,
			ReceivedAt:        now,
		}))
	}

	err = ls.ensureInboundEventIdempotencyIndex(ctx)
	require.Error(t, err)
	require.ErrorContains(t, err, "create inbound_events idempotency unique index")

	require.ErrorContains(t, err, "resolve duplicate deliveries before restarting")
	require.ErrorContains(t, err, "HAVING COUNT(*) > 1")

	// Both pre-existing rows remain untouched.
	events, err := ls.ListInboundEvents(ctx, trig.ID, 10)
	require.NoError(t, err)
	require.Len(t, events, 2)

	// Transaction rolled back cleanly, leaving the legacy non-unique index intact.
	exists, valid, err := ls.inboundEventIdempotencyIndexStatus(ctx, ls.db)
	require.NoError(t, err)
	require.True(t, exists, "legacy index must remain intact after rollback")
	require.False(t, valid)
}

func TestEnsureInboundEventIdempotencyIndex_PostgresUpgrade(t *testing.T) {
	dsn := os.Getenv("POSTGRES_TEST_URL")
	if dsn == "" {
		t.Skip("POSTGRES_TEST_URL not set")
	}
	ctx := t.Context()
	db, err := sql.Open("pgx", dsn)
	require.NoError(t, err)
	defer db.Close()
	// Keep all operations on the same session and isolate the fixture from public tables.
	db.SetMaxOpenConns(1)
	ls := &LocalStorage{db: newSQLDatabase(db, "postgres"), mode: "postgres"}
	exec := func(query string) {
		t.Helper()
		_, err := db.ExecContext(ctx, query)
		require.NoError(t, err)
	}
	exec("SET search_path TO pg_temp")
	exec("CREATE TEMP TABLE inbound_events (id int PRIMARY KEY, source_name text, idempotency_key text)")
	exec("CREATE INDEX idx_inbound_events_idempotency ON inbound_events(source_name, idempotency_key)")
	exec("INSERT INTO inbound_events VALUES (1, 'github', 'abc'), (2, 'github', 'abc')")

	err = ls.ensureInboundEventIdempotencyIndex(ctx)
	require.ErrorContains(t, err, "resolve duplicate deliveries before restarting")
	exists, valid, err := ls.inboundEventIdempotencyIndexStatus(ctx, ls.db)
	require.NoError(t, err)
	require.True(t, exists)
	require.False(t, valid)

	exec("DELETE FROM inbound_events WHERE id = 2")
	require.NoError(t, ls.ensureInboundEventIdempotencyIndex(ctx))
	require.NoError(t, ls.ensureInboundEventIdempotencyIndex(ctx))
	exec("INSERT INTO inbound_events VALUES (3, 'stripe', 'abc'), (4, 'github', ''), (5, 'github', '')")
	_, err = db.ExecContext(ctx, "INSERT INTO inbound_events VALUES (6, 'github', 'abc')")
	require.ErrorContains(t, err, "idx_inbound_events_idempotency")
}

func TestEnsureInboundEventIdempotencyIndex_PostgresAndErrors(t *testing.T) {
	ctx := t.Context()

	t.Run("postgres steady state fast path", func(t *testing.T) {
		state := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: [][]driver.Value{{true, true, true}}},
			},
		}
		ls := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, state), "postgres"), mode: "postgres"}
		require.NoError(t, ls.ensureInboundEventIdempotencyIndex(ctx))
		state.assertConsumed(t)
		require.Empty(t, state.executedQueries)
	})

	t.Run("postgres fresh db creates unique index without drop", func(t *testing.T) {
		state := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: nil},
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: nil},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)}, // pg_advisory_xact_lock
				{result: driver.RowsAffected(0)}, // CREATE UNIQUE INDEX
			},
		}
		ls := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, state), "postgres"), mode: "postgres"}
		require.NoError(t, ls.ensureInboundEventIdempotencyIndex(ctx))
		state.assertConsumed(t)
		require.Len(t, state.executedQueries, 2)
		require.Contains(t, state.executedQueries[0], "pg_advisory_xact_lock")
		require.Contains(t, state.executedQueries[1], "CREATE UNIQUE INDEX IF NOT EXISTS idx_inbound_events_idempotency")
		require.NotContains(t, state.executedQueries[1], "DROP INDEX")
	})

	t.Run("postgres upgrades legacy non-unique index", func(t *testing.T) {
		state := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: [][]driver.Value{{false, true, false}}},
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: [][]driver.Value{{false, true, false}}},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)}, // pg_advisory_xact_lock
				{result: driver.RowsAffected(0)}, // DROP INDEX IF EXISTS
				{result: driver.RowsAffected(0)}, // CREATE UNIQUE INDEX
			},
		}
		ls := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, state), "postgres"), mode: "postgres"}
		require.NoError(t, ls.ensureInboundEventIdempotencyIndex(ctx))
		state.assertConsumed(t)
		require.Len(t, state.executedQueries, 3)
		require.Contains(t, state.executedQueries[0], "pg_advisory_xact_lock")
		require.Contains(t, state.executedQueries[1], "DROP INDEX IF EXISTS idx_inbound_events_idempotency")
		require.Contains(t, state.executedQueries[2], "CREATE UNIQUE INDEX IF NOT EXISTS idx_inbound_events_idempotency")
	})

	t.Run("postgres peer replica won race", func(t *testing.T) {
		state := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: [][]driver.Value{{false, true, false}}},
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: [][]driver.Value{{true, true, true}}},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)}, // pg_advisory_xact_lock
			},
		}
		ls := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, state), "postgres"), mode: "postgres"}
		require.NoError(t, ls.ensureInboundEventIdempotencyIndex(ctx))
		state.assertConsumed(t)
		require.Len(t, state.executedQueries, 1)
		require.Contains(t, state.executedQueries[0], "pg_advisory_xact_lock")
	})

	t.Run("error branches", func(t *testing.T) {
		// Initial Postgres catalog error
		pgCatalogErr := &scriptedSQLState{
			queries: []scriptedQueryResponse{{err: errors.New("pg catalog fail")}},
		}
		ls := &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, pgCatalogErr), "postgres"), mode: "postgres"}
		require.ErrorContains(t, ls.ensureInboundEventIdempotencyIndex(ctx), "check postgres inbound_events idempotency index")

		// Initial SQLite catalog error
		sqliteCatalogErr := &scriptedSQLState{
			queries: []scriptedQueryResponse{{err: errors.New("sqlite catalog fail")}},
		}
		ls = &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, sqliteCatalogErr), "local"), mode: "local"}
		require.ErrorContains(t, ls.ensureInboundEventIdempotencyIndex(ctx), "check sqlite inbound_events idempotency index")

		// BeginTx error
		beginErr := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: nil},
			},
			begin: []error{errors.New("begin fail")},
		}
		ls = &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, beginErr), "postgres"), mode: "postgres"}
		require.ErrorContains(t, ls.ensureInboundEventIdempotencyIndex(ctx), "begin inbound_events idempotency index tx")

		// Advisory lock error
		lockErr := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: nil},
			},
			execs: []scriptedExecResponse{
				{err: errors.New("lock fail")},
			},
		}
		ls = &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, lockErr), "postgres"), mode: "postgres"}
		require.ErrorContains(t, ls.ensureInboundEventIdempotencyIndex(ctx), "lock inbound_events idempotency index build")

		// Post-lock catalog error
		recheckErr := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: nil},
				{err: errors.New("recheck fail")},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)},
			},
		}
		ls = &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, recheckErr), "postgres"), mode: "postgres"}
		require.ErrorContains(t, ls.ensureInboundEventIdempotencyIndex(ctx), "check postgres inbound_events idempotency index")

		// Drop index error
		dropErr := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: [][]driver.Value{{false, true, false}}},
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: [][]driver.Value{{false, true, false}}},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)},
				{err: errors.New("drop fail")},
			},
		}
		ls = &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, dropErr), "postgres"), mode: "postgres"}
		require.ErrorContains(t, ls.ensureInboundEventIdempotencyIndex(ctx), "drop legacy inbound_events idempotency index")

		// Create index error
		createErr := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: nil},
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: nil},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)},
				{err: errors.New("create fail")},
			},
		}
		ls = &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, createErr), "postgres"), mode: "postgres"}
		require.ErrorContains(t, ls.ensureInboundEventIdempotencyIndex(ctx), "create inbound_events idempotency unique index")

		// Commit error
		commitErr := &scriptedSQLState{
			queries: []scriptedQueryResponse{
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: nil},
				{columns: []string{"indisunique", "indisvalid", "has_pred"}, rows: nil},
			},
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)},
				{result: driver.RowsAffected(0)},
			},
			commit: []error{errors.New("commit fail")},
		}
		ls = &LocalStorage{db: newSQLDatabase(openScriptedSQLDB(t, commitErr), "postgres"), mode: "postgres"}
		require.ErrorContains(t, ls.ensureInboundEventIdempotencyIndex(ctx), "commit inbound_events idempotency index tx")
	})
}
