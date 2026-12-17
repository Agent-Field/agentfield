package storage

import (
	"context"
	"database/sql/driver"
	"errors"
	"fmt"
	"hash/fnv"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestUpdateAgentLocked_SQLiteConcurrentNoLostUpdate(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	ls.db.SetMaxOpenConns(2)

	now := time.Now().UTC()
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "agent-race",
		Version:         "1.0.0",
		TeamID:          "default",
		BaseURL:         "http://127.0.0.1:9001",
		DeploymentType:  "long_running",
		LifecycleStatus: types.AgentStatusReady,
		HealthStatus:    types.HealthStatusActive,
		ApprovedTags:    []string{"alpha", "beta"},
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))

	entered := make(chan struct{})
	release := make(chan struct{})
	firstDone := make(chan error, 1)

	// Writer A simulates an overlapping read-modify-write (e.g. registration updating BaseURL
	// while carrying forward whatever ApprovedTags are currently committed). It holds its
	// callback open so Writer B overlaps it.
	go func() {
		firstDone <- ls.UpdateAgentLocked(ctx, "agent-race", "1.0.0", func(existing *types.AgentNode) (*types.AgentNode, error) {
			close(entered)
			<-release
			require.NotNil(t, existing)
			existing.BaseURL = "http://127.0.0.1:9002"
			return existing, nil
		})
	}()

	<-entered

	// Writer B simulates a concurrent admin revocation on the same agent (using version = ""
	// as TagApprovalService does). With SQLite _txlock=immediate, B blocks until A commits
	// and then reads A's committed BaseURL before clearing ApprovedTags and setting pending.
	secondDone := make(chan error, 1)
	go func() {
		callCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
		defer cancel()
		secondDone <- ls.UpdateAgentLocked(callCtx, "agent-race", "", func(existing *types.AgentNode) (*types.AgentNode, error) {
			require.NotNil(t, existing)
			existing.ApprovedTags = nil
			existing.LifecycleStatus = types.AgentStatusPendingApproval
			return existing, nil
		})
	}()

	// Give Writer B time to attempt reading/writing while A is inside fn.
	time.Sleep(150 * time.Millisecond)
	close(release)

	require.NoError(t, <-firstDone)
	require.NoError(t, <-secondDone)

	final, err := ls.GetAgentVersion(ctx, "agent-race", "1.0.0")
	require.NoError(t, err)
	require.Equal(t, "http://127.0.0.1:9002", final.BaseURL, "Writer A's BaseURL update must not be lost")
	require.Equal(t, types.AgentStatusPendingApproval, final.LifecycleStatus, "Writer B's lifecycle update must not be lost")
	require.Empty(t, final.ApprovedTags, "Writer B's tag clearance must not be lost")
}

func TestUpdateAgentLocked_CreateVersionedRollbackAndValidation(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	// Validation and cancellation guards.
	require.Error(t, ls.UpdateAgentLocked(ctx, "", "", func(*types.AgentNode) (*types.AgentNode, error) { return nil, nil }))
	require.Error(t, ls.UpdateAgentLocked(ctx, "agent-x", "", nil))
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	require.Error(t, ls.UpdateAgentLocked(cancelled, "agent-x", "", func(*types.AgentNode) (*types.AgentNode, error) { return nil, nil }))

	// Creating a brand-new row passes existing == nil and defaults empty DeploymentType.
	now := time.Now().UTC()
	require.NoError(t, ls.UpdateAgentLocked(ctx, "agent-new", "1.0.0", func(existing *types.AgentNode) (*types.AgentNode, error) {
		require.Nil(t, existing)
		return &types.AgentNode{
			ID:              "agent-new",
			Version:         "1.0.0",
			TeamID:          "default",
			BaseURL:         "http://127.0.0.1:9100",
			LifecycleStatus: types.AgentStatusStarting,
			HealthStatus:    types.HealthStatusUnknown,
			ApprovedTags:    []string{"tag-a"},
			RegisteredAt:    now,
			LastHeartbeat:   now,
		}, nil
	}))

	created, err := ls.GetAgentVersion(ctx, "agent-new", "1.0.0")
	require.NoError(t, err)
	require.Equal(t, "long_running", created.DeploymentType)
	require.Equal(t, []string{"tag-a"}, created.ApprovedTags)

	// Returning (nil, nil) leaves the row unchanged.
	require.NoError(t, ls.UpdateAgentLocked(ctx, "agent-new", "1.0.0", func(existing *types.AgentNode) (*types.AgentNode, error) {
		require.NotNil(t, existing)
		return nil, nil
	}))

	// Returning an error rolls back without modifying the row.
	sentinel := errors.New("abort update")
	err = ls.UpdateAgentLocked(ctx, "agent-new", "1.0.0", func(existing *types.AgentNode) (*types.AgentNode, error) {
		require.NotNil(t, existing)
		existing.ApprovedTags = []string{"should-not-commit"}
		return existing, sentinel
	})
	require.ErrorIs(t, err, sentinel)

	afterRollback, err := ls.GetAgentVersion(ctx, "agent-new", "1.0.0")
	require.NoError(t, err)
	require.Equal(t, []string{"tag-a"}, afterRollback.ApprovedTags)
}

func TestUpdateAgentLifecycleStatus_PreservesPendingApproval(t *testing.T) {
	ls, ctx := setupLocalStorage(t)

	now := time.Now().UTC()
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "agent-lifecycle-guard",
		Version:         "1.0.0",
		TeamID:          "default",
		BaseURL:         "http://127.0.0.1:9150",
		DeploymentType:  "long_running",
		LifecycleStatus: types.AgentStatusStarting,
		HealthStatus:    types.HealthStatusActive,
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))

	// Normal transitions between non-pending statuses continue to work.
	require.NoError(t, ls.UpdateAgentLifecycleStatus(ctx, "agent-lifecycle-guard", types.AgentStatusReady))
	node, err := ls.GetAgent(ctx, "agent-lifecycle-guard")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusReady, node.LifecycleStatus)

	// Transitioning into pending_approval still works.
	require.NoError(t, ls.UpdateAgentLifecycleStatus(ctx, "agent-lifecycle-guard", types.AgentStatusPendingApproval))
	node, err = ls.GetAgent(ctx, "agent-lifecycle-guard")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)

	// Partial lifecycle writes must never move an agent out of pending_approval.
	for _, target := range []types.AgentLifecycleStatus{
		types.AgentStatusReady,
		types.AgentStatusOffline,
		types.AgentStatusStarting,
		types.AgentStatusDegraded,
	} {
		require.NoError(t, ls.UpdateAgentLifecycleStatus(ctx, "agent-lifecycle-guard", target))
		node, err = ls.GetAgent(ctx, "agent-lifecycle-guard")
		require.NoError(t, err)
		require.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus, "status %s must not overwrite pending_approval", target)
	}

	// Rows with NULL lifecycle_status can still be updated.
	_, err = ls.db.ExecContext(ctx, `UPDATE agent_nodes SET lifecycle_status = NULL WHERE id = ?`, "agent-lifecycle-guard")
	require.NoError(t, err)
	require.NoError(t, ls.UpdateAgentLifecycleStatus(ctx, "agent-lifecycle-guard", types.AgentStatusReady))
	node, err = ls.GetAgent(ctx, "agent-lifecycle-guard")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusReady, node.LifecycleStatus)
}

func TestUpdateAgentLocked_PostgresAdvisoryLockAndRollback(t *testing.T) {
	t.Run("acquires bounded advisory lock, reads, and writes in one tx", func(t *testing.T) {
		state := &scriptedSQLState{
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)}, // SET LOCAL lock_timeout
				{result: driver.RowsAffected(0)}, // SELECT pg_advisory_xact_lock($1)
				{result: driver.RowsAffected(1)}, // INSERT INTO agent_nodes ... ON CONFLICT
			},
			queries: []scriptedQueryResponse{
				{
					columns: []string{
						"id", "version", "group_id", "team_id", "base_url", "traffic_weight", "deployment_type", "invocation_url",
						"reasoners", "skills", "communication_config", "health_status", "lifecycle_status", "last_heartbeat",
						"registered_at", "features", "metadata", "proposed_tags", "approved_tags", "instance_id",
						"node_id", "reason", "actor", "suspended_at",
					},
					rows: [][]driver.Value{}, // sql.ErrNoRows -> fresh agent (existing == nil)
				},
			},
		}
		db := openScriptedSQLDB(t, state)
		store := &LocalStorage{db: newSQLDatabase(db, "postgres"), mode: "postgres"}

		now := time.Now().UTC()
		err := store.UpdateAgentLocked(context.Background(), "pg-agent", "1.0.0", func(existing *types.AgentNode) (*types.AgentNode, error) {
			require.Nil(t, existing)
			return &types.AgentNode{
				ID:              "pg-agent",
				Version:         "1.0.0",
				TeamID:          "default",
				BaseURL:         "http://127.0.0.1:9200",
				LifecycleStatus: types.AgentStatusStarting,
				HealthStatus:    types.HealthStatusUnknown,
				RegisteredAt:    now,
				LastHeartbeat:   now,
			}, nil
		})
		require.NoError(t, err)
		state.assertConsumed(t)

		state.mu.Lock()
		executedQueries := append([]string(nil), state.executedQueries...)
		executedArgs := append([][]driver.NamedValue(nil), state.executedArgs...)
		queriedQueries := append([]string(nil), state.queriedQueries...)
		state.mu.Unlock()

		require.Len(t, executedQueries, 3)
		require.Equal(t, "SET LOCAL lock_timeout = '15s'", executedQueries[0])
		require.Equal(t, "SELECT pg_advisory_xact_lock($1)", executedQueries[1])

		hash := fnv.New64a()
		_, _ = hash.Write([]byte("agentfield:agent:pg-agent"))
		require.Len(t, executedArgs[1], 1)
		require.Equal(t, int64(hash.Sum64()), executedArgs[1][0].Value)

		require.Contains(t, executedQueries[2], "INSERT INTO agent_nodes")
		require.Contains(t, executedQueries[2], "$1")
		require.Len(t, queriedQueries, 1)
		require.Contains(t, queriedQueries[0], "WHERE a.id = $1 AND a.version = $2")
	})

	t.Run("surfaces lock timeout and advisory lock errors", func(t *testing.T) {
		state := &scriptedSQLState{
			execs: []scriptedExecResponse{
				{err: errors.New("timeout setup failed")},
			},
		}
		db := openScriptedSQLDB(t, state)
		store := &LocalStorage{db: newSQLDatabase(db, "postgres"), mode: "postgres"}
		err := store.UpdateAgentLocked(context.Background(), "pg-agent", "", func(*types.AgentNode) (*types.AgentNode, error) {
			t.Fatal("fn must not be called if lock setup fails")
			return nil, nil
		})
		require.ErrorContains(t, err, "lock timeout")

		state2 := &scriptedSQLState{
			execs: []scriptedExecResponse{
				{result: driver.RowsAffected(0)},
				{err: errors.New("canceling statement due to lock timeout")},
			},
		}
		db2 := openScriptedSQLDB(t, state2)
		store2 := &LocalStorage{db: newSQLDatabase(db2, "postgres"), mode: "postgres"}
		err = store2.UpdateAgentLocked(context.Background(), "pg-agent", "", func(*types.AgentNode) (*types.AgentNode, error) {
			t.Fatal("fn must not be called if advisory lock fails")
			return nil, nil
		})
		require.ErrorContains(t, err, "lock agent transaction")
	})
}

func TestPostgresUpdateAgentLocked_ConcurrentNoLostUpdate(t *testing.T) {
	postgresURL := os.Getenv("POSTGRES_TEST_URL")
	if postgresURL == "" {
		t.Skip("POSTGRES_TEST_URL not set, skipping postgres tests")
	}

	ctx := context.Background()
	vectorDisabled := false
	cfg := StorageConfig{
		Mode: "postgres",
		Postgres: PostgresStorageConfig{
			DSN:          postgresURL,
			MaxOpenConns: 10,
			MaxIdleConns: 5,
		},
		Vector: VectorStoreConfig{
			Enabled: &vectorDisabled,
		},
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
	defer ls.Close(ctx)

	agentID := fmt.Sprintf("agent-pg-race-%d", time.Now().UnixNano())
	now := time.Now().UTC()
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              agentID,
		Version:         "1.0.0",
		TeamID:          "default",
		BaseURL:         "http://127.0.0.1:9301",
		DeploymentType:  "long_running",
		LifecycleStatus: types.AgentStatusReady,
		HealthStatus:    types.HealthStatusActive,
		ApprovedTags:    []string{"alpha", "beta"},
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))

	entered := make(chan struct{})
	release := make(chan struct{})
	firstDone := make(chan error, 1)

	go func() {
		firstDone <- ls.UpdateAgentLocked(ctx, agentID, "1.0.0", func(existing *types.AgentNode) (*types.AgentNode, error) {
			close(entered)
			<-release
			require.NotNil(t, existing)
			existing.BaseURL = "http://127.0.0.1:9302"
			return existing, nil
		})
	}()

	<-entered

	secondDone := make(chan error, 1)
	go func() {
		callCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
		defer cancel()
		secondDone <- ls.UpdateAgentLocked(callCtx, agentID, "", func(existing *types.AgentNode) (*types.AgentNode, error) {
			require.NotNil(t, existing)
			existing.ApprovedTags = nil
			existing.LifecycleStatus = types.AgentStatusPendingApproval
			return existing, nil
		})
	}()

	time.Sleep(500 * time.Millisecond)
	close(release)

	require.NoError(t, <-firstDone)
	require.NoError(t, <-secondDone)

	final, err := ls.GetAgentVersion(ctx, agentID, "1.0.0")
	require.NoError(t, err)
	require.Equal(t, "http://127.0.0.1:9302", final.BaseURL)
	require.Equal(t, types.AgentStatusPendingApproval, final.LifecycleStatus)
	require.Empty(t, final.ApprovedTags)
}
