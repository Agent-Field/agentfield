package storage

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func openPersistentLocalStorage(t *testing.T, dbPath, kvPath string) *LocalStorage {
	t.Helper()
	ctx := context.Background()
	ls := NewLocalStorage(LocalStorageConfig{})
	err := ls.Initialize(ctx, StorageConfig{
		Mode: "local",
		Local: LocalStorageConfig{
			DatabasePath: dbPath,
			KVStorePath:  kvPath,
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	return ls
}

// Validation contract item 3:
// Suspension is stored in the database and survives a control-plane restart.
func TestNodeSuspension_PersistsAcrossRestartAndIdempotent(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	dbPath := filepath.Join(tmpDir, "af.db")
	kvPath := filepath.Join(tmpDir, "af.bolt")

	store1 := openPersistentLocalStorage(t, dbPath, kvPath)
	require.NoError(t, store1.RegisterAgent(ctx, &types.AgentNode{
		ID:              "node-persist",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9001",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	// Unknown node returns ErrNodeNotFound.
	_, created, err := store1.SuspendNode(ctx, "node-does-not-exist", "reason", "ops")
	require.ErrorIs(t, err, ErrNodeNotFound)
	require.False(t, created)

	// Initial suspend transitions active -> suspended (created=true).
	first, created, err := store1.SuspendNode(ctx, "node-persist", "incident-1", "alice")
	require.NoError(t, err)
	require.True(t, created)
	require.Equal(t, "node-persist", first.NodeID)
	require.Equal(t, "incident-1", first.Reason)
	require.Equal(t, "alice", first.Actor)
	require.False(t, first.SuspendedAt.IsZero())

	// Wait slightly so a second timestamp would differ if overwritten.
	time.Sleep(5 * time.Millisecond)

	// Idempotent re-suspend updates reason/actor, keeps original suspended_at, and reports created=false.
	second, created, err := store1.SuspendNode(ctx, "node-persist", "incident-2", "bob")
	require.NoError(t, err)
	require.False(t, created)
	require.Equal(t, "incident-2", second.Reason)
	require.Equal(t, "bob", second.Actor)
	require.True(t, first.SuspendedAt.Equal(second.SuspendedAt), "expected suspended_at %v to stay %v", second.SuspendedAt, first.SuspendedAt)

	// Close first storage instance to simulate control-plane restart.
	require.NoError(t, store1.Close(ctx))

	// Re-open storage on the same DB file.
	store2 := openPersistentLocalStorage(t, dbPath, kvPath)
	defer func() { _ = store2.Close(ctx) }()

	gotSusp, err := store2.GetNodeSuspension(ctx, "node-persist")
	require.NoError(t, err)
	require.NotNil(t, gotSusp)
	require.Equal(t, "incident-2", gotSusp.Reason)
	require.Equal(t, "bob", gotSusp.Actor)
	require.True(t, first.SuspendedAt.Equal(gotSusp.SuspendedAt))

	list, err := store2.ListSuspendedNodes(ctx)
	require.NoError(t, err)
	require.Len(t, list, 1)
	require.Equal(t, "node-persist", list[0].NodeID)

	// Node detail & list queries carry the suspension field after restart.
	agent, err := store2.GetAgent(ctx, "node-persist")
	require.NoError(t, err)
	require.NotNil(t, agent.Suspension)
	require.Equal(t, "incident-2", agent.Suspension.Reason)
	require.Equal(t, "bob", agent.Suspension.Actor)
	require.True(t, first.SuspendedAt.Equal(agent.Suspension.SuspendedAt))

	agents, err := store2.ListAgents(ctx, types.AgentFilters{})
	require.NoError(t, err)
	require.Len(t, agents, 1)
	require.NotNil(t, agents[0].Suspension)
	require.Equal(t, "incident-2", agents[0].Suspension.Reason)

	// Resume clears suspension; second resume is a no-op returning false.
	wasSuspended, err := store2.ResumeNode(ctx, "node-persist")
	require.NoError(t, err)
	require.True(t, wasSuspended)

	wasSuspended, err = store2.ResumeNode(ctx, "node-persist")
	require.NoError(t, err)
	require.False(t, wasSuspended)

	gotSusp, err = store2.GetNodeSuspension(ctx, "node-persist")
	require.NoError(t, err)
	require.Nil(t, gotSusp)

	agent, err = store2.GetAgent(ctx, "node-persist")
	require.NoError(t, err)
	require.Nil(t, agent.Suspension)
}

// Validation contract items 4 and 6:
// Suspension persists across heartbeats, health/lifecycle updates, re-registration
// of the same or other versions, and is visible from a second storage handle.
func TestNodeSuspension_SurvivesMutationsVersionsAndSharedDB(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	dbPath := filepath.Join(tmpDir, "shared.db")
	kvPath1 := filepath.Join(tmpDir, "r1.bolt")
	kvPath2 := filepath.Join(tmpDir, "r2.bolt")

	replica1 := openPersistentLocalStorage(t, dbPath, kvPath1)
	defer func() { _ = replica1.Close(ctx) }()
	replica2 := openPersistentLocalStorage(t, dbPath, kvPath2)
	defer func() { _ = replica2.Close(ctx) }()

	require.NoError(t, replica1.RegisterAgent(ctx, &types.AgentNode{
		ID:              "multi-ver",
		Version:         "v1",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9101",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	suspended, created, err := replica1.SuspendNode(ctx, "multi-ver", "freeze", "ops")
	require.NoError(t, err)
	require.True(t, created)

	// Replica 2 immediately sees the suspension from the shared database.
	r2Susp, err := replica2.GetNodeSuspension(ctx, "multi-ver")
	require.NoError(t, err)
	require.NotNil(t, r2Susp)
	require.Equal(t, suspended.Reason, r2Susp.Reason)

	// Heartbeat, health update, lifecycle update, and registering another version never clear suspension.
	require.NoError(t, replica1.UpdateAgentHeartbeat(ctx, "multi-ver", "v1", time.Now().UTC()))
	require.NoError(t, replica1.UpdateAgentHealth(ctx, "multi-ver", types.HealthStatusActive))
	require.NoError(t, replica1.UpdateAgentLifecycleStatus(ctx, "multi-ver", types.AgentStatusReady))
	require.NoError(t, replica1.RegisterAgent(ctx, &types.AgentNode{
		ID:              "multi-ver",
		Version:         "v2",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9102",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	versions, err := replica2.ListAgentVersions(ctx, "multi-ver")
	require.NoError(t, err)
	require.Len(t, versions, 2)
	for _, v := range versions {
		require.NotNil(t, v.Suspension, "version %s must carry active suspension", v.Version)
		require.Equal(t, "freeze", v.Suspension.Reason)
	}
}

// Validation contract item 3:
// Verify PostgreSQL placeholder rebinding and model table name are valid for postgres mode.
func TestNodeSuspension_PostgresRebindAndModel(t *testing.T) {
	require.Equal(t, "node_suspensions", (NodeSuspensionModel{}).TableName())

	pgDB := newSQLDatabase(nil, "postgres")
	rebound := pgDB.rebind(`
		INSERT INTO node_suspensions (node_id, reason, actor, suspended_at, updated_at)
		VALUES (?, ?, ?, ?, ?)
		ON CONFLICT(node_id) DO UPDATE SET
			reason = excluded.reason,
			actor = excluded.actor,
			updated_at = excluded.updated_at`)
	require.Contains(t, rebound, "VALUES ($1, $2, $3, $4, $5)")
	require.NotContains(t, rebound, "?")
}

// Review fix 4:
// Indexed primary-key lookup on agent_dids works on SQLite and rebinds properly for Postgres.
func TestGetAgentNodeIDByDID_SQLiteAndPostgresRebind(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := openPersistentLocalStorage(t, filepath.Join(tmpDir, "did.db"), filepath.Join(tmpDir, "did.bolt"))
	defer func() { _ = store.Close(ctx) }()

	require.NoError(t, store.StoreAgentFieldServerDID(ctx, "srv-did", "did:key:z6MkRoot", []byte("seed"), time.Now().UTC(), time.Now().UTC()))
	require.NoError(t, store.StoreAgentDID(ctx, "did-agent-1", "did:key:z6MkAgent1", "srv-did", `{"kty":"OKP"}`, 1))

	got, err := store.GetAgentNodeIDByDID(ctx, "did:key:z6MkAgent1")
	require.NoError(t, err)
	require.Equal(t, "did-agent-1", got)

	missing, err := store.GetAgentNodeIDByDID(ctx, "did:key:z6MkUnknown")
	require.NoError(t, err)
	require.Empty(t, missing)

	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = store.GetAgentNodeIDByDID(cancelled, "did:key:z6MkAgent1")
	require.Error(t, err)

	pgDB := newSQLDatabase(nil, "postgres")
	rebound := pgDB.rebind(`SELECT agent_node_id FROM agent_dids WHERE did = ?`)
	require.Equal(t, `SELECT agent_node_id FROM agent_dids WHERE did = $1`, rebound)
}
