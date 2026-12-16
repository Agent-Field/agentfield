package storage

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// GetAgentVersion materialises the LEFT JOINed node_suspensions row onto the
// versioned agent record: reason, actor and the UTC suspended_at timestamp.
func TestGetAgentVersion_CarriesJoinedSuspension(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := openPersistentLocalStorage(t, filepath.Join(tmpDir, "join.db"), filepath.Join(tmpDir, "join.bolt"))
	defer func() { _ = store.Close(ctx) }()

	now := time.Now().UTC()
	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "joined-node",
		Version:         "v1",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9301",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))
	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "joined-node",
		Version:         "v2",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9302",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))
	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "unrelated-node",
		Version:         "v1",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9303",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))

	// Before suspension the joined columns are NULL and Suspension stays nil.
	before, err := store.GetAgentVersion(ctx, "joined-node", "v1")
	require.NoError(t, err)
	require.NotNil(t, before)
	require.Equal(t, "v1", before.Version)
	require.Nil(t, before.Suspension)

	susp, created, err := store.SuspendNode(ctx, "joined-node", "incident-7", "alice")
	require.NoError(t, err)
	require.True(t, created)
	require.False(t, susp.SuspendedAt.IsZero())

	// Both versions of the suspended node carry the same suspension.
	for _, version := range []string{"v1", "v2"} {
		got, err := store.GetAgentVersion(ctx, "joined-node", version)
		require.NoError(t, err, version)
		require.NotNil(t, got, version)
		require.Equal(t, version, got.Version)
		require.NotNil(t, got.Suspension, version)
		require.Equal(t, "incident-7", got.Suspension.Reason, version)
		require.Equal(t, "alice", got.Suspension.Actor, version)
		require.True(t, susp.SuspendedAt.Equal(got.Suspension.SuspendedAt), version)
		require.Equal(t, time.UTC, got.Suspension.SuspendedAt.Location(), "suspended_at must be normalised to UTC")
	}

	// A different node is unaffected by the join.
	other, err := store.GetAgentVersion(ctx, "unrelated-node", "v1")
	require.NoError(t, err)
	require.NotNil(t, other)
	require.Nil(t, other.Suspension)

	// Resume clears the joined suspension on the versioned read as well.
	wasSuspended, err := store.ResumeNode(ctx, "joined-node")
	require.NoError(t, err)
	require.True(t, wasSuspended)
	after, err := store.GetAgentVersion(ctx, "joined-node", "v2")
	require.NoError(t, err)
	require.NotNil(t, after)
	require.Nil(t, after.Suspension)

	// Unknown (id, version) pairs are reported as not found.
	_, err = store.GetAgentVersion(ctx, "joined-node", "v9")
	require.Error(t, err)
	require.Contains(t, err.Error(), "not found")
}

// GetAgentNodeIDByDID surfaces a raw query failure (as opposed to a missing
// row) as an error instead of an empty node id.
func TestGetAgentNodeIDByDID_QueryFailureIsAnError(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := openPersistentLocalStorage(t, filepath.Join(tmpDir, "did-err.db"), filepath.Join(tmpDir, "did-err.bolt"))

	require.NoError(t, store.StoreAgentFieldServerDID(ctx, "srv-did", "did:key:z6MkRoot", []byte("seed"), time.Now().UTC(), time.Now().UTC()))
	require.NoError(t, store.StoreAgentDID(ctx, "did-agent-1", "did:key:z6MkAgent1", "srv-did", `{"kty":"OKP"}`, 1))
	got, err := store.GetAgentNodeIDByDID(ctx, "did:key:z6MkAgent1")
	require.NoError(t, err)
	require.Equal(t, "did-agent-1", got)

	// Closing the underlying handle makes the next query fail after the
	// context check has already passed.
	require.NoError(t, store.Close(ctx))

	nodeID, err := store.GetAgentNodeIDByDID(ctx, "did:key:z6MkAgent1")
	require.Error(t, err)
	require.Contains(t, err.Error(), "failed to resolve agent node ID for DID")
	require.Contains(t, err.Error(), "did:key:z6MkAgent1")
	require.Empty(t, nodeID)
}
