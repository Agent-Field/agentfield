package storage

import (
	"context"
	"database/sql/driver"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// The four node-suspension store methods all refuse to touch the database when
// the caller's context is already cancelled, wrapping context.Canceled with the
// method's own message.
func TestNodeSuspensionErrors_CancelledContext(t *testing.T) {
	ls, _ := newUnmigratedLocalStorage(t)
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	res, created, err := ls.SuspendNode(cancelled, "node-ctx", "reason", "ops")
	require.Nil(t, res)
	require.False(t, created)
	require.ErrorIs(t, err, context.Canceled)
	require.ErrorContains(t, err, "context cancelled during suspend node")

	wasSuspended, err := ls.ResumeNode(cancelled, "node-ctx")
	require.False(t, wasSuspended)
	require.ErrorIs(t, err, context.Canceled)
	require.ErrorContains(t, err, "context cancelled during resume node")

	got, err := ls.GetNodeSuspension(cancelled, "node-ctx")
	require.Nil(t, got)
	require.ErrorIs(t, err, context.Canceled)
	require.ErrorContains(t, err, "context cancelled during get node suspension")

	list, err := ls.ListSuspendedNodes(cancelled)
	require.Nil(t, list)
	require.ErrorIs(t, err, context.Canceled)
	require.ErrorContains(t, err, "context cancelled during list suspended nodes")
}

// A closed database handle makes every statement fail: each method must wrap
// that failure in its own error instead of panicking or returning a zero value.
func TestNodeSuspensionErrors_ClosedDatabase(t *testing.T) {
	ls, ctx := newUnmigratedLocalStorage(t)
	require.NoError(t, ls.Close(ctx))

	res, created, err := ls.SuspendNode(ctx, "node-closed", "reason", "ops")
	require.Nil(t, res)
	require.False(t, created)
	require.ErrorContains(t, err, "failed to begin transaction for node suspension: sql: database is closed")

	wasSuspended, err := ls.ResumeNode(ctx, "node-closed")
	require.False(t, wasSuspended)
	require.ErrorContains(t, err, "failed to resume node 'node-closed': sql: database is closed")

	got, err := ls.GetNodeSuspension(ctx, "node-closed")
	require.Nil(t, got)
	require.ErrorContains(t, err, "failed to get suspension for node 'node-closed': sql: database is closed")

	list, err := ls.ListSuspendedNodes(ctx)
	require.Nil(t, list)
	require.ErrorContains(t, err, "failed to list suspended nodes: sql: database is closed")
}

// With a live connection, each statement inside SuspendNode can be made to fail
// on its own by intercepting it at the driver: the node-existence check, the
// existing-suspension check, the upsert, and the re-read of the written row.
func TestNodeSuspensionErrors_SuspendNodeStatementFailures(t *testing.T) {
	cases := []struct {
		name       string
		failingSQL string
		wantErr    string
	}{
		{name: "verify node", failingSQL: "SELECT 1 FROM agent_nodes WHERE id", wantErr: "failed to verify node 'node-fail'"},
		{name: "check existing", failingSQL: "SELECT 1 FROM node_suspensions WHERE node_id", wantErr: "failed to check existing suspension for node 'node-fail'"},
		{name: "upsert", failingSQL: "INSERT INTO node_suspensions", wantErr: "failed to suspend node 'node-fail'"},
		{name: "re-read", failingSQL: "SELECT node_id, reason, actor, suspended_at FROM node_suspensions WHERE node_id", wantErr: "failed to read suspended node 'node-fail'"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			_, conn, ls := newInterceptingSQLiteDB(t, "local")
			require.NoError(t, ls.autoMigrateSchema(ctx))
			require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
				ID:              "node-fail",
				TeamID:          "team-1",
				BaseURL:         "http://127.0.0.1:9201",
				HealthStatus:    types.HealthStatusActive,
				LifecycleStatus: types.AgentStatusReady,
				RegisteredAt:    time.Now().UTC(),
				LastHeartbeat:   time.Now().UTC(),
			}))

			var injected = errors.New("injected statement failure")
			conn.setHook(func(_ driver.Conn, query string) error {
				if strings.Contains(query, tc.failingSQL) {
					return injected
				}
				return nil
			})
			t.Cleanup(func() { conn.setHook(nil) })

			res, created, err := ls.SuspendNode(ctx, "node-fail", "reason", "ops")
			require.Nil(t, res)
			require.False(t, created)
			require.ErrorIs(t, err, injected)
			require.ErrorContains(t, err, tc.wantErr)

			// The failed transaction was rolled back: nothing was persisted.
			conn.setHook(nil)
			got, err := ls.GetNodeSuspension(ctx, "node-fail")
			require.NoError(t, err)
			require.Nil(t, got)
		})
	}
}

// ListSuspendedNodes must not return a short list when its context is
// cancelled after the query has started: database/sql closes the rows and
// rows.Err() carries the cancellation, which the method wraps.
func TestNodeSuspensionErrors_ListCancelledDuringIteration(t *testing.T) {
	ctx := context.Background()
	_, conn, ls := newInterceptingSQLiteDB(t, "local")
	require.NoError(t, ls.autoMigrateSchema(ctx))
	for i, id := range []string{"node-list-a", "node-list-b"} {
		require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
			ID:              id,
			Version:         fmt.Sprintf("v%d", i+1),
			TeamID:          "team-1",
			BaseURL:         fmt.Sprintf("http://127.0.0.1:92%02d", i),
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}))
		_, created, err := ls.SuspendNode(ctx, id, "reason", "ops")
		require.NoError(t, err)
		require.True(t, created)
	}

	// The hook fires when the list statement is prepared, while the query context
	// is still live, so the method's entry guard stays silent. Cancelling there
	// makes database/sql close the rows on the next Next(); the loop ends and
	// rows.Err() carries the cancellation. The in-loop ctx.Err() guard (a
	// cancellation landing between two successful Next() calls) is a race
	// database/sql wins every time, so it is not reachable deterministically.
	cancelled, cancel := context.WithCancel(ctx)
	defer cancel()
	conn.setHook(func(_ driver.Conn, query string) error {
		if strings.Contains(query, "ORDER BY suspended_at ASC") {
			cancel()
		}
		return nil
	})
	_, err := ls.ListSuspendedNodes(cancelled)
	conn.setHook(nil)
	require.ErrorIs(t, err, context.Canceled)
}
