package events

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// API contract:
// Node event bus publishes node_suspended and node_resumed events with data {node_id, reason, actor}.
func TestNodeSuspensionEvents_PublishAndNotFiltered(t *testing.T) {
	subID := "test-node-suspension-events"
	ch := GlobalNodeEventBus.Subscribe(subID)
	defer GlobalNodeEventBus.Unsubscribe(subID)

	PublishNodeSuspended("node-ev-1", "maintenance", "alice")
	// Publishing twice within 1 second must not be deduplicated.
	PublishNodeSuspended("node-ev-1", "updated-reason", "bob")
	PublishNodeResumed("node-ev-1", "resolved", "bob")

	readEvent := func() NodeEvent {
		t.Helper()
		select {
		case ev := <-ch:
			return ev
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for node event")
			return NodeEvent{}
		}
	}

	ev1 := readEvent()
	require.Equal(t, NodeSuspended, ev1.Type)
	require.Equal(t, "node-ev-1", ev1.NodeID)
	require.Equal(t, map[string]interface{}{
		"node_id": "node-ev-1",
		"reason":  "maintenance",
		"actor":   "alice",
	}, ev1.Data)

	ev2 := readEvent()
	require.Equal(t, NodeSuspended, ev2.Type)
	require.Equal(t, map[string]interface{}{
		"node_id": "node-ev-1",
		"reason":  "updated-reason",
		"actor":   "bob",
	}, ev2.Data)

	ev3 := readEvent()
	require.Equal(t, NodeResumed, ev3.Type)
	require.Equal(t, "node-ev-1", ev3.NodeID)
	require.Equal(t, map[string]interface{}{
		"node_id": "node-ev-1",
		"reason":  "resolved",
		"actor":   "bob",
	}, ev3.Data)
}
