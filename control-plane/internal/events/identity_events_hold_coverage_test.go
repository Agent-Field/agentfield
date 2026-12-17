package events

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestPublishAgentTagsRejected_WithAndWithoutReason(t *testing.T) {
	subID := "identity-rejected-hold-cov"
	ch := GlobalIdentityEventBus.Subscribe(subID)
	t.Cleanup(func() {
		GlobalIdentityEventBus.Unsubscribe(subID)
	})

	inputTags := []string{"pii", "finance"}
	PublishAgentTagsRejected("node-1", inputTags, "admin-a", "missing audit trail")
	// Mutating caller slice must not affect published event.
	inputTags[0] = "mutated"

	select {
	case ev := <-ch:
		require.Equal(t, AgentTagsRejected, ev.Type)
		require.Equal(t, "node-1", ev.NodeID)
		require.Equal(t, []string{"pii", "finance"}, ev.Tags)
		require.Equal(t, "admin-a", ev.Actor)
		require.Equal(t, "missing audit trail", ev.Reason)
		require.False(t, ev.Timestamp.IsZero())
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for AgentTagsRejected event with reason")
	}

	PublishAgentTagsRejected("node-2", []string{"ops"}, "admin-b")
	select {
	case ev := <-ch:
		require.Equal(t, AgentTagsRejected, ev.Type)
		require.Equal(t, "node-2", ev.NodeID)
		require.Equal(t, []string{"ops"}, ev.Tags)
		require.Equal(t, "admin-b", ev.Actor)
		require.Empty(t, ev.Reason)
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for AgentTagsRejected event without reason")
	}
}
