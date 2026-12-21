package events

import (
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// With event buses full, the call path is not blocked and drops are counted.
func TestNewEventBuses_FullChannelNonBlockingAndCountsDrops(t *testing.T) {
	t.Run("access event bus", func(t *testing.T) {
		bus := NewEventBus[AccessEvent]()
		ch := bus.Subscribe("slow-access-sub")
		defer bus.Unsubscribe("slow-access-sub")

		done := make(chan struct{})
		go func() {
			for i := 0; i < 250; i++ {
				bus.Publish(AccessEvent{
					Type:     AccessDecision,
					Decision: "allow",
				})
			}
			close(done)
		}()

		select {
		case <-done:
		case <-time.After(500 * time.Millisecond):
			t.Fatal("access event bus blocked when subscriber channel was full")
		}

		require.Equal(t, int64(150), bus.DroppedCount())
		require.Len(t, ch, 100)
	})

	t.Run("identity event bus", func(t *testing.T) {
		bus := NewEventBus[IdentityEvent]()
		ch := bus.Subscribe("slow-identity-sub")
		defer bus.Unsubscribe("slow-identity-sub")

		done := make(chan struct{})
		go func() {
			for i := 0; i < 150; i++ {
				bus.Publish(IdentityEvent{
					Type:   AgentTagsApproved,
					NodeID: "node-1",
				})
			}
			close(done)
		}()

		select {
		case <-done:
		case <-time.After(500 * time.Millisecond):
			t.Fatal("identity event bus blocked when subscriber channel was full")
		}

		require.Equal(t, int64(50), bus.DroppedCount())
		require.Len(t, ch, 100)
	})

	t.Run("credential event bus", func(t *testing.T) {
		bus := NewEventBus[CredentialEvent]()
		ch := bus.Subscribe("slow-cred-sub")
		defer bus.Unsubscribe("slow-cred-sub")

		done := make(chan struct{})
		go func() {
			for i := 0; i < 140; i++ {
				bus.Publish(CredentialEvent{
					Type: ExecutionCredentialIssued,
					VCID: "vc-1",
				})
			}
			close(done)
		}()

		select {
		case <-done:
		case <-time.After(500 * time.Millisecond):
			t.Fatal("credential event bus blocked when subscriber channel was full")
		}

		require.Equal(t, int64(40), bus.DroppedCount())
		require.Len(t, ch, 100)
	})
}

// Publishing to global buses with a full subscriber does not block.
func TestGlobalNewEventBuses_FullSubscriberDoesNotBlock(t *testing.T) {
	accessSub := GlobalAccessEventBus.Subscribe("full-access-sub")
	defer GlobalAccessEventBus.Unsubscribe("full-access-sub")
	identitySub := GlobalIdentityEventBus.Subscribe("full-identity-sub")
	defer GlobalIdentityEventBus.Unsubscribe("full-identity-sub")
	credSub := GlobalCredentialEventBus.Subscribe("full-cred-sub")
	defer GlobalCredentialEventBus.Unsubscribe("full-cred-sub")

	beforeAccessDrops := GlobalAccessEventBus.DroppedCount()
	beforeIdentityDrops := GlobalIdentityEventBus.DroppedCount()
	beforeCredDrops := GlobalCredentialEventBus.DroppedCount()

	done := make(chan struct{})
	go func() {
		for i := 0; i < 120; i++ {
			PublishAccessDecision(AccessEvent{Decision: "allow", TargetNodeID: "n1"})
			PublishAgentTagsApproved("n1", []string{"t1"}, "admin")
			PublishExecutionCredentialIssued("vc-1", "exec-1", "wf-1", "did:key:i", "did:key:s", time.Now().UTC())
		}
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("global event bus publish blocked on full channels")
	}

	require.GreaterOrEqual(t, GlobalAccessEventBus.DroppedCount()-beforeAccessDrops, int64(20))
	require.GreaterOrEqual(t, GlobalIdentityEventBus.DroppedCount()-beforeIdentityDrops, int64(20))
	require.GreaterOrEqual(t, GlobalCredentialEventBus.DroppedCount()-beforeCredDrops, int64(20))
	require.Len(t, accessSub, 100)
	require.Len(t, identitySub, 100)
	require.Len(t, credSub, 100)
}

// The access_decision event truncates reason and constraint actual strings to 1024 bytes with trailing "…".
func TestPublishAccessDecision_TruncatesOversizedStrings(t *testing.T) {
	ch := GlobalAccessEventBus.Subscribe(t.Name())
	defer GlobalAccessEventBus.Unsubscribe(t.Name())

	// ASCII strings > 1024 bytes
	longReason := strings.Repeat("r", 2048)
	longActual := strings.Repeat("a", 2048)
	fc := &types.FailedConstraint{
		Param:    "query",
		Operator: "==",
		Expected: "safe",
		Actual:   longActual,
	}

	PublishAccessDecision(AccessEvent{
		Decision:         "deny",
		Reason:           longReason,
		FailedConstraint: fc,
	})

	ev := <-ch
	require.LessOrEqual(t, len(ev.Reason), MaxAccessEventStringBytes)
	require.True(t, strings.HasSuffix(ev.Reason, "…"))
	require.True(t, utf8.ValidString(ev.Reason))

	require.NotNil(t, ev.FailedConstraint)
	actualStr, ok := ev.FailedConstraint.Actual.(string)
	require.True(t, ok)
	require.LessOrEqual(t, len(actualStr), MaxAccessEventStringBytes)
	require.True(t, strings.HasSuffix(actualStr, "…"))
	require.True(t, utf8.ValidString(actualStr))
	// Caller's FailedConstraint must not be mutated
	require.Equal(t, 2048, len(fc.Actual.(string)))

	// Multi-byte UTF-8 truncation preserves valid UTF-8 boundary
	multiByte := strings.Repeat("é", 700) // 1400 bytes
	PublishAccessDecision(AccessEvent{
		Decision: "deny",
		Reason:   multiByte,
		FailedConstraint: &types.FailedConstraint{
			Param:    "limit",
			Operator: "<=",
			Expected: 100,
			Actual:   500, // non-string actual stays numeric
		},
	})

	ev2 := <-ch
	require.LessOrEqual(t, len(ev2.Reason), MaxAccessEventStringBytes)
	require.True(t, strings.HasSuffix(ev2.Reason, "…"))
	require.True(t, utf8.ValidString(ev2.Reason))
	require.Equal(t, 500, ev2.FailedConstraint.Actual)

	// Strings <= 1024 bytes are untouched
	exact := strings.Repeat("x", MaxAccessEventStringBytes)
	PublishAccessDecision(AccessEvent{
		Decision: "allow",
		Reason:   exact,
	})
	ev3 := <-ch
	require.Equal(t, exact, ev3.Reason)
}

func TestEventBus_SubscribeWithBufferAndExecutionDroppedCount(t *testing.T) {
	accessBus := NewEventBus[AccessEvent]()
	ch := accessBus.SubscribeWithBuffer("sub-1", 250)
	defer accessBus.Unsubscribe("sub-1")
	require.Equal(t, 250, cap(ch))

	execBus := NewExecutionEventBus()
	execCh := execBus.SubscribeWithBuffer("exec-sub", 16)
	defer execBus.Unsubscribe("exec-sub")
	require.Equal(t, 16, cap(execCh))

	for i := 0; i < 25; i++ {
		execBus.Publish(ExecutionEvent{Type: ExecutionStarted, ExecutionID: "e"})
	}
	require.Equal(t, int64(9), execBus.DroppedCount())
	require.Len(t, execCh, 16)

	nodeBus := NewNodeEventBus()
	nodeCh := nodeBus.SubscribeWithBuffer("node-sub", 32)
	defer nodeBus.Unsubscribe("node-sub")
	require.Equal(t, 32, cap(nodeCh))

	reasonerBus := NewReasonerEventBus()
	reasonerCh := reasonerBus.SubscribeWithBuffer("reasoner-sub", 64)
	defer reasonerBus.Unsubscribe("reasoner-sub")
	require.Equal(t, 64, cap(reasonerCh))
}

// SubscribeWithBuffer with a non-positive size must fall back to the default
// buffer rather than fail or produce an unbuffered channel.
func TestSubscribeWithBuffer_NonPositiveSizeFallsBackToDefault(t *testing.T) {
	for _, size := range []int{0, -1, -100} {
		generic := NewEventBus[AccessEvent]()
		genericCh := generic.SubscribeWithBuffer("generic", size)
		require.Equal(t, 100, cap(genericCh), "EventBus size %d", size)

		execBus := NewExecutionEventBus()
		execCh := execBus.SubscribeWithBuffer("exec", size)
		require.Equal(t, 100, cap(execCh), "ExecutionEventBus size %d", size)

		nodeBus := NewNodeEventBus()
		nodeCh := nodeBus.SubscribeWithBuffer("node", size)
		require.Equal(t, 100, cap(nodeCh), "NodeEventBus size %d", size)

		reasonerBus := NewReasonerEventBus()
		reasonerCh := reasonerBus.SubscribeWithBuffer("reasoner", size)
		require.Equal(t, 100, cap(reasonerCh), "ReasonerEventBus size %d", size)

		// The fallback channel is a real, usable subscriber: it receives and
		// buffers up to its capacity without a reader.
		for i := 0; i < 100; i++ {
			execBus.Publish(ExecutionEvent{Type: ExecutionStarted, ExecutionID: "e"})
		}
		require.Len(t, execCh, 100)
		require.Equal(t, int64(0), execBus.DroppedCount())
		execBus.Publish(ExecutionEvent{Type: ExecutionStarted, ExecutionID: "overflow"})
		require.Equal(t, int64(1), execBus.DroppedCount())
	}
}

// SubscribeWithBuffer on the generic bus must follow the bus's own default when
// it differs from the package-wide 100.
func TestSubscribeWithBuffer_GenericBusUsesOwnDefault(t *testing.T) {
	bus := NewEventBus[int]()
	bus.bufferSize = 7
	ch := bus.SubscribeWithBuffer("sub", 0)
	require.Equal(t, 7, cap(ch))
	require.Equal(t, 1, bus.SubscriberCount())
	bus.Unsubscribe("sub")
}
