package nodelink

import (
	"net/http"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

type legacyExecutionEvents interface {
	GetExecutionEventBus() *events.ExecutionEventBus
}

type instanceEventStore struct {
	*poolStore
	bus *events.ExecutionEventBus
}

func (s *instanceEventStore) GetExecutionEventBus() *events.ExecutionEventBus { return s.bus }

func TestInstanceStoreWatchesTerminalsBeforeFirstRegistration(t *testing.T) {
	s := &instanceEventStore{poolStore: newPoolStore(), bus: events.NewExecutionEventBus()}
	h := &Hub{Agents: s, Sweep: time.Hour}
	h.init()
	t.Cleanup(h.Close)
	readyBoot(t, h, "boot-1")
	e := assign(t, h, s.poolStore, "exec-1", nil)
	s.bus.Publish(events.ExecutionEvent{
		AgentNodeID: e.AgentNodeID, ExecutionID: e.ExecutionID, Status: types.ExecutionStatusSucceeded,
	})
	require.Eventually(t, func() bool {
		h.poolMu.Lock()
		defer h.poolMu.Unlock()
		return h.pools[e.AgentNodeID].Instances[e.InstanceID].Inflight == 0
	}, time.Second, time.Millisecond)
}

// A legacy store may expose unrelated storage methods through an embedded
// interface without implementing the new instance persistence contract.
type legacyLinkStore struct {
	agents
	legacyExecutionEvents
}

func TestLegacyHubWithoutInstanceStoreDeliversByNode(t *testing.T) {
	for _, instance := range []string{"", "n1", "body-only"} {
		t.Run("instance="+instance, func(t *testing.T) {
			h, base := testHub(t, &Hub{
				Agents: &legacyLinkStore{agents: agents{"n1": true}},
				Router: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) }),
			})
			peer, _, err := dial(t, base, "n1", nil, instance)
			require.NoError(t, err)
			require.False(t, h.HasInstances("n1"))
			// Legacy execution records can carry the boot ID for restart cleanup.
			require.True(t, h.LiveInstanceFor("n1", instance, KindCancel))
			id := h.Deliver("n1", Delivery{InstanceID: instance, Kind: KindCancel, ExecutionID: "legacy-exec", Reason: "stopped"})
			frame := peer.readType(TDeliver)
			require.Equal(t, id, frame.ID)
			require.Equal(t, "legacy-exec", frame.Exec)
			peer.send(Frame{T: TAck, ID: id}, Ack{Outcome: OutcomeAccepted})
			require.Eventually(t, func() bool { return h.Pending("n1") == 0 }, time.Second, time.Millisecond)
		})
	}
}
