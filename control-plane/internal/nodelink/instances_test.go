package nodelink

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// Durable in-memory storage keeps these ownership tests independent of sockets
// and of SQLite build tags. The socket proof below uses the existing hub rig.
type poolStore struct {
	mu      sync.Mutex
	states  map[string]string
	records map[string]*types.Execution
}

func newPoolStore() *poolStore {
	return &poolStore{states: map[string]string{}, records: map[string]*types.Execution{}}
}
func (s *poolStore) GetAgent(_ context.Context, node string) (*types.AgentNode, error) {
	return &types.AgentNode{ID: node}, nil
}
func (s *poolStore) LoadNodeInstancePools(context.Context) (map[string]string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := map[string]string{}
	for k, v := range s.states {
		out[k] = v
	}
	return out, nil
}
func (s *poolStore) SaveNodeInstancePool(_ context.Context, node, state string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.states[node] = state
	return nil
}
func (s *poolStore) GetExecutionRecord(_ context.Context, id string) (*types.Execution, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if e := s.records[id]; e != nil {
		copy := *e
		return &copy, nil
	}
	return nil, nil
}
func (s *poolStore) UpdateExecutionRecord(_ context.Context, id string, update func(*types.Execution) (*types.Execution, error)) (*types.Execution, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	e, err := update(s.records[id])
	if err == nil && e != nil {
		s.records[id] = e
	}
	return e, err
}
func (s *poolStore) put(e *types.Execution) {
	s.mu.Lock()
	defer s.mu.Unlock()
	copy := *e
	s.records[e.ExecutionID] = &copy
}
func poolHub(t *testing.T, s *poolStore) *Hub {
	h := &Hub{Agents: s, Sweep: time.Hour}
	h.init()
	t.Cleanup(h.Close)
	h.Router = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/v1/nodes/") {
			w.WriteHeader(200)
			return
		}
		var body struct {
			Status, Error string
			Reason        string `json:"status_reason"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		var id string
		_, _ = fmt.Sscanf(r.URL.Path, "/api/v1/executions/%s", &id) // trim the status suffix
		id = id[:len(id)-len("/status")]
		_, err := s.UpdateExecutionRecord(r.Context(), id, func(e *types.Execution) (*types.Execution, error) {
			if e == nil {
				return nil, fmt.Errorf("missing")
			}
			e.Status = body.Status
			e.ErrorMessage = &body.Error
			e.StatusReason = &body.Reason
			return e, nil
		})
		if err != nil {
			w.WriteHeader(404)
			return
		}
		w.WriteHeader(200)
	})
	return h
}
func readyBoot(t *testing.T, h *Hub, id string) {
	t.Helper()
	require.NoError(t, h.RegisterInstance(context.Background(), &types.AgentNode{ID: "worker", InstanceID: id, Version: "1", BaseURL: "http://" + id + ".example"}))
	_, err := h.RenewInstance(context.Background(), "worker", id, "ready", time.Hour)
	require.NoError(t, err)
}
func assign(t *testing.T, h *Hub, s *poolStore, id string, parent *string) *types.Execution {
	t.Helper()
	e := &types.Execution{ExecutionID: id, RunID: "shared-run", AgentNodeID: "worker", Status: types.ExecutionStatusRunning, ParentExecutionID: parent}
	owner, _, err := h.AssignExecution(context.Background(), e)
	require.NoError(t, err)
	e.InstanceID = owner
	s.put(e)
	return e
}

func TestInstanceBuildAffinityDrainLossAndRestart(t *testing.T) {
	ctx := context.Background()
	s := newPoolStore()
	h := poolHub(t, s)
	readyBoot(t, h, "boot-1")
	readyBoot(t, h, "boot-2")
	a := assign(t, h, s, "build-a", nil)
	b := assign(t, h, s, "build-b", nil)
	require.Equal(t, "boot-1", a.InstanceID)
	require.Equal(t, "boot-2", b.InstanceID)
	child := assign(t, h, s, "child-a", &a.ExecutionID)
	require.Equal(t, a.InstanceID, child.InstanceID)
	require.Equal(t, a.InstanceID, h.ExecutionInstance(ctx, "worker", child.ExecutionID))
	// Callback transports (approval, steer and cancel) resolve the same durable assignment.
	for _, kind := range []string{KindCancel, KindSteer, KindHTTP} {
		id := h.Deliver("worker", Delivery{Kind: kind, ExecutionID: a.ExecutionID})
		h.mu.Lock()
		require.Equal(t, a.InstanceID, h.byID[id].d.InstanceID)
		h.mu.Unlock()
		h.settle(id, Outcome{Outcome: OutcomeAccepted})
	}
	h.poolMu.Lock()
	require.Equal(t, 2, h.pools["worker"].Instances[a.InstanceID].Inflight, "202 and delivery ACKs do not release executions")
	h.poolMu.Unlock()
	phase, err := h.RenewInstance(ctx, "worker", a.InstanceID, "draining", time.Hour)
	require.NoError(t, err)
	require.Equal(t, "ready", phase, "sibling remains available")
	require.Equal(t, a.InstanceID, assign(t, h, s, "grandchild-a", &child.ExecutionID).InstanceID)
	require.Equal(t, b.InstanceID, assign(t, h, s, "build-c", nil).InstanceID)
	// A factory execution can parent several independent builds in the same run.
	factory := &types.Execution{ExecutionID: "factory", AgentNodeID: "factory", RunID: "shared-run", Status: types.ExecutionStatusRunning}
	s.put(factory)
	require.Equal(t, b.InstanceID, assign(t, h, s, "independent", &factory.ExecutionID).InstanceID)
	// The entire pool is recovered on a new control plane, including drain state.
	h2 := poolHub(t, s)
	require.Equal(t, a.InstanceID, assign(t, h2, s, "after-restart", &a.ExecutionID).InstanceID)
	h2.poolMu.Lock()
	require.True(t, h2.pools["worker"].Instances[a.InstanceID].Draining)
	h2.pools["worker"].Instances[a.InstanceID].DisconnectedAt = time.Now().Add(-h2.PongWait - time.Second)
	h2.poolMu.Unlock()
	h2.expireInstances()
	for _, id := range []string{a.ExecutionID, child.ExecutionID, "grandchild-a", "after-restart"} {
		e, err := s.GetExecutionRecord(ctx, id)
		require.NoError(t, err)
		require.Equal(t, types.ExecutionStatusFailed, e.Status)
		require.Contains(t, *e.ErrorMessage, "node instance lost")
	}
	live, err := s.GetExecutionRecord(ctx, b.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusRunning, live.Status)
	require.ErrorContains(t, h2.CheckInstance("worker", a.InstanceID), "node instance lost")
	require.NoError(t, h2.CheckInstance("worker", b.InstanceID))
	_, err = h2.RenewInstance(ctx, "worker", a.InstanceID, "ready", time.Hour)
	require.ErrorContains(t, err, "node instance lost")
	_, _, err = h2.AssignExecution(ctx, &types.Execution{ExecutionID: "late-child", AgentNodeID: "worker", ParentExecutionID: &a.ExecutionID})
	require.ErrorContains(t, err, "terminal")
}
func TestInstanceReservationsAreAtomicAndTerminalCountsReconcile(t *testing.T) {
	s := newPoolStore()
	h := poolHub(t, s)
	readyBoot(t, h, "boot-1")
	readyBoot(t, h, "boot-2")
	var wg sync.WaitGroup
	for n := 0; n < 40; n++ {
		wg.Add(1)
		go func(n int) { defer wg.Done(); assign(t, h, s, fmt.Sprintf("build-%02d", n), nil) }(n)
	}
	wg.Wait()
	h.poolMu.Lock()
	require.Equal(t, 20, h.pools["worker"].Instances["boot-1"].Inflight)
	require.Equal(t, 20, h.pools["worker"].Instances["boot-2"].Inflight)
	h.poolMu.Unlock()
	e, _ := s.GetExecutionRecord(context.Background(), "build-00")
	e.Status = types.ExecutionStatusSucceeded
	s.put(e)
	next := assign(t, h, s, "after-terminal", nil)
	require.Equal(t, e.InstanceID, next.InstanceID, "terminal reservation is released before the next choice")
}
func TestInstanceLegacyAndContractCompatibility(t *testing.T) {
	ctx := context.Background()
	s := newPoolStore()
	h := poolHub(t, s)
	for _, id := range []string{"", "worker"} {
		require.NoError(t, h.RegisterInstance(ctx, &types.AgentNode{ID: "worker", InstanceID: id}))
		got, _, err := h.AssignExecution(ctx, &types.Execution{ExecutionID: "legacy", AgentNodeID: "worker", InstanceID: id})
		require.NoError(t, err)
		require.Equal(t, id, got)
	}
	readyBoot(t, h, "boot-1")
	require.ErrorContains(t, h.RegisterInstance(ctx, &types.AgentNode{ID: "worker", InstanceID: "boot-2", Version: "2"}), "same version and capabilities")
	require.ErrorContains(t, h.RegisterInstance(ctx, &types.AgentNode{ID: "worker", InstanceID: "boot-2", Version: "1", Reasoners: []types.ReasonerDefinition{{ID: "different"}}}), "same version and capabilities")
	require.NoError(t, h.RegisterInstance(ctx, &types.AgentNode{ID: "worker", InstanceID: "boot-2", Version: "1"}))
}

func TestInstanceSocketReconnectKeepsAssignedDeliveriesAndSibling(t *testing.T) {
	r := newRig(t, t.TempDir())
	ctx := context.Background()
	deliveries := make(chan string, 32)
	serve := func(boot string) func(Frame, DeliverBody) *Ack {
		return func(f Frame, d DeliverBody) *Ack {
			deliveries <- boot + ":" + f.Exec
			return &Ack{Outcome: OutcomeAccepted}
		}
	}
	first := r.dial("worker", []string{KindDispatch, KindCancel}, nil, "boot-1")
	r.dial("worker", []string{KindDispatch, KindCancel}, serve("boot-2"), "boot-2")
	a := &types.Execution{ExecutionID: "a", AgentNodeID: "worker", Status: types.ExecutionStatusRunning}
	a.InstanceID, _, _ = r.hub.AssignExecution(ctx, a)
	require.Equal(t, "boot-1", a.InstanceID)
	require.NoError(t, r.store.CreateExecutionRecord(ctx, a))
	b := &types.Execution{ExecutionID: "b", AgentNodeID: "worker", Status: types.ExecutionStatusRunning}
	b.InstanceID, _, _ = r.hub.AssignExecution(ctx, b)
	require.Equal(t, "boot-2", b.InstanceID)
	require.NoError(t, r.store.CreateExecutionRecord(ctx, b))
	// ACK lost on the original socket: only boot-1's replacement gets the same id.
	id := r.hub.Deliver("worker", Delivery{Kind: KindDispatch, ExecutionID: a.ExecutionID})
	require.Equal(t, id, first.next(TDeliver).ID)
	replacement := r.dial("worker", []string{KindDispatch, KindCancel}, nil, "boot-1")
	f := replacement.next(TDeliver)
	require.Equal(t, id, f.ID)
	replacement.send(Frame{T: TAck, ID: id}, Ack{Outcome: OutcomeAccepted})
	r.hub.Deliver("worker", Delivery{Kind: KindCancel, ExecutionID: b.ExecutionID})
	select {
	case got := <-deliveries:
		require.Equal(t, "boot-2:b", got)
	case <-time.After(time.Second):
		t.Fatal("sibling lost its connection")
	}
	require.Eventually(t, func() bool { return r.hub.Pending("worker") == 0 }, time.Second, time.Millisecond)
}

func TestInstancePipeKeepsMultipleSubscribersForOneOwner(t *testing.T) {
	r := newRig(t, t.TempDir())
	r.run("run", "codeaf-factory", [2]string{"exec", ""})
	one := r.dial("codeaf-factory", nil, nil, "factory-1")
	two := r.dial("codeaf-factory", nil, nil, "factory-2")
	require.Equal(t, 200, one.call(Frame{T: TSubscribe}, Subscribe{}).Code)
	require.Equal(t, 200, two.call(Frame{T: TSubscribe}, Subscribe{}).Code)
	worker := r.dial("worker", []string{KindHTTP}, nil)
	require.Equal(t, 200, worker.call(Frame{T: TEntries, Exec: "exec"}, EntriesUp{Entries: entries(1, 2, 3)}).Code)
	for _, p := range []*peer{one, two} {
		got := p.collect(map[string]int64{"exec": 3}, 30*time.Millisecond)
		require.Equal(t, []int64{1, 2, 3}, got["exec"])
	}
}

func TestInstancePipeWaitsForBothSubscriberAcknowledgments(t *testing.T) {
	r := newRig(t, t.TempDir())
	r.run("run", "codeaf-factory", [2]string{"exec", ""})
	one := r.dial("codeaf-factory", nil, nil, "factory-1")
	two := r.dial("codeaf-factory", nil, nil, "factory-2")
	one.call(Frame{T: TSubscribe}, Subscribe{})
	two.call(Frame{T: TSubscribe}, Subscribe{})
	worker := r.dial("worker", []string{KindHTTP}, nil)
	worker.call(Frame{T: TEntries, Exec: "exec"}, EntriesUp{Entries: entries(1, 2, 3)})
	one.collect(map[string]int64{"exec": 3}, time.Millisecond)
	require.Zero(t, one.call(Frame{T: TEntriesAck, Exec: "exec"}, EntriesAck{Through: 3}).Dropped)
	require.EqualValues(t, 3, r.held("exec"), "one subscriber cannot delete another's unread transcript")
	two.collect(map[string]int64{"exec": 3}, time.Millisecond)
	require.EqualValues(t, 3, two.call(Frame{T: TEntriesAck, Exec: "exec"}, EntriesAck{Through: 3}).Dropped)
}

func TestInstanceExpiredHeartbeatCannotRenewOwnership(t *testing.T) {
	s := newPoolStore()
	h := poolHub(t, s)
	readyBoot(t, h, "boot-1")
	expired := time.Now().Add(-time.Second)
	h.poolMu.Lock()
	h.pools["worker"].Instances["boot-1"].LeaseExpiry = expired
	h.poolMu.Unlock()
	code, message := h.lease(&link{node: "worker", instance: "boot-1"}, nil, nil)
	require.Equal(t, 409, code)
	require.Contains(t, message, "node instance lost")
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	require.Equal(t, expired, h.pools["worker"].Instances["boot-1"].LeaseExpiry)
}

func TestInstanceHardKilledBootDoesNotLockOutReplacement(t *testing.T) {
	ctx := context.Background()
	s := newPoolStore()
	h := poolHub(t, s)
	readyBoot(t, h, "old")
	a := assign(t, h, s, "old-build", nil)
	require.Equal(t, "old", a.InstanceID)
	// The old boot had a link that vanished with the process; its lease is unexpired.
	h.poolMu.Lock()
	h.pools["worker"].Instances["old"].HasLink = true
	h.poolMu.Unlock()
	require.NoError(t, h.RegisterInstance(ctx, &types.AgentNode{ID: "worker", InstanceID: "new", Version: "2"}))
	h.poolMu.Lock()
	require.True(t, h.pools["worker"].Instances["old"].Lost)
	require.False(t, h.pools["worker"].Instances["old"].Ready)
	h.poolMu.Unlock()
	h.expireInstances()
	e, err := s.GetExecutionRecord(ctx, "old-build")
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusFailed, e.Status)
	require.ErrorContains(t, h.CheckInstance("worker", "old"), "node instance lost")
}

func TestInstanceLiveBootsKeepTheContractCheck(t *testing.T) {
	ctx := context.Background()
	h := poolHub(t, newPoolStore())
	readyBoot(t, h, "live")
	h.poolMu.Lock()
	h.pools["worker"].Instances["live"].HasLink = true
	h.poolMu.Unlock()
	h.mu.Lock()
	h.links[instanceKey("worker", "live")] = &link{}
	h.mu.Unlock()
	t.Cleanup(func() { h.mu.Lock(); delete(h.links, instanceKey("worker", "live")); h.mu.Unlock() })
	require.ErrorContains(t, h.RegisterInstance(ctx, &types.AgentNode{ID: "worker", InstanceID: "other", Version: "2"}), "same version and capabilities")
	h.poolMu.Lock()
	require.False(t, h.pools["worker"].Instances["live"].Lost)
	h.poolMu.Unlock()
}

func TestInstanceAssignFailuresAreTyped(t *testing.T) {
	ctx := context.Background()
	s := newPoolStore()
	h := poolHub(t, s)
	readyBoot(t, h, "boot")
	_, err := h.RenewInstance(ctx, "worker", "boot", "draining", time.Hour)
	require.NoError(t, err)
	_, _, err = h.AssignExecution(ctx, &types.Execution{ExecutionID: "x", AgentNodeID: "worker"})
	require.Equal(t, http.StatusServiceUnavailable, CodeOf(err))
	reason := "node_instance_lost"
	parent := &types.Execution{ExecutionID: "p", AgentNodeID: "worker", Status: types.ExecutionStatusFailed, StatusReason: &reason}
	s.put(parent)
	_, _, err = h.AssignExecution(ctx, &types.Execution{ExecutionID: "y", AgentNodeID: "worker", ParentExecutionID: &parent.ExecutionID})
	require.Equal(t, http.StatusConflict, CodeOf(err))
	// A build pinned to an instance that is now lost answers 409.
	readyBoot(t, h, "boot2")
	root := assign(t, h, s, "root", nil)
	h.poolMu.Lock()
	h.pools["worker"].Instances[root.InstanceID].Lost = true
	h.poolMu.Unlock()
	_, _, err = h.AssignExecution(ctx, &types.Execution{ExecutionID: "z", AgentNodeID: "worker", ParentExecutionID: &root.ExecutionID})
	require.Equal(t, http.StatusConflict, CodeOf(err))
}

func TestInstanceAffinityAndLostInstancesArePruned(t *testing.T) {
	ctx := context.Background()
	s := newPoolStore()
	h := poolHub(t, s)
	readyBoot(t, h, "a")
	readyBoot(t, h, "b")
	affinity := func() int {
		h.poolMu.Lock()
		defer h.poolMu.Unlock()
		return len(h.pools["worker"].Affinity)
	}
	// ReleaseAssignment path.
	r1 := assign(t, h, s, "r1", nil)
	require.Equal(t, 1, affinity())
	h.ReleaseAssignment(ctx, "worker", r1.ExecutionID)
	require.Equal(t, 0, affinity())
	// Reconcile path: a terminal root is dropped on the next assignment.
	r2 := assign(t, h, s, "r2", nil)
	r2.Status = types.ExecutionStatusSucceeded
	s.put(r2)
	assign(t, h, s, "r3", nil)
	require.Equal(t, 1, affinity())
	// Lost instances go once unreferenced and past retention.
	h.poolMu.Lock()
	p := h.pools["worker"]
	p.Instances["a"].Lost = true
	p.Instances["a"].LostAt = time.Now().Add(-2 * lostInstanceRetention)
	p.Instances["b"].Lost = true
	p.Instances["b"].LostAt = time.Now()
	h.poolMu.Unlock()
	h.expireInstances() // fails r3 on its lost owner and releases its reservation
	h.expireInstances()
	h.poolMu.Lock()
	_, aKept := p.Instances["a"]
	_, bKept := p.Instances["b"]
	h.poolMu.Unlock()
	require.False(t, aKept, "unreferenced old lost instance is dropped")
	h.poolMu.Lock()
	require.Equal(t, 0, len(p.Affinity), "failed root's affinity is released")
	h.poolMu.Unlock()
	require.True(t, bKept, "recently lost instance is kept")
}

func TestHubHasReadyInstanceAndStartingAggregate(t *testing.T) {
	ctx := context.Background()
	s := newPoolStore()
	h := poolHub(t, s)

	require.False(t, h.HasReadyInstance("unknown"))

	require.NoError(t, h.RegisterInstance(ctx, &types.AgentNode{
		ID:         "worker",
		Version:    "1",
		InstanceID: "boot-1",
		BaseURL:    "http://boot-1.example",
	}))
	require.True(t, h.HasInstances("worker"))
	require.False(t, h.HasReadyInstance("worker"))

	// Starting and degraded heartbeats keep the boot live without reporting offline.
	agg, err := h.RenewInstance(ctx, "worker", "boot-1", "starting", time.Hour)
	require.NoError(t, err)
	require.Equal(t, "starting", agg)
	require.False(t, h.HasReadyInstance("worker"))

	agg, err = h.RenewInstance(ctx, "worker", "boot-1", "degraded", time.Hour)
	require.NoError(t, err)
	require.Equal(t, "degraded", agg)
	require.False(t, h.HasReadyInstance("worker"))

	// Becoming ready flips aggregate and HasReadyInstance.
	agg, err = h.RenewInstance(ctx, "worker", "boot-1", "ready", time.Hour)
	require.NoError(t, err)
	require.Equal(t, "ready", agg)
	require.True(t, h.HasReadyInstance("worker"))

	// A linked instance without an active link is not ready for dispatch.
	h.poolMu.Lock()
	h.pools["worker"].Instances["boot-1"].HasLink = true
	h.poolMu.Unlock()
	require.False(t, h.HasReadyInstance("worker"))

	// Restore HTTP-only mode and verify draining / offline transitions.
	h.poolMu.Lock()
	h.pools["worker"].Instances["boot-1"].HasLink = false
	h.poolMu.Unlock()
	require.True(t, h.HasReadyInstance("worker"))

	agg, err = h.RenewInstance(ctx, "worker", "boot-1", "draining", time.Hour)
	require.NoError(t, err)
	require.Equal(t, "ready", agg)
	require.False(t, h.HasReadyInstance("worker"))

	agg, err = h.RenewInstance(ctx, "worker", "boot-1", "offline", time.Hour)
	require.NoError(t, err)
	require.Equal(t, "offline", agg)
	require.False(t, h.HasReadyInstance("worker"))
}
