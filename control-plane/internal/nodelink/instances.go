package nodelink

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

type instanceStore interface {
	LoadNodeInstancePools(context.Context) (map[string]string, error)
	SaveNodeInstancePool(context.Context, string, string) error
}
type executionStore interface {
	GetExecutionRecord(context.Context, string) (*types.Execution, error)
	UpdateExecutionRecord(context.Context, string, func(*types.Execution) (*types.Execution, error)) (*types.Execution, error)
}

// Instance is a boot's ownership lease. Link connections themselves are transient.
type Instance struct {
	ID             string    `json:"instance_id"`
	HasLink        bool      `json:"has_link"`
	LinkID         string    `json:"link_id,omitempty"`
	Endpoint       string    `json:"endpoint"`
	Ready          bool      `json:"ready"`
	Draining       bool      `json:"draining"`
	Lost           bool      `json:"lost"`
	LostAt         time.Time `json:"lost_at,omitempty"`
	LeaseExpiry    time.Time `json:"lease_expiry"`
	DisconnectedAt time.Time `json:"disconnected_at,omitempty"`
	Inflight       int       `json:"inflight"`
}
type instancePool struct {
	Instances  map[string]*Instance `json:"instances"`
	Affinity   map[string]string    `json:"affinity"`
	Executions map[string]string    `json:"executions"`
	Contract   string               `json:"contract"`
	Turn       uint64               `json:"turn"`
}

// lostInstanceRetention bounds how long a Lost instance stays in the pool after
// nothing references it any more.
const lostInstanceRetention = 10 * time.Minute

func instanceKey(node, instance string) string {
	if instance == "" || instance == node {
		return node
	}
	return node + "\x00" + instance
}
func (h *Hub) savePool(ctx context.Context, node string) error {
	if s, ok := h.Agents.(instanceStore); ok {
		raw, err := json.Marshal(h.pools[node])
		if err != nil {
			return err
		}
		return s.SaveNodeInstancePool(ctx, node, string(raw))
	}
	return nil
}
func (h *Hub) loadPools() {
	h.pools = map[string]*instancePool{}
	if s, ok := h.Agents.(instanceStore); ok {
		rows, err := s.LoadNodeInstancePools(context.Background())
		if err != nil {
			h.poolErr = err
			return
		}
		for node, raw := range rows {
			var p instancePool
			if err := json.Unmarshal([]byte(raw), &p); err != nil {
				h.poolErr = err
				return
			}
			h.pools[node] = &p
			if store, ok := h.Agents.(executionStore); ok {
				for _, i := range p.Instances {
					i.Inflight = 0
				}
				for id, owner := range p.Executions {
					e, err := store.GetExecutionRecord(context.Background(), id)
					if err != nil {
						h.poolErr = err
						return
					}
					if e == nil || types.IsTerminalExecutionStatus(string(e.Status)) {
						delete(p.Executions, id)
					} else if i := p.Instances[owner]; i != nil {
						i.Inflight++
					}
				}
			}
			// A server restart grants the existing reconnect allowance, without
			// changing durable build affinity or resurrecting an expired boot.
			for _, i := range p.Instances {
				if !i.Lost && i.HasLink && i.DisconnectedAt.IsZero() {
					i.DisconnectedAt = time.Now()
				}
			}
		}
	}
}
func (h *Hub) pool(node string) *instancePool {
	p := h.pools[node]
	if p == nil {
		p = &instancePool{Instances: map[string]*Instance{}, Affinity: map[string]string{}, Executions: map[string]string{}}
		h.pools[node] = p
	}
	return p
}

// RegisterInstance does not infer that a sibling is dead. Legacy registrations
// continue to use the single node slot.
func (h *Hub) RegisterInstance(ctx context.Context, a *types.AgentNode) error {
	if a.InstanceID == "" || a.InstanceID == a.ID {
		return nil
	}
	h.init()
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	if h.poolErr != nil {
		return h.poolErr
	}
	p := h.pool(a.ID)
	contract, err := instanceContract(a)
	if err != nil {
		return err
	}
	if p.Contract != "" && contract != p.Contract {
		// The contract is enforced only between boots that are both alive. A boot
		// whose link is gone or whose lease ran out (a hard kill) cannot lock out
		// its replacement: it is superseded and marked Lost, and its executions
		// are failed by the next expiry pass.
		var live, dead []*Instance
		for id, i := range p.Instances {
			if id == a.InstanceID || i.Lost {
				continue
			}
			if h.instanceAlive(a.ID, id, i) {
				live = append(live, i)
			} else {
				dead = append(dead, i)
			}
		}
		if len(live) > 0 {
			return fmt.Errorf("node instances must register the same version and capabilities")
		}
		for _, i := range dead {
			i.Lost, i.Ready, i.LostAt = true, false, time.Now()
		}
	}
	p.Contract = contract
	i := p.Instances[a.InstanceID]
	if i == nil {
		i = &Instance{ID: a.InstanceID, Endpoint: a.BaseURL, LeaseExpiry: time.Now().Add(h.PongWait)}
		p.Instances[i.ID] = i
	}
	i.Endpoint = a.BaseURL
	if i.Lost {
		return fmt.Errorf("node instance lost; restart the process with a new boot id")
	}
	return h.savePool(ctx, a.ID)
}

// instanceAlive reports whether a boot can currently be reached: its lease is
// unexpired and, when it joined over a link, the hub holds a connected link for
// it. Caller holds poolMu.
func (h *Hub) instanceAlive(node, id string, i *Instance) bool {
	if i.Lost || !time.Now().Before(i.LeaseExpiry) || !i.DisconnectedAt.IsZero() {
		return false
	}
	if i.HasLink {
		h.mu.Lock()
		linked := h.links[instanceKey(node, id)] != nil
		h.mu.Unlock()
		return linked
	}
	return true
}

// RenewInstance preserves draining across heartbeats and reconnects. Aggregate
// phase is ready whenever any unexpired sibling is ready.
func (h *Hub) RenewInstance(ctx context.Context, node, id, phase string, ttl time.Duration) (string, error) {
	h.init()
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	if h.poolErr != nil || ctx.Err() != nil {
		return "", refuse(http.StatusServiceUnavailable, "instance pool unavailable")
	}
	p := h.pools[node]
	if p == nil || p.Instances[id] == nil {
		if id != "" && id != node {
			return "", refuse(http.StatusConflict, "node instance is not registered")
		}
		return phase, nil
	}
	i := p.Instances[id]
	if i.Lost || time.Now().After(i.LeaseExpiry) {
		return "", refuse(http.StatusConflict, "node instance lost")
	}
	previous := *i
	switch phase {
	case "draining":
		i.Draining = true
	case "stopped", "offline":
		i.Ready = false
		i.Lost = true
	case "ready":
		i.Ready = true
	case "":
	case "starting", "degraded":
		i.Ready = false
	default:
		return "", refuse(http.StatusBadRequest, "unsupported instance phase: "+phase)
	}
	i.LeaseExpiry = time.Now().Add(ttl)
	if err := h.savePool(ctx, node); err != nil {
		// A failed drain or final heartbeat must also be safe to retry.
		*i = previous
		return "", refuse(http.StatusServiceUnavailable, "could not persist instance lease")
	}
	aggregate := "offline"
	hasLive := false
	now := time.Now()
	for _, s := range p.Instances {
		if !s.Lost && now.Before(s.LeaseExpiry) {
			if s.Ready {
				aggregate = "ready"
				break
			}
			hasLive = true
		}
	}
	if aggregate != "ready" && hasLive {
		if phase == "degraded" {
			aggregate = "degraded"
		} else {
			aggregate = "starting"
		}
	}
	return aggregate, nil
}

// AssignExecution reserves before delivery. Root execution IDs, rather than
// run IDs, allow multiple independent builds in a caller's run.
func (h *Hub) AssignExecution(ctx context.Context, e *types.Execution) (string, string, error) {
	h.init()
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	if h.poolErr != nil {
		return "", "", h.poolErr
	}
	p := h.pools[e.AgentNodeID]
	if p == nil || len(p.Instances) == 0 {
		return e.InstanceID, "", nil
	}
	root := e.ExecutionID
	store, ok := h.Agents.(executionStore)
	if e.ParentExecutionID != nil {
		if !ok {
			return "", "", fmt.Errorf("instance affinity requires execution storage")
		}
		id := *e.ParentExecutionID
		seen := map[string]bool{}
		for id != "" {
			if seen[id] {
				return "", "", fmt.Errorf("execution parent cycle")
			}
			seen[id] = true
			parent, err := store.GetExecutionRecord(ctx, id)
			if err != nil || parent == nil {
				return "", "", fmt.Errorf("load build ancestor %s: %v", id, err)
			}
			if parent.StatusReason != nil && *parent.StatusReason == "node_instance_lost" {
				return "", "", refuse(http.StatusConflict, fmt.Sprintf("build ancestor %s is terminal", id))
			}
			if parent.AgentNodeID == e.AgentNodeID {
				root = parent.ExecutionID
			}
			if parent.ParentExecutionID == nil {
				break
			}
			id = *parent.ParentExecutionID
		}
	}
	// Reconcile terminal transitions, including cancel and synchronous completion.
	// A 202 acknowledges transport only and never releases this reservation.
	if err := h.reconcile(ctx, p); err != nil {
		return "", "", err
	}

	chosen := p.Affinity[root]
	if chosen == "" {
		var candidates []string
		min := int(^uint(0) >> 1)
		for id, i := range p.Instances {
			if i.HasLink {
				h.mu.Lock()
				linked := h.links[instanceKey(e.AgentNodeID, id)] != nil
				h.mu.Unlock()
				if !linked {
					continue
				}
			}
			if i.Lost || !i.Ready || i.Draining || !i.DisconnectedAt.IsZero() || time.Now().After(i.LeaseExpiry) {
				continue
			}
			if i.Inflight < min {
				min = i.Inflight
				candidates = nil
			}
			if i.Inflight == min {
				candidates = append(candidates, id)
			}
		}
		if len(candidates) == 0 {
			return "", "", refuse(http.StatusServiceUnavailable, fmt.Sprintf("no healthy ready node instance for %s", e.AgentNodeID))
		}
		sort.Strings(candidates)
		chosen = candidates[p.Turn%uint64(len(candidates))]
		p.Turn++
		p.Affinity[root] = chosen
	}
	i := p.Instances[chosen]
	if i == nil || i.Lost || time.Now().After(i.LeaseExpiry) {
		return "", "", refuse(http.StatusConflict, fmt.Sprintf("node instance lost: %s", chosen))
	}
	if _, exists := p.Executions[e.ExecutionID]; !exists {
		p.Executions[e.ExecutionID] = chosen
		i.Inflight++
	}
	if err := h.savePool(ctx, e.AgentNodeID); err != nil {
		delete(p.Executions, e.ExecutionID)
		i.Inflight--
		return "", "", err
	}
	return chosen, i.Endpoint, nil
}
func (h *Hub) ReleaseAssignment(ctx context.Context, node, exec string) {
	h.init()
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	if p := h.pools[node]; p != nil {
		_, hadAffinity := p.Affinity[exec]
		delete(p.Affinity, exec)
		if id, ok := p.Executions[exec]; ok {
			delete(p.Executions, exec)
			if i := p.Instances[id]; i != nil && i.Inflight > 0 {
				i.Inflight--
			}
			_ = h.savePool(ctx, node)
		} else if hadAffinity {
			_ = h.savePool(ctx, node)
		}
	}
}
func (h *Hub) ExecutionInstance(ctx context.Context, node, exec string) string {
	if exec == "" {
		return ""
	}
	if s, ok := h.Agents.(executionStore); ok {
		if e, err := s.GetExecutionRecord(ctx, exec); err == nil && e != nil && e.AgentNodeID == node {
			return e.InstanceID
		}
	}
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	if p := h.pools[node]; p != nil {
		return p.Executions[exec]
	}
	return ""
}

type expiryKey struct{}

// IsInstanceExpiry identifies status updates issued by the local lease sweeper.
func IsInstanceExpiry(ctx context.Context) bool {
	return ctx.Value(expiryKey{}) == true
}

// expireInstances uses the websocket's existing 45s reconnect allowance. Exact
// stored ownership, including waiting approvals, is failed via normal status
// transitions; legacy node slots retain their existing cleanup policy.
func (h *Hub) expireInstances() {
	type lostExecution struct{ node, exec, id string }
	var lost []lostExecution
	changedNodes := map[string]string{}
	lostOwners := map[string]bool{}
	h.poolMu.Lock()
	now := time.Now()
	for node, p := range h.pools {
		changed := false
		for _, i := range p.Instances {
			if !i.Lost && (now.After(i.LeaseExpiry) || (!i.DisconnectedAt.IsZero() && now.Sub(i.DisconnectedAt) >= h.PongWait)) {
				i.Lost = true
				i.Ready = false
				i.LostAt = now
				changed = true
			}
		}
		for _, i := range p.Instances {
			if i.Lost && i.LostAt.IsZero() {
				i.LostAt = now
				changed = true
			}
		}
		if pruneLostInstances(p, now) {
			changed = true
		}
		for id, i := range p.Instances {
			if i.Lost {
				lostOwners[instanceKey(node, id)] = true
			}
		}
		for exec, id := range p.Executions {
			if i := p.Instances[id]; i != nil && i.Lost {
				lost = append(lost, lostExecution{node, exec, id})
			}
		}
		if changed {
			phase := "offline"
			for _, i := range p.Instances {
				if !i.Lost && i.Ready {
					phase = "ready"
					break
				}
			}
			changedNodes[node] = phase
			_ = h.savePool(context.Background(), node)
		}
	}
	h.poolMu.Unlock()
	var pendingIDs []string
	h.mu.Lock()
	for _, p := range h.byID {
		if lostOwners[instanceKey(p.node, p.d.InstanceID)] {
			pendingIDs = append(pendingIDs, p.id)
		}
	}
	h.mu.Unlock()
	for _, id := range pendingIDs {
		h.settle(id, Outcome{Outcome: OutcomeRejected, Error: "node instance lost"})
	}
	// Only the local sweeper can publish aggregate status and fail work
	// on behalf of an expired boot. Wire headers cannot grant this authority.
	ctx := context.WithValue(context.Background(), expiryKey{}, true)
	for node, phase := range changedNodes {
		raw, _ := json.Marshal(map[string]any{"phase": phase})
		_, _ = h.reenter(ctx, http.MethodPatch, "/api/v1/nodes/"+node+"/status", raw, "")
	}
	for _, e := range lost {
		raw, _ := json.Marshal(map[string]any{"status": "failed", "error": "node instance lost: " + e.id, "status_reason": "node_instance_lost"})
		code, _ := h.reenter(ctx, http.MethodPost, "/api/v1/executions/"+e.exec+"/status", raw, "")
		terminal := false
		if store, ok := h.Agents.(executionStore); ok {
			if cur, err := store.GetExecutionRecord(context.Background(), e.exec); err == nil && cur != nil {
				terminal = types.IsTerminalExecutionStatus(string(cur.Status))
			}
		}
		if code < 300 || terminal {
			h.ReleaseAssignment(context.Background(), e.node, e.exec)
		}
	}
}

// pruneLostInstances drops Lost instances that nothing references any more once
// they have been lost for lostInstanceRetention. Caller holds poolMu.
func pruneLostInstances(p *instancePool, now time.Time) bool {
	referenced := map[string]bool{}
	for _, id := range p.Executions {
		referenced[id] = true
	}
	for _, id := range p.Affinity {
		referenced[id] = true
	}
	pruned := false
	for id, i := range p.Instances {
		if i.Lost && !i.LostAt.IsZero() && now.Sub(i.LostAt) >= lostInstanceRetention && !referenced[id] {
			delete(p.Instances, id)
			pruned = true
		}
	}
	return pruned
}

// CheckInstance fences late status writes from expired boots, including a boot
// that reconnects after loss. Absence means the legacy node contract applies.
func (h *Hub) CheckInstance(node, id string) error {
	h.init()
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	if p := h.pools[node]; p != nil {
		if i := p.Instances[id]; i != nil && (i.Lost || time.Now().After(i.LeaseExpiry)) {
			return fmt.Errorf("node instance lost")
		}
	}
	return nil
}
func (h *Hub) watchTerminals() {
	// Legacy stores do not track instance reservations and need no terminal
	// subscription. Do not require their unrelated event-bus methods.
	if _, ok := h.Agents.(instanceStore); !ok {
		return
	}
	s, ok := h.Agents.(interface {
		GetExecutionEventBus() *events.ExecutionEventBus
	})
	if !ok {
		return
	}
	bus := s.GetExecutionEventBus()
	if bus == nil {
		return
	}
	name := newID("instance-load-")
	ch := bus.Subscribe(name)
	h.wg.Add(1)
	go func() {
		defer h.wg.Done()
		defer bus.Unsubscribe(name)
		for {
			select {
			case <-h.stopCh:
				return
			case ev, open := <-ch:
				if !open {
					return
				}
				if types.IsTerminalExecutionStatus(ev.Status) {
					h.ReleaseAssignment(context.Background(), ev.AgentNodeID, ev.ExecutionID)
				}
			}
		}
	}()
}

func instanceContract(a *types.AgentNode) (string, error) {
	reasoners := append([]types.ReasonerDefinition(nil), a.Reasoners...)
	skills := append([]types.SkillDefinition(nil), a.Skills...)
	for i := range reasoners {
		reasoners[i].ApprovedTags = nil
		reasoners[i].Tags = nil
		reasoners[i].ProposedTags = nil
	}
	for i := range skills {
		skills[i].ApprovedTags = nil
		skills[i].Tags = nil
		skills[i].ProposedTags = nil
	}
	sort.Slice(reasoners, func(i, j int) bool { return reasoners[i].ID < reasoners[j].ID })
	sort.Slice(skills, func(i, j int) bool { return skills[i].ID < skills[j].ID })
	raw, err := json.Marshal(struct {
		Version   string
		Reasoners []types.ReasonerDefinition
		Skills    []types.SkillDefinition
	}{a.Version, reasoners, skills})
	if err != nil {
		return "", err
	}
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return "", err
	}
	raw, err = json.Marshal(value)
	return string(raw), err
}

// InstanceEndpoint also routes direct-HTTP callbacks to their original boot.
func (h *Hub) InstanceEndpoint(node, id string) string {
	h.init()
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	if p := h.pools[node]; p != nil {
		if i := p.Instances[id]; i != nil {
			return i.Endpoint
		}
	}
	return ""
}

func (h *Hub) reconcile(ctx context.Context, p *instancePool) error {
	statuses := map[string]string{}
	if reader, ok := h.Agents.(interface {
		NodeInstanceExecutionStatuses(context.Context, []string) (map[string]string, error)
	}); ok {
		ids := make([]string, 0, len(p.Executions))
		for id := range p.Executions {
			ids = append(ids, id)
		}
		var err error
		statuses, err = reader.NodeInstanceExecutionStatuses(ctx, ids)
		if err != nil {
			return err
		}
	} else if store, ok := h.Agents.(executionStore); ok {
		for id := range p.Executions {
			cur, err := store.GetExecutionRecord(ctx, id)
			if err != nil {
				return err
			}
			if cur != nil {
				statuses[id] = cur.Status
			}
		}
	}
	for id, status := range statuses {
		if types.IsTerminalExecutionStatus(status) {
			owner := p.Executions[id]
			delete(p.Executions, id)
			delete(p.Affinity, id)
			if i := p.Instances[owner]; i != nil && i.Inflight > 0 {
				i.Inflight--
			}
		}
	}
	return nil
}

func (h *Hub) HasInstances(node string) bool {
	h.init()
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	return h.pools[node] != nil && len(h.pools[node].Instances) > 0
}

// HasReadyInstance reports whether a pooled node has at least one healthy,
// non-draining, unexpired instance ready to accept new executions.
func (h *Hub) HasReadyInstance(node string) bool {
	h.init()
	h.poolMu.Lock()
	defer h.poolMu.Unlock()
	p := h.pools[node]
	if p == nil {
		return false
	}
	now := time.Now()
	for id, i := range p.Instances {
		if i.Lost || !i.Ready || i.Draining || !i.DisconnectedAt.IsZero() || now.After(i.LeaseExpiry) {
			continue
		}
		if i.HasLink {
			h.mu.Lock()
			linked := h.links[instanceKey(node, id)] != nil
			h.mu.Unlock()
			if !linked {
				continue
			}
		}
		return true
	}
	return false
}
