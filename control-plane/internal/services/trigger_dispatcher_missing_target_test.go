package services

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// nilAgentStore fronts a real LocalStorage but answers GetAgent with (nil, nil)
// for every lookup, the way a provider that treats an unknown node as "no
// record" rather than an error does. Every other call, including the
// MarkInboundEventProcessed that markFailed relies on, reaches the real store
// so the event row can be read back and asserted on.
type nilAgentStore struct {
	storage.StorageProvider
}

func (s *nilAgentStore) GetAgent(context.Context, string) (*types.AgentNode, error) {
	return nil, nil
}

// newTriggerDispatcherStore builds a real LocalStorage in a temp dir and
// registers one healthy node so the agent_nodes table has a row. It skips the
// test when sqlite was compiled without FTS5, like the neighbouring tests.
func newTriggerDispatcherStore(t *testing.T, agentURL string) (context.Context, *storage.LocalStorage) {
	t.Helper()
	ctx := context.Background()
	tmpDir := t.TempDir()
	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	err := ls.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tmpDir, "missing-target.db"),
			KVStorePath:  filepath.Join(tmpDir, "missing-target.bolt"),
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	t.Cleanup(func() { _ = ls.Close(ctx) })

	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "present-node",
		TeamID:          "team-1",
		BaseURL:         agentURL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "handle"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))
	return ctx, ls
}

// persistMissingTargetEvent stores a trigger aimed at a node that was never
// registered, plus the inbound event it should dispatch, and returns both.
func persistMissingTargetEvent(t *testing.T, ctx context.Context, ls *storage.LocalStorage) (*types.Trigger, *types.InboundEvent) {
	t.Helper()
	trig := &types.Trigger{
		ID:             "trig-missing-target",
		SourceName:     "cron",
		TargetNodeID:   "missing-node",
		TargetReasoner: "handle",
		ManagedBy:      types.ManagedByUI,
		Enabled:        true,
		CreatedAt:      time.Now().UTC(),
		UpdatedAt:      time.Now().UTC(),
	}
	require.NoError(t, ls.CreateTrigger(ctx, trig))

	ev := &types.InboundEvent{
		ID:                "ev-missing-target",
		TriggerID:         trig.ID,
		SourceName:        trig.SourceName,
		EventType:         "cron.fired",
		IdempotencyKey:    "idem-missing-target",
		RawPayload:        json.RawMessage(`{"hello":"world"}`),
		NormalizedPayload: json.RawMessage(`{"hello":"world"}`),
		Status:            types.InboundEventStatusReceived,
		ReceivedAt:        time.Now().UTC(),
	}
	require.NoError(t, ls.InsertInboundEvent(ctx, ev))
	return trig, ev
}

// DispatchEvent with a trigger whose TargetNodeID was never registered: the
// real LocalStorage answers GetAgent with a not-found error, so the
// error-return branch runs and the event is marked failed with the node id and
// the storage error in the message. The agent server must see no request.
func TestTriggerDispatcher_MissingTargetNodeStorageErrorMarksEventFailed(t *testing.T) {
	var hits atomic.Int32
	agentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	t.Cleanup(agentSrv.Close)

	ctx, ls := newTriggerDispatcherStore(t, agentSrv.URL)
	trig, ev := persistMissingTargetEvent(t, ctx, ls)

	// The branch this test covers: LocalStorage.GetAgent reports an unknown id
	// as an error, never as (nil, nil).
	node, err := ls.GetAgent(ctx, trig.TargetNodeID)
	require.Error(t, err)
	require.Nil(t, node)

	NewTriggerDispatcher(ls, nil).DispatchEvent(ctx, trig, ev)

	stored, getErr := ls.GetInboundEvent(ctx, ev.ID)
	require.NoError(t, getErr)
	require.NotNil(t, stored)
	require.Equal(t, types.InboundEventStatusFailed, stored.Status)
	require.Equal(t, "target node \"missing-node\" not found: "+err.Error(), stored.ErrorMessage)

	require.Equal(t, int32(0), hits.Load(), "a missing target node must receive zero trigger dispatch calls")
}

// DispatchEvent when the provider answers GetAgent with (nil, nil): the event
// is marked failed with exactly `target node "<id>" not found` and the agent
// server is never called. The store front only overrides GetAgent; the failed
// status is written through to the real LocalStorage underneath.
func TestTriggerDispatcher_MissingTargetNodeNilAgentMarksEventFailed(t *testing.T) {
	var hits atomic.Int32
	agentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	t.Cleanup(agentSrv.Close)

	ctx, ls := newTriggerDispatcherStore(t, agentSrv.URL)
	trig, ev := persistMissingTargetEvent(t, ctx, ls)

	store := &nilAgentStore{StorageProvider: ls}
	node, err := store.GetAgent(ctx, trig.TargetNodeID)
	require.NoError(t, err)
	require.Nil(t, node)

	NewTriggerDispatcher(store, nil).DispatchEvent(ctx, trig, ev)

	stored, getErr := ls.GetInboundEvent(ctx, ev.ID)
	require.NoError(t, getErr)
	require.NotNil(t, stored)
	require.Equal(t, types.InboundEventStatusFailed, stored.Status)
	require.Equal(t, `target node "missing-node" not found`, stored.ErrorMessage)

	require.Equal(t, int32(0), hits.Load(), "a missing target node must receive zero trigger dispatch calls")
}
