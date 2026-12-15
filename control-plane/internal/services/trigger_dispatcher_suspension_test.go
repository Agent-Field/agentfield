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

// Review fix 1:
// Cron and webhook triggers targeting a suspended node must fail with
// agent_suspended and make zero HTTP calls to the agent server.
func TestTriggerDispatcher_SuspendedNodeNeverCalled(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	err := ls.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tmpDir, "trig.db"),
			KVStorePath:  filepath.Join(tmpDir, "trig.bolt"),
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	t.Cleanup(func() { _ = ls.Close(ctx) })

	var hits atomic.Int32
	agentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	t.Cleanup(agentSrv.Close)

	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "trig-node",
		TeamID:          "team-1",
		BaseURL:         agentSrv.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "handle"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	_, created, err := ls.SuspendNode(ctx, "trig-node", "operator-secret-reason", "ops")
	require.NoError(t, err)
	require.True(t, created)

	dispatcher := NewTriggerDispatcher(ls, nil)

	for _, source := range []string{"cron", "webhook"} {
		trig := &types.Trigger{
			ID:             "trig-" + source,
			SourceName:     source,
			TargetNodeID:   "trig-node",
			TargetReasoner: "handle",
			ManagedBy:      types.ManagedByUI,
			Enabled:        true,
			CreatedAt:      time.Now().UTC(),
			UpdatedAt:      time.Now().UTC(),
		}
		require.NoError(t, ls.CreateTrigger(ctx, trig))

		ev := &types.InboundEvent{
			ID:                "ev-" + source,
			TriggerID:         trig.ID,
			SourceName:        source,
			EventType:         source + ".fired",
			IdempotencyKey:    "idem-" + source,
			RawPayload:        json.RawMessage(`{"hello":"world"}`),
			NormalizedPayload: json.RawMessage(`{"hello":"world"}`),
			Status:            types.InboundEventStatusReceived,
			ReceivedAt:        time.Now().UTC(),
		}
		require.NoError(t, ls.InsertInboundEvent(ctx, ev))

		dispatcher.DispatchEvent(ctx, trig, ev)

		stored, getErr := ls.GetInboundEvent(ctx, ev.ID)
		require.NoError(t, getErr)
		require.NotNil(t, stored)
		require.Equal(t, types.InboundEventStatusFailed, stored.Status)
		require.Equal(t, "agent_suspended", stored.ErrorMessage)
	}

	require.Equal(t, int32(0), hits.Load(), "suspended node must receive zero trigger dispatch calls")
}
