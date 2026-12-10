package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestServerCancelDispatcherConsumesStorageBus(t *testing.T) {
	cfg := baseConfigForDBTests()
	cfg.UI.Enabled = false
	cfg.Features.DID.Enabled = false
	cfg.Features.Connector.Enabled = false
	cfg.API.Auth.APIKey = ""
	cfg.AgentField.Registration.AgentEndpointAllowedHosts = []string{"127.0.0.1/32"}
	home := t.TempDir()
	t.Setenv("AGENTFIELD_HOME", home)
	t.Setenv("AGENTFIELD_CONFIG_SOURCE", "")
	cfg.Storage.Local.DatabasePath = filepath.Join(home, "server.db")
	cfg.Storage.Local.KVStorePath = filepath.Join(home, "server.bolt")
	srv, err := NewAgentFieldServer(&cfg)
	require.NoError(t, err)
	defer func() {
		require.NoError(t, srv.Stop())
		agenturl.Configure(false, nil)
	}()
	callbacks := make(chan string, 2)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		callbacks <- r.URL.Path
		w.WriteHeader(http.StatusOK)
	}))
	defer worker.Close()
	ctx := context.Background()
	require.NoError(t, srv.storage.RegisterAgent(ctx, &types.AgentNode{ID: "worker", BaseURL: worker.URL, Version: "1"}))
	srv.cancelDispatcher.Start(ctx)
	// Publish only on the storage bus: a global-only subscriber would miss this.
	srv.storage.GetExecutionEventBus().Publish(events.ExecutionEvent{
		Type: events.ExecutionCancelledEvent, ExecutionID: "cancel-me", AgentNodeID: "worker",
		Status: types.ExecutionStatusCancelled, Timestamp: time.Now(),
	})
	select {
	case path := <-callbacks:
		require.Equal(t, "/_internal/executions/cancel-me/cancel", path)
	case <-time.After(2 * time.Second):
		t.Fatal("server dispatcher did not forward the storage-bus cancellation")
	}
}
