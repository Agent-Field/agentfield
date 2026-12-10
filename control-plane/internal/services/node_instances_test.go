package services

import (
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

type instanceServiceHTTP func(*http.Request) (*http.Response, error)

func (f instanceServiceHTTP) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func TestInstanceTriggerAndCancelUseReservedEndpoint(t *testing.T) {
	provider, ctx := setupTestStorage(t)
	hub := &nodelink.Hub{Agents: provider, Sweep: time.Hour}
	agenturl.SetLinkCarrier(hub)
	defer agenturl.SetLinkCarrier(nil)
	defer hub.Close()
	node, trig, ev := dispatcherTrigger("http://logical.example", []types.ReasonerDefinition{{ID: "handle"}})
	require.NoError(t, provider.RegisterAgent(ctx, node))
	require.NoError(t, provider.CreateTrigger(ctx, trig))
	require.NoError(t, provider.InsertInboundEvent(ctx, ev))
	for _, id := range []string{"boot-1", "boot-2"} {
		boot := *node
		boot.InstanceID = id
		boot.BaseURL = "http://" + id + ".example"
		require.NoError(t, hub.RegisterInstance(ctx, &boot))
		_, err := hub.RenewInstance(ctx, node.ID, id, "ready", time.Hour)
		require.NoError(t, err)
	}
	var owners, execs []string
	dispatcher := NewTriggerDispatcher(provider, nil).WithLink(hub)
	dispatcher.httpClient = &http.Client{Transport: instanceServiceHTTP(func(r *http.Request) (*http.Response, error) {
		owner := r.Header.Get("X-Agent-Instance-ID")
		owners = append(owners, owner)
		execs = append(execs, r.Header.Get("X-Execution-ID"))
		require.Equal(t, owner+".example", r.URL.Host)
		return &http.Response{StatusCode: 202, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(`{}`)), Request: r}, nil
	})}
	dispatcher.DispatchEvent(ctx, trig, ev)
	copy := *ev
	copy.ID = "second-event"
	copy.IdempotencyKey = "second-key"
	require.NoError(t, provider.InsertInboundEvent(ctx, &copy))
	dispatcher.DispatchEvent(ctx, trig, &copy)
	require.Equal(t, []string{"boot-1", "boot-2"}, owners)
	require.Len(t, execs, 2)
	require.NotEqual(t, execs[0], execs[1])
	for n, id := range execs {
		e, err := provider.GetExecutionRecord(ctx, id)
		require.NoError(t, err)
		require.Equal(t, owners[n], e.InstanceID)
		require.Equal(t, types.ExecutionStatusRunning, e.Status, "202 must retain execution load")
	}
	cancel := NewCancelDispatcher(provider, CancelDispatcherConfig{HTTPClient: &http.Client{Transport: instanceServiceHTTP(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, "boot-1.example", r.URL.Host)
		require.Equal(t, "boot-1", r.Header.Get("X-Agent-Instance-ID"))
		require.Equal(t, execs[0], r.Header.Get("X-Execution-ID"))
		return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(`{}`)), Request: r}, nil
	})}})
	cancel.dispatch(ctx, events.ExecutionEvent{ExecutionID: execs[0], AgentNodeID: node.ID})
}
