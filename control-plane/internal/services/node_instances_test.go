package services

import (
	"context"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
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

func instanceDispatchRig(t *testing.T, ready bool) (context.Context, *nodelink.Hub, *TriggerDispatcher, *types.AgentNode, *types.Trigger, *types.InboundEvent, storage.StorageProvider) {
	t.Helper()
	provider, ctx := setupTestStorage(t)
	hub := &nodelink.Hub{Agents: provider, Sweep: time.Hour}
	agenturl.SetLinkCarrier(hub)
	t.Cleanup(func() { agenturl.SetLinkCarrier(nil); hub.Close() })
	node, trig, ev := dispatcherTrigger("http://logical.example", []types.ReasonerDefinition{{ID: "handle"}})
	require.NoError(t, provider.RegisterAgent(ctx, node))
	boot := *node
	boot.InstanceID = "boot-1"
	boot.BaseURL = "http://boot-1.example"
	require.NoError(t, hub.RegisterInstance(ctx, &boot))
	if ready {
		_, err := hub.RenewInstance(ctx, node.ID, "boot-1", "ready", time.Hour)
		require.NoError(t, err)
	}
	return ctx, hub, NewTriggerDispatcher(provider, nil).WithLink(hub), node, trig, ev, provider
}

// With no ready instance the placement fails before any execution row exists.
func TestTriggerDispatchRecordsRefuseWhenNoInstanceCanTakeTheRun(t *testing.T) {
	ctx, _, d, node, trig, ev, provider := instanceDispatchRig(t, false)
	err := d.createDispatchRecords(ctx, node, trig, ev, "wf-1", "exec-none", "req-1", []byte(`{}`))
	require.ErrorContains(t, err, "no healthy ready node instance")
	got, getErr := provider.GetExecutionRecord(ctx, "exec-none")
	if getErr == nil {
		require.Nil(t, got, "no row is written for a run that was never placed")
	}
}

// A failed execution insert gives the reserved slot back, so the instance does
// not carry load for a run that does not exist.
func TestTriggerDispatchRecordsReleaseTheAssignmentWhenTheInsertFails(t *testing.T) {
	ctx, hub, d, node, trig, ev, provider := instanceDispatchRig(t, true)
	// A row with this id under another node makes the insert fail.
	now := time.Now().UTC()
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{ExecutionID: "exec-dup", RunID: "r", AgentNodeID: "someone-else", NodeID: "someone-else", Status: types.ExecutionStatusSucceeded, StartedAt: now, CreatedAt: now, UpdatedAt: now}))

	err := d.createDispatchRecords(ctx, node, trig, ev, "wf-2", "exec-dup", "req-2", []byte(`{}`))
	require.Error(t, err)
	require.Empty(t, hub.ExecutionInstance(ctx, node.ID, "exec-dup"), "the reservation is released")

	// The same instance can still take a fresh run.
	require.NoError(t, d.createDispatchRecords(ctx, node, trig, ev, "wf-3", "exec-ok", "req-3", []byte(`{}`)))
	stored, err := provider.GetExecutionRecord(ctx, "exec-ok")
	require.NoError(t, err)
	require.Equal(t, "boot-1", stored.InstanceID)
}
