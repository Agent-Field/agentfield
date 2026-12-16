package handlers

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type instanceHTTP func(*http.Request) (*http.Response, error)

func (f instanceHTTP) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func TestInstanceHandlersPersistPlacementRouteApprovalsAndDrainOneBoot(t *testing.T) {
	store, ctx := setupTestStorage(t)
	hub := &nodelink.Hub{Agents: store, Sweep: time.Hour}
	agenturl.SetLinkCarrier(hub)
	defer agenturl.SetLinkCarrier(nil)
	defer hub.Close()
	agent := &types.AgentNode{ID: "worker", Version: "1", BaseURL: "http://logical.example", LifecycleStatus: types.AgentStatusReady, HealthStatus: types.HealthStatusActive, Reasoners: []types.ReasonerDefinition{{ID: "build"}}}
	require.NoError(t, store.RegisterAgent(ctx, agent))
	for _, id := range []string{"boot-1", "boot-2"} {
		boot := *agent
		boot.InstanceID = id
		boot.BaseURL = "http://" + id + ".example"
		require.NoError(t, hub.RegisterInstance(ctx, &boot))
		_, err := hub.RenewInstance(ctx, "worker", id, "ready", time.Hour)
		require.NoError(t, err)
	}
	controller := newExecutionController(store, services.NopPayloadStore{}, nil, time.Second, "")
	prepare := func(parent *string) *preparedExecution {
		plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(ctx, "worker.build", ExecuteRequest{Input: map[string]any{}}, executionHeaders{runID: "shared-run", parentExecutionID: parent}, "", "", false, types.ExecutionStatusRunning)
		require.NoError(t, err)
		return plan
	}
	a := prepare(nil)
	b := prepare(nil)
	child := prepare(&a.exec.ExecutionID)
	require.Equal(t, "boot-1", a.exec.InstanceID)
	require.Equal(t, "boot-2", b.exec.InstanceID)
	require.Equal(t, a.exec.InstanceID, child.exec.InstanceID)
	stored, err := store.GetExecutionRecord(ctx, child.exec.ExecutionID)
	require.NoError(t, err)
	require.Equal(t, a.exec.InstanceID, stored.InstanceID)
	req, err := controller.newAgentRequest(ctx, child)
	require.NoError(t, err)
	require.Equal(t, "boot-1.example", req.URL.Host)
	require.Equal(t, "boot-1", req.Header.Get("X-Agent-Instance-ID"))
	oldCallbackClient := approvalCallbackClient
	t.Cleanup(func() { approvalCallbackClient = oldCallbackClient })
	approvalCallbackClient = func(string) *http.Client {
		return &http.Client{Transport: instanceHTTP(func(r *http.Request) (*http.Response, error) {
			require.Equal(t, "boot-1.example", r.URL.Host)
			require.Equal(t, a.exec.ExecutionID, r.Header.Get("X-Execution-ID"))
			require.Equal(t, "boot-1", r.Header.Get("X-Agent-Instance-ID"))
			return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{}`)), Header: http.Header{}, Request: r}, nil
		})}
	}
	approvals := &webhookApprovalController{store: store}
	retry, words := approvals.attemptApprovalCallback(approvalCallback{url: "http://logical.example/webhooks/approval", executionID: a.exec.ExecutionID}, []byte(`{}`))
	require.False(t, retry)
	require.Empty(t, words)
	g := gin.New()
	g.POST("/nodes/:node_id/shutdown", NodeShutdownHandler(store, nil, nil))
	g.POST("/nodes/:node_id/heartbeat", HeartbeatHandler(store, nil, nil, nil, nil))
	g.PATCH("/nodes/:node_id/status", NodeStatusLeaseHandler(store, nil, nil, nil, time.Hour))
	g.POST("/api/v1/executions/:execution_id/status", UpdateExecutionStatusHandler(store, services.NopPayloadStore{}, nil, time.Second))
	request := func(method, path, body, instance string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		r := httptest.NewRequest(method, path, strings.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
		r.Header.Set("X-Agent-Instance-ID", instance)
		g.ServeHTTP(w, r)
		return w
	}
	w := request(http.MethodPost, "/nodes/worker/shutdown", `{"instance_id":"boot-1","version":"1"}`, "boot-1")
	require.Equal(t, 202, w.Code, w.Body.String())
	stillOnline, err := store.GetAgent(ctx, "worker")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusReady, stillOnline.LifecycleStatus)
	w = request(http.MethodPost, "/nodes/worker/heartbeat", `{"instance_id":"boot-1","version":"1","phase":"draining"}`, "boot-1")
	require.Equal(t, 200, w.Code, w.Body.String())
	w = request(http.MethodPost, "/nodes/worker/heartbeat", `{"instance_id":"unknown","version":"1","phase":"ready"}`, "unknown")
	require.Equal(t, 409, w.Code)
	require.Equal(t, "boot-2", prepare(nil).exec.InstanceID)
	require.Equal(t, "boot-1", prepare(&a.exec.ExecutionID).exec.InstanceID, "draining build may create another child")
	// A body-only callback must not bypass an existing pooled assignment.
	w = request(http.MethodPost, "/api/v1/executions/"+b.exec.ExecutionID+"/status", `{"instance_id":"boot-1","status":"succeeded"}`, "")
	require.Equal(t, 409, w.Code)
	w = request(http.MethodPost, "/api/v1/executions/"+b.exec.ExecutionID+"/status", `{"instance_id":"boot-2","status":"succeeded"}`, "boot-2")
	require.Equal(t, 200, w.Code, w.Body.String())
	// Persisted leases/affinity work on a fresh hub, independently of node row InstanceID.
	hub.Close()
	restored := &nodelink.Hub{Agents: store, Sweep: time.Hour}
	defer restored.Close()
	id, _, err := restored.AssignExecution(ctx, &types.Execution{ExecutionID: "restored-child", AgentNodeID: "worker", ParentExecutionID: &a.exec.ExecutionID})
	require.NoError(t, err)
	require.Equal(t, "boot-1", id)
}

func TestInstanceInflightTouchesAllBatchesAndOnlyTheirOwner(t *testing.T) {
	ctx := context.Background()
	store := newTestExecutionStorage(nil)
	var ids []string
	for n := 0; n < maxInflightPerLease+4; n++ {
		id := fmt.Sprintf("exec-%d", n)
		ids = append(ids, id)
		require.NoError(t, store.CreateExecutionRecord(ctx, &types.Execution{ExecutionID: id, AgentNodeID: "worker", InstanceID: "boot-1", Status: types.ExecutionStatusRunning}))
	}
	require.NoError(t, store.CreateExecutionRecord(ctx, &types.Execution{ExecutionID: "sibling", AgentNodeID: "worker", InstanceID: "boot-2", Status: types.ExecutionStatusRunning}))
	ids = append(ids, "sibling", ids[0])
	require.Equal(t, maxInflightPerLease+4, TouchInflightExecutions(ctx, store, "worker", ids, "boot-1"))
}

type instanceHeldStore struct {
	*testExecutionStorage
	kept, lost []string
}

func (s *instanceHeldStore) HoldOfflineNodeExecutions(context.Context, string, time.Duration, int) (int, error) {
	return 0, nil
}
func (s *instanceHeldStore) ListHeldExecutions(context.Context, string) ([]storage.HeldExecution, error) {
	return []storage.HeldExecution{{ExecutionID: "one", AgentNodeID: "worker"}, {ExecutionID: "two", AgentNodeID: "worker"}}, nil
}
func (s *instanceHeldStore) ReleaseHeldExecutions(_ context.Context, _ string, ids []string) (int, error) {
	s.kept = ids
	return len(ids), nil
}
func (s *instanceHeldStore) FailHeldExecutions(_ context.Context, ids []string, _, _ string) (int, error) {
	s.lost = ids
	return len(ids), nil
}
func TestInstanceReturningInflightListDoesNotResolveSiblingHolds(t *testing.T) {
	ctx := context.Background()
	s := &instanceHeldStore{testExecutionStorage: newTestExecutionStorage(nil)}
	for id, boot := range map[string]string{"one": "boot-1", "two": "boot-2"} {
		require.NoError(t, s.CreateExecutionRecord(ctx, &types.Execution{ExecutionID: id, AgentNodeID: "worker", InstanceID: boot, Status: types.ExecutionStatusRunning}))
	}
	released, lost := ResolveOfflineHolds(ctx, s, "worker", nil, "boot-1")
	require.Zero(t, released)
	require.Equal(t, 1, lost)
	require.Equal(t, []string{"one"}, s.lost)
	released, lost = ResolveOfflineHolds(ctx, s, "worker", []string{"two"}, "boot-2")
	require.Equal(t, 1, released)
	require.Zero(t, lost)
	require.Equal(t, []string{"two"}, s.kept)
}

// Full routing proof on the existing websocket/handler rig. It intentionally
// leaves builds accepted (202), as real asynchronous Go reasoners do.
func TestTwoInstanceBuildCallbacksReconnectCancelAndDrain(t *testing.T) {
	r := newLinkRig(t)
	ctx := context.Background()
	agent := &types.AgentNode{ID: "worker", Version: "1", BaseURL: "http://worker.nodelink", LifecycleStatus: types.AgentStatusReady, Reasoners: []types.ReasonerDefinition{{ID: "build"}}}
	require.NoError(t, r.store.RegisterAgent(ctx, agent))
	type received struct{ boot, path, exec, kind string }
	calls := make(chan received, 64)
	serve := func(boot string) func(nodelink.DeliverBody) *nodelink.Ack {
		return func(d nodelink.DeliverBody) *nodelink.Ack {
			calls <- received{boot, d.Path, d.Headers["X-Execution-ID"], d.Kind}
			code := 200
			if d.Path == "/reasoners/build" {
				code = 202
			}
			raw, _ := json.Marshal(nodelink.HTTPResult{Code: code, Body: []byte(`{}`)})
			return &nodelink.Ack{Outcome: nodelink.OutcomeAccepted, Result: raw}
		}
	}
	kinds := []string{nodelink.KindHTTP, nodelink.KindCancel, nodelink.KindSteer}
	for _, id := range []string{"boot-1", "boot-2"} {
		boot := *agent
		boot.InstanceID = id
		require.NoError(t, r.hub.RegisterInstance(ctx, &boot))
		r.dial("worker", kinds, serve(id), id)
	}
	controller := newExecutionController(r.store, services.NopPayloadStore{}, nil, time.Second, "")
	submit := func(parent *string) *preparedExecution {
		plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(ctx, "worker.build", ExecuteRequest{Input: map[string]any{}}, executionHeaders{runID: "same-run", parentExecutionID: parent}, "", "", false, types.ExecutionStatusRunning)
		require.NoError(t, err)
		req, err := controller.newAgentRequest(ctx, plan)
		require.NoError(t, err)
		res, err := agenturl.NewClient(time.Second).Do(req)
		require.NoError(t, err)
		require.Equal(t, 202, res.StatusCode)
		res.Body.Close()
		return plan
	}
	next := func(boot, path string) received {
		t.Helper()
		select {
		case got := <-calls:
			require.Equal(t, boot, got.boot)
			require.Equal(t, path, got.path)
			return got
		case <-time.After(2 * time.Second):
			t.Fatalf("missing %s on %s", path, boot)
		}
		return received{}
	}
	a := submit(nil)
	next("boot-1", "/reasoners/build")
	b := submit(nil)
	next("boot-2", "/reasoners/build")
	child := submit(&a.exec.ExecutionID)
	next("boot-1", "/reasoners/build")
	require.Equal(t, a.exec.InstanceID, child.exec.InstanceID)
	require.NoError(t, r.pipe.Own(ctx, "same-run", "workaf"))
	// Replacing either connection leaves the other instance and all assignments intact.
	r.dial("worker", kinds, serve("boot-2"), "boot-2")
	r.dial("worker", kinds, serve("boot-1"), "boot-1")
	submit(&a.exec.ExecutionID)
	next("boot-1", "/reasoners/build")
	code, out := r.do(http.MethodPost, "/api/v1/executions/"+a.exec.ExecutionID+"/request-approval", "", map[string]any{"callback_url": "http://worker.nodelink/webhooks/approval", "question": "Approve build A?"})
	require.Equal(t, 200, code, out)
	code, out = r.do(http.MethodPost, "/api/v1/executions/"+a.exec.ExecutionID+"/approval-response", "workaf", map[string]any{"decision": "approved"})
	require.Equal(t, 200, code, out)
	require.Equal(t, a.exec.ExecutionID, next("boot-1", "/webhooks/approval").exec)
	_, err := r.pipe.Steer(ctx, "workaf", b.exec.ExecutionID, "keep going")
	require.NoError(t, err)
	require.Equal(t, b.exec.ExecutionID, next("boot-2", "/_internal/executions/"+b.exec.ExecutionID+"/steer").exec)
	dispatcher := services.NewCancelDispatcher(r.store, services.CancelDispatcherConfig{Link: r.hub, Bus: r.store.GetExecutionEventBus()})
	dispatcher.Start(ctx)
	defer dispatcher.Stop()
	g := gin.New()
	g.POST("/executions/:execution_id/cancel", CancelExecutionHandler(r.store))
	g.POST("/nodes/:node_id/shutdown", NodeShutdownHandler(r.store, nil, nil))
	request := func(path, body string) int {
		w := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		if strings.HasSuffix(path, "/shutdown") {
			req.Header.Set("X-Agent-Instance-ID", "boot-1")
		}
		g.ServeHTTP(w, req)
		return w.Code
	}
	require.Equal(t, 200, request("/executions/"+a.exec.ExecutionID+"/cancel", `{}`))
	cancel := next("boot-1", "")
	require.Equal(t, nodelink.KindCancel, cancel.kind)
	require.Equal(t, 202, request("/nodes/worker/shutdown", `{"instance_id":"boot-1","version":"1"}`))
	submit(nil)
	next("boot-2", "/reasoners/build")
	select {
	case extra := <-calls:
		t.Fatalf("duplicate or misrouted delivery: %+v", extra)
	default:
	}
}

func TestInstanceLossCannotBeUndoneByAConcurrentApproval(t *testing.T) {
	store := newTestExecutionStorage(nil)
	ctx := context.Background()
	reason := "node_instance_lost"
	require.NoError(t, store.CreateExecutionRecord(ctx, &types.Execution{ExecutionID: "lost", AgentNodeID: "worker", InstanceID: "expired", Status: types.ExecutionStatusFailed, StatusReason: &reason}))
	// Simulate an approval that read its waiting snapshot just before loss committed.
	pending := "pending"
	snapshot := &types.WorkflowExecution{ExecutionID: "lost", WorkflowID: "run", AgentNodeID: "worker", Status: types.ExecutionStatusWaiting, ApprovalStatus: &pending}
	controller := &webhookApprovalController{store: store}
	g := gin.New()
	g.POST("/approve", func(c *gin.Context) {
		controller.applyApprovalDecision(c, "lost", snapshot, &ApprovalWebhookPayload{}, "approved")
	})
	w := httptest.NewRecorder()
	g.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/approve", strings.NewReader(`{}`)))
	require.Equal(t, 409, w.Code, w.Body.String())
	e, err := store.GetExecutionRecord(ctx, "lost")
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusFailed, e.Status)
	require.Equal(t, reason, *e.StatusReason)
}

func TestLegacyExecutionStatusWithBodyOnlyInstance(t *testing.T) {
	store, ctx := setupTestStorage(t)
	require.NoError(t, store.CreateExecutionRecord(ctx, &types.Execution{ExecutionID: "legacy", AgentNodeID: "worker", InstanceID: "old", Status: types.ExecutionStatusRunning}))
	g := gin.New()
	g.POST("/executions/:execution_id/status", UpdateExecutionStatusHandler(store, services.NopPayloadStore{}, nil, time.Second))
	w := httptest.NewRecorder()
	g.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/executions/legacy/status", strings.NewReader(`{"instance_id":"replacement","status":"succeeded"}`)))
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
}
