package handlers

import (
	"context"
	"errors"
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

func TestPooledNodeRejectsUnscopedLifecycle(t *testing.T) {
	_, hub, do := instanceRESTRig(t)
	for _, boot := range []string{"a", "b"} {
		require.Equal(t, 201, do("POST", "/nodes/register", registerBody(t, boot, "build"), "X-Agent-Instance-ID", boot).Code)
		require.Equal(t, 200, do("POST", "/nodes/worker/heartbeat", `{"status":"ready","version":"1"}`, "X-Agent-Instance-ID", boot).Code)
	}
	for _, tc := range []struct{ route, method, body string }{
		{"heartbeat", "POST", `{"status":"offline","version":"1"}`},
		{"status", "PATCH", `{"phase":"offline","version":"1","inflight":["one"]}`},
		{"shutdown", "POST", `{"instance_id":"a","version":"1"}`},
	} {
		t.Run(tc.route, func(t *testing.T) {
			for _, id := range []string{"", "worker"} {
				w := do(tc.method, "/nodes/worker/"+tc.route, tc.body, "X-Agent-Instance-ID", id, "X-AgentField-Source", "nodelink")
				require.Equal(t, http.StatusConflict, w.Code, w.Body.String())
				require.Contains(t, w.Body.String(), "X-Agent-Instance-ID")
			}
		})
	}
	agent, err := hub.Agents.GetAgent(t.Context(), "worker")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusReady, agent.LifecycleStatus)
}

type heldLeaseStore struct {
	storage.StorageProvider
	offlineHolder
	touches int
}

func (s *heldLeaseStore) UpdateExecutionRecord(context.Context, string, func(*types.Execution) (*types.Execution, error)) (*types.Execution, error) {
	s.touches++
	return nil, nil
}

func TestPooledLeaseCannotTouchOtherBootsWithoutHeader(t *testing.T) {
	_, hub, do := instanceRESTRig(t)
	require.Equal(t, 201, do("POST", "/nodes/register", registerBody(t, "a", "build"), "X-Agent-Instance-ID", "a").Code)
	held := &instanceHeldStore{}
	s := &heldLeaseStore{StorageProvider: hub.Agents.(storage.StorageProvider), offlineHolder: held}
	g := gin.New()
	g.PATCH("/nodes/:node_id/status", NodeStatusLeaseHandler(s, nil, nil, nil, time.Hour))
	w := httptest.NewRecorder()
	g.ServeHTTP(w, httptest.NewRequest("PATCH", "/nodes/worker/status", strings.NewReader(`{"phase":"ready","inflight":["one"]}`)))
	require.Empty(t, held.kept)
	require.Empty(t, held.lost)
	require.Zero(t, s.touches)
	require.Equal(t, 409, w.Code)
}

func TestPooledStatusRequiresOwnerAndAllowsInternalExpiry(t *testing.T) {
	store, ctx := setupTestStorage(t)
	g := gin.New()
	hub := &nodelink.Hub{Agents: store, Router: g, Sweep: 10 * time.Millisecond}
	agenturl.SetLinkCarrier(hub)
	t.Cleanup(func() { agenturl.SetLinkCarrier(nil); hub.Close() })
	manager := services.NewStatusManager(store, services.StatusManagerConfig{}, nil, nil)
	g.PATCH("/api/v1/nodes/:node_id/status", NodeStatusLeaseHandler(store, manager, nil, nil, time.Hour))
	g.POST("/api/v1/executions/:execution_id/status", UpdateExecutionStatusHandler(store, services.NopPayloadStore{}, nil, time.Second))
	node := &types.AgentNode{ID: "worker", Version: "1", InstanceID: "a", LifecycleStatus: types.AgentStatusReady, HealthStatus: types.HealthStatusActive}
	require.NoError(t, store.RegisterAgent(ctx, node))
	require.NoError(t, hub.RegisterInstance(ctx, node))
	_, err := hub.RenewInstance(ctx, "worker", "a", "ready", time.Hour)
	require.NoError(t, err)
	for _, tc := range []struct{ id, header, body string }{
		{"anonymous", "", `{"status":"failed","status_reason":"node_instance_lost"}`},
		{"body-only", "", `{"status":"succeeded","instance_id":"a"}`},
		{"node-id", "worker", `{"status":"succeeded"}`},
		{"wrong-owner", "b", `{"status":"succeeded"}`},
	} {
		e := &types.Execution{ExecutionID: tc.id, AgentNodeID: "worker", Status: types.ExecutionStatusRunning}
		e.InstanceID, _, err = hub.AssignExecution(ctx, e)
		require.NoError(t, err)
		require.NoError(t, store.CreateExecutionRecord(ctx, e))
		t.Run(tc.id, func(t *testing.T) {
			w := httptest.NewRecorder()
			req := httptest.NewRequest("POST", "/api/v1/executions/"+tc.id+"/status", strings.NewReader(tc.body))
			req.Header.Set("X-AgentField-Source", "nodelink")
			req.Header.Set("X-Agent-Instance-ID", tc.header)
			g.ServeHTTP(w, req)
			require.Equal(t, 409, w.Code, w.Body.String())
			saved, err := store.GetExecutionRecord(ctx, tc.id)
			require.NoError(t, err)
			require.Equal(t, types.ExecutionStatusRunning, saved.Status)
		})
	}
	_, err = hub.RenewInstance(ctx, "worker", "a", "ready", time.Millisecond)
	require.NoError(t, err)
	require.Eventually(t, func() bool {
		e, err := store.GetExecutionRecord(ctx, "wrong-owner")
		n, nErr := store.GetAgent(ctx, "worker")
		return err == nil && nErr == nil && n != nil && n.LifecycleStatus == types.AgentStatusOffline && e != nil && e.Status == types.ExecutionStatusFailed && e.StatusReason != nil && *e.StatusReason == "node_instance_lost"
	}, 5*time.Second, 10*time.Millisecond)
}

type failingPoolStore struct {
	storage.StorageProvider
	err error
}

func (s *failingPoolStore) LoadNodeInstancePools(context.Context) (map[string]string, error) {
	return nil, s.err
}
func (s *failingPoolStore) SaveNodeInstancePool(context.Context, string, string) error { return s.err }

func TestRenewalAfterPoolLoadFailure(t *testing.T) {
	_, h, _ := instanceRESTRig(t)
	h.Agents = &failingPoolStore{StorageProvider: h.Agents.(storage.StorageProvider), err: context.DeadlineExceeded}
	_, err := h.RenewInstance(context.Background(), "worker", "a", "ready", time.Hour)
	require.Equal(t, http.StatusServiceUnavailable, nodelink.CodeOf(err))
}

func TestRenewalErrorCodes(t *testing.T) {
	_, h, do := instanceRESTRig(t)
	store := &failingPoolStore{StorageProvider: h.Agents.(storage.StorageProvider)}
	h.Agents = store
	require.Equal(t, 201, do("POST", "/nodes/register", registerBody(t, "a", "build"), "X-Agent-Instance-ID", "a").Code)
	for _, tc := range []struct{ method, route string }{{"POST", "heartbeat"}, {"PATCH", "status"}, {"POST", "shutdown"}} {
		t.Run(tc.route, func(t *testing.T) {
			for _, err := range []error{errors.New("storage unavailable"), context.Canceled, context.DeadlineExceeded} {
				store.err = err
				w := do(tc.method, "/nodes/worker/"+tc.route, `{"phase":"ready","version":"1"}`, "X-Agent-Instance-ID", "a")
				require.Equal(t, http.StatusServiceUnavailable, w.Code, w.Body.String())
			}
		})
	}
	store.err = nil
	require.Equal(t, 400, do("POST", "/nodes/worker/heartbeat", `{"phase":"invalid"}`, "X-Agent-Instance-ID", "a").Code)
	require.Equal(t, 409, do("POST", "/nodes/worker/heartbeat", `{"status":"ready"}`, "X-Agent-Instance-ID", "missing").Code)
}

func TestOfflineHeartbeatAllowsVersionChangeAfterDrain(t *testing.T) {
	_, _, do := instanceRESTRig(t)
	register := func(boot, version string) int {
		body := strings.Replace(registerBody(t, boot, "build"), `"version":"1"`, `"version":"`+version+`"`, 1)
		return do("POST", "/nodes/register", body, "X-Agent-Instance-ID", boot).Code
	}
	require.Equal(t, 201, register("old", "1"))
	require.Equal(t, 200, do("POST", "/nodes/worker/heartbeat", `{"status":"ready","version":"1"}`, "X-Agent-Instance-ID", "old").Code)
	require.Equal(t, 202, do("POST", "/nodes/worker/shutdown", `{"version":"1"}`, "X-Agent-Instance-ID", "old").Code)
	require.Equal(t, 409, register("new", "2"))
	require.Equal(t, 200, do("POST", "/nodes/worker/heartbeat", `{"status":"offline","version":"1"}`, "X-Agent-Instance-ID", "old").Code)
	require.Equal(t, 201, register("new", "2"))
}
