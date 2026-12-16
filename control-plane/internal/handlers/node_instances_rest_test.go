package handlers

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func instanceRESTRig(t *testing.T) (*gin.Engine, *nodelink.Hub, func(method, path, body string, headers ...string) *httptest.ResponseRecorder) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	store, _ := setupTestStorage(t)
	hub := &nodelink.Hub{Agents: store, Sweep: time.Hour}
	agenturl.SetLinkCarrier(hub)
	t.Cleanup(func() { agenturl.SetLinkCarrier(nil); hub.Close() })
	g := gin.New()
	manager := services.NewStatusManager(store, services.StatusManagerConfig{}, nil, nil)
	g.POST("/nodes/:node_id/heartbeat", HeartbeatHandler(store, nil, nil, manager, nil))
	g.POST("/execute/:target", ExecuteHandler(store, services.NewFilePayloadStore(t.TempDir()), nil, time.Second, ""))
	g.POST("/nodes/register", RegisterNodeHandler(store, nil, nil, nil, nil, nil))
	g.POST("/nodes/:node_id/shutdown", NodeShutdownHandler(store, nil, nil))
	g.PATCH("/nodes/:node_id/status", NodeStatusLeaseHandler(store, nil, nil, nil, time.Hour))
	do := func(method, path, body string, headers ...string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		r := httptest.NewRequest(method, path, strings.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
		for i := 0; i+1 < len(headers); i += 2 {
			r.Header.Set(headers[i], headers[i+1])
		}
		g.ServeHTTP(w, r)
		return w
	}
	return g, hub, do
}

func registerBody(t *testing.T, instance, reasoner string) string {
	t.Helper()
	return registerBodyAt(t, instance, reasoner, "http://127.0.0.1:18190")
}

func registerBodyAt(t *testing.T, instance, reasoner, endpoint string) string {
	t.Helper()
	raw, err := json.Marshal(types.AgentNode{ID: "worker", Version: "1", BaseURL: endpoint, InstanceID: instance, Reasoners: []types.ReasonerDefinition{{ID: reasoner}}})
	require.NoError(t, err)
	return string(raw)
}

// Only a process that names itself in X-Agent-Instance-ID joins the pool; a
// sibling that registers a different contract while one is live is refused.
func TestRegisterJoinsPoolOnlyWithInstanceHeaderAndRefusesAContractSplit(t *testing.T) {
	_, hub, do := instanceRESTRig(t)

	w := do(http.MethodPost, "/nodes/register", registerBody(t, "boot-1", "build"), "X-Agent-Instance-ID", "boot-1")
	require.Equal(t, 201, w.Code, w.Body.String())
	require.True(t, hub.HasInstances("worker"), "the header names the boot: it joins the pool")

	w = do(http.MethodPost, "/nodes/register", registerBody(t, "boot-2", "other"), "X-Agent-Instance-ID", "boot-2")
	require.Equal(t, http.StatusConflict, w.Code, w.Body.String())
	require.Contains(t, w.Body.String(), "same version and capabilities")

	// The body alone (older Python SDKs) stays on the single-slot path: no pool entry.
	_, hub2, do2 := instanceRESTRig(t)
	w = do2(http.MethodPost, "/nodes/register", registerBody(t, "boot-1", "build"))
	require.Equal(t, 201, w.Code, w.Body.String())
	require.False(t, hub2.HasInstances("worker"))
}

func TestLeaseRenewsAnInstanceAndReportsTheAggregate(t *testing.T) {
	_, hub, do := instanceRESTRig(t)
	require.Equal(t, 201, do(http.MethodPost, "/nodes/register", registerBody(t, "boot-1", "build"), "X-Agent-Instance-ID", "boot-1").Code)

	// The instance id comes from the header when the body has none.
	w := do(http.MethodPatch, "/nodes/worker/status", `{"version":"1","phase":"ready"}`, "X-Agent-Instance-ID", "boot-1")
	require.Equal(t, 200, w.Code, w.Body.String())
	require.NoError(t, hub.CheckInstance("worker", "boot-1"))

	// A zero health score makes this boot degraded, so no instance is ready.
	w = do(http.MethodPatch, "/nodes/worker/status", `{"version":"1","phase":"ready","health_score":0,"instance_id":"boot-1"}`, "X-Agent-Instance-ID", "boot-1")
	require.Equal(t, 200, w.Code, w.Body.String())
	var resp map[string]any
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &resp))
	require.Contains(t, resp, "lease_seconds")

	// A boot the pool does not know cannot renew.
	w = do(http.MethodPatch, "/nodes/worker/status", `{"version":"1","phase":"ready","instance_id":"ghost"}`, "X-Agent-Instance-ID", "ghost")
	require.Equal(t, http.StatusConflict, w.Code)
	require.Contains(t, w.Body.String(), "not registered")
}

func TestShutdownOfAnUnknownInstanceIsAConflictAndOfAKnownOneDrainsIt(t *testing.T) {
	_, hub, do := instanceRESTRig(t)
	require.Equal(t, 201, do(http.MethodPost, "/nodes/register", registerBody(t, "boot-1", "build"), "X-Agent-Instance-ID", "boot-1").Code)

	w := do(http.MethodPost, "/nodes/worker/shutdown", `{"version":"1"}`, "X-Agent-Instance-ID", "ghost")
	require.Equal(t, http.StatusConflict, w.Code, w.Body.String())

	w = do(http.MethodPost, "/nodes/worker/shutdown", `{"version":"1"}`, "X-Agent-Instance-ID", "boot-1")
	require.Equal(t, http.StatusAccepted, w.Code, w.Body.String())
	require.Contains(t, w.Body.String(), "instance draining")
	require.True(t, hub.HasInstances("worker"))
}

func TestBodyOnlyInstanceLifecycle(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"answer":42}`))
	}))
	defer server.Close()
	_, hub, do := instanceRESTRig(t)
	body := registerBodyAt(t, "old-boot", "build", server.URL)
	w := do(http.MethodPost, "/nodes/register", body)
	require.Equal(t, http.StatusCreated, w.Code, w.Body.String())
	require.False(t, hub.HasInstances("worker"))
	t.Run("heartbeat and execute", func(t *testing.T) {
		w := do(http.MethodPost, "/nodes/worker/heartbeat", `{"instance_id":"old-boot","version":"1","status":"ready"}`)
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		agent, err := hub.Agents.GetAgent(context.Background(), "worker")
		require.NoError(t, err)
		require.Equal(t, types.AgentStatusReady, agent.LifecycleStatus)
		require.Equal(t, types.HealthStatusActive, agent.HealthStatus)
		w = do(http.MethodPost, "/execute/worker.build", `{"input":{}}`)
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		require.Contains(t, w.Body.String(), `"answer":42`)
	})
	t.Run("status", func(t *testing.T) {
		w := do(http.MethodPatch, "/nodes/worker/status", `{"instance_id":"old-boot","version":"1","phase":"ready"}`)
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	})
	t.Run("shutdown", func(t *testing.T) {
		w := do(http.MethodPost, "/nodes/worker/shutdown", `{"instance_id":"old-boot","version":"1"}`)
		require.Equal(t, http.StatusAccepted, w.Code, w.Body.String())
		require.Contains(t, w.Body.String(), "shutdown acknowledged")
	})
	require.False(t, hub.HasInstances("worker"))
}

func TestPooledHeartbeatRequiresInstanceHeader(t *testing.T) {
	_, hub, do := instanceRESTRig(t)
	for _, boot := range []string{"a", "b"} {
		w := do(http.MethodPost, "/nodes/register", registerBody(t, boot, "build"), "X-Agent-Instance-ID", boot)
		require.Equal(t, http.StatusCreated, w.Code, w.Body.String())
		w = do(http.MethodPost, "/nodes/worker/heartbeat", `{"instance_id":"`+boot+`","version":"1","status":"ready"}`, "X-Agent-Instance-ID", boot)
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	}
	w := do(http.MethodPost, "/nodes/worker/heartbeat", `{"instance_id":"ghost","status":"ready"}`, "X-Agent-Instance-ID", "ghost")
	require.Equal(t, http.StatusConflict, w.Code)
	// A legacy heartbeat cannot drain a pooled sibling.
	w = do(http.MethodPost, "/nodes/worker/heartbeat", `{"instance_id":"a","version":"1","phase":"draining"}`)
	require.Equal(t, http.StatusConflict, w.Code, w.Body.String())
	var assigned []string
	for _, id := range []string{"first", "second"} {
		boot, _, err := hub.AssignExecution(context.Background(), &types.Execution{AgentNodeID: "worker", ExecutionID: id})
		require.NoError(t, err)
		assigned = append(assigned, boot)
	}
	require.ElementsMatch(t, []string{"a", "b"}, assigned)
}
