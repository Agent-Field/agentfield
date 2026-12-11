package handlers

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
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
	raw, err := json.Marshal(types.AgentNode{ID: "worker", Version: "1", BaseURL: "http://127.0.0.1:18190", InstanceID: instance, Reasoners: []types.ReasonerDefinition{{ID: reasoner}}})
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

	// The body alone (Python SDKs) stays on the single-slot path: no pool entry.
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
	w = do(http.MethodPatch, "/nodes/worker/status", `{"version":"1","phase":"ready","health_score":0,"instance_id":"boot-1"}`)
	require.Equal(t, 200, w.Code, w.Body.String())
	var resp map[string]any
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &resp))
	require.Contains(t, resp, "lease_seconds")

	// A boot the pool does not know cannot renew.
	w = do(http.MethodPatch, "/nodes/worker/status", `{"version":"1","phase":"ready","instance_id":"ghost"}`)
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
