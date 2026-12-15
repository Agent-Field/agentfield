package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/handlers/admin"
	"github.com/Agent-Field/agentfield/control-plane/internal/server/middleware"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func setupSuspensionSQLiteStore(t *testing.T, dbPath, kvPath string) *storage.LocalStorage {
	t.Helper()
	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	err := ls.Initialize(context.Background(), storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: dbPath,
			KVStorePath:  kvPath,
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	t.Cleanup(func() { _ = ls.Close(context.Background()) })
	return ls
}

func newTestAgentServer(t *testing.T, hits *atomic.Int32) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func buildSuspensionTestRouter(store *storage.LocalStorage, verifiedDIDHeader string, tagApproval *services.TagApprovalService, statusManager *services.StatusManager) *gin.Engine {
	gin.SetMode(gin.TestMode)
	r := gin.New()
	if verifiedDIDHeader != "" {
		// Simulates DIDAuthMiddleware having verified the caller DID signature.
		r.Use(func(c *gin.Context) {
			if did := c.GetHeader(verifiedDIDHeader); did != "" {
				c.Set(string(middleware.VerifiedCallerDIDKey), did)
			}
			c.Next()
		})
	}
	v1 := r.Group("/api/v1")
	admin.NewNodeSuspensionHandlers(store).RegisterRoutes(v1)
	v1.GET("/nodes", ListNodesHandler(store))
	v1.GET("/nodes/:node_id", GetNodeHandler(store))
	v1.POST("/nodes/register", RegisterNodeHandler(store, nil, nil, nil, nil, tagApproval))
	v1.POST("/nodes/:node_id/heartbeat", HeartbeatHandler(store, nil, nil, statusManager, nil))
	v1.PATCH("/nodes/:node_id/status", NodeStatusLeaseHandler(store, statusManager, nil, nil, DefaultLeaseTTL))
	v1.POST("/nodes/:node_id/lifecycle/status", UpdateLifecycleStatusHandler(store, nil, statusManager))
	if statusManager != nil {
		v1.POST("/nodes/:node_id/status/refresh", RefreshNodeStatusHandler(statusManager))
	}
	v1.POST("/execute/:target", ExecuteHandler(store, nil, nil, 5*time.Second, ""))
	v1.POST("/execute/async/:target", ExecuteAsyncHandler(store, nil, nil, 5*time.Second, ""))
	v1.POST("/executions/:execution_id/pause", PauseExecutionHandler(store))
	v1.POST("/executions/:execution_id/resume", ResumeExecutionHandler(store))
	v1.POST("/reasoners/:reasoner_id", ExecuteReasonerHandler(store))
	v1.POST("/skills/:skill_id", ExecuteSkillHandler(store))
	v1.POST("/session-targets/:target/start", StartSessionHandler(store))
	return r
}

func assertSuspended403(t *testing.T, rec *httptest.ResponseRecorder, expectedNodeID string, secretReason ...string) {
	t.Helper()
	require.Equal(t, http.StatusForbidden, rec.Code, "body=%s", rec.Body.String())
	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
	require.Equal(t, "agent_suspended", body["error"])
	require.Equal(t, expectedNodeID, body["node_id"])
	require.Equal(t, "agent is suspended", body["message"])
	for _, secret := range secretReason {
		if secret != "" {
			require.NotContains(t, rec.Body.String(), secret, "403 must not echo operator reason")
		}
	}
}

// Validation contract items 1, 5, and 9:
// Suspending a node refuses every new execute request targeting that node (sync,
// async, reasoner, skill, legacy routes, and versioned nodes) with 403 agent_suspended
// before dispatch; nothing is dispatched. Resuming restores normal dispatch.
func TestNodeSuspension_TargetEnforcementAndResume(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "target.db"), filepath.Join(tmpDir, "target.bolt"))

	var agentHits atomic.Int32
	agentSrv := newTestAgentServer(t, &agentHits)

	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "worker-1",
		TeamID:          "team-1",
		BaseURL:         agentSrv.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "summarize"}},
		Skills:          []types.SkillDefinition{{ID: "lookup"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	// Versioned node with two versions.
	var v1Hits, v2Hits atomic.Int32
	v1Srv := newTestAgentServer(t, &v1Hits)
	v2Srv := newTestAgentServer(t, &v2Hits)
	for _, ver := range []struct {
		v   string
		url string
	}{
		{"v1", v1Srv.URL},
		{"v2", v2Srv.URL},
	} {
		require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
			ID:              "versioned-worker",
			Version:         ver.v,
			TeamID:          "team-1",
			BaseURL:         ver.url,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "compute"}},
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}))
	}

	router := buildSuspensionTestRouter(store, "", nil, nil)

	// Contract 9: baseline unsuspended execution works.
	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/worker-1.summarize", bytes.NewBufferString(`{"input":{"x":1}}`))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Equal(t, int32(1), agentHits.Load())

	// Subscribe to node events to verify node_suspended & node_resumed publication.
	subID := "test-handler-suspend-events"
	evCh := events.GlobalNodeEventBus.Subscribe(subID)
	defer events.GlobalNodeEventBus.Unsubscribe(subID)

	// Suspend worker-1 and versioned-worker.
	req = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/worker-1/suspend", bytes.NewBufferString(`{"reason":"emergency","actor":"ops"}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	select {
	case ev := <-evCh:
		require.Equal(t, events.NodeSuspended, ev.Type)
		require.Equal(t, map[string]interface{}{"node_id": "worker-1", "reason": "emergency", "actor": "ops"}, ev.Data)
	case <-time.After(2 * time.Second):
		t.Fatal("expected node_suspended event")
	}

	// Review fix 5: re-suspending an already suspended node must NOT publish another node_suspended event.
	req = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/worker-1/suspend", bytes.NewBufferString(`{"reason":"emergency-updated","actor":"ops2"}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	select {
	case unexpected := <-evCh:
		t.Fatalf("expected no event on re-suspend, got %+v", unexpected)
	case <-time.After(50 * time.Millisecond):
	}

	req = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/versioned-worker/suspend", bytes.NewBufferString(`{"reason":"freeze","actor":"ops"}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	<-evCh // drain versioned-worker node_suspended

	// Record execution count before refused calls so we can prove no execution rows are created.
	beforeExecs, err := store.QueryExecutionRecords(ctx, types.ExecutionFilter{})
	require.NoError(t, err)
	hitsBefore := agentHits.Load()

	// Contract 1 & fix 5: every target path is refused with 403 agent_suspended, does not echo operator reason, and dispatches nothing.
	refusedPaths := []struct {
		path   string
		nodeID string
	}{
		{"/api/v1/execute/worker-1.summarize", "worker-1"},
		{"/api/v1/execute/async/worker-1.summarize", "worker-1"},
		{"/api/v1/execute/worker-1.lookup", "worker-1"},
		{"/api/v1/execute/async/worker-1.lookup", "worker-1"},
		{"/api/v1/reasoners/worker-1.summarize", "worker-1"},
		{"/api/v1/skills/worker-1.lookup", "worker-1"},
		{"/api/v1/execute/versioned-worker.compute", "versioned-worker"},
		{"/api/v1/execute/async/versioned-worker.compute", "versioned-worker"},
	}

	for _, tc := range refusedPaths {
		req := httptest.NewRequest(http.MethodPost, tc.path, bytes.NewBufferString(`{"input":{"k":"v"}}`))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertSuspended403(t, rec, tc.nodeID, "emergency-updated", "freeze")
	}

	require.Equal(t, hitsBefore, agentHits.Load(), "suspended worker-1 must receive zero dispatches")
	require.Equal(t, int32(0), v1Hits.Load(), "suspended versioned-worker v1 must receive zero dispatches")
	require.Equal(t, int32(0), v2Hits.Load(), "suspended versioned-worker v2 must receive zero dispatches")

	afterExecs, err := store.QueryExecutionRecords(ctx, types.ExecutionFilter{})
	require.NoError(t, err)
	require.Len(t, afterExecs, len(beforeExecs), "refused calls must not create execution records")

	// Contract 5: resume restores normal dispatch.
	req = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/worker-1/resume", bytes.NewBufferString(`{"actor":"ops"}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	select {
	case ev := <-evCh:
		require.Equal(t, events.NodeResumed, ev.Type)
		require.Equal(t, map[string]interface{}{"node_id": "worker-1", "reason": "", "actor": "ops"}, ev.Data)
	case <-time.After(2 * time.Second):
		t.Fatal("expected node_resumed event")
	}

	req = httptest.NewRequest(http.MethodPost, "/api/v1/execute/worker-1.summarize", bytes.NewBufferString(`{"input":{"x":2}}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Equal(t, hitsBefore+1, agentHits.Load())
}

// Validation contract item 2:
// When the caller is known to be a suspended node via (a) verified DID (did:web or
// did:key) or (b) parent execution ID / workflow context, the call is refused with
// 403 agent_suspended and nothing is dispatched to the target.
func TestNodeSuspension_CallerEnforcement(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "caller.db"), filepath.Join(tmpDir, "caller.bolt"))

	var targetHits atomic.Int32
	targetSrv := newTestAgentServer(t, &targetHits)

	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "caller-node",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9998",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "orchestrate"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))
	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "target-node",
		TeamID:          "team-1",
		BaseURL:         targetSrv.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
		Skills:          []types.SkillDefinition{{ID: "helper"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	// Seed DID document (did:web) and agent DID (did:key) for caller-node.
	callerWebDID := "did:web:localhost:agents:caller-node"
	require.NoError(t, store.StoreDIDDocument(ctx, &types.DIDDocumentRecord{
		DID:          callerWebDID,
		AgentID:      "caller-node",
		DIDDocument:  json.RawMessage(`{"id":"did:web:localhost:agents:caller-node"}`),
		PublicKeyJWK: `{"kty":"OKP"}`,
	}))
	callerKeyDID := "did:key:z6MkCallerNode"
	require.NoError(t, store.StoreAgentFieldServerDID(ctx, "srv-1", "did:key:z6MkServer", []byte("seed"), time.Now().UTC(), time.Now().UTC()))
	require.NoError(t, store.StoreAgentDID(ctx, "caller-node", callerKeyDID, "srv-1", `{"kty":"OKP"}`, 1))

	// Seed an active parent execution owned by caller-node.
	require.NoError(t, store.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-parent-caller",
		RunID:       "run-caller-1",
		AgentNodeID: "caller-node",
		NodeID:      "caller-node",
		ReasonerID:  "orchestrate",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   time.Now().UTC(),
		CreatedAt:   time.Now().UTC(),
		UpdatedAt:   time.Now().UTC(),
	}))

	// Suspend caller-node only (target-node remains active).
	_, _, err := store.SuspendNode(ctx, "caller-node", "rogue-caller", "ops")
	require.NoError(t, err)

	router := buildSuspensionTestRouter(store, "X-Test-Verified-DID", nil, nil)

	// (a1) Verified did:web caller -> 403 on sync and async execute
	for _, path := range []string{"/api/v1/execute/target-node.work", "/api/v1/execute/async/target-node.work", "/api/v1/reasoners/target-node.work"} {
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Test-Verified-DID", callerWebDID)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertSuspended403(t, rec, "caller-node")
	}

	// (a2) Verified did:key caller -> 403
	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-node.work", bytes.NewBufferString(`{"input":{}}`))
	req.Header.Set("X-Test-Verified-DID", callerKeyDID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	assertSuspended403(t, rec, "caller-node")

	// (b1) X-Parent-Execution-ID header -> 403 on sync, async, legacy reasoner & skill
	for _, path := range []string{
		"/api/v1/execute/target-node.work",
		"/api/v1/execute/async/target-node.work",
		"/api/v1/reasoners/target-node.work",
		"/api/v1/skills/target-node.helper",
	} {
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Parent-Execution-ID", "exec-parent-caller")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertSuspended403(t, rec, "caller-node")
	}

	// (b2) Workflow context parent_execution_id in request body -> 403
	req = httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-node.work", bytes.NewBufferString(`{"input":{},"context":{"parent_execution_id":"exec-parent-caller"}}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	assertSuspended403(t, rec, "caller-node")

	// Nothing was dispatched to target-node by any of the refused calls.
	require.Equal(t, int32(0), targetHits.Load())

	// Unsuspended direct call to target-node still succeeds.
	req = httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-node.work", bytes.NewBufferString(`{"input":{}}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, int32(1), targetHits.Load())
}

// Validation contract item 4:
// Heartbeats, lease renewals, status refreshes, lifecycle updates, and
// re-registration (including auto-approved tags and other versions of the same
// node id) never clear a suspension.
func TestNodeSuspension_LifecycleAndReRegistrationNeverClear(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "durable.db"), filepath.Join(tmpDir, "durable.bolt"))

	var hits atomic.Int32
	agentSrv := newTestAgentServer(t, &hits)

	tagApproval := services.NewTagApprovalService(config.TagApprovalRulesConfig{
		DefaultMode: "auto",
	}, store)
	statusManager := services.NewStatusManager(store, services.StatusManagerConfig{}, nil, nil)

	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "durable-node",
		TeamID:          "team-1",
		BaseURL:         agentSrv.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "run", Tags: []string{"safe"}}},
		ProposedTags:    []string{"safe"},
		ApprovedTags:    []string{"safe"},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	origSusp, _, err := store.SuspendNode(ctx, "durable-node", "stay-down", "ops")
	require.NoError(t, err)

	router := buildSuspensionTestRouter(store, "", tagApproval, statusManager)

	// 1. Heartbeat with status=ready
	req := httptest.NewRequest(http.MethodPost, "/api/v1/nodes/durable-node/heartbeat", bytes.NewBufferString(`{"status":"ready"}`))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	// 2. Lease renewal
	req = httptest.NewRequest(http.MethodPatch, "/api/v1/nodes/durable-node/status", bytes.NewBufferString(`{"phase":"ready","health_score":100}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	// 3. Lifecycle update
	req = httptest.NewRequest(http.MethodPost, "/api/v1/nodes/durable-node/lifecycle/status", bytes.NewBufferString(`{"lifecycle_status":"ready"}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	// 4. Status refresh
	req = httptest.NewRequest(http.MethodPost, "/api/v1/nodes/durable-node/status/refresh", nil)
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	// 5. Re-registration with auto-approved tags (same unversioned node)
	regBody, _ := json.Marshal(map[string]interface{}{
		"id":        "durable-node",
		"team_id":   "team-1",
		"base_url":  agentSrv.URL,
		"reasoners": []map[string]interface{}{{"id": "run", "tags": []string{"safe"}}},
	})
	req = httptest.NewRequest(http.MethodPost, "/api/v1/nodes/register", bytes.NewReader(regBody))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusCreated, rec.Code, rec.Body.String())

	// 6. Re-registration with version="v1" (deletes stale empty-version row)
	regV1Body, _ := json.Marshal(map[string]interface{}{
		"id":        "durable-node",
		"version":   "v1",
		"team_id":   "team-1",
		"base_url":  agentSrv.URL,
		"reasoners": []map[string]interface{}{{"id": "run", "tags": []string{"safe"}}},
	})
	req = httptest.NewRequest(http.MethodPost, "/api/v1/nodes/register", bytes.NewReader(regV1Body))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusCreated, rec.Code, rec.Body.String())

	// 7. Re-registration with another version="v2"
	regV2Body, _ := json.Marshal(map[string]interface{}{
		"id":        "durable-node",
		"version":   "v2",
		"team_id":   "team-1",
		"base_url":  agentSrv.URL,
		"reasoners": []map[string]interface{}{{"id": "run", "tags": []string{"safe"}}},
	})
	req = httptest.NewRequest(http.MethodPost, "/api/v1/nodes/register", bytes.NewReader(regV2Body))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusCreated, rec.Code, rec.Body.String())

	// Suspension is still intact with original suspended_at.
	stillSusp, err := store.GetNodeSuspension(ctx, "durable-node")
	require.NoError(t, err)
	require.NotNil(t, stillSusp)
	require.Equal(t, "stay-down", stillSusp.Reason)
	require.True(t, origSusp.SuspendedAt.Equal(stillSusp.SuspendedAt))

	// Execute still fails with 403 agent_suspended and dispatches nothing.
	req = httptest.NewRequest(http.MethodPost, "/api/v1/execute/durable-node.run", bytes.NewBufferString(`{"input":{}}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	assertSuspended403(t, rec, "durable-node")
	require.Equal(t, int32(0), hits.Load())
}

// Validation contract item 6:
// A second control-plane replica sharing the database enforces suspension within
// 5 seconds (immediately on direct DB read) without local cache invalidation.
func TestNodeSuspension_MultiReplicaSharedDB(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	dbPath := filepath.Join(tmpDir, "multi.db")

	replica1Store := setupSuspensionSQLiteStore(t, dbPath, filepath.Join(tmpDir, "r1.bolt"))
	replica2Store := setupSuspensionSQLiteStore(t, dbPath, filepath.Join(tmpDir, "r2.bolt"))

	var hits atomic.Int32
	agentSrv := newTestAgentServer(t, &hits)

	require.NoError(t, replica1Store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "shared-node",
		TeamID:          "team-1",
		BaseURL:         agentSrv.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "ping"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))

	replica1Router := buildSuspensionTestRouter(replica1Store, "", nil, nil)
	replica2Router := buildSuspensionTestRouter(replica2Store, "", nil, nil)

	// Suspend via replica 1.
	req := httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/shared-node/suspend", bytes.NewBufferString(`{"reason":"replica-test","actor":"ops"}`))
	rec := httptest.NewRecorder()
	replica1Router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	// Execute via replica 2 -> immediately refused with 403.
	req = httptest.NewRequest(http.MethodPost, "/api/v1/execute/shared-node.ping", bytes.NewBufferString(`{"input":{}}`))
	rec = httptest.NewRecorder()
	replica2Router.ServeHTTP(rec, req)
	assertSuspended403(t, rec, "shared-node")
	require.Equal(t, int32(0), hits.Load())

	// Resume via replica 1 -> replica 2 dispatches again.
	req = httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/shared-node/resume", bytes.NewBufferString(`{"actor":"ops"}`))
	rec = httptest.NewRecorder()
	replica1Router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	req = httptest.NewRequest(http.MethodPost, "/api/v1/execute/shared-node.ping", bytes.NewBufferString(`{"input":{}}`))
	rec = httptest.NewRecorder()
	replica2Router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, int32(1), hits.Load())
}

// Validation contract item 7:
// Suspension does not cancel executions already running and does not touch
// tags, DIDs, or credentials.
func TestNodeSuspension_DoesNotTouchRunningExecutionsTagsDIDsOrVCs(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "nondestructive.db"), filepath.Join(tmpDir, "nondestructive.bolt"))

	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "intact-node",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9997",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners: []types.ReasonerDefinition{{
			ID:           "job",
			ProposedTags: []string{"finance"},
			ApprovedTags: []string{"finance"},
		}},
		ProposedTags:  []string{"finance"},
		ApprovedTags:  []string{"finance"},
		RegisteredAt:  time.Now().UTC(),
		LastHeartbeat: time.Now().UTC(),
	}))

	// Create an already-running execution.
	require.NoError(t, store.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-in-flight",
		RunID:       "run-in-flight",
		AgentNodeID: "intact-node",
		NodeID:      "intact-node",
		ReasonerID:  "job",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   time.Now().UTC(),
		CreatedAt:   time.Now().UTC(),
		UpdatedAt:   time.Now().UTC(),
	}))
	require.NoError(t, store.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID:          "run-in-flight",
		ExecutionID:         "exec-in-flight",
		AgentFieldRequestID: "req-1",
		AgentNodeID:         "intact-node",
		ReasonerID:          "job",
		Status:              types.ExecutionStatusRunning,
		StartedAt:           time.Now().UTC(),
		CreatedAt:           time.Now().UTC(),
		UpdatedAt:           time.Now().UTC(),
	}))

	// Store DID document and Tag VC.
	did := "did:web:localhost:agents:intact-node"
	require.NoError(t, store.StoreDIDDocument(ctx, &types.DIDDocumentRecord{
		DID:          did,
		AgentID:      "intact-node",
		DIDDocument:  json.RawMessage(`{"id":"did:web:localhost:agents:intact-node"}`),
		PublicKeyJWK: `{"kty":"OKP"}`,
	}))
	require.NoError(t, store.StoreAgentTagVC(ctx, "intact-node", did, "vc-tag-1", `{"type":["AgentTagCredential"]}`, "sig-1", time.Now().UTC(), nil))

	// Suspend intact-node.
	router := buildSuspensionTestRouter(store, "", nil, nil)
	req := httptest.NewRequest(http.MethodPost, "/api/v1/admin/nodes/intact-node/suspend", bytes.NewBufferString(`{"reason":"audit","actor":"ops"}`))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	// Already-running execution is still running.
	execRec, err := store.GetExecutionRecord(ctx, "exec-in-flight")
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusRunning, execRec.Status)

	wfRec, err := store.GetWorkflowExecution(ctx, "exec-in-flight")
	require.NoError(t, err)
	require.Equal(t, types.ExecutionStatusRunning, wfRec.Status)

	// Tags and lifecycle status are untouched.
	agent, err := store.GetAgent(ctx, "intact-node")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusReady, agent.LifecycleStatus)
	require.Equal(t, []string{"finance"}, agent.ApprovedTags)
	require.Equal(t, []string{"finance"}, agent.ProposedTags)

	// DID document is untouched and not revoked.
	didDoc, err := store.GetDIDDocument(ctx, did)
	require.NoError(t, err)
	require.NotNil(t, didDoc)
	require.Nil(t, didDoc.RevokedAt)

	// Tag VC is untouched and not revoked.
	tagVC, err := store.GetAgentTagVC(ctx, "intact-node")
	require.NoError(t, err)
	require.NotNil(t, tagVC)
	require.Nil(t, tagVC.RevokedAt)
}

// Review fix 2:
// Queued async jobs, paused-then-resumed executions, draining-held calls, and
// restart-retried calls must re-check suspension right before dispatch and fail
// with agent_suspended without calling the agent server.
func TestNodeSuspension_QueuedPausedDrainingAndRestartRefusedBeforeCallAgent(t *testing.T) {
	ctx := context.Background()

	t.Run("queued async job before suspend never reaches agent", func(t *testing.T) {
		tmpDir := t.TempDir()
		store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "q.db"), filepath.Join(tmpDir, "q.bolt"))

		var hits atomic.Int32
		agentSrv := newTestAgentServer(t, &hits)
		require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
			ID:              "queued-node",
			TeamID:          "team-1",
			BaseURL:         agentSrv.URL,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}))

		controller := newExecutionController(store, nil, nil, 5*time.Second, "")
		plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
			ctx,
			"queued-node.work",
			ExecuteRequest{Input: map[string]interface{}{"x": 1}},
			executionHeaders{},
			"", "", true, types.ExecutionStatusQueued,
		)
		require.NoError(t, err)

		// Suspend the node AFTER the job was admitted/queued, BEFORE worker dispatch.
		_, _, err = store.SuspendNode(ctx, "queued-node", "secret-reason", "ops")
		require.NoError(t, err)

		job := asyncExecutionJob{controller: controller, plan: *plan}
		job.processWithContext(ctx)

		require.Eventually(t, func() bool {
			rec, getErr := store.GetExecutionRecord(ctx, plan.exec.ExecutionID)
			return getErr == nil && rec != nil && rec.Status == types.ExecutionStatusFailed
		}, 3*time.Second, 20*time.Millisecond)

		rec, err := store.GetExecutionRecord(ctx, plan.exec.ExecutionID)
		require.NoError(t, err)
		require.NotNil(t, rec.StatusReason)
		require.Equal(t, "agent_suspended", *rec.StatusReason)
		require.NotNil(t, rec.ErrorMessage)
		require.Equal(t, "agent is suspended", *rec.ErrorMessage)
		require.Equal(t, int32(0), hits.Load(), "queued job must never reach suspended node")
	})

	t.Run("paused execution resumed after suspend fails with agent_suspended", func(t *testing.T) {
		tmpDir := t.TempDir()
		store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "p.db"), filepath.Join(tmpDir, "p.bolt"))

		var hits atomic.Int32
		agentSrv := newTestAgentServer(t, &hits)
		require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
			ID:              "paused-node",
			TeamID:          "team-1",
			BaseURL:         agentSrv.URL,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}))

		controller := newExecutionController(store, nil, nil, 5*time.Second, "")
		plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
			ctx,
			"paused-node.work",
			ExecuteRequest{Input: map[string]interface{}{"x": 2}},
			executionHeaders{},
			"", "", true, types.ExecutionStatusQueued,
		)
		require.NoError(t, err)

		// Pause execution while queued.
		router := buildSuspensionTestRouter(store, "", nil, nil)
		pauseReq := httptest.NewRequest(http.MethodPost, "/api/v1/executions/"+plan.exec.ExecutionID+"/pause", bytes.NewBufferString(`{"reason":"hold"}`))
		pauseRec := httptest.NewRecorder()
		router.ServeHTTP(pauseRec, pauseReq)
		require.Equal(t, http.StatusOK, pauseRec.Code, pauseRec.Body.String())

		// Start worker processing in background — it blocks in waitForResume.
		done := make(chan struct{})
		go func() {
			defer close(done)
			job := asyncExecutionJob{controller: controller, plan: *plan}
			job.processWithContext(ctx)
		}()
		time.Sleep(50 * time.Millisecond)

		// Suspend the node while execution is paused, then resume the execution.
		_, _, err = store.SuspendNode(ctx, "paused-node", "secret-reason", "ops")
		require.NoError(t, err)

		resumeReq := httptest.NewRequest(http.MethodPost, "/api/v1/executions/"+plan.exec.ExecutionID+"/resume", bytes.NewBufferString(`{}`))
		resumeRec := httptest.NewRecorder()
		router.ServeHTTP(resumeRec, resumeReq)
		require.Equal(t, http.StatusOK, resumeRec.Code, resumeRec.Body.String())

		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for paused job to fail after resume")
		}

		require.Eventually(t, func() bool {
			rec, getErr := store.GetExecutionRecord(ctx, plan.exec.ExecutionID)
			return getErr == nil && rec != nil && rec.Status == types.ExecutionStatusFailed
		}, 3*time.Second, 20*time.Millisecond)

		rec, err := store.GetExecutionRecord(ctx, plan.exec.ExecutionID)
		require.NoError(t, err)
		require.NotNil(t, rec.StatusReason)
		require.Equal(t, "agent_suspended", *rec.StatusReason)
		require.Equal(t, int32(0), hits.Load(), "resumed paused job must never reach suspended node")
	})

	t.Run("draining-held call suspended during wait fails with agent_suspended", func(t *testing.T) {
		tmpDir := t.TempDir()
		store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "d.db"), filepath.Join(tmpDir, "d.bolt"))

		prevGrace := AgentRestartGrace()
		prevDrain := AgentDrainGrace()
		SetAgentRestartGrace(3 * time.Second)
		SetAgentDrainGrace(30 * time.Second)
		t.Cleanup(func() {
			SetAgentRestartGrace(prevGrace)
			SetAgentDrainGrace(prevDrain)
		})

		observed := &types.AgentNode{
			ID:              "drain-node",
			TeamID:          "team-1",
			BaseURL:         "http://127.0.0.1:9991",
			HealthStatus:    types.HealthStatusInactive,
			LifecycleStatus: types.AgentStatusOffline,
			InstanceID:      "inst-1",
			Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}
		require.NoError(t, store.RegisterAgent(ctx, observed))

		controller := newExecutionController(store, nil, nil, 5*time.Second, "")

		go func() {
			time.Sleep(100 * time.Millisecond)
			_, _, _ = store.SuspendNode(ctx, "drain-node", "halted", "ops")
		}()

		_, err := controller.waitForDrainingAgent(ctx, observed, "drain-node")
		var pe *executionPreconditionError
		require.ErrorAs(t, err, &pe)
		require.Equal(t, http.StatusForbidden, pe.HTTPStatusCode())
		require.Equal(t, "agent_suspended", pe.ErrorCode())
		require.Equal(t, "agent is suspended", pe.Error())
	})

	t.Run("restart-retried call suspended during wait fails with agent_suspended", func(t *testing.T) {
		tmpDir := t.TempDir()
		store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "r.db"), filepath.Join(tmpDir, "r.bolt"))

		prevGrace := AgentRestartGrace()
		SetAgentRestartGrace(3 * time.Second)
		t.Cleanup(func() { SetAgentRestartGrace(prevGrace) })

		var replacementHits atomic.Int32
		replacementSrv := newTestAgentServer(t, &replacementHits)

		initial := &types.AgentNode{
			ID:              "restart-node",
			TeamID:          "team-1",
			BaseURL:         "http://127.0.0.1:1", // unreachable
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			InstanceID:      "inst-old",
			Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
		}
		require.NoError(t, store.RegisterAgent(ctx, initial))

		controller := newExecutionController(store, nil, nil, 5*time.Second, "")
		plan := &preparedExecution{
			exec: &types.Execution{
				ExecutionID: "exec-restart-susp",
				RunID:       "run-restart-susp",
				AgentNodeID: "restart-node",
				NodeID:      "restart-node",
				ReasonerID:  "work",
				Status:      types.ExecutionStatusRunning,
				StartedAt:   time.Now().UTC(),
				CreatedAt:   time.Now().UTC(),
				UpdatedAt:   time.Now().UTC(),
			},
			agent:       initial,
			target:      &parsedTarget{NodeID: "restart-node", TargetName: "work", TargetType: "reasoner"},
			targetType:  "reasoner",
			requestBody: []byte(`{}`),
		}
		require.NoError(t, store.CreateExecutionRecord(ctx, plan.exec))

		go func() {
			time.Sleep(100 * time.Millisecond)
			_, _, _ = store.SuspendNode(ctx, "restart-node", "freeze-restart", "ops")
			// Even if a replacement instance registers with a fresh address, it must not be called.
			_ = store.RegisterAgent(ctx, &types.AgentNode{
				ID:              "restart-node",
				TeamID:          "team-1",
				BaseURL:         replacementSrv.URL,
				HealthStatus:    types.HealthStatusActive,
				LifecycleStatus: types.AgentStatusReady,
				InstanceID:      "inst-new",
				Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
				RegisteredAt:    time.Now().UTC(),
				LastHeartbeat:   time.Now().UTC(),
			})
		}()

		_, err := controller.retryAfterAgentRestart(ctx, plan, errors.New("dial tcp refused"))
		var pe *executionPreconditionError
		require.ErrorAs(t, err, &pe)
		require.Equal(t, http.StatusForbidden, pe.HTTPStatusCode())
		require.Equal(t, "agent_suspended", pe.ErrorCode())
		require.Equal(t, int32(0), replacementHits.Load())
	})
}

type countingFaultSuspensionStore struct {
	*storage.LocalStorage
	getAgentCalls           atomic.Int32
	getNodeSuspensionCalls  atomic.Int32
	getAgentNodeIDByDIDCall atomic.Int32
	listAgentDIDsCalls      atomic.Int32
	failGetSuspension       bool
	failGetDIDDoc           bool
	failGetAgentByDID       bool
	failGetExecution        bool
}

func (s *countingFaultSuspensionStore) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	s.getAgentCalls.Add(1)
	return s.LocalStorage.GetAgent(ctx, id)
}

func (s *countingFaultSuspensionStore) GetNodeSuspension(ctx context.Context, nodeID string) (*types.SuspendedNode, error) {
	s.getNodeSuspensionCalls.Add(1)
	if s.failGetSuspension {
		return nil, errors.New("db unavailable")
	}
	return s.LocalStorage.GetNodeSuspension(ctx, nodeID)
}

func (s *countingFaultSuspensionStore) GetDIDDocument(ctx context.Context, did string) (*types.DIDDocumentRecord, error) {
	if s.failGetDIDDoc {
		return nil, errors.New("did table unavailable")
	}
	return s.LocalStorage.GetDIDDocument(ctx, did)
}

func (s *countingFaultSuspensionStore) GetAgentNodeIDByDID(ctx context.Context, did string) (string, error) {
	s.getAgentNodeIDByDIDCall.Add(1)
	if s.failGetAgentByDID {
		return "", errors.New("agent_dids unavailable")
	}
	return s.LocalStorage.GetAgentNodeIDByDID(ctx, did)
}

func (s *countingFaultSuspensionStore) ListAgentDIDs(ctx context.Context) ([]*types.AgentDIDInfo, error) {
	s.listAgentDIDsCalls.Add(1)
	return s.LocalStorage.ListAgentDIDs(ctx)
}

func (s *countingFaultSuspensionStore) GetExecutionRecord(ctx context.Context, executionID string) (*types.Execution, error) {
	if s.failGetExecution {
		return nil, errors.New("executions table unavailable")
	}
	return s.LocalStorage.GetExecutionRecord(ctx, executionID)
}

// Review fix 4:
// Storage errors during suspension checks fail closed with 503 suspension_check_failed;
// lookups use primary-key reads (GetNodeSuspension / GetAgentNodeIDByDID), skip redundant
// target lookups, and never full-scan ListAgentDIDs.
func TestNodeSuspension_FailClosedAndLookupCounts(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	base := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "fc.db"), filepath.Join(tmpDir, "fc.bolt"))

	var hits atomic.Int32
	targetSrv := newTestAgentServer(t, &hits)

	require.NoError(t, base.RegisterAgent(ctx, &types.AgentNode{
		ID:              "caller-fc",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9994",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))
	require.NoError(t, base.RegisterAgent(ctx, &types.AgentNode{
		ID:              "target-fc",
		TeamID:          "team-1",
		BaseURL:         targetSrv.URL,
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Reasoners:       []types.ReasonerDefinition{{ID: "go"}},
		RegisteredAt:    time.Now().UTC(),
		LastHeartbeat:   time.Now().UTC(),
	}))
	require.NoError(t, base.StoreAgentFieldServerDID(ctx, "srv-fc", "did:key:z6MkRootFC", []byte("seed"), time.Now().UTC(), time.Now().UTC()))
	require.NoError(t, base.StoreAgentDID(ctx, "caller-fc", "did:key:z6MkCallerFC", "srv-fc", `{"kty":"OKP"}`, 1))
	require.NoError(t, base.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-parent-fc",
		RunID:       "run-fc",
		AgentNodeID: "caller-fc",
		NodeID:      "caller-fc",
		ReasonerID:  "root",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   time.Now().UTC(),
		CreatedAt:   time.Now().UTC(),
		UpdatedAt:   time.Now().UTC(),
	}))

	newRouter := func(wrapper *countingFaultSuspensionStore) *gin.Engine {
		gin.SetMode(gin.TestMode)
		r := gin.New()
		r.Use(func(c *gin.Context) {
			if did := c.GetHeader("X-Test-Verified-DID"); did != "" {
				c.Set(string(middleware.VerifiedCallerDIDKey), did)
			}
			c.Next()
		})
		r.POST("/api/v1/execute/:target", ExecuteHandler(wrapper, nil, nil, 5*time.Second, ""))
		return r
	}

	assert503 := func(rec *httptest.ResponseRecorder) {
		t.Helper()
		require.Equal(t, http.StatusServiceUnavailable, rec.Code, "body=%s", rec.Body.String())
		var body map[string]interface{}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
		require.Equal(t, "suspension_check_failed", body["error"])
	}

	t.Run("one lookup per call: target uses joined Suspension in prepare, caller uses GetNodeSuspension + GetAgentNodeIDByDID (0 ListAgentDIDs)", func(t *testing.T) {
		wrapper := &countingFaultSuspensionStore{LocalStorage: base}
		r := newRouter(wrapper)

		// Unauthenticated target-only call: 1 GetAgent for target (joined), 0 GetNodeSuspension in prepare, 1 GetNodeSuspension in callAgent.
		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-fc.go", bytes.NewBufferString(`{"input":{}}`))
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
		require.Equal(t, int32(1), wrapper.getAgentCalls.Load(), "only one GetAgent for target")
		require.Equal(t, int32(1), wrapper.getNodeSuspensionCalls.Load(), "only one pre-dispatch GetNodeSuspension in callAgent")

		// did:key caller call: 1 GetAgent (target only), 1 GetAgentNodeIDByDID, 0 ListAgentDIDs, 2 GetNodeSuspension (1 caller + 1 pre-dispatch target).
		wrapper.getAgentCalls.Store(0)
		wrapper.getNodeSuspensionCalls.Store(0)
		wrapper.getAgentNodeIDByDIDCall.Store(0)
		wrapper.listAgentDIDsCalls.Store(0)

		req = httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-fc.go", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Test-Verified-DID", "did:key:z6MkCallerFC")
		rec = httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
		require.Equal(t, int32(1), wrapper.getAgentCalls.Load(), "caller must NOT trigger GetAgent")
		require.Equal(t, int32(1), wrapper.getAgentNodeIDByDIDCall.Load(), "did:key must use indexed GetAgentNodeIDByDID")
		require.Equal(t, int32(0), wrapper.listAgentDIDsCalls.Load(), "ListAgentDIDs full scan must never be called")
		require.Equal(t, int32(2), wrapper.getNodeSuspensionCalls.Load(), "1 primary-key lookup for caller + 1 pre-dispatch for target")
	})

	t.Run("fail closed 503 on GetNodeSuspension error", func(t *testing.T) {
		before := hits.Load()
		wrapper := &countingFaultSuspensionStore{LocalStorage: base, failGetSuspension: true}
		r := newRouter(wrapper)

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-fc.go", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Test-Verified-DID", "did:key:z6MkCallerFC")
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		assert503(rec)
		require.Equal(t, before, hits.Load())
	})

	t.Run("fail closed 503 on GetDIDDocument error", func(t *testing.T) {
		before := hits.Load()
		wrapper := &countingFaultSuspensionStore{LocalStorage: base, failGetDIDDoc: true}
		r := newRouter(wrapper)

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-fc.go", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Test-Verified-DID", "did:key:z6MkCallerFC")
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		assert503(rec)
		require.Equal(t, before, hits.Load())
	})

	t.Run("fail closed 503 on GetAgentNodeIDByDID error", func(t *testing.T) {
		before := hits.Load()
		wrapper := &countingFaultSuspensionStore{LocalStorage: base, failGetAgentByDID: true}
		r := newRouter(wrapper)

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-fc.go", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Test-Verified-DID", "did:key:z6MkCallerFC")
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		assert503(rec)
		require.Equal(t, before, hits.Load())
	})

	t.Run("fail closed 503 on GetExecutionRecord error for parent caller", func(t *testing.T) {
		before := hits.Load()
		wrapper := &countingFaultSuspensionStore{LocalStorage: base, failGetExecution: true}
		r := newRouter(wrapper)

		req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/target-fc.go", bytes.NewBufferString(`{"input":{}}`))
		req.Header.Set("X-Parent-Execution-ID", "exec-parent-fc")
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		assert503(rec)
		require.Equal(t, before, hits.Load())
	})
}

// Review fix 5:
// StartSessionHandler refuses a suspended node with 403 agent_suspended even when
// authorization middleware is disabled.
func TestNodeSuspension_StartSessionRefusedWithoutAuth(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "sess.db"), filepath.Join(tmpDir, "sess.bolt"))

	require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
		ID:              "sess-node",
		TeamID:          "team-1",
		BaseURL:         "http://127.0.0.1:9993",
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
		Sessions: []types.SessionDefinition{{
			Name:      "voice",
			Provider:  "openai",
			Transport: "webrtc",
		}},
		RegisteredAt:  time.Now().UTC(),
		LastHeartbeat: time.Now().UTC(),
	}))

	router := buildSuspensionTestRouter(store, "", nil, nil)

	// Unsuspended session start succeeds (201).
	req := httptest.NewRequest(http.MethodPost, "/api/v1/session-targets/sess-node.voice/start", bytes.NewBufferString(`{}`))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusCreated, rec.Code, rec.Body.String())

	// Suspend node -> session start returns 403 agent_suspended without echoing operator reason.
	_, _, err := store.SuspendNode(ctx, "sess-node", "operator-private-note", "ops")
	require.NoError(t, err)

	req = httptest.NewRequest(http.MethodPost, "/api/v1/session-targets/sess-node.voice/start", bytes.NewBufferString(`{}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	assertSuspended403(t, rec, "sess-node", "operator-private-note")
}
