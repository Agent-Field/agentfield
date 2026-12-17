package handlers

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// versionOnlyAgentStore makes LocalStorage.GetAgent follow the contract the
// prepare path documents (execute_prepare.go: "GetAgent returns error for
// 'not found'"): the default lookup only succeeds when an unversioned row exists.
// The SQLite query behind LocalStorage.GetAgent has no version filter, so for a
// version-only node it returns the newest registered version instead of an error
// and the ListAgentVersions fallback would never run. Everything else, including
// ListAgentVersions and the node_suspensions join, is the real store.
type versionOnlyAgentStore struct {
	*storage.LocalStorage
	getAgentCalls atomic.Int32
}

func (s *versionOnlyAgentStore) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	s.getAgentCalls.Add(1)
	if _, err := s.LocalStorage.GetAgentVersion(ctx, id, ""); err != nil {
		if isAgentNotFoundError(err) {
			return nil, errors.New("agent node with ID '" + id + "' not found")
		}
		return nil, err
	}
	return s.LocalStorage.GetAgent(ctx, id)
}

func registerSuspendedVersionOnlyNode(t *testing.T, ctx context.Context, store *storage.LocalStorage, agentURL string) {
	t.Helper()
	// v2 is registered strictly after v1 so GetAgent (newest registered version) resolves to it.
	registered := time.Now().UTC().Add(-time.Hour)
	for _, ver := range []string{"v1", "v2"} {
		registered = registered.Add(time.Minute)
		require.NoError(t, store.RegisterAgent(ctx, &types.AgentNode{
			ID:              "ver-only",
			Version:         ver,
			TeamID:          "team-1",
			BaseURL:         agentURL,
			HealthStatus:    types.HealthStatusActive,
			LifecycleStatus: types.AgentStatusReady,
			Reasoners:       []types.ReasonerDefinition{{ID: "compute"}},
			RegisteredAt:    registered,
			LastHeartbeat:   time.Now().UTC(),
		}))
	}
	_, _, err := store.SuspendNode(ctx, "ver-only", "frozen", "ops")
	require.NoError(t, err)
}

func requireSuspendedPrecondition(t *testing.T, err error, nodeID string) {
	t.Helper()
	require.Error(t, err)
	var pe *executionPreconditionError
	require.ErrorAs(t, err, &pe)
	require.Equal(t, http.StatusForbidden, pe.HTTPStatusCode())
	require.Equal(t, "agent_suspended", pe.ErrorCode())
	require.Equal(t, "agent is suspended", pe.Error())
	require.Equal(t, nodeID, pe.NodeID())
}

// execute_prepare.go:95-106 — a target that only has versioned rows resolves
// through ListAgentVersions, and a suspension on any of those rows refuses the
// call with 403 agent_suspended before a version is selected or dispatched.
func TestExecutePrepare_Suspension_VersionedOnlyTargetRefused(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	base := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "ver.db"), filepath.Join(tmpDir, "ver.bolt"))

	var hits atomic.Int32
	agentSrv := newTestAgentServer(t, &hits)
	registerSuspendedVersionOnlyNode(t, ctx, base, agentSrv.URL)

	store := &versionOnlyAgentStore{LocalStorage: base}

	// Ground truth for the stub: the node has no version='' row, so the default
	// lookup fails and ListAgentVersions returns only the two suspended versions.
	_, err := base.GetAgentVersion(ctx, "ver-only", "")
	require.True(t, isAgentNotFoundError(err), "no unversioned row: %v", err)
	versions, err := base.ListAgentVersions(ctx, "ver-only")
	require.NoError(t, err)
	require.Len(t, versions, 2)
	for _, v := range versions {
		require.NotEqual(t, "", v.Version)
		require.NotNil(t, v.Suspension, "SuspendNode must be joined onto every versioned row")
	}

	controller := newExecutionController(store, nil, nil, 5*time.Second, "")
	plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
		ctx,
		"ver-only.compute",
		ExecuteRequest{Input: map[string]interface{}{"x": 1}},
		executionHeaders{},
		"", "", true, types.ExecutionStatusRunning,
	)
	require.Nil(t, plan)
	requireSuspendedPrecondition(t, err, "ver-only")
	require.Equal(t, int32(1), store.getAgentCalls.Load(), "refused before any version was selected or re-read")
	require.Equal(t, int32(0), hits.Load(), "suspended versioned node must receive zero dispatches")

	execs, err := base.QueryExecutionRecords(ctx, types.ExecutionFilter{})
	require.NoError(t, err)
	require.Empty(t, execs, "refused call must not create an execution record")

	// Same target through the HTTP route: 403 agent_suspended without echoing the reason.
	gin.SetMode(gin.TestMode)
	router := gin.New()
	router.POST("/api/v1/execute/:target", ExecuteHandler(store, nil, nil, 5*time.Second, ""))

	req := httptest.NewRequest(http.MethodPost, "/api/v1/execute/ver-only.compute", bytes.NewBufferString(`{"input":{"k":"v"}}`))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	assertSuspended403(t, rec, "ver-only", "frozen")
	require.Equal(t, int32(0), hits.Load())

	// Resuming the node lets the versioned fallback select and dispatch again.
	resumed, err := base.ResumeNode(ctx, "ver-only")
	require.NoError(t, err)
	require.True(t, resumed)

	req = httptest.NewRequest(http.MethodPost, "/api/v1/execute/ver-only.compute", bytes.NewBufferString(`{"input":{"k":"v"}}`))
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Equal(t, int32(1), hits.Load())
}

// execute_prepare.go:155-163 — a call that lands while the node is draining is
// held in waitForDrainingAgent; a suspension that lands during the wait must
// surface as 403 agent_suspended from the prepare call itself (not only from
// the wait helper), and nothing may be dispatched. The sibling subtest in
// node_suspension_test.go exercises waitForDrainingAgent directly; this one
// drives the full prepare path with its surrounding guards.
func TestExecutePrepare_Suspension_TargetSuspendedDuringDrainWait(t *testing.T) {
	ctx := context.Background()

	newDrainingStore := func(t *testing.T) (*storage.LocalStorage, *types.AgentNode) {
		t.Helper()
		tmpDir := t.TempDir()
		store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "drain.db"), filepath.Join(tmpDir, "drain.bolt"))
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
		return store, observed
	}

	setGrace := func(t *testing.T) {
		t.Helper()
		prevGrace := AgentRestartGrace()
		prevDrain := AgentDrainGrace()
		SetAgentRestartGrace(3 * time.Second)
		SetAgentDrainGrace(30 * time.Second)
		t.Cleanup(func() {
			SetAgentRestartGrace(prevGrace)
			SetAgentDrainGrace(prevDrain)
		})
	}

	t.Run("prepare reaches the draining branch and refuses after the wait", func(t *testing.T) {
		setGrace(t)
		store, observed := newDrainingStore(t)
		require.True(t, agentIsDraining(observed), "fixture must be treated as draining")

		var hits atomic.Int32
		replacementSrv := newTestAgentServer(t, &hits)

		suspended := make(chan struct{})
		go func() {
			time.Sleep(100 * time.Millisecond)
			_, _, _ = store.SuspendNode(ctx, "drain-node", "halted", "ops")
			// Even a replacement instance that comes back during the wait must
			// not be dispatched to.
			_ = store.RegisterAgent(ctx, &types.AgentNode{
				ID:              "drain-node",
				TeamID:          "team-1",
				BaseURL:         replacementSrv.URL,
				HealthStatus:    types.HealthStatusActive,
				LifecycleStatus: types.AgentStatusReady,
				InstanceID:      "inst-2",
				Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
				RegisteredAt:    time.Now().UTC(),
				LastHeartbeat:   time.Now().UTC(),
			})
			close(suspended)
		}()

		controller := newExecutionController(store, nil, nil, 5*time.Second, "")
		start := time.Now()
		plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
			ctx,
			"drain-node.work",
			ExecuteRequest{Input: map[string]interface{}{"x": 2}},
			executionHeaders{},
			"", "", true, types.ExecutionStatusRunning,
		)
		<-suspended
		// The suspension only lands 100ms after prepare started, so a refusal
		// that carries it proves prepare was held in the drain wait (the
		// pre-wait check at execute_prepare.go:116 saw an unsuspended node) and
		// did not fall through to node_unavailable.
		require.GreaterOrEqual(t, time.Since(start), 100*time.Millisecond, "prepare must have been held by the drain wait, not refused up front")
		require.Nil(t, plan)
		requireSuspendedPrecondition(t, err, "drain-node")
		require.Equal(t, int32(0), hits.Load(), "replacement instance must receive zero dispatches")

		execs, err := store.QueryExecutionRecords(ctx, types.ExecutionFilter{})
		require.NoError(t, err)
		require.Empty(t, execs, "refused call must not create an execution record")
	})

	t.Run("suspended while draining and never coming back", func(t *testing.T) {
		setGrace(t)
		store, observed := newDrainingStore(t)

		// Suspend before the call: the node is draining (offline) and suspended,
		// with no replacement. The wait runs out and the re-check after it must
		// still report the suspension rather than node_unavailable.
		_, _, err := store.SuspendNode(ctx, "drain-node", "halted", "ops")
		require.NoError(t, err)

		// The row observed by prepare at this point already carries the
		// suspension, so the pre-wait check (execute_prepare.go:116) refuses it.
		fresh, err := store.GetAgent(ctx, "drain-node")
		require.NoError(t, err)
		require.NotNil(t, fresh.Suspension)
		require.True(t, agentIsDraining(observed))

		controller := newExecutionController(store, nil, nil, 5*time.Second, "")
		plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
			ctx,
			"drain-node.work",
			ExecuteRequest{Input: map[string]interface{}{"x": 3}},
			executionHeaders{},
			"", "", true, types.ExecutionStatusRunning,
		)
		require.Nil(t, plan)
		requireSuspendedPrecondition(t, err, "drain-node")
	})

	t.Run("clean replacement during the wait passes the re-check and dispatches", func(t *testing.T) {
		// Control for the re-check itself: when the node comes back during the
		// drain wait and is NOT suspended, the post-wait suspension check at
		// execute_prepare.go:161 runs, finds nothing, and the call proceeds to
		// dispatch against the replacement instance.
		setGrace(t)
		store, _ := newDrainingStore(t)

		var hits atomic.Int32
		replacementSrv := newTestAgentServer(t, &hits)
		go func() {
			time.Sleep(100 * time.Millisecond)
			_ = store.RegisterAgent(ctx, &types.AgentNode{
				ID:              "drain-node",
				TeamID:          "team-1",
				BaseURL:         replacementSrv.URL,
				HealthStatus:    types.HealthStatusActive,
				LifecycleStatus: types.AgentStatusReady,
				InstanceID:      "inst-2",
				Reasoners:       []types.ReasonerDefinition{{ID: "work"}},
				RegisteredAt:    time.Now().UTC(),
				LastHeartbeat:   time.Now().UTC(),
			})
		}()

		controller := newExecutionController(store, nil, nil, 5*time.Second, "")
		plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
			ctx,
			"drain-node.work",
			ExecuteRequest{Input: map[string]interface{}{"x": 5}},
			executionHeaders{},
			"", "", true, types.ExecutionStatusRunning,
		)
		require.NoError(t, err)
		require.NotNil(t, plan)
		require.Equal(t, "inst-2", plan.agent.InstanceID, "plan must target the replacement that came back")
		require.Equal(t, replacementSrv.URL, plan.agent.BaseURL)
	})

	t.Run("draining without suspension is held then refused as node_unavailable", func(t *testing.T) {
		// Control for the re-check: the same draining fixture with no suspension
		// must fall through to ensureAgentDispatchable, proving the branch under
		// test is the suspension re-check and not the drain wait itself.
		prevGrace := AgentRestartGrace()
		SetAgentRestartGrace(200 * time.Millisecond)
		t.Cleanup(func() { SetAgentRestartGrace(prevGrace) })

		store, _ := newDrainingStore(t)
		controller := newExecutionController(store, nil, nil, 5*time.Second, "")
		plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
			ctx,
			"drain-node.work",
			ExecuteRequest{Input: map[string]interface{}{"x": 4}},
			executionHeaders{},
			"", "", true, types.ExecutionStatusRunning,
		)
		require.Nil(t, plan)
		var pe *executionPreconditionError
		require.ErrorAs(t, err, &pe)
		require.Equal(t, http.StatusServiceUnavailable, pe.HTTPStatusCode())
		require.Equal(t, "node_unavailable", pe.ErrorCode())
	})
}

// The plain SQLite store resolves a version-only node through GetAgent (the
// query has no version filter), so the refusal comes from the post-resolution
// check at execute_prepare.go:116 rather than the versioned branch. Pinned so
// the stub above is understood as modelling the documented contract, not a
// workaround for a store quirk.
func TestExecutePrepare_Suspension_PlainStoreVersionOnlyTargetRefusedAfterResolution(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	store := setupSuspensionSQLiteStore(t, filepath.Join(tmpDir, "plain.db"), filepath.Join(tmpDir, "plain.bolt"))

	var hits atomic.Int32
	agentSrv := newTestAgentServer(t, &hits)
	registerSuspendedVersionOnlyNode(t, ctx, store, agentSrv.URL)

	resolved, err := store.GetAgent(ctx, "ver-only")
	require.NoError(t, err, "LocalStorage.GetAgent has no version filter and resolves a version-only node to its newest registered version")
	require.Equal(t, "v2", resolved.Version)
	require.NotNil(t, resolved.Suspension)

	controller := newExecutionController(store, nil, nil, 5*time.Second, "")
	plan, err := controller.prepareExecutionForTargetWithAdmissionAndStatus(
		ctx,
		"ver-only.compute",
		ExecuteRequest{Input: map[string]interface{}{"x": 1}},
		executionHeaders{},
		"", "", true, types.ExecutionStatusRunning,
	)
	require.Nil(t, plan)
	requireSuspendedPrecondition(t, err, "ver-only")
	require.Equal(t, int32(0), hits.Load())
}
