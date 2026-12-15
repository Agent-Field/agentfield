package handlers

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// Validation contract item 7: Execution events include parent_execution_id for child
// executions and caller_did / target_did when present.
func TestExecutionEvents_ParentAndDIDFields(t *testing.T) {
	t.Run("root execution omits parent_execution_id; child includes it with caller/target DIDs", func(t *testing.T) {
		bus := events.NewExecutionEventBus()
		ch := bus.Subscribe(t.Name())
		defer bus.Unsubscribe(t.Name())

		store := newTestExecutionStorage(nil)
		controller := &executionController{eventBus: bus, store: store}
		now := time.Now().UTC()

		// Root execution without parent or DIDs
		controller.publishExecutionStartedEvent(&preparedExecution{
			exec: &types.Execution{
				ExecutionID: "exec-root-1",
				RunID:       "run-1",
				AgentNodeID: "agent-root",
				NodeID:      "agent-root",
				ReasonerID:  "plan",
				StartedAt:   now,
			},
			target:        &parsedTarget{NodeID: "agent-root", TargetName: "plan"},
			targetType:    "reasoner",
			executionMode: "sync",
		})

		rootEvent := <-ch
		rootData, ok := rootEvent.Data.(map[string]interface{})
		require.True(t, ok)
		require.Equal(t, true, rootData["is_root_execution"])
		_, hasParent := rootData["parent_execution_id"]
		require.False(t, hasParent)
		_, hasCaller := rootData["caller_did"]
		require.False(t, hasCaller)
		_, hasTarget := rootData["target_did"]
		require.False(t, hasTarget)

		// Child execution with parent_execution_id, caller_did, and target_did
		parentID := "exec-root-1"
		callerDID := "did:web:localhost%3A8080:agents:agent-root"
		targetDID := "did:web:localhost%3A8080:agents:agent-child"
		recordExecutionDIDs("exec-child-1", callerDID, targetDID)

		controller.publishExecutionStartedEvent(&preparedExecution{
			exec: &types.Execution{
				ExecutionID:       "exec-child-1",
				RunID:             "run-1",
				ParentExecutionID: &parentID,
				AgentNodeID:       "agent-child",
				NodeID:            "agent-child",
				ReasonerID:        "subtask",
				StartedAt:         now,
			},
			target:        &parsedTarget{NodeID: "agent-child", TargetName: "subtask"},
			targetType:    "reasoner",
			executionMode: "sync",
			callerDID:     callerDID,
			targetDID:     targetDID,
		})

		childEvent := <-ch
		childData, ok := childEvent.Data.(map[string]interface{})
		require.True(t, ok)
		require.Equal(t, false, childData["is_root_execution"])
		require.Equal(t, "exec-root-1", childData["parent_execution_id"])
		require.Equal(t, callerDID, childData["caller_did"])
		require.Equal(t, targetDID, childData["target_did"])

		// Subsequent status callback (no plan) still receives cached DIDs and parent_execution_id,
		// and terminal status evicts the cache entry.
		controller.publishExecutionEvent(&types.Execution{
			ExecutionID:       "exec-child-1",
			RunID:             "run-1",
			ParentExecutionID: &parentID,
			AgentNodeID:       "agent-child",
			NodeID:            "agent-child",
			ReasonerID:        "subtask",
			StartedAt:         now,
		}, string(types.ExecutionStatusSucceeded), map[string]interface{}{
			"transition_source": "status_callback",
		})

		doneEvent := <-ch
		doneData, ok := doneEvent.Data.(map[string]interface{})
		require.True(t, ok)
		require.Equal(t, "exec-root-1", doneData["parent_execution_id"])
		require.Equal(t, callerDID, doneData["caller_did"])
		require.Equal(t, targetDID, doneData["target_did"])

		// Cache entry should have been evicted on terminal status
		cAfter, tAfter := lookupExecutionDIDs("exec-child-1", false)
		require.Empty(t, cAfter)
		require.Empty(t, tAfter)
	})
}

type didLookupSpyExecutionStore struct {
	*testExecutionStorage
	didLookups atomic.Int64
}

func (s *didLookupSpyExecutionStore) GetAgentDID(_ context.Context, _ string) (*types.AgentDIDInfo, error) {
	s.didLookups.Add(1)
	return &types.AgentDIDInfo{DID: "did:key:should-not-be-called"}, nil
}

func (s *didLookupSpyExecutionStore) GetDIDDocumentByAgentID(_ context.Context, _ string) (*types.DIDDocumentRecord, error) {
	s.didLookups.Add(1)
	return &types.DIDDocumentRecord{DID: "did:web:localhost%3A8080:agents:should-not-be-called"}, nil
}

// Fix item 1: publishing execution lifecycle events never triggers synchronous DB DID lookups on the hot path.
func TestExecutionEvents_ZeroHotPathDIDLookups(t *testing.T) {
	bus := events.NewExecutionEventBus()
	ch := bus.Subscribe(t.Name())
	defer bus.Unsubscribe(t.Name())

	spy := &didLookupSpyExecutionStore{testExecutionStorage: newTestExecutionStorage(nil)}
	controller := &executionController{eventBus: bus, store: spy}

	controller.publishExecutionEvent(&types.Execution{
		ExecutionID: "exec-hotpath-1",
		RunID:       "run-hotpath-1",
		AgentNodeID: "agent-hotpath",
		NodeID:      "agent-hotpath",
		ReasonerID:  "work",
		StartedAt:   time.Now().UTC(),
	}, string(types.ExecutionStatusRunning), nil)

	<-ch
	require.Equal(t, int64(0), spy.didLookups.Load(), "request hot path must not perform DB DID lookups")
}

// Fix item 6: execution DID cache uses bounded oldest-entry eviction + TTL instead of clearing everything.
func TestExecutionDIDCache_BoundedOldestAndTTLEviction(t *testing.T) {
	now := time.Date(2026, 12, 15, 12, 0, 0, 0, time.UTC)
	cache := newExecutionDIDCache(3, 10*time.Minute)
	cache.now = func() time.Time { return now }

	cache.Set("exec-1", "did:web:a:agents:c1", "did:web:a:agents:t1")
	cache.Set("exec-2", "did:web:a:agents:c2", "did:web:a:agents:t2")
	cache.Set("exec-3", "did:web:a:agents:c3", "did:web:a:agents:t3")

	// Adding 4th entry must evict only the oldest (exec-1), keeping exec-2, exec-3, exec-4.
	cache.Set("exec-4", "did:web:a:agents:c4", "did:web:a:agents:t4")

	c1, t1 := cache.Get("exec-1", false)
	require.Empty(t, c1)
	require.Empty(t, t1)

	c2, t2 := cache.Get("exec-2", false)
	require.Equal(t, "did:web:a:agents:c2", c2)
	require.Equal(t, "did:web:a:agents:t2", t2)

	c3, _ := cache.Get("exec-3", false)
	require.Equal(t, "did:web:a:agents:c3", c3)
	c4, _ := cache.Get("exec-4", false)
	require.Equal(t, "did:web:a:agents:c4", c4)

	// Advance clock by 6m and add exec-5 (so exec-2/3/4 expire at +10m, exec-5 expires at +16m).
	now = now.Add(6 * time.Minute)
	cache.Set("exec-5", "did:web:a:agents:c5", "did:web:a:agents:t5")

	// Advance clock past +10m: exec-3 and exec-4 are expired, exec-5 remains valid.
	now = now.Add(5 * time.Minute)
	c3After, _ := cache.Get("exec-3", false)
	require.Empty(t, c3After)
	c4After, _ := cache.Get("exec-4", false)
	require.Empty(t, c4After)
	c5After, _ := cache.Get("exec-5", false)
	require.Equal(t, "did:web:a:agents:c5", c5After)
}
