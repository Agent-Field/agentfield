package handlers

import (
	"context"
	"errors"
	"net/http"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// predispatchSuspensionStore simulates a node that re-registered (fresh instance
// id and heartbeat) while an execution was waiting, but was suspended before the
// dispatch re-check: GetAgent returns the clean replacement record (so the
// restart wait sees the node as "back"), while the primary-key suspension lookup
// that runs right before dispatch returns an active suspension.
type predispatchSuspensionStore struct {
	*suspensionFallbackStore
	suspension *types.SuspendedNode
	// cleanLookups is how many leading lookups report "not suspended" before
	// the suspension becomes visible; it models an operator suspending the node
	// while an execution is already in flight.
	cleanLookups int
	lookups      int
}

func newPredispatchSuspensionStore(cameBack *types.AgentNode) *predispatchSuspensionStore {
	return &predispatchSuspensionStore{suspensionFallbackStore: newSuspensionFallbackStore(cameBack)}
}

func (s *predispatchSuspensionStore) GetNodeSuspension(ctx context.Context, nodeID string) (*types.SuspendedNode, error) {
	s.lookups++
	if s.lookups <= s.cleanLookups {
		return nil, nil
	}
	return s.suspension, nil
}

// The pre-dispatch suspension re-check in callAgent refuses a target that was
// suspended after the plan was prepared, without calling the agent.
func TestCallAgent_RefusesTargetSuspendedAfterPrepare(t *testing.T) {
	withRestartGrace(t, time.Second)
	observed := &types.AgentNode{
		ID:              "predispatch-node",
		DeploymentType:  "long_running",
		BaseURL:         "http://" + deadAddress(t),
		InstanceID:      "inst-old",
		LastHeartbeat:   time.Now().Add(-time.Minute),
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
	}
	store := newPredispatchSuspensionStore(observed)
	store.suspension = &types.SuspendedNode{NodeID: "predispatch-node", Reason: "frozen", Actor: "ops"}
	controller := newExecutionController(store, nil, nil, 2*time.Second, "")

	plan := testPlan(observed)
	plan.exec.AgentNodeID = observed.ID
	plan.exec.NodeID = observed.ID
	require.NoError(t, store.CreateExecutionRecord(context.Background(), plan.exec))

	_, _, _, err := controller.callAgent(context.Background(), plan)
	pe := requirePrecondition(t, err, http.StatusForbidden, "agent_suspended", agentSuspendedMessage)
	require.Equal(t, "predispatch-node", pe.NodeID())
}

// retryAfterAgentRestart: the node comes back with a new instance id, but the
// suspension re-check after the wait refuses the dispatch, releases the restart
// claim, and never issues the HTTP request.
func TestRetryAfterAgentRestart_RefusesTargetSuspendedAfterWait(t *testing.T) {
	withRestartGrace(t, 3*time.Second)
	observed := &types.AgentNode{
		ID:              "restart-predispatch",
		DeploymentType:  "long_running",
		BaseURL:         "http://" + deadAddress(t),
		InstanceID:      "inst-old",
		LastHeartbeat:   time.Now().Add(-time.Minute),
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
	}
	cameBack := *observed
	cameBack.InstanceID = "inst-new"
	cameBack.LastHeartbeat = time.Now()

	store := newPredispatchSuspensionStore(&cameBack)
	store.suspension = &types.SuspendedNode{NodeID: "restart-predispatch", Reason: "frozen", Actor: "ops"}
	controller := newExecutionController(store, nil, nil, 2*time.Second, "")

	plan := testPlan(observed)
	plan.exec.AgentNodeID = observed.ID
	plan.exec.NodeID = observed.ID
	require.NoError(t, store.CreateExecutionRecord(context.Background(), plan.exec))

	_, err := controller.retryAfterAgentRestart(context.Background(), plan, errors.New("dial tcp refused"))
	pe := requirePrecondition(t, err, http.StatusForbidden, "agent_suspended", agentSuspendedMessage)
	require.Equal(t, "restart-predispatch", pe.NodeID())

	// The restart claim placed on the execution before waiting is released.
	rec, getErr := store.GetExecutionRecord(context.Background(), plan.exec.ExecutionID)
	require.NoError(t, getErr)
	require.NotNil(t, rec)
	require.Nil(t, rec.StatusReason, "awaiting-restart claim must be cleared")
}

// callAgent surfaces the precondition error produced inside the restart retry
// unchanged (403 agent_suspended) when the target is suspended while a dial
// failure is being absorbed, instead of wrapping it as "agent call failed".
func TestCallAgent_PropagatesSuspensionFromRestartRetry(t *testing.T) {
	withRestartGrace(t, 3*time.Second)
	observed := &types.AgentNode{
		ID:              "restart-propagate",
		DeploymentType:  "long_running",
		BaseURL:         "http://" + deadAddress(t),
		InstanceID:      "inst-old",
		LastHeartbeat:   time.Now().Add(-time.Minute),
		HealthStatus:    types.HealthStatusActive,
		LifecycleStatus: types.AgentStatusReady,
	}
	cameBack := *observed
	cameBack.InstanceID = "inst-new"
	cameBack.LastHeartbeat = time.Now()

	store := newPredispatchSuspensionStore(&cameBack)
	store.suspension = &types.SuspendedNode{NodeID: "restart-propagate", Reason: "frozen", Actor: "ops"}
	// The pre-dispatch check in callAgent still sees an active node; the
	// suspension is only visible to the re-check inside the restart retry.
	store.cleanLookups = 1
	controller := newExecutionController(store, nil, nil, 2*time.Second, "")

	plan := testPlan(observed)
	plan.exec.AgentNodeID = observed.ID
	plan.exec.NodeID = observed.ID
	require.NoError(t, store.CreateExecutionRecord(context.Background(), plan.exec))

	_, _, _, err := controller.callAgent(context.Background(), plan)
	pe := requirePrecondition(t, err, http.StatusForbidden, "agent_suspended", agentSuspendedMessage)
	require.Equal(t, "restart-propagate", pe.NodeID())
	require.NotContains(t, err.Error(), "agent call failed")
	require.Greater(t, store.lookups, 1, "the suspension must have been caught by the retry re-check, not the pre-dispatch check")
}
