package handlers

import (
	"context"
	"errors"
	"net/http"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// suspensionFallbackStore is a lightweight ExecutionStore that does NOT implement
// nodeSuspensionReader, so checkNodeSuspendedDirect exercises its GetAgent /
// ListAgentVersions fallback path. Every result is overridable per field.
type suspensionFallbackStore struct {
	*testExecutionStorage
	getAgentErr     error
	listVersionsErr error
	versions        []*types.AgentNode
	exec            *types.Execution
	execErr         error
	wf              *types.WorkflowExecution
	wfErr           error
}

func (s *suspensionFallbackStore) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	if s.getAgentErr != nil {
		return nil, s.getAgentErr
	}
	return s.testExecutionStorage.GetAgent(ctx, id)
}

func (s *suspensionFallbackStore) ListAgentVersions(ctx context.Context, id string) ([]*types.AgentNode, error) {
	if s.listVersionsErr != nil {
		return nil, s.listVersionsErr
	}
	if s.versions != nil {
		return s.versions, nil
	}
	return nil, nil
}

func (s *suspensionFallbackStore) GetExecutionRecord(ctx context.Context, executionID string) (*types.Execution, error) {
	if s.execErr != nil {
		return nil, s.execErr
	}
	if s.exec != nil {
		return s.exec, nil
	}
	return s.testExecutionStorage.GetExecutionRecord(ctx, executionID)
}

func (s *suspensionFallbackStore) GetWorkflowExecution(ctx context.Context, executionID string) (*types.WorkflowExecution, error) {
	if s.wfErr != nil {
		return nil, s.wfErr
	}
	if s.wf != nil {
		return s.wf, nil
	}
	return s.testExecutionStorage.GetWorkflowExecution(ctx, executionID)
}

// suspensionReaderStore adds the nodeSuspensionReader interface to the fallback
// store, so checkNodeSuspendedDirect uses the primary-key lookup instead.
type suspensionReaderStore struct {
	*suspensionFallbackStore
	suspension     *types.SuspendedNode
	suspensionErr  error
	didDoc         *types.DIDDocumentRecord
	didDocErr      error
	nodeIDByDID    string
	nodeIDByDIDErr error
}

func (s *suspensionReaderStore) GetNodeSuspension(ctx context.Context, nodeID string) (*types.SuspendedNode, error) {
	if s.suspensionErr != nil {
		return nil, s.suspensionErr
	}
	return s.suspension, nil
}

func (s *suspensionReaderStore) GetDIDDocument(ctx context.Context, did string) (*types.DIDDocumentRecord, error) {
	if s.didDocErr != nil {
		return nil, s.didDocErr
	}
	return s.didDoc, nil
}

func (s *suspensionReaderStore) GetAgentNodeIDByDID(ctx context.Context, did string) (string, error) {
	if s.nodeIDByDIDErr != nil {
		return "", s.nodeIDByDIDErr
	}
	return s.nodeIDByDID, nil
}

func newSuspensionFallbackStore(agent *types.AgentNode) *suspensionFallbackStore {
	return &suspensionFallbackStore{testExecutionStorage: newTestExecutionStorage(agent)}
}

func newSuspensionReaderStore(agent *types.AgentNode) *suspensionReaderStore {
	return &suspensionReaderStore{suspensionFallbackStore: newSuspensionFallbackStore(agent)}
}

func requirePrecondition(t *testing.T, err error, status int, code, message string) *executionPreconditionError {
	t.Helper()
	require.Error(t, err)
	var pe *executionPreconditionError
	require.ErrorAs(t, err, &pe)
	require.Equal(t, status, pe.HTTPStatusCode())
	require.Equal(t, code, pe.ErrorCode())
	require.Equal(t, message, pe.Error())
	return pe
}

// checkTargetSuspension trusts the joined Suspension on an already-fetched agent
// and only falls back to a store lookup when no agent record was supplied.
func TestCheckTargetSuspension(t *testing.T) {
	ctx := context.Background()

	t.Run("empty node id is never suspended", func(t *testing.T) {
		require.NoError(t, checkTargetSuspension(ctx, nil, "", nil))
		// Even a suspended agent record is ignored for an empty node id.
		require.NoError(t, checkTargetSuspension(ctx, nil, "", &types.AgentNode{Suspension: &types.NodeSuspensionInfo{}}))
	})

	t.Run("joined suspension on the agent record", func(t *testing.T) {
		suspended := &types.AgentNode{ID: "n1", Suspension: &types.NodeSuspensionInfo{Reason: "r"}}
		pe := requirePrecondition(t, checkTargetSuspension(ctx, nil, "n1", suspended), http.StatusForbidden, "agent_suspended", agentSuspendedMessage)
		require.Equal(t, "n1", pe.NodeID())
		require.Equal(t, ErrorCategoryAgentError, pe.Category())
	})

	t.Run("agent record without suspension skips the store", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.suspensionErr = errors.New("store must not be consulted when an agent record is supplied")
		require.NoError(t, checkTargetSuspension(ctx, store, "n1", &types.AgentNode{ID: "n1"}))
	})

	t.Run("no agent record delegates to the direct lookup", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.suspension = &types.SuspendedNode{NodeID: "n1"}
		_ = requirePrecondition(t, checkTargetSuspension(ctx, store, "n1", nil), http.StatusForbidden, "agent_suspended", agentSuspendedMessage)
		store.suspension = nil
		require.NoError(t, checkTargetSuspension(ctx, store, "n1", nil))
	})
}

// checkNodeSuspendedDirect uses the primary-key lookup when the store supports
// it, fails closed with 503 on lookup errors, and otherwise falls back to
// GetAgent / ListAgentVersions on lightweight stores.
func TestCheckNodeSuspendedDirect(t *testing.T) {
	ctx := context.Background()

	t.Run("empty node id or nil store", func(t *testing.T) {
		require.NoError(t, checkNodeSuspendedDirect(ctx, nil, "n1"))
		require.NoError(t, checkNodeSuspendedDirect(ctx, newSuspensionReaderStore(nil), ""))
	})

	t.Run("primary-key lookup", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.suspension = &types.SuspendedNode{NodeID: "n1"}
		_ = requirePrecondition(t, checkNodeSuspendedDirect(ctx, store, "n1"), http.StatusForbidden, "agent_suspended", agentSuspendedMessage)

		store.suspension = nil
		require.NoError(t, checkNodeSuspendedDirect(ctx, store, "n1"))

		store.suspensionErr = errors.New("db down")
		_ = requirePrecondition(t, checkNodeSuspendedDirect(ctx, store, "n1"), http.StatusServiceUnavailable, "suspension_check_failed", "unable to verify suspension state")
	})

	t.Run("fallback GetAgent reports the joined suspension", func(t *testing.T) {
		store := newSuspensionFallbackStore(&types.AgentNode{ID: "n1", Suspension: &types.NodeSuspensionInfo{Reason: "joined"}})
		pe := requirePrecondition(t, checkNodeSuspendedDirect(ctx, store, "n1"), http.StatusForbidden, "agent_suspended", agentSuspendedMessage)
		require.Equal(t, "n1", pe.NodeID())

		store = newSuspensionFallbackStore(&types.AgentNode{ID: "n1"})
		require.NoError(t, checkNodeSuspendedDirect(ctx, store, "n1"))
	})

	t.Run("fallback GetAgent error with versioned rows", func(t *testing.T) {
		store := newSuspensionFallbackStore(nil)
		store.getAgentErr = errors.New("no such agent")
		store.versions = []*types.AgentNode{{ID: "n1", Version: "v1", Suspension: &types.NodeSuspensionInfo{Reason: "v"}}}
		_ = requirePrecondition(t, checkNodeSuspendedDirect(ctx, store, "n1"), http.StatusForbidden, "agent_suspended", agentSuspendedMessage)

		store.versions = []*types.AgentNode{{ID: "n1", Version: "v1"}, nil}
		require.NoError(t, checkNodeSuspendedDirect(ctx, store, "n1"))

		store.versions = []*types.AgentNode{nil}
		require.NoError(t, checkNodeSuspendedDirect(ctx, store, "n1"))
	})

	t.Run("fallback GetAgent error without versions", func(t *testing.T) {
		store := newSuspensionFallbackStore(nil)
		store.getAgentErr = storage.ErrNodeNotFound
		require.NoError(t, checkNodeSuspendedDirect(ctx, store, "n1"))

		store.getAgentErr = errors.New("agent not found in registry")
		require.NoError(t, checkNodeSuspendedDirect(ctx, store, "n1"))

		store.getAgentErr = errors.New("connection refused")
		_ = requirePrecondition(t, checkNodeSuspendedDirect(ctx, store, "n1"), http.StatusServiceUnavailable, "suspension_check_failed", "unable to verify suspension state")

		// Version listing that also fails falls through to the same fail-closed error.
		store.listVersionsErr = errors.New("list failed")
		_ = requirePrecondition(t, checkNodeSuspendedDirect(ctx, store, "n1"), http.StatusServiceUnavailable, "suspension_check_failed", "unable to verify suspension state")
	})
}

func TestIsAgentNotFoundError(t *testing.T) {
	require.False(t, isAgentNotFoundError(nil))
	require.True(t, isAgentNotFoundError(storage.ErrNodeNotFound))
	require.True(t, isAgentNotFoundError(errors.New("agent Node NOT Found")))
	require.False(t, isAgentNotFoundError(errors.New("connection refused")))
	require.True(t, isAgentNotFoundError(errors.Join(storage.ErrNodeNotFound, errors.New("wrapped"))))
}

func TestSuspensionPreconditionErrors(t *testing.T) {
	suspended := newAgentSuspendedError("node-9")
	require.Equal(t, http.StatusForbidden, suspended.HTTPStatusCode())
	require.Equal(t, ErrorCategoryAgentError, suspended.Category())
	require.Equal(t, "agent_suspended", suspended.ErrorCode())
	require.Equal(t, "node-9", suspended.NodeID())
	require.Equal(t, agentSuspendedMessage, suspended.Error())

	failed := newSuspensionCheckFailedError()
	require.Equal(t, http.StatusServiceUnavailable, failed.HTTPStatusCode())
	require.Equal(t, ErrorCategoryInternal, failed.Category())
	require.Equal(t, "suspension_check_failed", failed.ErrorCode())
	require.Empty(t, failed.NodeID())
	require.Equal(t, "unable to verify suspension state", failed.Error())
}

// Caller identity comes from the verified DID and/or the parent execution; any
// lookup error fails closed and a suspended caller is refused with 403.
func TestCheckCallerSuspension(t *testing.T) {
	ctx := context.Background()

	t.Run("no identity is a no-op", func(t *testing.T) {
		require.NoError(t, checkCallerSuspension(ctx, nil, "  ", nil, nil))
		require.NoError(t, checkCallerSuspension(ctx, newSuspensionReaderStore(nil), "", nil, map[string]interface{}{"unrelated": "x"}))
	})

	t.Run("verified DID resolves to a suspended node", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.didDoc = &types.DIDDocumentRecord{DID: "did:web:x", AgentID: " caller-node "}
		// Caller lookup finds the suspension; the reader returns it for the caller only.
		store.suspension = &types.SuspendedNode{NodeID: "caller-node"}
		pe := requirePrecondition(t, checkCallerSuspension(ctx, store, " did:web:x ", nil, nil), http.StatusForbidden, "agent_suspended", agentSuspendedMessage)
		require.Equal(t, "caller-node", pe.NodeID())
	})

	t.Run("verified DID resolves to an active node", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.didDoc = &types.DIDDocumentRecord{DID: "did:web:x", AgentID: "caller-node"}
		require.NoError(t, checkCallerSuspension(ctx, store, "did:web:x", nil, nil))
	})

	t.Run("DID resolution error fails closed", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.didDocErr = errors.New("did table unavailable")
		_ = requirePrecondition(t, checkCallerSuspension(ctx, store, "did:web:x", nil, nil), http.StatusServiceUnavailable, "suspension_check_failed", "unable to verify suspension state")
	})

	t.Run("primary-key suspension lookup error for the caller fails closed", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.didDoc = &types.DIDDocumentRecord{DID: "did:web:x", AgentID: "caller-node"}
		store.suspensionErr = errors.New("db down")
		_ = requirePrecondition(t, checkCallerSuspension(ctx, store, "did:web:x", nil, nil), http.StatusServiceUnavailable, "suspension_check_failed", "unable to verify suspension state")
	})

	t.Run("parent execution resolves to a suspended node", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.exec = &types.Execution{ExecutionID: "exec-1", AgentNodeID: "parent-node"}
		store.suspension = &types.SuspendedNode{NodeID: "parent-node"}
		parent := " exec-1 "
		pe := requirePrecondition(t, checkCallerSuspension(ctx, store, "", &parent, nil), http.StatusForbidden, "agent_suspended", agentSuspendedMessage)
		require.Equal(t, "parent-node", pe.NodeID())
	})

	t.Run("parent execution resolves to an active node", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.exec = &types.Execution{ExecutionID: "exec-1", NodeID: "parent-node"}
		require.NoError(t, checkCallerSuspension(ctx, store, "", nil, map[string]interface{}{"execution_id": "exec-1"}))
	})

	t.Run("parent execution lookup error fails closed", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.execErr = errors.New("executions table unavailable")
		_ = requirePrecondition(t, checkCallerSuspension(ctx, store, "", nil, map[string]interface{}{"parent_execution_id": "exec-1"}), http.StatusServiceUnavailable, "suspension_check_failed", "unable to verify suspension state")
	})

	t.Run("parent execution suspension lookup error fails closed", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.exec = &types.Execution{ExecutionID: "exec-1", AgentNodeID: "parent-node"}
		store.suspensionErr = errors.New("db down")
		_ = requirePrecondition(t, checkCallerSuspension(ctx, store, "", nil, map[string]interface{}{"caller_execution_id": "exec-1"}), http.StatusServiceUnavailable, "suspension_check_failed", "unable to verify suspension state")
	})

	t.Run("same node from DID and parent execution is checked once", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.didDoc = &types.DIDDocumentRecord{DID: "did:web:x", AgentID: "shared-node"}
		store.exec = &types.Execution{ExecutionID: "exec-1", AgentNodeID: "shared-node"}
		store.suspension = &types.SuspendedNode{NodeID: "shared-node"}
		// The DID check already refused the call; the parent path must not be consulted.
		_ = requirePrecondition(t, checkCallerSuspension(ctx, store, "did:web:x", nil, map[string]interface{}{"parent_execution_id": "exec-1"}), http.StatusForbidden, "agent_suspended", agentSuspendedMessage)
	})

	t.Run("unknown DID and unknown parent execution are allowed", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		require.NoError(t, checkCallerSuspension(ctx, store, "did:web:unknown", nil, map[string]interface{}{"parent_execution_id": "missing"}))
	})
}

func TestResolveNodeIDByVerifiedDID(t *testing.T) {
	ctx := context.Background()

	t.Run("nil store or empty did", func(t *testing.T) {
		nodeID, err := resolveNodeIDByVerifiedDID(ctx, nil, "did:web:x")
		require.NoError(t, err)
		require.Empty(t, nodeID)
		nodeID, err = resolveNodeIDByVerifiedDID(ctx, newSuspensionReaderStore(nil), "")
		require.NoError(t, err)
		require.Empty(t, nodeID)
	})

	t.Run("did document resolves the node and is trimmed", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.didDoc = &types.DIDDocumentRecord{DID: "did:web:x", AgentID: "  caller-node  "}
		nodeID, err := resolveNodeIDByVerifiedDID(ctx, store, "did:web:x")
		require.NoError(t, err)
		require.Equal(t, "caller-node", nodeID)
	})

	t.Run("did document error other than not-found is returned", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.didDocErr = errors.New("did table unavailable")
		_, err := resolveNodeIDByVerifiedDID(ctx, store, "did:web:x")
		require.ErrorContains(t, err, "did table unavailable")
	})

	t.Run("did document not found falls through to agent_dids", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.didDocErr = storage.ErrDIDDocumentNotFound
		store.nodeIDByDID = " key-node "
		nodeID, err := resolveNodeIDByVerifiedDID(ctx, store, "did:key:x")
		require.NoError(t, err)
		require.Equal(t, "key-node", nodeID)
	})

	t.Run("blank did document agent id falls through to agent_dids", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.didDoc = &types.DIDDocumentRecord{DID: "did:web:x", AgentID: "   "}
		store.nodeIDByDID = "key-node"
		nodeID, err := resolveNodeIDByVerifiedDID(ctx, store, "did:web:x")
		require.NoError(t, err)
		require.Equal(t, "key-node", nodeID)
	})

	t.Run("agent_dids error is returned", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.nodeIDByDIDErr = errors.New("agent_dids unavailable")
		_, err := resolveNodeIDByVerifiedDID(ctx, store, "did:key:x")
		require.ErrorContains(t, err, "agent_dids unavailable")
	})

	t.Run("unknown everywhere resolves to empty", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		nodeID, err := resolveNodeIDByVerifiedDID(ctx, store, "did:key:x")
		require.NoError(t, err)
		require.Empty(t, nodeID)
	})

	t.Run("store without lookup interfaces resolves to empty", func(t *testing.T) {
		nodeID, err := resolveNodeIDByVerifiedDID(ctx, newSuspensionFallbackStore(nil), "did:key:x")
		require.NoError(t, err)
		require.Empty(t, nodeID)
	})
}

func TestExtractCallerExecutionID(t *testing.T) {
	require.Empty(t, extractCallerExecutionID(nil, nil))
	blank := "   "
	require.Empty(t, extractCallerExecutionID(&blank, nil))
	require.Equal(t, "exec-1", extractCallerExecutionID(execIDPtr(" exec-1 "), nil))

	require.Empty(t, extractCallerExecutionID(nil, map[string]interface{}{}))
	require.Empty(t, extractCallerExecutionID(nil, map[string]interface{}{"parent_execution_id": 42, "caller_execution_id": "  ", "execution_id": ""}))
	require.Equal(t, "exec-2", extractCallerExecutionID(nil, map[string]interface{}{"parent_execution_id": "exec-2"}))
	require.Equal(t, "exec-3", extractCallerExecutionID(nil, map[string]interface{}{"caller_execution_id": "exec-3"}))
	require.Equal(t, "exec-4", extractCallerExecutionID(nil, map[string]interface{}{"execution_id": " exec-4 "}))
	// Header wins over request context.
	require.Equal(t, "exec-1", extractCallerExecutionID(execIDPtr("exec-1"), map[string]interface{}{"parent_execution_id": "exec-9"}))
}

func execIDPtr(s string) *string { return &s }

func TestResolveNodeIDByExecutionID(t *testing.T) {
	ctx := context.Background()

	t.Run("nil store or empty execution id", func(t *testing.T) {
		nodeID, err := resolveNodeIDByExecutionID(ctx, nil, "exec-1")
		require.NoError(t, err)
		require.Empty(t, nodeID)
		nodeID, err = resolveNodeIDByExecutionID(ctx, newSuspensionReaderStore(nil), "")
		require.NoError(t, err)
		require.Empty(t, nodeID)
	})

	t.Run("execution record agent node id", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.exec = &types.Execution{ExecutionID: "exec-1", AgentNodeID: " node-a ", NodeID: "node-b"}
		nodeID, err := resolveNodeIDByExecutionID(ctx, store, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "node-a", nodeID)
	})

	t.Run("execution record falls back to node id", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.exec = &types.Execution{ExecutionID: "exec-1", NodeID: " node-b "}
		nodeID, err := resolveNodeIDByExecutionID(ctx, store, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "node-b", nodeID)
	})

	t.Run("execution record lookup error", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.execErr = errors.New("executions table unavailable")
		_, err := resolveNodeIDByExecutionID(ctx, store, "exec-1")
		require.ErrorContains(t, err, "executions table unavailable")
	})

	t.Run("workflow execution resolves the node", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.wf = &types.WorkflowExecution{ExecutionID: "exec-1", AgentNodeID: " node-wf "}
		nodeID, err := resolveNodeIDByExecutionID(ctx, store, "exec-1")
		require.NoError(t, err)
		require.Equal(t, "node-wf", nodeID)
	})

	t.Run("workflow execution lookup error", func(t *testing.T) {
		store := newSuspensionReaderStore(nil)
		store.wfErr = errors.New("workflow executions table unavailable")
		_, err := resolveNodeIDByExecutionID(ctx, store, "exec-1")
		require.ErrorContains(t, err, "workflow executions table unavailable")
	})

	t.Run("nothing found resolves to empty", func(t *testing.T) {
		nodeID, err := resolveNodeIDByExecutionID(ctx, newSuspensionReaderStore(nil), "exec-1")
		require.NoError(t, err)
		require.Empty(t, nodeID)
	})
}
