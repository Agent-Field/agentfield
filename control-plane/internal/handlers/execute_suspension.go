package handlers

import (
	"context"
	"errors"
	"net/http"
	"strings"

	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

type nodeSuspensionReader interface {
	GetNodeSuspension(ctx context.Context, nodeID string) (*types.SuspendedNode, error)
}

type didDocumentLookup interface {
	GetDIDDocument(ctx context.Context, did string) (*types.DIDDocumentRecord, error)
}

type agentNodeIDByDIDLookup interface {
	GetAgentNodeIDByDID(ctx context.Context, did string) (string, error)
}

const agentSuspendedMessage = "agent is suspended"

func newAgentSuspendedError(nodeID string) *executionPreconditionError {
	return &executionPreconditionError{
		code:      http.StatusForbidden,
		message:   agentSuspendedMessage,
		category:  ErrorCategoryAgentError,
		errorCode: "agent_suspended",
		nodeID:    nodeID,
	}
}

func newSuspensionCheckFailedError() *executionPreconditionError {
	return &executionPreconditionError{
		code:      http.StatusServiceUnavailable,
		message:   "unable to verify suspension state",
		category:  ErrorCategoryInternal,
		errorCode: "suspension_check_failed",
	}
}

// checkTargetSuspension verifies whether the target node is suspended.
// When agent is non-nil it already carries the joined suspension from storage,
// so no additional database query is issued.
func checkTargetSuspension(ctx context.Context, store ExecutionStore, nodeID string, agent *types.AgentNode) error {
	if nodeID == "" {
		return nil
	}
	if agent != nil {
		if agent.Suspension != nil {
			return newAgentSuspendedError(nodeID)
		}
		return nil
	}
	return checkNodeSuspendedDirect(ctx, store, nodeID)
}

// checkNodeSuspendedDirect performs a primary-key lookup against node_suspensions
// (when supported by store) and fails closed with 503 suspension_check_failed on
// any storage error.
func checkNodeSuspendedDirect(ctx context.Context, store ExecutionStore, nodeID string) error {
	if nodeID == "" || store == nil {
		return nil
	}
	if reader, ok := store.(nodeSuspensionReader); ok {
		susp, err := reader.GetNodeSuspension(ctx, nodeID)
		if err != nil {
			return newSuspensionCheckFailedError()
		}
		if susp != nil {
			return newAgentSuspendedError(nodeID)
		}
		return nil
	}
	// Fallback for lightweight mock ExecutionStore implementations that only
	// implement GetAgent/ListAgentVersions without nodeSuspensionReader.
	fetched, err := store.GetAgent(ctx, nodeID)
	if err != nil {
		if versions, listErr := store.ListAgentVersions(ctx, nodeID); listErr == nil && len(versions) > 0 {
			if versions[0] != nil && versions[0].Suspension != nil {
				return newAgentSuspendedError(nodeID)
			}
			return nil
		}
		if isAgentNotFoundError(err) {
			return nil
		}
		return newSuspensionCheckFailedError()
	}
	if fetched != nil && fetched.Suspension != nil {
		return newAgentSuspendedError(nodeID)
	}
	return nil
}

func isAgentNotFoundError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, storage.ErrNodeNotFound) {
		return true
	}
	return strings.Contains(strings.ToLower(err.Error()), "not found")
}

// checkCallerSuspension refuses the request if the calling node is known and suspended.
// Caller identity is derived from:
//  1. Verified caller DID (set by DIDAuthMiddleware and resolved via did_documents or
//     primary-key lookup on agent_dids).
//  2. Parent execution ID / workflow context (X-Parent-Execution-ID header or
//     context.parent_execution_id / context.caller_execution_id / context.execution_id),
//     resolved against persisted execution records to the owning agent node.
//
// Any storage error during caller resolution or suspension lookup fails closed with
// 503 suspension_check_failed.
func checkCallerSuspension(ctx context.Context, store ExecutionStore, callerDID string, parentExecID *string, reqContext map[string]interface{}) error {
	checked := make(map[string]struct{}, 2)

	if trimmedDID := strings.TrimSpace(callerDID); trimmedDID != "" {
		didNodeID, err := resolveNodeIDByVerifiedDID(ctx, store, trimmedDID)
		if err != nil {
			return newSuspensionCheckFailedError()
		}
		if didNodeID != "" {
			checked[didNodeID] = struct{}{}
			if err := checkNodeSuspendedDirect(ctx, store, didNodeID); err != nil {
				return err
			}
		}
	}

	if execID := extractCallerExecutionID(parentExecID, reqContext); execID != "" {
		parentNodeID, err := resolveNodeIDByExecutionID(ctx, store, execID)
		if err != nil {
			return newSuspensionCheckFailedError()
		}
		if parentNodeID != "" {
			if _, already := checked[parentNodeID]; !already {
				if err := checkNodeSuspendedDirect(ctx, store, parentNodeID); err != nil {
					return err
				}
			}
		}
	}

	return nil
}

func resolveNodeIDByVerifiedDID(ctx context.Context, store ExecutionStore, did string) (string, error) {
	if store == nil || did == "" {
		return "", nil
	}
	if lookup, ok := store.(didDocumentLookup); ok {
		rec, err := lookup.GetDIDDocument(ctx, did)
		if err == nil && rec != nil && strings.TrimSpace(rec.AgentID) != "" {
			return strings.TrimSpace(rec.AgentID), nil
		}
		if err != nil && !errors.Is(err, storage.ErrDIDDocumentNotFound) {
			return "", err
		}
	}
	if lookup, ok := store.(agentNodeIDByDIDLookup); ok {
		nodeID, err := lookup.GetAgentNodeIDByDID(ctx, did)
		if err != nil {
			return "", err
		}
		if trimmed := strings.TrimSpace(nodeID); trimmed != "" {
			return trimmed, nil
		}
	}
	return "", nil
}

func extractCallerExecutionID(parentExecID *string, reqContext map[string]interface{}) string {
	if parentExecID != nil {
		if trimmed := strings.TrimSpace(*parentExecID); trimmed != "" {
			return trimmed
		}
	}
	if len(reqContext) == 0 {
		return ""
	}
	for _, key := range []string{"parent_execution_id", "caller_execution_id", "execution_id"} {
		if raw, ok := reqContext[key]; ok {
			if s, ok := raw.(string); ok {
				if trimmed := strings.TrimSpace(s); trimmed != "" {
					return trimmed
				}
			}
		}
	}
	return ""
}

func resolveNodeIDByExecutionID(ctx context.Context, store ExecutionStore, executionID string) (string, error) {
	if store == nil || executionID == "" {
		return "", nil
	}
	exec, err := store.GetExecutionRecord(ctx, executionID)
	if err != nil {
		return "", err
	}
	if exec != nil {
		if id := strings.TrimSpace(exec.AgentNodeID); id != "" {
			return id, nil
		}
		if id := strings.TrimSpace(exec.NodeID); id != "" {
			return id, nil
		}
	}
	wfExec, err := store.GetWorkflowExecution(ctx, executionID)
	if err != nil {
		return "", err
	}
	if wfExec != nil {
		if id := strings.TrimSpace(wfExec.AgentNodeID); id != "" {
			return id, nil
		}
	}
	return "", nil
}
