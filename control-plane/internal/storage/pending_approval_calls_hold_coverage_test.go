package storage

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func setupPendingApprovalCovDB(t *testing.T) (*LocalStorage, context.Context) {
	t.Helper()
	ctx := context.Background()
	tmp := t.TempDir()
	ls := NewLocalStorage(LocalStorageConfig{})
	err := ls.Initialize(ctx, StorageConfig{
		Mode: "local",
		Local: LocalStorageConfig{
			DatabasePath: filepath.Join(tmp, "pa_cov.db"),
			KVStorePath:  filepath.Join(tmp, "pa_cov.bolt"),
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	t.Cleanup(func() { _ = ls.Close(ctx) })
	return ls, ctx
}

func TestPendingApprovalCalls_ValidationCapsAndCleanupEdgeCases(t *testing.T) {
	ls, ctx := setupPendingApprovalCovDB(t)

	// pendingApprovalCallToModel defaults empty State and zero timestamps.
	now := time.Now().UTC()
	m := pendingApprovalCallToModel(&types.PendingApprovalCall{
		ExecutionID: "e-default",
		AgentNodeID: "a-default",
		ExpiresAt:   now.Add(time.Minute),
	})
	require.Equal(t, types.PendingApprovalCallStateHeld, m.State)
	require.False(t, m.HeldAt.IsZero())
	require.False(t, m.UpdatedAt.IsZero())

	// CreatePendingApprovalCall validation errors.
	require.Error(t, ls.CreatePendingApprovalCall(ctx, nil))
	require.Error(t, ls.CreatePendingApprovalCall(ctx, &types.PendingApprovalCall{AgentNodeID: "a"}))
	require.Error(t, ls.CreatePendingApprovalCall(ctx, &types.PendingApprovalCall{ExecutionID: "e"}))

	// Duplicate ExecutionID causes create error.
	validCall := &types.PendingApprovalCall{
		ExecutionID: "dup-exec",
		AgentNodeID: "agent-1",
		Kind:        types.PendingApprovalCallKindExecute,
		State:       types.PendingApprovalCallStateHeld,
		HeldAt:      now,
		ExpiresAt:   now.Add(time.Hour),
	}
	require.NoError(t, ls.CreatePendingApprovalCall(ctx, validCall))
	require.Error(t, ls.CreatePendingApprovalCall(ctx, &types.PendingApprovalCall{
		ExecutionID: "dup-exec",
		AgentNodeID: "agent-1",
		ExpiresAt:   now.Add(time.Hour),
	}))

	// CreateExecutionWithPendingApprovalCall validation errors.
	require.Error(t, ls.CreateExecutionWithPendingApprovalCall(ctx, nil, validCall, 10, 100))
	require.Error(t, ls.CreateExecutionWithPendingApprovalCall(ctx, &types.Execution{ExecutionID: "x"}, nil, 10, 100))
	require.Error(t, ls.CreateExecutionWithPendingApprovalCall(ctx, &types.Execution{ExecutionID: "x"}, &types.PendingApprovalCall{AgentNodeID: "a"}, 10, 100))
	require.Error(t, ls.CreateExecutionWithPendingApprovalCall(ctx, &types.Execution{ExecutionID: "x"}, &types.PendingApprovalCall{ExecutionID: "x"}, 10, 100))

	// CreateExecutionWithPendingApprovalCall with zero StartedAt and Notes.
	execWithNotes := &types.Execution{
		ExecutionID: "exec-notes",
		RunID:       "run-notes",
		AgentNodeID: "agent-notes",
		NodeID:      "agent-notes",
		ReasonerID:  "r1",
		Status:      types.ExecutionStatusWaiting,
		Notes:       []types.ExecutionNote{{Message: "held", Timestamp: now}},
	}
	callWithNotes := &types.PendingApprovalCall{
		ExecutionID: "exec-notes",
		AgentNodeID: "agent-notes",
		Kind:        types.PendingApprovalCallKindExecute,
		ExpiresAt:   now.Add(time.Hour),
	}
	require.NoError(t, ls.CreateExecutionWithPendingApprovalCall(ctx, execWithNotes, callWithNotes, 10, 100))
	require.False(t, execWithNotes.StartedAt.IsZero())

	// Total cap exceeded error.
	err := ls.CreateExecutionWithPendingApprovalCall(ctx, &types.Execution{
		ExecutionID: "exec-cap-tot",
		RunID:       "run-cap-tot",
		AgentNodeID: "agent-other",
		NodeID:      "agent-other",
		ReasonerID:  "r1",
		Status:      types.ExecutionStatusWaiting,
	}, &types.PendingApprovalCall{
		ExecutionID: "exec-cap-tot",
		AgentNodeID: "agent-other",
		ExpiresAt:   now.Add(time.Hour),
	}, 10, 1)
	require.ErrorIs(t, err, ErrPendingApprovalTotalCapExceeded)

	// Claim & SettleClaimed validation errors + zero settledAt normalization.
	_, err = ls.ClaimPendingApprovalCall(ctx, "", "owner", now.Add(time.Minute))
	require.Error(t, err)
	_, err = ls.ClaimPendingApprovalCall(ctx, "exec-notes", "", now.Add(time.Minute))
	require.Error(t, err)
	_, err = ls.SettleClaimedPendingApprovalCall(ctx, "", "owner", types.PendingApprovalCallStateDispatched, time.Time{})
	require.Error(t, err)
	_, err = ls.SettleClaimedPendingApprovalCall(ctx, "exec-notes", "", types.PendingApprovalCallStateDispatched, time.Time{})
	require.Error(t, err)

	claimed, err := ls.ClaimPendingApprovalCall(ctx, "exec-notes", "owner-1", now.Add(time.Minute))
	require.NoError(t, err)
	require.True(t, claimed)
	won, err := ls.SettleClaimedPendingApprovalCall(ctx, "exec-notes", "owner-1", types.PendingApprovalCallStateDispatched, time.Time{})
	require.NoError(t, err)
	require.True(t, won)

	// SettlePendingApprovalCall with zero settledAt defaults to now.
	require.NoError(t, ls.SettlePendingApprovalCall(ctx, "dup-exec", types.PendingApprovalCallStateFailed, time.Time{}))

	// CleanupSettledPendingApprovalCalls: non-positive args return 0, nil; no old rows returns 0, nil.
	n, err := ls.CleanupSettledPendingApprovalCalls(ctx, 0, 10)
	require.NoError(t, err)
	require.Equal(t, 0, n)
	n, err = ls.CleanupSettledPendingApprovalCalls(ctx, time.Hour, 0)
	require.NoError(t, err)
	require.Equal(t, 0, n)
	n, err = ls.CleanupSettledPendingApprovalCalls(ctx, 24*time.Hour, 10)
	require.NoError(t, err)
	require.Equal(t, 0, n)

	// Cancelled context triggers gormWithContext / query error branches cleanly across all methods.
	closedCtx, cancel := context.WithCancel(ctx)
	cancel()
	_, err = ls.CountActivePendingApprovalCalls(closedCtx, "agent-1")
	require.Error(t, err)
	_, err = ls.CountTotalActivePendingApprovalCalls(closedCtx)
	require.Error(t, err)
	_, err = ls.GetPendingApprovalCall(closedCtx, "dup-exec")
	require.Error(t, err)
	_, err = ls.ListPendingApprovalCalls(closedCtx, "agent-1", []string{types.PendingApprovalCallStateHeld}, 10)
	require.Error(t, err)
	_, err = ls.ListReleasablePendingApprovalCalls(closedCtx, "agent-1", now, 10)
	require.Error(t, err)
	_, err = ls.ListExpiredPendingApprovalCalls(closedCtx, now, 10)
	require.Error(t, err)
	_, err = ls.ListDistinctPendingApprovalNodeIDs(closedCtx)
	require.Error(t, err)
	_, err = ls.ClaimPendingApprovalCall(closedCtx, "dup-exec", "o", now)
	require.Error(t, err)
	err = ls.ReleasePendingApprovalCallClaim(closedCtx, "dup-exec", "o")
	require.Error(t, err)
	err = ls.SettlePendingApprovalCall(closedCtx, "dup-exec", types.PendingApprovalCallStateFailed, now)
	require.Error(t, err)
	_, err = ls.SettleClaimedPendingApprovalCall(closedCtx, "dup-exec", "o", types.PendingApprovalCallStateFailed, now)
	require.Error(t, err)
	_, err = ls.CleanupSettledPendingApprovalCalls(closedCtx, time.Second, 10)
	require.Error(t, err)
	err = ls.CreateExecutionWithPendingApprovalCall(closedCtx, &types.Execution{ExecutionID: "c1", RunID: "r1", AgentNodeID: "a1", NodeID: "a1", ReasonerID: "fn"}, &types.PendingApprovalCall{ExecutionID: "c1", AgentNodeID: "a1", ExpiresAt: now}, 10, 100)
	require.Error(t, err)
}
