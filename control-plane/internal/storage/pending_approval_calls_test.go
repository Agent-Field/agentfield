package storage

import (
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestPendingApprovalCalls_CRUD_FIFOAndCapCount(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	defer ls.Close(ctx)

	base := time.Now().UTC().Add(-10 * time.Minute)

	// Insert calls out of alphabetical execution_id order, including ties on HeldAt
	// to verify strict ORDER BY held_at ASC, id ASC.
	calls := []*types.PendingApprovalCall{
		{
			ExecutionID:   "exec-z-first",
			AgentNodeID:   "agent-a",
			Kind:          types.PendingApprovalCallKindExecute,
			CallerDID:     "did:web:localhost:agents:caller-1",
			TargetDID:     "did:web:localhost:agents:agent-a",
			TargetType:    "reasoner",
			ExecutionMode: "async",
			HeldAt:        base,
			ExpiresAt:     base.Add(30 * time.Minute),
		},
		{
			ExecutionID:   "exec-a-second",
			AgentNodeID:   "agent-a",
			Kind:          types.PendingApprovalCallKindExecute,
			CallerDID:     "did:web:localhost:agents:caller-1",
			TargetDID:     "did:web:localhost:agents:agent-a",
			TargetType:    "reasoner",
			ExecutionMode: "sync",
			HeldAt:        base, // same timestamp -> tie-broken by id ASC
			ExpiresAt:     base.Add(30 * time.Minute),
		},
		{
			ExecutionID:    "exec-b-third",
			AgentNodeID:    "agent-a",
			Kind:           types.PendingApprovalCallKindTrigger,
			InboundEventID: "ev-1",
			TriggerID:      "trig-1",
			ParentVCID:     "vc-1",
			RequestID:      "req-1",
			HeldAt:         base.Add(time.Second),
			ExpiresAt:      base.Add(2 * time.Minute), // already expired relative to now
		},
		{
			ExecutionID: "exec-other-agent",
			AgentNodeID: "agent-b",
			Kind:        types.PendingApprovalCallKindExecute,
			HeldAt:      base.Add(2 * time.Second),
			ExpiresAt:   base.Add(30 * time.Minute),
		},
	}

	for _, c := range calls {
		require.NoError(t, ls.CreatePendingApprovalCall(ctx, c))
		require.NotZero(t, c.ID)
	}

	// Per-agent and total active counts.
	cntA, err := ls.CountActivePendingApprovalCalls(ctx, "agent-a")
	require.NoError(t, err)
	require.Equal(t, 3, cntA)

	cntB, err := ls.CountActivePendingApprovalCalls(ctx, "agent-b")
	require.NoError(t, err)
	require.Equal(t, 1, cntB)

	total, err := ls.CountTotalActivePendingApprovalCalls(ctx)
	require.NoError(t, err)
	require.Equal(t, 4, total)

	// Distinct active node IDs.
	nodes, err := ls.ListDistinctPendingApprovalNodeIDs(ctx)
	require.NoError(t, err)
	require.Equal(t, []string{"agent-a", "agent-b"}, nodes)

	// Strict FIFO ordering.
	listed, err := ls.ListPendingApprovalCalls(ctx, "agent-a", []string{types.PendingApprovalCallStateHeld}, 10)
	require.NoError(t, err)
	require.Len(t, listed, 3)
	require.Equal(t, "exec-z-first", listed[0].ExecutionID)
	require.Equal(t, "exec-a-second", listed[1].ExecutionID)
	require.Equal(t, "exec-b-third", listed[2].ExecutionID)
	require.Equal(t, "ev-1", listed[2].InboundEventID)
	require.Equal(t, "trig-1", listed[2].TriggerID)
	require.Equal(t, "vc-1", listed[2].ParentVCID)
	require.Equal(t, "req-1", listed[2].RequestID)

	// Expired listing.
	expired, err := ls.ListExpiredPendingApprovalCalls(ctx, time.Now().UTC(), 10)
	require.NoError(t, err)
	require.Len(t, expired, 1)
	require.Equal(t, "exec-b-third", expired[0].ExecutionID)

	// Settle reduces active count and cleanup deletes old settled rows.
	oldSettled := time.Now().UTC().Add(-2 * time.Hour)
	require.NoError(t, ls.SettlePendingApprovalCall(ctx, "exec-z-first", types.PendingApprovalCallStateDispatched, oldSettled))

	cntA, err = ls.CountActivePendingApprovalCalls(ctx, "agent-a")
	require.NoError(t, err)
	require.Equal(t, 2, cntA)

	total, err = ls.CountTotalActivePendingApprovalCalls(ctx)
	require.NoError(t, err)
	require.Equal(t, 3, total)

	got, err := ls.GetPendingApprovalCall(ctx, "exec-z-first")
	require.NoError(t, err)
	require.NotNil(t, got)
	require.Equal(t, types.PendingApprovalCallStateDispatched, got.State)
	require.NotNil(t, got.SettledAt)

	cleaned, err := ls.CleanupSettledPendingApprovalCalls(ctx, time.Hour, 10)
	require.NoError(t, err)
	require.Equal(t, 1, cleaned)

	gone, err := ls.GetPendingApprovalCall(ctx, "exec-z-first")
	require.NoError(t, err)
	require.Nil(t, gone)
}

func TestPendingApprovalCalls_AtomicClaimSingleWinnerAndLeaseReclaim(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	defer ls.Close(ctx)

	now := time.Now().UTC()
	require.NoError(t, ls.CreatePendingApprovalCall(ctx, &types.PendingApprovalCall{
		ExecutionID: "exec-race-1",
		AgentNodeID: "agent-race",
		Kind:        types.PendingApprovalCallKindExecute,
		HeldAt:      now,
		ExpiresAt:   now.Add(30 * time.Minute),
	}))

	const goroutines = 12
	var winners atomic.Int32
	var winningOwner atomic.Value
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < goroutines; i++ {
		wg.Add(1)
		owner := "replica-" + string(rune('a'+i))
		go func(ownerID string) {
			defer wg.Done()
			<-start
			ok, err := ls.ClaimPendingApprovalCall(ctx, "exec-race-1", ownerID, time.Now().UTC().Add(30*time.Second))
			if err == nil && ok {
				winners.Add(1)
				winningOwner.Store(ownerID)
			}
		}(owner)
	}
	close(start)
	wg.Wait()

	require.Equal(t, int32(1), winners.Load(), "exactly one contender must win the claim")
	owner := winningOwner.Load().(string)

	// Releasing the claim by a non-owner is a no-op; releasing by owner returns state to 'held'.
	require.NoError(t, ls.ReleasePendingApprovalCallClaim(ctx, "exec-race-1", "other-replica"))
	row, err := ls.GetPendingApprovalCall(ctx, "exec-race-1")
	require.NoError(t, err)
	require.Equal(t, types.PendingApprovalCallStateReleasing, row.State)

	require.NoError(t, ls.ReleasePendingApprovalCallClaim(ctx, "exec-race-1", owner))
	row, err = ls.GetPendingApprovalCall(ctx, "exec-race-1")
	require.NoError(t, err)
	require.Equal(t, types.PendingApprovalCallStateHeld, row.State)
	require.Nil(t, row.LeaseOwner)

	// Claim with an already-expired lease to simulate a crashed replica.
	ok, err := ls.ClaimPendingApprovalCall(ctx, "exec-race-1", "crashed-replica", time.Now().UTC().Add(-time.Second))
	require.NoError(t, err)
	require.True(t, ok)

	// Another replica must be able to reclaim the expired lease.
	ok, err = ls.ClaimPendingApprovalCall(ctx, "exec-race-1", "healthy-replica", time.Now().UTC().Add(30*time.Second))
	require.NoError(t, err)
	require.True(t, ok)

	row, err = ls.GetPendingApprovalCall(ctx, "exec-race-1")
	require.NoError(t, err)
	require.Equal(t, types.PendingApprovalCallStateReleasing, row.State)
	require.NotNil(t, row.LeaseOwner)
	require.Equal(t, "healthy-replica", *row.LeaseOwner)

	// L3: SettleClaimedPendingApprovalCall refuses a former lease owner and only
	// lets the current lease owner settle the row.
	won, err := ls.SettleClaimedPendingApprovalCall(ctx, "exec-race-1", "crashed-replica", types.PendingApprovalCallStateFailed, time.Now().UTC())
	require.NoError(t, err)
	require.False(t, won, "stale lease owner must not settle a reclaimed row")
	row, err = ls.GetPendingApprovalCall(ctx, "exec-race-1")
	require.NoError(t, err)
	require.Equal(t, types.PendingApprovalCallStateReleasing, row.State)

	won, err = ls.SettleClaimedPendingApprovalCall(ctx, "exec-race-1", "healthy-replica", types.PendingApprovalCallStateDispatched, time.Now().UTC())
	require.NoError(t, err)
	require.True(t, won)
	row, err = ls.GetPendingApprovalCall(ctx, "exec-race-1")
	require.NoError(t, err)
	require.Equal(t, types.PendingApprovalCallStateDispatched, row.State)
}

func TestPendingApprovalCalls_ListReleasableIncludesExpiredLeases(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	defer ls.Close(ctx)

	now := time.Now().UTC()
	for i, id := range []string{"exec-held", "exec-expired-lease", "exec-active-lease"} {
		require.NoError(t, ls.CreatePendingApprovalCall(ctx, &types.PendingApprovalCall{
			ExecutionID: id,
			AgentNodeID: "agent-lease",
			Kind:        types.PendingApprovalCallKindExecute,
			HeldAt:      now.Add(time.Duration(i) * time.Second),
			ExpiresAt:   now.Add(30 * time.Minute),
		}))
	}

	ok, err := ls.ClaimPendingApprovalCall(ctx, "exec-expired-lease", "dead-replica", now.Add(-time.Second))
	require.NoError(t, err)
	require.True(t, ok)

	ok, err = ls.ClaimPendingApprovalCall(ctx, "exec-active-lease", "live-replica", now.Add(time.Minute))
	require.NoError(t, err)
	require.True(t, ok)

	releasable, err := ls.ListReleasablePendingApprovalCalls(ctx, "agent-lease", now, 10)
	require.NoError(t, err)
	require.Len(t, releasable, 2)
	require.Equal(t, "exec-held", releasable[0].ExecutionID)
	require.Equal(t, "exec-expired-lease", releasable[1].ExecutionID)
}

func TestPendingApprovalCalls_AtomicCreateWithCapsAndRollback(t *testing.T) {
	ls, ctx := setupLocalStorage(t)
	defer ls.Close(ctx)

	now := time.Now().UTC()
	reason := types.ExecutionReasonWaitingForAgentApproval

	// Pre-populate 2 active holds for agent-cap.
	for i := 0; i < 2; i++ {
		execID := "exec-pre-" + string(rune('a'+i))
		require.NoError(t, ls.CreateExecutionWithPendingApprovalCall(ctx, &types.Execution{
			ExecutionID:  execID,
			RunID:        "run-pre",
			AgentNodeID:  "agent-cap",
			ReasonerID:   "work",
			NodeID:       "agent-cap",
			Status:       types.ExecutionStatusWaiting,
			StatusReason: &reason,
			StartedAt:    now,
		}, &types.PendingApprovalCall{
			ExecutionID: execID,
			AgentNodeID: "agent-cap",
			Kind:        types.PendingApprovalCallKindExecute,
			HeldAt:      now,
			ExpiresAt:   now.Add(30 * time.Minute),
		}, 3, 100))
	}

	// 12 concurrent attempts at per-agent cap 3 -> exactly 1 succeeds, 11 hit ErrPendingApprovalAgentCapExceeded.
	const contenders = 12
	var admitted, capExceeded, otherErr atomic.Int32
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < contenders; i++ {
		wg.Add(1)
		execID := "exec-conc-" + string(rune('a'+i))
		go func(id string) {
			defer wg.Done()
			<-start
			err := ls.CreateExecutionWithPendingApprovalCall(ctx, &types.Execution{
				ExecutionID:  id,
				RunID:        "run-conc",
				AgentNodeID:  "agent-cap",
				ReasonerID:   "work",
				NodeID:       "agent-cap",
				Status:       types.ExecutionStatusWaiting,
				StatusReason: &reason,
				StartedAt:    now,
			}, &types.PendingApprovalCall{
				ExecutionID: id,
				AgentNodeID: "agent-cap",
				Kind:        types.PendingApprovalCallKindExecute,
				HeldAt:      now,
				ExpiresAt:   now.Add(30 * time.Minute),
			}, 3, 100)
			switch {
			case err == nil:
				admitted.Add(1)
			case err != nil && IsPendingApprovalCapError(err):
				capExceeded.Add(1)
			default:
				otherErr.Add(1)
			}
		}(execID)
	}
	close(start)
	wg.Wait()

	require.Equal(t, int32(0), otherErr.Load())
	require.Equal(t, int32(1), admitted.Load(), "only 1 of 12 concurrent inserts may succeed at cap 3 with 2 held")
	require.Equal(t, int32(11), capExceeded.Load())

	cnt, err := ls.CountActivePendingApprovalCalls(ctx, "agent-cap")
	require.NoError(t, err)
	require.Equal(t, 3, cnt)

	// Verify atomic rollback: duplicate execution_id on pending_approval_calls must roll back
	// the executions row too when the hold insert fails.
	_, err = ls.db.ExecContext(ctx, `CREATE TRIGGER fail_hold_insert BEFORE INSERT ON pending_approval_calls WHEN NEW.execution_id = 'exec-rollback' BEGIN SELECT RAISE(ABORT, 'simulated hold failure'); END`)
	require.NoError(t, err)
	err = ls.CreateExecutionWithPendingApprovalCall(ctx, &types.Execution{
		ExecutionID:  "exec-rollback",
		RunID:        "run-rb",
		AgentNodeID:  "agent-rb",
		ReasonerID:   "work",
		NodeID:       "agent-rb",
		Status:       types.ExecutionStatusWaiting,
		StatusReason: &reason,
		StartedAt:    now,
	}, &types.PendingApprovalCall{
		ExecutionID: "exec-rollback",
		AgentNodeID: "agent-rb",
		Kind:        types.PendingApprovalCallKindExecute,
		HeldAt:      now,
		ExpiresAt:   now.Add(30 * time.Minute),
	}, 10, 100)
	require.Error(t, err)

	orphan, err := ls.GetExecutionRecord(ctx, "exec-rollback")
	require.NoError(t, err)
	require.Nil(t, orphan, "failed hold insert must roll back the execution row atomically")
}

func IsPendingApprovalCapError(err error) bool {
	return err != nil && (err == ErrPendingApprovalAgentCapExceeded ||
		err == ErrPendingApprovalTotalCapExceeded ||
		strings.Contains(err.Error(), ErrPendingApprovalAgentCapExceeded.Error()) ||
		strings.Contains(err.Error(), ErrPendingApprovalTotalCapExceeded.Error()))
}
