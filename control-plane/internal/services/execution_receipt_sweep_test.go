package services

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/rs/zerolog"
	"github.com/stretchr/testify/require"
)

// TestReceiptSweepStarvation covers the review's L2 probe: the newest 500
// terminal executions belong to an agent whose receipts can never be issued
// (a quarantined identity makes EnsureAgentDID fail on every attempt), while
// older executions of a healthy agent sit behind them. Before the cursor and
// the negative cache every sweep re-enqueued the same newest 500 ids, the
// healthy ones never got a receipt, and each attempt logged a Warn.
func TestReceiptSweepStarvation(t *testing.T) {
	vcService, _, provider, ctx := setupVCTestEnvironment(t)

	const (
		failingCount  = 600
		healthyCount  = 5
		sweepBatch    = 100
		maxAttempts   = 3
		sweepInterval = 40 * time.Millisecond
	)
	quarantinedAgent := "node-sweep-quarantined"
	healthyAgent := "node-sweep-healthy"
	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{
		ID:        healthyAgent,
		BaseURL:   "http://127.0.0.1:9413",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))

	// Newest: failing executions. Oldest: healthy ones the sweep must still reach.
	now := time.Now().UTC()
	for n := 0; n < failingCount; n++ {
		at := now.Add(-time.Duration(n) * time.Millisecond)
		require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID: fmt.Sprintf("exec-fail-%04d", n),
			RunID:       "wf-sweep-starve",
			AgentNodeID: quarantinedAgent,
			ReasonerID:  "work",
			NodeID:      quarantinedAgent,
			Status:      types.ExecutionStatusSucceeded,
			StartedAt:   at,
			CompletedAt: &at,
		}))
	}
	for n := 0; n < healthyCount; n++ {
		at := now.Add(-time.Hour - time.Duration(n)*time.Millisecond)
		require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID: fmt.Sprintf("exec-healthy-%d", n),
			RunID:       "wf-sweep-starve",
			AgentNodeID: healthyAgent,
			ReasonerID:  "work",
			NodeID:      healthyAgent,
			Status:      types.ExecutionStatusSucceeded,
			StartedAt:   at,
			CompletedAt: &at,
		}))
	}

	logBuf := &syncSafeBuffer{}
	prevLogger := logger.Logger
	logger.Logger = zerolog.New(logBuf)
	defer func() { logger.Logger = prevLogger }()

	// The quarantined agent fails every time, as EnsureAgentDID does for a
	// quarantined identity; the healthy agent issues through the real service.
	var failingAttempts atomic.Int64
	var (
		mu                 sync.Mutex
		attemptsPerID      = map[string]int{}
		firstHealthyIssued = make(chan struct{})
	)
	var healthyOnce sync.Once
	issueFn := func(issueCtx context.Context, execID string) (*types.ExecutionVC, error) {
		mu.Lock()
		attemptsPerID[execID]++
		mu.Unlock()
		if strings.HasPrefix(execID, "exec-fail-") {
			failingAttempts.Add(1)
			return nil, errors.New("ensure agent DID: refusing to issue keys for quarantined identity")
		}
		vc, err := vcService.IssueExecutionReceipt(issueCtx, execID)
		if err == nil {
			healthyOnce.Do(func() { close(firstHealthyIssued) })
		}
		return vc, err
	}

	issuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
		Workers:        2,
		MaxAttempts:    maxAttempts,
		RetryBaseDelay: 2 * time.Millisecond,
		RetryMaxDelay:  5 * time.Millisecond,
		SweepInterval:  sweepInterval,
		SweepBatchSize: sweepBatch,
		StopTimeout:    time.Second,
		IssueFn:        issueFn,
	})
	issuer.Start(ctx)
	defer issuer.Stop()

	// The five healthy executions must receive receipts within a few sweeps.
	deadline := time.Now().Add(6 * time.Second)
	for {
		allPresent := true
		for n := 0; n < healthyCount; n++ {
			id := fmt.Sprintf("exec-healthy-%d", n)
			vcs, err := provider.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &id})
			require.NoError(t, err)
			if len(vcs) == 0 {
				allPresent = false
				break
			}
		}
		if allPresent {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("healthy executions starved: receipts missing after %s", time.Since(deadline.Add(-6*time.Second)))
		}
		time.Sleep(20 * time.Millisecond)
	}
	// Let the sweep wrap several times. Before the negative cache every wrap
	// re-enqueued the newest failing ids (the cursor comes back to the top),
	// so attempts kept growing with each sweep.
	attemptsAtSuccess := failingAttempts.Load()
	time.Sleep(1500 * time.Millisecond)
	issuer.Stop()

	// Every failing id is attempted at most maxAttempts times in total, so
	// the count stays flat once the cursor wraps and nothing is re-attempted
	// after it was given up.
	total := failingAttempts.Load()
	require.Equal(t, attemptsAtSuccess, total, "failing executions were re-attempted by later sweeps after exhausting attempts")
	require.LessOrEqual(t, total, int64(failingCount*maxAttempts), "failing executions were re-attempted after exhausting attempts")
	mu.Lock()
	for n := 0; n < failingCount; n++ {
		id := fmt.Sprintf("exec-fail-%04d", n)
		require.LessOrEqual(t, attemptsPerID[id], maxAttempts, "%s attempted more than max attempts", id)
	}
	mu.Unlock()

	// Attempts before the last one log at Debug and are not Warns; exactly
	// one Warn is written per given-up id, so the Warn count is bounded by
	// the number of failing executions rather than growing per sweep.
	logs := logBuf.String()
	var warnLines, giveUpWarns, attemptWarns int
	for _, line := range strings.Split(logs, "\n") {
		if !strings.Contains(line, `"level":"warn"`) {
			continue
		}
		warnLines++
		switch {
		case strings.Contains(line, `"gave_up":true`):
			giveUpWarns++
		case strings.Contains(line, "Failed to issue execution receipt"):
			attemptWarns++
		}
	}
	require.Positive(t, giveUpWarns, "expected a Warn for each given-up execution")
	require.Zero(t, attemptWarns, "attempts before the last must log at Debug, not Warn")
	require.Equal(t, giveUpWarns, warnLines, "every Warn must be a give-up Warn (no per-attempt Warn spam)")
	require.LessOrEqual(t, giveUpWarns, failingCount, "more give-up Warns than failing executions")

	// The negative cache holds the given-up ids (bounded, oldest dropped first)
	// and the sweep cursor paged past the newest failing rows to reach the
	// healthy ones.
	issuer.mu.Lock()
	givenUp := len(issuer.givenUp)
	issuer.mu.Unlock()
	require.Equal(t, failingCount, givenUp, "every failing id should sit in the negative cache")
	require.LessOrEqual(t, givenUp, maxReceiptSweepGivenUpIDs)
}

// TestReceiptSweepGivenUpCacheBounded fills the negative cache past its cap
// and checks the oldest ids are dropped, the newest kept, and entries expire
// once the lookback window has passed.
func TestReceiptSweepGivenUpCacheBounded(t *testing.T) {
	vcService, _, provider, _ := setupVCTestEnvironment(t)
	issuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
		SweepLookback: time.Hour,
	})
	now := time.Now().UTC()
	for n := 0; n < maxReceiptSweepGivenUpIDs+5; n++ {
		issuer.markGivenUp(fmt.Sprintf("exec-old-%d", n), now)
	}
	issuer.mu.Lock()
	require.Len(t, issuer.givenUp, maxReceiptSweepGivenUpIDs)
	issuer.mu.Unlock()
	require.False(t, issuer.isGivenUp("exec-old-0", now), "oldest entry must be evicted")
	require.True(t, issuer.isGivenUp(fmt.Sprintf("exec-old-%d", maxReceiptSweepGivenUpIDs+4), now), "newest entry must be kept")

	// Re-marking an id already cached must not add a duplicate or evict others.
	issuer.markGivenUp(fmt.Sprintf("exec-old-%d", maxReceiptSweepGivenUpIDs+4), now)
	issuer.mu.Lock()
	require.Len(t, issuer.givenUp, maxReceiptSweepGivenUpIDs)
	issuer.mu.Unlock()

	// After the lookback window the entry is gone and a sweep may retry it.
	require.False(t, issuer.isGivenUp(fmt.Sprintf("exec-old-%d", maxReceiptSweepGivenUpIDs+4), now.Add(2*time.Hour)))
	issuer.mu.Lock()
	require.Empty(t, issuer.givenUp)
	issuer.mu.Unlock()
}

// TestReceiptSweepStopBoundsFinalJoin gives the issuer an issue call that
// ignores its context, so cancelling work cannot make the worker exit. Stop
// must still return within StopTimeout plus the bounded final join, and log
// one Warn that it abandoned the worker.
func TestReceiptSweepStopBoundsFinalJoin(t *testing.T) {
	vcService, _, provider, ctx := setupVCTestEnvironment(t)

	logBuf := &syncSafeBuffer{}
	prevLogger := logger.Logger
	logger.Logger = zerolog.New(logBuf)
	defer func() { logger.Logger = prevLogger }()

	hung := make(chan struct{})
	release := make(chan struct{})
	defer close(release)
	issuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
		Workers:         1,
		StopTimeout:     50 * time.Millisecond,
		StopJoinTimeout: 100 * time.Millisecond,
		DisableSweep:    true,
		IssueFn: func(_ context.Context, _ string) (*types.ExecutionVC, error) {
			close(hung)
			<-release // ignores its context on purpose
			return nil, nil
		},
	})
	issuer.Start(ctx)
	issuer.Enqueue("exec-hung")
	<-hung

	t0 := time.Now()
	issuer.Stop()
	elapsed := time.Since(t0)
	require.Less(t, elapsed, 2*time.Second, "Stop must not block on a worker that ignores its context")
	require.GreaterOrEqual(t, elapsed, 150*time.Millisecond, "Stop must drain for StopTimeout and then join for StopJoinTimeout")
	require.Contains(t, logBuf.String(), "did not exit after stop timeout")
	require.Equal(t, 1, strings.Count(logBuf.String(), "did not exit after stop timeout"))
}

// TestReceiptSweepGivenUpExpiresAfterTTLNotLookback checks that an id given up
// during a passing outage is retried after receiptSweepGivenUpTTL, not only
// after the (7-day default) sweep lookback.
func TestReceiptSweepGivenUpExpiresAfterTTLNotLookback(t *testing.T) {
	vcService, _, provider, _ := setupVCTestEnvironment(t)
	issuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{})
	now := time.Now().UTC()
	issuer.markGivenUp("exec-outage", now)
	require.True(t, issuer.isGivenUp("exec-outage", now.Add(30*time.Minute)), "skipped right after giving up")
	require.False(t, issuer.isGivenUp("exec-outage", now.Add(2*time.Hour)), "retried within hours, not after the 7-day lookback")
}
