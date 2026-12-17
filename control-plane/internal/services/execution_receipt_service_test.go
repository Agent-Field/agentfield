package services

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/ard"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/rs/zerolog"
	"github.com/stretchr/testify/require"
)

type syncSafeBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncSafeBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncSafeBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func TestExecutionReceipt_RealCallerDID_CrossAgentAndDirectCall(t *testing.T) {
	vcService, didService, provider, ctx := setupVCTestEnvironment(t)

	nodeA := &types.AgentNode{
		ID:        "agent-a",
		BaseURL:   "http://127.0.0.1:9101",
		Reasoners: []types.ReasonerDefinition{{ID: "call_b"}},
	}
	nodeB := &types.AgentNode{
		ID:        "agent-b",
		BaseURL:   "http://127.0.0.1:9102",
		Reasoners: []types.ReasonerDefinition{{ID: "do_work"}},
		Skills:    []types.SkillDefinition{{ID: "helper_skill"}},
	}
	require.NoError(t, provider.RegisterAgent(ctx, nodeA))
	require.NoError(t, provider.RegisterAgent(ctx, nodeB))

	regA, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: nodeA.ID,
		Reasoners:   nodeA.Reasoners,
	})
	require.NoError(t, err)
	regB, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: nodeB.ID,
		Reasoners:   nodeB.Reasoners,
		Skills:      nodeB.Skills,
	})
	require.NoError(t, err)

	agentADID := regA.IdentityPackage.AgentDID.DID
	agentBDID := regB.IdentityPackage.AgentDID.DID
	targetBWorkDID := regB.IdentityPackage.ReasonerDIDs["do_work"].DID
	targetBSkillDID := regB.IdentityPackage.SkillDIDs["helper_skill"].DID

	now := time.Now().UTC()
	dur := int64(45)

	t.Run("cross-agent did:key caller overrides spoofed body caller and target", func(t *testing.T) {
		execID := "exec-cross-did-key"
		require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   execID,
			RunID:         "wf-cross-1",
			AgentNodeID:   nodeB.ID,
			ReasonerID:    "do_work",
			NodeID:        nodeB.ID,
			CallerDID:     agentADID,
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(`{"in":"a->b"}`),
			ResultPayload: json.RawMessage(`{"out":"ok"}`),
			StartedAt:     now,
			CompletedAt:   &now,
			DurationMS:    &dur,
		}))

		// Body falsely claims B is the caller and A is the target.
		vc, err := vcService.GenerateExecutionVC(&types.ExecutionContext{
			ExecutionID:  execID,
			WorkflowID:   "wf-cross-1",
			SessionID:    "sess-1",
			CallerDID:    agentBDID,
			TargetDID:    agentADID,
			AgentNodeDID: agentBDID,
			Timestamp:    now,
		}, []byte(`{"in":"a->b"}`), []byte(`{"out":"ok"}`), string(types.ExecutionStatusSucceeded), nil, 45)
		require.NoError(t, err)
		require.NotNil(t, vc)
		require.Equal(t, agentADID, vc.CallerDID)
		require.Equal(t, targetBWorkDID, vc.TargetDID)

		verified, err := vcService.VerifyVC(vc.VCDocument)
		require.NoError(t, err)
		require.True(t, verified.Valid, "cross-agent receipt must verify: %+v", verified)
	})

	t.Run("cross-agent did:web caller is preserved and signed by control plane DID", func(t *testing.T) {
		execID := "exec-cross-did-web"
		callerWebDID := "did:web:localhost%3A8080:agents:agent-a"
		require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   execID,
			RunID:         "wf-cross-web",
			AgentNodeID:   nodeB.ID,
			ReasonerID:    "helper_skill",
			NodeID:        nodeB.ID,
			CallerDID:     callerWebDID,
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(`{"in":"web"}`),
			ResultPayload: json.RawMessage(`{"out":"skill"}`),
			StartedAt:     now,
			CompletedAt:   &now,
			DurationMS:    &dur,
		}))

		cpDID, err := didService.GetControlPlaneIssuerDID()
		require.NoError(t, err)

		vc, err := vcService.IssueExecutionReceipt(ctx, execID)
		require.NoError(t, err)
		require.NotNil(t, vc)
		require.Equal(t, callerWebDID, vc.CallerDID)
		require.Equal(t, targetBSkillDID, vc.TargetDID)
		require.Equal(t, cpDID, vc.IssuerDID)

		verified, err := vcService.VerifyVC(vc.VCDocument)
		require.NoError(t, err)
		require.True(t, verified.Valid, "did:web caller receipt must verify: %+v", verified)
	})

	t.Run("direct user call keeps caller empty even when request body passes target DID", func(t *testing.T) {
		execID := "exec-direct-user"
		require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   execID,
			RunID:         "wf-direct",
			AgentNodeID:   nodeB.ID,
			ReasonerID:    "do_work",
			NodeID:        nodeB.ID,
			CallerDID:     "",
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(`{"in":"user"}`),
			ResultPayload: json.RawMessage(`{"out":"ok"}`),
			StartedAt:     now,
			CompletedAt:   &now,
			DurationMS:    &dur,
		}))

		cpDID, err := didService.GetControlPlaneIssuerDID()
		require.NoError(t, err)

		vc, err := vcService.GenerateExecutionVC(&types.ExecutionContext{
			ExecutionID:  execID,
			WorkflowID:   "wf-direct",
			SessionID:    "sess-direct",
			CallerDID:    agentBDID, // SDK wrongly filled its own DID
			TargetDID:    targetBWorkDID,
			AgentNodeDID: agentBDID,
			Timestamp:    now,
		}, []byte(`{"in":"user"}`), []byte(`{"out":"ok"}`), string(types.ExecutionStatusSucceeded), nil, 10)
		require.NoError(t, err)
		require.NotNil(t, vc)
		require.Empty(t, vc.CallerDID, "direct user call must not invent a caller DID")
		require.Equal(t, targetBWorkDID, vc.TargetDID)
		require.Equal(t, cpDID, vc.IssuerDID)

		verified, err := vcService.VerifyVC(vc.VCDocument)
		require.NoError(t, err)
		require.True(t, verified.Valid)

		chain, err := vcService.GetWorkflowVCChain("wf-direct")
		require.NoError(t, err)
		require.True(t, chain.Verifiable)
		require.Empty(t, chain.UnresolvedDIDs)
	})
}

func TestExecutionReceipt_ExternalARD_ControlPlaneSigner(t *testing.T) {
	vcService, didService, provider, ctx := setupVCTestEnvironment(t)

	cpDID, err := didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	state := ard.State{
		Imports: []ard.ExternalEntry{{
			ID:          "ext-1",
			Identifier:  "weather.lookup",
			Type:        "reasoner",
			DisplayName: "Weather",
			URL:         "https://weather.example.com/invoke",
		}},
		Bindings: map[string]ard.ExternalBinding{
			"ext-1": {
				ExternalEntryID: "ext-1",
				Callable:        true,
				LocalTarget:     "external.weather",
			},
		},
	}
	rawState, err := json.Marshal(state)
	require.NoError(t, err)
	require.NoError(t, provider.SetConfig(ctx, ard.StateConfigKey, string(rawState), "test"))

	now := time.Now().UTC()
	sessID := "sess-ard"
	execID := "exec-ard-cp-signed"
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   execID,
		RunID:         "wf-ard-1",
		AgentNodeID:   "external",
		ReasonerID:    "weather",
		NodeID:        "external",
		SessionID:     &sessID,
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"city":"Boston"}`),
		ResultPayload: json.RawMessage(`{"temp":20}`),
		StartedAt:     now.Add(-50 * time.Millisecond),
		CompletedAt:   &now,
	}))

	vc, err := vcService.IssueExecutionReceipt(ctx, execID)
	require.NoError(t, err)
	require.NotNil(t, vc)
	require.Equal(t, cpDID, vc.IssuerDID)
	require.Empty(t, vc.CallerDID)
	require.Empty(t, vc.TargetDID)

	var doc types.VCDocument
	require.NoError(t, json.Unmarshal(vc.VCDocument, &doc))
	require.Equal(t, cpDID, doc.Issuer)
	require.Equal(t, "https://weather.example.com/invoke", doc.CredentialSubject.Target.FunctionName)
	require.Equal(t, "control_plane", doc.CredentialSubject.Audit.Metadata["issuer_type"])
	require.Equal(t, true, doc.CredentialSubject.Audit.Metadata["external_ard"])
	require.Equal(t, "external.weather", doc.CredentialSubject.Audit.Metadata["ard_target_id"])
	require.Equal(t, "https://weather.example.com/invoke", doc.CredentialSubject.Audit.Metadata["ard_target_url"])

	verified, err := vcService.VerifyVC(vc.VCDocument)
	require.NoError(t, err)
	require.True(t, verified.Valid, "ARD receipt must verify: %+v", verified)

	chain, err := vcService.GetWorkflowVCChain("wf-ard-1")
	require.NoError(t, err)
	require.True(t, chain.Verifiable)
	require.Empty(t, chain.UnresolvedDIDs)
}

func TestExecutionReceipt_Issuer_RetryWarnAndLifecycle(t *testing.T) {
	vcService, _, provider, ctx := setupVCTestEnvironment(t)

	t.Run("transient signing error logs Warn and succeeds on retry", func(t *testing.T) {
		logBuf := &syncSafeBuffer{}
		prevLogger := logger.Logger
		logger.Logger = zerolog.New(logBuf)
		defer func() { logger.Logger = prevLogger }()

		var attempts atomic.Int32
		done := make(chan string, 1)

		issuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
			Workers:        1,
			MaxAttempts:    3,
			RetryBaseDelay: 10 * time.Millisecond,
			IssueFn: func(_ context.Context, execID string) (*types.ExecutionVC, error) {
				if attempts.Add(1) < 2 {
					return nil, errors.New("simulated signing error")
				}
				done <- execID
				return &types.ExecutionVC{VCID: "vc-retried", ExecutionID: execID}, nil
			},
		})
		issuer.Start(ctx)
		issuer.Start(ctx) // idempotent Start
		defer issuer.Stop()

		// Transition an execution to terminal in storage -> hook enqueues automatically.
		now := time.Now().UTC()
		require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID: "exec-issuer-retry",
			RunID:       "wf-retry",
			AgentNodeID: "node-1",
			ReasonerID:  "work",
			NodeID:      "node-1",
			Status:      types.ExecutionStatusRunning,
			StartedAt:   now,
		}))
		_, err := provider.UpdateExecutionRecord(ctx, "exec-issuer-retry", func(cur *types.Execution) (*types.Execution, error) {
			cur.Status = types.ExecutionStatusSucceeded
			return cur, nil
		})
		require.NoError(t, err)

		select {
		case id := <-done:
			require.Equal(t, "exec-issuer-retry", id)
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for retry to succeed")
		}

		require.GreaterOrEqual(t, attempts.Load(), int32(2))
		// Attempts before the last log at Debug (only giving up logs a Warn),
		// so a transient error that the retry overcomes leaves no Warn behind.
		require.Contains(t, logBuf.String(), `"level":"debug"`)
		require.Contains(t, logBuf.String(), "simulated signing error")
		require.NotContains(t, logBuf.String(), `"level":"warn"`)

		issuer.Stop()
		issuer.Stop() // idempotent Stop
	})

	t.Run("disabled execution VCs skips enqueued executions", func(t *testing.T) {
		disabledVC := NewVCService(&config.DIDConfig{
			Enabled: true,
			VCRequirements: config.VCRequirements{
				RequireVCForExecution: false,
				PersistExecutionVC:    false,
			},
		}, nil, provider)

		var called atomic.Int32
		issuer := NewExecutionReceiptIssuer(disabledVC, provider, ExecutionReceiptIssuerConfig{
			Workers: 1,
			IssueFn: func(_ context.Context, _ string) (*types.ExecutionVC, error) {
				called.Add(1)
				return nil, nil
			},
		})
		issuer.Start(ctx)
		defer issuer.Stop()

		issuer.Enqueue("exec-disabled-skip")
		time.Sleep(50 * time.Millisecond)
		require.Equal(t, int32(0), called.Load())
	})

	t.Run("defaults, nil guards, dedupe, max attempts exhaustion, and cancel mid-retry", func(t *testing.T) {
		var nilIssuer *ExecutionReceiptIssuer
		nilIssuer.Start(ctx)
		nilIssuer.Enqueue("x")
		nilIssuer.Stop()

		// Default config wiring uses vcService.IssueExecutionReceipt and defaults.
		defaultIssuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{})
		require.Equal(t, defaultReceiptIssuerWorkers, defaultIssuer.workers)
		require.Equal(t, defaultReceiptIssuerMaxAttempts, defaultIssuer.maxAttempts)
		require.Equal(t, defaultReceiptIssuerRetryBaseDelay, defaultIssuer.retryBaseDelay)
		defaultIssuer.Stop() // Stop before Start is safe

		// Exhaust maxAttempts cleanly.
		var exhaustedAttempts atomic.Int32
		exhaustedDone := make(chan struct{})
		exIssuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
			Workers:        1,
			MaxAttempts:    2,
			RetryBaseDelay: 5 * time.Millisecond,
			DisableSweep:   true,
			IssueFn: func(_ context.Context, _ string) (*types.ExecutionVC, error) {
				if exhaustedAttempts.Add(1) == 2 {
					close(exhaustedDone)
				}
				return nil, errors.New("permanent signing failure")
			},
		})
		exIssuer.Enqueue("") // empty ignored
		exIssuer.Enqueue("exec-exhaust")
		exIssuer.Enqueue("exec-exhaust") // deduped while queued
		exIssuer.Start(context.TODO())
		<-exhaustedDone
		time.Sleep(20 * time.Millisecond)
		exIssuer.Stop()
		exIssuer.Enqueue("exec-after-stop") // ignored after stop
		require.Equal(t, int32(2), exhaustedAttempts.Load())

		// Cancel during backoff timer exits cleanly.
		firstAttempt := make(chan struct{})
		cancelIssuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
			Workers:        1,
			MaxAttempts:    5,
			RetryBaseDelay: 5 * time.Second,
			DisableSweep:   true,
			IssueFn: func(_ context.Context, _ string) (*types.ExecutionVC, error) {
				select {
				case <-firstAttempt:
				default:
					close(firstAttempt)
				}
				return nil, errors.New("wait-then-cancel")
			},
		})
		cancelIssuer.Start(ctx)
		cancelIssuer.Enqueue("exec-cancel-backoff")
		<-firstAttempt
		cancelIssuer.Stop()
	})
}

func TestExecutionReceipt_Issuer_ShutdownDrainsWithinBound(t *testing.T) {
	vcService, _, provider, ctx := setupVCTestEnvironment(t)

	inFlight := make(chan struct{})
	release := make(chan struct{})
	var (
		mu     sync.Mutex
		issued []string
	)
	issuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
		Workers:        1,
		MaxAttempts:    2,
		RetryBaseDelay: 5 * time.Millisecond,
		IssueFn: func(_ context.Context, execID string) (*types.ExecutionVC, error) {
			if execID == "exec-drain-1" {
				close(inFlight)
				<-release
			}
			mu.Lock()
			issued = append(issued, execID)
			mu.Unlock()
			return &types.ExecutionVC{VCID: "vc-" + execID, ExecutionID: execID}, nil
		},
	})
	issuer.Start(ctx)

	issuer.Enqueue("exec-drain-1")
	<-inFlight
	issuer.Enqueue("exec-drain-2")
	issuer.Enqueue("exec-drain-3")

	stopDone := make(chan struct{})
	go func() {
		issuer.Stop()
		close(stopDone)
	}()
	time.Sleep(25 * time.Millisecond)
	close(release)

	select {
	case <-stopDone:
	case <-time.After(3 * time.Second):
		t.Fatal("Stop did not finish draining queued receipts")
	}

	mu.Lock()
	got := append([]string(nil), issued...)
	mu.Unlock()
	require.Equal(t, []string{"exec-drain-1", "exec-drain-2", "exec-drain-3"}, got, "Stop must drain already-queued receipts before exiting")
}

func TestExecutionReceipt_Issuer_StartupSweepAndMinutesBackoff(t *testing.T) {
	vcService, _, provider, ctx := setupVCTestEnvironment(t)

	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-sweep",
		BaseURL:   "http://127.0.0.1:9411",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))

	// Create a terminal execution BEFORE the issuer starts (no hook registered yet).
	now := time.Now().UTC()
	execID := "exec-preexisting-no-receipt"
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   execID,
		RunID:         "wf-sweep-1",
		AgentNodeID:   "node-sweep",
		ReasonerID:    "work",
		NodeID:        "node-sweep",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"in":"sweep"}`),
		ResultPayload: json.RawMessage(`{"out":"ok"}`),
		StartedAt:     now.Add(-time.Minute),
		CompletedAt:   &now,
	}))

	// Default retry backoff must span minutes, not 1.4s.
	var totalBackoff time.Duration
	delay := defaultReceiptIssuerRetryBaseDelay
	for attempt := 1; attempt < defaultReceiptIssuerMaxAttempts; attempt++ {
		totalBackoff += delay
		delay *= 2
	}
	require.GreaterOrEqual(t, totalBackoff, 3*time.Minute, "default retries must back off over minutes, not 1.4s")

	issuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
		Workers: 1,
	})
	issuer.Start(ctx)
	defer issuer.Stop()

	deadline := time.Now().Add(2 * time.Second)
	for {
		vcs, err := provider.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &execID})
		require.NoError(t, err)
		if len(vcs) == 1 {
			require.Equal(t, string(types.ExecutionStatusSucceeded), vcs[0].Status)
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("startup sweep did not issue receipt for pre-existing terminal execution %s (got %d)", execID, len(vcs))
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestExecutionReceipt_Issuer_QueueBoundWarnPeriodicSweepAndGauge(t *testing.T) {
	vcService, _, provider, ctx := setupVCTestEnvironment(t)

	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-bound",
		BaseURL:   "http://127.0.0.1:9412",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))

	logBuf := &syncSafeBuffer{}
	prevLogger := logger.Logger
	logger.Logger = zerolog.New(logBuf)
	defer func() { logger.Logger = prevLogger }()

	workerBlocked := make(chan struct{})
	releaseWorker := make(chan struct{})
	var releaseOnce sync.Once
	unblock := func() { releaseOnce.Do(func() { close(releaseWorker) }) }
	defer unblock()

	issuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
		Workers:       1,
		MaxQueueSize:  2,
		SweepInterval: 35 * time.Millisecond,
		StopTimeout:   2 * time.Second,
		IssueFn: func(issueCtx context.Context, execID string) (*types.ExecutionVC, error) {
			if execID == "exec-bound-1" {
				close(workerBlocked)
				select {
				case <-releaseWorker:
				case <-issueCtx.Done():
					return nil, issueCtx.Err()
				}
			}
			return vcService.IssueExecutionReceipt(issueCtx, execID)
		},
	})
	issuer.Start(ctx)
	defer issuer.Stop()

	now := time.Now().UTC()
	for _, id := range []string{"exec-bound-1", "exec-bound-2", "exec-bound-3", "exec-bound-4"} {
		require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
			ExecutionID:   id,
			RunID:         "wf-bound",
			AgentNodeID:   "node-bound",
			ReasonerID:    "work",
			NodeID:        "node-bound",
			Status:        types.ExecutionStatusSucceeded,
			InputPayload:  json.RawMessage(`{"in":1}`),
			ResultPayload: json.RawMessage(`{"out":2}`),
			StartedAt:     now,
			CompletedAt:   &now,
		}))
		if id == "exec-bound-1" {
			<-workerBlocked
		}
	}

	// Queue holds exec-bound-2 and exec-bound-3 (cap=2); exec-bound-4 must be dropped with Warn.
	require.Equal(t, 2, issuer.QueueDepth())
	require.Equal(t, float64(2), testutil.ToFloat64(receiptIssuerQueueDepthGauge))
	require.Contains(t, logBuf.String(), `"level":"warn"`)
	require.Contains(t, logBuf.String(), "queue full")

	// Unblock worker: queued items drain and the periodic sweep recovers the dropped exec-bound-4.
	unblock()

	deadline := time.Now().Add(3 * time.Second)
	for {
		allPresent := true
		for _, id := range []string{"exec-bound-1", "exec-bound-2", "exec-bound-3", "exec-bound-4"} {
			vcs, err := provider.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &id})
			require.NoError(t, err)
			if len(vcs) != 1 {
				allPresent = false
				break
			}
		}
		if allPresent {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("periodic sweep did not recover dropped execution exec-bound-4 in time")
		}
		time.Sleep(20 * time.Millisecond)
	}
	require.Equal(t, 0, issuer.QueueDepth())
	require.Equal(t, float64(0), testutil.ToFloat64(receiptIssuerQueueDepthGauge))

	// StopTimeout bound: a stuck issueFn is cancelled when StopTimeout expires.
	stuckStarted := make(chan struct{})
	stuckCancelled := make(chan struct{})
	stuckIssuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
		Workers:      1,
		StopTimeout:  60 * time.Millisecond,
		DisableSweep: true,
		IssueFn: func(issueCtx context.Context, _ string) (*types.ExecutionVC, error) {
			close(stuckStarted)
			<-issueCtx.Done()
			close(stuckCancelled)
			return nil, issueCtx.Err()
		},
	})
	stuckIssuer.Start(ctx)
	stuckIssuer.Enqueue("exec-stuck-1")
	<-stuckStarted
	stuckIssuer.Enqueue("exec-stuck-2")

	t0 := time.Now()
	stuckIssuer.Stop()
	require.Less(t, time.Since(t0), time.Second, "Stop must return promptly once StopTimeout expires")
	<-stuckCancelled
}

type legacyVCOnlyStore struct {
	storage.StorageProvider
	stored []*types.ExecutionVCInfo
	err    error
}

func (l *legacyVCOnlyStore) StoreExecutionVCRecord(_ context.Context, vc *types.ExecutionVC) error {
	if l.err != nil {
		return l.err
	}
	l.stored = append(l.stored, &types.ExecutionVCInfo{
		VCID:         vc.VCID,
		ExecutionID:  vc.ExecutionID,
		WorkflowID:   vc.WorkflowID,
		SessionID:    vc.SessionID,
		IssuerDID:    vc.IssuerDID,
		TargetDID:    vc.TargetDID,
		CallerDID:    vc.CallerDID,
		InputHash:    vc.InputHash,
		OutputHash:   vc.OutputHash,
		Status:       vc.Status,
		StorageURI:   vc.StorageURI,
		DocumentSize: vc.DocumentSize,
	})
	return nil
}

func (l *legacyVCOnlyStore) StoreExecutionVC(_ context.Context, vcID, executionID, workflowID, sessionID, issuerDID, targetDID, callerDID, inputHash, outputHash, status string, _ []byte, _ string, storageURI string, documentSizeBytes int64) error {
	if l.err != nil {
		return l.err
	}
	l.stored = append(l.stored, &types.ExecutionVCInfo{
		VCID:         vcID,
		ExecutionID:  executionID,
		WorkflowID:   workflowID,
		SessionID:    sessionID,
		IssuerDID:    issuerDID,
		TargetDID:    targetDID,
		CallerDID:    callerDID,
		InputHash:    inputHash,
		OutputHash:   outputHash,
		Status:       status,
		StorageURI:   storageURI,
		DocumentSize: documentSizeBytes,
	})
	return nil
}

func TestExecutionReceipt_EdgePathsAndStorageFallbacks(t *testing.T) {
	vcService, didService, provider, ctx := setupVCTestEnvironment(t)

	// VCStorage fallbacks & edge cases.
	nilStorage := NewVCStorageWithStorage(nil)
	inserted, err := nilStorage.StoreExecutionVCIfAbsent(ctx, &types.ExecutionVC{VCID: "vc-nil"})
	require.Error(t, err)
	require.False(t, inserted)
	gotNil, err := nilStorage.GetExecutionReceiptByExecutionID("exec-x")
	require.NoError(t, err)
	require.Nil(t, gotNil)

	legacyStore := &legacyVCOnlyStore{}
	legacyVCStorage := NewVCStorageWithStorage(legacyStore)
	inserted, err = legacyVCStorage.StoreExecutionVCIfAbsent(ctx, &types.ExecutionVC{
		VCID:        "vc-legacy",
		ExecutionID: "exec-legacy",
		VCDocument:  json.RawMessage(`{"ok":true}`),
	})
	require.NoError(t, err)
	require.True(t, inserted)
	require.Len(t, legacyStore.stored, 1)
	require.Equal(t, int64(11), legacyStore.stored[0].DocumentSize)

	legacyStore.err = errors.New("legacy store fail")
	inserted, err = legacyVCStorage.StoreExecutionVCIfAbsent(ctx, &types.ExecutionVC{VCID: "vc-legacy-err"})
	require.Error(t, err)
	require.False(t, inserted)

	// IssueExecutionReceipt guards: nil service, empty id, missing execution, non-terminal execution, already issued.
	var nilSvc *VCService
	vc, err := nilSvc.IssueExecutionReceipt(ctx, "exec-any")
	require.NoError(t, err)
	require.Nil(t, vc)

	vc, err = vcService.IssueExecutionReceipt(ctx, "")
	require.NoError(t, err)
	require.Nil(t, vc)

	vc, err = vcService.IssueExecutionReceipt(ctx, "exec-does-not-exist")
	require.NoError(t, err)
	require.Nil(t, vc)

	now := time.Now().UTC()
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-still-running",
		RunID:       "wf-running",
		AgentNodeID: "node-v",
		ReasonerID:  "run",
		NodeID:      "node-v",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   now,
	}))
	vc, err = vcService.IssueExecutionReceipt(ctx, "exec-still-running")
	require.NoError(t, err)
	require.Nil(t, vc)

	// Versioned-only node + external ARD without binding URL + caller DID on ARD + empty agent node fallback.
	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-versioned-only",
		Version:   "2.0.0",
		BaseURL:   "http://127.0.0.1:9300",
		Reasoners: []types.ReasonerDefinition{{ID: "vrun"}},
	}))
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-versioned-only",
		RunID:       "wf-versioned",
		AgentNodeID: "node-versioned-only",
		ReasonerID:  "vrun",
		NodeID:      "node-versioned-only",
		Status:      types.ExecutionStatusSucceeded,
		StartedAt:   now.Add(-20 * time.Millisecond),
		CompletedAt: &now,
	}))
	vc, err = vcService.IssueExecutionReceipt(context.TODO(), "exec-versioned-only")
	require.NoError(t, err)
	require.NotNil(t, vc)

	// Calling IssueExecutionReceipt a second time hits the fast-path existing receipt return.
	vcAgain, err := vcService.IssueExecutionReceipt(ctx, "exec-versioned-only")
	require.NoError(t, err)
	require.Equal(t, vc.VCID, vcAgain.VCID)

	// External ARD without an entry URL falls back to "external.<reasoner>" and records caller DID.
	regCaller, err := didService.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: "ard-caller"})
	require.NoError(t, err)
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-ard-no-url",
		RunID:       "wf-ard-no-url",
		AgentNodeID: "external",
		ReasonerID:  "unmapped.tool",
		NodeID:      "external",
		CallerDID:   regCaller.IdentityPackage.AgentDID.DID,
		Status:      types.ExecutionStatusFailed,
		StartedAt:   now,
		CompletedAt: &now,
	}))
	ardVC, err := vcService.IssueExecutionReceipt(ctx, "exec-ard-no-url")
	require.NoError(t, err)
	require.NotNil(t, ardVC)
	cpDID, err := didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)
	require.Equal(t, cpDID, ardVC.IssuerDID)
	require.Equal(t, regCaller.IdentityPackage.AgentDID.DID, ardVC.CallerDID)
	var ardDoc types.VCDocument
	require.NoError(t, json.Unmarshal(ardVC.VCDocument, &ardDoc))
	require.Equal(t, "external.unmapped.tool", ardDoc.CredentialSubject.Target.FunctionName)

	// Execution with empty AgentNodeID falls back to control plane issuer DID.
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-empty-agent-node",
		RunID:       "wf-empty-node",
		AgentNodeID: "",
		ReasonerID:  "raw",
		NodeID:      "",
		Status:      types.ExecutionStatusSucceeded,
		StartedAt:   now,
		CompletedAt: &now,
	}))
	emptyNodeVC, err := vcService.IssueExecutionReceipt(ctx, "exec-empty-agent-node")
	require.NoError(t, err)
	require.NotNil(t, emptyNodeVC)
	require.Equal(t, cpDID, emptyNodeVC.IssuerDID)

	// IssueExecutionReceipt returns error when EnsureAgentDID fails (no active registry).
	serverID, err := didService.GetAgentFieldServerID()
	require.NoError(t, err)
	origReg, err := didService.GetRegistry(serverID)
	require.NoError(t, err)
	require.NoError(t, didService.registry.DeleteRegistry(serverID))
	defer func() { _ = didService.registry.StoreRegistry(origReg) }()

	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-ensure-err",
		RunID:       "wf-ensure-err",
		AgentNodeID: "unregistered-err-node",
		ReasonerID:  "run",
		NodeID:      "unregistered-err-node",
		Status:      types.ExecutionStatusSucceeded,
		StartedAt:   now,
		CompletedAt: &now,
	}))
	_, err = vcService.IssueExecutionReceipt(ctx, "exec-ensure-err")
	require.Error(t, err)
}

func TestExecutionReceipt_HeldCallAndTriggerFallbackPaths(t *testing.T) {
	vcService, didService, provider, ctx := setupVCTestEnvironment(t)

	_, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-held-e2e",
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{
		ID:        "node-held-e2e",
		BaseURL:   "http://127.0.0.1:9455",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))

	// M5 end-to-end: FailHeldExecutions triggers ExecutionReceiptIssuer and persists a failed receipt.
	issuer := NewExecutionReceiptIssuer(vcService, provider, ExecutionReceiptIssuerConfig{
		Workers:      1,
		DisableSweep: true,
	})
	issuer.Start(ctx)
	defer issuer.Stop()

	now := time.Now().UTC()
	heldReason := types.ExecutionReasonNodeOffline
	heldExecID := "exec-held-e2e-receipt"
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  heldExecID,
		RunID:        "wf-held-e2e",
		AgentNodeID:  "node-held-e2e",
		ReasonerID:   "work",
		NodeID:       "node-held-e2e",
		Status:       types.ExecutionStatusRunning,
		StatusReason: &heldReason,
		StartedAt:    now,
	}))

	ls, ok := provider.(*storage.LocalStorage)
	require.True(t, ok)
	failedCount, err := ls.FailHeldExecutions(ctx, []string{heldExecID}, types.ExecutionReasonNodeOfflineTooLong, "offline too long")
	require.NoError(t, err)
	require.Equal(t, 1, failedCount)

	deadline := time.Now().Add(2 * time.Second)
	for {
		vcs, err := provider.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &heldExecID})
		require.NoError(t, err)
		if len(vcs) == 1 {
			require.Equal(t, string(types.ExecutionStatusFailed), vcs[0].Status)
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("expected receipt for failed held execution %s; got %d", heldExecID, len(vcs))
		}
		time.Sleep(15 * time.Millisecond)
	}

	// M4 fallback: inbound event has dispatched_workflow_id set but ev.VCID empty
	// (e.g. failed dispatch); root execution still resolves parent_vc_id from the
	// stored trigger_event VC, while a child execution does not.
	trig := &types.Trigger{
		ID:             "trg-fallback-1",
		SourceName:     "github",
		TargetNodeID:   "node-held-e2e",
		TargetReasoner: "work",
		ManagedBy:      types.ManagedByCode,
		Enabled:        true,
		Config:         json.RawMessage(`{}`),
		CreatedAt:      now,
		UpdatedAt:      now,
	}
	require.NoError(t, provider.CreateTrigger(ctx, trig))
	ev := &types.InboundEvent{
		ID:                   "evt-fallback-1",
		TriggerID:            trig.ID,
		SourceName:           "github",
		EventType:            "push",
		RawPayload:           json.RawMessage(`{"ref":"main"}`),
		NormalizedPayload:    json.RawMessage(`{"ref":"main"}`),
		IdempotencyKey:       "evt-fallback-1",
		Status:               types.InboundEventStatusFailed,
		DispatchedWorkflowID: "wf-trig-fallback",
		ReceivedAt:           now,
	}
	require.NoError(t, provider.InsertInboundEvent(ctx, ev))
	require.NoError(t, provider.SetInboundEventDispatchedWorkflow(ctx, ev.ID, "wf-trig-fallback"))

	trigVC, err := vcService.GenerateTriggerEventVC(ctx, TriggerEventInput{
		TriggerID:  trig.ID,
		SourceName: trig.SourceName,
		EventType:  ev.EventType,
		EventID:    ev.ID,
		Payload:    ev.RawPayload,
		ReceivedAt: now,
	})
	require.NoError(t, err)
	require.NotNil(t, trigVC)

	rootExecID := "exec-trig-fallback-root"
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: rootExecID,
		RunID:       "wf-trig-fallback",
		AgentNodeID: "node-held-e2e",
		ReasonerID:  "work",
		NodeID:      "node-held-e2e",
		Status:      types.ExecutionStatusFailed,
		StartedAt:   now,
		CompletedAt: &now,
	}))
	rootVC, err := vcService.IssueExecutionReceipt(ctx, rootExecID)
	require.NoError(t, err)
	require.NotNil(t, rootVC)
	require.NotNil(t, rootVC.ParentVCID)
	require.Equal(t, trigVC.VCID, *rootVC.ParentVCID)

	childExecID := "exec-trig-fallback-child"
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:       childExecID,
		RunID:             "wf-trig-fallback",
		ParentExecutionID: &rootExecID,
		AgentNodeID:       "node-held-e2e",
		ReasonerID:        "work",
		NodeID:            "node-held-e2e",
		Status:            types.ExecutionStatusSucceeded,
		StartedAt:         now,
		CompletedAt:       &now,
	}))
	childVC, err := vcService.IssueExecutionReceipt(ctx, childExecID)
	require.NoError(t, err)
	require.NotNil(t, childVC)
	require.Nil(t, childVC.ParentVCID, "child execution must not inherit root trigger event VC directly")
}
