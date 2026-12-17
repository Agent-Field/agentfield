package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/sdk/go/did"
	"github.com/Agent-Field/agentfield/sdk/go/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestInitialize_AlreadyInitializedIsNoop(t *testing.T) {
	a, err := New(Config{
		NodeID:        "node-1",
		Version:       "1.0.0",
		AgentFieldURL: "https://example.com",
		Logger:        log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)

	// Once initialized, Initialize should return immediately.
	a.initialized = true
	require.NoError(t, a.Initialize(context.Background()))
}

func TestInitialize_WrapsRegisterNodeError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "temporarily unavailable", http.StatusServiceUnavailable)
	}))
	defer server.Close()

	a, err := New(Config{
		NodeID:        "node-1",
		Version:       "1.0.0",
		AgentFieldURL: server.URL,
		Logger:        log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)
	a.RegisterReasoner("demo", func(context.Context, map[string]any) (any, error) { return nil, nil })

	err = a.Initialize(context.Background())
	require.Error(t, err)
	assert.Contains(t, err.Error(), "register node:")
}

// Validation contract: a reasoner registered with WithDescription must carry
// that description in the node-registration payload sent to the control plane
// (it was previously local-only, used for CLI help).
func TestRegisterNode_TransmitsReasonerDescription(t *testing.T) {
	var payload types.NodeRegistrationRequest
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			_ = json.NewDecoder(r.Body).Decode(&payload)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"registered"}`))
	}))
	defer server.Close()

	a, err := New(Config{
		NodeID:        "node-desc",
		Version:       "1.0.0",
		AgentFieldURL: server.URL,
		Logger:        log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)
	a.RegisterReasoner("implement_issue",
		func(context.Context, map[string]any) (any, error) { return nil, nil },
		WithDescription("Implement one scoped issue on a branch"),
		WithReasonerTags("entrypoint"),
	)
	a.RegisterReasoner("run_coder",
		func(context.Context, map[string]any) (any, error) { return nil, nil },
	)

	require.NoError(t, a.registerNode(context.Background()))

	byID := map[string]types.ReasonerDefinition{}
	for _, r := range payload.Reasoners {
		byID[r.ID] = r
	}
	require.Len(t, byID, 2)
	assert.Equal(t, "Implement one scoped issue on a branch", byID["implement_issue"].Description)
	assert.Contains(t, byID["implement_issue"].Tags, "entrypoint")
	assert.Empty(t, byID["run_coder"].Description)
}

func TestInitialize_ContinuesWhenDIDOrReadyUpdatesFail(t *testing.T) {
	agentDID, _ := testDIDCredentials(t)
	var statusCalls int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/nodes":
			w.WriteHeader(http.StatusOK)
			require.NoError(t, json.NewEncoder(w).Encode(types.NodeRegistrationResponse{
				ID:      "node-1",
				Success: true,
			}))
		case "/api/v1/nodes/node-1/status":
			statusCalls++
			http.Error(w, "status failed", http.StatusBadGateway)
		case "/api/v1/did/register":
			w.Header().Set("Content-Type", "application/json")
			// Successful DID registration followed by invalid credentials exercises
			// the warning-only path inside Initialize.
			require.NoError(t, json.NewEncoder(w).Encode(did.RegistrationResponse{
				Success: true,
				IdentityPackage: did.DIDIdentityPackage{
					AgentDID: did.DIDIdentity{
						DID:           agentDID,
						PrivateKeyJWK: "{invalid",
					},
				},
			}))
		default:
			t.Fatalf("unexpected request %s %s", r.Method, r.URL.Path)
		}
	}))
	defer server.Close()

	a, err := New(Config{
		NodeID:           "node-1",
		Version:          "1.0.0",
		AgentFieldURL:    server.URL,
		EnableDID:        true,
		DisableLeaseLoop: true,
		Logger:           log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)
	a.RegisterReasoner("demo", func(context.Context, map[string]any) (any, error) { return nil, nil })

	require.NoError(t, a.Initialize(context.Background()))
	assert.True(t, a.initialized)
	assert.Equal(t, 1, statusCalls)
}

func TestWaitForApproval_CompletesAfterPollAndLogsPollingErrors(t *testing.T) {
	var polls int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/nodes/node-1":
			polls++
			if polls == 1 {
				// The first poll failing should not abort the approval loop.
				http.Error(w, "try again", http.StatusBadGateway)
				return
			}
			w.WriteHeader(http.StatusOK)
			require.NoError(t, json.NewEncoder(w).Encode(map[string]any{
				"id":               "node-1",
				"lifecycle_status": "ready",
			}))
		default:
			t.Fatalf("unexpected request %s %s", r.Method, r.URL.Path)
		}
	}))
	defer server.Close()

	a, err := New(Config{
		NodeID:        "node-1",
		Version:       "1.0.0",
		AgentFieldURL: server.URL,
		Logger:        log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)

	require.NoError(t, a.waitForApproval(context.Background()))
	assert.GreaterOrEqual(t, polls, 2)
}

func TestWaitForApproval_DetectsOfflineRejection(t *testing.T) {
	origDelays := approvalPollDelays
	approvalPollDelays = []time.Duration{10 * time.Millisecond, 20 * time.Millisecond, 50 * time.Millisecond}
	t.Cleanup(func() { approvalPollDelays = origDelays })

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/nodes/node-1":
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id":               "node-1",
				"lifecycle_status": "offline",
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer server.Close()

	a, err := New(Config{
		NodeID:        "node-1",
		Version:       "1.0.0",
		AgentFieldURL: server.URL,
		Logger:        log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)

	var waitErr error
	stdout, _, _ := captureOutput(t, func() error {
		waitErr = a.waitForApproval(context.Background())
		return nil
	})
	require.Error(t, waitErr)
	assert.Equal(t, "tag approval was rejected (lifecycle_status is offline)", waitErr.Error())
	assert.NotContains(t, stdout, "node.approval.wait.complete")
	assert.NotContains(t, stdout, "tag approval granted")
}

func TestWaitForApproval_PendingThenReadyUsesBackoffAndHonorsCancel(t *testing.T) {
	assert.Equal(t, []time.Duration{
		1 * time.Second,
		2 * time.Second,
		5 * time.Second,
	}, approvalPollDelays)

	origDelays := approvalPollDelays
	approvalPollDelays = []time.Duration{
		20 * time.Millisecond,
		40 * time.Millisecond,
		100 * time.Millisecond,
	}
	t.Cleanup(func() { approvalPollDelays = origDelays })

	var (
		mu        sync.Mutex
		pollTimes []time.Time
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/nodes/node-1" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		mu.Lock()
		pollTimes = append(pollTimes, time.Now())
		n := len(pollTimes)
		mu.Unlock()

		status := "pending_approval"
		if n >= 4 {
			status = "ready"
		}
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":               "node-1",
			"lifecycle_status": status,
		})
	}))
	defer server.Close()

	a, err := New(Config{
		NodeID:        "node-1",
		Version:       "1.0.0",
		AgentFieldURL: server.URL,
		Logger:        log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)

	start := time.Now()
	require.NoError(t, a.waitForApproval(context.Background()))

	mu.Lock()
	times := append([]time.Time(nil), pollTimes...)
	mu.Unlock()

	require.Len(t, times, 4, "expected 3 pending_approval polls followed by 1 ready poll")
	gap0 := times[0].Sub(start)
	gap1 := times[1].Sub(times[0])
	gap2 := times[2].Sub(times[1])
	gap3 := times[3].Sub(times[2])
	assert.GreaterOrEqual(t, gap0, 15*time.Millisecond)
	assert.GreaterOrEqual(t, gap1, 30*time.Millisecond)
	assert.GreaterOrEqual(t, gap2, 80*time.Millisecond)
	assert.GreaterOrEqual(t, gap3, 80*time.Millisecond)
	assert.Greater(t, gap2, gap1, "third poll delay (5x) must exceed second poll delay (2x)")

	// Cancellation mid-wait returns the context error promptly.
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(10 * time.Millisecond)
		cancel()
	}()
	cancelErr := a.waitForApproval(ctx)
	require.Error(t, cancelErr)
	assert.ErrorIs(t, cancelErr, context.Canceled)
}

func TestWaitForApproval_SendsStartingHeartbeatsAndReadyAfterApproval(t *testing.T) {
	assert.LessOrEqual(t, approvalHeartbeatInterval, 15*time.Second, "default approval heartbeat must fit inside the 45s join lease")

	origDelays := approvalPollDelays
	approvalPollDelays = []time.Duration{30 * time.Millisecond}
	t.Cleanup(func() { approvalPollDelays = origDelays })

	origHB := approvalHeartbeatInterval
	approvalHeartbeatInterval = 15 * time.Millisecond
	t.Cleanup(func() { approvalHeartbeatInterval = origHB })

	type statusCall struct {
		phase         string
		instanceID    string
		headerInstID  string
		afterApproval bool
	}

	var (
		mu       sync.Mutex
		polls    int
		approved bool
		statuses []statusCall
	)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/api/v1/nodes":
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(types.NodeRegistrationResponse{
				ID:          "node-1",
				Success:     true,
				Status:      "pending_approval",
				PendingTags: []string{"payments"},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/api/v1/nodes/node-1":
			mu.Lock()
			polls++
			status := "pending_approval"
			if polls >= 4 {
				status = "starting"
				approved = true
			}
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id":               "node-1",
				"lifecycle_status": status,
			})
		case r.Method == http.MethodPatch && r.URL.Path == "/api/v1/nodes/node-1/status":
			var body types.NodeStatusUpdate
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			statuses = append(statuses, statusCall{
				phase:         body.Phase,
				instanceID:    body.InstanceID,
				headerInstID:  r.Header.Get("X-Agent-Instance-ID"),
				afterApproval: approved,
			})
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(types.LeaseResponse{LeaseSeconds: 300})
		default:
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(map[string]any{})
		}
	}))
	defer server.Close()

	// Use the default 2-minute LeaseRefreshInterval to prove approval-wait
	// heartbeats still fire on approvalHeartbeatInterval, and ready fires
	// immediately after approval without waiting for the lease loop.
	a, err := New(Config{
		NodeID:        "node-1",
		Version:       "1.0.0",
		AgentFieldURL: server.URL,
		Logger:        log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)
	t.Cleanup(func() { a.stopLeaseOnce.Do(func() { close(a.stopLease) }) })
	a.RegisterReasoner("work", func(context.Context, map[string]any) (any, error) { return nil, nil })

	require.NoError(t, a.Initialize(context.Background()))

	mu.Lock()
	recorded := append([]statusCall(nil), statuses...)
	mu.Unlock()

	var beforeApproval, readyAfter []statusCall
	for _, s := range recorded {
		assert.Equal(t, processInstanceID, s.headerInstID, "heartbeat must carry X-Agent-Instance-ID")
		assert.Equal(t, processInstanceID, s.instanceID, "heartbeat body must carry instance_id")
		if !s.afterApproval {
			beforeApproval = append(beforeApproval, s)
		} else if s.phase == "ready" {
			readyAfter = append(readyAfter, s)
		}
	}

	require.GreaterOrEqual(t, len(beforeApproval), 2, "expected starting heartbeats while waiting for approval")
	for _, s := range beforeApproval {
		assert.Equal(t, "starting", s.phase, "approval-wait heartbeats must use phase starting")
	}
	require.Len(t, readyAfter, 1, "expected immediate ready heartbeat right after approval")

	// Also verify a smaller LeaseRefreshInterval and DisableLeaseLoop are honored.
	fast := &Agent{cfg: Config{LeaseRefreshInterval: 5 * time.Millisecond}}
	assert.Equal(t, 5*time.Millisecond, fast.approvalHeartbeatInterval())
	disabled := &Agent{cfg: Config{DisableLeaseLoop: true}}
	assert.Zero(t, disabled.approvalHeartbeatInterval())
}

func TestShutdown_HandlesNilClientAndNilServer(t *testing.T) {
	a, err := New(Config{
		NodeID:  "node-1",
		Version: "1.0.0",
		Logger:  log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)

	require.NoError(t, a.shutdown(context.Background()))
}

func TestResolveShutdownTimeout(t *testing.T) {
	for _, tc := range []struct {
		value string
		want  time.Duration
	}{
		{"", 30 * time.Second}, {"30", 30 * time.Second}, {"30s", 30 * time.Second},
		{"5m", 5 * time.Minute}, {"invalid", 30 * time.Second},
	} {
		t.Run(tc.value, func(t *testing.T) {
			assert.Equal(t, tc.want, resolveShutdownTimeout(tc.value, log.New(io.Discard, "", 0)))
		})
	}
}

func TestResolveShutdownTimeoutLogsInvalidValue(t *testing.T) {
	var logs bytes.Buffer
	assert.Equal(t, 30*time.Second, resolveShutdownTimeout("not-a-timeout", log.New(&logs, "", 0)))
	assert.Contains(t, logs.String(), `invalid AGENTFIELD_SHUTDOWN_TIMEOUT "not-a-timeout"; using 30s`)
}

func TestShutdownRouteAccepted(t *testing.T) {
	a, err := New(Config{NodeID: "node-1", Version: "1", Logger: log.New(io.Discard, "", 0)})
	require.NoError(t, err)
	recorder := httptest.NewRecorder()
	a.Handler().ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, "/shutdown", strings.NewReader(`{"graceful":false,"timeout_seconds":1}`)))
	assert.Equal(t, http.StatusAccepted, recorder.Code)
}

func TestShutdownRouteRejectsMalformedJSON(t *testing.T) {
	a, err := New(Config{NodeID: "node-1", Version: "1", Logger: log.New(io.Discard, "", 0)})
	require.NoError(t, err)
	recorder := httptest.NewRecorder()
	a.Handler().ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, "/shutdown", strings.NewReader(`{"graceful":`)))
	assert.Equal(t, http.StatusBadRequest, recorder.Code)
}

func TestShutdownConcurrentCallsDoNotPanic(t *testing.T) {
	a, err := New(Config{
		NodeID: "node-1", Version: "1", Logger: log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)

	start := make(chan struct{})
	done := make(chan error, 2)
	for i := 0; i < 2; i++ {
		go func() {
			<-start
			done <- a.shutdown(context.Background())
		}()
	}
	close(start)
	require.NoError(t, <-done)
	require.NoError(t, <-done)
}

func TestAcceptedReasonerRequestAfterShutdownBeginsReturnsUnavailable(t *testing.T) {
	a, err := New(Config{
		NodeID:        "node-1",
		Version:       "1",
		AgentFieldURL: "https://control-plane.example",
		Logger:        log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)
	a.RegisterReasoner("echo", func(context.Context, map[string]any) (any, error) {
		return map[string]any{"ok": true}, nil
	})
	a.shutdownMu.Lock()
	a.shuttingDown = true
	a.shutdownMu.Unlock()

	req := httptest.NewRequest(http.MethodPost, "/reasoners/echo", strings.NewReader(`{}`))
	req.Header.Set("X-Execution-ID", "exec-after-shutdown")
	recorder := httptest.NewRecorder()
	a.Handler().ServeHTTP(recorder, req)

	assert.Equal(t, http.StatusServiceUnavailable, recorder.Code)
	assert.Contains(t, recorder.Body.String(), "agent is shutting down")
}

func TestAsyncReasonerDispatchDuringShutdownNotifyIsAccepted(t *testing.T) {
	testDispatchDuringShutdownNotifyIsAccepted(t, "/reasoners/echo", true, false)
}

func TestSyncReasonerDispatchDuringShutdownNotifyIsAccepted(t *testing.T) {
	testDispatchDuringShutdownNotifyIsAccepted(t, "/reasoners/echo", false, false)
}

func TestSkillDispatchDuringShutdownNotifyIsAccepted(t *testing.T) {
	testDispatchDuringShutdownNotifyIsAccepted(t, "/skills/echo", false, true)
}

func TestExecuteDispatchDuringShutdownNotifyIsAccepted(t *testing.T) {
	testDispatchDuringShutdownNotifyIsAccepted(t, "/execute/echo", false, false)
}

func testDispatchDuringShutdownNotifyIsAccepted(t *testing.T, path string, async, skill bool) {
	t.Helper()
	notifyStarted := make(chan struct{})
	releaseNotify := make(chan struct{})
	cp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/v1/nodes/node-1/shutdown" {
			close(notifyStarted)
			select {
			case <-releaseNotify:
			case <-time.After(time.Second):
			}
		}
		_, _ = io.WriteString(w, `{}`)
	}))
	defer cp.Close()

	a, err := New(Config{
		NodeID: "node-1", Version: "1", AgentFieldURL: cp.URL,
		Logger: log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)
	var handlerCalled atomic.Bool
	handler := func(context.Context, map[string]any) (any, error) {
		handlerCalled.Store(true)
		return map[string]any{"ok": true}, nil
	}
	if skill {
		require.NoError(t, a.RegisterSkill("echo", handler))
	} else {
		a.RegisterReasoner("echo", handler)
	}

	shutdownDone := make(chan error, 1)
	go func() { shutdownDone <- a.shutdownWithOptions(context.Background(), true, time.Second) }()
	select {
	case <-notifyStarted:
	case <-time.After(time.Second):
		t.Fatal("shutdown notification did not start")
	}

	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(`{}`))
	req.Header.Set("X-Parent-Execution-ID", "existing-root")
	req.Header.Set("X-Agent-Instance-ID", processInstanceID)
	if async {
		req.Header.Set("X-Execution-ID", "exec-during-shutdown")
	}
	recorder := httptest.NewRecorder()
	a.Handler().ServeHTTP(recorder, req)

	wantStatus := http.StatusOK
	if async {
		wantStatus = http.StatusAccepted
	}
	assert.Equal(t, wantStatus, recorder.Code)
	require.Eventually(t, handlerCalled.Load, time.Second, time.Millisecond)
	close(releaseNotify)
	require.NoError(t, <-shutdownDone)

	after := httptest.NewRecorder()
	a.Handler().ServeHTTP(after, httptest.NewRequest(http.MethodPost, path, strings.NewReader(`{}`)))
	assert.Equal(t, http.StatusServiceUnavailable, after.Code)
	assert.Equal(t, "agent is shutting down\n", after.Body.String())
}

func TestServeReturnsAfterRemoteImmediateShutdown(t *testing.T) {
	cp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/nodes":
			_, _ = io.WriteString(w, `{"success":true}`)
		case "/api/v1/nodes/node-1/status":
			w.WriteHeader(http.StatusNoContent)
		case "/api/v1/nodes/node-1/shutdown":
			_, _ = io.WriteString(w, `{}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer cp.Close()

	a, err := New(Config{
		NodeID:           "node-1",
		Version:          "1",
		AgentFieldURL:    cp.URL,
		ListenAddress:    "127.0.0.1:0",
		DisableLeaseLoop: true,
		Logger:           log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)
	a.RegisterReasoner("echo", func(context.Context, map[string]any) (any, error) {
		return map[string]any{"ok": true}, nil
	})
	done := make(chan error, 1)
	go func() { done <- a.Serve(context.Background()) }()
	require.Eventually(t, func() bool {
		a.serverMu.RLock()
		serverStarted := a.server != nil
		a.serverMu.RUnlock()
		a.initMu.Lock()
		initialized := a.initialized
		a.initMu.Unlock()
		return serverStarted && initialized
	}, 500*time.Millisecond, 5*time.Millisecond)

	recorder := httptest.NewRecorder()
	a.Handler().ServeHTTP(recorder, httptest.NewRequest(
		http.MethodPost, "/shutdown", strings.NewReader(`{"graceful":false}`),
	))
	require.Equal(t, http.StatusAccepted, recorder.Code)
	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(500 * time.Millisecond):
		t.Fatal("Serve did not return after remote immediate shutdown")
	}
}

func TestShutdownAbandonsExecutionThatIgnoresCancellation(t *testing.T) {
	previous := postCancelSettlementTimeout
	postCancelSettlementTimeout = 20 * time.Millisecond
	t.Cleanup(func() { postCancelSettlementTimeout = previous })

	var logs bytes.Buffer
	started := make(chan struct{})
	a, err := New(Config{
		NodeID:          "node-1",
		Version:         "1",
		AgentFieldURL:   "https://control-plane.example",
		ShutdownTimeout: 10 * time.Millisecond,
		Logger:          log.New(&logs, "", 0),
	})
	require.NoError(t, err)
	// Avoid a real control-plane request while retaining AgentFieldURL so the
	// reasoner request follows the detached 202 path.
	a.client = nil
	a.RegisterReasoner("ignores-cancel", func(context.Context, map[string]any) (any, error) {
		close(started)
		select {}
	})

	req := httptest.NewRequest(http.MethodPost, "/reasoners/ignores-cancel", strings.NewReader(`{}`))
	req.Header.Set("X-Execution-ID", "exec-abandoned")
	recorder := httptest.NewRecorder()
	a.Handler().ServeHTTP(recorder, req)
	require.Equal(t, http.StatusAccepted, recorder.Code)
	<-started

	begin := time.Now()
	require.NoError(t, a.shutdown(context.Background()))
	assert.Less(t, time.Since(begin), 250*time.Millisecond)
	assert.Contains(t, logs.String(), "shutdown proceeding with 1 execution(s) abandoned after cancellation")
}

func TestShutdownWaitsForAcceptedAsyncExecutionTerminalStatus(t *testing.T) {
	statusPosted := make(chan map[string]any, 1)
	cp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/api/v1/nodes/node-1/shutdown":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{}`)
		case r.URL.Path == "/api/v1/executions/exec-1/status":
			var payload map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
			statusPosted <- payload
			w.WriteHeader(http.StatusNoContent)
		default:
			http.NotFound(w, r)
		}
	}))
	defer cp.Close()

	release := make(chan struct{})
	started := make(chan struct{})
	a, err := New(Config{
		NodeID:          "node-1",
		Version:         "1.0.0",
		AgentFieldURL:   cp.URL,
		ShutdownTimeout: time.Second,
		Logger:          log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)
	a.httpClient = cp.Client()
	a.RegisterReasoner("slow", func(context.Context, map[string]any) (any, error) {
		close(started)
		<-release
		return map[string]any{"ok": true}, nil
	})

	req := httptest.NewRequest(http.MethodPost, "/reasoners/slow", strings.NewReader(`{}`))
	req.Header.Set("X-Execution-ID", "exec-1")
	recorder := httptest.NewRecorder()
	a.Handler().ServeHTTP(recorder, req)
	require.Equal(t, http.StatusAccepted, recorder.Code)
	<-started

	shutdownDone := make(chan error, 1)
	go func() { shutdownDone <- a.shutdown(context.Background()) }()
	select {
	case err := <-shutdownDone:
		t.Fatalf("shutdown returned before the execution completed: %v", err)
	case <-time.After(50 * time.Millisecond):
	}
	close(release)
	require.NoError(t, <-shutdownDone)
	select {
	case payload := <-statusPosted:
		assert.Equal(t, "succeeded", payload["status"])
	default:
		t.Fatal("terminal status was not posted before shutdown returned")
	}
}

func TestShutdownTimeoutCancelsAcceptedAsyncExecutionAndReportsTerminalStatus(t *testing.T) {
	statusPosted := make(chan map[string]any, 1)
	cp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/api/v1/nodes/node-1/shutdown":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{}`)
		case r.URL.Path == "/api/v1/executions/exec-timeout/status":
			var payload map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
			statusPosted <- payload
			w.WriteHeader(http.StatusNoContent)
		default:
			http.NotFound(w, r)
		}
	}))
	defer cp.Close()

	started := make(chan struct{})
	a, err := New(Config{
		NodeID:          "node-1",
		Version:         "1.0.0",
		AgentFieldURL:   cp.URL,
		ShutdownTimeout: 200 * time.Millisecond,
		Logger:          log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)
	a.httpClient = cp.Client()
	a.RegisterReasoner("cancel-aware", func(ctx context.Context, _ map[string]any) (any, error) {
		close(started)
		select {
		case <-time.After(2 * time.Second):
			return nil, errors.New("reasoner was not cancelled")
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	})

	req := httptest.NewRequest(http.MethodPost, "/reasoners/cancel-aware", strings.NewReader(`{}`))
	req.Header.Set("X-Execution-ID", "exec-timeout")
	recorder := httptest.NewRecorder()
	a.Handler().ServeHTTP(recorder, req)
	require.Equal(t, http.StatusAccepted, recorder.Code)
	<-started

	begin := time.Now()
	require.NoError(t, a.shutdown(context.Background()))
	assert.Less(t, time.Since(begin), time.Second)
	select {
	case payload := <-statusPosted:
		assert.Contains(t, []any{"failed", "cancelled"}, payload["status"])
	default:
		t.Fatal("terminal status was not posted before shutdown returned")
	}
}

func TestAsyncContextCancellationDistinguishesGracefulShutdown(t *testing.T) {
	tests := []struct {
		name        string
		cancel      func(t *testing.T, a *Agent, executionID string)
		wantStatus  string
		wantMessage string
	}{
		{
			name: "agent graceful shutdown",
			cancel: func(t *testing.T, a *Agent, _ string) {
				t.Helper()
				require.NoError(t, a.shutdown(context.Background()))
			},
			wantStatus:  "cancelled",
			wantMessage: "cancelled during graceful shutdown",
		},
		{
			name: "caller cancellation",
			cancel: func(t *testing.T, a *Agent, executionID string) {
				t.Helper()
				require.True(t, a.CancelExecution(executionID))
			},
			wantStatus:  "failed",
			wantMessage: context.Canceled.Error(),
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			statusPosted := make(chan map[string]any, 1)
			cp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.URL.Path == "/api/v1/nodes/node-1/shutdown":
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{}`)
				case strings.HasPrefix(r.URL.Path, "/api/v1/executions/") && strings.HasSuffix(r.URL.Path, "/status"):
					var payload map[string]any
					require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
					statusPosted <- payload
					w.WriteHeader(http.StatusNoContent)
				default:
					http.NotFound(w, r)
				}
			}))
			defer cp.Close()

			a, err := New(Config{
				NodeID:          "node-1",
				Version:         "1.0.0",
				AgentFieldURL:   cp.URL,
				ShutdownTimeout: time.Millisecond,
				Logger:          log.New(io.Discard, "", 0),
			})
			require.NoError(t, err)
			a.httpClient = cp.Client()
			started := make(chan struct{})
			a.RegisterReasoner("cancel-aware", func(ctx context.Context, _ map[string]any) (any, error) {
				close(started)
				<-ctx.Done()
				return nil, ctx.Err()
			})

			executionID := "exec-" + strings.ReplaceAll(test.name, " ", "-")
			request := httptest.NewRequest(http.MethodPost, "/reasoners/cancel-aware", strings.NewReader(`{}`))
			request.Header.Set("X-Execution-ID", executionID)
			response := httptest.NewRecorder()
			a.Handler().ServeHTTP(response, request)
			require.Equal(t, http.StatusAccepted, response.Code)
			<-started

			test.cancel(t, a, executionID)
			select {
			case payload := <-statusPosted:
				require.Equal(t, test.wantStatus, payload["status"])
				require.Equal(t, test.wantMessage, payload["error"])
			case <-time.After(time.Second):
				t.Fatal("terminal status was not posted")
			}
		})
	}
}

func TestRegisteredHeartbeatInterval(t *testing.T) {
	a, err := New(Config{
		NodeID:               "node-1",
		Version:              "1.0.0",
		LeaseRefreshInterval: 15 * time.Second,
		Logger:               log.New(io.Discard, "", 0),
	})
	require.NoError(t, err)

	assert.Equal(t, "15s", a.registeredHeartbeatInterval())
	a.cfg.DisableLeaseLoop = true
	assert.Equal(t, "0s", a.registeredHeartbeatInterval())
}

// A NODE SAYS WHICH MACHINE IT RUNS ON, so a person reading a run sees
// "support · dumb" rather than the watcher's own machine.
func TestRegisterNode_SaysWhichMachineItRunsOn(t *testing.T) {
	var payload types.NodeRegistrationRequest
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			_ = json.NewDecoder(r.Body).Decode(&payload)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"registered"}`))
	}))
	defer server.Close()
	t.Setenv("AGENTFIELD_NODE_HOST", "dumb")
	a, err := New(Config{NodeID: "support", Version: "1.0.0", AgentFieldURL: server.URL, Logger: log.New(io.Discard, "", 0)})
	require.NoError(t, err)
	require.NoError(t, a.registerNode(context.Background()))
	custom, _ := payload.Metadata["custom"].(map[string]any)
	assert.Equal(t, "dumb", custom["host"])

	t.Setenv("AGENTFIELD_NODE_HOST", "")
	want, _ := os.Hostname()
	want, _, _ = strings.Cut(want, ".")
	assert.Equal(t, want, nodeHost())
}
