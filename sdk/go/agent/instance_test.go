package agent

import (
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type instanceTransport func(*http.Request) (*http.Response, error)

func (f instanceTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func instanceResponse(r *http.Request) *http.Response {
	return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(`{"success":true,"id":"worker","status":"ready"}`)), Request: r}
}
func TestProcessInstanceIdentityOnRegistrationLeasesAndStatus(t *testing.T) {
	require.Regexp(t, regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$`), processInstanceID)
	for n := 0; n < 2; n++ {
		a, err := New(Config{NodeID: "worker", Version: "1", AgentFieldURL: "http://cp.example", Logger: log.New(io.Discard, "", 0)})
		require.NoError(t, err)
		var requests int
		a.httpClient.Transport = instanceTransport(func(r *http.Request) (*http.Response, error) {
			requests++
			require.Equal(t, processInstanceID, r.Header.Get("X-Agent-Instance-ID"))
			var body map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			if strings.HasSuffix(r.URL.Path, "/register") || strings.HasSuffix(r.URL.Path, "/status") && strings.Contains(r.URL.Path, "/nodes/") {
				require.Equal(t, processInstanceID, body["instance_id"])
			}
			return instanceResponse(r), nil
		})
		require.NoError(t, a.registerNode(context.Background()))
		require.NoError(t, a.registerNode(context.Background()), "re-registration keeps the process id")
		_, release := a.registerCancellableExecution(context.Background(), "held")
		require.NoError(t, a.markReady(context.Background()))
		release()
		require.NoError(t, a.sendExecutionStatus("held", map[string]any{"status": "succeeded"}))
		require.Equal(t, 4, requests)
	}
}

func TestInstanceDrainKeepsLeasesAndAssignedChildrenUntilSettlement(t *testing.T) {
	a, err := New(Config{NodeID: "worker", Version: "1", AgentFieldURL: "http://cp.example", Logger: log.New(io.Discard, "", 0)})
	require.NoError(t, err)
	draining := make(chan struct{})
	childStarted := make(chan struct{})
	finishChild := make(chan struct{})
	var once sync.Once
	var mu sync.Mutex
	var phases []string
	a.httpClient.Transport = instanceTransport(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, processInstanceID, r.Header.Get("X-Agent-Instance-ID"))
		if strings.HasSuffix(r.URL.Path, "/shutdown") {
			once.Do(func() { close(draining) })
		}
		if strings.Contains(r.URL.Path, "/nodes/") && strings.HasSuffix(r.URL.Path, "/status") {
			var body struct{ Phase string }
			require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			mu.Lock()
			phases = append(phases, body.Phase)
			mu.Unlock()
		}
		return instanceResponse(r), nil
	})
	a.RegisterReasoner("child", func(context.Context, map[string]any) (any, error) {
		close(childStarted)
		<-finishChild
		return map[string]any{"ok": true}, nil
	})
	a.executionWG.Add(1) // already accepted build root
	done := make(chan error, 1)
	go func() { done <- a.shutdownWithOptions(context.Background(), true, time.Second) }()
	select {
	case <-draining:
	case <-time.After(time.Second):
		t.Fatal("drain did not start")
	}
	select {
	case <-a.stopLease:
		t.Fatal("leases closed before drain completed")
	default:
	}
	require.NoError(t, a.markReady(context.Background()))
	request := func(parent, instance string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(http.MethodPost, "/reasoners/child", strings.NewReader(`{}`))
		r.Header.Set("X-Execution-ID", "child")
		r.Header.Set("X-Parent-Execution-ID", parent)
		r.Header.Set("X-Agent-Instance-ID", instance)
		w := httptest.NewRecorder()
		a.Handler().ServeHTTP(w, r)
		return w
	}
	require.Equal(t, 503, request("", processInstanceID).Code, "new roots are refused")
	require.Equal(t, 503, request("root", "sibling").Code)
	require.Equal(t, 202, request("root", processInstanceID).Code)
	select {
	case <-childStarted:
	case <-time.After(time.Second):
		t.Fatal("assigned child did not enter")
	}
	a.executionWG.Done()
	select {
	case <-done:
		t.Fatal("shutdown abandoned its child")
	default:
	}
	close(finishChild)
	require.NoError(t, <-done)
	select {
	case <-a.stopLease:
	default:
		t.Fatal("leases did not close after settlement")
	}
	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []string{"draining", "stopped"}, phases)
}

func TestInstanceRedeliveryExecutesExactlyOnce(t *testing.T) {
	a, err := New(Config{NodeID: "worker", Version: "1", Logger: log.New(io.Discard, "", 0)})
	require.NoError(t, err)
	var count atomic.Int32
	started := make(chan struct{})
	finish := make(chan struct{})
	a.RegisterReasoner("build", func(context.Context, map[string]any) (any, error) {
		if count.Add(1) == 1 {
			close(started)
		}
		<-finish
		return map[string]any{"ok": true}, nil
	})
	raw, err := json.Marshal(linkDeliver{Kind: "http", Method: http.MethodPost, Path: "/reasoners/build", Body: []byte(`{}`)})
	require.NoError(t, err)
	f := linkFrame{ID: "delivery-one", Exec: "build-a", Body: raw}
	a.linkServe(f)
	<-started
	for n := 0; n < 8; n++ {
		a.linkServe(f)
	}
	close(finish)
	require.Eventually(t, func() bool { a.link.mu.Lock(); defer a.link.mu.Unlock(); return a.link.served[f.ID].ack != nil }, time.Second, time.Millisecond)
	for n := 0; n < 8; n++ {
		a.linkServe(f)
	}
	require.EqualValues(t, 1, count.Load())
}
