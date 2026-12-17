package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// syncResponseRecorder is a concurrency-safe http.ResponseWriter + http.Flusher
// for streaming SSE handler tests where the test goroutine observes frames
// while the handler goroutine is still active.
type syncResponseRecorder struct {
	mu      sync.Mutex
	header  http.Header
	code    int
	buf     bytes.Buffer
	written chan struct{}
}

func newSyncResponseRecorder() *syncResponseRecorder {
	return &syncResponseRecorder{
		header:  make(http.Header),
		code:    http.StatusOK,
		written: make(chan struct{}, 1),
	}
}

func (w *syncResponseRecorder) Header() http.Header {
	return w.header
}

func (w *syncResponseRecorder) WriteHeader(statusCode int) {
	w.mu.Lock()
	w.code = statusCode
	w.mu.Unlock()
}

func (w *syncResponseRecorder) Write(p []byte) (int, error) {
	w.mu.Lock()
	n, err := w.buf.Write(p)
	w.mu.Unlock()
	select {
	case w.written <- struct{}{}:
	default:
	}
	return n, err
}

func (w *syncResponseRecorder) Flush() {
	select {
	case w.written <- struct{}{}:
	default:
	}
}

func (w *syncResponseRecorder) BodyString() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.buf.String()
}

func (w *syncResponseRecorder) waitForSubstring(t *testing.T, done <-chan struct{}, substr string, timeout time.Duration) {
	t.Helper()
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	for {
		if strings.Contains(w.BodyString(), substr) {
			return
		}
		select {
		case <-w.written:
		case <-done:
			if strings.Contains(w.BodyString(), substr) {
				return
			}
			t.Fatalf("SSE handler exited before %q was written; body=%q", substr, w.BodyString())
		case <-timer.C:
			t.Fatalf("timed out waiting for %q in SSE stream; body=%q", substr, w.BodyString())
		}
	}
}

// TestStreamTriggerEvents_DeliversPublishedEvent confirms the SSE handler
// subscribes to the global trigger event bus and writes frames whose
// trigger_id matches the URL parameter — and filters out events for other
// triggers. End-to-end with a real LocalStorage so the handler's existence
// check (GetTrigger) passes.
func TestStreamTriggerEvents_DeliversPublishedEvent(t *testing.T) {
	provider, ctx := setupTestStorage(t)

	// Real Trigger row so the handler's GetTrigger lookup succeeds.
	trig := &types.Trigger{
		ID:             "trg_sse_test",
		SourceName:     "stripe",
		TargetNodeID:   "node-x",
		TargetReasoner: "handle_x",
		ManagedBy:      types.ManagedByUI,
		Enabled:        true,
		Config:         json.RawMessage(`{}`),
		CreatedAt:      time.Now().UTC(),
		UpdatedAt:      time.Now().UTC(),
	}
	require.NoError(t, provider.CreateTrigger(ctx, trig))

	dispatcher := services.NewTriggerDispatcher(provider, nil)
	h := NewTriggerHandlers(provider, dispatcher, nil)

	gin.SetMode(gin.TestMode)
	router := gin.New()
	router.GET("/api/v1/triggers/:trigger_id/events/stream", h.StreamTriggerEvents())

	streamCtx, cancel := context.WithCancel(context.Background())
	defer cancel()

	req := httptest.NewRequest("GET", "/api/v1/triggers/trg_sse_test/events/stream", nil).WithContext(streamCtx)
	w := newSyncResponseRecorder()

	// Run the SSE handler in a goroutine — it blocks on the bus channel.
	done := make(chan struct{})
	go func() {
		router.ServeHTTP(w, req)
		close(done)
	}()

	// Wait until the handler has subscribed and emitted the initial "connected" frame.
	w.waitForSubstring(t, done, "connected", 1*time.Second)
	require.Greater(t, events.GlobalTriggerEventBus.SubscriberCount(), 0, "SSE handler should have subscribed")

	// Publish an event for a DIFFERENT trigger first so that once the matching
	// event below is observed, the FIFO bus channel guarantees this one was
	// already received and filtered out.
	events.GlobalTriggerEventBus.Publish(events.TriggerEvent{
		Type:      events.TriggerEventTypeReceived,
		TriggerID: "some_other_trigger",
		EventID:   "evt_other_001",
	})

	// Publish an event for our trigger; the handler should write it.
	events.GlobalTriggerEventBus.Publish(events.TriggerEvent{
		Type:       events.TriggerEventTypeReceived,
		TriggerID:  "trg_sse_test",
		EventID:    "evt_sse_001",
		SourceName: "stripe",
		EventType:  "payment_intent.succeeded",
		Status:     types.InboundEventStatusReceived,
		Timestamp:  time.Now().UTC(),
	})

	// Wait until the matching frame is written, then stop the handler before
	// inspecting the final stream body.
	w.waitForSubstring(t, done, "evt_sse_001", 1*time.Second)

	cancel()
	select {
	case <-done:
	case <-time.After(1 * time.Second):
		t.Fatal("SSE handler did not exit within 1s of context cancel")
	}

	body := w.BodyString()
	assert.Contains(t, body, "connected", "initial connected frame")
	assert.Contains(t, body, "evt_sse_001", "subscribed trigger's event delivered")
	assert.NotContains(t, body, "evt_other_001", "other trigger's event filtered out")
}

// TestStreamTriggerEvents_TriggerNotFound returns 404 when the trigger ID
// doesn't exist, so a typo URL doesn't open a perpetual stream.
func TestStreamTriggerEvents_TriggerNotFound(t *testing.T) {
	provider, _ := setupTestStorage(t)
	h := NewTriggerHandlers(provider, services.NewTriggerDispatcher(provider, nil), nil)

	gin.SetMode(gin.TestMode)
	router := gin.New()
	router.GET("/api/v1/triggers/:trigger_id/events/stream", h.StreamTriggerEvents())

	req := httptest.NewRequest("GET", "/api/v1/triggers/nonexistent/events/stream", nil)
	w := httptest.NewRecorder()
	router.ServeHTTP(w, req)

	assert.Equal(t, 404, w.Code)
	assert.Contains(t, w.Body.String(), "not found")
}
