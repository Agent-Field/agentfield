package services

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"
)

// spyDeleteObservabilityStore wraps mockObservabilityStore and verifies that
// no DLQ row is deleted before its event_id has been marked delivered.
type spyDeleteObservabilityStore struct {
	*mockObservabilityStore
	deliveredMu   sync.Mutex
	deliveredIDs  map[string]int
	prematureDels atomic.Int64
}

func newSpyDeleteObservabilityStore() *spyDeleteObservabilityStore {
	return &spyDeleteObservabilityStore{
		mockObservabilityStore: newMockObservabilityStore(),
		deliveredIDs:           make(map[string]int),
	}
}

func (s *spyDeleteObservabilityStore) recordDelivered(eventID string) {
	s.deliveredMu.Lock()
	s.deliveredIDs[eventID]++
	s.deliveredMu.Unlock()
}

func (s *spyDeleteObservabilityStore) DeleteFromDeadLetterQueue(ctx context.Context, ids []int64) error {
	s.mockObservabilityStore.mu.Lock()
	idToEventID := make(map[int64]string, len(s.mockObservabilityStore.dlqEntries))
	for _, entry := range s.mockObservabilityStore.dlqEntries {
		idToEventID[entry.ID] = entry.EventID
	}
	s.mockObservabilityStore.mu.Unlock()

	s.deliveredMu.Lock()
	for _, id := range ids {
		if evID, ok := idToEventID[id]; ok && evID != "" {
			if s.deliveredIDs[evID] == 0 {
				s.prematureDels.Add(1)
			}
		}
	}
	s.deliveredMu.Unlock()

	return s.mockObservabilityStore.DeleteFromDeadLetterQueue(ctx, ids)
}

type slowDIDObservabilityStore struct {
	*mockObservabilityStore
	delay         time.Duration
	lookupStarted chan struct{}
	releaseLookup chan struct{}
	webDIDs       map[string]string
	didLookups    atomic.Int64
	startOnce     sync.Once
}

func (s *slowDIDObservabilityStore) GetDIDDocumentByAgentID(ctx context.Context, agentID string) (*types.DIDDocumentRecord, error) {
	s.didLookups.Add(1)
	if s.lookupStarted != nil {
		s.startOnce.Do(func() {
			close(s.lookupStarted)
		})
	}
	if s.releaseLookup != nil {
		select {
		case <-s.releaseLookup:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	} else if s.delay > 0 {
		select {
		case <-time.After(s.delay):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	if did, ok := s.webDIDs[agentID]; ok {
		return &types.DIDDocumentRecord{AgentID: agentID, DID: did}, nil
	}
	return nil, nil
}

func TestObservabilityForwarder_RedrivePagination471Rows(t *testing.T) {
	const totalRows = 471

	t.Run("receiver up empties queue in one redrive with every event delivered once", func(t *testing.T) {
		var mu sync.Mutex
		deliveredCounts := make(map[string]int, totalRows)

		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			var batch types.ObservabilityEventBatch
			require.NoError(t, json.Unmarshal(body, &batch))

			mu.Lock()
			for _, ev := range batch.Events {
				deliveredCounts[ev.EventID]++
			}
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		store := newMockObservabilityStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
		})

		expectedIDs := make([]string, totalRows)
		for i := 0; i < totalRows; i++ {
			id := uuid.New().String()
			expectedIDs[i] = id
			err := store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
				EventID:     id,
				EventType:   "execution_completed",
				EventSource: "execution",
				Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
				Data:        map[string]interface{}{"seq": i},
			}, "outage", 1)
			require.NoError(t, err)
		}

		autoRedrive := false
		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			MaxAttempts:           1,
			RetryBackoff:          5 * time.Millisecond,
			MaxRetryBackoff:       20 * time.Millisecond,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedrive:           &autoRedrive,
			HTTPClient:            testHTTPClient(),
		})
		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		resp := forwarder.Redrive(ctx)
		require.True(t, resp.Success, "redrive failed: %s", resp.Message)
		require.Equal(t, totalRows, resp.Processed)
		require.Equal(t, 0, resp.Failed)

		remaining, err := store.GetDeadLetterQueueCount(ctx)
		require.NoError(t, err)
		require.Equal(t, int64(0), remaining)

		mu.Lock()
		defer mu.Unlock()
		require.Len(t, deliveredCounts, totalRows)
		for _, id := range expectedIDs {
			require.Equal(t, 1, deliveredCounts[id], "event %s should be delivered exactly once", id)
		}
	})

	t.Run("partial failures terminate cleanly and leave only failed rows in DLQ", func(t *testing.T) {
		var mu sync.Mutex
		attemptedCounts := make(map[string]int, totalRows)
		failIDs := make(map[string]bool)

		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			var batch types.ObservabilityEventBatch
			require.NoError(t, json.Unmarshal(body, &batch))

			shouldFail := false
			mu.Lock()
			for _, ev := range batch.Events {
				attemptedCounts[ev.EventID]++
				if failIDs[ev.EventID] {
					shouldFail = true
				}
			}
			mu.Unlock()

			if shouldFail {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		store := newMockObservabilityStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
		})

		expectedFailCount := 0
		for i := 0; i < totalRows; i++ {
			id := uuid.New().String()
			if i%50 == 7 {
				failIDs[id] = true
				expectedFailCount++
			}
			err := store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
				EventID:     id,
				EventType:   "execution_completed",
				EventSource: "execution",
				Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
				Data:        map[string]interface{}{"seq": i},
			}, "outage", 1)
			require.NoError(t, err)
		}

		autoRedrive := false
		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			MaxAttempts:           1,
			RetryBackoff:          5 * time.Millisecond,
			MaxRetryBackoff:       20 * time.Millisecond,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedrive:           &autoRedrive,
			HTTPClient:            testHTTPClient(),
		}).(*observabilityForwarder)
		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		resp := forwarder.Redrive(ctx)
		require.False(t, resp.Success)
		require.Equal(t, totalRows-expectedFailCount, resp.Processed)
		require.Equal(t, expectedFailCount, resp.Failed)
		require.False(t, forwarder.failing.Load(), "4xx rejections must not set failing state")

		remainingEntries, err := store.GetDeadLetterQueue(ctx, 1000, 0)
		require.NoError(t, err)
		require.Len(t, remainingEntries, expectedFailCount)
		for _, entry := range remainingEntries {
			require.True(t, failIDs[entry.EventID], "unexpected row left in DLQ: %s", entry.EventID)
			require.Equal(t, 2, entry.RetryCount, "rejected row retry_count must be incremented")
			require.Contains(t, entry.ErrorMessage, "400")
		}

		mu.Lock()
		defer mu.Unlock()
		require.Len(t, attemptedCounts, totalRows)
		for id, cnt := range attemptedCounts {
			require.Equal(t, 1, cnt, "row %s should be attempted exactly once", id)
		}
	})

	t.Run("outage error stops manual redrive and enters failing state", func(t *testing.T) {
		var calls atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if calls.Add(1) > 3 {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		store := newMockObservabilityStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
		})
		for i := 0; i < 10; i++ {
			require.NoError(t, store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
				EventID:     uuid.New().String(),
				EventType:   "execution_completed",
				EventSource: "execution",
				Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
				Data:        map[string]interface{}{"seq": i},
			}, "outage", 1))
		}

		autoRedrive := false
		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			MaxAttempts:           1,
			RetryBackoff:          5 * time.Millisecond,
			MaxRetryBackoff:       20 * time.Millisecond,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedrive:           &autoRedrive,
			HTTPClient:            testHTTPClient(),
		}).(*observabilityForwarder)
		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		resp := forwarder.Redrive(ctx)
		require.False(t, resp.Success)
		require.Equal(t, 3, resp.Processed)
		require.Equal(t, 1, resp.Failed)
		require.True(t, forwarder.failing.Load(), "5xx outage during manual redrive must set failing state")
		require.Equal(t, int32(4), calls.Load(), "manual redrive must stop immediately on outage")
		remaining, err := store.GetDeadLetterQueueCount(ctx)
		require.NoError(t, err)
		require.Equal(t, int64(7), remaining)
	})
}

func TestObservabilityForwarder_Outage3000EventsZeroDropsAndAutoRedrive(t *testing.T) {
	// Reserve a loopback port and close it so connections are genuinely refused.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := ln.Addr().String()
	require.NoError(t, ln.Close())

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     "http://" + addr + "/events",
		Enabled: true,
	})

	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             25,
		BatchTimeout:          15 * time.Millisecond,
		HTTPTimeout:           500 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       40 * time.Millisecond,
		WorkerCount:           2,
		QueueSize:             1000,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	const totalEvents = 3000
	expectedIDs := make([]string, totalEvents)
	for i := 0; i < totalEvents; i++ {
		id := uuid.New().String()
		expectedIDs[i] = id
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		})
	}

	// Wait for all 3000 events to land in the DLQ while the webhook receiver is down.
	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == totalEvents
	}, 10*time.Second, 20*time.Millisecond)

	status := forwarder.GetStatus()
	require.Equal(t, int64(0), status.EventsDropped, "zero events may be dropped during outage")
	require.Equal(t, int64(totalEvents), status.DeadLettered)
	require.Equal(t, int64(totalEvents), status.DeadLetterCount)
	require.Equal(t, 0, status.QueueDepth)

	// Verify steady events arriving while in failing state drain without overflowing QueueSize.
	const extraSteady = 200
	for i := 0; i < extraSteady; i++ {
		id := uuid.New().String()
		expectedIDs = append(expectedIDs, id)
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": totalEvents + i},
		})
		require.Less(t, len(forwarder.eventQueue), forwarder.cfg.QueueSize, "queue must not overflow while failing")
	}

	const grandTotal = totalEvents + extraSteady
	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == grandTotal
	}, 5*time.Second, 20*time.Millisecond)
	require.Equal(t, int64(0), forwarder.GetStatus().EventsDropped)

	// Bring the webhook receiver back on the exact same address.
	var mu sync.Mutex
	deliveredCounts := make(map[string]int, grandTotal)
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))

		mu.Lock()
		for _, ev := range batch.Events {
			deliveredCounts[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	ln2, err := net.Listen("tcp", addr)
	require.NoError(t, err)
	srv.Listener = ln2
	srv.Start()
	defer srv.Close()

	// Without calling manual Redrive, automatic redrive must deliver every event once.
	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		if err != nil || c != 0 {
			return false
		}
		mu.Lock()
		n := len(deliveredCounts)
		mu.Unlock()
		return n == grandTotal
	}, 15*time.Second, 25*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	require.Len(t, deliveredCounts, grandTotal)
	for _, id := range expectedIDs {
		require.Equal(t, 1, deliveredCounts[id], "event %s must be delivered exactly once", id)
	}
	finalStatus := forwarder.GetStatus()
	require.Equal(t, int64(0), finalStatus.EventsDropped)
	require.Equal(t, int64(0), finalStatus.DeadLetterCount)
	require.Equal(t, int64(grandTotal), finalStatus.EventsForwarded)
}

func TestObservabilityForwarder_AutoRedriveDisabledStaysQueuedUntilManual(t *testing.T) {
	var receiverUp atomic.Bool
	var delivered atomic.Int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !receiverUp.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		body, _ := io.ReadAll(r.Body)
		var batch types.ObservabilityEventBatch
		if err := json.Unmarshal(body, &batch); err == nil {
			delivered.Add(int32(len(batch.Events)))
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	autoRedrive := false
	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             5,
		BatchTimeout:          15 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		WorkerCount:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedrive:           &autoRedrive,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	for i := 0; i < 15; i++ {
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     uuid.New().String(),
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		})
	}

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == 15
	}, 3*time.Second, 15*time.Millisecond)

	// Bring receiver back up and even send a live event to trigger recovery.
	receiverUp.Store(true)
	time.Sleep(80 * time.Millisecond)
	forwarder.enqueueEvent(types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventType:   "execution_completed",
		EventSource: "execution",
		Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
		Data:        map[string]interface{}{"live": true},
	})

	// Live event succeeds and clears failing state, but DLQ rows must remain untouched.
	require.Eventually(t, func() bool {
		return delivered.Load() >= 1
	}, 2*time.Second, 15*time.Millisecond)
	time.Sleep(100 * time.Millisecond)

	c, err := store.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(15), c, "DLQ must stay queued while auto-redrive is off")
	require.Equal(t, int32(1), delivered.Load())

	// Manual redrive drains all 15 rows.
	resp := forwarder.Redrive(ctx)
	require.True(t, resp.Success)
	require.Equal(t, 15, resp.Processed)
	c, err = store.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(0), c)
}

func TestObservabilityForwarder_ConcurrentManualAndAutoRedriveSingleFlight(t *testing.T) {
	var receiverUp atomic.Bool
	store := newSpyDeleteObservabilityStore()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !receiverUp.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		// Slow down slightly so auto-redrive and manual redrive definitely overlap.
		time.Sleep(3 * time.Millisecond)
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		for _, ev := range batch.Events {
			store.recordDelivered(ev.EventID)
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             10,
		BatchTimeout:          15 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		WorkerCount:           2,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	const totalEvents = 200
	expectedIDs := make([]string, totalEvents)
	for i := 0; i < totalEvents; i++ {
		id := uuid.New().String()
		expectedIDs[i] = id
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		})
	}

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == totalEvents
	}, 5*time.Second, 15*time.Millisecond)

	// Bring receiver up so auto-redrive starts, and simultaneously launch manual redrives.
	receiverUp.Store(true)
	var manualWG sync.WaitGroup
	responses := make([]types.ObservabilityRedriveResponse, 3)
	for i := range responses {
		manualWG.Add(1)
		go func(idx int) {
			defer manualWG.Done()
			time.Sleep(time.Duration(idx*15) * time.Millisecond)
			responses[idx] = forwarder.Redrive(ctx)
		}(i)
	}
	manualWG.Wait()

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == 0
	}, 10*time.Second, 20*time.Millisecond)

	for _, resp := range responses {
		require.True(t, resp.Success, "manual redrive should succeed: %s", resp.Message)
	}
	require.Equal(t, int64(0), store.prematureDels.Load(), "no DLQ row may be deleted before delivery")

	store.deliveredMu.Lock()
	defer store.deliveredMu.Unlock()
	require.Len(t, store.deliveredIDs, totalEvents)
	for _, id := range expectedIDs {
		require.Equal(t, 1, store.deliveredIDs[id], "event %s must be delivered exactly once", id)
	}
}

func TestObservabilityForwarder_ReceiverFailsMidRedriveResumesOnNextRecovery(t *testing.T) {
	// phase 0: down (initial outage)
	// phase 1: up for first 3 batches (30 events), then returns 503
	// phase 2: up permanently
	var phase atomic.Int32
	var phase1Accepted atomic.Int32

	var mu sync.Mutex
	deliveredCounts := make(map[string]int)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := phase.Load()
		if p == 0 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		if p == 1 {
			if phase1Accepted.Add(1) > 3 {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
		}

		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			deliveredCounts[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             10,
		BatchTimeout:          15 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		WorkerCount:           2,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	const totalEvents = 100
	expectedIDs := make([]string, totalEvents)
	for i := 0; i < totalEvents; i++ {
		id := uuid.New().String()
		expectedIDs[i] = id
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		})
	}

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == totalEvents
	}, 5*time.Second, 15*time.Millisecond)

	// First recovery accepts 3 batches (30 events), then fails mid-redrive.
	phase.Store(1)

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == 70 && forwarder.failing.Load() && !forwarder.isRedriveInFlight()
	}, 5*time.Second, 15*time.Millisecond)

	// Verify remaining 70 rows stay in DLQ while receiver is down again.
	time.Sleep(80 * time.Millisecond)
	c, err := store.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(70), c)

	// Second recovery finishes the remaining 70 rows automatically.
	phase.Store(2)

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == 0
	}, 5*time.Second, 20*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	require.Len(t, deliveredCounts, totalEvents)
	for _, id := range expectedIDs {
		require.Equal(t, 1, deliveredCounts[id], "event %s must be delivered exactly once across pause/resume", id)
	}
}

func TestObservabilityForwarder_AccessBusEventsNotDroppedDuringOutage(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := ln.Addr().String()
	require.NoError(t, ln.Close())

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     "http://" + addr + "/events",
		Enabled: true,
	})

	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             20,
		BatchTimeout:          15 * time.Millisecond,
		HTTPTimeout:           500 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       40 * time.Millisecond,
		WorkerCount:           2,
		QueueSize:             1000,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		HTTPClient:            testHTTPClient(),
	})

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	busDropsBefore := events.GlobalAccessEventBus.DroppedCount()
	runTag := fmt.Sprintf("outage-access-%s", uuid.New().String()[:8])
	const accessCount = 500
	for i := 0; i < accessCount; i++ {
		events.PublishAccessDecision(events.AccessEvent{
			Decision:     "deny",
			PolicyName:   runTag,
			ExecutionID:  fmt.Sprintf("%s-%d", runTag, i),
			TargetNodeID: "target-node",
			Reason:       "policy_denied",
		})
	}

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c >= accessCount
	}, 5*time.Second, 20*time.Millisecond)

	require.Equal(t, int64(0), events.GlobalAccessEventBus.DroppedCount()-busDropsBefore, "access bus must not drop events")
	require.Equal(t, int64(0), forwarder.GetStatus().EventsDropped)

	// Bring receiver up and verify every access decision is auto-redriven.
	var mu sync.Mutex
	seenAccess := make(map[string]int, accessCount)
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			if ev.EventSource == "access" {
				if data, ok := ev.Data.(map[string]interface{}); ok {
					if data["policy_name"] == runTag {
						if execID, ok := data["execution_id"].(string); ok {
							seenAccess[execID]++
						}
					}
				}
			}
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	ln2, err := net.Listen("tcp", addr)
	require.NoError(t, err)
	srv.Listener = ln2
	srv.Start()
	defer srv.Close()

	require.Eventually(t, func() bool {
		mu.Lock()
		n := len(seenAccess)
		mu.Unlock()
		return n == accessCount
	}, 10*time.Second, 25*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	for i := 0; i < accessCount; i++ {
		key := fmt.Sprintf("%s-%d", runTag, i)
		require.Equal(t, 1, seenAccess[key], "access decision %s must arrive once", key)
	}
}

func TestObservabilityForwarder_SlowDIDLookupDoesNotBlockSubscription(t *testing.T) {
	var mu sync.Mutex
	delivered := make(map[string]string)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			if ev.EventSource == "execution" {
				if data, ok := ev.Data.(map[string]interface{}); ok {
					execID, _ := data["execution_id"].(string)
					targetDID, _ := data["target_did"].(string)
					delivered[execID] = targetDID
				}
			}
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	lookupStarted := make(chan struct{})
	releaseLookup := make(chan struct{})
	slowStore := &slowDIDObservabilityStore{
		mockObservabilityStore: newMockObservabilityStore(),
		lookupStarted:          lookupStarted,
		releaseLookup:          releaseLookup,
		webDIDs:                map[string]string{"slow-node": "did:web:localhost%3A8080:agents:slow-node"},
	}
	slowStore.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	forwarder := NewObservabilityForwarder(slowStore, ObservabilityForwarderConfig{
		BatchSize:             50,
		BatchTimeout:          15 * time.Millisecond,
		WorkerCount:           2,
		QueueSize:             500,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   -1,
		HTTPClient:            testHTTPClient(),
	})

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() {
		select {
		case <-releaseLookup:
		default:
			close(releaseLookup)
		}
		require.NoError(t, forwarder.Stop(ctx))
	}()

	busDropsBefore := events.GlobalExecutionEventBus.DroppedCount()
	prefix := fmt.Sprintf("slow-did-%s", uuid.New().String()[:8])

	// Publish one event first to trigger the blocked DID lookup.
	events.PublishExecutionStarted(fmt.Sprintf("%s-0", prefix), "wf-slow", "slow-node", nil)

	select {
	case <-lookupStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for DID lookup to start")
	}

	// While the DID lookup is completely blocked, publish more events than the
	// 4096-slot execution bus channel buffer. Yield briefly between small bursts
	// so the subscription goroutine is scheduled even under GOMAXPROCS=1; if the
	// DID lookup ran inside the subscription goroutine, it would remain blocked
	// on releaseLookup and the bus channel would overflow and drop events.
	const totalCount = 4500
	for i := 1; i < totalCount; i++ {
		events.PublishExecutionStarted(fmt.Sprintf("%s-%d", prefix, i), "wf-slow", "slow-node", nil)
		if i%500 == 0 {
			time.Sleep(2 * time.Millisecond)
		}
	}

	// Confirm the execution event bus never dropped a single event while blocked.
	require.Equal(t, int64(0), events.GlobalExecutionEventBus.DroppedCount()-busDropsBefore,
		"execution bus must never overflow while DID lookup is blocked")

	// Unblock the DID lookup and verify every event is delivered with target_did populated.
	close(releaseLookup)

	require.Eventually(t, func() bool {
		mu.Lock()
		n := 0
		for i := 0; i < totalCount; i++ {
			if delivered[fmt.Sprintf("%s-%d", prefix, i)] == "did:web:localhost%3A8080:agents:slow-node" {
				n++
			}
		}
		mu.Unlock()
		return n == totalCount
	}, 10*time.Second, 25*time.Millisecond)

	// Single-flight + cache guarantees storage is hit only once across concurrent workers.
	require.Equal(t, int64(1), slowStore.didLookups.Load())
	require.Equal(t, int64(0), events.GlobalExecutionEventBus.DroppedCount()-busDropsBefore)
	require.Equal(t, int64(0), forwarder.GetStatus().EventsDropped)
}

func TestObservabilityForwarder_StartRedrivesPreExistingDLQ(t *testing.T) {
	var mu sync.Mutex
	delivered := make(map[string]int)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	const seeded = 30
	expectedIDs := make([]string, seeded)
	for i := 0; i < seeded; i++ {
		id := uuid.New().String()
		expectedIDs[i] = id
		require.NoError(t, store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		}, "pre-existing outage", 1))
	}

	// Periodic sweep disabled (-1) so only start-time redrive can drain these rows.
	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             10,
		BatchTimeout:          15 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   -1,
		HTTPClient:            testHTTPClient(),
	})

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		if err != nil || c != 0 {
			return false
		}
		mu.Lock()
		n := len(delivered)
		mu.Unlock()
		return n == seeded
	}, 5*time.Second, 20*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	for _, id := range expectedIDs {
		require.Equal(t, 1, delivered[id], "pre-existing DLQ event %s must be delivered once at Start", id)
	}
}

func TestObservabilityForwarder_GracefulShutdownFlushResentOnNextStart(t *testing.T) {
	var holdRequests atomic.Bool
	holdRequests.Store(true)
	releaseCh := make(chan struct{})

	var mu sync.Mutex
	delivered := make(map[string]int)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if holdRequests.Load() {
			select {
			case <-releaseCh:
			case <-r.Context().Done():
				return
			}
		}
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	cfg := ObservabilityForwarderConfig{
		BatchSize:             5,
		BatchTimeout:          500 * time.Millisecond,
		HTTPTimeout:           2 * time.Second,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		WorkerCount:           1,
		QueueSize:             100,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   -1,
		HTTPClient:            testHTTPClient(),
	}

	ctx := context.Background()
	fwd1 := NewObservabilityForwarder(store, cfg).(*observabilityForwarder)
	require.NoError(t, fwd1.Start(ctx))

	const total = 25
	expectedIDs := make([]string, total)
	for i := 0; i < total; i++ {
		id := uuid.New().String()
		expectedIDs[i] = id
		fwd1.enqueueEvent(types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		})
	}

	// Shut down fwd1 while the first batch is in flight and the rest are queued.
	// Shutdown cancels f.ctx and flushes all unsent events to the DLQ with a healthy receiver.
	require.NoError(t, fwd1.Stop(ctx))
	require.Equal(t, int64(0), fwd1.GetStatus().EventsDropped)

	dlqCount, err := store.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(total), dlqCount, "graceful shutdown must flush queued events to DLQ")

	// Start a new forwarder process against the same store and healthy receiver.
	holdRequests.Store(false)
	close(releaseCh)

	fwd2 := NewObservabilityForwarder(store, cfg)
	require.NoError(t, fwd2.Start(ctx))
	defer func() { require.NoError(t, fwd2.Stop(ctx)) }()

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		if err != nil || c != 0 {
			return false
		}
		mu.Lock()
		n := len(delivered)
		mu.Unlock()
		return n == total
	}, 5*time.Second, 20*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	for _, id := range expectedIDs {
		require.Equal(t, 1, delivered[id], "shutdown-flushed event %s must be delivered on next Start", id)
	}
}

func TestObservabilityForwarder_ReloadConfigTriggersAutoRedrive(t *testing.T) {
	var mu sync.Mutex
	delivered := make(map[string]int)

	healthyServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer healthyServer.Close()

	store := newMockObservabilityStore()
	// Start with webhook disabled and seeded DLQ rows.
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     healthyServer.URL,
		Enabled: false,
	})
	const batch1Count = 12
	expectedIDs := make([]string, 0, batch1Count*2)
	for i := 0; i < batch1Count; i++ {
		id := uuid.New().String()
		expectedIDs = append(expectedIDs, id)
		require.NoError(t, store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		}, "disabled", 0))
	}

	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             5,
		BatchTimeout:          15 * time.Millisecond,
		MaxAttempts:           1,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   -1,
		HTTPClient:            testHTTPClient(),
	})

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	// Enable webhook -> ReloadConfig must trigger auto-redrive.
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     healthyServer.URL,
		Enabled: true,
	})
	require.NoError(t, forwarder.ReloadConfig(ctx))

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == 0
	}, 5*time.Second, 20*time.Millisecond)

	// Now seed more rows and switch URL -> ReloadConfig must trigger auto-redrive again.
	server2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer server2.Close()

	for i := 0; i < batch1Count; i++ {
		id := uuid.New().String()
		expectedIDs = append(expectedIDs, id)
		require.NoError(t, store.AddToDeadLetterQueue(ctx, &types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": batch1Count + i},
		}, "url change", 0))
	}

	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server2.URL,
		Enabled: true,
	})
	require.NoError(t, forwarder.ReloadConfig(ctx))

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == 0
	}, 5*time.Second, 20*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	for _, id := range expectedIDs {
		require.Equal(t, 1, delivered[id])
	}
}

func TestObservabilityForwarder_PeriodicSweepRedrivesStrandedDLQ(t *testing.T) {
	var mu sync.Mutex
	delivered := make(map[string]int)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             5,
		BatchTimeout:          15 * time.Millisecond,
		MaxAttempts:           1,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   25 * time.Millisecond,
		HTTPClient:            testHTTPClient(),
	})

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	// Insert rows after Start while healthy (simulating rows stranded after a storage hiccup).
	const stranded = 15
	expectedIDs := make([]string, stranded)
	for i := 0; i < stranded; i++ {
		id := uuid.New().String()
		expectedIDs[i] = id
		require.NoError(t, store.AddToDeadLetterQueue(ctx, &types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		}, "stranded", 0))
	}

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		if err != nil || c != 0 {
			return false
		}
		mu.Lock()
		n := len(delivered)
		mu.Unlock()
		return n == stranded
	}, 5*time.Second, 20*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	for _, id := range expectedIDs {
		require.Equal(t, 1, delivered[id])
	}
}

func TestObservabilityForwarder_Poison400DoesNotBlockLiveOrRedrive(t *testing.T) {
	poisonID := "poison-event-" + uuid.New().String()
	var rejectPoison atomic.Bool
	rejectPoison.Store(true)
	var poisonAttempts atomic.Int32

	var mu sync.Mutex
	delivered := make(map[string]int)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))

		for _, ev := range batch.Events {
			if ev.EventID == poisonID && rejectPoison.Load() {
				poisonAttempts.Add(1)
				w.WriteHeader(http.StatusBadRequest)
				return
			}
		}
		mu.Lock()
		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	const maxAutoRetries = 4
	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             10,
		BatchTimeout:          15 * time.Millisecond,
		MaxAttempts:           3,
		RetryBackoff:          20 * time.Millisecond,
		MaxRetryBackoff:       60 * time.Millisecond,
		WorkerCount:           2,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   20 * time.Millisecond,
		AutoRedriveMaxRetries: maxAutoRetries,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	// Enqueue 100 events live, with 1 poison event in the middle.
	goodIDs := make([]string, 0, 99)
	for i := 0; i < 100; i++ {
		id := uuid.New().String()
		if i == 37 {
			id = poisonID
		} else {
			goodIDs = append(goodIDs, id)
		}
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		})
	}

	// All 99 good events are delivered live; only the 1 poison event lands in DLQ.
	require.Eventually(t, func() bool {
		mu.Lock()
		n := len(delivered)
		mu.Unlock()
		return n == 99
	}, 5*time.Second, 20*time.Millisecond)

	require.False(t, forwarder.failing.Load(), "400 rejection must never set failing state")

	// Wait for automatic redrive sweeps to retry the poison row up to maxAutoRetries and park it.
	require.Eventually(t, func() bool {
		status := forwarder.GetStatus()
		return status.DeadLetterCount == 1 && status.DeadLetterParkedCount == 1
	}, 5*time.Second, 20*time.Millisecond)

	entries, err := store.GetDeadLetterQueue(ctx, 10, 0)
	require.NoError(t, err)
	require.Len(t, entries, 1)
	require.Equal(t, poisonID, entries[0].EventID)
	require.Equal(t, forwarder.autoRedriveParkThreshold(), entries[0].RetryCount)
	require.GreaterOrEqual(t, entries[0].RetryCount, maxAutoRetries)
	require.Contains(t, entries[0].ErrorMessage, "400")
	require.False(t, forwarder.failing.Load())

	// Confirm automatic redrive stops retrying once parked.
	attemptsWhenParked := poisonAttempts.Load()
	time.Sleep(120 * time.Millisecond)
	require.Equal(t, attemptsWhenParked, poisonAttempts.Load(), "parked poison row must not be retried by auto-redrive")

	// Manual redrive still attempts parked rows.
	resp := forwarder.Redrive(ctx)
	require.False(t, resp.Success)
	require.Equal(t, 0, resp.Processed)
	require.Equal(t, 1, resp.Failed)
	require.Greater(t, poisonAttempts.Load(), attemptsWhenParked, "manual redrive must still try parked rows")
	require.False(t, forwarder.failing.Load())

	// Once the receiver accepts the event, manual redrive delivers and deletes it.
	rejectPoison.Store(false)
	resp = forwarder.Redrive(ctx)
	require.True(t, resp.Success)
	require.Equal(t, 1, resp.Processed)
	require.Equal(t, int64(0), forwarder.GetStatus().DeadLetterCount)
	require.Equal(t, int64(0), forwarder.GetStatus().DeadLetterParkedCount)

	mu.Lock()
	defer mu.Unlock()
	for _, id := range goodIDs {
		require.Equal(t, 1, delivered[id])
	}
	require.Equal(t, 1, delivered[poisonID])
}

func testReceiverWide4xxOutageAutoRecovers(t *testing.T, statusCode int) {
	t.Helper()

	var failingStatus atomic.Bool
	failingStatus.Store(true)
	var httpCalls atomic.Int32

	var mu sync.Mutex
	delivered := make(map[string]int)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		httpCalls.Add(1)
		if failingStatus.Load() {
			w.WriteHeader(statusCode)
			return
		}
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	const maxAutoRetries = 2
	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             5,
		BatchTimeout:          15 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          15 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		WorkerCount:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   20 * time.Millisecond,
		AutoRedriveMaxRetries: maxAutoRetries,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	const total = 15
	expectedIDs := make([]string, total)
	for i := 0; i < total; i++ {
		id := uuid.New().String()
		expectedIDs[i] = id
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		})
	}

	// Receiver answers with statusCode for longer than the old max-retries cap:
	// forwarder must enter failing state, keep all rows unparked, and probe single batches.
	require.Eventually(t, func() bool {
		status := forwarder.GetStatus()
		return forwarder.failing.Load() &&
			status.DeadLetterCount == total &&
			forwarder.probeAttempts.Load() >= int64(maxAutoRetries+5)
	}, 5*time.Second, 20*time.Millisecond)

	status := forwarder.GetStatus()
	require.Equal(t, int64(total), status.DeadLetterCount)
	require.Equal(t, int64(0), status.DeadLetterParkedCount, "HTTP %d outage must never park rows", statusCode)
	require.Equal(t, int64(0), status.EventsDropped)
	require.True(t, forwarder.failing.Load(), "HTTP %d must engage failing state", statusCode)

	// Receiver recovers to 200: every event must be delivered automatically with no manual redrive.
	failingStatus.Store(false)

	require.Eventually(t, func() bool {
		st := forwarder.GetStatus()
		mu.Lock()
		n := len(delivered)
		mu.Unlock()
		return st.DeadLetterCount == 0 && st.DeadLetterParkedCount == 0 && !forwarder.failing.Load() && n == total
	}, 5*time.Second, 20*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	for _, id := range expectedIDs {
		require.Equal(t, 1, delivered[id], "event %s must be delivered exactly once", id)
	}
}

func TestObservabilityForwarder_Unauthorized401TreatedAsOutageAndAutoRecovers(t *testing.T) {
	testReceiverWide4xxOutageAutoRecovers(t, http.StatusUnauthorized)
}

func TestObservabilityForwarder_NotFound404TreatedAsOutageAndAutoRecovers(t *testing.T) {
	testReceiverWide4xxOutageAutoRecovers(t, http.StatusNotFound)
}

func TestObservabilityForwarder_ManualRedriveDeliversRowsAddedDuringRun(t *testing.T) {
	store := newMockObservabilityStore()

	const initialRows = 30
	const addedDuringRun = 20
	expectedIDs := make([]string, 0, initialRows+addedDuringRun)
	var addOnce sync.Once
	var reqCount atomic.Int32

	var mu sync.Mutex
	delivered := make(map[string]int)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))
		mu.Lock()
		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}
		mu.Unlock()

		// While the manual redrive is in the middle of draining, append 20 new DLQ rows.
		if reqCount.Add(1) == 10 {
			addOnce.Do(func() {
				for i := 0; i < addedDuringRun; i++ {
					id := fmt.Sprintf("added-during-redrive-%d", i)
					require.NoError(t, store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
						EventID:     id,
						EventType:   "execution_completed",
						EventSource: "execution",
						Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
						Data:        map[string]interface{}{"added": i},
					}, "concurrent write", 0))
				}
			})
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})
	for i := 0; i < initialRows; i++ {
		id := fmt.Sprintf("initial-row-%d", i)
		expectedIDs = append(expectedIDs, id)
		require.NoError(t, store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		}, "outage", 1))
	}
	for i := 0; i < addedDuringRun; i++ {
		expectedIDs = append(expectedIDs, fmt.Sprintf("added-during-redrive-%d", i))
	}

	autoRedrive := false
	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		MaxAttempts:           1,
		RetryBackoff:          5 * time.Millisecond,
		MaxRetryBackoff:       20 * time.Millisecond,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedrive:           &autoRedrive,
		AutoRedriveInterval:   -1,
		HTTPClient:            testHTTPClient(),
	})

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	resp := forwarder.Redrive(ctx)
	require.True(t, resp.Success, "redrive failed: %s", resp.Message)
	require.Equal(t, initialRows+addedDuringRun, resp.Processed)
	require.Equal(t, 0, resp.Failed)

	remaining, err := store.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(0), remaining, "rows dead-lettered during manual redrive must not be stranded")

	mu.Lock()
	defer mu.Unlock()
	require.Len(t, delivered, initialRows+addedDuringRun)
	for _, id := range expectedIDs {
		require.Equal(t, 1, delivered[id], "event %s must be delivered exactly once", id)
	}
}

func TestObservabilityForwarder_DisableWebhookWhileFailingDoesNotSpin(t *testing.T) {
	probeEntered := make(chan struct{})
	var probeEnteredOnce sync.Once
	var requestCount atomic.Int64

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := requestCount.Add(1)
		if n >= 2 {
			// Signal once a DLQ probe is actually in flight, then delay so
			// ReloadConfig disables the webhook while the probe is mid-request.
			probeEnteredOnce.Do(func() { close(probeEntered) })
			select {
			case <-time.After(80 * time.Millisecond):
			case <-r.Context().Done():
				return
			}
		}
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             1,
		BatchTimeout:          10 * time.Millisecond,
		HTTPTimeout:           150 * time.Millisecond,
		MaxAttempts:           1,
		RetryBackoff:          15 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		WorkerCount:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   -1,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	// Trigger failing state.
	forwarder.enqueueEvent(types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventType:   "execution_completed",
		EventSource: "execution",
		Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
		Data:        map[string]interface{}{"seq": 1},
	})

	// Wait until the probeLoop actually has an HTTP probe in flight.
	select {
	case <-probeEntered:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for probe request")
	}

	// Disable the webhook while the probe is in flight (the exact spin trigger).
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: false,
	})
	require.NoError(t, forwarder.ReloadConfig(ctx))

	// Measure probe attempts over 500 ms after disabling.
	attemptsBefore := forwarder.probeAttempts.Load()
	httpBefore := requestCount.Load()
	time.Sleep(500 * time.Millisecond)
	attemptsDelta := forwarder.probeAttempts.Load() - attemptsBefore
	httpDelta := requestCount.Load() - httpBefore

	require.LessOrEqual(t, attemptsDelta, int64(3), "probeLoop must not busy-spin when webhook is disabled")
	require.LessOrEqual(t, httpDelta, int64(1), "no new HTTP probes should fire after disabling webhook")
	require.False(t, forwarder.failing.Load(), "in-flight probe from old epoch must not re-enter failing state")
}

func TestObservabilityForwarder_FailingFastPathNoRetriesOrDrops(t *testing.T) {
	var httpAttempts atomic.Int64

	// Slow/hanging receiver: every attempt takes 80ms (or hits HTTPTimeout) and fails with 503.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		httpAttempts.Add(1)
		select {
		case <-time.After(120 * time.Millisecond):
		case <-r.Context().Done():
			return
		}
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	// Small QueueSize (40) and small MaxSpillSize (40) => total in-memory capacity = 80 events.
	// Without the failing-state fast path, sending 300 events (30 batches) would both
	// make ~60 HTTP attempts / wait seconds in backoff AND overflow the 80-event capacity.
	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             10,
		BatchTimeout:          10 * time.Millisecond,
		HTTPTimeout:           60 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          2 * time.Second,
		MaxRetryBackoff:       5 * time.Second,
		WorkerCount:           2,
		QueueSize:             40,
		MaxSpillSize:          40,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   -1,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	// First batch puts the forwarder into failing state (with failNextProbe 2s away).
	for i := 0; i < 10; i++ {
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     uuid.New().String(),
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"phase": "trigger", "seq": i},
		})
	}

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == 10 && forwarder.failing.Load()
	}, 5*time.Second, 20*time.Millisecond)

	sendsBefore := httpAttempts.Load()
	start := time.Now()

	// Send 300 events (30 batches, >3x total queue+spill capacity) while failing.
	const burstWhileFailing = 300
	for i := 0; i < burstWhileFailing; i++ {
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     uuid.New().String(),
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"phase": "failing", "seq": i},
		})
		// Yield briefly every 20 events so fast-path workers drain continuously while
		// remaining far faster than any HTTP retry or backoff path could ever drain.
		if i%20 == 19 {
			time.Sleep(2 * time.Millisecond)
		}
	}

	require.Eventually(t, func() bool {
		c, err := store.GetDeadLetterQueueCount(ctx)
		return err == nil && c == 10+burstWhileFailing
	}, 1*time.Second, 10*time.Millisecond)

	elapsed := time.Since(start)
	require.Less(t, elapsed, 800*time.Millisecond, "failing-state batches must reach DLQ without HTTP timeouts or backoff waits")
	require.Equal(t, int64(0), httpAttempts.Load()-sendsBefore, "while failing (before next probe), zero HTTP send attempts should occur")
	require.Equal(t, int64(0), forwarder.GetStatus().EventsDropped, "zero events may be dropped while failing even with small spill buffer")
}

func TestIsRejectionErrorClassification(t *testing.T) {
	for _, code := range []int{400, 405, 413, 415, 422} {
		require.True(t, isRejectionError(&webhookHTTPError{StatusCode: code}), "HTTP %d must classify as rejection", code)
	}
	for _, code := range []int{401, 403, 404, 407, 408, 429, 500, 502, 503, 504} {
		require.False(t, isRejectionError(&webhookHTTPError{StatusCode: code}), "HTTP %d must classify as outage", code)
	}
	require.False(t, isRejectionError(fmt.Errorf("http request: connection refused")))
	require.False(t, isRejectionError(context.DeadlineExceeded))
}

func TestObservabilityForwarder_ReloadConfigHeaderAndSecretFixProbesImmediately(t *testing.T) {
	t.Run("401 receiver fixed by header change via ReloadConfig", func(t *testing.T) {
		var mu sync.Mutex
		delivered := make(map[string]int)

		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer good-token" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			var batch types.ObservabilityEventBatch
			require.NoError(t, json.Unmarshal(body, &batch))
			mu.Lock()
			for _, ev := range batch.Events {
				delivered[ev.EventID]++
			}
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		store := newMockObservabilityStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
			Headers: map[string]string{"Authorization": "Bearer bad-token"},
		})

		// Long backoff + periodic sweep disabled so ONLY ReloadConfig's immediate probe can deliver promptly.
		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			BatchSize:             5,
			BatchTimeout:          15 * time.Millisecond,
			MaxAttempts:           1,
			RetryBackoff:          5 * time.Second,
			MaxRetryBackoff:       10 * time.Second,
			WorkerCount:           1,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedriveInterval:   -1,
			HTTPClient:            testHTTPClient(),
		}).(*observabilityForwarder)

		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		const total = 10
		expectedIDs := make([]string, total)
		for i := 0; i < total; i++ {
			id := uuid.New().String()
			expectedIDs[i] = id
			forwarder.enqueueEvent(types.ObservabilityEvent{
				EventID:     id,
				EventType:   "execution_completed",
				EventSource: "execution",
				Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
				Data:        map[string]interface{}{"seq": i},
			})
		}

		require.Eventually(t, func() bool {
			return forwarder.failing.Load() && forwarder.GetStatus().DeadLetterCount == total
		}, 3*time.Second, 20*time.Millisecond)
		require.Equal(t, int64(0), forwarder.GetStatus().DeadLetterParkedCount)

		// Fix only the Authorization header and reload config.
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
			Headers: map[string]string{"Authorization": "Bearer good-token"},
		})
		start := time.Now()
		require.NoError(t, forwarder.ReloadConfig(ctx))

		require.Eventually(t, func() bool {
			st := forwarder.GetStatus()
			mu.Lock()
			n := len(delivered)
			mu.Unlock()
			return st.DeadLetterCount == 0 && !forwarder.failing.Load() && n == total
		}, 2*time.Second, 15*time.Millisecond)
		require.Less(t, time.Since(start), 2*time.Second, "ReloadConfig must probe immediately without waiting for backoff")

		mu.Lock()
		defer mu.Unlock()
		for _, id := range expectedIDs {
			require.Equal(t, 1, delivered[id])
		}
	})

	t.Run("401 receiver fixed by secret change via ReloadConfig", func(t *testing.T) {
		const goodSecret = "rotated-secret-value"
		badSecret := "old-secret-value"

		var mu sync.Mutex
		delivered := make(map[string]int)

		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			expectedSig := generateObservabilitySignature(goodSecret, body)
			if r.Header.Get("X-AgentField-Signature") != expectedSig {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			var batch types.ObservabilityEventBatch
			require.NoError(t, json.Unmarshal(body, &batch))
			mu.Lock()
			for _, ev := range batch.Events {
				delivered[ev.EventID]++
			}
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		store := newMockObservabilityStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:        "global",
			URL:       server.URL,
			Enabled:   true,
			Secret:    &badSecret,
			HasSecret: true,
		})

		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			BatchSize:             5,
			BatchTimeout:          15 * time.Millisecond,
			MaxAttempts:           1,
			RetryBackoff:          5 * time.Second,
			MaxRetryBackoff:       10 * time.Second,
			WorkerCount:           1,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedriveInterval:   -1,
			HTTPClient:            testHTTPClient(),
		}).(*observabilityForwarder)

		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		const total = 8
		expectedIDs := make([]string, total)
		for i := 0; i < total; i++ {
			id := uuid.New().String()
			expectedIDs[i] = id
			forwarder.enqueueEvent(types.ObservabilityEvent{
				EventID:     id,
				EventType:   "execution_completed",
				EventSource: "execution",
				Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
				Data:        map[string]interface{}{"seq": i},
			})
		}

		require.Eventually(t, func() bool {
			return forwarder.failing.Load() && forwarder.GetStatus().DeadLetterCount == total
		}, 3*time.Second, 20*time.Millisecond)

		newSecret := goodSecret
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:        "global",
			URL:       server.URL,
			Enabled:   true,
			Secret:    &newSecret,
			HasSecret: true,
		})
		require.NoError(t, forwarder.ReloadConfig(ctx))

		require.Eventually(t, func() bool {
			st := forwarder.GetStatus()
			mu.Lock()
			n := len(delivered)
			mu.Unlock()
			return st.DeadLetterCount == 0 && !forwarder.failing.Load() && n == total
		}, 2*time.Second, 15*time.Millisecond)

		mu.Lock()
		defer mu.Unlock()
		for _, id := range expectedIDs {
			require.Equal(t, 1, delivered[id])
		}
	})

	t.Run("still-broken header change probes once and backs off without spinning", func(t *testing.T) {
		var httpCalls atomic.Int64
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			httpCalls.Add(1)
			w.WriteHeader(http.StatusUnauthorized)
		}))
		defer server.Close()

		store := newMockObservabilityStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
			Headers: map[string]string{"Authorization": "Bearer bad-1"},
		})

		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			BatchSize:             5,
			BatchTimeout:          15 * time.Millisecond,
			MaxAttempts:           1,
			RetryBackoff:          250 * time.Millisecond,
			MaxRetryBackoff:       500 * time.Millisecond,
			WorkerCount:           1,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedriveInterval:   -1,
			HTTPClient:            testHTTPClient(),
		}).(*observabilityForwarder)

		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     uuid.New().String(),
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": 1},
		})
		require.Eventually(t, func() bool {
			return forwarder.failing.Load() && forwarder.GetStatus().DeadLetterCount == 1
		}, 3*time.Second, 15*time.Millisecond)

		attemptsBefore := forwarder.probeAttempts.Load()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
			Headers: map[string]string{"Authorization": "Bearer bad-2"},
		})
		require.NoError(t, forwarder.ReloadConfig(ctx))

		require.Eventually(t, func() bool {
			return forwarder.probeAttempts.Load() > attemptsBefore
		}, 1*time.Second, 10*time.Millisecond)

		time.Sleep(300 * time.Millisecond)
		delta := forwarder.probeAttempts.Load() - attemptsBefore
		require.LessOrEqual(t, delta, int64(3), "failed reload probe must back off and never spin")
		require.True(t, forwarder.failing.Load())
	})
}

func TestObservabilityForwarder_OutageRowsNotParkedWithSmallMaxRetries(t *testing.T) {
	for _, maxRetries := range []int{1, 2, 3} {
		maxRetries := maxRetries
		t.Run(fmt.Sprintf("auto_redrive_max_retries=%d", maxRetries), func(t *testing.T) {
			var failOutage atomic.Bool
			failOutage.Store(true)

			var mu sync.Mutex
			delivered := make(map[string]int)

			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if failOutage.Load() {
					w.WriteHeader(http.StatusServiceUnavailable)
					return
				}
				body, err := io.ReadAll(r.Body)
				require.NoError(t, err)
				var batch types.ObservabilityEventBatch
				require.NoError(t, json.Unmarshal(body, &batch))
				mu.Lock()
				for _, ev := range batch.Events {
					delivered[ev.EventID]++
				}
				mu.Unlock()
				w.WriteHeader(http.StatusOK)
			}))
			defer server.Close()

			store := newMockObservabilityStore()
			store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
				ID:      "global",
				URL:     server.URL,
				Enabled: true,
			})

			const maxAttempts = 3
			forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
				BatchSize:             10,
				BatchTimeout:          15 * time.Millisecond,
				MaxAttempts:           maxAttempts,
				RetryBackoff:          15 * time.Millisecond,
				MaxRetryBackoff:       30 * time.Millisecond,
				WorkerCount:           1,
				SnapshotInterval:      -1,
				ConfigRefreshInterval: -1,
				DropWarningInterval:   -1,
				AutoRedriveInterval:   -1,
				AutoRedriveMaxRetries: maxRetries,
				HTTPClient:            testHTTPClient(),
			}).(*observabilityForwarder)

			ctx := context.Background()
			require.NoError(t, forwarder.Start(ctx))
			defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

			const total = 20
			expectedIDs := make([]string, total)
			for i := 0; i < total; i++ {
				id := uuid.New().String()
				expectedIDs[i] = id
				forwarder.enqueueEvent(types.ObservabilityEvent{
					EventID:     id,
					EventType:   "execution_completed",
					EventSource: "execution",
					Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
					Data:        map[string]interface{}{"seq": i},
				})
			}

			require.Eventually(t, func() bool {
				return forwarder.failing.Load() && forwarder.GetStatus().DeadLetterCount == total
			}, 5*time.Second, 20*time.Millisecond)

			// Confirm the initial outage batch actually wrote rows at retry_count == MaxAttempts (3)
			// and that none of them are parked.
			entries, err := store.GetDeadLetterQueue(ctx, 100, 0)
			require.NoError(t, err)
			require.Len(t, entries, total)
			hasMaxAttemptRow := false
			for _, e := range entries {
				if e.RetryCount == maxAttempts {
					hasMaxAttemptRow = true
					break
				}
			}
			require.True(t, hasMaxAttemptRow, "expected initial outage rows written with retry_count == MaxAttempts (%d)", maxAttempts)
			require.Equal(t, int64(0), forwarder.GetStatus().DeadLetterParkedCount, "outage rows must not be parked when auto_redrive_max_retries=%d", maxRetries)

			// Recover receiver: all 20 rows must auto-deliver with no manual redrive.
			failOutage.Store(false)
			require.Eventually(t, func() bool {
				st := forwarder.GetStatus()
				mu.Lock()
				n := len(delivered)
				mu.Unlock()
				return st.DeadLetterCount == 0 && st.DeadLetterParkedCount == 0 && !forwarder.failing.Load() && n == total
			}, 5*time.Second, 20*time.Millisecond)

			mu.Lock()
			defer mu.Unlock()
			for _, id := range expectedIDs {
				require.Equal(t, 1, delivered[id])
			}
		})
	}
}

// emptyPageInjectStore wraps mockObservabilityStore and appends extra DLQ rows
// right as a specific empty-page read returns [] — allowing deterministic tests
// of both the in-run follow-up pass (on the 1st empty page) and the post-run
// retrigger (on the 2nd empty page, after the in-run loop exits).
type emptyPageInjectStore struct {
	*mockObservabilityStore
	injectOnEmptyCall int // 1-based empty return index
	emptyCalls        atomic.Int32
	injectOnce        sync.Once
	onInject          func()
}

func (s *emptyPageInjectStore) maybeInject(isEmpty bool) {
	if !isEmpty || s.injectOnEmptyCall <= 0 || s.onInject == nil {
		return
	}
	if int(s.emptyCalls.Add(1)) == s.injectOnEmptyCall {
		s.injectOnce.Do(s.onInject)
	}
}

func (s *emptyPageInjectStore) GetDeadLetterQueue(ctx context.Context, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	entries, err := s.mockObservabilityStore.GetDeadLetterQueue(ctx, limit, offset)
	if err == nil {
		s.maybeInject(len(entries) == 0)
	}
	return entries, err
}

func (s *emptyPageInjectStore) GetDeadLetterQueueEligible(ctx context.Context, maxRetries, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	entries, err := s.mockObservabilityStore.GetDeadLetterQueueEligible(ctx, maxRetries, limit, offset)
	if err == nil {
		s.maybeInject(len(entries) == 0)
	}
	return entries, err
}

func TestObservabilityForwarder_FollowUpPassDeliversRowsAddedAfterEmptyPage(t *testing.T) {
	seedRows := func(t *testing.T, store *mockObservabilityStore, prefix string, n int) []string {
		t.Helper()
		ids := make([]string, 0, n)
		for i := 0; i < n; i++ {
			id := fmt.Sprintf("%s-%d", prefix, i)
			ids = append(ids, id)
			require.NoError(t, store.AddToDeadLetterQueue(context.Background(), &types.ObservabilityEvent{
				EventID:     id,
				EventType:   "execution_completed",
				EventSource: "execution",
				Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
				Data:        map[string]interface{}{"seq": i},
			}, "outage", 0))
		}
		return ids
	}

	t.Run("manual redrive in-run follow-up pass after empty page", func(t *testing.T) {
		var mu sync.Mutex
		delivered := make(map[string]int)

		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			var batch types.ObservabilityEventBatch
			require.NoError(t, json.Unmarshal(body, &batch))
			mu.Lock()
			for _, ev := range batch.Events {
				delivered[ev.EventID]++
			}
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		base := newMockObservabilityStore()
		base.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
		})
		expectedIDs := seedRows(t, base, "manual-initial", 10)
		lateIDs := make([]string, 0, 5)
		for i := 0; i < 5; i++ {
			lateIDs = append(lateIDs, fmt.Sprintf("manual-late-%d", i))
		}
		expectedIDs = append(expectedIDs, lateIDs...)

		store := &emptyPageInjectStore{
			mockObservabilityStore: base,
			injectOnEmptyCall:      1, // 1st empty page ends Pass 1; Pass 2 must pick these up
			onInject: func() {
				seedRows(t, base, "manual-late", 5)
			},
		}

		autoRedrive := false
		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			MaxAttempts:           1,
			RetryBackoff:          5 * time.Millisecond,
			MaxRetryBackoff:       20 * time.Millisecond,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedrive:           &autoRedrive,
			AutoRedriveInterval:   -1,
			HTTPClient:            testHTTPClient(),
		})

		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		resp := forwarder.Redrive(ctx)
		require.True(t, resp.Success, "redrive failed: %s", resp.Message)
		require.Equal(t, 15, resp.Processed, "in-run follow-up pass must deliver rows added after Pass 1 empty page")
		c, err := base.GetDeadLetterQueueCount(ctx)
		require.NoError(t, err)
		require.Equal(t, int64(0), c)

		mu.Lock()
		defer mu.Unlock()
		for _, id := range expectedIDs {
			require.Equal(t, 1, delivered[id])
		}
	})

	t.Run("auto redrive in-run follow-up pass after empty page", func(t *testing.T) {
		var mu sync.Mutex
		delivered := make(map[string]int)

		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			var batch types.ObservabilityEventBatch
			require.NoError(t, json.Unmarshal(body, &batch))
			mu.Lock()
			for _, ev := range batch.Events {
				delivered[ev.EventID]++
			}
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		base := newMockObservabilityStore()
		base.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
		})
		expectedIDs := seedRows(t, base, "auto-inrun-initial", 10)
		for i := 0; i < 5; i++ {
			expectedIDs = append(expectedIDs, fmt.Sprintf("auto-inrun-late-%d", i))
		}

		store := &emptyPageInjectStore{
			mockObservabilityStore: base,
			injectOnEmptyCall:      1, // 1st empty page ends Pass 1; in-run Pass 2 must deliver them
			onInject: func() {
				seedRows(t, base, "auto-inrun-late", 5)
			},
		}

		autoRedrive := false // Start without background auto-redrive so we test drainDLQForAutoRedrive directly
		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			BatchSize:             5,
			MaxAttempts:           1,
			RetryBackoff:          5 * time.Millisecond,
			MaxRetryBackoff:       20 * time.Millisecond,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedrive:           &autoRedrive,
			AutoRedriveInterval:   -1,
			HTTPClient:            testHTTPClient(),
		}).(*observabilityForwarder)

		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		resp, _ := forwarder.drainDLQForAutoRedrive(0, nil)
		require.True(t, resp.Success)
		require.Equal(t, 15, resp.Processed, "drainDLQForAutoRedrive in-run follow-up pass must deliver rows added after Pass 1 empty page")
		c, err := base.GetDeadLetterQueueCount(ctx)
		require.NoError(t, err)
		require.Equal(t, int64(0), c)

		mu.Lock()
		defer mu.Unlock()
		for _, id := range expectedIDs {
			require.Equal(t, 1, delivered[id])
		}
	})

	t.Run("auto redrive post-run retrigger after final empty page with sweep off", func(t *testing.T) {
		var mu sync.Mutex
		delivered := make(map[string]int)

		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			var batch types.ObservabilityEventBatch
			require.NoError(t, json.Unmarshal(body, &batch))
			mu.Lock()
			for _, ev := range batch.Events {
				delivered[ev.EventID]++
			}
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		base := newMockObservabilityStore()
		base.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
		})
		expectedIDs := seedRows(t, base, "auto-post-initial", 10)
		for i := 0; i < 5; i++ {
			expectedIDs = append(expectedIDs, fmt.Sprintf("auto-post-late-%d", i))
		}

		store := &emptyPageInjectStore{
			mockObservabilityStore: base,
			injectOnEmptyCall:      2, // 2nd empty page exits drainDLQForAutoRedrive; ONLY post-run retrigger can catch these
			onInject: func() {
				seedRows(t, base, "auto-post-late", 5)
			},
		}

		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			BatchSize:             5,
			MaxAttempts:           1,
			RetryBackoff:          5 * time.Millisecond,
			MaxRetryBackoff:       20 * time.Millisecond,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedriveInterval:   -1, // periodic sweep turned off
			HTTPClient:            testHTTPClient(),
		})

		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		require.Eventually(t, func() bool {
			c, err := base.GetDeadLetterQueueCount(ctx)
			mu.Lock()
			n := len(delivered)
			mu.Unlock()
			return err == nil && c == 0 && n == 15
		}, 3*time.Second, 20*time.Millisecond, "post-run retrigger must deliver rows added after final empty page with sweep off")

		mu.Lock()
		defer mu.Unlock()
		for _, id := range expectedIDs {
			require.Equal(t, 1, delivered[id])
		}
	})

	t.Run("manual redrive post-run retrigger after final empty page with sweep off", func(t *testing.T) {
		var mu sync.Mutex
		delivered := make(map[string]int)

		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			var batch types.ObservabilityEventBatch
			require.NoError(t, json.Unmarshal(body, &batch))
			mu.Lock()
			for _, ev := range batch.Events {
				delivered[ev.EventID]++
			}
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		base := newMockObservabilityStore()
		base.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     server.URL,
			Enabled: true,
		})

		store := &emptyPageInjectStore{
			mockObservabilityStore: base,
			injectOnEmptyCall:      2, // 2nd empty page exits runManualRedrive; ONLY Redrive's post-run retrigger catches these
			onInject: func() {
				seedRows(t, base, "manual-post-late", 5)
			},
		}

		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			BatchSize:             5,
			MaxAttempts:           1,
			RetryBackoff:          5 * time.Millisecond,
			MaxRetryBackoff:       20 * time.Millisecond,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedriveInterval:   -1, // periodic sweep turned off
			HTTPClient:            testHTTPClient(),
		})

		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		// Seed rows after Start (healthy, sweep off) and invoke manual Redrive.
		expectedIDs := seedRows(t, base, "manual-post-initial", 10)
		for i := 0; i < 5; i++ {
			expectedIDs = append(expectedIDs, fmt.Sprintf("manual-post-late-%d", i))
		}

		resp := forwarder.Redrive(ctx)
		require.True(t, resp.Success)
		require.Equal(t, 10, resp.Processed)

		require.Eventually(t, func() bool {
			c, err := base.GetDeadLetterQueueCount(ctx)
			mu.Lock()
			n := len(delivered)
			mu.Unlock()
			return err == nil && c == 0 && n == 15
		}, 3*time.Second, 20*time.Millisecond, "manual Redrive post-run retrigger must deliver rows added after final empty page with sweep off")

		mu.Lock()
		defer mu.Unlock()
		for _, id := range expectedIDs {
			require.Equal(t, 1, delivered[id])
		}
	})
}

func TestObservabilityForwarder_ProbeLoopWaitWhileDisabledGuard(t *testing.T) {
	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     "http://127.0.0.1:1/unused",
		Enabled: false,
	})

	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             1,
		MaxAttempts:           1,
		RetryBackoff:          20 * time.Millisecond,
		MaxRetryBackoff:       40 * time.Millisecond,
		WorkerCount:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedriveInterval:   -1,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	// Force a failing + past-due probe state while the webhook is disabled
	// (without calling ReloadConfig). probeLoop's !webhookEnabled wait guard
	// must block without calling probeWithDLQ even once; removing that guard
	// causes ~15 probeWithDLQ calls over 300ms even with the defer guard intact.
	forwarder.failMu.Lock()
	forwarder.failing.Store(true)
	forwarder.failProbeBackoff = 20 * time.Millisecond
	forwarder.failNextProbe = time.Now().Add(-time.Second)
	forwarder.failMu.Unlock()
	signalNonBlocking(forwarder.failWakeCh)

	time.Sleep(300 * time.Millisecond)
	require.Equal(t, int64(0), forwarder.probeAttempts.Load(), "probeLoop must wait without invoking probeWithDLQ when webhook is disabled while failing")
}

func TestObservabilityForwarder_ProbeWithDLQDeferGuard(t *testing.T) {
	t.Run("disabled while failing defers next probe on early return", func(t *testing.T) {
		store := newMockObservabilityStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     "http://127.0.0.1:1/unused",
			Enabled: false,
		})

		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			BatchSize:             1,
			MaxAttempts:           1,
			RetryBackoff:          50 * time.Millisecond,
			MaxRetryBackoff:       100 * time.Millisecond,
			WorkerCount:           1,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedriveInterval:   -1,
			HTTPClient:            testHTTPClient(),
		}).(*observabilityForwarder)

		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		past := time.Now().Add(-time.Second)
		forwarder.failMu.Lock()
		forwarder.failing.Store(true)
		forwarder.failProbeBackoff = 50 * time.Millisecond
		forwarder.failNextProbe = past
		forwarder.failMu.Unlock()

		before := time.Now()
		forwarder.probeWithDLQ()

		forwarder.failMu.Lock()
		next := forwarder.failNextProbe
		forwarder.failMu.Unlock()
		require.True(t, next.After(before), "probeWithDLQ defer guard must push failNextProbe into the future on early return while failing")
	})

	t.Run("early return in probeLoop does not spin over 300ms", func(t *testing.T) {
		store := newMockObservabilityStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     "http://127.0.0.1:1/unused",
			Enabled: true,
		})

		// Enabled webhook + empty DLQ + failing state: probeLoop passes the
		// wait-while-disabled check and enters probeWithDLQ, which returns early
		// on len(entries) == 0. Only the defer guard prevents a tight busy-spin.
		forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
			BatchSize:             1,
			MaxAttempts:           1,
			RetryBackoff:          50 * time.Millisecond,
			MaxRetryBackoff:       100 * time.Millisecond,
			WorkerCount:           1,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			AutoRedriveInterval:   -1,
			HTTPClient:            testHTTPClient(),
		}).(*observabilityForwarder)

		ctx := context.Background()
		require.NoError(t, forwarder.Start(ctx))
		defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

		forwarder.failMu.Lock()
		forwarder.failing.Store(true)
		forwarder.failProbeBackoff = 50 * time.Millisecond
		forwarder.failNextProbe = time.Now().Add(-time.Second)
		forwarder.failMu.Unlock()
		signalNonBlocking(forwarder.failWakeCh)

		attemptsBefore := forwarder.probeAttempts.Load()
		time.Sleep(300 * time.Millisecond)
		delta := forwarder.probeAttempts.Load() - attemptsBefore
		require.GreaterOrEqual(t, delta, int64(1), "probeLoop should have executed at least once")
		require.LessOrEqual(t, delta, int64(12), "probeWithDLQ defer guard must throttle early-return probes instead of spinning")
	})
}

func TestObservabilityForwarder_LivePathSplitDeliversGoodEventsWithoutDLQ(t *testing.T) {
	poisonID := "live-poison-" + uuid.New().String()

	var mu sync.Mutex
	delivered := make(map[string]int)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var batch types.ObservabilityEventBatch
		require.NoError(t, json.Unmarshal(body, &batch))

		for _, ev := range batch.Events {
			if ev.EventID == poisonID {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
		}
		mu.Lock()
		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})

	// Turn auto-redrive and periodic sweep completely OFF so neither probeWithDLQ
	// nor auto-redrive can rescue events that erroneously landed in the DLQ.
	autoRedrive := false
	forwarder := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             10,
		BatchTimeout:          50 * time.Millisecond,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		WorkerCount:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedrive:           &autoRedrive,
		AutoRedriveInterval:   -1,
		HTTPClient:            testHTTPClient(),
	}).(*observabilityForwarder)

	ctx := context.Background()
	require.NoError(t, forwarder.Start(ctx))
	defer func() { require.NoError(t, forwarder.Stop(ctx)) }()

	// Enqueue one full 10-event live batch containing 9 good events and 1 poison event.
	goodIDs := make([]string, 0, 9)
	for i := 0; i < 10; i++ {
		id := uuid.New().String()
		if i == 4 {
			id = poisonID
		} else {
			goodIDs = append(goodIDs, id)
		}
		forwarder.enqueueEvent(types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		})
	}

	require.Eventually(t, func() bool {
		st := forwarder.GetStatus()
		mu.Lock()
		n := len(delivered)
		mu.Unlock()
		return n == 9 && st.DeadLetterCount == 1
	}, 3*time.Second, 15*time.Millisecond, "live-path split must deliver the 9 good events directly without waiting on probe/redrive")

	st := forwarder.GetStatus()
	require.False(t, forwarder.failing.Load(), "400 rejection in live batch must not trigger failing state")
	require.Equal(t, int64(1), st.DeadLettered, "only the 1 poison event should ever be written to the DLQ")
	require.Equal(t, int64(1), st.DeadLetterCount)
	require.Equal(t, int64(0), st.EventsDropped)

	entries, err := store.GetDeadLetterQueue(ctx, 10, 0)
	require.NoError(t, err)
	require.Len(t, entries, 1)
	require.Equal(t, poisonID, entries[0].EventID)
	require.Contains(t, entries[0].ErrorMessage, "400")

	mu.Lock()
	defer mu.Unlock()
	for _, id := range goodIDs {
		require.Equal(t, 1, delivered[id], "good event %s must be delivered once on the live send", id)
	}
	require.Zero(t, delivered[poisonID])
}
