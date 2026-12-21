package services

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"
)

func TestForwarderProbeRejectionSplitsBatch(t *testing.T) {
	poisonID := "gap-probe-poison-" + uuid.New().String()

	var mu sync.Mutex
	delivered := make(map[string]int)
	var rejectedBatches int

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var batch types.ObservabilityEventBatch
		if err := json.NewDecoder(r.Body).Decode(&batch); err != nil {
			t.Errorf("decode live probe: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		for _, ev := range batch.Events {
			if ev.EventID == poisonID {
				rejectedBatches++
				w.WriteHeader(http.StatusBadRequest)
				return
			}
		}

		for _, ev := range batch.Events {
			delivered[ev.EventID]++
		}

		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(server.Close)

	store := newCoverageStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     server.URL,
		Enabled: true,
	})
	autoRedrive := false
	cfg := coverageConfig(testHTTPClient())
	// Disable background recovery so only sendBatch can rescue the valid events.
	cfg.AutoRedrive = &autoRedrive
	f := coverageStart(t, store, cfg)
	ctx := context.Background()
	var events []types.ObservabilityEvent
	goodIDs := make([]string, 0, 9)
	for i := 0; i < 10; i++ {
		id := uuid.New().String()
		if i == 4 {
			id = poisonID
		} else {
			goodIDs = append(goodIDs, id)
		}
		events = append(events, types.ObservabilityEvent{
			EventID:     id,
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		})
	}

	// Send a complete batch synchronously so a worker cannot flush it before the probe is due.
	f.failMu.Lock()
	f.failing.Store(true)
	f.failNextProbe = time.Now()
	f.failMu.Unlock()
	f.sendBatch(events)
	mu.Lock()
	defer mu.Unlock()
	require.Positive(t, rejectedBatches)
	for _, id := range goodIDs {
		require.Equal(t, 1, delivered[id], "good event %s must be delivered exactly once", id)
	}
	require.Zero(t, delivered[poisonID])

	st := f.GetStatus()
	require.Equal(t, int64(1), st.DeadLetterCount)
	require.Equal(t, int64(1), st.DeadLettered, "only the rejected event may be written to the DLQ")
	require.Equal(t, int64(0), st.EventsDropped)
	require.False(t, f.failing.Load(), "a payload rejection on the probe path clears failing state")

	entries, err := store.GetDeadLetterQueue(ctx, 10, 0)
	require.NoError(t, err)
	require.Len(t, entries, 1)
	require.Equal(t, poisonID, entries[0].EventID)
	require.Contains(t, entries[0].ErrorMessage, "400")
	require.Equal(t, 1, entries[0].RetryCount, "the isolated rejected event is written with retryCount 1")
}

func TestForwarderReloadDuringRedriveProbesWhenRedriveFinishes(t *testing.T) {
	t.Run("failing receiver gets a probe on the new config", func(t *testing.T) {
		var oldHits, newHits atomic.Int64
		oldSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			oldHits.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		t.Cleanup(oldSrv.Close)
		newSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			newHits.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		t.Cleanup(newSrv.Close)

		store := newCoverageStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: oldSrv.URL, Enabled: true})

		cfg := coverageConfig(testHTTPClient())
		yes := true
		cfg.AutoRedrive = &yes
		cfg.AutoRedriveInterval = time.Hour // periodic sweep off for the test duration
		cfg.RetryBackoff = time.Hour        // probe-loop timer off; finishRedrive sets failNextProbe = now itself
		cfg.MaxRetryBackoff = time.Hour
		f := coverageStart(t, store, cfg)

		// Seed after startup to avoid the initial sweep.
		coverageSeedDLQ(t, store, 2, 0)

		f.failMu.Lock()
		f.failing.Store(true)
		f.failNextProbe = time.Now().Add(time.Hour)
		f.failMu.Unlock()

		run := &redriveExecution{done: make(chan struct{}), mode: redriveModeFull}
		f.redriveMu.Lock()
		f.activeRedrive = run
		f.redriveMu.Unlock()

		newCfg := &types.ObservabilityWebhookConfig{ID: "g", URL: newSrv.URL, Enabled: true, Headers: map[string]string{"X-Reloader": "during-redrive"}}
		store.SetWebhookConfig(newCfg)
		require.NoError(t, f.ReloadConfig(coverageDeadlines(t, 5*time.Second)))
		require.True(t, f.reloadProbePending.Load(), "reload during an in-flight redrive must park a pending probe")
		require.Zero(t, oldHits.Load(), "nothing may reach the old URL before the redrive finishes")
		require.Zero(t, newHits.Load(), "nothing may reach the new URL before the redrive finishes")

		// Let the first probe yield to the active redrive and park.
		require.Eventually(t, func() bool {
			f.failMu.Lock()
			next := f.failNextProbe
			f.failMu.Unlock()
			return f.probeAttempts.Load() >= 1 && next.After(time.Now().Add(30*time.Minute))
		}, 1*time.Second, 2*time.Millisecond, "probe loop must wake once, yield to the in-flight redrive, and park")
		require.Zero(t, newHits.Load(), "the bailed probe attempt must not send anything while the redrive is in flight")

		f.finishRedrive(run, types.ObservabilityRedriveResponse{Success: true})

		require.Eventually(t, func() bool { return newHits.Load() > 0 }, 1*time.Second, 2*time.Millisecond,
			"the probe parked by the reload must run as soon as the redrive finishes, not at the next probe timer")
		require.False(t, f.reloadProbePending.Load(), "the pending probe must be consumed by finishRedrive")
		require.Zero(t, oldHits.Load(), "the probe must use the reloaded config, not the old URL")
	})

	t.Run("healthy receiver redrives on the new config", func(t *testing.T) {
		var oldHits, newHits atomic.Int64
		oldSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			oldHits.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		t.Cleanup(oldSrv.Close)
		newSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			newHits.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		t.Cleanup(newSrv.Close)

		store := newCoverageStore()
		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: oldSrv.URL, Enabled: true})

		cfg := coverageConfig(testHTTPClient())
		yes := true
		cfg.AutoRedrive = &yes
		cfg.AutoRedriveInterval = time.Hour // periodic sweep off: only finishRedrive can start the redrive
		cfg.RetryBackoff = time.Hour
		cfg.MaxRetryBackoff = time.Hour
		f := coverageStart(t, store, cfg)

		// Seed after startup to avoid the initial sweep.
		coverageSeedDLQ(t, store, 2, 0)
		require.False(t, f.failing.Load())

		run := &redriveExecution{done: make(chan struct{}), mode: redriveModeFull}
		f.redriveMu.Lock()
		f.activeRedrive = run
		f.redriveMu.Unlock()

		store.SetWebhookConfig(&types.ObservabilityWebhookConfig{ID: "g", URL: newSrv.URL, Enabled: true})
		require.NoError(t, f.ReloadConfig(coverageDeadlines(t, 5*time.Second)))
		require.True(t, f.reloadProbePending.Load(), "reload during an in-flight redrive must park the follow-up redrive")
		require.Zero(t, newHits.Load(), "the follow-up redrive must not start while the redrive is in flight")

		f.finishRedrive(run, types.ObservabilityRedriveResponse{Success: true})

		require.Eventually(t, func() bool { return newHits.Load() > 0 && store.deleteCalls.Load() > 0 }, 1*time.Second, 2*time.Millisecond,
			"the redrive parked by the reload must run as soon as the redrive finishes, not at the next sweep")
		require.False(t, f.reloadProbePending.Load(), "the pending redrive must be consumed by finishRedrive")
		require.Zero(t, oldHits.Load(), "the redrive must use the reloaded config, not the old URL")
	})
}
