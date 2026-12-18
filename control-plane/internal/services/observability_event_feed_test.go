package services

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"
)

func waitForEvent(t *testing.T, getEvents func() []types.ObservabilityEvent, match func(types.ObservabilityEvent) bool) types.ObservabilityEvent {
	t.Helper()
	var found types.ObservabilityEvent
	require.Eventually(t, func() bool {
		for _, ev := range getEvents() {
			if match(ev) {
				found = ev
				return true
			}
		}
		return false
	}, 3*time.Second, 20*time.Millisecond)
	return found
}

// Every delivered event has an event_id (UUID);
// a retried event keeps the same event_id across attempts.
func TestObservabilityForwarder_EventIDStableAcrossRetries(t *testing.T) {
	var mu sync.Mutex
	var attempts [][]types.ObservabilityEvent
	var count atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var batch types.ObservabilityEventBatch
		if err := json.Unmarshal(body, &batch); err == nil {
			mu.Lock()
			attempts = append(attempts, batch.Events)
			mu.Unlock()
		}
		if count.Add(1) < 3 {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     srv.URL,
		Enabled: true,
	})

	fwd := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             1,
		BatchTimeout:          30 * time.Millisecond,
		HTTPTimeout:           2 * time.Second,
		MaxAttempts:           3,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       30 * time.Millisecond,
		WorkerCount:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		HTTPClient:            testHTTPClient(),
	})

	ctx := context.Background()
	require.NoError(t, fwd.Start(ctx))
	defer func() { _ = fwd.Stop(context.Background()) }()

	events.PublishExecutionStarted("exec-retry-id", "wf-retry-id", "node-retry", map[string]any{"marker": "retry"})

	require.Eventually(t, func() bool {
		return count.Load() >= 3
	}, 3*time.Second, 20*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	require.GreaterOrEqual(t, len(attempts), 3)

	var firstID string
	for i, batchEvents := range attempts[:3] {
		require.Len(t, batchEvents, 1)
		id := batchEvents[0].EventID
		_, err := uuid.Parse(id)
		require.NoError(t, err, "attempt %d event_id must be a valid UUID", i)
		if firstID == "" {
			firstID = id
		} else {
			require.Equal(t, firstID, id, "retried delivery must keep the exact same event_id")
		}
	}
}

// A redriven event from the real SQLite DLQ keeps the exact same event_id.
func TestObservabilityForwarder_EventIDStableAcrossDLQRedrive(t *testing.T) {
	ctx := context.Background()
	tempDir := t.TempDir()
	realStorage := storage.NewLocalStorage(storage.LocalStorageConfig{})
	err := realStorage.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tempDir, "dlq.db"),
			KVStorePath:  filepath.Join(tempDir, "dlq.bolt"),
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	t.Cleanup(func() { _ = realStorage.Close(ctx) })

	var allowDelivery atomic.Bool
	var mu sync.Mutex
	var failedIDs []string
	var redrivenIDs []string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var batch types.ObservabilityEventBatch
		if err := json.Unmarshal(body, &batch); err == nil {
			mu.Lock()
			for _, ev := range batch.Events {
				if allowDelivery.Load() {
					redrivenIDs = append(redrivenIDs, ev.EventID)
				} else {
					failedIDs = append(failedIDs, ev.EventID)
				}
			}
			mu.Unlock()
		}
		if !allowDelivery.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	require.NoError(t, realStorage.SetObservabilityWebhook(ctx, &types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     srv.URL,
		Enabled: true,
	}))

	autoRedrive := false
	fwd := NewObservabilityForwarder(realStorage, ObservabilityForwarderConfig{
		BatchSize:             1,
		BatchTimeout:          20 * time.Millisecond,
		HTTPTimeout:           2 * time.Second,
		MaxAttempts:           2,
		RetryBackoff:          10 * time.Millisecond,
		MaxRetryBackoff:       20 * time.Millisecond,
		WorkerCount:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		AutoRedrive:           &autoRedrive,
		HTTPClient:            testHTTPClient(),
	})
	require.NoError(t, fwd.Start(ctx))
	defer func() { _ = fwd.Stop(context.Background()) }()

	events.PublishAccessDecision(events.AccessEvent{
		Decision:     "deny",
		TargetNodeID: "node-dlq",
		Reason:       "test_dlq_redrive",
	})

	require.Eventually(t, func() bool {
		c, err := realStorage.GetDeadLetterQueueCount(ctx)
		return err == nil && c >= 1
	}, 3*time.Second, 20*time.Millisecond)

	entries, err := realStorage.GetDeadLetterQueue(ctx, 10, 0)
	require.NoError(t, err)
	require.Len(t, entries, 1)
	_, err = uuid.Parse(entries[0].EventID)
	require.NoError(t, err)

	mu.Lock()
	require.NotEmpty(t, failedIDs)
	initialID := failedIDs[0]
	mu.Unlock()
	require.Equal(t, initialID, entries[0].EventID)

	allowDelivery.Store(true)
	resp := fwd.Redrive(ctx)
	require.True(t, resp.Success)
	require.Equal(t, 1, resp.Processed)

	mu.Lock()
	defer mu.Unlock()
	require.Len(t, redrivenIDs, 1)
	require.Equal(t, initialID, redrivenIDs[0], "redriven event must keep original event_id")
}

// New access, identity (tag approve/reject/revoke + did_registered),
// credential (execution_credential_issued + workflow_credential_issued), and enriched execution events
// are forwarded with unique UUID event_ids and exact contract fields.
func TestObservabilityForwarder_ForwardsAccessIdentityCredentialEvents(t *testing.T) {
	var mu sync.Mutex
	var received []types.ObservabilityEvent

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var batch types.ObservabilityEventBatch
		if err := json.Unmarshal(body, &batch); err == nil {
			mu.Lock()
			received = append(received, batch.Events...)
			mu.Unlock()
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	getReceived := func() []types.ObservabilityEvent {
		mu.Lock()
		defer mu.Unlock()
		out := make([]types.ObservabilityEvent, len(received))
		copy(out, received)
		return out
	}

	store := newMockObservabilityStore()
	fwd := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             1,
		BatchTimeout:          20 * time.Millisecond,
		HTTPTimeout:           2 * time.Second,
		WorkerCount:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		StaticConfig: &types.ObservabilityWebhookConfig{
			ID:      "global",
			URL:     srv.URL,
			Enabled: true,
		},
		HTTPClient: testHTTPClient(),
	})

	ctx := context.Background()
	require.NoError(t, fwd.Start(ctx))
	defer func() { _ = fwd.Stop(context.Background()) }()

	// Access decision event with failed_constraint
	events.PublishAccessDecision(events.AccessEvent{
		Decision:     "deny",
		PolicyID:     7,
		PolicyName:   "cap-limit",
		Reason:       "Constraint violation: limit <= 100 (actual: 250)",
		CallerNodeID: "caller-1",
		CallerDID:    "did:web:localhost%3A8080:agents:caller-1",
		TargetNodeID: "target-1",
		TargetDID:    "did:web:localhost%3A8080:agents:target-1",
		Function:     "query_rows",
		FailedConstraint: &types.FailedConstraint{
			Param:    "limit",
			Operator: "<=",
			Expected: 100,
			Actual:   250,
		},
		ExecutionID: "exec-acc-1",
		WorkflowID:  "wf-acc-1",
	})

	accessEv := waitForEvent(t, getReceived, func(ev types.ObservabilityEvent) bool {
		return ev.EventSource == "access" && ev.EventType == "access_decision"
	})
	_, err := uuid.Parse(accessEv.EventID)
	require.NoError(t, err)
	accessData := accessEv.Data.(map[string]any)
	require.Equal(t, "deny", accessData["decision"])
	require.Equal(t, float64(7), accessData["policy_id"])
	require.Equal(t, "cap-limit", accessData["policy_name"])
	require.Equal(t, "caller-1", accessData["caller_node_id"])
	require.Equal(t, "target-1", accessData["target_node_id"])
	require.Equal(t, "query_rows", accessData["function"])
	fc := accessData["failed_constraint"].(map[string]any)
	require.Equal(t, "limit", fc["param"])
	require.Equal(t, "<=", fc["operator"])
	require.Equal(t, float64(100), fc["expected"])
	require.Equal(t, float64(250), fc["actual"])

	// Tag approval, rejection, and revocation produce identity events with actor
	tagStore := newMockTagApprovalStorage()
	tagSvc := NewTagApprovalService(testApprovalConfig(), tagStore)

	tagStore.agents["node-approve"] = &types.AgentNode{
		ID:              "node-approve",
		ProposedTags:    []string{"financial", "payments"},
		LifecycleStatus: types.AgentStatusPendingApproval,
	}
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "node-approve", []string{"financial", "payments"}, "admin-alice"))

	approvedEv := waitForEvent(t, getReceived, func(ev types.ObservabilityEvent) bool {
		if ev.EventSource != "identity" || ev.EventType != "agent_tags_approved" {
			return false
		}
		d, _ := ev.Data.(map[string]any)
		return d["node_id"] == "node-approve"
	})
	approvedData := approvedEv.Data.(map[string]any)
	require.Equal(t, "admin-alice", approvedData["actor"])
	require.ElementsMatch(t, []any{"financial", "payments"}, approvedData["tags"])

	// Revoke those tags
	require.NoError(t, tagSvc.RevokeAgentTags(ctx, "node-approve", "admin-bob", "audit"))
	revokedEv := waitForEvent(t, getReceived, func(ev types.ObservabilityEvent) bool {
		if ev.EventSource != "identity" || ev.EventType != "agent_tags_revoked" {
			return false
		}
		d, _ := ev.Data.(map[string]any)
		return d["node_id"] == "node-approve"
	})
	revokedData := revokedEv.Data.(map[string]any)
	require.Equal(t, "admin-bob", revokedData["actor"])
	require.ElementsMatch(t, []any{"financial", "payments"}, revokedData["tags"])

	// Reject tags on another pending node
	tagStore.agents["node-reject"] = &types.AgentNode{
		ID:              "node-reject",
		ProposedTags:    []string{"sensitive"},
		LifecycleStatus: types.AgentStatusPendingApproval,
	}
	require.NoError(t, tagSvc.RejectAgentTags(ctx, "node-reject", "admin-carol", "unverified"))
	rejectedEv := waitForEvent(t, getReceived, func(ev types.ObservabilityEvent) bool {
		if ev.EventSource != "identity" || ev.EventType != "agent_tags_rejected" {
			return false
		}
		d, _ := ev.Data.(map[string]any)
		return d["node_id"] == "node-reject"
	})
	rejectedData := rejectedEv.Data.(map[string]any)
	require.Equal(t, "admin-carol", rejectedData["actor"])
	require.ElementsMatch(t, []any{"sensitive"}, rejectedData["tags"])

	// did_registered, execution_credential_issued and workflow_credential_issued events
	didCfg := &config.DIDConfig{
		Enabled: true,
		Method:  "did:key",
		VCRequirements: config.VCRequirements{
			RequireVCForExecution: true,
			PersistExecutionVC:    true,
		},
		Keystore: config.KeystoreConfig{
			Type: "local",
			Path: t.TempDir(),
		},
	}
	ks, err := NewKeystoreService(&didCfg.Keystore)
	require.NoError(t, err)
	tempDir := t.TempDir()
	vcLocalStore := storage.NewLocalStorage(storage.LocalStorageConfig{})
	err = vcLocalStore.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tempDir, "vc.db"),
			KVStorePath:  filepath.Join(tempDir, "vc.bolt"),
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)
	t.Cleanup(func() { _ = vcLocalStore.Close(ctx) })

	didRegistry := NewDIDRegistryWithStorage(vcLocalStore)
	didSvc := NewDIDService(didCfg, ks, didRegistry)
	require.NoError(t, didSvc.Initialize("test-server-id"))

	regResp, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "node-did-1",
	})
	require.NoError(t, err)
	require.True(t, regResp.Success)
	agentDID := regResp.IdentityPackage.AgentDID.DID

	didEv := waitForEvent(t, getReceived, func(ev types.ObservabilityEvent) bool {
		if ev.EventSource != "identity" || ev.EventType != "did_registered" {
			return false
		}
		d, _ := ev.Data.(map[string]any)
		return d["node_id"] == "node-did-1" && d["did"] == agentDID
	})
	_, err = uuid.Parse(didEv.EventID)
	require.NoError(t, err)
	didEvData := didEv.Data.(map[string]any)
	require.Equal(t, "key", didEvData["method"])

	// DIDWebService emits did_registered with method="web"
	didWebSvc := NewDIDWebService("localhost:8080", didSvc, vcLocalStore)
	didWebDoc, _, err := didWebSvc.GetOrCreateDIDDocument(ctx, "node-did-1")
	require.NoError(t, err)
	require.NotNil(t, didWebDoc)

	didWebEv := waitForEvent(t, getReceived, func(ev types.ObservabilityEvent) bool {
		if ev.EventSource != "identity" || ev.EventType != "did_registered" {
			return false
		}
		d, _ := ev.Data.(map[string]any)
		return d["node_id"] == "node-did-1" && d["did"] == didWebDoc.ID
	})
	didWebEvData := didWebEv.Data.(map[string]any)
	require.Equal(t, "web", didWebEvData["method"])

	vcSvc := NewVCService(didCfg, didSvc, vcLocalStore)
	require.NoError(t, vcSvc.Initialize())

	sessVC1 := "sess-vc-1"
	nowVC1 := time.Now().UTC()
	require.NoError(t, vcLocalStore.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-vc-1",
		RunID:         "wf-vc-1",
		SessionID:     &sessVC1,
		AgentNodeID:   "node-did-1",
		ReasonerID:    "r1",
		NodeID:        "node-did-1",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"in":1}`),
		ResultPayload: json.RawMessage(`{"out":2}`),
		StartedAt:     nowVC1,
		CompletedAt:   &nowVC1,
	}))

	execVC, err := vcSvc.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  "exec-vc-1",
		WorkflowID:   "wf-vc-1",
		SessionID:    "sess-vc-1",
		CallerDID:    agentDID,
		TargetDID:    agentDID,
		AgentNodeDID: agentDID,
		Timestamp:    nowVC1,
	}, []byte(`{"in":1}`), []byte(`{"out":2}`), string(types.ExecutionStatusSucceeded), nil, 42)
	require.NoError(t, err)
	require.NotNil(t, execVC)

	credEv := waitForEvent(t, getReceived, func(ev types.ObservabilityEvent) bool {
		if ev.EventSource != "credential" || ev.EventType != "execution_credential_issued" {
			return false
		}
		d, _ := ev.Data.(map[string]any)
		return d["vc_id"] == execVC.VCID
	})
	cpDID, err := didSvc.GetControlPlaneIssuerDID()
	require.NoError(t, err)
	credData := credEv.Data.(map[string]any)
	require.Equal(t, execVC.VCID, credData["vc_id"])
	require.Equal(t, "exec-vc-1", credData["execution_id"])
	require.Equal(t, "wf-vc-1", credData["workflow_id"])
	require.Equal(t, cpDID, credData["issuer_did"])
	require.Equal(t, agentDID, credData["subject_did"])
	require.NotEmpty(t, credData["issued_at"])

	wfVC, err := vcSvc.CreateWorkflowVC("wf-vc-1", "sess-vc-1", []string{execVC.VCID})
	require.NoError(t, err)
	require.NotNil(t, wfVC)

	wfCredEv := waitForEvent(t, getReceived, func(ev types.ObservabilityEvent) bool {
		if ev.EventSource != "credential" || ev.EventType != "workflow_credential_issued" {
			return false
		}
		d, _ := ev.Data.(map[string]any)
		return d["vc_id"] == wfVC.WorkflowVCID
	})
	wfCredData := wfCredEv.Data.(map[string]any)
	require.Equal(t, wfVC.WorkflowVCID, wfCredData["vc_id"])
	require.Equal(t, "wf-vc-1", wfCredData["workflow_id"])
	require.NotEmpty(t, wfCredData["issued_at"])

	// Verify all delivered events have unique UUID event_ids
	all := getReceived()
	seenIDs := make(map[string]struct{}, len(all))
	for _, ev := range all {
		_, parseErr := uuid.Parse(ev.EventID)
		require.NoError(t, parseErr)
		_, dup := seenIDs[ev.EventID]
		require.False(t, dup, "event_id %s must be unique across distinct events", ev.EventID)
		seenIDs[ev.EventID] = struct{}{}
	}
}

// API-managed configs refresh on other replicas:
// the forwarder re-reads its stored config at least every 30 seconds.
func TestObservabilityForwarder_PeriodicConfigRefresh(t *testing.T) {
	// Default refresh interval must be <= 30s
	normalized := normalizeObservabilityConfig(ObservabilityForwarderConfig{})
	require.Greater(t, normalized.ConfigRefreshInterval, time.Duration(0))
	require.LessOrEqual(t, normalized.ConfigRefreshInterval, 30*time.Second)

	var delivered atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		delivered.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	// Start with NO webhook config in store
	store := newMockObservabilityStore()
	fwd := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		BatchSize:             1,
		BatchTimeout:          20 * time.Millisecond,
		HTTPTimeout:           2 * time.Second,
		WorkerCount:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: 40 * time.Millisecond,
		HTTPClient:            testHTTPClient(),
	})

	ctx := context.Background()
	require.NoError(t, fwd.Start(ctx))
	defer func() { _ = fwd.Stop(context.Background()) }()

	require.False(t, fwd.GetStatus().Enabled)

	// Simulate another replica updating shared storage (without calling ReloadConfig here)
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     srv.URL,
		Enabled: true,
	})

	require.Eventually(t, func() bool {
		return fwd.GetStatus().Enabled && fwd.GetStatus().WebhookURL == srv.URL
	}, 2*time.Second, 20*time.Millisecond)

	events.PublishExecutionStarted("exec-refresh-1", "wf-refresh-1", "node-refresh", nil)
	require.Eventually(t, func() bool {
		return delivered.Load() >= 1
	}, 2*time.Second, 20*time.Millisecond)
}

type didSpyObservabilityStore struct {
	*mockObservabilityStore
	webDIDs    map[string]string
	didLookups atomic.Int64
}

func (s *didSpyObservabilityStore) GetDIDDocumentByAgentID(_ context.Context, agentID string) (*types.DIDDocumentRecord, error) {
	s.didLookups.Add(1)
	if did, ok := s.webDIDs[agentID]; ok {
		return &types.DIDDocumentRecord{AgentID: agentID, DID: did}, nil
	}
	return nil, nil
}

// With the webhook disabled, execution events trigger zero storage DID lookups.
// When enabled, the forwarder resolves missing target_did using did:web (matching access_decision)
// via a bounded TTL cache.
func TestObservabilityForwarder_DIDLookupOnlyWhenEnabledAndSameMethod(t *testing.T) {
	t.Run("webhook disabled triggers zero storage DID lookups", func(t *testing.T) {
		spy := &didSpyObservabilityStore{
			mockObservabilityStore: newMockObservabilityStore(),
			webDIDs:                map[string]string{"node-disabled": "did:web:localhost%3A8080:agents:node-disabled"},
		}
		fwd := NewObservabilityForwarder(spy, ObservabilityForwarderConfig{
			BatchSize:             1,
			BatchTimeout:          20 * time.Millisecond,
			WorkerCount:           1,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			HTTPClient:            testHTTPClient(),
		})
		require.NoError(t, fwd.Start(context.Background()))
		defer func() { _ = fwd.Stop(context.Background()) }()

		for i := 0; i < 5; i++ {
			events.PublishExecutionStarted("exec-dis", "wf-dis", "node-disabled", nil)
		}
		time.Sleep(80 * time.Millisecond)
		require.Equal(t, int64(0), spy.didLookups.Load())
	})

	t.Run("webhook enabled resolves did:web and caches per node", func(t *testing.T) {
		var mu sync.Mutex
		var delivered []types.ObservabilityEvent
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			var batch types.ObservabilityEventBatch
			if err := json.Unmarshal(body, &batch); err == nil {
				mu.Lock()
				delivered = append(delivered, batch.Events...)
				mu.Unlock()
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()

		spy := &didSpyObservabilityStore{
			mockObservabilityStore: newMockObservabilityStore(),
			webDIDs:                map[string]string{"node-enabled": "did:web:localhost%3A8080:agents:node-enabled"},
		}
		fwd := NewObservabilityForwarder(spy, ObservabilityForwarderConfig{
			BatchSize:             1,
			BatchTimeout:          20 * time.Millisecond,
			WorkerCount:           1,
			SnapshotInterval:      -1,
			ConfigRefreshInterval: -1,
			DropWarningInterval:   -1,
			StaticConfig: &types.ObservabilityWebhookConfig{
				ID:      "global",
				URL:     srv.URL,
				Enabled: true,
			},
			HTTPClient: testHTTPClient(),
		})
		require.NoError(t, fwd.Start(context.Background()))
		defer func() { _ = fwd.Stop(context.Background()) }()

		for i := 0; i < 3; i++ {
			events.PublishExecutionStarted("exec-en", "wf-en", "node-enabled", nil)
		}

		require.Eventually(t, func() bool {
			mu.Lock()
			defer mu.Unlock()
			return len(delivered) >= 3
		}, 3*time.Second, 20*time.Millisecond)

		mu.Lock()
		for _, ev := range delivered[:3] {
			data := ev.Data.(map[string]any)
			require.Equal(t, "did:web:localhost%3A8080:agents:node-enabled", data["target_did"])
		}
		mu.Unlock()

		// TTL cache ensures storage was queried only once for all 3 events
		require.Equal(t, int64(1), spy.didLookups.Load())
	})
}

// agentDIDCache uses bounded oldest-entry eviction and TTL (never clears all).
func TestAgentDIDCache_BoundedOldestAndTTLEviction(t *testing.T) {
	now := time.Date(2026, 12, 15, 12, 0, 0, 0, time.UTC)
	cache := newAgentDIDCache(2, 5*time.Minute)
	cache.now = func() time.Time { return now }

	cache.Set("a1", "did:web:x:agents:a1")
	cache.Set("a2", "did:web:x:agents:a2")
	cache.Set("a3", "did:web:x:agents:a3") // evicts only a1

	_, ok1 := cache.Get("a1")
	require.False(t, ok1)
	d2, ok2 := cache.Get("a2")
	require.True(t, ok2)
	require.Equal(t, "did:web:x:agents:a2", d2)
	d3, ok3 := cache.Get("a3")
	require.True(t, ok3)
	require.Equal(t, "did:web:x:agents:a3", d3)

	// Expire all entries past TTL
	now = now.Add(6 * time.Minute)
	_, ok2After := cache.Get("a2")
	require.False(t, ok2After)
	_, ok3After := cache.Get("a3")
	require.False(t, ok3After)
}

// Legacy DLQ rows with empty event_id derive a deterministic stable UUID from row ID across redrives.
func TestObservabilityForwarder_LegacyDLQRowStableEventID(t *testing.T) {
	var allow atomic.Bool
	var mu sync.Mutex
	var seenIDs []string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var batch types.ObservabilityEventBatch
		if err := json.Unmarshal(body, &batch); err == nil {
			mu.Lock()
			for _, ev := range batch.Events {
				seenIDs = append(seenIDs, ev.EventID)
			}
			mu.Unlock()
		}
		if !allow.Load() {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	store := newMockObservabilityStore()
	store.SetWebhookConfig(&types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     srv.URL,
		Enabled: true,
	})
	// Seed a legacy DLQ entry with empty EventID
	store.dlqEntries = append(store.dlqEntries, types.ObservabilityDeadLetterEntry{
		ID:             99,
		EventID:        "",
		EventType:      "execution_completed",
		EventSource:    "execution",
		EventTimestamp: time.Now().UTC(),
		Payload:        `{"execution_id":"exec-legacy"}`,
		ErrorMessage:   "old error",
		RetryCount:     3,
		CreatedAt:      time.Now().UTC(),
	})

	autoRedrive := false
	fwd := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		MaxAttempts:           1,
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   -1,
		AutoRedrive:           &autoRedrive,
		HTTPClient:            testHTTPClient(),
	})
	require.NoError(t, fwd.Start(context.Background()))
	defer func() { _ = fwd.Stop(context.Background()) }()

	// First redrive fails
	resp1 := fwd.Redrive(context.Background())
	require.False(t, resp1.Success)

	// Second redrive succeeds
	allow.Store(true)
	resp2 := fwd.Redrive(context.Background())
	require.True(t, resp2.Success)
	require.Equal(t, 1, resp2.Processed)

	mu.Lock()
	defer mu.Unlock()
	require.Len(t, seenIDs, 2)
	_, err := uuid.Parse(seenIDs[0])
	require.NoError(t, err)
	require.Equal(t, seenIDs[0], seenIDs[1], "legacy DLQ row must derive the exact same stable event_id across redrives")
	require.Equal(t, legacyDLQEventID(99), seenIDs[0])
}

// GetStatus reports BusEventsDropped reflecting dropped bus events.
func TestObservabilityForwarder_StatusReportsBusEventsDropped(t *testing.T) {
	store := newMockObservabilityStore()
	fwd := NewObservabilityForwarder(store, ObservabilityForwarderConfig{
		SnapshotInterval:      -1,
		ConfigRefreshInterval: -1,
		DropWarningInterval:   20 * time.Millisecond,
		HTTPClient:            testHTTPClient(),
	})
	require.NoError(t, fwd.Start(context.Background()))
	defer func() { _ = fwd.Stop(context.Background()) }()

	before := fwd.GetStatus().BusEventsDropped

	// Subscribe without draining so publishing > 100 events causes bus drops.
	sub := events.GlobalAccessEventBus.Subscribe(t.Name())
	defer events.GlobalAccessEventBus.Unsubscribe(t.Name())
	for i := 0; i < 110; i++ {
		events.PublishAccessDecision(events.AccessEvent{Decision: "allow"})
	}
	_ = sub

	after := fwd.GetStatus().BusEventsDropped
	require.GreaterOrEqual(t, after-before, int64(10))
	time.Sleep(40 * time.Millisecond) // allow periodic drop warning loop to tick cleanly
}
