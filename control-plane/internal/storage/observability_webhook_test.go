package storage

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	sqlite3 "github.com/mattn/go-sqlite3"
	"github.com/stretchr/testify/require"
)

// setupObservabilityTestStorage creates a test storage instance for observability webhook tests.
func setupObservabilityTestStorage(t *testing.T) (*LocalStorage, context.Context) {
	t.Helper()

	ctx := context.Background()
	tempDir := t.TempDir()

	cfg := StorageConfig{
		Mode: "local",
		Local: LocalStorageConfig{
			DatabasePath: filepath.Join(tempDir, "agentfield.db"),
			KVStorePath:  filepath.Join(tempDir, "agentfield.bolt"),
		},
	}

	ls := NewLocalStorage(LocalStorageConfig{})
	if err := ls.Initialize(ctx, cfg); err != nil {
		if strings.Contains(err.Error(), "no such module: fts5") {
			t.Skip("sqlite3 compiled without FTS5; skipping test")
		}
		t.Fatalf("initialize local storage: %v", err)
	}
	t.Cleanup(func() {
		_ = ls.Close(ctx)
	})

	return ls, ctx
}

// Test webhook config CRUD operations
func TestObservabilityWebhook_SetAndGet(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Initially no config should exist
	config, err := ls.GetObservabilityWebhook(ctx)
	require.NoError(t, err)
	require.Nil(t, config)

	// Set webhook config
	secret := "test-secret-123"
	inputConfig := &types.ObservabilityWebhookConfig{
		ID:     "global",
		URL:    "https://example.com/webhook",
		Secret: &secret,
		Headers: map[string]string{
			"X-Custom-Header": "custom-value",
			"Authorization":   "Bearer token123",
		},
		Enabled: true,
	}

	err = ls.SetObservabilityWebhook(ctx, inputConfig)
	require.NoError(t, err)

	// Get webhook config
	retrieved, err := ls.GetObservabilityWebhook(ctx)
	require.NoError(t, err)
	require.NotNil(t, retrieved)

	require.Equal(t, "global", retrieved.ID)
	require.Equal(t, "https://example.com/webhook", retrieved.URL)
	require.NotNil(t, retrieved.Secret)
	require.Equal(t, "test-secret-123", *retrieved.Secret)
	require.Equal(t, true, retrieved.Enabled)
	require.Equal(t, "custom-value", retrieved.Headers["X-Custom-Header"])
	require.Equal(t, "Bearer token123", retrieved.Headers["Authorization"])
	require.False(t, retrieved.CreatedAt.IsZero())
	require.False(t, retrieved.UpdatedAt.IsZero())
}

func TestObservabilityWebhook_Update(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Create initial config
	secret1 := "initial-secret"
	initialConfig := &types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     "https://example.com/v1/webhook",
		Secret:  &secret1,
		Headers: map[string]string{"X-Version": "1"},
		Enabled: true,
	}

	err := ls.SetObservabilityWebhook(ctx, initialConfig)
	require.NoError(t, err)

	// Get initial config and record created_at
	initial, err := ls.GetObservabilityWebhook(ctx)
	require.NoError(t, err)
	require.NotNil(t, initial)
	initialCreatedAt := initial.CreatedAt

	// Wait a bit to ensure updated_at will be different
	time.Sleep(10 * time.Millisecond)

	// Update config
	secret2 := "updated-secret"
	updatedConfig := &types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     "https://example.com/v2/webhook",
		Secret:  &secret2,
		Headers: map[string]string{"X-Version": "2"},
		Enabled: false,
	}

	err = ls.SetObservabilityWebhook(ctx, updatedConfig)
	require.NoError(t, err)

	// Verify update
	retrieved, err := ls.GetObservabilityWebhook(ctx)
	require.NoError(t, err)
	require.NotNil(t, retrieved)

	require.Equal(t, "https://example.com/v2/webhook", retrieved.URL)
	require.Equal(t, "updated-secret", *retrieved.Secret)
	require.Equal(t, "2", retrieved.Headers["X-Version"])
	require.Equal(t, false, retrieved.Enabled)

	// Note: created_at may or may not be preserved depending on upsert implementation
	// Just verify updated_at is recent
	require.True(t, retrieved.UpdatedAt.After(initialCreatedAt) || retrieved.UpdatedAt.Equal(initialCreatedAt))
}

func TestObservabilityWebhook_Delete(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Set webhook config
	config := &types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     "https://example.com/webhook",
		Enabled: true,
	}

	err := ls.SetObservabilityWebhook(ctx, config)
	require.NoError(t, err)

	// Verify it exists
	retrieved, err := ls.GetObservabilityWebhook(ctx)
	require.NoError(t, err)
	require.NotNil(t, retrieved)

	// Delete config
	err = ls.DeleteObservabilityWebhook(ctx)
	require.NoError(t, err)

	// Verify it's gone
	retrieved, err = ls.GetObservabilityWebhook(ctx)
	require.NoError(t, err)
	require.Nil(t, retrieved)
}

func TestObservabilityWebhook_DeleteNonExistent(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Delete should not error even if nothing exists
	err := ls.DeleteObservabilityWebhook(ctx)
	require.NoError(t, err)
}

func TestObservabilityWebhook_NilConfig(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	err := ls.SetObservabilityWebhook(ctx, nil)
	require.Error(t, err)
	require.Contains(t, err.Error(), "nil")
}

func TestObservabilityWebhook_EmptyURL(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	config := &types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     "",
		Enabled: true,
	}

	err := ls.SetObservabilityWebhook(ctx, config)
	require.Error(t, err)
	require.Contains(t, err.Error(), "URL")
}

func TestObservabilityWebhook_NilSecret(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Config without secret
	config := &types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     "https://example.com/webhook",
		Secret:  nil,
		Enabled: true,
	}

	err := ls.SetObservabilityWebhook(ctx, config)
	require.NoError(t, err)

	retrieved, err := ls.GetObservabilityWebhook(ctx)
	require.NoError(t, err)
	require.NotNil(t, retrieved)
	require.Nil(t, retrieved.Secret)
}

func TestObservabilityWebhook_EmptyHeaders(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Config without headers
	config := &types.ObservabilityWebhookConfig{
		ID:      "global",
		URL:     "https://example.com/webhook",
		Headers: nil,
		Enabled: true,
	}

	err := ls.SetObservabilityWebhook(ctx, config)
	require.NoError(t, err)

	retrieved, err := ls.GetObservabilityWebhook(ctx)
	require.NoError(t, err)
	require.NotNil(t, retrieved)
	require.NotNil(t, retrieved.Headers)
	require.Empty(t, retrieved.Headers)
}

// Dead Letter Queue Tests

func TestDeadLetterQueue_AddAndGet(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Add event to DLQ
	event := &types.ObservabilityEvent{
		EventType:   "execution_failed",
		EventSource: "execution",
		Timestamp:   time.Now().UTC().Format(time.RFC3339),
		Data: map[string]interface{}{
			"execution_id": "exec-123",
			"error":        "connection refused",
		},
	}

	err := ls.AddToDeadLetterQueue(ctx, event, "webhook delivery failed: connection refused", 3)
	require.NoError(t, err)

	// Get DLQ entries
	entries, err := ls.GetDeadLetterQueue(ctx, 100, 0)
	require.NoError(t, err)
	require.Len(t, entries, 1)

	entry := entries[0]
	require.Equal(t, "execution_failed", entry.EventType)
	require.Equal(t, "execution", entry.EventSource)
	require.Contains(t, entry.ErrorMessage, "connection refused")
	require.Equal(t, 3, entry.RetryCount)
	require.False(t, entry.CreatedAt.IsZero())
	require.False(t, entry.EventTimestamp.IsZero())

	// Verify payload can be parsed
	require.NotEmpty(t, entry.Payload)
}

func TestDeadLetterQueue_Count(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Initially empty
	count, err := ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(0), count)

	// Add multiple entries
	for i := 0; i < 5; i++ {
		event := &types.ObservabilityEvent{
			EventType:   "test_event",
			EventSource: "test",
			Timestamp:   time.Now().UTC().Format(time.RFC3339),
			Data:        map[string]interface{}{"index": i},
		}
		err := ls.AddToDeadLetterQueue(ctx, event, "test error", 3)
		require.NoError(t, err)
	}

	// Verify count
	count, err = ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(5), count)
}

func TestDeadLetterQueue_Pagination(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Add 10 entries
	for i := 0; i < 10; i++ {
		event := &types.ObservabilityEvent{
			EventType:   "test_event",
			EventSource: "test",
			Timestamp:   time.Now().UTC().Format(time.RFC3339),
			Data:        map[string]interface{}{"index": i},
		}
		err := ls.AddToDeadLetterQueue(ctx, event, "test error", 3)
		require.NoError(t, err)
		time.Sleep(time.Millisecond) // Ensure ordering
	}

	// Get first page
	page1, err := ls.GetDeadLetterQueue(ctx, 3, 0)
	require.NoError(t, err)
	require.Len(t, page1, 3)

	// Get second page
	page2, err := ls.GetDeadLetterQueue(ctx, 3, 3)
	require.NoError(t, err)
	require.Len(t, page2, 3)

	// Verify no overlap
	for _, e1 := range page1 {
		for _, e2 := range page2 {
			require.NotEqual(t, e1.ID, e2.ID)
		}
	}

	// Get last page
	page4, err := ls.GetDeadLetterQueue(ctx, 3, 9)
	require.NoError(t, err)
	require.Len(t, page4, 1)

	// Get beyond end
	pageEmpty, err := ls.GetDeadLetterQueue(ctx, 3, 100)
	require.NoError(t, err)
	require.Len(t, pageEmpty, 0)
}

func TestDeadLetterQueue_DefaultPagination(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Add entries
	for i := 0; i < 5; i++ {
		event := &types.ObservabilityEvent{
			EventType:   "test_event",
			EventSource: "test",
			Timestamp:   time.Now().UTC().Format(time.RFC3339),
			Data:        map[string]interface{}{"index": i},
		}
		err := ls.AddToDeadLetterQueue(ctx, event, "test error", 3)
		require.NoError(t, err)
	}

	// Test with invalid limit (should use default)
	entries, err := ls.GetDeadLetterQueue(ctx, -1, 0)
	require.NoError(t, err)
	require.Len(t, entries, 5)

	// Test with invalid offset (should use 0)
	entries, err = ls.GetDeadLetterQueue(ctx, 100, -5)
	require.NoError(t, err)
	require.Len(t, entries, 5)
}

func TestDeadLetterQueue_DeleteByIDs(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Add entries
	for i := 0; i < 5; i++ {
		event := &types.ObservabilityEvent{
			EventType:   "test_event",
			EventSource: "test",
			Timestamp:   time.Now().UTC().Format(time.RFC3339),
			Data:        map[string]interface{}{"index": i},
		}
		err := ls.AddToDeadLetterQueue(ctx, event, "test error", 3)
		require.NoError(t, err)
	}

	// Get all entries
	entries, err := ls.GetDeadLetterQueue(ctx, 100, 0)
	require.NoError(t, err)
	require.Len(t, entries, 5)

	// Delete specific entries
	idsToDelete := []int64{entries[0].ID, entries[2].ID, entries[4].ID}
	err = ls.DeleteFromDeadLetterQueue(ctx, idsToDelete)
	require.NoError(t, err)

	// Verify count
	count, err := ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(2), count)

	// Verify remaining entries
	remaining, err := ls.GetDeadLetterQueue(ctx, 100, 0)
	require.NoError(t, err)
	require.Len(t, remaining, 2)

	// Verify deleted IDs are gone
	for _, entry := range remaining {
		for _, deletedID := range idsToDelete {
			require.NotEqual(t, deletedID, entry.ID)
		}
	}
}

func TestDeadLetterQueue_DeleteEmpty(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Delete with empty slice should not error
	err := ls.DeleteFromDeadLetterQueue(ctx, []int64{})
	require.NoError(t, err)

	// Delete with nil should not error
	err = ls.DeleteFromDeadLetterQueue(ctx, nil)
	require.NoError(t, err)
}

func TestDeadLetterQueue_DeleteNonExistent(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Delete non-existent IDs should not error
	err := ls.DeleteFromDeadLetterQueue(ctx, []int64{999, 1000, 1001})
	require.NoError(t, err)
}

func TestDeadLetterQueue_Clear(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Add entries
	for i := 0; i < 10; i++ {
		event := &types.ObservabilityEvent{
			EventType:   "test_event",
			EventSource: "test",
			Timestamp:   time.Now().UTC().Format(time.RFC3339),
			Data:        map[string]interface{}{"index": i},
		}
		err := ls.AddToDeadLetterQueue(ctx, event, "test error", 3)
		require.NoError(t, err)
	}

	// Verify entries exist
	count, err := ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(10), count)

	// Clear DLQ
	err = ls.ClearDeadLetterQueue(ctx)
	require.NoError(t, err)

	// Verify empty
	count, err = ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(0), count)

	entries, err := ls.GetDeadLetterQueue(ctx, 100, 0)
	require.NoError(t, err)
	require.Len(t, entries, 0)
}

func TestDeadLetterQueue_ClearEmpty(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Clear empty DLQ should not error
	err := ls.ClearDeadLetterQueue(ctx)
	require.NoError(t, err)
}

func TestDeadLetterQueue_NilEvent(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	err := ls.AddToDeadLetterQueue(ctx, nil, "test error", 3)
	require.Error(t, err)
	require.Contains(t, err.Error(), "nil")
}

func TestDeadLetterQueue_InvalidTimestamp(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Event with invalid timestamp should still work (falls back to now)
	event := &types.ObservabilityEvent{
		EventType:   "test_event",
		EventSource: "test",
		Timestamp:   "invalid-timestamp",
		Data:        map[string]interface{}{"key": "value"},
	}

	err := ls.AddToDeadLetterQueue(ctx, event, "test error", 3)
	require.NoError(t, err)

	entries, err := ls.GetDeadLetterQueue(ctx, 100, 0)
	require.NoError(t, err)
	require.Len(t, entries, 1)
	require.False(t, entries[0].EventTimestamp.IsZero())
}

func TestDeadLetterQueue_Ordering(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Add entries with delays
	for i := 0; i < 5; i++ {
		event := &types.ObservabilityEvent{
			EventType:   "test_event",
			EventSource: "test",
			Timestamp:   time.Now().UTC().Format(time.RFC3339),
			Data:        map[string]interface{}{"index": i},
		}
		err := ls.AddToDeadLetterQueue(ctx, event, "test error", 3)
		require.NoError(t, err)
		time.Sleep(5 * time.Millisecond)
	}

	// Get entries - should be ordered by created_at ASC (oldest first)
	entries, err := ls.GetDeadLetterQueue(ctx, 100, 0)
	require.NoError(t, err)
	require.Len(t, entries, 5)

	// Verify ordering
	for i := 1; i < len(entries); i++ {
		require.True(t,
			entries[i].CreatedAt.After(entries[i-1].CreatedAt) ||
				entries[i].CreatedAt.Equal(entries[i-1].CreatedAt),
			"entries should be ordered by created_at ASC")
	}
}

func TestDeadLetterQueue_LargePayload(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// Create event with large payload
	largeData := make(map[string]interface{})
	for i := 0; i < 100; i++ {
		largeData[string(rune('a'+i%26))+strings.Repeat("x", 100)] = strings.Repeat("value", 100)
	}

	event := &types.ObservabilityEvent{
		EventType:   "test_event",
		EventSource: "test",
		Timestamp:   time.Now().UTC().Format(time.RFC3339),
		Data:        largeData,
	}

	err := ls.AddToDeadLetterQueue(ctx, event, "test error", 3)
	require.NoError(t, err)

	entries, err := ls.GetDeadLetterQueue(ctx, 100, 0)
	require.NoError(t, err)
	require.Len(t, entries, 1)
	require.NotEmpty(t, entries[0].Payload)
}

func TestDeadLetterQueue_MultipleEventTypes(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	eventTypes := []string{"execution_created", "execution_completed", "node_online", "node_offline", "reasoner_updated"}
	eventSources := []string{"execution", "execution", "node", "node", "reasoner"}

	for i, eventType := range eventTypes {
		event := &types.ObservabilityEvent{
			EventType:   eventType,
			EventSource: eventSources[i],
			Timestamp:   time.Now().UTC().Format(time.RFC3339),
			Data:        map[string]interface{}{"type": eventType},
		}
		err := ls.AddToDeadLetterQueue(ctx, event, "webhook unavailable", 3)
		require.NoError(t, err)
	}

	// Verify all types stored
	entries, err := ls.GetDeadLetterQueue(ctx, 100, 0)
	require.NoError(t, err)
	require.Len(t, entries, 5)

	foundTypes := make(map[string]bool)
	for _, entry := range entries {
		foundTypes[entry.EventType] = true
	}

	for _, eventType := range eventTypes {
		require.True(t, foundTypes[eventType], "expected event type %s to be present", eventType)
	}
}

func TestDeadLetterQueue_AddBatchAndDeterministicOrder(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	const total = 25
	batch := make([]types.ObservabilityEvent, total)
	for i := 0; i < total; i++ {
		batch[i] = types.ObservabilityEvent{
			EventID:     fmt.Sprintf("ev-%03d", i),
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		}
	}

	require.NoError(t, ls.AddBatchToDeadLetterQueue(ctx, batch, "receiver down", 0))

	count, err := ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(total), count)

	// Paginate through all entries and verify strict insertion order even when
	// created_at timestamps are identical.
	var got []string
	for offset := 0; offset < total; offset += 7 {
		page, err := ls.GetDeadLetterQueue(ctx, 7, offset)
		require.NoError(t, err)
		for _, entry := range page {
			got = append(got, entry.EventID)
		}
	}
	require.Len(t, got, total)
	for i := 0; i < total; i++ {
		require.Equal(t, fmt.Sprintf("ev-%03d", i), got[i])
	}
}

func TestDeadLetterQueue_KindFiltering(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)
	db := ls.requireSQLDB()

	// Insert two inbound_dispatch rows that share the observability_dead_letter_queue table:
	// one with low retry_count (0) and one with high retry_count (25) so both eligible
	// and parked queries are forced to filter by kind = 'observability'.
	res, err := db.ExecContext(ctx, `
		INSERT INTO observability_dead_letter_queue
		(kind, event_id, event_type, event_source, event_timestamp, payload, error_message, retry_count, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"inbound_dispatch", "inbound-ev-1", "trigger_dispatch", "trigger",
		time.Now().UTC(), `{"trigger":"t1"}`, "dispatch error", 0, time.Now().UTC())
	require.NoError(t, err)
	inboundID, err := res.LastInsertId()
	require.NoError(t, err)

	res2, err := db.ExecContext(ctx, `
		INSERT INTO observability_dead_letter_queue
		(kind, event_id, event_type, event_source, event_timestamp, payload, error_message, retry_count, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"inbound_dispatch", "inbound-ev-high-retry", "trigger_dispatch", "trigger",
		time.Now().UTC(), `{"trigger":"t2"}`, "dispatch permanent error", 25, time.Now().UTC())
	require.NoError(t, err)
	inboundHighRetryID, err := res2.LastInsertId()
	require.NoError(t, err)

	// Insert 3 observability rows (2 eligible, 1 parked at retry_count=10).
	for i := 0; i < 2; i++ {
		require.NoError(t, ls.AddToDeadLetterQueue(ctx, &types.ObservabilityEvent{
			EventID:     fmt.Sprintf("obs-eligible-%d", i),
			EventType:   "execution_completed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		}, "outage", 1))
	}
	require.NoError(t, ls.AddToDeadLetterQueue(ctx, &types.ObservabilityEvent{
		EventID:     "obs-parked",
		EventType:   "execution_completed",
		EventSource: "execution",
		Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
		Data:        map[string]interface{}{"parked": true},
	}, "non-2xx response: 400", 10))

	// Counts and reads must only see kind = 'observability'.
	count, err := ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(3), count)

	eligibleCount, err := ls.GetDeadLetterQueueEligibleCount(ctx, 10)
	require.NoError(t, err)
	require.Equal(t, int64(2), eligibleCount)

	parkedCount, err := ls.GetDeadLetterQueueParkedCount(ctx, 10)
	require.NoError(t, err)
	require.Equal(t, int64(1), parkedCount)

	entries, err := ls.GetDeadLetterQueue(ctx, 100, 0)
	require.NoError(t, err)
	require.Len(t, entries, 3)
	for _, entry := range entries {
		require.NotEqual(t, "inbound-ev-1", entry.EventID)
		require.NotEqual(t, "inbound-ev-high-retry", entry.EventID)
	}

	eligible, err := ls.GetDeadLetterQueueEligible(ctx, 10, 100, 0)
	require.NoError(t, err)
	require.Len(t, eligible, 2)
	for _, entry := range eligible {
		require.NotEqual(t, "inbound-ev-1", entry.EventID)
		require.NotEqual(t, "inbound-ev-high-retry", entry.EventID)
		require.NotEqual(t, "obs-parked", entry.EventID)
	}

	// RecordDeadLetterFailure and DeleteFromDeadLetterQueue must not touch inbound_dispatch.
	require.NoError(t, ls.RecordDeadLetterFailure(ctx, inboundID, "should not overwrite"))
	require.NoError(t, ls.DeleteFromDeadLetterQueue(ctx, []int64{inboundID, inboundHighRetryID}))
	require.NoError(t, ls.ClearDeadLetterQueue(ctx))

	// Observability rows are cleared, while both inbound_dispatch rows remain untouched.
	count, err = ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(0), count)

	parkedCount, err = ls.GetDeadLetterQueueParkedCount(ctx, 10)
	require.NoError(t, err)
	require.Equal(t, int64(0), parkedCount)

	var inboundCount int64
	var inboundErrMsg string
	var inboundRetries int
	err = db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM observability_dead_letter_queue WHERE kind = 'inbound_dispatch'`).
		Scan(&inboundCount)
	require.NoError(t, err)
	require.Equal(t, int64(2), inboundCount)

	err = db.QueryRowContext(ctx,
		`SELECT error_message, retry_count FROM observability_dead_letter_queue WHERE id = ?`, inboundID).
		Scan(&inboundErrMsg, &inboundRetries)
	require.NoError(t, err)
	require.Equal(t, "dispatch error", inboundErrMsg)
	require.Equal(t, 0, inboundRetries)
}

// --- Error-branch coverage: every branch below must surface the failure to the
// caller as a wrapped error, and leave the queue unchanged. ---

// closedObservabilityStorage returns a storage whose SQL handle has been closed.
// Close keeps ls.db non-nil, so requireSQLDB still returns it and every query
// fails with "sql: database is closed" instead of panicking.
func closedObservabilityStorage(t *testing.T) (*LocalStorage, context.Context) {
	t.Helper()
	ls, ctx := setupObservabilityTestStorage(t)
	require.NoError(t, ls.Close(ctx))
	return ls, ctx
}

func deadLetterTestEvents(n int) []types.ObservabilityEvent {
	events := make([]types.ObservabilityEvent, n)
	for i := range events {
		events[i] = types.ObservabilityEvent{
			EventID:     fmt.Sprintf("ev-err-%02d", i),
			EventType:   "execution_failed",
			EventSource: "execution",
			Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
			Data:        map[string]interface{}{"seq": i},
		}
	}
	return events
}

func TestDeadLetterQueue_AddBatch_BeginTxFailsOnClosedDB(t *testing.T) {
	ls, ctx := closedObservabilityStorage(t)

	err := ls.AddBatchToDeadLetterQueue(ctx, deadLetterTestEvents(2), "down", 0)
	require.Error(t, err)
	require.Contains(t, err.Error(), "begin dead letter batch tx")
	// The wrapped driver error must be visible to the caller.
	var closeErr error
	closeErr = err
	require.Contains(t, closeErr.Error(), "database is closed")
}

func TestDeadLetterQueue_AddBatch_MarshalErrorRollsBackWholeBatch(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	// A channel cannot be JSON-marshalled; place it after a valid event so the
	// first insert has already happened inside the transaction and rollback is
	// what keeps it out of the queue.
	batch := deadLetterTestEvents(1)
	batch = append(batch, types.ObservabilityEvent{
		EventID:     "ev-unmarshalable",
		EventType:   "execution_failed",
		EventSource: "execution",
		Timestamp:   time.Now().UTC().Format(time.RFC3339),
		Data:        map[string]interface{}{"bad": make(chan int)},
	})

	err := ls.AddBatchToDeadLetterQueue(ctx, batch, "down", 0)
	require.Error(t, err)
	require.Contains(t, err.Error(), "marshal event payload")
	require.Contains(t, err.Error(), "unsupported type")

	count, err := ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(0), count, "no event from a failed batch may be persisted")
}

func TestDeadLetterQueue_AddBatch_InvalidTimestampFallsBackToNow(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	before := time.Now().UTC().Add(-time.Second)
	batch := deadLetterTestEvents(1)
	batch[0].Timestamp = "not-a-timestamp"

	require.NoError(t, ls.AddBatchToDeadLetterQueue(ctx, batch, "down", 0))

	entries, err := ls.GetDeadLetterQueue(ctx, 10, 0)
	require.NoError(t, err)
	require.Len(t, entries, 1)
	require.False(t, entries[0].EventTimestamp.Before(before), "unparseable timestamp must fall back to now, got %v", entries[0].EventTimestamp)
	require.True(t, entries[0].EventTimestamp.Before(before.Add(10*time.Second)))
}

// interceptingObservabilityStorage returns an observability store whose SQL
// handle is wrapped by the query hook from relay_table_race_test, so individual
// statements can be failed deterministically while the rest keep working.
func interceptingObservabilityStorage(t *testing.T) (*LocalStorage, *interceptingConnector, context.Context) {
	t.Helper()
	ctx := context.Background()
	dsn := fmt.Sprintf("%s?_journal_mode=WAL&_synchronous=NORMAL&_busy_timeout=60000&_txlock=immediate",
		filepath.Join(t.TempDir(), "intercepted-observability.db"))
	conn := &interceptingConnector{dsn: dsn}
	rawDB := sql.OpenDB(conn)
	rawDB.SetMaxOpenConns(1)
	t.Cleanup(func() { _ = rawDB.Close() })
	hooked := &LocalStorage{db: newSQLDatabase(rawDB, "local"), mode: "local"}
	// Mirror the DLQ table (migrations 017 + 029) into the hooked file.
	_, err := hooked.requireSQLDB().ExecContext(ctx, `CREATE TABLE IF NOT EXISTS observability_dead_letter_queue (
		id INTEGER PRIMARY KEY,
		event_id TEXT NOT NULL DEFAULT '',
		event_type TEXT NOT NULL,
		event_source TEXT NOT NULL,
		event_timestamp TEXT NOT NULL,
		payload TEXT NOT NULL,
		error_message TEXT NOT NULL,
		retry_count INTEGER NOT NULL DEFAULT 0,
		created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
		kind TEXT NOT NULL DEFAULT 'observability'
	)`)
	require.NoError(t, err)
	return hooked, conn, ctx
}

func TestDeadLetterQueue_AddBatch_InsertFailsAndRollsBack(t *testing.T) {
	ls, conn, ctx := interceptingObservabilityStorage(t)

	// Fail the per-row INSERT after BeginTx has already succeeded, so the
	// "insert to dead letter queue" branch is the one that fires.
	conn.setHook(func(_ driver.Conn, query string) error {
		if strings.Contains(query, "INSERT INTO observability_dead_letter_queue") {
			return errors.New("disk I/O error")
		}
		return nil
	})
	defer conn.setHook(nil)

	err := ls.AddBatchToDeadLetterQueue(ctx, deadLetterTestEvents(2), "down", 0)
	require.Error(t, err)
	require.Contains(t, err.Error(), "insert to dead letter queue")
	require.Contains(t, err.Error(), "disk I/O error")

	conn.setHook(nil)
	count, err := ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(0), count, "a failed insert must roll back the whole batch")
}

func TestDeadLetterQueue_AddBatch_CommitFailsWhenContextCancelledAfterInsert(t *testing.T) {
	ls, conn, ctx := interceptingObservabilityStorage(t)

	// Cancelling the context once the last INSERT has been prepared makes Commit
	// the failing call. database/sql reports either context.Canceled (ctx seen
	// done before the commit) or sql.ErrTxDone (tx already finished by the
	// cancelled row); the caller must see one of those sentinels wrapped behind
	// the "commit dead letter batch tx" prefix.
	cancelled, cancel := context.WithCancel(ctx)
	defer cancel()
	const rows = 3
	seen := 0
	conn.setHook(func(_ driver.Conn, query string) error {
		if strings.Contains(query, "INSERT INTO observability_dead_letter_queue") {
			seen++
			if seen == rows {
				// Last row prepared: the insert itself still succeeds, and the
				// cancellation is first observed by Commit.
				cancel()
			}
		}
		return nil
	})

	err := ls.AddBatchToDeadLetterQueue(cancelled, deadLetterTestEvents(rows), "down", 0)
	require.Error(t, err)
	require.Contains(t, err.Error(), "commit dead letter batch tx")
	require.True(t, errors.Is(err, context.Canceled) || errors.Is(err, sql.ErrTxDone),
		"caller must be able to unwrap to context.Canceled or sql.ErrTxDone, got %v", err)

	conn.setHook(nil)
	count, err := ls.GetDeadLetterQueueCount(ctx)
	require.NoError(t, err)
	require.Equal(t, int64(0), count, "rows from an uncommitted batch must not be visible")
}

func TestDeadLetterQueue_Counts_FailOnClosedDB(t *testing.T) {
	ls, ctx := closedObservabilityStorage(t)

	_, err := ls.GetDeadLetterQueueEligibleCount(ctx, 3)
	require.Error(t, err)
	require.Contains(t, err.Error(), "count eligible dead letter queue")

	_, err = ls.GetDeadLetterQueueParkedCount(ctx, 3)
	require.Error(t, err)
	require.Contains(t, err.Error(), "count parked dead letter queue")
}

func TestDeadLetterQueue_EligibleDefaultPaginationClampsArguments(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)

	require.NoError(t, ls.AddBatchToDeadLetterQueue(ctx, deadLetterTestEvents(3), "down", 0))
	parked := deadLetterTestEvents(2)
	for i := range parked {
		parked[i].EventID = fmt.Sprintf("ev-parked-%02d", i)
	}
	require.NoError(t, ls.AddBatchToDeadLetterQueue(ctx, parked, "down", 5))

	// limit <= 0 becomes 100 and offset < 0 becomes 0, so every eligible row is
	// returned in insertion order and no row is skipped; the parked rows stay
	// excluded because the retry filter still applies.
	eligible, err := ls.GetDeadLetterQueueEligible(ctx, 3, 0, -7)
	require.NoError(t, err)
	require.Len(t, eligible, 3)
	for i := 0; i < 3; i++ {
		require.Equal(t, fmt.Sprintf("ev-err-%02d", i), eligible[i].EventID)
	}
}

func TestDeadLetterQueue_Eligible_QueryFailsOnClosedDB(t *testing.T) {
	ls, ctx := closedObservabilityStorage(t)

	_, err := ls.GetDeadLetterQueueEligible(ctx, 10, 10, 0)
	require.Error(t, err)
	require.Contains(t, err.Error(), "query eligible dead letter queue")
}

func TestDeadLetterQueue_RecordFailure_FailsOnClosedDB(t *testing.T) {
	ls, ctx := closedObservabilityStorage(t)

	err := ls.RecordDeadLetterFailure(ctx, 1, "boom")
	require.Error(t, err)
	require.Contains(t, err.Error(), "update dead letter queue failure")
}

func TestDeadLetterQueue_AddBatch_EmptyBatchIsNoop(t *testing.T) {
	ls, ctx := closedObservabilityStorage(t)
	// Even with a closed DB an empty batch must succeed without touching storage.
	require.NoError(t, ls.AddBatchToDeadLetterQueue(ctx, nil, "down", 0))
	require.NoError(t, ls.AddBatchToDeadLetterQueue(ctx, []types.ObservabilityEvent{}, "down", 0))
}

// A row whose retry_count column holds a non-integer must fail the scan of that
// entry and surface the "scan eligible dead letter queue entry" error rather
// than being silently skipped or returned half-populated.
func TestDeadLetterQueue_Eligible_ScanErrorOnCorruptRow(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)
	db := ls.requireSQLDB()

	require.NoError(t, ls.AddBatchToDeadLetterQueue(ctx, deadLetterTestEvents(1), "down", 0))
	_, err := db.ExecContext(ctx, `
		INSERT INTO observability_dead_letter_queue
		(kind, event_id, event_type, event_source, event_timestamp, payload, error_message, retry_count, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"observability", "ev-corrupt", "execution_failed", "execution",
		time.Now().UTC(), `{"corrupt":true}`, "bad row", 1.5, time.Now().UTC())
	require.NoError(t, err)

	// 1.5 < 10 passes the eligibility filter, but a REAL does not scan into int.
	entries, err := ls.GetDeadLetterQueueEligible(ctx, 10, 100, 0)
	require.Error(t, err)
	require.Contains(t, err.Error(), "scan eligible dead letter queue entry")
	require.Nil(t, entries, "a scan failure must not return a partial page")
}

// failingRows wraps the real driver rows and makes the second Next call fail,
// so the production loop observes rows.Err() after a successful first row.
type failingRows struct {
	driver.Rows
	failed bool
}

func (r *failingRows) Next(dest []driver.Value) error {
	err := r.Rows.Next(dest)
	if errors.Is(err, io.EOF) {
		return err // a real end of the result set is not a failure
	}
	if err != nil {
		return err
	}
	if r.failed {
		return errors.New("sqlite: step interrupted") // second real row: fail
	}
	r.failed = true
	return nil
}

func (r *failingRows) Close() error { return r.Rows.Close() }

// failingRowsConn wraps a connection so every query's rows fail on the second Next.
type failingRowsConn struct {
	driver.Conn
}

func (c *failingRowsConn) QueryContext(ctx context.Context, query string, args []driver.NamedValue) (driver.Rows, error) {
	rows, err := c.Conn.(driver.QueryerContext).QueryContext(ctx, query, args)
	if err != nil {
		return nil, err
	}
	return &failingRows{Rows: rows}, nil
}

type failingRowsConnector struct {
	dsn string
}

func (c *failingRowsConnector) Driver() driver.Driver { return &sqlite3.SQLiteDriver{} }

func (c *failingRowsConnector) Connect(context.Context) (driver.Conn, error) {
	raw, err := (&sqlite3.SQLiteDriver{}).Open(c.dsn)
	if err != nil {
		return nil, err
	}
	return &failingRowsConn{Conn: raw}, nil
}

// When the driver fails part-way through iterating a page, the loop stops and
// rows.Err() surfaces "iterate eligible dead letter queue" instead of returning
// a silently truncated page.
func TestDeadLetterQueue_Eligible_IterationErrorMidPage(t *testing.T) {
	ls, ctx := setupObservabilityTestStorage(t)
	require.NoError(t, ls.AddBatchToDeadLetterQueue(ctx, deadLetterTestEvents(3), "down", 0))

	// Point a second LocalStorage at the same SQLite file through a connector
	// whose rows fail on the second Next.
	dbPath := ls.config.DatabasePath
	require.NotEmpty(t, dbPath)
	failing := &LocalStorage{
		db:   newSQLDatabase(sql.OpenDB(&failingRowsConnector{dsn: dbPath}), "local"),
		mode: "local",
	}
	t.Cleanup(func() { _ = failing.db.Close() })

	entries, err := failing.GetDeadLetterQueueEligible(ctx, 10, 100, 0)
	require.Error(t, err)
	require.Contains(t, err.Error(), "iterate eligible dead letter queue")
	require.Contains(t, err.Error(), "step interrupted")
	require.Nil(t, entries, "an interrupted iteration must not return a partial page")

	// The same wrapper must leave single-row pages untouched: with one row the
	// failing Next is the one that ends the loop normally.
	require.NoError(t, ls.ClearDeadLetterQueue(ctx))
	require.NoError(t, ls.AddBatchToDeadLetterQueue(ctx, deadLetterTestEvents(1), "down", 0))
	entries, err = failing.GetDeadLetterQueueEligible(ctx, 10, 100, 0)
	require.NoError(t, err)
	require.Len(t, entries, 1)
}
