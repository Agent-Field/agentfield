package storage

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

const (
	observabilityWebhookGlobalID = "global"
	observabilityDLQKind         = "observability"
)

// GetObservabilityWebhook retrieves the global observability webhook configuration.
// Returns nil if no webhook is configured.
func (ls *LocalStorage) GetObservabilityWebhook(ctx context.Context) (*types.ObservabilityWebhookConfig, error) {
	db := ls.requireSQLDB()

	query := `
		SELECT id, url, secret, headers, enabled, created_at, updated_at
		FROM observability_webhooks
		WHERE id = ?`

	row := db.QueryRowContext(ctx, query, observabilityWebhookGlobalID)

	var (
		config     types.ObservabilityWebhookConfig
		rawSecret  sql.NullString
		rawHeaders sql.NullString
	)

	if err := row.Scan(
		&config.ID,
		&config.URL,
		&rawSecret,
		&rawHeaders,
		&config.Enabled,
		&config.CreatedAt,
		&config.UpdatedAt,
	); err != nil {
		if err == sql.ErrNoRows {
			return nil, nil
		}
		return nil, fmt.Errorf("scan observability webhook: %w", err)
	}

	if rawSecret.Valid {
		config.Secret = &rawSecret.String
	}

	config.Headers = make(map[string]string)
	if rawHeaders.Valid && rawHeaders.String != "" && rawHeaders.String != "{}" {
		if err := json.Unmarshal([]byte(rawHeaders.String), &config.Headers); err != nil {
			return nil, fmt.Errorf("unmarshal observability webhook headers: %w", err)
		}
	}

	return &config, nil
}

// SetObservabilityWebhook stores or updates the global observability webhook configuration.
// Uses upsert pattern to handle both insert and update.
func (ls *LocalStorage) SetObservabilityWebhook(ctx context.Context, config *types.ObservabilityWebhookConfig) error {
	if config == nil {
		return fmt.Errorf("observability webhook config is nil")
	}
	if config.URL == "" {
		return fmt.Errorf("observability webhook URL is required")
	}

	db := ls.requireSQLDB()
	now := time.Now().UTC()

	// Encode headers to JSON
	headersJSON := "{}"
	if len(config.Headers) > 0 {
		encoded, err := json.Marshal(config.Headers)
		if err != nil {
			return fmt.Errorf("marshal observability webhook headers: %w", err)
		}
		headersJSON = string(encoded)
	}

	// Handle nullable secret
	var secret sql.NullString
	if config.Secret != nil && *config.Secret != "" {
		secret = sql.NullString{String: *config.Secret, Valid: true}
	}

	// Upsert query - works for both SQLite and PostgreSQL
	_, err := db.ExecContext(ctx, `
		INSERT INTO observability_webhooks (id, url, secret, headers, enabled, created_at, updated_at)
		VALUES (?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			url = excluded.url,
			secret = excluded.secret,
			headers = excluded.headers,
			enabled = excluded.enabled,
			updated_at = excluded.updated_at
	`, observabilityWebhookGlobalID, config.URL, secret, headersJSON, config.Enabled, now, now)
	if err != nil {
		return fmt.Errorf("set observability webhook: %w", err)
	}

	return nil
}

// DeleteObservabilityWebhook removes the global observability webhook configuration.
func (ls *LocalStorage) DeleteObservabilityWebhook(ctx context.Context) error {
	db := ls.requireSQLDB()

	_, err := db.ExecContext(ctx, `DELETE FROM observability_webhooks WHERE id = ?`, observabilityWebhookGlobalID)
	if err != nil {
		return fmt.Errorf("delete observability webhook: %w", err)
	}

	return nil
}

// AddToDeadLetterQueue adds a failed event to the dead letter queue.
func (ls *LocalStorage) AddToDeadLetterQueue(ctx context.Context, event *types.ObservabilityEvent, errorMessage string, retryCount int) error {
	if event == nil {
		return fmt.Errorf("event is nil")
	}

	db := ls.requireSQLDB()

	payload, err := json.Marshal(event.Data)
	if err != nil {
		return fmt.Errorf("marshal event payload: %w", err)
	}

	eventTimestamp, err := time.Parse(time.RFC3339, event.Timestamp)
	if err != nil {
		eventTimestamp = time.Now().UTC()
	}

	_, err = db.ExecContext(ctx, `
		INSERT INTO observability_dead_letter_queue
		(kind, event_id, event_type, event_source, event_timestamp, payload, error_message, retry_count, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		observabilityDLQKind, event.EventID, event.EventType, event.EventSource, eventTimestamp, string(payload), errorMessage, retryCount, time.Now().UTC())
	if err != nil {
		return fmt.Errorf("insert to dead letter queue: %w", err)
	}

	return nil
}

// AddBatchToDeadLetterQueue adds a batch of failed events to the dead letter queue in a single transaction.
func (ls *LocalStorage) AddBatchToDeadLetterQueue(ctx context.Context, events []types.ObservabilityEvent, errorMessage string, retryCount int) error {
	if len(events) == 0 {
		return nil
	}

	db := ls.requireSQLDB()
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("begin dead letter batch tx: %w", err)
	}
	defer func() {
		_ = tx.Rollback()
	}()

	now := time.Now().UTC()
	for i := range events {
		ev := &events[i]
		payload, err := json.Marshal(ev.Data)
		if err != nil {
			return fmt.Errorf("marshal event payload: %w", err)
		}
		eventTimestamp, err := time.Parse(time.RFC3339, ev.Timestamp)
		if err != nil {
			eventTimestamp = now
		}
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO observability_dead_letter_queue
			(kind, event_id, event_type, event_source, event_timestamp, payload, error_message, retry_count, created_at)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			observabilityDLQKind, ev.EventID, ev.EventType, ev.EventSource, eventTimestamp, string(payload), errorMessage, retryCount, now); err != nil {
			return fmt.Errorf("insert to dead letter queue: %w", err)
		}
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit dead letter batch tx: %w", err)
	}
	return nil
}

// GetDeadLetterQueueCount returns the number of observability entries in the dead letter queue.
func (ls *LocalStorage) GetDeadLetterQueueCount(ctx context.Context) (int64, error) {
	db := ls.requireSQLDB()

	var count int64
	err := db.QueryRowContext(ctx, `SELECT COUNT(*) FROM observability_dead_letter_queue WHERE kind = ?`, observabilityDLQKind).Scan(&count)
	if err != nil {
		return 0, fmt.Errorf("count dead letter queue: %w", err)
	}

	return count, nil
}

// GetDeadLetterQueueEligibleCount returns the number of observability DLQ entries
// whose retry_count is strictly below maxRetries.
func (ls *LocalStorage) GetDeadLetterQueueEligibleCount(ctx context.Context, maxRetries int) (int64, error) {
	db := ls.requireSQLDB()

	var count int64
	err := db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM observability_dead_letter_queue WHERE kind = ? AND retry_count < ?`,
		observabilityDLQKind, maxRetries).Scan(&count)
	if err != nil {
		return 0, fmt.Errorf("count eligible dead letter queue: %w", err)
	}

	return count, nil
}

// GetDeadLetterQueueParkedCount returns the number of observability DLQ entries
// whose retry_count has reached or exceeded maxRetries.
func (ls *LocalStorage) GetDeadLetterQueueParkedCount(ctx context.Context, maxRetries int) (int64, error) {
	db := ls.requireSQLDB()

	var count int64
	err := db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM observability_dead_letter_queue WHERE kind = ? AND retry_count >= ?`,
		observabilityDLQKind, maxRetries).Scan(&count)
	if err != nil {
		return 0, fmt.Errorf("count parked dead letter queue: %w", err)
	}

	return count, nil
}

// GetDeadLetterQueue returns observability entries from the dead letter queue with pagination.
func (ls *LocalStorage) GetDeadLetterQueue(ctx context.Context, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	db := ls.requireSQLDB()

	if limit <= 0 {
		limit = 100
	}
	if offset < 0 {
		offset = 0
	}

	rows, err := db.QueryContext(ctx, `
		SELECT id, event_id, event_type, event_source, event_timestamp, payload, error_message, retry_count, created_at
		FROM observability_dead_letter_queue
		WHERE kind = ?
		ORDER BY created_at ASC, id ASC
		LIMIT ? OFFSET ?`, observabilityDLQKind, limit, offset)
	if err != nil {
		return nil, fmt.Errorf("query dead letter queue: %w", err)
	}
	defer rows.Close()

	var entries []types.ObservabilityDeadLetterEntry
	for rows.Next() {
		var entry types.ObservabilityDeadLetterEntry
		if err := rows.Scan(
			&entry.ID,
			&entry.EventID,
			&entry.EventType,
			&entry.EventSource,
			&entry.EventTimestamp,
			&entry.Payload,
			&entry.ErrorMessage,
			&entry.RetryCount,
			&entry.CreatedAt,
		); err != nil {
			return nil, fmt.Errorf("scan dead letter queue entry: %w", err)
		}
		entries = append(entries, entry)
	}

	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate dead letter queue: %w", err)
	}

	return entries, nil
}

// GetDeadLetterQueueEligible returns observability DLQ entries whose retry_count
// is strictly below maxRetries, ordered oldest-first with pagination.
func (ls *LocalStorage) GetDeadLetterQueueEligible(ctx context.Context, maxRetries, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	db := ls.requireSQLDB()

	if limit <= 0 {
		limit = 100
	}
	if offset < 0 {
		offset = 0
	}

	rows, err := db.QueryContext(ctx, `
		SELECT id, event_id, event_type, event_source, event_timestamp, payload, error_message, retry_count, created_at
		FROM observability_dead_letter_queue
		WHERE kind = ? AND retry_count < ?
		ORDER BY created_at ASC, id ASC
		LIMIT ? OFFSET ?`, observabilityDLQKind, maxRetries, limit, offset)
	if err != nil {
		return nil, fmt.Errorf("query eligible dead letter queue: %w", err)
	}
	defer rows.Close()

	var entries []types.ObservabilityDeadLetterEntry
	for rows.Next() {
		var entry types.ObservabilityDeadLetterEntry
		if err := rows.Scan(
			&entry.ID,
			&entry.EventID,
			&entry.EventType,
			&entry.EventSource,
			&entry.EventTimestamp,
			&entry.Payload,
			&entry.ErrorMessage,
			&entry.RetryCount,
			&entry.CreatedAt,
		); err != nil {
			return nil, fmt.Errorf("scan eligible dead letter queue entry: %w", err)
		}
		entries = append(entries, entry)
	}

	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate eligible dead letter queue: %w", err)
	}

	return entries, nil
}

// RecordDeadLetterFailure increments retry_count and stores the latest error message
// for an observability dead-letter entry.
func (ls *LocalStorage) RecordDeadLetterFailure(ctx context.Context, id int64, errorMessage string) error {
	db := ls.requireSQLDB()

	_, err := db.ExecContext(ctx, `
		UPDATE observability_dead_letter_queue
		SET retry_count = retry_count + 1, error_message = ?
		WHERE kind = ? AND id = ?`,
		errorMessage, observabilityDLQKind, id)
	if err != nil {
		return fmt.Errorf("update dead letter queue failure: %w", err)
	}

	return nil
}

// DeleteFromDeadLetterQueue removes specific observability entries from the dead letter queue.
func (ls *LocalStorage) DeleteFromDeadLetterQueue(ctx context.Context, ids []int64) error {
	if len(ids) == 0 {
		return nil
	}

	db := ls.requireSQLDB()

	// Build query with placeholders
	query := "DELETE FROM observability_dead_letter_queue WHERE kind = ? AND id IN (?"
	args := make([]interface{}, len(ids)+1)
	args[0] = observabilityDLQKind
	args[1] = ids[0]
	for i := 1; i < len(ids); i++ {
		query += ",?"
		args[i+1] = ids[i]
	}
	query += ")"

	_, err := db.ExecContext(ctx, query, args...)
	if err != nil {
		return fmt.Errorf("delete from dead letter queue: %w", err)
	}

	return nil
}

// ClearDeadLetterQueue removes all observability entries from the dead letter queue.
func (ls *LocalStorage) ClearDeadLetterQueue(ctx context.Context) error {
	db := ls.requireSQLDB()

	_, err := db.ExecContext(ctx, `DELETE FROM observability_dead_letter_queue WHERE kind = ?`, observabilityDLQKind)
	if err != nil {
		return fmt.Errorf("clear dead letter queue: %w", err)
	}

	return nil
}
