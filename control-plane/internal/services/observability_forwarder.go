package services

import (
	"bytes"
	"container/list"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/google/uuid"
)

// agentWebDIDLookup is an optional capability on ObservabilityWebhookStore used
// by the forwarder (only when enabled) to resolve missing target_did values
// using the same did:web method that access_decision events carry.
type agentWebDIDLookup interface {
	GetDIDDocumentByAgentID(ctx context.Context, agentID string) (*types.DIDDocumentRecord, error)
}

type agentDIDCacheEntry struct {
	agentID   string
	did       string
	expiresAt time.Time
}

// agentDIDCache is a bounded TTL cache with oldest-entry eviction.
type agentDIDCache struct {
	mu      sync.Mutex
	maxSize int
	ttl     time.Duration
	now     func() time.Time
	items   map[string]*list.Element
	order   *list.List // front = oldest, back = newest
}

func newAgentDIDCache(maxSize int, ttl time.Duration) *agentDIDCache {
	if maxSize <= 0 {
		maxSize = 1000
	}
	if ttl <= 0 {
		ttl = 5 * time.Minute
	}
	return &agentDIDCache{
		maxSize: maxSize,
		ttl:     ttl,
		now:     time.Now,
		items:   make(map[string]*list.Element),
		order:   list.New(),
	}
}

func (c *agentDIDCache) evictExpiredLocked(now time.Time) {
	for {
		front := c.order.Front()
		if front == nil {
			return
		}
		entry := front.Value.(*agentDIDCacheEntry)
		if now.Before(entry.expiresAt) {
			return
		}
		c.order.Remove(front)
		delete(c.items, entry.agentID)
	}
}

func (c *agentDIDCache) Get(agentID string) (string, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	elem, ok := c.items[agentID]
	if !ok {
		return "", false
	}
	entry := elem.Value.(*agentDIDCacheEntry)
	if !c.now().Before(entry.expiresAt) {
		c.order.Remove(elem)
		delete(c.items, agentID)
		return "", false
	}
	return entry.did, true
}

func (c *agentDIDCache) Set(agentID, did string) {
	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	c.evictExpiredLocked(now)

	if elem, ok := c.items[agentID]; ok {
		entry := elem.Value.(*agentDIDCacheEntry)
		entry.did = did
		entry.expiresAt = now.Add(c.ttl)
		c.order.MoveToBack(elem)
		return
	}

	for c.order.Len() >= c.maxSize {
		oldest := c.order.Front()
		if oldest == nil {
			break
		}
		oldEntry := oldest.Value.(*agentDIDCacheEntry)
		c.order.Remove(oldest)
		delete(c.items, oldEntry.agentID)
	}

	entry := &agentDIDCacheEntry{
		agentID:   agentID,
		did:       did,
		expiresAt: now.Add(c.ttl),
	}
	elem := c.order.PushBack(entry)
	c.items[agentID] = elem
}

// ObservabilityWebhookStore defines storage operations for observability webhook config.
type ObservabilityWebhookStore interface {
	GetObservabilityWebhook(ctx context.Context) (*types.ObservabilityWebhookConfig, error)
	AddToDeadLetterQueue(ctx context.Context, event *types.ObservabilityEvent, errorMessage string, retryCount int) error
	GetDeadLetterQueueCount(ctx context.Context) (int64, error)
	GetDeadLetterQueue(ctx context.Context, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error)
	DeleteFromDeadLetterQueue(ctx context.Context, ids []int64) error
	ClearDeadLetterQueue(ctx context.Context) error
	// ListAgents is used for periodic system state snapshots
	ListAgents(ctx context.Context, filters types.AgentFilters) ([]*types.AgentNode, error)
}

// ObservabilityForwarder subscribes to all event buses and forwards events to configured webhook.
type ObservabilityForwarder interface {
	Start(ctx context.Context) error
	Stop(ctx context.Context) error
	ReloadConfig(ctx context.Context) error
	GetStatus() types.ObservabilityForwarderStatus
	Redrive(ctx context.Context) types.ObservabilityRedriveResponse
}

// ObservabilityForwarderConfig holds configuration for the forwarder.
type ObservabilityForwarderConfig struct {
	BatchSize             int                               // Max events per batch (default: 10)
	BatchTimeout          time.Duration                     // Max time to wait before sending batch (default: 1s)
	HTTPTimeout           time.Duration                     // HTTP request timeout (default: 10s)
	MaxAttempts           int                               // Max retry attempts (default: 3)
	RetryBackoff          time.Duration                     // Initial backoff (default: 1s)
	MaxRetryBackoff       time.Duration                     // Max backoff (default: 30s)
	WorkerCount           int                               // Number of parallel workers (default: 2)
	QueueSize             int                               // Internal queue size (default: 1000)
	ResponseBodyLimit     int                               // Max response body to capture (default: 16KB)
	SnapshotInterval      time.Duration                     // Interval for system state snapshots (default: 60s, <0 to disable)
	ConfigRefreshInterval time.Duration                     // Interval to re-read API-managed config from storage (default: 15s, <0 to disable)
	DropWarningInterval   time.Duration                     // Interval to log warnings when dropped event counts increase (default: 60s, <0 to disable)
	DIDCacheTTL           time.Duration                     // TTL for forwarder agent did:web cache (default: 5m)
	DIDCacheMaxSize       int                               // Max entries in forwarder agent did:web cache (default: 1000)
	StaticConfig          *types.ObservabilityWebhookConfig // Optional config-managed webhook (takes precedence over storage)
	HTTPClient            *http.Client                      // Optional; defaults to SSRF-safe client. Override in tests only.
}

type observabilityForwarder struct {
	store    ObservabilityWebhookStore
	cfg      ObservabilityForwarderConfig
	client   *http.Client
	didCache *agentDIDCache

	// Runtime state
	mu         sync.RWMutex
	webhookCfg *types.ObservabilityWebhookConfig

	// Event collection
	eventQueue chan types.ObservabilityEvent

	// Lifecycle
	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	// Metrics
	forwarded   atomic.Int64
	dropped     atomic.Int64
	lastForward atomic.Pointer[time.Time]
	lastError   atomic.Pointer[string]
}

// NewObservabilityForwarder creates a new observability forwarder.
func NewObservabilityForwarder(store ObservabilityWebhookStore, cfg ObservabilityForwarderConfig) ObservabilityForwarder {
	normalized := normalizeObservabilityConfig(cfg)
	client := normalized.HTTPClient
	if client == nil {
		client = NewSSRFSafeClient(normalized.HTTPTimeout)
	}
	return &observabilityForwarder{
		store:    store,
		cfg:      normalized,
		client:   client,
		didCache: newAgentDIDCache(normalized.DIDCacheMaxSize, normalized.DIDCacheTTL),
	}
}

func normalizeObservabilityConfig(cfg ObservabilityForwarderConfig) ObservabilityForwarderConfig {
	result := cfg
	if result.BatchSize <= 0 {
		result.BatchSize = 10
	}
	if result.BatchTimeout <= 0 {
		result.BatchTimeout = time.Second
	}
	if result.HTTPTimeout <= 0 {
		result.HTTPTimeout = 10 * time.Second
	}
	if result.MaxAttempts <= 0 {
		result.MaxAttempts = 3
	}
	if result.RetryBackoff <= 0 {
		result.RetryBackoff = time.Second
	}
	if result.MaxRetryBackoff <= 0 {
		result.MaxRetryBackoff = 30 * time.Second
	}
	if result.WorkerCount <= 0 {
		result.WorkerCount = 2
	}
	if result.QueueSize <= 0 {
		result.QueueSize = 1000
	}
	if result.ResponseBodyLimit <= 0 {
		result.ResponseBodyLimit = 16 * 1024
	}
	if result.SnapshotInterval == 0 {
		result.SnapshotInterval = 60 * time.Second // Default to 1 minute snapshots
	}
	if result.ConfigRefreshInterval == 0 {
		result.ConfigRefreshInterval = 15 * time.Second
	}
	if result.DropWarningInterval == 0 {
		result.DropWarningInterval = 60 * time.Second
	}
	if result.DIDCacheTTL <= 0 {
		result.DIDCacheTTL = 5 * time.Minute
	}
	if result.DIDCacheMaxSize <= 0 {
		result.DIDCacheMaxSize = 1000
	}
	if result.StaticConfig != nil {
		result.StaticConfig = cloneObservabilityWebhookConfig(result.StaticConfig)
	}
	return result
}

func cloneObservabilityWebhookConfig(src *types.ObservabilityWebhookConfig) *types.ObservabilityWebhookConfig {
	if src == nil {
		return nil
	}
	cp := *src
	if src.Secret != nil {
		s := *src.Secret
		cp.Secret = &s
	}
	if src.Headers != nil {
		cp.Headers = make(map[string]string, len(src.Headers))
		for k, v := range src.Headers {
			cp.Headers[k] = v
		}
	}
	return &cp
}

func webhookConfigsEqual(a, b *types.ObservabilityWebhookConfig) bool {
	if a == nil && b == nil {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	if a.URL != b.URL || a.Enabled != b.Enabled {
		return false
	}
	aSecret, bSecret := "", ""
	if a.Secret != nil {
		aSecret = *a.Secret
	}
	if b.Secret != nil {
		bSecret = *b.Secret
	}
	if aSecret != bSecret {
		return false
	}
	if len(a.Headers) != len(b.Headers) {
		return false
	}
	for k, v := range a.Headers {
		if bv, ok := b.Headers[k]; !ok || bv != v {
			return false
		}
	}
	return true
}

// Start initializes the forwarder and begins listening to event buses.
func (f *observabilityForwarder) Start(ctx context.Context) error {
	if f.store == nil {
		return fmt.Errorf("observability forwarder requires a store")
	}

	// Load initial config
	if err := f.ReloadConfig(ctx); err != nil {
		logger.Logger.Warn().Err(err).Msg("failed to load initial observability webhook config")
	}

	// Warn once at startup if config-managed webhook shadows a stored API config.
	if f.cfg.StaticConfig != nil && f.store != nil {
		if stored, err := f.store.GetObservabilityWebhook(ctx); err == nil && stored != nil && stored.URL != "" {
			logger.Logger.Warn().
				Str("config_url", f.cfg.StaticConfig.URL).
				Str("stored_url", stored.URL).
				Msg("observability webhook configured via server config; shadowing stored API webhook configuration")
		}
	}

	f.eventQueue = make(chan types.ObservabilityEvent, f.cfg.QueueSize)
	f.ctx, f.cancel = context.WithCancel(ctx)

	// Start batch workers
	for i := 0; i < f.cfg.WorkerCount; i++ {
		f.wg.Add(1)
		go f.batchWorker()
	}

	// Subscribe to event buses synchronously before spawning reader goroutines so
	// events published immediately after Start returns are never missed.
	execSubID := fmt.Sprintf("observability-forwarder-execution-%s", uuid.New().String()[:8])
	execCh := events.GlobalExecutionEventBus.Subscribe(execSubID)
	nodeSubID := fmt.Sprintf("observability-forwarder-node-%s", uuid.New().String()[:8])
	nodeCh := events.GlobalNodeEventBus.Subscribe(nodeSubID)
	reasonerSubID := fmt.Sprintf("observability-forwarder-reasoner-%s", uuid.New().String()[:8])
	reasonerCh := events.GlobalReasonerEventBus.Subscribe(reasonerSubID)
	accessSubID := fmt.Sprintf("observability-forwarder-access-%s", uuid.New().String()[:8])
	accessCh := events.GlobalAccessEventBus.Subscribe(accessSubID)
	identitySubID := fmt.Sprintf("observability-forwarder-identity-%s", uuid.New().String()[:8])
	identityCh := events.GlobalIdentityEventBus.Subscribe(identitySubID)
	credentialSubID := fmt.Sprintf("observability-forwarder-credential-%s", uuid.New().String()[:8])
	credentialCh := events.GlobalCredentialEventBus.Subscribe(credentialSubID)

	f.wg.Add(6)
	go f.runExecutionSubscription(execSubID, execCh)
	go f.runNodeSubscription(nodeSubID, nodeCh)
	go f.runReasonerSubscription(reasonerSubID, reasonerCh)
	go f.runAccessSubscription(accessSubID, accessCh)
	go f.runIdentitySubscription(identitySubID, identityCh)
	go f.runCredentialSubscription(credentialSubID, credentialCh)

	// Start system state snapshot publisher if interval is positive
	if f.cfg.SnapshotInterval > 0 {
		f.wg.Add(1)
		go f.publishSystemStateSnapshots()
	}

	// Periodically refresh API-managed config from storage so multi-replica
	// control planes stay in sync without restarts.
	if f.cfg.StaticConfig == nil && f.cfg.ConfigRefreshInterval > 0 {
		f.wg.Add(1)
		go f.refreshConfigLoop()
	}

	// Periodically log a warning whenever queue or bus event drops increase.
	if f.cfg.DropWarningInterval > 0 {
		f.wg.Add(1)
		go f.logDroppedEventsLoop()
	}

	logger.Logger.Info().Msg("observability forwarder started")
	return nil
}

func totalBusDroppedCount() int64 {
	return events.GlobalAccessEventBus.DroppedCount() +
		events.GlobalIdentityEventBus.DroppedCount() +
		events.GlobalCredentialEventBus.DroppedCount()
}

func (f *observabilityForwarder) isWebhookEnabled() bool {
	f.mu.RLock()
	cfg := f.webhookCfg
	f.mu.RUnlock()
	return cfg != nil && cfg.Enabled && cfg.URL != ""
}

func (f *observabilityForwarder) logDroppedEventsLoop() {
	defer f.wg.Done()

	ticker := time.NewTicker(f.cfg.DropWarningInterval)
	defer ticker.Stop()

	lastWarned := f.dropped.Load() + totalBusDroppedCount()

	for {
		select {
		case <-f.ctx.Done():
			return
		case <-ticker.C:
			queueDropped := f.dropped.Load()
			busDropped := totalBusDroppedCount()
			total := queueDropped + busDropped
			if total > lastWarned && total > 0 {
				logger.Logger.Warn().
					Int64("events_dropped", queueDropped).
					Int64("bus_events_dropped", busDropped).
					Int64("total_dropped", total).
					Msg("observability events were dropped due to backpressure or delivery failure")
				lastWarned = total
			}
		}
	}
}

// Stop gracefully shuts down the forwarder.
func (f *observabilityForwarder) Stop(ctx context.Context) error {
	if f.cancel == nil {
		return nil
	}
	f.cancel()

	done := make(chan struct{})
	go func() {
		f.wg.Wait()
		close(done)
	}()

	select {
	case <-done:
		logger.Logger.Info().Msg("observability forwarder stopped")
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// ReloadConfig reloads webhook configuration from static config or storage.
func (f *observabilityForwarder) ReloadConfig(ctx context.Context) error {
	if f.cfg.StaticConfig != nil {
		cfg := cloneObservabilityWebhookConfig(f.cfg.StaticConfig)
		f.mu.Lock()
		changed := !webhookConfigsEqual(f.webhookCfg, cfg)
		f.webhookCfg = cfg
		f.mu.Unlock()

		if changed {
			if cfg.Enabled {
				logger.Logger.Info().Str("url", cfg.URL).Msg("observability webhook configured (managed by config)")
			} else {
				logger.Logger.Debug().Msg("observability webhook disabled (managed by config)")
			}
		}
		return nil
	}

	cfg, err := f.store.GetObservabilityWebhook(ctx)
	if err != nil {
		return fmt.Errorf("failed to load observability webhook config: %w", err)
	}

	f.mu.Lock()
	changed := !webhookConfigsEqual(f.webhookCfg, cfg)
	f.webhookCfg = cfg
	f.mu.Unlock()

	if changed {
		if cfg != nil && cfg.Enabled {
			logger.Logger.Info().Str("url", cfg.URL).Msg("observability webhook configured")
		} else {
			logger.Logger.Debug().Msg("observability webhook not configured or disabled")
		}
	}

	return nil
}

// refreshConfigLoop periodically re-reads API-managed webhook config from storage.
func (f *observabilityForwarder) refreshConfigLoop() {
	defer f.wg.Done()

	ticker := time.NewTicker(f.cfg.ConfigRefreshInterval)
	defer ticker.Stop()

	for {
		select {
		case <-f.ctx.Done():
			return
		case <-ticker.C:
			if err := f.ReloadConfig(f.ctx); err != nil && f.ctx.Err() == nil {
				logger.Logger.Warn().Err(err).Msg("failed to refresh observability webhook config")
			}
		}
	}
}

// GetStatus returns the current forwarder status.
func (f *observabilityForwarder) GetStatus() types.ObservabilityForwarderStatus {
	f.mu.RLock()
	cfg := f.webhookCfg
	f.mu.RUnlock()

	status := types.ObservabilityForwarderStatus{
		EventsForwarded:  f.forwarded.Load(),
		EventsDropped:    f.dropped.Load(),
		BusEventsDropped: totalBusDroppedCount(),
	}

	if f.eventQueue != nil {
		status.QueueDepth = len(f.eventQueue)
	}

	if cfg != nil && cfg.Enabled {
		status.Enabled = true
		status.WebhookURL = cfg.URL
	}

	if lastFwd := f.lastForward.Load(); lastFwd != nil {
		status.LastForwardedAt = lastFwd
	}

	if lastErr := f.lastError.Load(); lastErr != nil {
		status.LastError = lastErr
	}

	// Get DLQ count from storage
	if f.store != nil {
		if count, err := f.store.GetDeadLetterQueueCount(context.Background()); err == nil {
			status.DeadLetterCount = count
		}
	}

	return status
}

// Redrive attempts to resend all events in the dead letter queue.
func (f *observabilityForwarder) Redrive(ctx context.Context) types.ObservabilityRedriveResponse {
	f.mu.RLock()
	cfg := f.webhookCfg
	f.mu.RUnlock()

	if cfg == nil || !cfg.Enabled || cfg.URL == "" {
		return types.ObservabilityRedriveResponse{
			Success: false,
			Message: "webhook not configured or disabled",
		}
	}

	// Get all DLQ entries (in batches of 100)
	var processed, failed int
	var successfulIDs []int64
	offset := 0
	batchSize := 100

	for {
		entries, err := f.store.GetDeadLetterQueue(ctx, batchSize, offset)
		if err != nil {
			return types.ObservabilityRedriveResponse{
				Success:   false,
				Message:   fmt.Sprintf("failed to read dead letter queue: %v", err),
				Processed: processed,
				Failed:    failed,
			}
		}

		if len(entries) == 0 {
			break
		}

		// Process each entry
		for _, entry := range entries {
			// Reconstruct the event, preserving its stable event_id across redrive.
			// For legacy DLQ rows written before event_id was persisted, derive a
			// deterministic UUID from the row ID so repeated redrives keep the same ID.
			eventID := entry.EventID
			if eventID == "" {
				eventID = legacyDLQEventID(entry.ID)
			}
			event := types.ObservabilityEvent{
				EventID:     eventID,
				EventType:   entry.EventType,
				EventSource: entry.EventSource,
				Timestamp:   entry.EventTimestamp.UTC().Format(time.RFC3339Nano),
				Data:        json.RawMessage(entry.Payload),
			}

			// Try to parse the payload back to interface{}
			var data interface{}
			if err := json.Unmarshal([]byte(entry.Payload), &data); err == nil {
				event.Data = data
			}

			// Create a single-event batch
			batch := types.ObservabilityEventBatch{
				BatchID:    uuid.New().String(),
				EventCount: 1,
				Events:     []types.ObservabilityEvent{event},
				Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
			}

			body, err := json.Marshal(batch)
			if err != nil {
				failed++
				continue
			}

			// Try to send with retries
			var sendErr error
			for attempt := 0; attempt < f.cfg.MaxAttempts; attempt++ {
				if attempt > 0 {
					backoff := f.computeBackoff(attempt)
					select {
					case <-ctx.Done():
						return types.ObservabilityRedriveResponse{
							Success:   false,
							Message:   "redrive cancelled",
							Processed: processed,
							Failed:    failed,
						}
					case <-time.After(backoff):
					}
				}

				sendErr = f.doSend(cfg, body)
				if sendErr == nil {
					break
				}
			}

			if sendErr != nil {
				failed++
				logger.Logger.Warn().Err(sendErr).Int64("dlq_id", entry.ID).Msg("failed to redrive event")
			} else {
				processed++
				successfulIDs = append(successfulIDs, entry.ID)
				f.forwarded.Add(1)
				now := time.Now().UTC()
				f.lastForward.Store(&now)
			}
		}

		// Delete successfully processed entries
		if len(successfulIDs) > 0 {
			if err := f.store.DeleteFromDeadLetterQueue(ctx, successfulIDs); err != nil {
				logger.Logger.Error().Err(err).Int("count", len(successfulIDs)).Msg("failed to delete redriven entries from DLQ")
			}
			successfulIDs = successfulIDs[:0]
		}

		offset += batchSize
	}

	message := fmt.Sprintf("redrove %d events", processed)
	if failed > 0 {
		message = fmt.Sprintf("redrove %d events, %d failed", processed, failed)
	}

	return types.ObservabilityRedriveResponse{
		Success:   failed == 0,
		Message:   message,
		Processed: processed,
		Failed:    failed,
	}
}

// subscribeExecutionEvents listens to the execution event bus.
func (f *observabilityForwarder) subscribeExecutionEvents() {
	subscriberID := fmt.Sprintf("observability-forwarder-execution-%s", uuid.New().String()[:8])
	ch := events.GlobalExecutionEventBus.Subscribe(subscriberID)
	f.runExecutionSubscription(subscriberID, ch)
}

func (f *observabilityForwarder) runExecutionSubscription(subscriberID string, ch chan events.ExecutionEvent) {
	defer f.wg.Done()
	defer events.GlobalExecutionEventBus.Unsubscribe(subscriberID)

	for {
		select {
		case <-f.ctx.Done():
			return
		case event, ok := <-ch:
			if !ok {
				return
			}
			// Skip transformation (including cached did:web lookup) when disabled.
			if !f.isWebhookEnabled() {
				continue
			}
			f.enqueueEvent(f.transformExecutionEvent(event))
		}
	}
}

// subscribeNodeEvents listens to the node event bus.
func (f *observabilityForwarder) subscribeNodeEvents() {
	subscriberID := fmt.Sprintf("observability-forwarder-node-%s", uuid.New().String()[:8])
	ch := events.GlobalNodeEventBus.Subscribe(subscriberID)
	f.runNodeSubscription(subscriberID, ch)
}

func (f *observabilityForwarder) runNodeSubscription(subscriberID string, ch chan events.NodeEvent) {
	defer f.wg.Done()
	defer events.GlobalNodeEventBus.Unsubscribe(subscriberID)

	for {
		select {
		case <-f.ctx.Done():
			return
		case event, ok := <-ch:
			if !ok {
				return
			}
			// Skip heartbeat events - they're just keep-alives, not useful for observability
			if event.Type == events.NodeHeartbeat {
				continue
			}
			f.enqueueEvent(f.transformNodeEvent(event))
		}
	}
}

// subscribeReasonerEvents listens to the reasoner event bus.
func (f *observabilityForwarder) subscribeReasonerEvents() {
	subscriberID := fmt.Sprintf("observability-forwarder-reasoner-%s", uuid.New().String()[:8])
	ch := events.GlobalReasonerEventBus.Subscribe(subscriberID)
	f.runReasonerSubscription(subscriberID, ch)
}

func (f *observabilityForwarder) runReasonerSubscription(subscriberID string, ch chan events.ReasonerEvent) {
	defer f.wg.Done()
	defer events.GlobalReasonerEventBus.Unsubscribe(subscriberID)

	for {
		select {
		case <-f.ctx.Done():
			return
		case event, ok := <-ch:
			if !ok {
				return
			}
			// Skip heartbeat events - they're just keep-alives, not useful for observability
			if event.Type == events.Heartbeat {
				continue
			}
			f.enqueueEvent(f.transformReasonerEvent(event))
		}
	}
}

// runAccessSubscription listens to the access decision event bus.
func (f *observabilityForwarder) runAccessSubscription(subscriberID string, ch chan events.AccessEvent) {
	defer f.wg.Done()
	defer events.GlobalAccessEventBus.Unsubscribe(subscriberID)

	for {
		select {
		case <-f.ctx.Done():
			return
		case event, ok := <-ch:
			if !ok {
				return
			}
			f.enqueueEvent(f.transformAccessEvent(event))
		}
	}
}

// runIdentitySubscription listens to the identity event bus.
func (f *observabilityForwarder) runIdentitySubscription(subscriberID string, ch chan events.IdentityEvent) {
	defer f.wg.Done()
	defer events.GlobalIdentityEventBus.Unsubscribe(subscriberID)

	for {
		select {
		case <-f.ctx.Done():
			return
		case event, ok := <-ch:
			if !ok {
				return
			}
			f.enqueueEvent(f.transformIdentityEvent(event))
		}
	}
}

// runCredentialSubscription listens to the credential issuance event bus.
func (f *observabilityForwarder) runCredentialSubscription(subscriberID string, ch chan events.CredentialEvent) {
	defer f.wg.Done()
	defer events.GlobalCredentialEventBus.Unsubscribe(subscriberID)

	for {
		select {
		case <-f.ctx.Done():
			return
		case event, ok := <-ch:
			if !ok {
				return
			}
			f.enqueueEvent(f.transformCredentialEvent(event))
		}
	}
}

// publishSystemStateSnapshots periodically publishes a snapshot of all agents and their reasoners.
func (f *observabilityForwarder) publishSystemStateSnapshots() {
	defer f.wg.Done()

	ticker := time.NewTicker(f.cfg.SnapshotInterval)
	defer ticker.Stop()

	// Publish an initial snapshot on startup
	f.publishSnapshot()

	for {
		select {
		case <-f.ctx.Done():
			return
		case <-ticker.C:
			f.publishSnapshot()
		}
	}
}

// publishSnapshot queries all agents and publishes a system state snapshot event.
func (f *observabilityForwarder) publishSnapshot() {
	// Check if webhook is configured and enabled before doing the work
	f.mu.RLock()
	cfg := f.webhookCfg
	f.mu.RUnlock()

	if cfg == nil || !cfg.Enabled {
		return
	}

	// Query all agents
	agents, err := f.store.ListAgents(context.Background(), types.AgentFilters{})
	if err != nil {
		logger.Logger.Warn().Err(err).Msg("failed to query agents for system state snapshot")
		return
	}

	// Build the snapshot data
	agentSnapshots := make([]map[string]interface{}, 0, len(agents))
	var healthyCount, unhealthyCount, activeCount, inactiveCount int

	for _, agent := range agents {
		// Count by health status
		switch agent.HealthStatus {
		case types.HealthStatusActive:
			healthyCount++
		default:
			unhealthyCount++
		}

		// Count by lifecycle status
		switch agent.LifecycleStatus {
		case types.AgentStatusReady:
			activeCount++
		default:
			inactiveCount++
		}

		// Build reasoner list
		reasoners := make([]map[string]interface{}, 0, len(agent.Reasoners))
		for _, r := range agent.Reasoners {
			reasoners = append(reasoners, map[string]interface{}{
				"id":            r.ID,
				"input_schema":  r.InputSchema,
				"output_schema": r.OutputSchema,
			})
		}

		// Build skills list
		skills := make([]map[string]interface{}, 0, len(agent.Skills))
		for _, s := range agent.Skills {
			skills = append(skills, map[string]interface{}{
				"id":           s.ID,
				"input_schema": s.InputSchema,
				"tags":         s.Tags,
			})
		}

		agentSnapshots = append(agentSnapshots, map[string]interface{}{
			"id":               agent.ID,
			"base_url":         agent.BaseURL,
			"version":          agent.Version,
			"deployment_type":  agent.DeploymentType,
			"health_status":    string(agent.HealthStatus),
			"lifecycle_status": string(agent.LifecycleStatus),
			"last_heartbeat":   agent.LastHeartbeat.Format(time.RFC3339),
			"registered_at":    agent.RegisteredAt.Format(time.RFC3339),
			"reasoners":        reasoners,
			"skills":           skills,
		})
	}

	snapshotData := map[string]interface{}{
		"agents":           agentSnapshots,
		"total_agents":     len(agents),
		"healthy_agents":   healthyCount,
		"unhealthy_agents": unhealthyCount,
		"active_agents":    activeCount,
		"inactive_agents":  inactiveCount,
	}

	// Create and enqueue the observability event directly
	event := types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventType:   string(events.SystemStateSnapshot),
		EventSource: "system",
		Timestamp:   time.Now().UTC().Format(time.RFC3339Nano),
		Data:        snapshotData,
	}

	f.enqueueEvent(event)

	logger.Logger.Debug().
		Int("total_agents", len(agents)).
		Int("healthy", healthyCount).
		Int("active", activeCount).
		Msg("published system state snapshot")
}

// enqueueEvent adds an event to the queue, dropping if full.
func (f *observabilityForwarder) enqueueEvent(event types.ObservabilityEvent) {
	// Check if webhook is configured and enabled
	f.mu.RLock()
	cfg := f.webhookCfg
	f.mu.RUnlock()

	if cfg == nil || !cfg.Enabled {
		return
	}

	if event.EventID == "" {
		event.EventID = uuid.New().String()
	}

	select {
	case f.eventQueue <- event:
		// Event queued successfully
	default:
		// Queue full, drop event
		f.dropped.Add(1)
		logger.Logger.Warn().Str("event_type", event.EventType).Msg("observability event dropped: queue full")
	}
}

// batchWorker collects events and sends them in batches.
func (f *observabilityForwarder) batchWorker() {
	defer f.wg.Done()

	batch := make([]types.ObservabilityEvent, 0, f.cfg.BatchSize)
	timer := time.NewTimer(f.cfg.BatchTimeout)
	defer timer.Stop()

	flushBatch := func() {
		if len(batch) == 0 {
			return
		}

		// Copy batch for sending
		toSend := make([]types.ObservabilityEvent, len(batch))
		copy(toSend, batch)
		batch = batch[:0]

		f.sendBatch(toSend)
	}

	for {
		select {
		case <-f.ctx.Done():
			// Flush remaining events before exit
			flushBatch()
			return

		case event, ok := <-f.eventQueue:
			if !ok {
				flushBatch()
				return
			}
			batch = append(batch, event)
			if len(batch) >= f.cfg.BatchSize {
				flushBatch()
				// Reset timer after flush
				if !timer.Stop() {
					select {
					case <-timer.C:
					default:
					}
				}
				timer.Reset(f.cfg.BatchTimeout)
			}

		case <-timer.C:
			flushBatch()
			timer.Reset(f.cfg.BatchTimeout)
		}
	}
}

// sendBatch sends a batch of events to the configured webhook.
func (f *observabilityForwarder) sendBatch(events []types.ObservabilityEvent) {
	if len(events) == 0 {
		return
	}

	f.mu.RLock()
	cfg := f.webhookCfg
	f.mu.RUnlock()

	if cfg == nil || !cfg.Enabled || cfg.URL == "" {
		return
	}

	batch := types.ObservabilityEventBatch{
		BatchID:    uuid.New().String(),
		EventCount: len(events),
		Events:     events,
		Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
	}

	body, err := json.Marshal(batch)
	if err != nil {
		logger.Logger.Error().Err(err).Msg("failed to marshal observability event batch")
		return
	}

	// Retry logic
	var lastErr error
	for attempt := 0; attempt < f.cfg.MaxAttempts; attempt++ {
		if attempt > 0 {
			backoff := f.computeBackoff(attempt)
			select {
			case <-f.ctx.Done():
				return
			case <-time.After(backoff):
			}
		}

		err := f.doSend(cfg, body)
		if err == nil {
			// Success
			now := time.Now().UTC()
			f.lastForward.Store(&now)
			f.forwarded.Add(int64(len(events)))
			return
		}
		lastErr = err
	}

	// All attempts failed - write to dead letter queue
	if lastErr != nil {
		errStr := lastErr.Error()
		f.lastError.Store(&errStr)
		f.dropped.Add(int64(len(events)))

		// Write each event to DLQ
		for i := range events {
			if err := f.store.AddToDeadLetterQueue(context.Background(), &events[i], errStr, f.cfg.MaxAttempts); err != nil {
				logger.Logger.Error().Err(err).Str("event_type", events[i].EventType).Msg("failed to add event to dead letter queue")
			}
		}

		logger.Logger.Warn().Err(lastErr).Int("event_count", len(events)).Msg("failed to deliver observability events, added to DLQ")
	}
}

// doSend performs the actual HTTP request.
func (f *observabilityForwarder) doSend(cfg *types.ObservabilityWebhookConfig, body []byte) error {
	ctx, cancel := context.WithTimeout(f.ctx, f.cfg.HTTPTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, cfg.URL, bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("build request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", "AgentField-Observability/1.0")

	// Custom headers
	for key, value := range cfg.Headers {
		if key != "" {
			req.Header.Set(key, value)
		}
	}

	// HMAC signature
	if cfg.Secret != nil && *cfg.Secret != "" {
		req.Header.Set("X-AgentField-Signature", generateObservabilitySignature(*cfg.Secret, body))
	}

	resp, err := f.client.Do(req)
	if err != nil {
		return fmt.Errorf("http request: %w", err)
	}
	defer resp.Body.Close()

	// Read response body (limited)
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, int64(f.cfg.ResponseBodyLimit)))

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return fmt.Errorf("non-2xx response: %d", resp.StatusCode)
	}

	return nil
}

// computeBackoff calculates exponential backoff duration.
func (f *observabilityForwarder) computeBackoff(attempt int) time.Duration {
	if attempt <= 0 {
		attempt = 1
	}
	backoff := f.cfg.RetryBackoff * time.Duration(1<<uint(attempt-1))
	if backoff > f.cfg.MaxRetryBackoff {
		backoff = f.cfg.MaxRetryBackoff
	}
	return backoff
}

// Event transformers

func (f *observabilityForwarder) resolveAgentWebDID(agentNodeID string) string {
	if agentNodeID == "" || f.store == nil {
		return ""
	}
	lookup, ok := f.store.(agentWebDIDLookup)
	if !ok {
		return ""
	}
	if f.didCache != nil {
		if cached, hit := f.didCache.Get(agentNodeID); hit {
			return cached
		}
	}
	parentCtx := f.ctx
	if parentCtx == nil {
		parentCtx = context.Background()
	}
	ctx, cancel := context.WithTimeout(parentCtx, 2*time.Second)
	defer cancel()

	var did string
	if record, err := lookup.GetDIDDocumentByAgentID(ctx, agentNodeID); err == nil && record != nil && record.DID != "" {
		did = record.DID
	}
	if f.didCache != nil {
		f.didCache.Set(agentNodeID, did)
	}
	return did
}

func (f *observabilityForwarder) transformExecutionEvent(e events.ExecutionEvent) types.ObservabilityEvent {
	data := map[string]interface{}{
		"execution_id":  e.ExecutionID,
		"workflow_id":   e.WorkflowID,
		"agent_node_id": e.AgentNodeID,
		"status":        e.Status,
	}
	if payload, ok := e.Data.(map[string]interface{}); ok {
		for key, value := range payload {
			data[key] = value
		}
	} else if e.Data != nil {
		data["payload"] = e.Data
	}

	if existingTargetDID, _ := data["target_did"].(string); existingTargetDID == "" && e.AgentNodeID != "" && f.isWebhookEnabled() {
		if resolved := f.resolveAgentWebDID(e.AgentNodeID); resolved != "" {
			data["target_did"] = resolved
		}
	}

	return types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventType:   string(e.Type),
		EventSource: "execution",
		Timestamp:   e.Timestamp.UTC().Format(time.RFC3339Nano),
		Data:        data,
	}
}

func (f *observabilityForwarder) transformNodeEvent(e events.NodeEvent) types.ObservabilityEvent {
	data := map[string]interface{}{
		"node_id": e.NodeID,
		"status":  e.Status,
	}
	if e.OldStatus != nil {
		data["old_status"] = e.OldStatus
	}
	if e.NewStatus != nil {
		data["new_status"] = e.NewStatus
	}
	if e.Source != "" {
		data["source"] = e.Source
	}
	if e.Reason != "" {
		data["reason"] = e.Reason
	}
	if e.Data != nil {
		data["payload"] = e.Data
	}

	return types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventType:   string(e.Type),
		EventSource: "node",
		Timestamp:   e.Timestamp.UTC().Format(time.RFC3339Nano),
		Data:        data,
	}
}

func (f *observabilityForwarder) transformReasonerEvent(e events.ReasonerEvent) types.ObservabilityEvent {
	data := map[string]interface{}{
		"reasoner_id": e.ReasonerID,
		"node_id":     e.NodeID,
		"status":      e.Status,
	}
	if e.Data != nil {
		data["payload"] = e.Data
	}

	return types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventType:   string(e.Type),
		EventSource: "reasoner",
		Timestamp:   e.Timestamp.UTC().Format(time.RFC3339Nano),
		Data:        data,
	}
}

func (f *observabilityForwarder) transformAccessEvent(e events.AccessEvent) types.ObservabilityEvent {
	data := map[string]interface{}{
		"decision":       e.Decision,
		"policy_id":      e.PolicyID,
		"policy_name":    e.PolicyName,
		"reason":         e.Reason,
		"caller_node_id": e.CallerNodeID,
		"caller_did":     e.CallerDID,
		"target_node_id": e.TargetNodeID,
		"target_did":     e.TargetDID,
		"function":       e.Function,
		"execution_id":   e.ExecutionID,
		"workflow_id":    e.WorkflowID,
	}
	if e.FailedConstraint != nil {
		data["failed_constraint"] = map[string]interface{}{
			"param":    e.FailedConstraint.Param,
			"operator": e.FailedConstraint.Operator,
			"expected": e.FailedConstraint.Expected,
			"actual":   e.FailedConstraint.Actual,
		}
	}

	ts := e.Timestamp
	if ts.IsZero() {
		ts = time.Now().UTC()
	}
	eventType := string(e.Type)
	if eventType == "" {
		eventType = string(events.AccessDecision)
	}

	return types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventType:   eventType,
		EventSource: "access",
		Timestamp:   ts.UTC().Format(time.RFC3339Nano),
		Data:        data,
	}
}

func (f *observabilityForwarder) transformIdentityEvent(e events.IdentityEvent) types.ObservabilityEvent {
	data := map[string]interface{}{
		"node_id": e.NodeID,
	}
	switch e.Type {
	case events.AgentTagsApproved, events.AgentTagsRejected, events.AgentTagsRevoked:
		tags := e.Tags
		if tags == nil {
			tags = []string{}
		}
		data["tags"] = tags
		data["actor"] = e.Actor
		if e.Reason != "" {
			data["reason"] = e.Reason
		}
	case events.DIDRegistered:
		data["did"] = e.DID
		if e.Method != "" {
			data["method"] = e.Method
		}
	}

	ts := e.Timestamp
	if ts.IsZero() {
		ts = time.Now().UTC()
	}

	return types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventType:   string(e.Type),
		EventSource: "identity",
		Timestamp:   ts.UTC().Format(time.RFC3339Nano),
		Data:        data,
	}
}

func (f *observabilityForwarder) transformCredentialEvent(e events.CredentialEvent) types.ObservabilityEvent {
	issuedAt := e.IssuedAt
	if issuedAt.IsZero() {
		issuedAt = e.Timestamp
	}
	if issuedAt.IsZero() {
		issuedAt = time.Now().UTC()
	}

	data := map[string]interface{}{
		"vc_id":       e.VCID,
		"workflow_id": e.WorkflowID,
		"issuer_did":  e.IssuerDID,
		"subject_did": e.SubjectDID,
		"issued_at":   issuedAt.UTC().Format(time.RFC3339),
	}
	if e.ExecutionID != "" {
		data["execution_id"] = e.ExecutionID
	}

	ts := e.Timestamp
	if ts.IsZero() {
		ts = time.Now().UTC()
	}

	return types.ObservabilityEvent{
		EventID:     uuid.New().String(),
		EventType:   string(e.Type),
		EventSource: "credential",
		Timestamp:   ts.UTC().Format(time.RFC3339Nano),
		Data:        data,
	}
}

func legacyDLQEventID(rowID int64) string {
	return uuid.NewSHA1(uuid.NameSpaceOID, []byte(fmt.Sprintf("agentfield:observability:dlq:%d", rowID))).String()
}

func generateObservabilitySignature(secret string, body []byte) string {
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write(body)
	return "sha256=" + hex.EncodeToString(mac.Sum(nil))
}
