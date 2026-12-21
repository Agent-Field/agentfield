package services

import (
	"bytes"
	"container/list"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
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

// deadLetterBatchWriter is an optional capability on ObservabilityWebhookStore
// for writing a batch of dead-letter entries in a single transaction.
type deadLetterBatchWriter interface {
	AddBatchToDeadLetterQueue(ctx context.Context, events []types.ObservabilityEvent, errorMessage string, retryCount int) error
}

// deadLetterRetryStore is an optional capability on ObservabilityWebhookStore
// for recording per-row redrive rejections and querying eligible/parked counts.
type deadLetterRetryStore interface {
	RecordDeadLetterFailure(ctx context.Context, id int64, errorMessage string) error
	GetDeadLetterQueueEligible(ctx context.Context, maxRetries, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error)
	GetDeadLetterQueueEligibleCount(ctx context.Context, maxRetries int) (int64, error)
	GetDeadLetterQueueParkedCount(ctx context.Context, maxRetries int) (int64, error)
}

// webhookHTTPError carries the HTTP status code from a non-2xx webhook response
// so callers can classify transient outages vs permanent client rejections.
type webhookHTTPError struct {
	StatusCode int
}

func (e *webhookHTTPError) Error() string {
	return fmt.Sprintf("non-2xx response: %d", e.StatusCode)
}

// isRejectionError reports whether err represents a batch/payload 4xx rejection
// (such as 400, 413, 422) rather than a receiver-wide outage. Receiver-wide 4xx
// statuses (401, 403, 404, 407, 408, 429) are classified as outages alongside
// 5xx, transport errors, and timeouts so they engage failing state, fast-DLQ
// routing, single-batch recovery probes, and automatic redrive on recovery.
func isRejectionError(err error) bool {
	var httpErr *webhookHTTPError
	if !errors.As(err, &httpErr) {
		return false
	}
	code := httpErr.StatusCode
	if code < 400 || code >= 500 {
		return false
	}
	switch code {
	case http.StatusUnauthorized, // 401
		http.StatusForbidden,         // 403
		http.StatusNotFound,          // 404
		http.StatusProxyAuthRequired, // 407
		http.StatusRequestTimeout,    // 408
		http.StatusTooManyRequests:   // 429
		return false
	default:
		return true
	}
}

type didLookupCall struct {
	done chan struct{}
	did  string
}

type redriveMode int

const (
	redriveModeNone redriveMode = iota
	redriveModeProbe
	redriveModeFull
)

type redriveExecution struct {
	done    chan struct{}
	mode    redriveMode
	outcome types.ObservabilityRedriveResponse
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
	AutoRedrive           *bool                             // Automatically redrive DLQ (default: true)
	AutoRedriveInterval   time.Duration                     // Periodic sweep interval for automatic DLQ redrive (default: 60s, <0 to disable)
	AutoRedriveMaxRetries int                               // Max automatic redrive attempts beyond initial MaxAttempts before parking a row (default: 10, min: 1)
	MaxSpillSize          int                               // Max events in overflow spill buffer (default: max(QueueSize*100, 100000), <0 to disable)
	StaticConfig          *types.ObservabilityWebhookConfig // Optional config-managed webhook (takes precedence over storage)
	HTTPClient            *http.Client                      // Optional; defaults to SSRF-safe client. Override in tests only.
}

type observabilityForwarder struct {
	store    ObservabilityWebhookStore
	cfg      ObservabilityForwarderConfig
	client   *http.Client
	didCache *agentDIDCache

	// Single-flight dedupe for concurrent DID lookups on cache miss
	didLookupMu sync.Mutex
	didInFlight map[string]*didLookupCall

	// Runtime state
	mu         sync.RWMutex
	webhookCfg *types.ObservabilityWebhookConfig

	// Event collection and overflow spill buffer
	eventQueue      chan types.ObservabilityEvent
	spillMu         sync.Mutex
	spillBuf        []types.ObservabilityEvent
	spillNotify     chan struct{}
	failSpillWakeCh chan struct{}

	// Receiver outage / failing state
	failing            atomic.Bool
	reloadProbePending atomic.Bool
	failMu             sync.Mutex
	failEpoch          uint64
	failNextProbe      time.Time
	failProbeBackoff   time.Duration
	failProbeActive    bool
	failWakeCh         chan struct{}
	failEnteredCh      chan struct{}
	probeAttempts      atomic.Int64

	// Single-flight redrive coordination (shared by manual redrive, probe, and auto-redrive)
	redriveMu     sync.Mutex
	activeRedrive *redriveExecution

	// Lifecycle
	stopMu  sync.RWMutex
	stopped bool
	ctx     context.Context
	cancel  context.CancelFunc
	wg      sync.WaitGroup

	// Metrics
	forwarded    atomic.Int64
	dropped      atomic.Int64
	deadLettered atomic.Int64
	lastForward  atomic.Pointer[time.Time]
	lastError    atomic.Pointer[string]
}

// NewObservabilityForwarder creates a new observability forwarder.
func NewObservabilityForwarder(store ObservabilityWebhookStore, cfg ObservabilityForwarderConfig) ObservabilityForwarder {
	normalized := normalizeObservabilityConfig(cfg)
	client := normalized.HTTPClient
	if client == nil {
		client = NewSSRFSafeClient(normalized.HTTPTimeout)
	}
	return &observabilityForwarder{
		store:         store,
		cfg:           normalized,
		client:        client,
		didCache:      newAgentDIDCache(normalized.DIDCacheMaxSize, normalized.DIDCacheTTL),
		didInFlight:   make(map[string]*didLookupCall),
		failEnteredCh: make(chan struct{}),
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
	if result.AutoRedrive == nil {
		enabled := true
		result.AutoRedrive = &enabled
	} else {
		enabled := *result.AutoRedrive
		result.AutoRedrive = &enabled
	}
	if result.AutoRedriveInterval == 0 {
		result.AutoRedriveInterval = 60 * time.Second
	}
	if result.AutoRedriveMaxRetries < 1 {
		result.AutoRedriveMaxRetries = 10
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

	f.stopMu.Lock()
	f.stopped = false
	f.stopMu.Unlock()

	f.eventQueue = make(chan types.ObservabilityEvent, f.cfg.QueueSize)
	f.spillNotify = make(chan struct{}, 1)
	f.failSpillWakeCh = make(chan struct{}, 1)
	f.failWakeCh = make(chan struct{}, 1)
	f.failMu.Lock()
	if f.failEnteredCh == nil {
		f.failEnteredCh = make(chan struct{})
	}
	f.failProbeBackoff = f.cfg.RetryBackoff
	f.failMu.Unlock()
	f.ctx, f.cancel = context.WithCancel(ctx)

	// Start batch workers
	for i := 0; i < f.cfg.WorkerCount; i++ {
		f.wg.Add(1)
		go f.batchWorker()
	}

	// Start overflow spill worker and receiver recovery probe loop
	f.wg.Add(2)
	go f.spillWorker()
	go f.probeLoop()

	// Subscribe to event buses synchronously before spawning reader goroutines so
	// events published immediately after Start returns are never missed. Use a
	// generous subscriber buffer so bursts never overflow bus channels.
	busBufSize := f.cfg.QueueSize
	if busBufSize < 4096 {
		busBufSize = 4096
	}
	execSubID := fmt.Sprintf("observability-forwarder-execution-%s", uuid.New().String()[:8])
	execCh := events.GlobalExecutionEventBus.SubscribeWithBuffer(execSubID, busBufSize)
	nodeSubID := fmt.Sprintf("observability-forwarder-node-%s", uuid.New().String()[:8])
	nodeCh := events.GlobalNodeEventBus.SubscribeWithBuffer(nodeSubID, busBufSize)
	reasonerSubID := fmt.Sprintf("observability-forwarder-reasoner-%s", uuid.New().String()[:8])
	reasonerCh := events.GlobalReasonerEventBus.SubscribeWithBuffer(reasonerSubID, busBufSize)
	accessSubID := fmt.Sprintf("observability-forwarder-access-%s", uuid.New().String()[:8])
	accessCh := events.GlobalAccessEventBus.SubscribeWithBuffer(accessSubID, busBufSize)
	identitySubID := fmt.Sprintf("observability-forwarder-identity-%s", uuid.New().String()[:8])
	identityCh := events.GlobalIdentityEventBus.SubscribeWithBuffer(identitySubID, busBufSize)
	credentialSubID := fmt.Sprintf("observability-forwarder-credential-%s", uuid.New().String()[:8])
	credentialCh := events.GlobalCredentialEventBus.SubscribeWithBuffer(credentialSubID, busBufSize)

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

	// Periodically sweep eligible DLQ rows while healthy so rows left behind by
	// restarts, graceful shutdown flushes, or transient storage errors drain on
	// their own without waiting for a failing-to-recovered transition.
	if f.isAutoRedriveEnabled() && f.cfg.AutoRedriveInterval > 0 {
		f.wg.Add(1)
		go f.autoRedriveSweepLoop()
	}

	// Trigger automatic redrive immediately at startup if eligible rows exist.
	f.triggerAutoRedriveIfEligible()

	logger.Logger.Info().Msg("observability forwarder started")
	return nil
}

func totalBusDroppedCount() int64 {
	return events.GlobalExecutionEventBus.DroppedCount() +
		events.GlobalAccessEventBus.DroppedCount() +
		events.GlobalIdentityEventBus.DroppedCount() +
		events.GlobalCredentialEventBus.DroppedCount()
}

func (f *observabilityForwarder) isWebhookEnabled() bool {
	f.mu.RLock()
	cfg := f.webhookCfg
	f.mu.RUnlock()
	return cfg != nil && cfg.Enabled && cfg.URL != ""
}

func (f *observabilityForwarder) isAutoRedriveEnabled() bool {
	return f.cfg.AutoRedrive == nil || *f.cfg.AutoRedrive
}

func (f *observabilityForwarder) spawnBackground(fn func()) bool {
	f.stopMu.RLock()
	if f.stopped || f.ctx == nil || f.ctx.Err() != nil {
		f.stopMu.RUnlock()
		return false
	}
	f.wg.Add(1)
	f.stopMu.RUnlock()

	go func() {
		defer f.wg.Done()
		fn()
	}()
	return true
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
	f.stopMu.Lock()
	if f.cancel == nil {
		f.stopMu.Unlock()
		return nil
	}
	f.stopped = true
	cancel := f.cancel
	f.stopMu.Unlock()

	cancel()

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
		prev := f.webhookCfg
		changed := !webhookConfigsEqual(prev, cfg)
		f.webhookCfg = cfg
		f.mu.Unlock()

		if changed {
			f.applyReloadedConfig(cfg, true)
		}
		return nil
	}

	cfg, err := f.store.GetObservabilityWebhook(ctx)
	if err != nil {
		return fmt.Errorf("failed to load observability webhook config: %w", err)
	}

	f.mu.Lock()
	prev := f.webhookCfg
	changed := !webhookConfigsEqual(prev, cfg)
	f.webhookCfg = cfg
	f.mu.Unlock()

	if changed {
		f.applyReloadedConfig(cfg, false)
	}

	return nil
}

func (f *observabilityForwarder) isRunning() bool {
	f.stopMu.RLock()
	running := !f.stopped && f.ctx != nil && f.ctx.Err() == nil
	f.stopMu.RUnlock()
	return running
}

// applyReloadedConfig handles state transitions after webhookCfg changes.
// Any change to URL, headers, secret, or enabled flag that leaves the webhook
// enabled immediately probes (when failing) or redrives (when eligible DLQ rows
// exist), through the single-flight guard and without spinning.
func (f *observabilityForwarder) applyReloadedConfig(cfg *types.ObservabilityWebhookConfig, managedByConfig bool) {
	nowEnabled := cfg != nil && cfg.Enabled && cfg.URL != ""
	if !nowEnabled {
		f.reloadProbePending.Store(false)
		f.clearFailingState(false)
		if managedByConfig {
			logger.Logger.Debug().Msg("observability webhook disabled (managed by config)")
		} else {
			logger.Logger.Debug().Msg("observability webhook not configured or disabled")
		}
		return
	}

	if managedByConfig {
		logger.Logger.Info().Str("url", cfg.URL).Msg("observability webhook configured (managed by config)")
	} else {
		logger.Logger.Info().Str("url", cfg.URL).Msg("observability webhook configured")
	}

	if !f.isRunning() {
		return
	}

	hasEligible := false
	if f.isAutoRedriveEnabled() {
		checkCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		count, err := f.getEligibleDLQCount(checkCtx)
		cancel()
		hasEligible = err == nil && count > 0
	}

	f.failMu.Lock()
	wasFailing := f.failing.Load()
	if wasFailing {
		if hasEligible {
			f.failEpoch++
			f.failProbeActive = false
			f.failProbeBackoff = f.cfg.RetryBackoff
			f.failNextProbe = time.Now()
		}
	} else {
		f.failEpoch++
	}
	f.failMu.Unlock()

	if wasFailing {
		if hasEligible {
			if f.isRedriveInFlight() {
				f.reloadProbePending.Store(true)
			}
			signalNonBlocking(f.failWakeCh)
		} else {
			f.clearFailingState(false)
		}
		return
	}

	signalNonBlocking(f.failWakeCh)
	if hasEligible {
		if f.isRedriveInFlight() {
			f.reloadProbePending.Store(true)
		}
		f.triggerAutoRedriveIfEligible()
	}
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
		DeadLettered:     f.deadLettered.Load(),
		BusEventsDropped: totalBusDroppedCount(),
	}

	if f.eventQueue != nil {
		status.QueueDepth = len(f.eventQueue) + f.spillLen()
	} else {
		status.QueueDepth = f.spillLen()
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

	// Get DLQ count and parked count from storage
	if f.store != nil {
		if count, err := f.store.GetDeadLetterQueueCount(context.Background()); err == nil {
			status.DeadLetterCount = count
		}
		if parked, err := f.getParkedDLQCount(context.Background()); err == nil {
			status.DeadLetterParkedCount = parked
		}
	}

	return status
}

// Redrive attempts to resend all events in the dead letter queue.
// Manual redrive and automatic background redrive share a single-flight guard:
// if a redrive is already running, this call joins it and returns its result
// (or returns early if ctx is cancelled).
func (f *observabilityForwarder) Redrive(ctx context.Context) types.ObservabilityRedriveResponse {
	for {
		f.redriveMu.Lock()
		if f.activeRedrive != nil {
			run := f.activeRedrive
			f.redriveMu.Unlock()

			select {
			case <-run.done:
				// run.mode and run.outcome are written before run.done is closed.
				if run.mode == redriveModeFull {
					return run.outcome
				}
				// A single-batch recovery probe finished without upgrading to a full
				// redrive; loop to start the requested manual redrive.
				continue
			case <-ctx.Done():
				return types.ObservabilityRedriveResponse{
					Success: false,
					Message: "redrive cancelled",
				}
			}
		}

		f.mu.RLock()
		cfg := f.webhookCfg
		f.mu.RUnlock()

		if cfg == nil || !cfg.Enabled || cfg.URL == "" {
			f.redriveMu.Unlock()
			return types.ObservabilityRedriveResponse{
				Success: false,
				Message: "webhook not configured or disabled",
			}
		}

		run := &redriveExecution{
			done: make(chan struct{}),
			mode: redriveModeFull,
		}
		f.activeRedrive = run
		f.redriveMu.Unlock()

		resp, rejectedCount := f.runManualRedrive(ctx, cfg)
		f.finishRedrive(run, resp)
		if resp.Processed > 0 && !f.failing.Load() && f.isAutoRedriveEnabled() && f.hasMoreEligibleThan(rejectedCount) {
			f.triggerAutoRedriveIfEligible()
		}
		return resp
	}
}

func (f *observabilityForwarder) finishRedrive(run *redriveExecution, outcome types.ObservabilityRedriveResponse) {
	run.outcome = outcome
	f.redriveMu.Lock()
	if f.activeRedrive == run {
		f.activeRedrive = nil
	}
	f.redriveMu.Unlock()
	close(run.done)

	if f.reloadProbePending.Swap(false) && f.isRunning() && f.isWebhookEnabled() && f.isAutoRedriveEnabled() {
		if f.failing.Load() {
			f.failMu.Lock()
			if f.failing.Load() {
				f.failProbeBackoff = f.cfg.RetryBackoff
				f.failNextProbe = time.Now()
			}
			f.failMu.Unlock()
			signalNonBlocking(f.failWakeCh)
		} else {
			f.triggerAutoRedriveIfEligible()
		}
	}
}

func (f *observabilityForwarder) isRedriveInFlight() bool {
	f.redriveMu.Lock()
	active := f.activeRedrive != nil
	f.redriveMu.Unlock()
	return active
}

func entryToObservabilityEvent(entry types.ObservabilityDeadLetterEntry) types.ObservabilityEvent {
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
	return event
}

func (f *observabilityForwarder) recordDLQFailure(id int64, errMsg string) {
	if f.store == nil {
		return
	}
	retryStore, ok := f.store.(deadLetterRetryStore)
	if !ok {
		return
	}
	updCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := retryStore.RecordDeadLetterFailure(updCtx, id, errMsg); err != nil {
		logger.Logger.Error().Err(err).Int64("dlq_id", id).Msg("failed to record dead-letter failure")
	}
}

// autoRedriveParkThreshold returns the retry_count at which automatic redrive
// parks a row. Outage rows written after exhausting initial live delivery
// attempts start at retry_count == MaxAttempts, so adding MaxAttempts guarantees
// every row gets at least AutoRedriveMaxRetries automatic redrive attempts.
func (f *observabilityForwarder) autoRedriveParkThreshold() int {
	return f.cfg.MaxAttempts + f.cfg.AutoRedriveMaxRetries
}

func (f *observabilityForwarder) getEligibleDLQEntries(ctx context.Context, limit, offset int) ([]types.ObservabilityDeadLetterEntry, error) {
	if f.store == nil {
		return nil, nil
	}
	threshold := f.autoRedriveParkThreshold()
	if retryStore, ok := f.store.(deadLetterRetryStore); ok {
		return retryStore.GetDeadLetterQueueEligible(ctx, threshold, limit, offset)
	}
	// Fallback for stores without deadLetterRetryStore: filter in memory.
	var result []types.ObservabilityDeadLetterEntry
	skipped := 0
	scanOffset := 0
	const scanPage = 100
	for len(result) < limit {
		page, err := f.store.GetDeadLetterQueue(ctx, scanPage, scanOffset)
		if err != nil {
			return nil, err
		}
		if len(page) == 0 {
			break
		}
		scanOffset += len(page)
		for _, entry := range page {
			if entry.RetryCount >= threshold {
				continue
			}
			if skipped < offset {
				skipped++
				continue
			}
			result = append(result, entry)
			if len(result) >= limit {
				break
			}
		}
		if len(page) < scanPage {
			break
		}
	}
	return result, nil
}

func (f *observabilityForwarder) getEligibleDLQCount(ctx context.Context) (int64, error) {
	if f.store == nil {
		return 0, nil
	}
	threshold := f.autoRedriveParkThreshold()
	if retryStore, ok := f.store.(deadLetterRetryStore); ok {
		return retryStore.GetDeadLetterQueueEligibleCount(ctx, threshold)
	}
	var count int64
	scanOffset := 0
	const scanPage = 100
	for {
		page, err := f.store.GetDeadLetterQueue(ctx, scanPage, scanOffset)
		if err != nil {
			return 0, err
		}
		if len(page) == 0 {
			break
		}
		scanOffset += len(page)
		for _, entry := range page {
			if entry.RetryCount < threshold {
				count++
			}
		}
		if len(page) < scanPage {
			break
		}
	}
	return count, nil
}

func (f *observabilityForwarder) getParkedDLQCount(ctx context.Context) (int64, error) {
	if f.store == nil {
		return 0, nil
	}
	threshold := f.autoRedriveParkThreshold()
	if retryStore, ok := f.store.(deadLetterRetryStore); ok {
		return retryStore.GetDeadLetterQueueParkedCount(ctx, threshold)
	}
	var count int64
	scanOffset := 0
	const scanPage = 100
	for {
		page, err := f.store.GetDeadLetterQueue(ctx, scanPage, scanOffset)
		if err != nil {
			return 0, err
		}
		if len(page) == 0 {
			break
		}
		scanOffset += len(page)
		for _, entry := range page {
			if entry.RetryCount >= threshold {
				count++
			}
		}
		if len(page) < scanPage {
			break
		}
	}
	return count, nil
}

func (f *observabilityForwarder) hasMoreEligibleThan(threshold int) bool {
	checkCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	count, err := f.getEligibleDLQCount(checkCtx)
	return err == nil && count > int64(threshold)
}

// runManualRedrive attempts every row in the dead-letter queue (including rows
// parked past AutoRedriveMaxRetries). Delivered rows are deleted after each
// page so offset advances only past rows that remained in the queue.
// Rejected rows (4xx other than receiver-wide 401/403/404/407/408/429) have retry_count incremented and their
// error saved, and the redrive continues with the next rows. Outage errors stop
// the redrive and enter failing state. After a healthy pass that makes progress,
// another pass runs so rows added concurrently during the redrive are delivered
// instead of stranded; the loop stops once a pass makes no progress or the DLQ
// is empty.
func (f *observabilityForwarder) runManualRedrive(ctx context.Context, cfg *types.ObservabilityWebhookConfig) (types.ObservabilityRedriveResponse, int) {
	runCtx, cancel := f.combineWithLifecycleCtx(ctx)
	defer cancel()

	var totalProcessed, totalFailed int
	rejectedInRun := make(map[int64]struct{})
	const pageSize = 100

	for {
		passProcessed := 0
		seenInPass := make(map[int64]struct{})
		offset := 0
		outageStopped := false
		var outageErr error

		for {
			entries, err := f.store.GetDeadLetterQueue(runCtx, pageSize, offset)
			if err != nil {
				return types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   fmt.Sprintf("failed to read dead letter queue: %v", err),
					Processed: totalProcessed,
					Failed:    totalFailed,
				}, len(rejectedInRun)
			}

			if len(entries) == 0 {
				break
			}

			successfulIDs := make([]int64, 0, len(entries))
			keptInPage := 0
			cancelled := false

			for _, entry := range entries {
				if _, alreadyRejected := rejectedInRun[entry.ID]; alreadyRejected {
					keptInPage++
					continue
				}
				if _, seen := seenInPass[entry.ID]; seen {
					keptInPage++
					continue
				}
				seenInPass[entry.ID] = struct{}{}

				event := entryToObservabilityEvent(entry)

				// Create a single-event batch
				batch := types.ObservabilityEventBatch{
					BatchID:    uuid.New().String(),
					EventCount: 1,
					Events:     []types.ObservabilityEvent{event},
					Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
				}

				body, err := json.Marshal(batch)
				if err != nil {
					totalFailed++
					keptInPage++
					rejectedInRun[entry.ID] = struct{}{}
					f.recordDLQFailure(entry.ID, fmt.Sprintf("marshal event: %v", err))
					continue
				}

				epoch := f.currentFailEpoch()
				var sendErr error
				for attempt := 0; attempt < f.cfg.MaxAttempts; attempt++ {
					if attempt > 0 {
						backoff := f.computeBackoff(attempt)
						select {
						case <-runCtx.Done():
							cancelled = true
						case <-time.After(backoff):
						}
						if cancelled {
							break
						}
					}

					if runCtx.Err() != nil {
						cancelled = true
						break
					}

					sendErr = f.doSend(runCtx, cfg, body)
					if sendErr == nil || isRejectionError(sendErr) {
						break
					}
				}

				if cancelled {
					break
				}

				if sendErr == nil {
					passProcessed++
					totalProcessed++
					successfulIDs = append(successfulIDs, entry.ID)
					f.forwarded.Add(1)
					now := time.Now().UTC()
					f.lastForward.Store(&now)
					continue
				}

				if isRejectionError(sendErr) {
					totalFailed++
					keptInPage++
					rejectedInRun[entry.ID] = struct{}{}
					errStr := sendErr.Error()
					f.lastError.Store(&errStr)
					f.recordDLQFailure(entry.ID, errStr)
					logger.Logger.Warn().Err(sendErr).Int64("dlq_id", entry.ID).Msg("manual redrive event rejected by receiver; leaving in DLQ")
					continue
				}

				// Outage error: stop the redrive and mark the receiver as failing.
				totalFailed++
				keptInPage++
				outageStopped = true
				outageErr = sendErr
				f.enterFailingState(epoch, sendErr)
				logger.Logger.Warn().Err(sendErr).Int64("dlq_id", entry.ID).Msg("manual redrive stopped after receiver outage")
				break
			}

			// Delete successfully processed entries before advancing offset or returning.
			if len(successfulIDs) > 0 {
				delCtx, delCancel := context.WithTimeout(context.Background(), 5*time.Second)
				if err := f.store.DeleteFromDeadLetterQueue(delCtx, successfulIDs); err != nil {
					logger.Logger.Error().Err(err).Int("count", len(successfulIDs)).Msg("failed to delete redriven entries from DLQ")
					keptInPage += len(successfulIDs)
				}
				delCancel()
			}

			if cancelled {
				return types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   "redrive cancelled",
					Processed: totalProcessed,
					Failed:    totalFailed,
				}, len(rejectedInRun)
			}

			if outageStopped {
				return types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   fmt.Sprintf("redrove %d events, %d failed (receiver outage: %v)", totalProcessed, totalFailed, outageErr),
					Processed: totalProcessed,
					Failed:    totalFailed,
				}, len(rejectedInRun)
			}

			// Advance offset only past rows that remained in the DLQ.
			offset += keptInPage
		}

		// Stop once a pass makes no progress (empty DLQ or only rejected rows left).
		if passProcessed == 0 {
			break
		}
	}

	if totalProcessed > 0 || len(rejectedInRun) > 0 {
		f.clearFailingState(false)
	}

	message := fmt.Sprintf("redrove %d events", totalProcessed)
	if totalFailed > 0 {
		message = fmt.Sprintf("redrove %d events, %d failed", totalProcessed, totalFailed)
	}

	return types.ObservabilityRedriveResponse{
		Success:   totalFailed == 0,
		Message:   message,
		Processed: totalProcessed,
		Failed:    totalFailed,
	}, len(rejectedInRun)
}

func (f *observabilityForwarder) combineWithLifecycleCtx(ctx context.Context) (context.Context, context.CancelFunc) {
	if f.ctx == nil {
		return context.WithCancel(ctx)
	}
	runCtx, cancel := context.WithCancel(ctx)
	stop := context.AfterFunc(f.ctx, cancel)
	return runCtx, func() {
		stop()
		cancel()
	}
}

// triggerAutoRedriveIfEligible starts a background DLQ redrive if automatic
// redrive is enabled, the webhook is enabled, the receiver is not failing, no
// redrive is currently running, and at least one eligible row exists in the DLQ.
func (f *observabilityForwarder) triggerAutoRedriveIfEligible() {
	if !f.isAutoRedriveEnabled() || !f.isWebhookEnabled() || f.failing.Load() {
		return
	}
	f.stopMu.RLock()
	running := !f.stopped && f.ctx != nil && f.ctx.Err() == nil
	f.stopMu.RUnlock()
	if !running || f.isRedriveInFlight() {
		return
	}

	checkCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	count, err := f.getEligibleDLQCount(checkCtx)
	cancel()
	if err != nil || count == 0 {
		return
	}

	f.triggerAutoRedrive()
}

// autoRedriveSweepLoop periodically checks for eligible DLQ rows while the
// receiver is not failing and triggers automatic redrive through the
// single-flight guard.
func (f *observabilityForwarder) autoRedriveSweepLoop() {
	defer f.wg.Done()

	ticker := time.NewTicker(f.cfg.AutoRedriveInterval)
	defer ticker.Stop()

	for {
		select {
		case <-f.ctx.Done():
			return
		case <-ticker.C:
			f.triggerAutoRedriveIfEligible()
		}
	}
}

// triggerAutoRedrive starts a background DLQ redrive if automatic redrive is
// enabled and no redrive is currently running.
func (f *observabilityForwarder) triggerAutoRedrive() {
	if !f.isAutoRedriveEnabled() || !f.isWebhookEnabled() {
		return
	}

	f.redriveMu.Lock()
	if f.activeRedrive != nil {
		f.redriveMu.Unlock()
		return
	}
	run := &redriveExecution{
		done: make(chan struct{}),
		mode: redriveModeFull,
	}
	f.activeRedrive = run
	f.redriveMu.Unlock()

	started := f.spawnBackground(func() {
		resp, rejectedCount := f.drainDLQForAutoRedrive(0, nil)
		f.finishRedrive(run, resp)
		if resp.Processed > 0 && !f.failing.Load() && (f.ctx == nil || f.ctx.Err() == nil) && f.isAutoRedriveEnabled() && f.hasMoreEligibleThan(rejectedCount) {
			f.triggerAutoRedriveIfEligible()
		}
	})
	if !started {
		f.finishRedrive(run, types.ObservabilityRedriveResponse{
			Success: false,
			Message: "redrive cancelled",
		})
	}
}

type dlqChunkResult struct {
	delivered    int
	rejectedIDs  []int64
	keptEligible int
	outageErr    error
	delErr       error
	cancelled    bool
}

// deliverDLQChunk attempts to send a chunk of DLQ entries as a batch.
// On a 4xx rejection (other than receiver-wide 401/403/404/407/408/429), it halves the chunk to isolate the
// rejected row(s), delivers and deletes the accepted rows, increments
// retry_count and saves the error on rejected rows, and never enters failing
// state. On an outage error after MaxAttempts, it enters failing state and
// returns outageErr so the caller pauses redrive.
func (f *observabilityForwarder) deliverDLQChunk(cfg *types.ObservabilityWebhookConfig, entries []types.ObservabilityDeadLetterEntry) dlqChunkResult {
	if len(entries) == 0 {
		return dlqChunkResult{}
	}
	if f.ctx == nil || f.ctx.Err() != nil {
		return dlqChunkResult{cancelled: true}
	}
	if f.failing.Load() {
		return dlqChunkResult{outageErr: errors.New(f.lastErrorString("webhook receiver failing"))}
	}

	batchEvents := make([]types.ObservabilityEvent, len(entries))
	chunkIDs := make([]int64, len(entries))
	for i, entry := range entries {
		batchEvents[i] = entryToObservabilityEvent(entry)
		chunkIDs[i] = entry.ID
	}

	batch := types.ObservabilityEventBatch{
		BatchID:    uuid.New().String(),
		EventCount: len(batchEvents),
		Events:     batchEvents,
		Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
	}
	body, err := json.Marshal(batch)
	if err != nil {
		if len(entries) > 1 {
			return f.splitAndDeliverDLQChunk(cfg, entries)
		}
		errMsg := fmt.Sprintf("marshal event: %v", err)
		f.recordDLQFailure(entries[0].ID, errMsg)
		kept := 0
		if entries[0].RetryCount+1 < f.autoRedriveParkThreshold() {
			kept = 1
		}
		return dlqChunkResult{
			rejectedIDs:  []int64{entries[0].ID},
			keptEligible: kept,
		}
	}

	var sendErr error
	epoch := f.currentFailEpoch()
	failCh := f.failingNotifyCh()
	for attempt := 0; attempt < f.cfg.MaxAttempts; attempt++ {
		if attempt > 0 {
			backoff := f.computeBackoff(attempt)
			select {
			case <-f.ctx.Done():
				return dlqChunkResult{cancelled: true}
			case <-failCh:
				return dlqChunkResult{outageErr: errors.New(f.lastErrorString("webhook receiver failing"))}
			case <-time.After(backoff):
			}
		}
		if f.ctx.Err() != nil {
			return dlqChunkResult{cancelled: true}
		}
		sendErr = f.doSend(f.ctx, cfg, body)
		if sendErr == nil || isRejectionError(sendErr) {
			break
		}
	}

	if sendErr == nil {
		delCtx, delCancel := context.WithTimeout(context.Background(), 5*time.Second)
		delErr := f.store.DeleteFromDeadLetterQueue(delCtx, chunkIDs)
		delCancel()
		if delErr != nil {
			logger.Logger.Error().Err(delErr).Int("count", len(chunkIDs)).Msg("failed to delete auto-redriven entries from DLQ")
			return dlqChunkResult{delErr: delErr}
		}
		f.forwarded.Add(int64(len(entries)))
		now := time.Now().UTC()
		f.lastForward.Store(&now)
		return dlqChunkResult{delivered: len(entries)}
	}

	if isRejectionError(sendErr) {
		errStr := sendErr.Error()
		f.lastError.Store(&errStr)
		if len(entries) == 1 {
			f.recordDLQFailure(entries[0].ID, errStr)
			logger.Logger.Warn().Err(sendErr).Int64("dlq_id", entries[0].ID).Msg("automatic redrive event rejected by receiver; leaving in DLQ")
			kept := 0
			if entries[0].RetryCount+1 < f.autoRedriveParkThreshold() {
				kept = 1
			}
			return dlqChunkResult{
				rejectedIDs:  []int64{entries[0].ID},
				keptEligible: kept,
			}
		}
		return f.splitAndDeliverDLQChunk(cfg, entries)
	}

	f.enterFailingState(epoch, sendErr)
	logger.Logger.Warn().Err(sendErr).Int("batch_size", len(entries)).Msg("automatic DLQ redrive paused after receiver failure")
	return dlqChunkResult{outageErr: sendErr}
}

func (f *observabilityForwarder) splitAndDeliverDLQChunk(cfg *types.ObservabilityWebhookConfig, entries []types.ObservabilityDeadLetterEntry) dlqChunkResult {
	mid := len(entries) / 2
	left := f.deliverDLQChunk(cfg, entries[:mid])
	if left.cancelled || left.outageErr != nil || left.delErr != nil {
		return left
	}
	right := f.deliverDLQChunk(cfg, entries[mid:])
	return dlqChunkResult{
		delivered:    left.delivered + right.delivered,
		rejectedIDs:  append(left.rejectedIDs, right.rejectedIDs...),
		keptEligible: left.keptEligible + right.keptEligible,
		outageErr:    right.outageErr,
		delErr:       right.delErr,
		cancelled:    right.cancelled,
	}
}

// drainDLQForAutoRedrive drains eligible dead-letter queue rows (retry_count <
// AutoRedriveMaxRetries) oldest-first in batches of f.cfg.BatchSize, preserving
// stable event IDs and using the forwarder's retry rules. Rejected rows have
// retry_count incremented and their error saved without aborting the redrive or
// entering failing state. Outage errors re-enter failing state and pause the
// redrive until the next recovery. When a pass makes progress with the receiver
// healthy, another pass runs so rows added during the pass are not stranded.
func (f *observabilityForwarder) drainDLQForAutoRedrive(initialProcessed int, initialRejected map[int64]struct{}) (types.ObservabilityRedriveResponse, int) {
	processed := initialProcessed
	rejectedInRun := make(map[int64]struct{}, len(initialRejected))
	for id := range initialRejected {
		rejectedInRun[id] = struct{}{}
	}
	failed := len(rejectedInRun)

	const pageSize = 100
	batchSize := f.cfg.BatchSize
	if batchSize <= 0 {
		batchSize = 10
	}

	for {
		passDelivered := 0
		seenInPass := make(map[int64]struct{})
		offset := 0

		for {
			if f.ctx == nil || f.ctx.Err() != nil {
				return types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   "redrive cancelled",
					Processed: processed,
					Failed:    failed,
				}, len(rejectedInRun)
			}
			if f.failing.Load() {
				return types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   "receiver failing; paused automatic redrive",
					Processed: processed,
					Failed:    failed,
				}, len(rejectedInRun)
			}

			f.mu.RLock()
			cfg := f.webhookCfg
			f.mu.RUnlock()
			if cfg == nil || !cfg.Enabled || cfg.URL == "" {
				return types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   "webhook not configured or disabled",
					Processed: processed,
					Failed:    failed,
				}, len(rejectedInRun)
			}

			entries, err := f.getEligibleDLQEntries(f.ctx, pageSize, offset)
			if err != nil {
				return types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   fmt.Sprintf("failed to read dead letter queue: %v", err),
					Processed: processed,
					Failed:    failed,
				}, len(rejectedInRun)
			}
			if len(entries) == 0 {
				break
			}

			keptInPage := 0
			pending := make([]types.ObservabilityDeadLetterEntry, 0, len(entries))
			for _, entry := range entries {
				if _, alreadyRejected := rejectedInRun[entry.ID]; alreadyRejected {
					keptInPage++
					continue
				}
				if _, seen := seenInPass[entry.ID]; seen {
					keptInPage++
					continue
				}
				seenInPass[entry.ID] = struct{}{}
				pending = append(pending, entry)
			}

			for start := 0; start < len(pending); start += batchSize {
				end := start + batchSize
				if end > len(pending) {
					end = len(pending)
				}
				chunk := pending[start:end]

				f.mu.RLock()
				cfg = f.webhookCfg
				f.mu.RUnlock()
				if cfg == nil || !cfg.Enabled || cfg.URL == "" {
					return types.ObservabilityRedriveResponse{
						Success:   false,
						Message:   "webhook not configured or disabled",
						Processed: processed,
						Failed:    failed,
					}, len(rejectedInRun)
				}

				res := f.deliverDLQChunk(cfg, chunk)
				processed += res.delivered
				passDelivered += res.delivered
				keptInPage += res.keptEligible
				for _, id := range res.rejectedIDs {
					if _, exists := rejectedInRun[id]; !exists {
						rejectedInRun[id] = struct{}{}
						failed++
					}
				}

				if res.cancelled {
					return types.ObservabilityRedriveResponse{
						Success:   false,
						Message:   "redrive cancelled",
						Processed: processed,
						Failed:    failed,
					}, len(rejectedInRun)
				}
				if res.outageErr != nil {
					return types.ObservabilityRedriveResponse{
						Success:   false,
						Message:   fmt.Sprintf("redrove %d events, paused after failure: %v", processed, res.outageErr),
						Processed: processed,
						Failed:    failed + len(chunk) - res.delivered - len(res.rejectedIDs),
					}, len(rejectedInRun)
				}
				if res.delErr != nil {
					return types.ObservabilityRedriveResponse{
						Success:   false,
						Message:   fmt.Sprintf("failed to delete redriven entries from DLQ: %v", res.delErr),
						Processed: processed,
						Failed:    failed,
					}, len(rejectedInRun)
				}
			}

			offset += keptInPage
		}

		if passDelivered == 0 {
			message := fmt.Sprintf("redrove %d events", processed)
			if failed > 0 {
				message = fmt.Sprintf("redrove %d events, %d rejected", processed, failed)
			}
			return types.ObservabilityRedriveResponse{
				Success:   failed == 0,
				Message:   message,
				Processed: processed,
				Failed:    failed,
			}, len(rejectedInRun)
		}
	}
}

// Failing state & recovery probing helpers

func (f *observabilityForwarder) currentFailEpoch() uint64 {
	f.failMu.Lock()
	epoch := f.failEpoch
	f.failMu.Unlock()
	return epoch
}

func (f *observabilityForwarder) failingNotifyCh() <-chan struct{} {
	f.failMu.Lock()
	if f.failEnteredCh == nil {
		f.failEnteredCh = make(chan struct{})
	}
	ch := f.failEnteredCh
	f.failMu.Unlock()
	return ch
}

func (f *observabilityForwarder) enterFailingState(epoch uint64, err error) {
	if !f.isWebhookEnabled() {
		return
	}

	f.failMu.Lock()
	if epoch != f.failEpoch {
		f.failMu.Unlock()
		return
	}
	if err != nil {
		errStr := err.Error()
		f.lastError.Store(&errStr)
	}
	alreadyFailing := f.failing.Load()
	if !alreadyFailing {
		f.failing.Store(true)
		f.failProbeBackoff = f.cfg.RetryBackoff
		f.failNextProbe = time.Now().Add(f.failProbeBackoff)
		if f.failEnteredCh != nil {
			close(f.failEnteredCh)
		}
	}
	f.failMu.Unlock()

	if !alreadyFailing {
		signalNonBlocking(f.failWakeCh)
		signalNonBlocking(f.failSpillWakeCh)
		logger.Logger.Warn().Err(err).Msg("observability webhook receiver entered failing state; routing events directly to DLQ")
	}
}

func (f *observabilityForwarder) recordProbeFailure(probeEpoch uint64, err error) {
	enabled := f.isWebhookEnabled()

	f.failMu.Lock()
	if probeEpoch != f.failEpoch || !enabled {
		// Config changed, webhook was disabled, or failing state was already
		// cleared while this probe was in flight: never re-enter failing state
		// or clobber backoff/probe state belonging to a newer epoch.
		if !enabled {
			f.failProbeActive = false
		}
		f.failMu.Unlock()
		signalNonBlocking(f.failWakeCh)
		return
	}
	f.failProbeActive = false
	if err != nil {
		errStr := err.Error()
		f.lastError.Store(&errStr)
	}
	wasFailing := f.failing.Swap(true)
	if !wasFailing {
		f.failProbeBackoff = f.cfg.RetryBackoff
		if f.failEnteredCh != nil {
			close(f.failEnteredCh)
		}
	} else {
		f.failProbeBackoff *= 2
		if f.failProbeBackoff <= 0 {
			f.failProbeBackoff = f.cfg.RetryBackoff
		}
		if f.failProbeBackoff > f.cfg.MaxRetryBackoff {
			f.failProbeBackoff = f.cfg.MaxRetryBackoff
		}
	}
	f.failNextProbe = time.Now().Add(f.failProbeBackoff)
	f.failMu.Unlock()

	signalNonBlocking(f.failWakeCh)
}

func (f *observabilityForwarder) deferNextProbe() {
	f.failMu.Lock()
	if f.failing.Load() {
		backoff := f.failProbeBackoff
		if backoff <= 0 {
			backoff = f.cfg.RetryBackoff
		}
		if backoff <= 0 {
			backoff = time.Second
		}
		f.failNextProbe = time.Now().Add(backoff)
	}
	f.failMu.Unlock()
}

func (f *observabilityForwarder) clearFailingState(triggerRedrive bool) {
	f.failMu.Lock()
	wasFailing := f.failing.Swap(false)
	f.failEpoch++
	f.failProbeActive = false
	f.failProbeBackoff = f.cfg.RetryBackoff
	f.failNextProbe = time.Time{}
	if wasFailing {
		f.failEnteredCh = make(chan struct{})
	}
	f.failMu.Unlock()

	// Always wake probeLoop so any pending timer is stopped promptly when
	// failing state clears or webhook config is disabled/changed.
	signalNonBlocking(f.failWakeCh)

	if wasFailing {
		logger.Logger.Info().Msg("observability webhook receiver recovered")
		if triggerRedrive && f.isAutoRedriveEnabled() {
			f.triggerAutoRedriveIfEligible()
		}
	}
}

func (f *observabilityForwarder) tryClaimLiveProbe() (uint64, bool) {
	if f.isRedriveInFlight() {
		return 0, false
	}
	f.failMu.Lock()
	defer f.failMu.Unlock()
	if !f.failing.Load() || f.failProbeActive || time.Now().Before(f.failNextProbe) {
		return 0, false
	}
	f.failProbeActive = true
	return f.failEpoch, true
}

func (f *observabilityForwarder) isLiveProbeActive() bool {
	f.failMu.Lock()
	active := f.failProbeActive
	f.failMu.Unlock()
	return active
}

func (f *observabilityForwarder) probeLoop() {
	defer f.wg.Done()

	var timer *time.Timer
	stopTimer := func() {
		if timer != nil {
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
			timer = nil
		}
	}
	defer stopTimer()

	for {
		if f.ctx.Err() != nil {
			return
		}

		webhookEnabled := f.isWebhookEnabled()
		f.failMu.Lock()
		isFailing := f.failing.Load()
		nextProbe := f.failNextProbe
		f.failMu.Unlock()

		if !isFailing || !f.isAutoRedriveEnabled() || !webhookEnabled {
			stopTimer()
			select {
			case <-f.ctx.Done():
				return
			case <-f.failWakeCh:
			}
			continue
		}

		wait := time.Until(nextProbe)
		if wait <= 0 {
			f.probeWithDLQ()
			continue
		}

		stopTimer()
		timer = time.NewTimer(wait)
		select {
		case <-f.ctx.Done():
			return
		case <-f.failWakeCh:
		case <-timer.C:
			timer = nil
			f.probeWithDLQ()
		}
	}
}

func (f *observabilityForwarder) probeWithDLQ() {
	f.probeAttempts.Add(1)

	scheduledNext := false
	defer func() {
		// Guarantee that every exit path from probeWithDLQ either leaves
		// failing=false / ctx cancelled or pushes failNextProbe forward by
		// backoff, so probeLoop can never busy-spin.
		if !scheduledNext && f.ctx != nil && f.ctx.Err() == nil && f.failing.Load() {
			f.deferNextProbe()
		}
	}()

	if f.ctx == nil || f.ctx.Err() != nil {
		return
	}
	if !f.failing.Load() || !f.isAutoRedriveEnabled() || !f.isWebhookEnabled() {
		return
	}
	if f.isLiveProbeActive() {
		return
	}

	f.mu.RLock()
	cfg := f.webhookCfg
	f.mu.RUnlock()
	if cfg == nil || !cfg.Enabled || cfg.URL == "" {
		return
	}

	epoch := f.currentFailEpoch()

	f.redriveMu.Lock()
	if f.activeRedrive != nil {
		f.redriveMu.Unlock()
		return
	}
	run := &redriveExecution{
		done: make(chan struct{}),
		mode: redriveModeProbe,
	}
	f.activeRedrive = run
	f.redriveMu.Unlock()

	batchSize := f.cfg.BatchSize
	if batchSize <= 0 {
		batchSize = 10
	}

	entries, err := f.getEligibleDLQEntries(f.ctx, batchSize, 0)
	if err != nil || len(entries) == 0 {
		f.finishRedrive(run, types.ObservabilityRedriveResponse{
			Success: err == nil,
			Message: "no eligible dead-letter entries to probe",
		})
		return
	}

	batchEvents := make([]types.ObservabilityEvent, len(entries))
	entryIDs := make([]int64, len(entries))
	for i, entry := range entries {
		batchEvents[i] = entryToObservabilityEvent(entry)
		entryIDs[i] = entry.ID
	}

	batch := types.ObservabilityEventBatch{
		BatchID:    uuid.New().String(),
		EventCount: len(batchEvents),
		Events:     batchEvents,
		Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
	}
	body, err := json.Marshal(batch)
	if err != nil {
		f.finishRedrive(run, types.ObservabilityRedriveResponse{
			Success: false,
			Message: fmt.Sprintf("failed to marshal probe batch: %v", err),
		})
		return
	}

	if sendErr := f.doSend(f.ctx, cfg, body); sendErr != nil {
		if isRejectionError(sendErr) {
			// A 4xx rejection proves the receiver is reachable again; it is a
			// property of the batch rather than an outage. Upgrade to full
			// redrive, clear failing state, isolate the rejected row(s), and
			// drain the remaining eligible DLQ.
			errStr := sendErr.Error()
			f.lastError.Store(&errStr)

			f.redriveMu.Lock()
			run.mode = redriveModeFull
			f.redriveMu.Unlock()

			scheduledNext = true
			f.clearFailingState(false)

			var res dlqChunkResult
			if len(entries) == 1 {
				f.recordDLQFailure(entries[0].ID, errStr)
				res = dlqChunkResult{rejectedIDs: []int64{entries[0].ID}}
			} else {
				res = f.splitAndDeliverDLQChunk(cfg, entries)
			}

			rejected := make(map[int64]struct{}, len(res.rejectedIDs))
			for _, id := range res.rejectedIDs {
				rejected[id] = struct{}{}
			}
			if res.cancelled {
				f.finishRedrive(run, types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   "redrive cancelled",
					Processed: res.delivered,
					Failed:    len(rejected),
				})
				return
			}
			if res.outageErr != nil {
				f.finishRedrive(run, types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   fmt.Sprintf("redrove %d events, paused after failure: %v", res.delivered, res.outageErr),
					Processed: res.delivered,
					Failed:    len(entries) - res.delivered,
				})
				return
			}
			if res.delErr != nil {
				f.finishRedrive(run, types.ObservabilityRedriveResponse{
					Success:   false,
					Message:   fmt.Sprintf("failed to delete redriven entries from DLQ: %v", res.delErr),
					Processed: res.delivered,
					Failed:    len(rejected),
				})
				return
			}

			resp, rejectedCount := f.drainDLQForAutoRedrive(res.delivered, rejected)
			f.finishRedrive(run, resp)
			if resp.Processed > 0 && !f.failing.Load() && f.ctx.Err() == nil && f.isAutoRedriveEnabled() && f.hasMoreEligibleThan(rejectedCount) {
				f.triggerAutoRedriveIfEligible()
			}
			return
		}

		scheduledNext = true
		f.recordProbeFailure(epoch, sendErr)
		f.finishRedrive(run, types.ObservabilityRedriveResponse{
			Success: false,
			Message: fmt.Sprintf("probe failed: %v", sendErr),
		})
		return
	}

	// Probe succeeded: delete delivered probe rows immediately, upgrade to a full
	// auto-redrive without releasing the single-flight guard, clear failing state,
	// and drain the rest of the DLQ.
	delCtx, delCancel := context.WithTimeout(context.Background(), 5*time.Second)
	delErr := f.store.DeleteFromDeadLetterQueue(delCtx, entryIDs)
	delCancel()
	if delErr != nil {
		logger.Logger.Error().Err(delErr).Int("count", len(entryIDs)).Msg("failed to delete probed entries from DLQ")
		scheduledNext = true
		f.clearFailingState(false)
		f.finishRedrive(run, types.ObservabilityRedriveResponse{
			Success: false,
			Message: fmt.Sprintf("failed to delete probed entries from DLQ: %v", delErr),
		})
		return
	}

	f.forwarded.Add(int64(len(entries)))
	now := time.Now().UTC()
	f.lastForward.Store(&now)

	f.redriveMu.Lock()
	run.mode = redriveModeFull
	f.redriveMu.Unlock()

	scheduledNext = true
	f.clearFailingState(false)
	resp, rejectedCount := f.drainDLQForAutoRedrive(len(entries), nil)
	f.finishRedrive(run, resp)
	if resp.Processed > 0 && !f.failing.Load() && f.ctx.Err() == nil && f.isAutoRedriveEnabled() && f.hasMoreEligibleThan(rejectedCount) {
		f.triggerAutoRedriveIfEligible()
	}
}

func signalNonBlocking(ch chan struct{}) {
	if ch == nil {
		return
	}
	select {
	case ch <- struct{}{}:
	default:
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
			if !f.isWebhookEnabled() {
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
			if !f.isWebhookEnabled() {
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
			if !f.isWebhookEnabled() {
				continue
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
			if !f.isWebhookEnabled() {
				continue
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
			if !f.isWebhookEnabled() {
				continue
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

// enqueueEvent adds an event to the queue. If the bounded channel is full while
// the forwarder is running, the event is buffered into the non-blocking spill
// queue so subscription loops never block and burst events are routed to the
// DLQ (or back into the queue) instead of being dropped.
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
		if f.spillNotify != nil {
			f.enqueueSpill(event)
			return
		}
		// Queue full and spill worker not started, drop event
		f.dropped.Add(1)
		logger.Logger.Warn().Str("event_type", event.EventType).Msg("observability event dropped: queue full")
	}
}

func (f *observabilityForwarder) maxSpillSize() int {
	if f.cfg.MaxSpillSize < 0 {
		return 0
	}
	if f.cfg.MaxSpillSize > 0 {
		return f.cfg.MaxSpillSize
	}
	maxSize := f.cfg.QueueSize * 100
	if maxSize < 100000 {
		maxSize = 100000
	}
	return maxSize
}

func (f *observabilityForwarder) enqueueSpill(event types.ObservabilityEvent) {
	f.spillMu.Lock()
	if len(f.spillBuf) >= f.maxSpillSize() {
		f.spillMu.Unlock()
		f.dropped.Add(1)
		logger.Logger.Warn().Str("event_type", event.EventType).Msg("observability event dropped: overflow buffer full")
		return
	}
	f.spillBuf = append(f.spillBuf, event)
	f.spillMu.Unlock()

	signalNonBlocking(f.spillNotify)
}

func (f *observabilityForwarder) spillLen() int {
	f.spillMu.Lock()
	n := len(f.spillBuf)
	f.spillMu.Unlock()
	return n
}

func (f *observabilityForwarder) popSpillBatch(max int) []types.ObservabilityEvent {
	if max <= 0 {
		max = 10
	}
	f.spillMu.Lock()
	defer f.spillMu.Unlock()

	n := len(f.spillBuf)
	if n == 0 {
		return nil
	}
	if n > max {
		n = max
	}
	batch := make([]types.ObservabilityEvent, n)
	copy(batch, f.spillBuf[:n])
	remaining := len(f.spillBuf) - n
	copy(f.spillBuf, f.spillBuf[n:])
	// Clear references in the vacated tail so GC can reclaim payloads.
	for i := remaining; i < len(f.spillBuf); i++ {
		f.spillBuf[i] = types.ObservabilityEvent{}
	}
	f.spillBuf = f.spillBuf[:remaining]
	if len(f.spillBuf) == 0 && cap(f.spillBuf) > 1024 {
		f.spillBuf = nil
	}
	return batch
}

func (f *observabilityForwarder) spillWorker() {
	defer f.wg.Done()

	flushAllToDLQ := func(reason string) {
		for {
			batch := f.popSpillBatch(f.cfg.BatchSize)
			if len(batch) == 0 {
				return
			}
			if !f.isWebhookEnabled() {
				continue
			}
			f.enrichEvents(batch)
			f.writeBatchToDLQ(batch, reason, 0)
		}
	}

	for {
		batch := f.popSpillBatch(f.cfg.BatchSize)
		if len(batch) == 0 {
			select {
			case <-f.ctx.Done():
				flushAllToDLQ("forwarder shutting down")
				return
			case <-f.spillNotify:
			case <-f.failSpillWakeCh:
			}
			continue
		}

		if f.ctx.Err() != nil {
			if f.isWebhookEnabled() {
				f.enrichEvents(batch)
				f.writeBatchToDLQ(batch, "forwarder shutting down", 0)
			}
			flushAllToDLQ("forwarder shutting down")
			return
		}

		if f.failing.Load() {
			if f.isWebhookEnabled() {
				f.enrichEvents(batch)
				f.writeBatchToDLQ(batch, f.lastErrorString("webhook receiver failing"), 0)
				if !f.failing.Load() && f.ctx.Err() == nil && f.isAutoRedriveEnabled() {
					f.triggerAutoRedriveIfEligible()
				}
			}
			continue
		}

		// Receiver is not marked failing: feed buffered events back into the normal
		// queue, switching immediately to direct DLQ persistence if the receiver
		// enters failing state or the forwarder shuts down.
		failCh := f.failingNotifyCh()
	spillBatchLoop:
		for i := range batch {
			select {
			case f.eventQueue <- batch[i]:
			case <-failCh:
				if f.isWebhookEnabled() {
					rem := batch[i:]
					f.enrichEvents(rem)
					f.writeBatchToDLQ(rem, f.lastErrorString("webhook receiver failing"), 0)
					if !f.failing.Load() && f.ctx.Err() == nil && f.isAutoRedriveEnabled() {
						f.triggerAutoRedriveIfEligible()
					}
				}
				break spillBatchLoop
			case <-f.ctx.Done():
				if f.isWebhookEnabled() {
					rem := batch[i:]
					f.enrichEvents(rem)
					f.writeBatchToDLQ(rem, "forwarder shutting down", 0)
				}
				flushAllToDLQ("forwarder shutting down")
				return
			}
		}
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
			// Drain any remaining queued events so nothing accepted by the forwarder
			// is dropped on shutdown.
			for {
				select {
				case event, ok := <-f.eventQueue:
					if !ok {
						flushBatch()
						return
					}
					batch = append(batch, event)
					if len(batch) >= f.cfg.BatchSize {
						flushBatch()
					}
				default:
					flushBatch()
					return
				}
			}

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

func (f *observabilityForwarder) lastErrorString(fallback string) string {
	if lastErr := f.lastError.Load(); lastErr != nil && *lastErr != "" {
		return *lastErr
	}
	return fallback
}

func (f *observabilityForwarder) writeBatchToDLQ(events []types.ObservabilityEvent, errStr string, retryCount int) {
	if len(events) == 0 || f.store == nil {
		return
	}

	dlqCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	if batchWriter, ok := f.store.(deadLetterBatchWriter); ok {
		if err := batchWriter.AddBatchToDeadLetterQueue(dlqCtx, events, errStr, retryCount); err == nil {
			f.deadLettered.Add(int64(len(events)))
			return
		}
		// Fall back to per-event inserts if the batch transaction fails.
	}

	for i := range events {
		if err := f.store.AddToDeadLetterQueue(dlqCtx, &events[i], errStr, retryCount); err != nil {
			f.dropped.Add(1)
			logger.Logger.Error().Err(err).Str("event_type", events[i].EventType).Msg("failed to add event to dead letter queue")
		} else {
			f.deadLettered.Add(1)
		}
	}
}

func (f *observabilityForwarder) marshalBatch(events []types.ObservabilityEvent) ([]byte, []types.ObservabilityEvent) {
	batch := types.ObservabilityEventBatch{
		BatchID:    uuid.New().String(),
		EventCount: len(events),
		Events:     events,
		Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
	}
	body, err := json.Marshal(batch)
	if err == nil {
		return body, events
	}

	// Isolate any unmarshalable event so the remaining valid events in the batch
	// are not lost.
	logger.Logger.Error().Err(err).Msg("failed to marshal observability event batch; filtering invalid events")
	valid := make([]types.ObservabilityEvent, 0, len(events))
	for _, ev := range events {
		if _, evErr := json.Marshal(ev); evErr != nil {
			f.dropped.Add(1)
			logger.Logger.Error().Err(evErr).Str("event_type", ev.EventType).Msg("dropped unmarshalable observability event")
			continue
		}
		valid = append(valid, ev)
	}
	if len(valid) == 0 {
		return nil, nil
	}
	batch.EventCount = len(valid)
	batch.Events = valid
	body, err = json.Marshal(batch)
	if err != nil {
		f.dropped.Add(int64(len(valid)))
		logger.Logger.Error().Err(err).Msg("failed to marshal filtered observability event batch")
		return nil, nil
	}
	return body, valid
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

	// Perform any storage-backed enrichment (such as did:web resolution) in the
	// worker rather than in the bus subscription goroutines.
	f.enrichEvents(events)

	// If shutting down, persist straight to DLQ without attempting HTTP delivery.
	if f.ctx != nil && f.ctx.Err() != nil {
		f.writeBatchToDLQ(events, "forwarder shutting down", 0)
		return
	}

	// While the receiver is in failing state, drain straight to the DLQ with no
	// retries or backoff unless this worker claims the single periodic probe slot.
	if f.failing.Load() {
		if probeEpoch, ok := f.tryClaimLiveProbe(); ok {
			body, validEvents := f.marshalBatch(events)
			if len(validEvents) == 0 {
				f.failMu.Lock()
				f.failProbeActive = false
				f.failMu.Unlock()
				return
			}
			err := f.doSend(f.ctx, cfg, body)
			if err == nil {
				now := time.Now().UTC()
				f.lastForward.Store(&now)
				f.forwarded.Add(int64(len(validEvents)))
				f.clearFailingState(true)
				return
			}
			if isRejectionError(err) {
				// A 4xx rejection proves the receiver is reachable again; clear
				// failing state and isolate the rejected event(s) without backoff.
				errStr := err.Error()
				f.lastError.Store(&errStr)
				f.clearFailingState(true)
				f.splitAndDeliverLiveRejectedBatch(cfg, validEvents, err)
				return
			}
			f.recordProbeFailure(probeEpoch, err)
			f.writeBatchToDLQ(validEvents, err.Error(), 1)
			if !f.failing.Load() && (f.ctx == nil || f.ctx.Err() == nil) && f.isAutoRedriveEnabled() {
				f.triggerAutoRedriveIfEligible()
			}
			return
		}

		f.writeBatchToDLQ(events, f.lastErrorString("webhook receiver failing"), 0)
		// Guard against the race where recovery cleared failing state while this
		// fast-DLQ write was in flight.
		if !f.failing.Load() && (f.ctx == nil || f.ctx.Err() == nil) && f.isAutoRedriveEnabled() {
			f.triggerAutoRedriveIfEligible()
		}
		return
	}

	f.deliverLiveBatch(cfg, events)
}

func (f *observabilityForwarder) deliverLiveBatch(cfg *types.ObservabilityWebhookConfig, events []types.ObservabilityEvent) {
	if len(events) == 0 {
		return
	}
	if f.ctx != nil && f.ctx.Err() != nil {
		f.writeBatchToDLQ(events, "forwarder shutting down", 0)
		return
	}
	if f.failing.Load() {
		f.writeBatchToDLQ(events, f.lastErrorString("webhook receiver failing"), 0)
		if !f.failing.Load() && (f.ctx == nil || f.ctx.Err() == nil) && f.isAutoRedriveEnabled() {
			f.triggerAutoRedriveIfEligible()
		}
		return
	}

	body, validEvents := f.marshalBatch(events)
	if len(validEvents) == 0 {
		return
	}

	// Normal healthy path: retry outage errors up to MaxAttempts with exponential
	// backoff. Permanent 4xx rejections split the batch without entering failing state.
	var lastErr error
	epoch := f.currentFailEpoch()
	failCh := f.failingNotifyCh()
	for attempt := 0; attempt < f.cfg.MaxAttempts; attempt++ {
		if attempt > 0 {
			// If another worker already marked the receiver failing, stop retrying
			// immediately and write straight to DLQ.
			if f.failing.Load() {
				f.writeBatchToDLQ(validEvents, f.lastErrorString("webhook receiver failing"), attempt)
				if !f.failing.Load() && (f.ctx == nil || f.ctx.Err() == nil) && f.isAutoRedriveEnabled() {
					f.triggerAutoRedriveIfEligible()
				}
				return
			}

			backoff := f.computeBackoff(attempt)
			select {
			case <-f.ctx.Done():
				errMsg := "forwarder shutting down"
				if lastErr != nil {
					errMsg = lastErr.Error()
				}
				f.writeBatchToDLQ(validEvents, errMsg, attempt)
				return
			case <-failCh:
				f.writeBatchToDLQ(validEvents, f.lastErrorString("webhook receiver failing"), attempt)
				if !f.failing.Load() && (f.ctx == nil || f.ctx.Err() == nil) && f.isAutoRedriveEnabled() {
					f.triggerAutoRedriveIfEligible()
				}
				return
			case <-time.After(backoff):
			}
		}

		err := f.doSend(f.ctx, cfg, body)
		if err == nil {
			// Success
			now := time.Now().UTC()
			f.lastForward.Store(&now)
			f.forwarded.Add(int64(len(validEvents)))
			if f.failing.Load() {
				f.clearFailingState(true)
			}
			return
		}
		if isRejectionError(err) {
			errStr := err.Error()
			f.lastError.Store(&errStr)
			f.splitAndDeliverLiveRejectedBatch(cfg, validEvents, err)
			return
		}
		lastErr = err
		if f.ctx != nil && f.ctx.Err() != nil {
			f.writeBatchToDLQ(validEvents, err.Error(), attempt+1)
			return
		}
	}

	// All attempts failed with an outage error - enter failing state and write to DLQ.
	if lastErr != nil {
		f.enterFailingState(epoch, lastErr)
		f.writeBatchToDLQ(validEvents, lastErr.Error(), f.cfg.MaxAttempts)
		if !f.failing.Load() && (f.ctx == nil || f.ctx.Err() == nil) && f.isAutoRedriveEnabled() {
			f.triggerAutoRedriveIfEligible()
		}
		logger.Logger.Warn().Err(lastErr).Int("event_count", len(validEvents)).Msg("failed to deliver observability events, added to DLQ")
	}
}

func (f *observabilityForwarder) splitAndDeliverLiveRejectedBatch(cfg *types.ObservabilityWebhookConfig, events []types.ObservabilityEvent, rejectionErr error) {
	if len(events) == 0 {
		return
	}
	if len(events) == 1 {
		f.writeBatchToDLQ(events, rejectionErr.Error(), 1)
		logger.Logger.Warn().Err(rejectionErr).Str("event_id", events[0].EventID).Msg("observability event rejected by receiver, added to DLQ")
		return
	}
	mid := len(events) / 2
	f.deliverLiveBatch(cfg, events[:mid])
	f.deliverLiveBatch(cfg, events[mid:])
}

// doSend performs the actual HTTP request.
func (f *observabilityForwarder) doSend(parentCtx context.Context, cfg *types.ObservabilityWebhookConfig, body []byte) error {
	if parentCtx == nil {
		parentCtx = context.Background()
	}
	ctx, cancel := context.WithTimeout(parentCtx, f.cfg.HTTPTimeout)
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
		return &webhookHTTPError{StatusCode: resp.StatusCode}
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

	// Deduplicate concurrent cache-miss lookups for the same agentNodeID across workers.
	f.didLookupMu.Lock()
	if f.didCache != nil {
		if cached, hit := f.didCache.Get(agentNodeID); hit {
			f.didLookupMu.Unlock()
			return cached
		}
	}
	if f.didInFlight == nil {
		f.didInFlight = make(map[string]*didLookupCall)
	}
	if existing, ok := f.didInFlight[agentNodeID]; ok {
		f.didLookupMu.Unlock()
		if f.ctx != nil {
			select {
			case <-existing.done:
				return existing.did
			case <-f.ctx.Done():
				return ""
			}
		}
		<-existing.done
		return existing.did
	}
	call := &didLookupCall{done: make(chan struct{})}
	f.didInFlight[agentNodeID] = call
	f.didLookupMu.Unlock()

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

	call.did = did
	f.didLookupMu.Lock()
	delete(f.didInFlight, agentNodeID)
	f.didLookupMu.Unlock()
	close(call.done)
	return did
}

// enrichEvents fills missing target_did values on execution events using the
// cached did:web lookup. Running this in the workers keeps all bus subscription
// loops completely free of I/O.
func (f *observabilityForwarder) enrichEvents(events []types.ObservabilityEvent) {
	if !f.isWebhookEnabled() {
		return
	}
	for i := range events {
		if events[i].EventSource != "execution" {
			continue
		}
		data, ok := events[i].Data.(map[string]interface{})
		if !ok || data == nil {
			continue
		}
		if existingTargetDID, _ := data["target_did"].(string); existingTargetDID != "" {
			continue
		}
		agentNodeID, _ := data["agent_node_id"].(string)
		if agentNodeID == "" {
			continue
		}
		if resolved := f.resolveAgentWebDID(agentNodeID); resolved != "" {
			data["target_did"] = resolved
		}
	}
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
