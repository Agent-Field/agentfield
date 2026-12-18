package config

import (
	"encoding/json"
	"fmt" // Added for fmt.Errorf
	"log"
	"os"            // Added for os.Stat, os.ReadFile
	"path/filepath" // Added for filepath.Join
	"strconv"
	"strings"
	"time"

	"github.com/spf13/viper"

	"gopkg.in/yaml.v3" // Added for yaml.Unmarshal

	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// Config holds the entire configuration for the AgentField server.
type Config struct {
	AgentField    AgentFieldConfig    `yaml:"agentfield" mapstructure:"agentfield"`
	Features      FeatureConfig       `yaml:"features" mapstructure:"features"`
	Storage       StorageConfig       `yaml:"storage" mapstructure:"storage"`
	UI            UIConfig            `yaml:"ui" mapstructure:"ui"`
	API           APIConfig           `yaml:"api" mapstructure:"api"`
	Telemetry     TelemetryConfig     `yaml:"telemetry" mapstructure:"telemetry"`
	Logging       LoggingConfig       `yaml:"logging" mapstructure:"logging"`
	Observability ObservabilityConfig `yaml:"observability" mapstructure:"observability"`
}

// ObservabilityConfig holds configuration for outbound observability feeds.
type ObservabilityConfig struct {
	Webhook ObservabilityWebhookConfig `yaml:"webhook" mapstructure:"webhook"`
}

// ObservabilityWebhookConfig configures the global outbound observability webhook
// from YAML or environment variables. When URL is set, the webhook is managed by
// server configuration and API mutations are rejected with 409 Conflict.
type ObservabilityWebhookConfig struct {
	Enabled               *bool             `yaml:"enabled" mapstructure:"enabled"`
	URL                   string            `yaml:"url" mapstructure:"url"`
	Secret                string            `yaml:"secret" mapstructure:"secret"`
	Headers               map[string]string `yaml:"headers" mapstructure:"headers"`
	AutoRedrive           *bool             `yaml:"auto_redrive" mapstructure:"auto_redrive"`
	AutoRedriveInterval   time.Duration     `yaml:"auto_redrive_interval" mapstructure:"auto_redrive_interval"`
	AutoRedriveMaxRetries *int              `yaml:"auto_redrive_max_retries" mapstructure:"auto_redrive_max_retries"`
	envErr                error             `yaml:"-" mapstructure:"-"`
}

// Validate returns any configuration error recorded while parsing observability
// webhook settings (such as malformed headers JSON or invalid enabled value).
func (c ObservabilityWebhookConfig) Validate() error {
	if c.envErr != nil {
		return c.envErr
	}
	if c.AutoRedriveInterval < 0 {
		return fmt.Errorf("observability.webhook.auto_redrive_interval must be positive, got %v", c.AutoRedriveInterval)
	}
	if c.AutoRedriveMaxRetries != nil && *c.AutoRedriveMaxRetries < 1 {
		return fmt.Errorf("observability.webhook.auto_redrive_max_retries must be >= 1, got %d", *c.AutoRedriveMaxRetries)
	}
	return nil
}

// IsConfigured reports whether the observability webhook is configured via YAML/env.
func (c ObservabilityWebhookConfig) IsConfigured() bool {
	return strings.TrimSpace(c.URL) != ""
}

// IsEnabled reports whether the config-managed webhook is enabled.
// Defaults to true when a URL is set and enabled is not explicitly false.
func (c ObservabilityWebhookConfig) IsEnabled() bool {
	if !c.IsConfigured() {
		return false
	}
	return c.Enabled == nil || *c.Enabled
}

// IsAutoRedriveEnabled reports whether dead-lettered events are automatically
// redriven when the webhook receiver recovers. Defaults to true.
func (c ObservabilityWebhookConfig) IsAutoRedriveEnabled() bool {
	return c.AutoRedrive == nil || *c.AutoRedrive
}

// GetAutoRedriveInterval returns the periodic DLQ sweep interval for automatic
// redrive. Defaults to 1 minute when unset or zero.
func (c ObservabilityWebhookConfig) GetAutoRedriveInterval() time.Duration {
	if c.AutoRedriveInterval > 0 {
		return c.AutoRedriveInterval
	}
	return time.Minute
}

// GetAutoRedriveMaxRetries returns the maximum automatic redrive attempts
// (beyond initial delivery attempts) before automatic redrive parks a rejected
// row. Defaults to 10 when unset.
func (c ObservabilityWebhookConfig) GetAutoRedriveMaxRetries() int {
	if c.AutoRedriveMaxRetries != nil && *c.AutoRedriveMaxRetries >= 1 {
		return *c.AutoRedriveMaxRetries
	}
	return 10
}

// ToTypesConfig converts a config-managed webhook into the runtime webhook config.
// Returns nil when no URL is configured.
func (c ObservabilityWebhookConfig) ToTypesConfig() *types.ObservabilityWebhookConfig {
	url := strings.TrimSpace(c.URL)
	if url == "" {
		return nil
	}
	var secretPtr *string
	hasSecret := false
	if c.Secret != "" {
		s := c.Secret
		secretPtr = &s
		hasSecret = true
	}
	headers := make(map[string]string, len(c.Headers))
	for k, v := range c.Headers {
		if k != "" {
			headers[k] = v
		}
	}
	return &types.ObservabilityWebhookConfig{
		ID:        "global",
		URL:       url,
		Secret:    secretPtr,
		HasSecret: hasSecret,
		Headers:   headers,
		Enabled:   c.IsEnabled(),
	}
}

// LoggingConfig controls structured logging behavior.
type LoggingConfig struct {
	// Level sets the minimum log level: "debug", "info", "warn", "error".
	// Defaults to "info".
	Level string `yaml:"level" mapstructure:"level"`
	// RedactPayloads controls whether execution input/output payloads are
	// omitted from structured log events and internal event bus data.
	// Defaults to true (payloads are redacted).
	RedactPayloads *bool `yaml:"redact_payloads" mapstructure:"redact_payloads"`
}

// ShouldRedactPayloads returns true (the safe default) unless explicitly set to false.
func (l LoggingConfig) ShouldRedactPayloads() bool {
	return l.RedactPayloads == nil || *l.RedactPayloads
}

// TelemetryConfig controls anonymous OSS usage telemetry. It is separate from
// Prometheus metrics and OpenTelemetry tracing, which remain local/self-hosted
// observability surfaces.
type TelemetryConfig struct {
	Enabled       *bool         `yaml:"enabled" mapstructure:"enabled"`
	Mode          string        `yaml:"mode" mapstructure:"mode"`
	Endpoint      string        `yaml:"endpoint" mapstructure:"endpoint"`
	InstallIDPath string        `yaml:"install_id_path" mapstructure:"install_id_path"`
	InstallID     string        `yaml:"install_id" mapstructure:"install_id"`
	Timeout       time.Duration `yaml:"timeout" mapstructure:"timeout"`
	// AgentFieldVersion is runtime build metadata and is never read from config.
	AgentFieldVersion string `yaml:"-" mapstructure:"-"`
}

// IsEnabled returns true unless telemetry was explicitly disabled.
func (c TelemetryConfig) IsEnabled() bool {
	return c.Enabled == nil || *c.Enabled
}

// UIConfig holds configuration for the web UI.
type UIConfig struct {
	Enabled    bool   `yaml:"enabled" mapstructure:"enabled"`
	Mode       string `yaml:"mode" mapstructure:"mode"`               // "embedded", "dev", "separate"
	SourcePath string `yaml:"source_path" mapstructure:"source_path"` // Path to UI source for building
	DistPath   string `yaml:"dist_path" mapstructure:"dist_path"`     // Path to built UI assets for serving
	DevPort    int    `yaml:"dev_port" mapstructure:"dev_port"`       // Port for UI dev server
}

// AgentFieldConfig holds the core AgentField server configuration.
type AgentFieldConfig struct {
	// Host selects the bind interface for HTTP and admin gRPC; empty binds all.
	Host             string                 `yaml:"host" mapstructure:"host"`
	Port             int                    `yaml:"port"`
	ShutdownTimeout  time.Duration          `yaml:"shutdown_timeout" mapstructure:"shutdown_timeout"`
	ShutdownMinDelay time.Duration          `yaml:"shutdown_min_delay" mapstructure:"shutdown_min_delay"`
	ARD              ARDConfig              `yaml:"ard" mapstructure:"ard"`
	Registration     RegistrationConfig     `yaml:"registration" mapstructure:"registration"`
	NodeHealth       NodeHealthConfig       `yaml:"node_health" mapstructure:"node_health"`
	LLMHealth        LLMHealthConfig        `yaml:"llm_health" mapstructure:"llm_health"`
	ExecutionCleanup ExecutionCleanupConfig `yaml:"execution_cleanup" mapstructure:"execution_cleanup"`
	ExecutionQueue   ExecutionQueueConfig   `yaml:"execution_queue" mapstructure:"execution_queue"`
	Approval         ApprovalConfig         `yaml:"approval" mapstructure:"approval"`
	RunOwner         RunOwnerConfig         `yaml:"run_owner" mapstructure:"run_owner"`
	NodeLogProxy     NodeLogProxyConfig     `yaml:"node_log_proxy" mapstructure:"node_log_proxy"`
	ExecutionLogs    ExecutionLogsConfig    `yaml:"execution_logs" mapstructure:"execution_logs"`
	RateLimit        RateLimitConfig        `yaml:"rate_limit" mapstructure:"rate_limit"`
}

// RunOwnerConfig controls the signing key and enforcement for HTTP owner claims.
type RunOwnerConfig struct {
	RequireProof bool   `yaml:"require_proof" mapstructure:"require_proof"`
	ProofKey     string `yaml:"proof_key" mapstructure:"proof_key"`
}

// ARDConfig controls Agentic Resource Discovery exposure. Config/env values are
// deployment guardrails; runtime publish/import state is stored in the DB.
type ARDConfig struct {
	Enabled         bool              `yaml:"enabled" mapstructure:"enabled"`
	PublicBaseURL   string            `yaml:"public_base_url" mapstructure:"public_base_url"`
	PublisherDomain string            `yaml:"publisher_domain" mapstructure:"publisher_domain"`
	Host            ARDHostConfig     `yaml:"host" mapstructure:"host"`
	Publish         ARDPublishConfig  `yaml:"publish" mapstructure:"publish"`
	Registry        ARDRegistryConfig `yaml:"registry" mapstructure:"registry"`
	External        ARDExternalConfig `yaml:"external" mapstructure:"external"`
}

type ARDHostConfig struct {
	DisplayName      string `yaml:"display_name" mapstructure:"display_name"`
	Identifier       string `yaml:"identifier" mapstructure:"identifier"`
	DocumentationURL string `yaml:"documentation_url" mapstructure:"documentation_url"`
	LogoURL          string `yaml:"logo_url" mapstructure:"logo_url"`
}

type ARDPublishConfig struct {
	Enabled               bool     `yaml:"enabled" mapstructure:"enabled"`
	IncludeHealthStatuses []string `yaml:"include_health_statuses" mapstructure:"include_health_statuses"`
	DefaultType           string   `yaml:"default_type" mapstructure:"default_type"`
}

type ARDRegistryConfig struct {
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`
	Public  bool `yaml:"public" mapstructure:"public"`
}

type ARDExternalConfig struct {
	SearchEnabled      bool     `yaml:"search_enabled" mapstructure:"search_enabled"`
	InvocationEnabled  bool     `yaml:"invocation_enabled" mapstructure:"invocation_enabled"`
	AllowedRegistries  []string `yaml:"allowed_registries" mapstructure:"allowed_registries"`
	DefaultSearchLimit int      `yaml:"default_search_limit" mapstructure:"default_search_limit"`
}

// RegistrationConfig governs validation of agent-supplied registration endpoints.
type RegistrationConfig struct {
	ServerlessDiscoveryAllowedHosts []string `yaml:"serverless_discovery_allowed_hosts" mapstructure:"serverless_discovery_allowed_hosts"`
	// WebhookAllowedHosts lists hostnames, wildcards, or CIDRs that bypass
	// SSRF filtering for execution and observability webhooks. Useful for
	// deployments where webhooks legitimately target internal RFC-1918 hosts
	// (e.g. Docker service names, Kubernetes cluster DNS).
	WebhookAllowedHosts []string `yaml:"webhook_allowed_hosts" mapstructure:"webhook_allowed_hosts"`
	// AgentEndpointStrict additionally denies private/internal destinations.
	AgentEndpointStrict bool `yaml:"agent_endpoint_strict" mapstructure:"agent_endpoint_strict"`
	// AgentEndpointAllowedHosts exempts hosts/wildcards/CIDRs from strict checks only.
	AgentEndpointAllowedHosts []string `yaml:"agent_endpoint_allowed_hosts" mapstructure:"agent_endpoint_allowed_hosts"`
}

// NodeLogProxyConfig limits the control plane proxy to agent process logs (NDJSON).
type NodeLogProxyConfig struct {
	ConnectTimeout    time.Duration `yaml:"connect_timeout" mapstructure:"connect_timeout"`
	StreamIdleTimeout time.Duration `yaml:"stream_idle_timeout" mapstructure:"stream_idle_timeout"`
	MaxStreamDuration time.Duration `yaml:"max_stream_duration" mapstructure:"max_stream_duration"`
	MaxTailLines      int           `yaml:"max_tail_lines" mapstructure:"max_tail_lines"`
}

// EffectiveNodeLogProxy returns proxy settings with defaults for zero values.
func EffectiveNodeLogProxy(c NodeLogProxyConfig) NodeLogProxyConfig {
	out := c
	if out.ConnectTimeout <= 0 {
		out.ConnectTimeout = 5 * time.Second
	}
	if out.StreamIdleTimeout <= 0 {
		out.StreamIdleTimeout = 60 * time.Second
	}
	if out.MaxStreamDuration <= 0 {
		out.MaxStreamDuration = 15 * time.Minute
	}
	if out.MaxTailLines <= 0 {
		out.MaxTailLines = 10000
	}
	return out
}

// ExecutionLogsConfig governs structured execution-correlated logs stored by the control plane.
type ExecutionLogsConfig struct {
	RetentionPeriod        time.Duration `yaml:"retention_period" mapstructure:"retention_period"`
	MaxEntriesPerExecution int           `yaml:"max_entries_per_execution" mapstructure:"max_entries_per_execution"`
	MaxTailEntries         int           `yaml:"max_tail_entries" mapstructure:"max_tail_entries"`
	StreamIdleTimeout      time.Duration `yaml:"stream_idle_timeout" mapstructure:"stream_idle_timeout"`
	MaxStreamDuration      time.Duration `yaml:"max_stream_duration" mapstructure:"max_stream_duration"`
}

// EffectiveExecutionLogs returns execution-log settings with defaults for zero values.
func EffectiveExecutionLogs(c ExecutionLogsConfig) ExecutionLogsConfig {
	out := c
	if out.RetentionPeriod <= 0 {
		out.RetentionPeriod = 24 * time.Hour
	}
	if out.MaxEntriesPerExecution <= 0 {
		out.MaxEntriesPerExecution = 5000
	}
	if out.MaxTailEntries <= 0 {
		out.MaxTailEntries = 1000
	}
	if out.StreamIdleTimeout <= 0 {
		out.StreamIdleTimeout = 60 * time.Second
	}
	if out.MaxStreamDuration <= 0 {
		out.MaxStreamDuration = 15 * time.Minute
	}
	return out
}

// ApprovalConfig holds configuration for the execution approval workflow.
// The control plane manages execution state only — agents are responsible for
// communicating with external approval services (e.g. hax-sdk).
type ApprovalConfig struct {
	WebhookSecret      string `yaml:"webhook_secret" mapstructure:"webhook_secret"`             // Required for HMAC auth on /api/v1/webhooks/approval-response (empty disables the endpoint)
	DefaultExpiryHours int    `yaml:"default_expiry_hours" mapstructure:"default_expiry_hours"` // Default approval expiry (hours); 0 = 72h
}

// NodeHealthConfig holds configuration for agent node health monitoring.
// Zero values are treated as "use default" — set explicitly to override.
type NodeHealthConfig struct {
	CheckInterval           time.Duration `yaml:"check_interval" mapstructure:"check_interval"`                       // How often to HTTP health check nodes (0 = default 10s)
	CheckTimeout            time.Duration `yaml:"check_timeout" mapstructure:"check_timeout"`                         // Timeout per HTTP health check (0 = default 5s)
	ConsecutiveFailures     int           `yaml:"consecutive_failures" mapstructure:"consecutive_failures"`           // Failures before marking inactive (0 = default 3; set 1 for instant)
	RecoveryDebounce        time.Duration `yaml:"recovery_debounce" mapstructure:"recovery_debounce"`                 // Wait before allowing inactive->active (0 = default 5s)
	HeartbeatStaleThreshold time.Duration `yaml:"heartbeat_stale_threshold" mapstructure:"heartbeat_stale_threshold"` // Heartbeat age before marking stale (0 = default 60s)
	// AgentRestartGrace is how long a dispatch waits for a long-running agent
	// node to come back after the connection is refused, before failing the
	// execution. This absorbs the edit-restart loop, where the node is down
	// for a few seconds but the control plane has not noticed yet.
	// 0 = default 15s. Set to a negative duration to disable the wait.
	AgentRestartGrace time.Duration `yaml:"agent_restart_grace" mapstructure:"agent_restart_grace"`
	// AgentDrainGrace bounds the legacy logical-node offline/restart admission
	// wait, and the delay before orphan reap runs, for nodes that do not join an
	// instance pool (SDKs that send instance_id only in the body, such as
	// Python and TypeScript). It does not defer loss of a pooled instance (one
	// that sends X-Agent-Instance-ID equal to its instance_id, as the Go SDK
	// does).
	AgentDrainGrace time.Duration `yaml:"agent_drain_grace" mapstructure:"agent_drain_grace"`
	// AgentOrphanReapEnabled gates the restart orphan reap for nodes that do not
	// join an instance pool (Python and TypeScript SDKs): a re-registration with
	// a new instance_id fails the old process's in-flight executions after
	// AgentDrainGrace. Pooled instances (Go SDK) never use it: registration does
	// not infer their loss, and their leases and links own cleanup.
	AgentOrphanReapEnabled *bool `yaml:"agent_orphan_reap_enabled" mapstructure:"agent_orphan_reap_enabled"`
	// ResumeInterruptedRuns enables bounded workflow-scope handoff for run roots
	// interrupted by agent or control-plane shutdown. Default false.
	ResumeInterruptedRuns        *bool         `yaml:"resume_interrupted_runs" mapstructure:"resume_interrupted_runs"`
	ResumeInterruptedMaxAttempts int           `yaml:"resume_interrupted_max_attempts" mapstructure:"resume_interrupted_max_attempts"`
	ResumeInterruptedWindow      time.Duration `yaml:"resume_interrupted_window" mapstructure:"resume_interrupted_window"`
	ResumeInterruptedLimit       int           `yaml:"resume_interrupted_limit" mapstructure:"resume_interrupted_limit"`
	ResumeInterruptedDelay       time.Duration `yaml:"resume_interrupted_delay" mapstructure:"resume_interrupted_delay"`
}

// EffectiveAgentOrphanReapEnabled applies the documented zero-value default
// for callers that construct NodeHealthConfig directly instead of using a
// config loader.
func (c NodeHealthConfig) EffectiveAgentOrphanReapEnabled() bool {
	return c.AgentOrphanReapEnabled == nil || *c.AgentOrphanReapEnabled
}

func (c NodeHealthConfig) EffectiveResumeInterruptedRuns() bool {
	return c.ResumeInterruptedRuns != nil && *c.ResumeInterruptedRuns
}

func (c NodeHealthConfig) EffectiveResumeInterruptedMaxAttempts() int {
	if c.ResumeInterruptedMaxAttempts <= 0 {
		return 1
	}
	return c.ResumeInterruptedMaxAttempts
}

func (c NodeHealthConfig) EffectiveResumeInterruptedWindow() time.Duration {
	if c.ResumeInterruptedWindow <= 0 {
		return time.Hour
	}
	return c.ResumeInterruptedWindow
}

func (c NodeHealthConfig) EffectiveResumeInterruptedLimit() int {
	if c.ResumeInterruptedLimit <= 0 {
		return 25
	}
	return c.ResumeInterruptedLimit
}

func (c NodeHealthConfig) EffectiveResumeInterruptedDelay() time.Duration {
	if c.ResumeInterruptedDelay < 0 {
		return 0
	}
	if c.ResumeInterruptedDelay == 0 {
		return 15 * time.Second
	}
	return c.ResumeInterruptedDelay
}

// ExecutionCleanupConfig holds configuration for execution cleanup and garbage collection
type ExecutionCleanupConfig struct {
	Enabled                bool          `yaml:"enabled" mapstructure:"enabled" default:"true"`
	enabledSet             bool          `yaml:"-" mapstructure:"-"`
	RetentionPeriod        time.Duration `yaml:"retention_period" mapstructure:"retention_period" default:"24h"`
	CleanupInterval        time.Duration `yaml:"cleanup_interval" mapstructure:"cleanup_interval" default:"1h"`
	BatchSize              int           `yaml:"batch_size" mapstructure:"batch_size" default:"100"`
	PreserveRecentDuration time.Duration `yaml:"preserve_recent_duration" mapstructure:"preserve_recent_duration" default:"1h"`
	StaleExecutionTimeout  time.Duration `yaml:"stale_execution_timeout" mapstructure:"stale_execution_timeout" default:"30m"`
	MaxRetries             int           `yaml:"max_retries" mapstructure:"max_retries" default:"0"`
	RetryBackoff           time.Duration `yaml:"retry_backoff" mapstructure:"retry_backoff" default:"30s"`
	PayloadOrphanGrace     time.Duration `yaml:"payload_orphan_grace" mapstructure:"payload_orphan_grace"`
	// OfflineHoldCeiling is how long an execution may be held for an opted-in
	// node that is offline (metadata.custom.holds_executions_offline) before
	// it is failed anyway, so nothing waits forever on a node that never
	// returns. Zero or less is the default, DefaultOfflineHoldCeiling.
	OfflineHoldCeiling time.Duration `yaml:"offline_hold_ceiling" mapstructure:"offline_hold_ceiling" default:"168h"`
}

// DefaultOfflineHoldCeiling is a week: a laptop asleep over a long weekend
// still finds its work waiting.
const DefaultOfflineHoldCeiling = 7 * 24 * time.Hour

// UnmarshalYAML records whether enabled was explicitly configured, including
// the otherwise indistinguishable enabled: false value.
func (c *ExecutionCleanupConfig) UnmarshalYAML(node *yaml.Node) error {
	type plain ExecutionCleanupConfig
	var decoded plain
	if err := node.Decode(&decoded); err != nil {
		return err
	}
	*c = ExecutionCleanupConfig(decoded)
	for i := 0; i+1 < len(node.Content); i += 2 {
		if node.Content[i].Value == "enabled" {
			c.enabledSet = true
			break
		}
	}
	return nil
}

// MarkExecutionCleanupEnabledConfigured preserves presence information for
// loaders such as Viper whose struct unmarshalling cannot retain it.
func MarkExecutionCleanupEnabledConfigured(cfg *Config) {
	cfg.AgentField.ExecutionCleanup.enabledSet = true
}

// MarkExecutionCleanupEnabledIfSet preserves Viper's key-presence information.
func MarkExecutionCleanupEnabledIfSet(v *viper.Viper, cfg *Config) {
	if v.IsSet("agentfield.execution_cleanup.enabled") {
		MarkExecutionCleanupEnabledConfigured(cfg)
	}
}

const (
	DefaultExecutionCleanupInterval = 5 * time.Minute
	DefaultAgentCallTimeout         = 90 * time.Second
)

// ExecutionQueueConfig configures execution and webhook settings.
type ExecutionQueueConfig struct {
	AgentCallTimeout       time.Duration `yaml:"agent_call_timeout" mapstructure:"agent_call_timeout"`
	agentCallTimeoutSet    bool          `yaml:"-" mapstructure:"-"`
	MaxConcurrentPerAgent  int           `yaml:"max_concurrent_per_agent" mapstructure:"max_concurrent_per_agent"` // 0 = unlimited
	WebhookTimeout         time.Duration `yaml:"webhook_timeout" mapstructure:"webhook_timeout"`
	WebhookMaxAttempts     int           `yaml:"webhook_max_attempts" mapstructure:"webhook_max_attempts"`
	WebhookRetryBackoff    time.Duration `yaml:"webhook_retry_backoff" mapstructure:"webhook_retry_backoff"`
	WebhookMaxRetryBackoff time.Duration `yaml:"webhook_max_retry_backoff" mapstructure:"webhook_max_retry_backoff"`
}

// UnmarshalYAML records whether agent_call_timeout was explicitly configured,
// including zero and negative values that disable the timeout.
func (c *ExecutionQueueConfig) UnmarshalYAML(node *yaml.Node) error {
	type plain ExecutionQueueConfig
	var decoded plain
	if err := node.Decode(&decoded); err != nil {
		return err
	}
	*c = ExecutionQueueConfig(decoded)
	for i := 0; i+1 < len(node.Content); i += 2 {
		if node.Content[i].Value == "agent_call_timeout" {
			c.agentCallTimeoutSet = true
			break
		}
	}
	return nil
}

// RateLimitConfig configures per-endpoint rate limiting.
type RateLimitConfig struct {
	// Enabled controls whether rate limiting is active globally.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`
	// ExecuteRPS is the sustained requests-per-second for execute endpoints.
	ExecuteRPS float64 `yaml:"execute_rps" mapstructure:"execute_rps"`
	// ExecuteBurst is the burst size for execute endpoints.
	ExecuteBurst int `yaml:"execute_burst" mapstructure:"execute_burst"`
	// DiscoveryRPS is the sustained requests-per-second for discovery endpoints.
	DiscoveryRPS float64 `yaml:"discovery_rps" mapstructure:"discovery_rps"`
	// DiscoveryBurst is the burst size for discovery endpoints.
	DiscoveryBurst int `yaml:"discovery_burst" mapstructure:"discovery_burst"`
	// BulkStatusRPS is the sustained requests-per-second for bulk-status endpoints.
	BulkStatusRPS float64 `yaml:"bulk_status_rps" mapstructure:"bulk_status_rps"`
	// BulkStatusBurst is the burst size for bulk-status endpoints.
	BulkStatusBurst int `yaml:"bulk_status_burst" mapstructure:"bulk_status_burst"`
	// GlobalRPS is the fallback per-IP rate for unauthenticated paths.
	GlobalRPS float64 `yaml:"global_rps" mapstructure:"global_rps"`
	// GlobalBurst is the burst size for the global rate limiter.
	GlobalBurst int `yaml:"global_burst" mapstructure:"global_burst"`
}

// LLMHealthConfig configures LLM backend health monitoring with circuit breaker.
type LLMHealthConfig struct {
	Enabled           bool          `yaml:"enabled" mapstructure:"enabled"`
	Endpoints         []LLMEndpoint `yaml:"endpoints" mapstructure:"endpoints"`
	CheckInterval     time.Duration `yaml:"check_interval" mapstructure:"check_interval"`             // How often to probe (default 15s)
	CheckTimeout      time.Duration `yaml:"check_timeout" mapstructure:"check_timeout"`               // Timeout per probe (default 5s)
	FailureThreshold  int           `yaml:"failure_threshold" mapstructure:"failure_threshold"`       // Failures before opening circuit (default 3)
	RecoveryTimeout   time.Duration `yaml:"recovery_timeout" mapstructure:"recovery_timeout"`         // How long circuit stays open before half-open (default 30s)
	HalfOpenMaxProbes int           `yaml:"half_open_max_probes" mapstructure:"half_open_max_probes"` // Probes in half-open before closing (default 2)
}

// LLMEndpoint defines a single LLM backend to monitor.
type LLMEndpoint struct {
	Name   string `yaml:"name" mapstructure:"name"`     // Display name (e.g. "litellm")
	URL    string `yaml:"url" mapstructure:"url"`       // Health check URL (e.g. "http://localhost:4000/health")
	Method string `yaml:"method" mapstructure:"method"` // HTTP method (default GET)
	Header string `yaml:"header" mapstructure:"header"` // Optional auth header value
}

// FeatureConfig holds configuration for enabling/disabling features.
type FeatureConfig struct {
	DID       DIDConfig       `yaml:"did" mapstructure:"did"`
	Connector ConnectorConfig `yaml:"connector" mapstructure:"connector"`
	Tracing   TracingConfig   `yaml:"tracing" mapstructure:"tracing"`
	Knowledge KnowledgeConfig `yaml:"knowledge" mapstructure:"knowledge"`
	MCP       MCPConfig       `yaml:"mcp" mapstructure:"mcp"`
}

// MCPConfig configures the embedded Model Context Protocol server that AI
// harnesses (Claude Code, etc.) connect to at <server>/mcp. The MCP endpoint is
// served on the same port and shares the same trust domain as the REST API.
type MCPConfig struct {
	// Enabled turns the /mcp endpoint on. Default: true. Set
	// AGENTFIELD_MCP_ENABLED=false (or mcp.enabled: false) to disable — the
	// route then returns 404.
	Enabled *bool `yaml:"enabled" mapstructure:"enabled"`
}

// IsEnabled reports whether the embedded MCP server is enabled (default true).
func (c MCPConfig) IsEnabled() bool {
	return c.Enabled == nil || *c.Enabled
}

// KnowledgeConfig configures the native, scope-aware RAG knowledge store and its
// embedding provider. The embedding dimension is pinned in code (see
// internal/embedding) and is intentionally NOT configurable per-caller — the
// shared vector index is fixed-dimension.
type KnowledgeConfig struct {
	// Enabled turns the /api/v1/knowledge endpoints on. Default: true.
	Enabled *bool `yaml:"enabled" mapstructure:"enabled"`
	// Provider selects the embedder: "openai", "fake", or "" (auto: openai when
	// an API key is present, otherwise fake).
	Provider string `yaml:"provider" mapstructure:"provider"`
	// OpenAI holds OpenAI embedding-provider settings.
	OpenAI OpenAIEmbeddingConfig `yaml:"openai" mapstructure:"openai"`
}

// IsEnabled reports whether the knowledge store is enabled (default true).
func (c KnowledgeConfig) IsEnabled() bool {
	return c.Enabled == nil || *c.Enabled
}

// OpenAIEmbeddingConfig holds OpenAI embedding-provider settings. When APIKey is
// empty the knowledge store falls back to the deterministic FakeEmbedder so it
// works locally with zero external dependencies.
type OpenAIEmbeddingConfig struct {
	APIKey string `yaml:"api_key" mapstructure:"api_key"`
	Model  string `yaml:"model" mapstructure:"model"`
}

// TracingConfig holds configuration for OpenTelemetry distributed tracing.
type TracingConfig struct {
	Enabled     bool   `yaml:"enabled" mapstructure:"enabled"`           // Enable OTel trace export (default: false)
	Exporter    string `yaml:"exporter" mapstructure:"exporter"`         // "otlp-http" (default) or "otlp-grpc"
	Endpoint    string `yaml:"endpoint" mapstructure:"endpoint"`         // OTLP endpoint (default: "localhost:4318")
	ServiceName string `yaml:"service_name" mapstructure:"service_name"` // Service name for traces (default: "agentfield")
	Insecure    bool   `yaml:"insecure" mapstructure:"insecure"`         // Skip TLS verification
}

// ConnectorConfig holds configuration for the connector service integration.
type ConnectorConfig struct {
	Enabled      bool                           `yaml:"enabled" mapstructure:"enabled"`
	Token        string                         `yaml:"token" mapstructure:"token"`
	Capabilities map[string]ConnectorCapability `yaml:"capabilities" mapstructure:"capabilities"`
}

// ConnectorCapability defines whether a capability domain is enabled and its access mode.
type ConnectorCapability struct {
	Enabled  bool `yaml:"enabled" mapstructure:"enabled"`
	ReadOnly bool `yaml:"read_only" mapstructure:"read_only"`
}

// DIDConfig holds configuration for DID identity system.
type DIDConfig struct {
	Enabled          bool   `yaml:"enabled" mapstructure:"enabled" default:"true"`
	enabledSet       bool   `yaml:"-" mapstructure:"-"`
	Method           string `yaml:"method" mapstructure:"method" default:"did:key"`
	KeyAlgorithm     string `yaml:"key_algorithm" mapstructure:"key_algorithm" default:"Ed25519"`
	DerivationMethod string `yaml:"derivation_method" mapstructure:"derivation_method" default:"BIP32"`
	KeyRotationDays  int    `yaml:"key_rotation_days" mapstructure:"key_rotation_days" default:"90"`
	// ServerID pins which stored DID registry this control plane owns. When
	// empty, the existing registry is found automatically; set it only when
	// several registries share one database.
	ServerID       string              `yaml:"server_id" mapstructure:"server_id"`
	VCRequirements VCRequirements      `yaml:"vc_requirements" mapstructure:"vc_requirements"`
	Keystore       KeystoreConfig      `yaml:"keystore" mapstructure:"keystore"`
	Authorization  AuthorizationConfig `yaml:"authorization" mapstructure:"authorization"`
}

const (
	DefaultPendingApprovalPolicy           = "wait"
	DefaultPendingApprovalWaitTimeout      = 30 * time.Minute
	DefaultMaxPendingApprovalCallsPerAgent = 100
	DefaultMaxPendingApprovalCallsTotal    = 1000
	DefaultPostApprovalReadyGrace          = 15 * time.Second
)

// UnmarshalYAML records whether enabled was explicitly configured, including
// the otherwise indistinguishable enabled: false value.
func (c *DIDConfig) UnmarshalYAML(node *yaml.Node) error {
	type plain DIDConfig
	var decoded plain
	if err := node.Decode(&decoded); err != nil {
		return err
	}
	*c = DIDConfig(decoded)
	for i := 0; i+1 < len(node.Content); i += 2 {
		if node.Content[i].Value == "enabled" {
			c.enabledSet = true
			break
		}
	}
	return nil
}

// AuthorizationConfig holds configuration for VC-based authorization.
type AuthorizationConfig struct {
	// Enabled determines if the authorization system is active
	Enabled bool `yaml:"enabled" mapstructure:"enabled" default:"false"`
	// DIDAuthEnabled enables DID-based authentication on API routes
	DIDAuthEnabled bool `yaml:"did_auth_enabled" mapstructure:"did_auth_enabled" default:"false"`
	// Domain is the domain used for did:web identifiers (e.g., "localhost:8080")
	Domain string `yaml:"domain" mapstructure:"domain" default:"localhost:8080"`
	// TimestampWindowSeconds is the allowed time drift for DID signature timestamps
	TimestampWindowSeconds int64 `yaml:"timestamp_window_seconds" mapstructure:"timestamp_window_seconds" default:"300"`
	// DefaultApprovalDurationHours is the default duration for permission approvals
	DefaultApprovalDurationHours int `yaml:"default_approval_duration_hours" mapstructure:"default_approval_duration_hours" default:"720"`
	// AdminToken is a separate token required for admin operations (tag approval,
	// policy management) and /debug/pprof endpoints. Send it with X-Admin-Token.
	// If empty, these routes fall back to the standard API key.
	AdminToken string `yaml:"admin_token" mapstructure:"admin_token"`
	// InternalToken is sent as Authorization: Bearer header when the control plane
	// forwards execution requests to agents. Agents with RequireOriginAuth enabled
	// validate this token, preventing direct access to their HTTP ports.
	InternalToken string `yaml:"internal_token" mapstructure:"internal_token"`
	// TagApprovalRules configures how proposed tags are handled at registration time.
	// Default mode is "auto" (all tags auto-approved) for backward compatibility.
	TagApprovalRules TagApprovalRulesConfig `yaml:"tag_approval_rules" mapstructure:"tag_approval_rules"`
	// AccessPolicies defines tag-based authorization policies for cross-agent calls.
	AccessPolicies []AccessPolicyConfig `yaml:"access_policies" mapstructure:"access_policies"`
	// DefaultDeny, when true, causes the permission middleware to return 403 if
	// no access policy matches a request. Default false preserves the existing
	// behavior of allowing unmatched requests (backward compat for untagged agents).
	DefaultDeny bool `yaml:"default_deny" mapstructure:"default_deny" default:"false"`
	// PendingApprovalPolicy controls how calls to agents in pending_approval status
	// are handled: "wait" (default) holds calls until tag approval is decided, while
	// "reject" immediately returns HTTP 503 agent_pending_approval.
	PendingApprovalPolicy string `yaml:"pending_approval_policy" mapstructure:"pending_approval_policy"`
	// PendingApprovalWaitTimeout bounds how long a call may wait for tag approval
	// before timing out (default 30m; non-positive values normalize to 30m).
	PendingApprovalWaitTimeout time.Duration `yaml:"pending_approval_wait_timeout" mapstructure:"pending_approval_wait_timeout"`
	// MaxPendingApprovalCallsPerAgent caps the number of active held calls per target agent (default 100).
	MaxPendingApprovalCallsPerAgent int `yaml:"max_pending_approval_calls_per_agent" mapstructure:"max_pending_approval_calls_per_agent"`
	// MaxPendingApprovalCallsTotal caps the total number of active held calls across all agents (default 1000).
	MaxPendingApprovalCallsTotal int `yaml:"max_pending_approval_calls_total" mapstructure:"max_pending_approval_calls_total"`
	// PostApprovalReadyGrace is the dial-retry grace window after an agent's tags are
	// approved, absorbing the SDK startup poll gap before its HTTP server binds (default 15s).
	PostApprovalReadyGrace time.Duration `yaml:"post_approval_ready_grace" mapstructure:"post_approval_ready_grace"`
}

// EffectivePendingApprovalPolicy returns the normalized policy ("wait" or "reject").
// Empty or "wait" selects "wait"; "reject" or any unrecognized non-empty value fails safe to "reject".
func (c AuthorizationConfig) EffectivePendingApprovalPolicy() string {
	val := strings.TrimSpace(c.PendingApprovalPolicy)
	if val == "" || strings.EqualFold(val, DefaultPendingApprovalPolicy) {
		return DefaultPendingApprovalPolicy
	}
	if strings.EqualFold(val, "reject") {
		return "reject"
	}
	return "reject"
}

// HoldPendingApprovalEnabled reports whether calls to pending_approval agents should be held.
func (c AuthorizationConfig) HoldPendingApprovalEnabled() bool {
	return c.EffectivePendingApprovalPolicy() != "reject"
}

// EffectivePendingApprovalWaitTimeout returns the bounded wait ceiling (<= 0 normalizes to 30m).
func (c AuthorizationConfig) EffectivePendingApprovalWaitTimeout() time.Duration {
	if c.PendingApprovalWaitTimeout <= 0 {
		return DefaultPendingApprovalWaitTimeout
	}
	return c.PendingApprovalWaitTimeout
}

// EffectiveMaxPendingApprovalCallsPerAgent returns the per-agent hold queue cap (default 100).
func (c AuthorizationConfig) EffectiveMaxPendingApprovalCallsPerAgent() int {
	if c.MaxPendingApprovalCallsPerAgent <= 0 {
		return DefaultMaxPendingApprovalCallsPerAgent
	}
	return c.MaxPendingApprovalCallsPerAgent
}

// EffectiveMaxPendingApprovalCallsTotal returns the global hold queue cap (default 1000).
func (c AuthorizationConfig) EffectiveMaxPendingApprovalCallsTotal() int {
	if c.MaxPendingApprovalCallsTotal <= 0 {
		return DefaultMaxPendingApprovalCallsTotal
	}
	return c.MaxPendingApprovalCallsTotal
}

// EffectivePostApprovalReadyGrace returns the post-approval dial-retry grace window (default 15s).
func (c AuthorizationConfig) EffectivePostApprovalReadyGrace() time.Duration {
	if c.PostApprovalReadyGrace <= 0 {
		return DefaultPostApprovalReadyGrace
	}
	return c.PostApprovalReadyGrace
}

// TagApprovalRulesConfig configures tag approval behavior at registration.
type TagApprovalRulesConfig struct {
	// DefaultMode is the approval mode for tags not matching any rule: "auto", "manual", or "forbidden".
	// Default: "auto" (backward compat — all tags auto-approved when no rules configured).
	DefaultMode string            `yaml:"default_mode" mapstructure:"default_mode"`
	Rules       []TagApprovalRule `yaml:"rules" mapstructure:"rules"`
}

// TagApprovalRule defines the approval mode for a set of tags.
type TagApprovalRule struct {
	Tags     []string `yaml:"tags" mapstructure:"tags"`
	Approval string   `yaml:"approval" mapstructure:"approval"` // "auto", "manual", "forbidden"
	Reason   string   `yaml:"reason" mapstructure:"reason"`
}

// AccessPolicyConfig defines a tag-based authorization policy for cross-agent calls.
type AccessPolicyConfig struct {
	Name           string                      `yaml:"name" mapstructure:"name"`
	CallerTags     []string                    `yaml:"caller_tags" mapstructure:"caller_tags"`
	TargetTags     []string                    `yaml:"target_tags" mapstructure:"target_tags"`
	AllowFunctions []string                    `yaml:"allow_functions" mapstructure:"allow_functions"`
	DenyFunctions  []string                    `yaml:"deny_functions" mapstructure:"deny_functions"`
	Constraints    map[string]ConstraintConfig `yaml:"constraints" mapstructure:"constraints"`
	Action         string                      `yaml:"action" mapstructure:"action"`     // "allow" or "deny"
	Priority       int                         `yaml:"priority" mapstructure:"priority"` // higher = evaluated first
}

// ConstraintConfig defines a parameter constraint for a policy.
type ConstraintConfig struct {
	Operator string `yaml:"operator" mapstructure:"operator"` // "<=", ">=", "==", "!=", "<", ">"
	Value    any    `yaml:"value" mapstructure:"value"`
}

// VCRequirements holds VC generation requirements.
type VCRequirements struct {
	RequireVCForRegistration    bool   `yaml:"require_vc_registration" mapstructure:"require_vc_registration" default:"true"`
	requireVCForRegistrationSet bool   `yaml:"-" mapstructure:"-"`
	RequireVCForExecution       bool   `yaml:"require_vc_execution" mapstructure:"require_vc_execution" default:"true"`
	requireVCForExecutionSet    bool   `yaml:"-" mapstructure:"-"`
	RequireVCForCrossAgent      bool   `yaml:"require_vc_cross_agent" mapstructure:"require_vc_cross_agent" default:"true"`
	requireVCForCrossAgentSet   bool   `yaml:"-" mapstructure:"-"`
	StoreInputOutput            bool   `yaml:"store_input_output" mapstructure:"store_input_output" default:"false"`
	HashSensitiveData           bool   `yaml:"hash_sensitive_data" mapstructure:"hash_sensitive_data" default:"true"`
	hashSensitiveDataSet        bool   `yaml:"-" mapstructure:"-"`
	PersistExecutionVC          bool   `yaml:"persist_execution_vc" mapstructure:"persist_execution_vc" default:"true"`
	persistExecutionVCSet       bool   `yaml:"-" mapstructure:"-"`
	StorageMode                 string `yaml:"storage_mode" mapstructure:"storage_mode" default:"inline"`
}

// UnmarshalYAML records which default-true VC requirement booleans were
// explicitly configured so ApplyDefaults preserves an explicit false.
func (c *VCRequirements) UnmarshalYAML(node *yaml.Node) error {
	type plain VCRequirements
	var decoded plain
	if err := node.Decode(&decoded); err != nil {
		return err
	}
	*c = VCRequirements(decoded)
	for i := 0; i+1 < len(node.Content); i += 2 {
		switch node.Content[i].Value {
		case "require_vc_registration":
			c.requireVCForRegistrationSet = true
		case "require_vc_execution":
			c.requireVCForExecutionSet = true
		case "require_vc_cross_agent":
			c.requireVCForCrossAgentSet = true
		case "hash_sensitive_data":
			c.hashSensitiveDataSet = true
		case "persist_execution_vc":
			c.persistExecutionVCSet = true
		}
	}
	return nil
}

// KeystoreConfig holds keystore configuration.
type KeystoreConfig struct {
	Type                 string `yaml:"type" mapstructure:"type" default:"local"`
	Path                 string `yaml:"path" mapstructure:"path" default:"./data/keys"`
	Encryption           string `yaml:"encryption" mapstructure:"encryption" default:"AES-256-GCM"`
	EncryptionPassphrase string `yaml:"encryption_passphrase" mapstructure:"encryption_passphrase"`
	BackupEnabled        bool   `yaml:"backup_enabled" mapstructure:"backup_enabled" default:"true"`
	backupEnabledSet     bool   `yaml:"-" mapstructure:"-"`
	BackupInterval       string `yaml:"backup_interval" mapstructure:"backup_interval" default:"24h"`
}

// UnmarshalYAML records whether backup_enabled was explicitly configured so
// ApplyDefaults preserves an explicit false.
func (c *KeystoreConfig) UnmarshalYAML(node *yaml.Node) error {
	type plain KeystoreConfig
	var decoded plain
	if err := node.Decode(&decoded); err != nil {
		return err
	}
	*c = KeystoreConfig(decoded)
	for i := 0; i+1 < len(node.Content); i += 2 {
		if node.Content[i].Value == "backup_enabled" {
			c.backupEnabledSet = true
			break
		}
	}
	return nil
}

// BindDIDEnvVars binds AGENTFIELD_FEATURES_DID_* environment variables on v.
// Viper's AutomaticEnv causes IsSet to report true for unset-in-YAML env vars
// while Unmarshal leaves unbound keys at their zero value; binding them ensures
// both server entry points unmarshal and detect DID env overrides identically.
func BindDIDEnvVars(v *viper.Viper) {
	if v == nil {
		return
	}
	bindings := [][2]string{
		{"features.did.enabled", "AGENTFIELD_FEATURES_DID_ENABLED"},
		{"features.did.method", "AGENTFIELD_FEATURES_DID_METHOD"},
		{"features.did.key_algorithm", "AGENTFIELD_FEATURES_DID_KEY_ALGORITHM"},
		{"features.did.derivation_method", "AGENTFIELD_FEATURES_DID_DERIVATION_METHOD"},
		{"features.did.key_rotation_days", "AGENTFIELD_FEATURES_DID_KEY_ROTATION_DAYS"},
		{"features.did.vc_requirements.require_vc_registration", "AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_REGISTRATION"},
		{"features.did.vc_requirements.require_vc_execution", "AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION"},
		{"features.did.vc_requirements.require_vc_cross_agent", "AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_CROSS_AGENT"},
		{"features.did.vc_requirements.store_input_output", "AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORE_INPUT_OUTPUT"},
		{"features.did.vc_requirements.hash_sensitive_data", "AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_HASH_SENSITIVE_DATA"},
		{"features.did.vc_requirements.persist_execution_vc", "AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_PERSIST_EXECUTION_VC"},
		{"features.did.vc_requirements.storage_mode", "AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORAGE_MODE"},
		{"features.did.keystore.type", "AGENTFIELD_FEATURES_DID_KEYSTORE_TYPE"},
		{"features.did.keystore.path", "AGENTFIELD_FEATURES_DID_KEYSTORE_PATH"},
		{"features.did.keystore.encryption", "AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION"},
		{"features.did.keystore.encryption_passphrase", "AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION_PASSPHRASE"},
		{"features.did.keystore.backup_enabled", "AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_ENABLED"},
		{"features.did.keystore.backup_interval", "AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_INTERVAL"},
	}
	for _, b := range bindings {
		_ = v.BindEnv(b[0], b[1])
	}
}

// MarkDIDConfigIfSet preserves Viper's key-presence information for default-true
// DID, VC-requirement, and keystore booleans so ApplyDefaults honors explicit false.
func MarkDIDConfigIfSet(v *viper.Viper, cfg *Config) {
	if v == nil || cfg == nil {
		return
	}
	if v.IsSet("features.did.enabled") {
		cfg.Features.DID.enabledSet = true
	}
	if v.IsSet("features.did.vc_requirements.require_vc_registration") {
		cfg.Features.DID.VCRequirements.requireVCForRegistrationSet = true
	}
	if v.IsSet("features.did.vc_requirements.require_vc_execution") {
		cfg.Features.DID.VCRequirements.requireVCForExecutionSet = true
	}
	if v.IsSet("features.did.vc_requirements.require_vc_cross_agent") {
		cfg.Features.DID.VCRequirements.requireVCForCrossAgentSet = true
	}
	if v.IsSet("features.did.vc_requirements.hash_sensitive_data") {
		cfg.Features.DID.VCRequirements.hashSensitiveDataSet = true
	}
	if v.IsSet("features.did.vc_requirements.persist_execution_vc") {
		cfg.Features.DID.VCRequirements.persistExecutionVCSet = true
	}
	if v.IsSet("features.did.keystore.backup_enabled") {
		cfg.Features.DID.Keystore.backupEnabledSet = true
	}
}

// APIConfig holds configuration for API settings
type APIConfig struct {
	CORS CORSConfig `yaml:"cors" mapstructure:"cors"`
	Auth AuthConfig `yaml:"auth" mapstructure:"auth"`
}

// CORSConfig holds CORS configuration
type CORSConfig struct {
	AllowedOrigins   []string `yaml:"allowed_origins" mapstructure:"allowed_origins"`
	AllowedMethods   []string `yaml:"allowed_methods" mapstructure:"allowed_methods"`
	AllowedHeaders   []string `yaml:"allowed_headers" mapstructure:"allowed_headers"`
	ExposedHeaders   []string `yaml:"exposed_headers" mapstructure:"exposed_headers"`
	AllowCredentials bool     `yaml:"allow_credentials" mapstructure:"allow_credentials"`
}

// AuthConfig holds API authentication configuration.
type AuthConfig struct {
	// APIKey is checked against headers or query params. Empty disables auth.
	APIKey string `yaml:"api_key" mapstructure:"api_key"`
	// SkipPaths allows bypassing auth for specific endpoints (e.g., health).
	SkipPaths []string `yaml:"skip_paths" mapstructure:"skip_paths"`
}

// StorageConfig is an alias of the storage layer's configuration so callers can
// work with a single definition while keeping the canonical struct colocated
// with the implementation in the storage package.
type StorageConfig = storage.StorageConfig

// DefaultConfigPath is the default path for the af configuration file.
const DefaultConfigPath = "agentfield.yaml" // Or "./agentfield.yaml", "config/agentfield.yaml" depending on convention

// LoadConfig reads the configuration from the given path or default paths.
func LoadConfig(configPath string) (*Config, error) {
	if configPath == "" {
		configPath = DefaultConfigPath
	}

	// Check if the specific path exists
	if _, err := os.Stat(configPath); os.IsNotExist(err) {
		// Fallback: try to find it in common locations relative to executable or CWD
		// This part might need more sophisticated logic depending on project structure
		// For now, let's assume configPath is either absolute or relative to CWD.
		// If not found, try a common "config/" subdirectory
		altPath := filepath.Join("config", "agentfield.yaml")
		if _, err2 := os.Stat(altPath); err2 == nil {
			configPath = altPath
		} else {
			// If still not found, return the original error for the specified/default path
			return nil, fmt.Errorf("configuration file not found at %s or default locations: %w", configPath, err)
		}
	}

	data, err := os.ReadFile(configPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read configuration file %s: %w", configPath, err)
	}

	var cfg Config
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to parse configuration file %s: %w", configPath, err)
	}

	ApplyDefaults(&cfg)

	// Apply environment variable overrides
	ApplyEnvOverrides(&cfg)
	if err := cfg.Observability.Webhook.Validate(); err != nil {
		return nil, err
	}

	return &cfg, nil
}

// ApplyDefaults fills values that should be stable across config loaders.
func ApplyDefaults(cfg *Config) {
	nodeHealth := &cfg.AgentField.NodeHealth
	if nodeHealth.AgentOrphanReapEnabled == nil {
		enabled := true
		nodeHealth.AgentOrphanReapEnabled = &enabled
	}
	cleanup := &cfg.AgentField.ExecutionCleanup
	// Cleanup is enabled by default so stale executions are still swept even
	// when retention is disabled. A zero retention period intentionally means
	// that finished rows are kept forever.
	if !cleanup.enabledSet && !cleanup.Enabled {
		cleanup.Enabled = true
	}
	if cleanup.CleanupInterval <= 0 {
		if cleanup.CleanupInterval < 0 {
			log.Printf("warning: execution cleanup interval %s is invalid; using %s", cleanup.CleanupInterval, DefaultExecutionCleanupInterval)
		}
		cleanup.CleanupInterval = DefaultExecutionCleanupInterval
	}
	if cleanup.StaleExecutionTimeout == 0 {
		cleanup.StaleExecutionTimeout = 30 * time.Minute
	}
	if cleanup.BatchSize <= 0 {
		cleanup.BatchSize = 200
	}
	if cleanup.PreserveRecentDuration == 0 {
		cleanup.PreserveRecentDuration = time.Hour
	}
	if cleanup.RetryBackoff == 0 {
		cleanup.RetryBackoff = 30 * time.Second
	}
	if cleanup.PayloadOrphanGrace <= 0 {
		cleanup.PayloadOrphanGrace = time.Hour
	}
	if cleanup.OfflineHoldCeiling <= 0 {
		cleanup.OfflineHoldCeiling = DefaultOfflineHoldCeiling
	}
	if !cfg.AgentField.ExecutionQueue.agentCallTimeoutSet && cfg.AgentField.ExecutionQueue.AgentCallTimeout == 0 {
		cfg.AgentField.ExecutionQueue.AgentCallTimeout = DefaultAgentCallTimeout
	}
	if cfg.AgentField.ARD.Publish.DefaultType == "" {
		cfg.AgentField.ARD.Publish.DefaultType = "application/openapi+json"
	}
	if len(cfg.AgentField.ARD.Publish.IncludeHealthStatuses) == 0 {
		cfg.AgentField.ARD.Publish.IncludeHealthStatuses = []string{"active", "unknown"}
	}
	if cfg.AgentField.ARD.External.DefaultSearchLimit <= 0 {
		cfg.AgentField.ARD.External.DefaultSearchLimit = 10
	}
	if cfg.Telemetry.Mode == "" {
		cfg.Telemetry.Mode = "anonymous"
	}
	if cfg.Telemetry.Endpoint == "" {
		cfg.Telemetry.Endpoint = "https://agentfield.ai/api/oss/telemetry"
	}
	if cfg.Telemetry.Timeout <= 0 {
		cfg.Telemetry.Timeout = 800 * time.Millisecond
	}
	if cfg.AgentField.ShutdownTimeout <= 0 {
		cfg.AgentField.ShutdownTimeout = 30 * time.Second
	}
	if cfg.Logging.Level == "" {
		cfg.Logging.Level = "info"
	}
	authCfg := &cfg.Features.DID.Authorization
	if raw := strings.TrimSpace(authCfg.PendingApprovalPolicy); raw != "" && !strings.EqualFold(raw, "wait") && !strings.EqualFold(raw, "reject") {
		log.Printf("warning: unknown pending_approval_policy %q; failing safe to \"reject\"", raw)
	}
	authCfg.PendingApprovalPolicy = authCfg.EffectivePendingApprovalPolicy()
	authCfg.PendingApprovalWaitTimeout = authCfg.EffectivePendingApprovalWaitTimeout()
	authCfg.MaxPendingApprovalCallsPerAgent = authCfg.EffectiveMaxPendingApprovalCallsPerAgent()
	authCfg.MaxPendingApprovalCallsTotal = authCfg.EffectiveMaxPendingApprovalCallsTotal()
	authCfg.PostApprovalReadyGrace = authCfg.EffectivePostApprovalReadyGrace()
	applyDIDDefaults(&cfg.Features.DID)
}

// ApplyDIDDefaults fills only the DID / VC-requirement / keystore defaults,
// leaving every other field of cfg untouched. Callers that have already
// settled the rest of their configuration (the --vc-execution flag branches
// of the server entry points) use it instead of ApplyDefaults so that an
// explicit zero or false elsewhere in the config is not reset. It is nil-safe.
func ApplyDIDDefaults(cfg *Config) {
	if cfg == nil {
		return
	}
	applyDIDDefaults(&cfg.Features.DID)
}

func applyDIDDefaults(did *DIDConfig) {
	if !did.enabledSet && !did.Enabled {
		did.Enabled = true
	}
	if !did.Enabled {
		return
	}
	applyDIDSubDefaults(did)
}

func applyDIDSubDefaults(did *DIDConfig) {
	if did.Method == "" {
		did.Method = "did:key"
	}
	if did.KeyAlgorithm == "" {
		did.KeyAlgorithm = "Ed25519"
	}
	if did.DerivationMethod == "" {
		did.DerivationMethod = "BIP32"
	}
	if did.KeyRotationDays == 0 {
		did.KeyRotationDays = 90
	}
	if did.Keystore.Type == "" {
		did.Keystore.Type = "local"
	}
	if did.Keystore.Path == "" {
		did.Keystore.Path = "./data/keys"
	}
	if did.Keystore.Encryption == "" {
		did.Keystore.Encryption = "AES-256-GCM"
	}
	if !did.Keystore.backupEnabledSet && !did.Keystore.BackupEnabled {
		did.Keystore.BackupEnabled = true
	}
	if did.Keystore.BackupInterval == "" {
		did.Keystore.BackupInterval = "24h"
	}
	if !did.VCRequirements.requireVCForRegistrationSet && !did.VCRequirements.RequireVCForRegistration {
		did.VCRequirements.RequireVCForRegistration = true
	}
	if !did.VCRequirements.requireVCForExecutionSet && !did.VCRequirements.RequireVCForExecution {
		did.VCRequirements.RequireVCForExecution = true
	}
	if !did.VCRequirements.requireVCForCrossAgentSet && !did.VCRequirements.RequireVCForCrossAgent {
		did.VCRequirements.RequireVCForCrossAgent = true
	}
	if !did.VCRequirements.hashSensitiveDataSet && !did.VCRequirements.HashSensitiveData {
		did.VCRequirements.HashSensitiveData = true
	}
	if !did.VCRequirements.persistExecutionVCSet && !did.VCRequirements.PersistExecutionVC {
		did.VCRequirements.PersistExecutionVC = true
	}
	if did.VCRequirements.StorageMode == "" {
		did.VCRequirements.StorageMode = "inline"
	}
}

// ApplyEnvOverrides applies environment variable overrides to the config.
// Environment variables take precedence over YAML config values.
// Exported so the main server startup (which uses Viper for file loading)
// can call it after Viper unmarshal to apply the shorter env var names.
func ApplyEnvOverrides(cfg *Config) {
	if host, set := os.LookupEnv("AGENTFIELD_HOST"); set {
		cfg.AgentField.Host = host
	}
	applyBoolEnv("AGENTFIELD_RUN_OWNER_REQUIRE_PROOF", &cfg.AgentField.RunOwner.RequireProof)
	if val := os.Getenv("AGENTFIELD_RUN_OWNER_PROOF_KEY"); val != "" {
		cfg.AgentField.RunOwner.ProofKey = val
	}
	// Knowledge / embedding overrides. OPENAI_API_KEY is the standard OpenAI env
	// var; AGENTFIELD_KNOWLEDGE_* allow explicit control.
	if val := os.Getenv("OPENAI_API_KEY"); val != "" && cfg.Features.Knowledge.OpenAI.APIKey == "" {
		cfg.Features.Knowledge.OpenAI.APIKey = strings.TrimSpace(val)
	}
	if val := os.Getenv("AGENTFIELD_KNOWLEDGE_OPENAI_API_KEY"); val != "" {
		cfg.Features.Knowledge.OpenAI.APIKey = strings.TrimSpace(val)
	}
	if val := os.Getenv("AGENTFIELD_KNOWLEDGE_PROVIDER"); val != "" {
		cfg.Features.Knowledge.Provider = strings.TrimSpace(val)
	}
	if val := os.Getenv("AGENTFIELD_KNOWLEDGE_OPENAI_MODEL"); val != "" {
		cfg.Features.Knowledge.OpenAI.Model = strings.TrimSpace(val)
	}
	if val := os.Getenv("AGENTFIELD_KNOWLEDGE_ENABLED"); val != "" {
		enabled := parseEnvBool(val)
		cfg.Features.Knowledge.Enabled = &enabled
	}

	if val := os.Getenv("AGENTFIELD_DID_SERVER_ID"); val != "" {
		cfg.Features.DID.ServerID = strings.TrimSpace(val)
	}

	// Embedded MCP server toggle. Enabled by default; set to a falsey value to
	// make the /mcp route return 404.
	if val := os.Getenv("AGENTFIELD_MCP_ENABLED"); val != "" {
		enabled := parseEnvBool(val)
		cfg.Features.MCP.Enabled = &enabled
	}

	if val := os.Getenv("AGENTFIELD_ARD_ENABLED"); val != "" {
		cfg.AgentField.ARD.Enabled = parseEnvBool(val)
	}
	if val := os.Getenv("AGENTFIELD_ARD_PUBLIC_BASE_URL"); val != "" {
		cfg.AgentField.ARD.PublicBaseURL = strings.TrimRight(strings.TrimSpace(val), "/")
	}
	if val := os.Getenv("AGENTFIELD_ARD_PUBLISHER_DOMAIN"); val != "" {
		cfg.AgentField.ARD.PublisherDomain = strings.TrimSpace(val)
	}
	if val := os.Getenv("AGENTFIELD_ARD_PUBLISH_ENABLED"); val != "" {
		cfg.AgentField.ARD.Publish.Enabled = parseEnvBool(val)
	}
	if val := os.Getenv("AGENTFIELD_ARD_REGISTRY_ENABLED"); val != "" {
		cfg.AgentField.ARD.Registry.Enabled = parseEnvBool(val)
	}
	if val := os.Getenv("AGENTFIELD_ARD_REGISTRY_PUBLIC"); val != "" {
		cfg.AgentField.ARD.Registry.Public = parseEnvBool(val)
	}
	if val := os.Getenv("AGENTFIELD_ARD_EXTERNAL_SEARCH_ENABLED"); val != "" {
		cfg.AgentField.ARD.External.SearchEnabled = parseEnvBool(val)
	}
	if val := os.Getenv("AGENTFIELD_ARD_EXTERNAL_INVOCATION_ENABLED"); val != "" {
		cfg.AgentField.ARD.External.InvocationEnabled = parseEnvBool(val)
	}
	if val := os.Getenv("AGENTFIELD_ARD_EXTERNAL_ALLOWED_REGISTRIES"); val != "" {
		cfg.AgentField.ARD.External.AllowedRegistries = splitEnvCSV(val)
	}

	// API Authentication
	if apiKey := os.Getenv("AGENTFIELD_API_KEY"); apiKey != "" {
		cfg.API.Auth.APIKey = apiKey
	}
	// Also support the nested path format for consistency
	if apiKey := os.Getenv("AGENTFIELD_API_AUTH_API_KEY"); apiKey != "" {
		cfg.API.Auth.APIKey = apiKey
	}

	// Local storage paths. Like the CORS keys below, these are absent when no
	// config file is loaded, so viper's AutomaticEnv never resolves the
	// documented AGENTFIELD_STORAGE_LOCAL_* names.
	if val := strings.TrimSpace(os.Getenv("AGENTFIELD_STORAGE_LOCAL_DATABASE_PATH")); val != "" {
		cfg.Storage.Local.DatabasePath = val
	}
	if val := strings.TrimSpace(os.Getenv("AGENTFIELD_STORAGE_LOCAL_KV_STORE_PATH")); val != "" {
		cfg.Storage.Local.KVStorePath = val
	}

	// CORS. These keys are absent when no config file is loaded, so viper's
	// AutomaticEnv never resolves the documented AGENTFIELD_API_CORS_* names.
	if val := os.Getenv("AGENTFIELD_API_CORS_ALLOWED_ORIGINS"); val != "" {
		cfg.API.CORS.AllowedOrigins = splitEnvCSV(val)
	}
	if val := os.Getenv("AGENTFIELD_API_CORS_ALLOWED_METHODS"); val != "" {
		cfg.API.CORS.AllowedMethods = splitEnvCSV(val)
	}
	if val := os.Getenv("AGENTFIELD_API_CORS_ALLOWED_HEADERS"); val != "" {
		cfg.API.CORS.AllowedHeaders = splitEnvCSV(val)
	}
	if val := os.Getenv("AGENTFIELD_API_CORS_EXPOSED_HEADERS"); val != "" {
		cfg.API.CORS.ExposedHeaders = splitEnvCSV(val)
	}
	if val := os.Getenv("AGENTFIELD_API_CORS_ALLOW_CREDENTIALS"); val != "" {
		cfg.API.CORS.AllowCredentials = parseEnvBool(val)
	}

	if val := os.Getenv("AGENTFIELD_REGISTRATION_SERVERLESS_DISCOVERY_ALLOWED_HOSTS"); val != "" {
		parts := strings.Split(val, ",")
		cfg.AgentField.Registration.ServerlessDiscoveryAllowedHosts = cfg.AgentField.Registration.ServerlessDiscoveryAllowedHosts[:0]
		for _, part := range parts {
			trimmed := strings.TrimSpace(part)
			if trimmed != "" {
				cfg.AgentField.Registration.ServerlessDiscoveryAllowedHosts = append(cfg.AgentField.Registration.ServerlessDiscoveryAllowedHosts, trimmed)
			}
		}
	}

	if val := os.Getenv("AGENTFIELD_REGISTRATION_AGENT_ENDPOINT_STRICT"); val != "" {
		cfg.AgentField.Registration.AgentEndpointStrict = parseEnvBool(val)
	}
	if val, exists := os.LookupEnv("AGENTFIELD_REGISTRATION_AGENT_ENDPOINT_ALLOWED_HOSTS"); exists {
		cfg.AgentField.Registration.AgentEndpointAllowedHosts = splitEnvCSV(val)
	}

	if val := os.Getenv("AGENTFIELD_WEBHOOK_ALLOWED_HOSTS"); val != "" {
		parts := strings.Split(val, ",")
		cfg.AgentField.Registration.WebhookAllowedHosts = cfg.AgentField.Registration.WebhookAllowedHosts[:0]
		for _, part := range parts {
			trimmed := strings.TrimSpace(part)
			if trimmed != "" {
				cfg.AgentField.Registration.WebhookAllowedHosts = append(cfg.AgentField.Registration.WebhookAllowedHosts, trimmed)
			}
		}
	}

	// Shutdown timeout override. The SDKs accept bare seconds ("30") as well
	// as Go durations ("30s", "5m") for the same variable name, so accept both
	// here too instead of silently keeping the default.
	if val := os.Getenv("AGENTFIELD_SHUTDOWN_TIMEOUT"); val != "" {
		if d, ok := parseShutdownTimeout(val); ok {
			cfg.AgentField.ShutdownTimeout = d
		} else {
			fmt.Fprintf(os.Stderr, "Warning: invalid AGENTFIELD_SHUTDOWN_TIMEOUT=%q; keeping %s\n", val, cfg.AgentField.ShutdownTimeout)
		}
	}
	if val := os.Getenv("AGENTFIELD_SHUTDOWN_MIN_DELAY"); val != "" {
		if d, ok := parseNonNegativeDuration(val); ok {
			cfg.AgentField.ShutdownMinDelay = d
		} else {
			fmt.Fprintf(os.Stderr, "Warning: invalid AGENTFIELD_SHUTDOWN_MIN_DELAY=%q; keeping %s\n", val, cfg.AgentField.ShutdownMinDelay)
		}
	}

	// Node health monitoring overrides
	if val := os.Getenv("AGENTFIELD_HEALTH_CHECK_INTERVAL"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeHealth.CheckInterval = d
		}
	}
	if val := os.Getenv("AGENTFIELD_HEALTH_CHECK_TIMEOUT"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeHealth.CheckTimeout = d
		}
	}
	if val := os.Getenv("AGENTFIELD_HEALTH_CONSECUTIVE_FAILURES"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.NodeHealth.ConsecutiveFailures = i
		}
	}
	if val := os.Getenv("AGENTFIELD_HEALTH_RECOVERY_DEBOUNCE"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeHealth.RecoveryDebounce = d
		}
	}
	if val := os.Getenv("AGENTFIELD_HEARTBEAT_STALE_THRESHOLD"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeHealth.HeartbeatStaleThreshold = d
		}
	}
	if val := os.Getenv("AGENTFIELD_AGENT_RESTART_GRACE"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeHealth.AgentRestartGrace = d
		}
	}
	if val := os.Getenv("AGENTFIELD_AGENT_DRAIN_GRACE"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeHealth.AgentDrainGrace = d
		}
	}
	applyOptionalBoolEnv("AGENTFIELD_AGENT_ORPHAN_REAP_ENABLED", &cfg.AgentField.NodeHealth.AgentOrphanReapEnabled)
	applyOptionalBoolEnv("AGENTFIELD_RESUME_INTERRUPTED_RUNS", &cfg.AgentField.NodeHealth.ResumeInterruptedRuns)
	if val := os.Getenv("AGENTFIELD_RESUME_INTERRUPTED_MAX_ATTEMPTS"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.NodeHealth.ResumeInterruptedMaxAttempts = i
		}
	}
	if val := os.Getenv("AGENTFIELD_RESUME_INTERRUPTED_WINDOW"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeHealth.ResumeInterruptedWindow = d
		}
	}
	if val := os.Getenv("AGENTFIELD_RESUME_INTERRUPTED_LIMIT"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.NodeHealth.ResumeInterruptedLimit = i
		}
	}
	if val := os.Getenv("AGENTFIELD_RESUME_INTERRUPTED_DELAY"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeHealth.ResumeInterruptedDelay = d
		}
	}

	// LLM health monitoring overrides
	if val := os.Getenv("AGENTFIELD_LLM_HEALTH_ENABLED"); val != "" {
		cfg.AgentField.LLMHealth.Enabled = val == "true" || val == "1"
	}
	if val := os.Getenv("AGENTFIELD_LLM_HEALTH_CHECK_INTERVAL"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.LLMHealth.CheckInterval = d
		}
	}
	if val := os.Getenv("AGENTFIELD_LLM_HEALTH_CHECK_TIMEOUT"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.LLMHealth.CheckTimeout = d
		}
	}
	if val := os.Getenv("AGENTFIELD_LLM_HEALTH_FAILURE_THRESHOLD"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.LLMHealth.FailureThreshold = i
		}
	}
	if val := os.Getenv("AGENTFIELD_LLM_HEALTH_RECOVERY_TIMEOUT"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.LLMHealth.RecoveryTimeout = d
		}
	}
	// Single LLM endpoint via env var (convenience for simple setups)
	if val := os.Getenv("AGENTFIELD_LLM_HEALTH_ENDPOINT"); val != "" {
		name := os.Getenv("AGENTFIELD_LLM_HEALTH_ENDPOINT_NAME")
		if name == "" {
			name = "default"
		}
		cfg.AgentField.LLMHealth.Endpoints = append(cfg.AgentField.LLMHealth.Endpoints, LLMEndpoint{
			Name: name,
			URL:  val,
		})
	}

	// Execution queue overrides
	if val := os.Getenv("AGENTFIELD_MAX_CONCURRENT_PER_AGENT"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.ExecutionQueue.MaxConcurrentPerAgent = i
		}
	}

	// Execution retry overrides
	if applyBoolEnv("AGENTFIELD_EXECUTION_CLEANUP_ENABLED", &cfg.AgentField.ExecutionCleanup.Enabled) {
		cfg.AgentField.ExecutionCleanup.enabledSet = true
	}
	applyDurationEnv("AGENTFIELD_EXECUTION_RETENTION_PERIOD", &cfg.AgentField.ExecutionCleanup.RetentionPeriod)
	applyDurationEnv("AGENTFIELD_EXECUTION_CLEANUP_INTERVAL", &cfg.AgentField.ExecutionCleanup.CleanupInterval)
	if cfg.AgentField.ExecutionCleanup.CleanupInterval <= 0 {
		log.Printf("warning: execution cleanup interval %s is invalid; using %s", cfg.AgentField.ExecutionCleanup.CleanupInterval, DefaultExecutionCleanupInterval)
		cfg.AgentField.ExecutionCleanup.CleanupInterval = DefaultExecutionCleanupInterval
	}
	applyDurationEnv("AGENTFIELD_EXECUTION_STALE_TIMEOUT", &cfg.AgentField.ExecutionCleanup.StaleExecutionTimeout)
	applyIntEnv("AGENTFIELD_EXECUTION_CLEANUP_BATCH_SIZE", &cfg.AgentField.ExecutionCleanup.BatchSize)
	applyDurationEnv("AGENTFIELD_EXECUTION_PRESERVE_RECENT", &cfg.AgentField.ExecutionCleanup.PreserveRecentDuration)
	applyDurationEnv("AGENTFIELD_PAYLOAD_ORPHAN_GRACE", &cfg.AgentField.ExecutionCleanup.PayloadOrphanGrace)
	applyDurationEnv("AGENTFIELD_EXECUTION_OFFLINE_HOLD_CEILING", &cfg.AgentField.ExecutionCleanup.OfflineHoldCeiling)
	applyDurationEnv("AGENTFIELD_AGENT_CALL_TIMEOUT", &cfg.AgentField.ExecutionQueue.AgentCallTimeout)
	if val := os.Getenv("AGENTFIELD_EXECUTION_MAX_RETRIES"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.ExecutionCleanup.MaxRetries = i
		}
	}
	if val := os.Getenv("AGENTFIELD_EXECUTION_RETRY_BACKOFF"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.ExecutionCleanup.RetryBackoff = d
		}
	}

	// DID identity, VC requirement, and keystore overrides
	if applyBoolEnv("AGENTFIELD_FEATURES_DID_ENABLED", &cfg.Features.DID.Enabled) {
		cfg.Features.DID.enabledSet = true
		if cfg.Features.DID.Enabled {
			applyDIDSubDefaults(&cfg.Features.DID)
		}
	}
	if val := os.Getenv("AGENTFIELD_FEATURES_DID_METHOD"); val != "" {
		cfg.Features.DID.Method = val
	}
	if val := os.Getenv("AGENTFIELD_FEATURES_DID_KEY_ALGORITHM"); val != "" {
		cfg.Features.DID.KeyAlgorithm = val
	}
	if val := os.Getenv("AGENTFIELD_FEATURES_DID_DERIVATION_METHOD"); val != "" {
		cfg.Features.DID.DerivationMethod = val
	}
	applyIntEnv("AGENTFIELD_FEATURES_DID_KEY_ROTATION_DAYS", &cfg.Features.DID.KeyRotationDays)
	if applyBoolEnv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_REGISTRATION", &cfg.Features.DID.VCRequirements.RequireVCForRegistration) {
		cfg.Features.DID.VCRequirements.requireVCForRegistrationSet = true
	}
	if applyBoolEnv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION", &cfg.Features.DID.VCRequirements.RequireVCForExecution) {
		cfg.Features.DID.VCRequirements.requireVCForExecutionSet = true
	}
	if applyBoolEnv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_CROSS_AGENT", &cfg.Features.DID.VCRequirements.RequireVCForCrossAgent) {
		cfg.Features.DID.VCRequirements.requireVCForCrossAgentSet = true
	}
	applyBoolEnv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORE_INPUT_OUTPUT", &cfg.Features.DID.VCRequirements.StoreInputOutput)
	if applyBoolEnv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_HASH_SENSITIVE_DATA", &cfg.Features.DID.VCRequirements.HashSensitiveData) {
		cfg.Features.DID.VCRequirements.hashSensitiveDataSet = true
	}
	if applyBoolEnv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_PERSIST_EXECUTION_VC", &cfg.Features.DID.VCRequirements.PersistExecutionVC) {
		cfg.Features.DID.VCRequirements.persistExecutionVCSet = true
	}
	if val := os.Getenv("AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORAGE_MODE"); val != "" {
		cfg.Features.DID.VCRequirements.StorageMode = val
	}
	if val := os.Getenv("AGENTFIELD_FEATURES_DID_KEYSTORE_TYPE"); val != "" {
		cfg.Features.DID.Keystore.Type = val
	}
	if val := os.Getenv("AGENTFIELD_FEATURES_DID_KEYSTORE_PATH"); val != "" {
		cfg.Features.DID.Keystore.Path = val
	}
	if val := os.Getenv("AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION"); val != "" {
		cfg.Features.DID.Keystore.Encryption = val
	}
	if val := os.Getenv("AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION_PASSPHRASE"); val != "" {
		cfg.Features.DID.Keystore.EncryptionPassphrase = val
	}
	if applyBoolEnv("AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_ENABLED", &cfg.Features.DID.Keystore.BackupEnabled) {
		cfg.Features.DID.Keystore.backupEnabledSet = true
	}
	if val := os.Getenv("AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_INTERVAL"); val != "" {
		cfg.Features.DID.Keystore.BackupInterval = val
	}

	// Authorization overrides
	if val := os.Getenv("AGENTFIELD_AUTHORIZATION_ENABLED"); val != "" {
		cfg.Features.DID.Authorization.Enabled = val == "true" || val == "1"
	}
	if val := os.Getenv("AGENTFIELD_AUTHORIZATION_DID_AUTH_ENABLED"); val != "" {
		cfg.Features.DID.Authorization.DIDAuthEnabled = val == "true" || val == "1"
	}
	if val := os.Getenv("AGENTFIELD_AUTHORIZATION_DOMAIN"); val != "" {
		cfg.Features.DID.Authorization.Domain = val
	}
	if val := os.Getenv("AGENTFIELD_AUTHORIZATION_ADMIN_TOKEN"); val != "" {
		cfg.Features.DID.Authorization.AdminToken = val
	}
	if val := os.Getenv("AGENTFIELD_AUTHORIZATION_INTERNAL_TOKEN"); val != "" {
		cfg.Features.DID.Authorization.InternalToken = val
	}
	if val := os.Getenv("AGENTFIELD_AUTHORIZATION_DEFAULT_DENY"); val != "" {
		cfg.Features.DID.Authorization.DefaultDeny = val == "true" || val == "1"
	}
	if val := strings.TrimSpace(os.Getenv("AGENTFIELD_AUTHORIZATION_TAG_APPROVAL_MODE")); val != "" {
		cfg.Features.DID.Authorization.TagApprovalRules.DefaultMode = strings.ToLower(val)
	}
	if val := strings.TrimSpace(os.Getenv("AGENTFIELD_AUTHORIZATION_PENDING_APPROVAL_POLICY")); val != "" {
		switch {
		case strings.EqualFold(val, "wait"):
			cfg.Features.DID.Authorization.PendingApprovalPolicy = DefaultPendingApprovalPolicy
		case strings.EqualFold(val, "reject"):
			cfg.Features.DID.Authorization.PendingApprovalPolicy = "reject"
		default:
			log.Printf("warning: unknown AGENTFIELD_AUTHORIZATION_PENDING_APPROVAL_POLICY %q; failing safe to \"reject\"", val)
			cfg.Features.DID.Authorization.PendingApprovalPolicy = "reject"
		}
	}
	if val := strings.TrimSpace(os.Getenv("AGENTFIELD_AUTHORIZATION_PENDING_APPROVAL_WAIT_TIMEOUT")); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			if d <= 0 {
				log.Printf("warning: pending_approval_wait_timeout %s is non-positive; using %s", d, DefaultPendingApprovalWaitTimeout)
				d = DefaultPendingApprovalWaitTimeout
			}
			cfg.Features.DID.Authorization.PendingApprovalWaitTimeout = d
		} else {
			log.Printf("warning: invalid AGENTFIELD_AUTHORIZATION_PENDING_APPROVAL_WAIT_TIMEOUT %q (%v); ignoring", val, err)
		}
	}
	applyIntEnv("AGENTFIELD_AUTHORIZATION_MAX_PENDING_APPROVAL_CALLS_PER_AGENT", &cfg.Features.DID.Authorization.MaxPendingApprovalCallsPerAgent)
	applyIntEnv("AGENTFIELD_AUTHORIZATION_MAX_PENDING_APPROVAL_CALLS_TOTAL", &cfg.Features.DID.Authorization.MaxPendingApprovalCallsTotal)
	applyDurationEnv("AGENTFIELD_AUTHORIZATION_POST_APPROVAL_READY_GRACE", &cfg.Features.DID.Authorization.PostApprovalReadyGrace)

	// Node log proxy (UI → agent NDJSON)
	if val := os.Getenv("AGENTFIELD_NODE_LOG_PROXY_CONNECT_TIMEOUT"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeLogProxy.ConnectTimeout = d
		}
	}
	if val := os.Getenv("AGENTFIELD_NODE_LOG_PROXY_STREAM_IDLE_TIMEOUT"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeLogProxy.StreamIdleTimeout = d
		}
	}
	if val := os.Getenv("AGENTFIELD_NODE_LOG_PROXY_MAX_DURATION"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.NodeLogProxy.MaxStreamDuration = d
		}
	}
	if val := os.Getenv("AGENTFIELD_NODE_LOG_MAX_TAIL_LINES"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.NodeLogProxy.MaxTailLines = i
		}
	}

	// Structured execution log storage and streaming
	if val := os.Getenv("AGENTFIELD_EXECUTION_LOG_RETENTION_PERIOD"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.ExecutionLogs.RetentionPeriod = d
		}
	}
	if val := os.Getenv("AGENTFIELD_EXECUTION_LOG_MAX_ENTRIES_PER_EXECUTION"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.ExecutionLogs.MaxEntriesPerExecution = i
		}
	}
	if val := os.Getenv("AGENTFIELD_EXECUTION_LOG_MAX_TAIL_ENTRIES"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.ExecutionLogs.MaxTailEntries = i
		}
	}
	if val := os.Getenv("AGENTFIELD_EXECUTION_LOG_STREAM_IDLE_TIMEOUT"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.ExecutionLogs.StreamIdleTimeout = d
		}
	}
	if val := os.Getenv("AGENTFIELD_EXECUTION_LOG_MAX_DURATION"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.AgentField.ExecutionLogs.MaxStreamDuration = d
		}
	}

	// Approval workflow overrides
	if val := os.Getenv("AGENTFIELD_APPROVAL_WEBHOOK_SECRET"); val != "" {
		cfg.AgentField.Approval.WebhookSecret = val
	}
	if val := os.Getenv("AGENTFIELD_APPROVAL_DEFAULT_EXPIRY_HOURS"); val != "" {
		if i, err := strconv.Atoi(val); err == nil {
			cfg.AgentField.Approval.DefaultExpiryHours = i
		}
	}

	// OpenTelemetry tracing overrides (also supports standard OTEL_* env vars)
	if val := os.Getenv("AGENTFIELD_TRACING_ENABLED"); val != "" {
		cfg.Features.Tracing.Enabled = val == "true" || val == "1"
	}
	if val := os.Getenv("AGENTFIELD_TRACING_EXPORTER"); val != "" {
		cfg.Features.Tracing.Exporter = val
	}
	if val := os.Getenv("AGENTFIELD_TRACING_ENDPOINT"); val != "" {
		cfg.Features.Tracing.Endpoint = val
		cfg.Features.Tracing.Enabled = true
	}
	if val := os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT"); val != "" {
		cfg.Features.Tracing.Endpoint = val
		cfg.Features.Tracing.Enabled = true
	}
	if val := os.Getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"); val != "" {
		cfg.Features.Tracing.Endpoint = val
		cfg.Features.Tracing.Enabled = true
	}
	if val := os.Getenv("OTEL_SERVICE_NAME"); val != "" {
		cfg.Features.Tracing.ServiceName = val
	}
	if val := os.Getenv("AGENTFIELD_TRACING_INSECURE"); val != "" {
		cfg.Features.Tracing.Insecure = val == "true" || val == "1"
	}

	// Anonymous OSS usage telemetry overrides.
	if val := os.Getenv("AGENTFIELD_TELEMETRY_ENABLED"); val != "" {
		enabled := val == "true" || val == "1"
		cfg.Telemetry.Enabled = &enabled
	}
	if val := os.Getenv("AGENTFIELD_TELEMETRY_ENDPOINT"); val != "" {
		cfg.Telemetry.Endpoint = val
	}
	if val := os.Getenv("AGENTFIELD_TELEMETRY_INSTALL_ID"); val != "" {
		cfg.Telemetry.InstallID = val
	}
	if val := os.Getenv("AGENTFIELD_TELEMETRY_INSTALL_ID_PATH"); val != "" {
		cfg.Telemetry.InstallIDPath = val
	}
	if val := os.Getenv("AGENTFIELD_TELEMETRY_TIMEOUT"); val != "" {
		if d, err := time.ParseDuration(val); err == nil {
			cfg.Telemetry.Timeout = d
		}
	}

	// Connector overrides
	if val := os.Getenv("AGENTFIELD_CONNECTOR_ENABLED"); val != "" {
		cfg.Features.Connector.Enabled = val == "true" || val == "1"
	}
	if val := os.Getenv("AGENTFIELD_CONNECTOR_TOKEN"); val != "" {
		cfg.Features.Connector.Token = val
	}
	// Connector capability overrides (true / false / readonly)
	connectorCapEnvMap := map[string]string{
		"AGENTFIELD_CONNECTOR_CAP_POLICY_MANAGEMENT":    "policy_management",
		"AGENTFIELD_CONNECTOR_CAP_TAG_MANAGEMENT":       "tag_management",
		"AGENTFIELD_CONNECTOR_CAP_DID_MANAGEMENT":       "did_management",
		"AGENTFIELD_CONNECTOR_CAP_REASONER_MANAGEMENT":  "reasoner_management",
		"AGENTFIELD_CONNECTOR_CAP_STATUS_READ":          "status_read",
		"AGENTFIELD_CONNECTOR_CAP_OBSERVABILITY_CONFIG": "observability_config",
		"AGENTFIELD_CONNECTOR_CAP_CONFIG_MANAGEMENT":    "config_management",
	}
	for envKey, capName := range connectorCapEnvMap {
		if val := os.Getenv(envKey); val != "" {
			if cfg.Features.Connector.Capabilities == nil {
				cfg.Features.Connector.Capabilities = make(map[string]ConnectorCapability)
			}
			switch strings.ToLower(val) {
			case "true":
				cfg.Features.Connector.Capabilities[capName] = ConnectorCapability{Enabled: true, ReadOnly: false}
			case "readonly":
				cfg.Features.Connector.Capabilities[capName] = ConnectorCapability{Enabled: true, ReadOnly: true}
			default:
				cfg.Features.Connector.Capabilities[capName] = ConnectorCapability{Enabled: false}
			}
		}
	}

	// Logging overrides
	if val := os.Getenv("AGENTFIELD_LOG_LEVEL"); val != "" {
		cfg.Logging.Level = strings.ToLower(strings.TrimSpace(val))
	}
	if val := os.Getenv("AGENTFIELD_LOG_REDACT_PAYLOADS"); val != "" {
		b := parseEnvBool(val)
		cfg.Logging.RedactPayloads = &b
	}

	// Observability webhook overrides
	cfg.Observability.Webhook.envErr = nil
	if val := strings.TrimSpace(os.Getenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_URL")); val != "" {
		cfg.Observability.Webhook.URL = val
	}
	if val := os.Getenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET"); val != "" {
		cfg.Observability.Webhook.Secret = val
	}
	if val := strings.TrimSpace(os.Getenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS")); val != "" {
		var headers map[string]string
		if err := json.Unmarshal([]byte(val), &headers); err != nil {
			cfg.Observability.Webhook.envErr = fmt.Errorf("invalid AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS JSON: %w", err)
		} else if headers == nil {
			cfg.Observability.Webhook.envErr = fmt.Errorf("invalid AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS JSON: must be a JSON object")
		} else {
			cfg.Observability.Webhook.Headers = headers
		}
	}
	if val := os.Getenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED"); val != "" {
		b, err := parseStrictBoolEnv(val)
		if err != nil {
			if cfg.Observability.Webhook.envErr == nil {
				cfg.Observability.Webhook.envErr = fmt.Errorf("invalid AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED=%q: %w", val, err)
			}
		} else {
			cfg.Observability.Webhook.Enabled = &b
		}
	}
	if val := os.Getenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE"); val != "" {
		b, err := parseStrictBoolEnv(val)
		if err != nil {
			if cfg.Observability.Webhook.envErr == nil {
				cfg.Observability.Webhook.envErr = fmt.Errorf("invalid AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE=%q: %w", val, err)
			}
		} else {
			cfg.Observability.Webhook.AutoRedrive = &b
		}
	}
	if val := strings.TrimSpace(os.Getenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_INTERVAL")); val != "" {
		d, err := time.ParseDuration(val)
		if err != nil || d <= 0 {
			if cfg.Observability.Webhook.envErr == nil {
				cfg.Observability.Webhook.envErr = fmt.Errorf("invalid AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_INTERVAL=%q: must be a positive duration", val)
			}
		} else {
			cfg.Observability.Webhook.AutoRedriveInterval = d
		}
	}
	if val := strings.TrimSpace(os.Getenv("AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES")); val != "" {
		n, err := strconv.Atoi(val)
		if err != nil || n < 1 {
			if cfg.Observability.Webhook.envErr == nil {
				cfg.Observability.Webhook.envErr = fmt.Errorf("invalid AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES=%q: must be an integer >= 1", val)
			}
		} else {
			cfg.Observability.Webhook.AutoRedriveMaxRetries = &n
		}
	}
}

func parseStrictBoolEnv(value string) (bool, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "true", "1":
		return true, nil
	case "false", "0":
		return false, nil
	default:
		return false, fmt.Errorf("must be one of true, false, 1, 0")
	}
}

func applyDurationEnv(name string, target *time.Duration) {
	if value := os.Getenv(name); value != "" {
		parsed, err := time.ParseDuration(value)
		if err != nil {
			log.Printf("warning: invalid %s=%q: %v; keeping %s", name, value, err, *target)
			return
		}
		*target = parsed
	}
}

func applyIntEnv(name string, target *int) {
	if value := os.Getenv(name); value != "" {
		parsed, err := strconv.Atoi(value)
		if err != nil {
			log.Printf("warning: invalid %s=%q: %v; keeping %d", name, value, err, *target)
			return
		}
		*target = parsed
	}
}

func applyBoolEnv(name string, target *bool) bool {
	if value := os.Getenv(name); value != "" {
		parsed, err := strconv.ParseBool(value)
		if err != nil {
			log.Printf("warning: invalid %s=%q: %v; keeping %t", name, value, err, *target)
			return true
		}
		*target = parsed
		return true
	}
	return false
}

func applyOptionalBoolEnv(name string, target **bool) bool {
	value := os.Getenv(name)
	if value == "" {
		return false
	}
	parsed, err := strconv.ParseBool(value)
	if err != nil {
		current := true
		if *target != nil {
			current = **target
		}
		log.Printf("warning: invalid %s=%q: %v; keeping %t", name, value, err, current)
		return true
	}
	*target = &parsed
	return true
}

func parseEnvBool(value string) bool {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "1", "true", "yes", "y", "on", "enabled":
		return true
	default:
		return false
	}
}

func splitEnvCSV(value string) []string {
	parts := strings.Split(value, ",")
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		trimmed := strings.TrimSpace(part)
		if trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

// parseShutdownTimeout parses a shutdown budget given as a Go duration or as
// bare seconds; non-positive values are rejected.
func parseShutdownTimeout(val string) (time.Duration, bool) {
	val = strings.TrimSpace(val)
	if d, err := time.ParseDuration(val); err == nil {
		return d, d > 0
	}
	if secs, err := strconv.ParseFloat(val, 64); err == nil {
		d := time.Duration(secs * float64(time.Second))
		return d, d > 0
	}
	return 0, false
}

// parseNonNegativeDuration parses a duration given as a Go duration string or
// as bare seconds. Unlike parseShutdownTimeout, zero is a valid value: it is
// the default for AGENTFIELD_SHUTDOWN_MIN_DELAY and means "do not wait".
// Negative values are rejected.
func parseNonNegativeDuration(val string) (time.Duration, bool) {
	val = strings.TrimSpace(val)
	if d, err := time.ParseDuration(val); err == nil {
		return d, d >= 0
	}
	if secs, err := strconv.ParseFloat(val, 64); err == nil {
		d := time.Duration(secs * float64(time.Second))
		return d, d >= 0
	}
	return 0, false
}
