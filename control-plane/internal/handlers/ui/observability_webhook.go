package ui

import (
	"fmt"
	"net/http"
	"net/url"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
)

// ObservabilityWebhookHandler provides handlers for observability webhook management.
type ObservabilityWebhookHandler struct {
	storage       storage.StorageProvider
	forwarder     services.ObservabilityForwarder
	managedConfig *types.ObservabilityWebhookConfig
}

// NewObservabilityWebhookHandler creates a new ObservabilityWebhookHandler.
func NewObservabilityWebhookHandler(storage storage.StorageProvider, forwarder services.ObservabilityForwarder) *ObservabilityWebhookHandler {
	return &ObservabilityWebhookHandler{
		storage:   storage,
		forwarder: forwarder,
	}
}

// SetManagedConfig marks the observability webhook as managed by server configuration.
// When set, GET reports managed_by_config: true (without exposing the secret) and
// POST/DELETE return 409 Conflict.
func (h *ObservabilityWebhookHandler) SetManagedConfig(cfg *types.ObservabilityWebhookConfig) {
	if cfg == nil {
		h.managedConfig = nil
		return
	}
	cp := *cfg
	if cfg.Secret != nil {
		s := *cfg.Secret
		cp.Secret = &s
	}
	if cfg.Headers != nil {
		cp.Headers = make(map[string]string, len(cfg.Headers))
		for k, v := range cfg.Headers {
			cp.Headers[k] = v
		}
	}
	h.managedConfig = &cp
}

// maskWebhookHeaders returns header names with masked values so credentials
// stored in Authorization or custom headers are never leaked by API responses.
const maskedWebhookHeaderValue = "***"

func maskWebhookHeaders(headers map[string]string) map[string]string {
	if len(headers) == 0 {
		return nil
	}
	masked := make(map[string]string, len(headers))
	for k := range headers {
		if k != "" {
			masked[k] = maskedWebhookHeaderValue
		}
	}
	return masked
}

// GetWebhookHandler retrieves the current observability webhook configuration.
// GET /api/v1/settings/observability-webhook
func (h *ObservabilityWebhookHandler) GetWebhookHandler(c *gin.Context) {
	if h.managedConfig != nil {
		response := types.ObservabilityWebhookConfigResponse{
			Configured:      true,
			ManagedByConfig: true,
			Config: &types.ObservabilityWebhookConfig{
				ID:        "global",
				URL:       h.managedConfig.URL,
				HasSecret: h.managedConfig.HasSecret || (h.managedConfig.Secret != nil && *h.managedConfig.Secret != ""),
				Headers:   maskWebhookHeaders(h.managedConfig.Headers),
				Enabled:   h.managedConfig.Enabled,
				CreatedAt: h.managedConfig.CreatedAt,
				UpdatedAt: h.managedConfig.UpdatedAt,
			},
		}
		c.JSON(http.StatusOK, response)
		return
	}

	ctx := c.Request.Context()

	config, err := h.storage.GetObservabilityWebhook(ctx)
	if err != nil {
		RespondInternalError(c, "failed to get observability webhook config")
		return
	}

	response := types.ObservabilityWebhookConfigResponse{
		Configured: config != nil,
	}

	if config != nil {
		// Create a copy without the secret and with masked header values for the response
		configResponse := &types.ObservabilityWebhookConfig{
			ID:        config.ID,
			URL:       config.URL,
			HasSecret: config.Secret != nil && *config.Secret != "",
			Headers:   maskWebhookHeaders(config.Headers),
			Enabled:   config.Enabled,
			CreatedAt: config.CreatedAt,
			UpdatedAt: config.UpdatedAt,
		}
		response.Config = configResponse
	}

	c.JSON(http.StatusOK, response)
}

// SetWebhookHandler creates or updates the observability webhook configuration.
// POST /api/v1/settings/observability-webhook
func (h *ObservabilityWebhookHandler) SetWebhookHandler(c *gin.Context) {
	if h.managedConfig != nil {
		c.JSON(http.StatusConflict, gin.H{
			"error":   "managed_by_config",
			"message": "observability webhook is managed by server configuration and cannot be modified via the API",
		})
		return
	}

	ctx := c.Request.Context()

	var req types.ObservabilityWebhookConfigRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		RespondBadRequest(c, "invalid request body: "+err.Error())
		return
	}

	// Validate URL
	if req.URL == "" {
		RespondBadRequest(c, "url is required")
		return
	}

	parsedURL, err := url.Parse(req.URL)
	if err != nil || (parsedURL.Scheme != "http" && parsedURL.Scheme != "https") {
		RespondBadRequest(c, "invalid url: must be http or https")
		return
	}
	if err := services.ValidateWebhookURL(req.URL); err != nil {
		RespondBadRequest(c, "invalid url: "+err.Error())
		return
	}

	// Build config
	enabled := true
	if req.Enabled != nil {
		enabled = *req.Enabled
	}

	// Check if updating existing
	existing, _ := h.storage.GetObservabilityWebhook(ctx)

	secret := req.Secret
	if secret != nil && *secret == "" {
		secret = nil
	}
	if secret == nil && existing != nil {
		secret = existing.Secret
	}

	config := &types.ObservabilityWebhookConfig{
		ID:        "global",
		URL:       req.URL,
		Secret:    secret,
		Headers:   req.Headers,
		Enabled:   enabled,
		CreatedAt: time.Now().UTC(),
		UpdatedAt: time.Now().UTC(),
	}

	if existing != nil {
		config.CreatedAt = existing.CreatedAt
	}

	// Store config
	if err := h.storage.SetObservabilityWebhook(ctx, config); err != nil {
		RespondInternalError(c, "failed to save observability webhook config")
		return
	}

	// Reload forwarder config
	sanitizedConfig := types.ObservabilityWebhookConfig{
		ID:        config.ID,
		URL:       config.URL,
		HasSecret: config.Secret != nil && *config.Secret != "",
		Headers:   maskWebhookHeaders(config.Headers),
		Enabled:   config.Enabled,
		CreatedAt: config.CreatedAt,
		UpdatedAt: config.UpdatedAt,
	}
	if h.forwarder != nil {
		if err := h.forwarder.ReloadConfig(ctx); err != nil {
			// Log but don't fail - config is saved
			c.JSON(http.StatusOK, gin.H{
				"success": true,
				"message": "observability webhook configured successfully (forwarder reload pending)",
				"config":  sanitizedConfig,
			})
			return
		}
	}

	c.JSON(http.StatusOK, gin.H{
		"success": true,
		"message": "observability webhook configured successfully",
		"config":  sanitizedConfig,
	})
}

// DeleteWebhookHandler removes the observability webhook configuration.
// DELETE /api/v1/settings/observability-webhook
func (h *ObservabilityWebhookHandler) DeleteWebhookHandler(c *gin.Context) {
	if h.managedConfig != nil {
		c.JSON(http.StatusConflict, gin.H{
			"error":   "managed_by_config",
			"message": "observability webhook is managed by server configuration and cannot be deleted via the API",
		})
		return
	}

	ctx := c.Request.Context()

	if err := h.storage.DeleteObservabilityWebhook(ctx); err != nil {
		RespondInternalError(c, "failed to delete observability webhook config")
		return
	}

	// Reload forwarder config to disable forwarding
	if h.forwarder != nil {
		_ = h.forwarder.ReloadConfig(ctx) // Best effort
	}

	c.JSON(http.StatusOK, gin.H{
		"success": true,
		"message": "observability webhook configuration removed",
	})
}

// GetStatusHandler retrieves the current observability forwarder status.
// GET /api/v1/settings/observability-webhook/status
func (h *ObservabilityWebhookHandler) GetStatusHandler(c *gin.Context) {
	if h.forwarder == nil {
		c.JSON(http.StatusOK, types.ObservabilityForwarderStatus{
			Enabled: false,
		})
		return
	}

	status := h.forwarder.GetStatus()
	c.JSON(http.StatusOK, status)
}

// RedriveHandler attempts to resend all events in the dead letter queue.
// POST /api/v1/settings/observability-webhook/redrive
func (h *ObservabilityWebhookHandler) RedriveHandler(c *gin.Context) {
	if h.forwarder == nil {
		c.JSON(http.StatusServiceUnavailable, types.ObservabilityRedriveResponse{
			Success: false,
			Message: "forwarder not available",
		})
		return
	}

	ctx := c.Request.Context()
	response := h.forwarder.Redrive(ctx)

	if response.Success {
		c.JSON(http.StatusOK, response)
	} else {
		c.JSON(http.StatusOK, response) // Still 200 as the operation completed, just with failures
	}
}

// GetDeadLetterQueueHandler retrieves entries from the dead letter queue.
// GET /api/v1/settings/observability-webhook/dlq
func (h *ObservabilityWebhookHandler) GetDeadLetterQueueHandler(c *gin.Context) {
	ctx := c.Request.Context()

	// Parse query params
	limit := 100
	offset := 0
	if l := c.Query("limit"); l != "" {
		if parsed, err := parseIntParam(l); err == nil && parsed > 0 && parsed <= 1000 {
			limit = parsed
		}
	}
	if o := c.Query("offset"); o != "" {
		if parsed, err := parseIntParam(o); err == nil && parsed >= 0 {
			offset = parsed
		}
	}

	entries, err := h.storage.GetDeadLetterQueue(ctx, limit, offset)
	if err != nil {
		RespondInternalError(c, "failed to get dead letter queue")
		return
	}

	count, err := h.storage.GetDeadLetterQueueCount(ctx)
	if err != nil {
		RespondInternalError(c, "failed to get dead letter queue count")
		return
	}

	c.JSON(http.StatusOK, types.ObservabilityDeadLetterListResponse{
		Entries:    entries,
		TotalCount: count,
	})
}

// ClearDeadLetterQueueHandler clears all entries from the dead letter queue.
// DELETE /api/v1/settings/observability-webhook/dlq
func (h *ObservabilityWebhookHandler) ClearDeadLetterQueueHandler(c *gin.Context) {
	ctx := c.Request.Context()

	if err := h.storage.ClearDeadLetterQueue(ctx); err != nil {
		RespondInternalError(c, "failed to clear dead letter queue")
		return
	}

	c.JSON(http.StatusOK, gin.H{
		"success": true,
		"message": "dead letter queue cleared",
	})
}

func parseIntParam(s string) (int, error) {
	var n int
	_, err := fmt.Sscanf(s, "%d", &n)
	return n, err
}
