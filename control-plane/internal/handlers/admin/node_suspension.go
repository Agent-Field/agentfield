package admin

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
)

// NodeSuspensionHandlers handles admin node suspend, resume, and list HTTP requests.
type NodeSuspensionHandlers struct {
	storage   storage.StorageProvider
	onSuspend func(ctx context.Context, nodeID, reason string)
}

// NewNodeSuspensionHandlers creates a new node suspension admin handlers instance.
func NewNodeSuspensionHandlers(storage storage.StorageProvider) *NodeSuspensionHandlers {
	return &NodeSuspensionHandlers{storage: storage}
}

// SetOnSuspendCallback registers a callback invoked when a node is suspended.
func (h *NodeSuspensionHandlers) SetOnSuspendCallback(fn func(ctx context.Context, nodeID, reason string)) {
	h.onSuspend = fn
}

type suspendNodeRequest struct {
	Reason string `json:"reason"`
	Actor  string `json:"actor"`
}

type resumeNodeRequest struct {
	Actor  string `json:"actor"`
	Reason string `json:"reason"`
}

type suspendNodeResponse struct {
	NodeID      string    `json:"node_id"`
	Suspended   bool      `json:"suspended"`
	Reason      string    `json:"reason"`
	Actor       string    `json:"actor"`
	SuspendedAt time.Time `json:"suspended_at"`
}

// SuspendNode suspends an agent node across all versions.
// POST /api/v1/admin/nodes/:node_id/suspend
func (h *NodeSuspensionHandlers) SuspendNode(c *gin.Context) {
	nodeID := strings.TrimSpace(c.Param("node_id"))
	if nodeID == "" {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "missing_node_id",
			"message": "node_id is required",
		})
		return
	}

	var req suspendNodeRequest
	if c.Request.Body != nil {
		if err := c.ShouldBindJSON(&req); err != nil && !errors.Is(err, io.EOF) {
			c.JSON(http.StatusBadRequest, gin.H{
				"error":   "invalid_request",
				"message": "Invalid JSON: " + err.Error(),
			})
			return
		}
	}

	suspended, created, err := h.storage.SuspendNode(c.Request.Context(), nodeID, req.Reason, req.Actor)
	if err != nil {
		if errors.Is(err, storage.ErrNodeNotFound) {
			c.JSON(http.StatusNotFound, gin.H{
				"error":   "node_not_found",
				"message": fmt.Sprintf("agent node '%s' not found", nodeID),
			})
			return
		}
		logger.Logger.Error().Err(err).Str("node_id", nodeID).Msg("Failed to suspend node")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "suspend_failed",
			"message": "Failed to suspend node",
		})
		return
	}

	if created {
		events.PublishNodeSuspended(suspended.NodeID, suspended.Reason, suspended.Actor)
	}
	if h.onSuspend != nil {
		h.onSuspend(c.Request.Context(), suspended.NodeID, suspended.Reason)
	}

	c.JSON(http.StatusOK, suspendNodeResponse{
		NodeID:      suspended.NodeID,
		Suspended:   true,
		Reason:      suspended.Reason,
		Actor:       suspended.Actor,
		SuspendedAt: suspended.SuspendedAt,
	})
}

// ResumeNode resumes a suspended agent node. Resuming a non-suspended node is a 200 no-op.
// POST /api/v1/admin/nodes/:node_id/resume
func (h *NodeSuspensionHandlers) ResumeNode(c *gin.Context) {
	nodeID := strings.TrimSpace(c.Param("node_id"))
	if nodeID == "" {
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "missing_node_id",
			"message": "node_id is required",
		})
		return
	}

	var req resumeNodeRequest
	if c.Request.Body != nil {
		if err := c.ShouldBindJSON(&req); err != nil && !errors.Is(err, io.EOF) {
			c.JSON(http.StatusBadRequest, gin.H{
				"error":   "invalid_request",
				"message": "Invalid JSON: " + err.Error(),
			})
			return
		}
	}

	wasSuspended, err := h.storage.ResumeNode(c.Request.Context(), nodeID)
	if err != nil {
		logger.Logger.Error().Err(err).Str("node_id", nodeID).Msg("Failed to resume node")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "resume_failed",
			"message": "Failed to resume node",
		})
		return
	}

	if wasSuspended {
		events.PublishNodeResumed(nodeID, req.Reason, req.Actor)
	}

	c.JSON(http.StatusOK, gin.H{
		"node_id":   nodeID,
		"suspended": false,
	})
}

// ListSuspendedNodes returns all currently suspended nodes.
// GET /api/v1/admin/nodes/suspended
func (h *NodeSuspensionHandlers) ListSuspendedNodes(c *gin.Context) {
	suspended, err := h.storage.ListSuspendedNodes(c.Request.Context())
	if err != nil {
		logger.Logger.Error().Err(err).Msg("Failed to list suspended nodes")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "list_failed",
			"message": "Failed to list suspended nodes",
		})
		return
	}
	if suspended == nil {
		suspended = []*types.SuspendedNode{}
	}

	c.JSON(http.StatusOK, gin.H{
		"suspended": suspended,
	})
}

// RegisterRoutes registers all node suspension admin routes on a single router group.
func (h *NodeSuspensionHandlers) RegisterRoutes(router gin.IRouter) {
	h.RegisterReadRoutes(router)
	h.RegisterWriteRoutes(router)
}

// RegisterReadRoutes registers the read-only suspended nodes listing route.
func (h *NodeSuspensionHandlers) RegisterReadRoutes(router gin.IRouter) {
	router.GET("/admin/nodes/suspended", h.ListSuspendedNodes)
}

// RegisterWriteRoutes registers the mutating node suspend and resume routes.
func (h *NodeSuspensionHandlers) RegisterWriteRoutes(router gin.IRouter) {
	router.POST("/admin/nodes/:node_id/suspend", h.SuspendNode)
	router.POST("/admin/nodes/:node_id/resume", h.ResumeNode)
}
