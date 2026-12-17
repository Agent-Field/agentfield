package handlers

import (
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"

	"github.com/gin-gonic/gin"
)

// DefaultLeaseTTL is the lease duration returned to agents when explicit configuration is not yet available.
const DefaultLeaseTTL = 5 * time.Minute

func instanceHeader(c *gin.Context, nodeID string) string {
	id := c.GetHeader("X-Agent-Instance-ID")
	if id == nodeID {
		return ""
	}
	return id
}

func lifecycleInstance(c *gin.Context, nodeID string) (string, bool) {
	id := instanceHeader(c, nodeID)
	if id == "" && agenturl.HasInstances(nodeID) && !nodelink.IsInstanceExpiry(c.Request.Context()) {
		c.JSON(http.StatusConflict, gin.H{"error": "X-Agent-Instance-ID header is required for pooled node"})
		return "", false
	}
	return id, true
}

// NodeStatusLeaseHandler processes lease-based status updates from agents.
func NodeStatusLeaseHandler(storageProvider storage.StorageProvider, statusManager *services.StatusManager, healthMonitor *services.HealthMonitor, presenceManager *services.PresenceManager, leaseTTL time.Duration) gin.HandlerFunc {
	if leaseTTL <= 0 {
		leaseTTL = DefaultLeaseTTL
	}

	return func(c *gin.Context) {
		ctx := c.Request.Context()
		nodeID := c.Param("node_id")
		if nodeID == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "node_id is required"})
			return
		}

		var payload struct {
			Phase       string `json:"phase"`
			Version     string `json:"version"`
			HealthScore *int   `json:"health_score"`
			// Conditions are accepted for future use but currently ignored by the control plane.
			Conditions []map[string]interface{} `json:"conditions"`
			// Inflight lists the executions the node is still working on. Each
			// one that belongs to this node and is still running has its
			// updated_at touched, so the stale reaper never times out work a
			// live node holds (the reaper reads updated_at and nothing else).
			Inflight []string `json:"inflight"`
		}

		if err := c.ShouldBindJSON(&payload); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invalid payload", "details": err.Error()})
			return
		}

		var agent *types.AgentNode
		var err error
		if payload.Version != "" {
			agent, err = storageProvider.GetAgentVersion(ctx, nodeID, payload.Version)
		} else {
			agent, err = storageProvider.GetAgent(ctx, nodeID)
		}
		if err != nil || agent == nil {
			c.JSON(http.StatusNotFound, gin.H{"error": "node not found"})
			return
		}

		instanceID, ok := lifecycleInstance(c, nodeID)
		if !ok {
			return
		}
		becameReady := false
		if instanceID != "" {
			phase := payload.Phase
			if payload.HealthScore != nil && *payload.HealthScore == 0 {
				phase = "degraded"
			}
			// Protect pending_approval: renew the lease and leave readiness as it is, so a
			// never-ready instance is not promoted and a ready one (revoked while running)
			// is not demoted. Calls to a pending agent are held by its lifecycle anyway.
			if agent.LifecycleStatus == types.AgentStatusPendingApproval && (phase == "ready" || phase == "running") {
				phase = ""
			}
			wasReady := agenturl.HasReadyInstance(nodeID)
			aggregate, renewErr := agenturl.RenewInstance(ctx, nodeID, instanceID, phase, leaseTTL)
			if renewErr != nil {
				c.JSON(nodelink.CodeOf(renewErr), gin.H{"error": renewErr.Error()})
				return
			}
			becameReady = !wasReady && aggregate == "ready" && agenturl.HasReadyInstance(nodeID)
			payload.Phase = aggregate
			if aggregate == "ready" {
				score := 100
				payload.HealthScore = &score
			}
		}
		// Protect pending_approval from being overwritten by agent status updates.
		// Skip all status changes — only renew the lease heartbeat timestamp.
		if agent.LifecycleStatus == types.AgentStatusPendingApproval {
			logger.Logger.Debug().Str("node_id", nodeID).Msg("ignoring status update: agent is pending_approval")
			now := time.Now().UTC()
			if statusManager != nil {
				statusManager.RecordLease(nodeID, now.Add(leaseTTL))
			}
			_ = storageProvider.UpdateAgentHeartbeat(ctx, nodeID, agent.Version, now)
			if presenceManager != nil {
				presenceManager.Touch(nodeID, agent.Version, now)
			}
			c.JSON(http.StatusOK, gin.H{
				"lease_seconds":      int(leaseTTL.Seconds()),
				"next_lease_renewal": now.Add(leaseTTL).Format(time.RFC3339),
			})
			return
		}

		// Lease renewals are these nodes' only keep-alive (the Go SDK never
		// POSTs /heartbeat), so this is also where they must enter HTTP health
		// monitoring — otherwise the monitor never polls them and their
		// health_status never leaves "unknown". Serverless nodes are excluded
		// for the same reason as in RecoverFromDatabase: no /status endpoint.
		if healthMonitor != nil && agent.BaseURL != "" && agent.DeploymentType != "serverless" && !agenturl.HasInstances(nodeID) {
			healthMonitor.RegisterAgent(nodeID, agent.BaseURL)
		}

		update := &types.AgentStatusUpdate{
			// A lease renewal is the Go SDK's proof-of-life signal. Classifying it
			// as a heartbeat keeps the status snapshot and persisted heartbeat in
			// sync without changing the public lease wire contract.
			Source:  types.StatusSourceHeartbeat,
			Version: agent.Version,
		}

		if payload.HealthScore != nil {
			if *payload.HealthScore < 0 || *payload.HealthScore > 100 {
				c.JSON(http.StatusBadRequest, gin.H{"error": "health_score must be between 0 and 100"})
				return
			}
			update.HealthScore = payload.HealthScore
		}

		if payload.Phase != "" {
			state, lifecycle, err := normalizePhase(payload.Phase)
			if err != nil {
				c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
				return
			}
			update.State = state
			update.LifecycleStatus = lifecycle
		}

		if statusManager != nil {
			if err := statusManager.UpdateAgentStatus(ctx, nodeID, update); err != nil {
				logger.Logger.Error().Err(err).Str("node_id", nodeID).Msg("failed to update agent status from lease handler")
				c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to update status"})
				return
			}
		}

		now := time.Now().UTC()
		if statusManager != nil {
			statusManager.RecordLease(nodeID, now.Add(leaseTTL))
		}
		if err := storageProvider.UpdateAgentHeartbeat(ctx, nodeID, agent.Version, now); err != nil {
			logger.Logger.Warn().Err(err).Str("node_id", nodeID).Msg("failed to persist heartbeat during status update")
		}

		if presenceManager != nil {
			presenceManager.Touch(nodeID, agent.Version, now)
		}

		// Settle what was held while the node was away before touching: a
		// held execution it lists carries on, one it does not was lost.
		released, lost, touched := 0, 0, 0
		if payload.Inflight != nil && !nodelink.IsInstanceExpiry(ctx) {
			released, lost = ResolveOfflineHolds(ctx, storageProvider, nodeID, payload.Inflight, instanceID)
			touched = TouchInflightExecutions(ctx, storageProvider, nodeID, payload.Inflight, instanceID)
		}

		if becameReady {
			if holdMgr := GetApprovalHoldManager(); holdMgr != nil {
				holdMgr.NotifyApproved(nodeID)
			}
		}

		c.JSON(http.StatusOK, gin.H{
			"lease_seconds":      int(leaseTTL.Seconds()),
			"next_lease_renewal": now.Add(leaseTTL).Format(time.RFC3339),
			"inflight_touched":   touched,
			"held_released":      released,
			"held_lost":          lost,
		})
	}
}

// NodeActionAckHandler acknowledges actions in push mode. Currently it only renews the lease and logs the payload.
func NodeActionAckHandler(storageProvider storage.StorageProvider, presenceManager *services.PresenceManager, leaseTTL time.Duration) gin.HandlerFunc {
	if leaseTTL <= 0 {
		leaseTTL = DefaultLeaseTTL
	}

	return func(c *gin.Context) {
		ctx := c.Request.Context()
		nodeID := c.Param("node_id")
		if nodeID == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "node_id is required"})
			return
		}

		var payload struct {
			ActionID   string                 `json:"action_id"`
			Status     string                 `json:"status"`
			DurationMS *int                   `json:"duration_ms"`
			ResultRef  string                 `json:"result_ref"`
			Result     map[string]interface{} `json:"result"`
			Error      string                 `json:"error_message"`
			Notes      []string               `json:"notes"`
		}

		if err := c.ShouldBindJSON(&payload); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invalid payload", "details": err.Error()})
			return
		}

		if payload.ActionID == "" || payload.Status == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "action_id and status are required"})
			return
		}

		agent, err := storageProvider.GetAgent(ctx, nodeID)
		if err != nil || agent == nil {
			c.JSON(http.StatusNotFound, gin.H{"error": "node not found"})
			return
		}

		canonicalStatus := types.NormalizeExecutionStatus(payload.Status)
		logger.Logger.Debug().
			Str("node_id", nodeID).
			Str("action_id", payload.ActionID).
			Str("status", canonicalStatus).
			Msg("action acknowledgement received")

		now := time.Now().UTC()
		if err := storageProvider.UpdateAgentHeartbeat(ctx, nodeID, agent.Version, now); err != nil {
			logger.Logger.Warn().Err(err).Str("node_id", nodeID).Msg("failed to persist heartbeat during action ack")
		}
		if presenceManager != nil {
			presenceManager.Touch(nodeID, agent.Version, now)
		}

		c.JSON(http.StatusOK, gin.H{
			"lease_seconds":      int(leaseTTL.Seconds()),
			"next_lease_renewal": now.Add(leaseTTL).Format(time.RFC3339),
		})
	}
}

// ClaimActionsHandler returns pending actions for poll-mode agents.
// Currently the scheduler backend is under construction, so this returns an empty queue but still renews leases.
func ClaimActionsHandler(storageProvider storage.StorageProvider, presenceManager *services.PresenceManager, leaseTTL time.Duration) gin.HandlerFunc {
	if leaseTTL <= 0 {
		leaseTTL = DefaultLeaseTTL
	}

	return func(c *gin.Context) {
		ctx := c.Request.Context()

		var payload struct {
			NodeID      string `json:"node_id"`
			MaxItems    int    `json:"max_items"`
			WaitSeconds int    `json:"wait_seconds"`
		}

		if err := c.ShouldBindJSON(&payload); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invalid payload", "details": err.Error()})
			return
		}

		if payload.NodeID == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "node_id is required"})
			return
		}

		if payload.MaxItems <= 0 {
			payload.MaxItems = 1
		}

		agent, err := storageProvider.GetAgent(ctx, payload.NodeID)
		if err != nil || agent == nil {
			c.JSON(http.StatusNotFound, gin.H{"error": "node not found"})
			return
		}

		now := time.Now().UTC()
		if err := storageProvider.UpdateAgentHeartbeat(ctx, payload.NodeID, agent.Version, now); err != nil {
			logger.Logger.Warn().Err(err).Str("node_id", payload.NodeID).Msg("failed to persist heartbeat during claim")
		}
		if presenceManager != nil {
			presenceManager.Touch(payload.NodeID, agent.Version, now)
		}

		nextPoll := payload.WaitSeconds
		if nextPoll <= 0 {
			nextPoll = 5
		}

		c.JSON(http.StatusOK, gin.H{
			"items":              []interface{}{},
			"lease_seconds":      int(leaseTTL.Seconds()),
			"next_poll_after":    nextPoll,
			"next_lease_renewal": now.Add(leaseTTL).Format(time.RFC3339),
		})
	}
}

// NodeShutdownHandler processes graceful shutdown notifications from agents.
func NodeShutdownHandler(storageProvider storage.StorageProvider, statusManager *services.StatusManager, presenceManager *services.PresenceManager) gin.HandlerFunc {
	return func(c *gin.Context) {
		ctx := c.Request.Context()
		nodeID := c.Param("node_id")
		if nodeID == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "node_id is required"})
			return
		}

		var payload struct {
			Reason          string `json:"reason"`
			Version         string `json:"version"`
			ExpectedRestart string `json:"expected_restart"`
		}
		_ = c.ShouldBindJSON(&payload) // best-effort parse; optional fields

		var agent *types.AgentNode
		var err error
		if payload.Version != "" {
			agent, err = storageProvider.GetAgentVersion(ctx, nodeID, payload.Version)
		} else {
			agent, err = storageProvider.GetAgent(ctx, nodeID)
		}
		if err != nil || agent == nil {
			c.JSON(http.StatusNotFound, gin.H{"error": "node not found"})
			return
		}

		instanceID, ok := lifecycleInstance(c, nodeID)
		if !ok {
			return
		}
		if instanceID != "" {
			if _, err := agenturl.RenewInstance(ctx, nodeID, instanceID, "draining", DefaultLeaseTTL); err != nil {
				c.JSON(nodelink.CodeOf(err), gin.H{"error": err.Error()})
				return
			}
			c.JSON(http.StatusAccepted, gin.H{"message": "instance draining"})
			return
		}
		now := time.Now().UTC()
		if presenceManager != nil {
			presenceManager.Forget(nodeID)
		}
		if err := storageProvider.UpdateAgentHeartbeat(ctx, nodeID, agent.Version, now); err != nil {
			logger.Logger.Warn().Err(err).Str("node_id", nodeID).Msg("failed to persist heartbeat during shutdown")
		}

		if statusManager != nil {
			inactive := types.AgentStateStopping
			lifecycle := types.AgentStatusOffline
			update := &types.AgentStatusUpdate{
				State:           &inactive,
				LifecycleStatus: &lifecycle,
				Source:          types.StatusSourceManual,
				Reason:          "agent shutdown",
				Version:         agent.Version,
			}
			if err := statusManager.UpdateAgentStatus(ctx, nodeID, update); err != nil {
				logger.Logger.Error().Err(err).Str("node_id", nodeID).Msg("failed to update status during shutdown")
			}
		}

		c.JSON(http.StatusAccepted, gin.H{
			"lease_seconds":      0,
			"next_lease_renewal": now.Format(time.RFC3339),
			"message":            "shutdown acknowledged",
		})
	}
}

func normalizePhase(phase string) (*types.AgentState, *types.AgentLifecycleStatus, error) {
	if phase == "" {
		return nil, nil, nil
	}

	switch strings.ToLower(strings.TrimSpace(phase)) {
	case "starting":
		state := types.AgentStateStarting
		lifecycle := types.AgentStatusStarting
		return &state, &lifecycle, nil
	case "ready":
		state := types.AgentStateActive
		lifecycle := types.AgentStatusReady
		return &state, &lifecycle, nil
	case "degraded":
		state := types.AgentStateActive
		lifecycle := types.AgentStatusDegraded
		return &state, &lifecycle, nil
	case "offline":
		state := types.AgentStateInactive
		lifecycle := types.AgentStatusOffline
		return &state, &lifecycle, nil
	default:
		return nil, nil, fmt.Errorf("unsupported phase: %s", phase)
	}
}
