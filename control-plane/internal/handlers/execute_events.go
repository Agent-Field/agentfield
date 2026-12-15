package handlers

import (
	"container/list"
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

type executionDIDEntry struct {
	executionID string
	callerDID   string
	targetDID   string
	expiresAt   time.Time
}

// executionDIDCache is a bounded TTL cache with oldest-entry eviction so long-running
// in-flight executions retain caller/target DIDs without unbounded growth or full clears.
type executionDIDCache struct {
	mu      sync.Mutex
	maxSize int
	ttl     time.Duration
	now     func() time.Time
	items   map[string]*list.Element
	order   *list.List // front = oldest, back = newest
}

func newExecutionDIDCache(maxSize int, ttl time.Duration) *executionDIDCache {
	if maxSize <= 0 {
		maxSize = maxExecutionDIDMetaEntries
	}
	if ttl <= 0 {
		ttl = defaultExecutionDIDMetaTTL
	}
	return &executionDIDCache{
		maxSize: maxSize,
		ttl:     ttl,
		now:     time.Now,
		items:   make(map[string]*list.Element),
		order:   list.New(),
	}
}

func (c *executionDIDCache) evictExpiredLocked(now time.Time) {
	for {
		front := c.order.Front()
		if front == nil {
			return
		}
		entry := front.Value.(*executionDIDEntry)
		if now.Before(entry.expiresAt) {
			return
		}
		c.order.Remove(front)
		delete(c.items, entry.executionID)
	}
}

func (c *executionDIDCache) Set(executionID, callerDID, targetDID string) {
	if executionID == "" || (callerDID == "" && targetDID == "") {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	c.evictExpiredLocked(now)

	if elem, ok := c.items[executionID]; ok {
		entry := elem.Value.(*executionDIDEntry)
		entry.callerDID = callerDID
		entry.targetDID = targetDID
		entry.expiresAt = now.Add(c.ttl)
		c.order.MoveToBack(elem)
		return
	}

	for c.order.Len() >= c.maxSize {
		oldest := c.order.Front()
		if oldest == nil {
			break
		}
		oldEntry := oldest.Value.(*executionDIDEntry)
		c.order.Remove(oldest)
		delete(c.items, oldEntry.executionID)
	}

	entry := &executionDIDEntry{
		executionID: executionID,
		callerDID:   callerDID,
		targetDID:   targetDID,
		expiresAt:   now.Add(c.ttl),
	}
	elem := c.order.PushBack(entry)
	c.items[executionID] = elem
}

func (c *executionDIDCache) Get(executionID string, evict bool) (string, string) {
	if executionID == "" {
		return "", ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	elem, ok := c.items[executionID]
	if !ok {
		return "", ""
	}
	entry := elem.Value.(*executionDIDEntry)
	if !c.now().Before(entry.expiresAt) {
		c.order.Remove(elem)
		delete(c.items, executionID)
		return "", ""
	}
	callerDID, targetDID := entry.callerDID, entry.targetDID
	if evict {
		c.order.Remove(elem)
		delete(c.items, executionID)
	}
	return callerDID, targetDID
}

const (
	maxExecutionDIDMetaEntries = 10000
	defaultExecutionDIDMetaTTL = time.Hour
)

var globalExecutionDIDCache = newExecutionDIDCache(maxExecutionDIDMetaEntries, defaultExecutionDIDMetaTTL)

func recordExecutionDIDs(executionID, callerDID, targetDID string) {
	globalExecutionDIDCache.Set(executionID, callerDID, targetDID)
}

func lookupExecutionDIDs(executionID string, evict bool) (string, string) {
	return globalExecutionDIDCache.Get(executionID, evict)
}

func attachPlanDIDs(data map[string]interface{}, plan *preparedExecution) {
	if data == nil || plan == nil {
		return
	}
	if plan.callerDID != "" {
		data["caller_did"] = plan.callerDID
	}
	if plan.targetDID != "" {
		data["target_did"] = plan.targetDID
	}
}

func (c *executionController) updateWorkflowExecutionStatus(
	ctx context.Context,
	executionID string,
	status string,
	statusReason *string,
) {
	if c.store == nil {
		return
	}

	var normalizedReason *string
	if statusReason != nil {
		trimmed := strings.TrimSpace(*statusReason)
		if trimmed != "" {
			normalizedReason = &trimmed
		}
	}

	err := c.store.UpdateWorkflowExecution(ctx, executionID, func(current *types.WorkflowExecution) (*types.WorkflowExecution, error) {
		if current == nil {
			return nil, fmt.Errorf("execution with ID %s not found", executionID)
		}

		current.Status = status
		current.StatusReason = normalizedReason
		current.UpdatedAt = time.Now().UTC()

		if !types.IsTerminalExecutionStatus(status) {
			current.CompletedAt = nil
			if current.DurationMS != nil {
				current.DurationMS = nil
			}
		}

		return current, nil
	})
	if err != nil {
		if strings.Contains(strings.ToLower(err.Error()), "not found") {
			return
		}
		logger.Logger.Error().
			Err(err).
			Str("execution_id", executionID).
			Str("status", status).
			Msg("failed to update workflow execution status")
	}
}

func (c *executionController) publishExecutionEvent(exec *types.Execution, status string, data map[string]interface{}) {
	c.publishExecutionEventWithReasonerInfo(exec, status, data, nil, nil)
}

// enrichExecutionLifecycleData adds low-cardinality lifecycle dimensions used by
// observability consumers. It does not mutate execution state or include payloads.
func enrichExecutionLifecycleData(data map[string]interface{}, exec *types.Execution, status string) {
	if data == nil || exec == nil {
		return
	}

	isRoot := exec.ParentExecutionID == nil || strings.TrimSpace(*exec.ParentExecutionID) == ""
	data["is_root_execution"] = isRoot
	if !isRoot {
		data["parent_execution_id"] = strings.TrimSpace(*exec.ParentExecutionID)
	}
	if _, ok := data["workflow_depth"]; !ok {
		if data["is_root_execution"] == true {
			data["workflow_depth"] = 0
		}
	}
	if exec.DurationMS != nil {
		data["duration_ms"] = *exec.DurationMS
	}

	switch status {
	case string(types.ExecutionStatusSucceeded):
		data["outcome"] = "succeeded"
	case string(types.ExecutionStatusFailed):
		data["outcome"] = "failed"
		data["failure_category"] = canonicalFailureCategory(exec.StatusReason, "unknown")
	case string(types.ExecutionStatusCancelled):
		data["outcome"] = "cancelled"
		data["failure_category"] = "cancelled"
	case string(types.ExecutionStatusTimeout):
		data["outcome"] = "timeout"
		data["failure_category"] = "timeout"
	}
}

func canonicalFailureCategory(statusReason *string, fallback string) string {
	if statusReason == nil {
		return fallback
	}
	category := strings.TrimSpace(*statusReason)
	if separator := strings.Index(category, ":"); separator >= 0 {
		category = strings.TrimSpace(category[:separator])
	}
	switch category {
	case string(ErrorCategoryLLMUnavailable),
		string(ErrorCategoryConcurrencyLimit),
		string(ErrorCategoryAgentTimeout),
		string(ErrorCategoryAgentError),
		string(ErrorCategoryAgentUnreachable),
		string(ErrorCategoryBadResponse),
		string(ErrorCategoryInternal),
		"agent_restart_orphaned",
		"validation",
		"permission_denied",
		"node_unavailable",
		"target_not_found":
		return category
	default:
		return fallback
	}
}

func (c *executionController) publishExecutionEventWithReasonerInfo(exec *types.Execution, status string, data map[string]interface{}, agent *types.AgentNode, reasonerID *string) {
	if exec == nil {
		return
	}

	eventType := events.ExecutionUpdated
	switch status {
	case string(types.ExecutionStatusSucceeded):
		eventType = events.ExecutionCompleted
	case string(types.ExecutionStatusFailed):
		eventType = events.ExecutionFailed
	case string(types.ExecutionStatusRunning):
		eventType = events.ExecutionStarted
	case "created":
		eventType = events.ExecutionCreated
	}

	// Ensure data map exists
	if data == nil {
		data = make(map[string]interface{})
	}
	enrichExecutionLifecycleData(data, exec, status)

	// Add reasoner_id to the event data
	rID := exec.ReasonerID
	if reasonerID != nil && *reasonerID != "" {
		rID = *reasonerID
	}
	if rID != "" {
		data["reasoner_id"] = rID
	}

	// Add node_id to the event data
	if exec.NodeID != "" {
		data["node_id"] = exec.NodeID
	}
	if exec.AgentNodeID != "" {
		data["agent_node_id"] = exec.AgentNodeID
	}
	if exec.StatusReason != nil && *exec.StatusReason != "" {
		data["status_reason"] = *exec.StatusReason
		data["error_category"] = *exec.StatusReason
	}
	data["started_at"] = exec.StartedAt.UTC().Format(time.RFC3339)
	if exec.CompletedAt != nil {
		data["completed_at"] = exec.CompletedAt.UTC().Format(time.RFC3339)
	}
	if exec.DurationMS != nil {
		data["duration_ms"] = *exec.DurationMS
	}
	if exec.SessionID != nil && *exec.SessionID != "" {
		data["session_id"] = *exec.SessionID
	}
	if exec.ActorID != nil && *exec.ActorID != "" {
		data["actor_id"] = *exec.ActorID
	}

	// Populate caller_did and target_did from the in-memory execution cache when known.
	// Missing target_did values are resolved asynchronously in the observability forwarder
	// (only when the webhook is enabled) to keep the request hot path free of DB DID lookups.
	cachedCallerDID, cachedTargetDID := lookupExecutionDIDs(exec.ExecutionID, types.IsTerminalExecutionStatus(status))
	if _, exists := data["caller_did"]; !exists && cachedCallerDID != "" {
		data["caller_did"] = cachedCallerDID
	}
	if _, exists := data["target_did"]; !exists && cachedTargetDID != "" {
		data["target_did"] = cachedTargetDID
	}
	storedPayload := types.DecodeStoredExecutionPayload(exec.InputPayload)
	if !c.redactPayloads && storedPayload.Context != nil {
		data["context"] = storedPayload.Context
	}
	if workflowExec, err := c.store.GetWorkflowExecution(context.Background(), exec.ExecutionID); err == nil && workflowExec != nil {
		data["retry_count"] = workflowExec.RetryCount
		data["workflow_depth"] = workflowExec.WorkflowDepth
	}

	// Add reasoner definitions if agent info is available
	if agent != nil {
		// Find the specific reasoner being executed
		for _, r := range agent.Reasoners {
			if r.ID == rID {
				data["reasoner"] = map[string]interface{}{
					"id":            r.ID,
					"input_schema":  r.InputSchema,
					"output_schema": r.OutputSchema,
				}
				break
			}
		}

		// Find the specific skill being executed
		for _, s := range agent.Skills {
			if s.ID == rID {
				data["skill"] = map[string]interface{}{
					"id":           s.ID,
					"input_schema": s.InputSchema,
					"tags":         s.Tags,
				}
				data["skill_id"] = s.ID
				break
			}
		}

		// Include all reasoners on this agent node for back-population
		if len(agent.Reasoners) > 0 {
			reasonerList := make([]map[string]interface{}, 0, len(agent.Reasoners))
			for _, r := range agent.Reasoners {
				reasonerList = append(reasonerList, map[string]interface{}{
					"id":            r.ID,
					"input_schema":  r.InputSchema,
					"output_schema": r.OutputSchema,
				})
			}
			data["agent_reasoners"] = reasonerList
		}

		// Include all skills on this agent node for back-population
		if len(agent.Skills) > 0 {
			skillList := make([]map[string]interface{}, 0, len(agent.Skills))
			for _, s := range agent.Skills {
				skillList = append(skillList, map[string]interface{}{
					"id":           s.ID,
					"input_schema": s.InputSchema,
					"tags":         s.Tags,
				})
			}
			data["agent_skills"] = skillList
		}

		// Include agent node info
		data["agent_node"] = map[string]interface{}{
			"id":              agent.ID,
			"base_url":        agent.BaseURL,
			"version":         agent.Version,
			"deployment_type": agent.DeploymentType,
		}
	}

	event := events.ExecutionEvent{
		Type:        eventType,
		ExecutionID: exec.ExecutionID,
		WorkflowID:  exec.RunID,
		AgentNodeID: exec.AgentNodeID,
		Status:      status,
		Timestamp:   time.Now(),
		Data:        data,
	}
	if c.eventBus != nil {
		c.eventBus.Publish(event)
	}
	events.GlobalExecutionEventBus.Publish(event)
}

func (c *executionController) publishExecutionPlanStatusEvent(plan *preparedExecution, status string) {
	if plan == nil || plan.exec == nil {
		return
	}

	data := map[string]interface{}{
		"target_type":       plan.targetType,
		"execution_mode":    plan.executionMode,
		"transition_source": "execution_controller",
	}
	attachPlanDIDs(data, plan)

	// Include input payload info (not the full payload, just metadata)
	if len(plan.exec.InputPayload) > 0 {
		data["input_size"] = len(plan.exec.InputPayload)
	}

	c.publishExecutionEventWithReasonerInfo(
		plan.exec,
		status,
		data,
		plan.agent,
		&plan.target.TargetName,
	)
}

// publishExecutionStartedEvent emits the ExecutionStarted event with full reasoner context.
func (c *executionController) publishExecutionStartedEvent(plan *preparedExecution) {
	c.publishExecutionPlanStatusEvent(plan, string(types.ExecutionStatusRunning))
}

// publishExecutionQueuedEvent emits an ExecutionUpdated admission event with
// the same reasoner context used by the dispatch-time started event.
func (c *executionController) publishExecutionQueuedEvent(plan *preparedExecution) {
	c.publishExecutionPlanStatusEvent(plan, string(types.ExecutionStatusQueued))
}
