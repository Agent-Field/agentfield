package events

import (
	"encoding/json"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// ExecutionEventType represents the type of execution event
type ExecutionEventType string

const (
	ExecutionCreated          ExecutionEventType = "execution_created"
	ExecutionStarted          ExecutionEventType = "execution_started"
	ExecutionUpdated          ExecutionEventType = "execution_updated"
	ExecutionCompleted        ExecutionEventType = "execution_completed"
	ExecutionFailed           ExecutionEventType = "execution_failed"
	ExecutionWaiting          ExecutionEventType = "execution_waiting"
	ExecutionPaused           ExecutionEventType = "execution_paused"
	ExecutionResumed          ExecutionEventType = "execution_resumed"
	ExecutionCancelledEvent   ExecutionEventType = "execution_cancelled"
	ExecutionApprovalResolved ExecutionEventType = "execution_approval_resolved"
	ExecutionLogEntry         ExecutionEventType = "execution_log"
	ExecutionRetried          ExecutionEventType = "execution_retried"
)

// ExecutionEvent represents an execution state change event
type ExecutionEvent struct {
	Type        ExecutionEventType `json:"type"`
	ExecutionID string             `json:"execution_id"`
	WorkflowID  string             `json:"workflow_id"`
	AgentNodeID string             `json:"agent_node_id"`
	Status      string             `json:"status"`
	Timestamp   time.Time          `json:"timestamp"`
	Data        interface{}        `json:"data,omitempty"`
}

// ExecutionEventBus manages execution event broadcasting
type ExecutionEventBus struct {
	subscribers map[string]chan ExecutionEvent
	mutex       sync.RWMutex
	dropped     atomic.Int64
}

// NewExecutionEventBus creates a new execution event bus
func NewExecutionEventBus() *ExecutionEventBus {
	return &ExecutionEventBus{
		subscribers: make(map[string]chan ExecutionEvent),
	}
}

// Subscribe adds a new subscriber to the event bus
func (bus *ExecutionEventBus) Subscribe(subscriberID string) chan ExecutionEvent {
	return bus.SubscribeWithBuffer(subscriberID, 100)
}

// SubscribeWithBuffer adds a new subscriber with a custom channel buffer size.
func (bus *ExecutionEventBus) SubscribeWithBuffer(subscriberID string, bufferSize int) chan ExecutionEvent {
	if bufferSize <= 0 {
		bufferSize = 100
	}
	bus.mutex.Lock()
	defer bus.mutex.Unlock()

	ch := make(chan ExecutionEvent, bufferSize) // Buffer to prevent blocking
	bus.subscribers[subscriberID] = ch

	logger.Logger.Debug().Msgf("[ExecutionEventBus] Subscriber %s added, total subscribers: %d", subscriberID, len(bus.subscribers))
	return ch
}

// Unsubscribe removes a subscriber from the event bus
func (bus *ExecutionEventBus) Unsubscribe(subscriberID string) {
	bus.mutex.Lock()
	defer bus.mutex.Unlock()

	if ch, exists := bus.subscribers[subscriberID]; exists {
		close(ch)
		delete(bus.subscribers, subscriberID)
		logger.Logger.Debug().Msgf("[ExecutionEventBus] Subscriber %s removed, total subscribers: %d", subscriberID, len(bus.subscribers))
	}
}

// Publish broadcasts an event to all subscribers
func (bus *ExecutionEventBus) Publish(event ExecutionEvent) {
	bus.mutex.RLock()
	defer bus.mutex.RUnlock()

	logger.Logger.Debug().Msgf("[ExecutionEventBus] Publishing event: %s for execution %s to %d subscribers",
		event.Type, event.ExecutionID, len(bus.subscribers))

	for subscriberID, ch := range bus.subscribers {
		select {
		case ch <- event:
			// Event sent successfully
		default:
			// Channel is full, skip this subscriber to prevent blocking
			bus.dropped.Add(1)
			logger.Logger.Warn().Msgf("[ExecutionEventBus] Warning: Channel full for subscriber %s, skipping event", subscriberID)
		}
	}
}

// DroppedCount returns the total number of execution events dropped due to full subscriber channels.
func (bus *ExecutionEventBus) DroppedCount() int64 {
	return bus.dropped.Load()
}

// GetSubscriberCount returns the number of active subscribers
func (bus *ExecutionEventBus) GetSubscriberCount() int {
	bus.mutex.RLock()
	defer bus.mutex.RUnlock()
	return len(bus.subscribers)
}

// ToJSON converts an execution event to JSON string
func (event *ExecutionEvent) ToJSON() (string, error) {
	data, err := json.Marshal(event)
	if err != nil {
		return "", err
	}
	return string(data), nil
}

// Global event bus instance
var GlobalExecutionEventBus = NewExecutionEventBus()

// Helper functions for common event types

// PublishExecutionCreated publishes an execution created event
func PublishExecutionCreated(executionID, workflowID, agentNodeID string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionCreated,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      "created",
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}

// PublishExecutionStarted publishes an execution started event
func PublishExecutionStarted(executionID, workflowID, agentNodeID string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionStarted,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      "running",
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}

// PublishExecutionUpdated publishes an execution updated event
func PublishExecutionUpdated(executionID, workflowID, agentNodeID, status string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionUpdated,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      status,
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}

// PublishExecutionCompleted publishes an execution completed event
func PublishExecutionCompleted(executionID, workflowID, agentNodeID string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionCompleted,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      string(types.ExecutionStatusSucceeded),
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}

// PublishExecutionFailed publishes an execution failed event
func PublishExecutionFailed(executionID, workflowID, agentNodeID string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionFailed,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      "failed",
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}

// PublishExecutionWaiting publishes an event when an execution enters the waiting state.
func PublishExecutionWaiting(executionID, workflowID, agentNodeID string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionWaiting,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      types.ExecutionStatusWaiting,
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}

// PublishExecutionPaused publishes an event when an execution is externally paused.
func PublishExecutionPaused(executionID, workflowID, agentNodeID string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionPaused,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      types.ExecutionStatusPaused,
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}

// PublishExecutionResumed publishes an event when a paused execution is resumed.
func PublishExecutionResumed(executionID, workflowID, agentNodeID string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionResumed,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      types.ExecutionStatusRunning,
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}

// PublishExecutionCancelled publishes an event when an execution is externally cancelled.
func PublishExecutionCancelled(executionID, workflowID, agentNodeID string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionCancelledEvent,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      types.ExecutionStatusCancelled,
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}

// PublishExecutionApprovalResolved publishes an event when an approval decision is received.
func PublishExecutionApprovalResolved(executionID, workflowID, agentNodeID, newStatus string, data interface{}) {
	event := ExecutionEvent{
		Type:        ExecutionApprovalResolved,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		AgentNodeID: agentNodeID,
		Status:      newStatus,
		Timestamp:   time.Now(),
		Data:        data,
	}
	GlobalExecutionEventBus.Publish(event)
}
