package events

import (
	"sync"
	"sync/atomic"
)

// EventBus provides a generic pub/sub channel for real-time updates.
type EventBus[T any] struct {
	subscribers map[string]chan T
	mutex       sync.RWMutex
	bufferSize  int
	dropped     atomic.Int64
}

// NewEventBus constructs an EventBus with a default buffer for subscriber channels.
func NewEventBus[T any]() *EventBus[T] {
	return &EventBus[T]{
		subscribers: make(map[string]chan T),
		bufferSize:  100,
	}
}

// Subscribe registers a subscriber and returns a channel to receive events.
func (bus *EventBus[T]) Subscribe(subscriberID string) chan T {
	return bus.SubscribeWithBuffer(subscriberID, bus.bufferSize)
}

// SubscribeWithBuffer registers a subscriber with a custom channel buffer size.
// Falls back to the bus default buffer size when bufferSize <= 0.
func (bus *EventBus[T]) SubscribeWithBuffer(subscriberID string, bufferSize int) chan T {
	if bufferSize <= 0 {
		bufferSize = bus.bufferSize
	}
	bus.mutex.Lock()
	defer bus.mutex.Unlock()

	ch := make(chan T, bufferSize)
	bus.subscribers[subscriberID] = ch
	return ch
}

// Unsubscribe removes the subscriber and closes the channel.
func (bus *EventBus[T]) Unsubscribe(subscriberID string) {
	bus.mutex.Lock()
	defer bus.mutex.Unlock()

	if ch, ok := bus.subscribers[subscriberID]; ok {
		close(ch)
		delete(bus.subscribers, subscriberID)
	}
}

// Publish delivers an event to all subscribers without blocking.
func (bus *EventBus[T]) Publish(event T) {
	bus.mutex.RLock()
	defer bus.mutex.RUnlock()

	for id, ch := range bus.subscribers {
		select {
		case ch <- event:
		default:
			// drop event for slow subscriber to avoid blocking
			bus.dropped.Add(1)
			_ = id
		}
	}
}

// DroppedCount returns the total number of events dropped due to full subscriber channels.
func (bus *EventBus[T]) DroppedCount() int64 {
	return bus.dropped.Load()
}

// SubscriberCount returns number of active subscribers.
func (bus *EventBus[T]) SubscriberCount() int {
	bus.mutex.RLock()
	defer bus.mutex.RUnlock()
	return len(bus.subscribers)
}
