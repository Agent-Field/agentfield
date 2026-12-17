package events

import (
	"strings"
	"time"
)

// IdentityEventType represents the type of identity lifecycle event.
type IdentityEventType string

const (
	AgentTagsApproved IdentityEventType = "agent_tags_approved"
	AgentTagsRejected IdentityEventType = "agent_tags_rejected"
	AgentTagsRevoked  IdentityEventType = "agent_tags_revoked"
	DIDRegistered     IdentityEventType = "did_registered"
)

// IdentityEvent represents an identity or tag approval state change.
type IdentityEvent struct {
	Type      IdentityEventType `json:"type"`
	NodeID    string            `json:"node_id"`
	Tags      []string          `json:"tags,omitempty"`
	Actor     string            `json:"actor,omitempty"`
	Reason    string            `json:"reason,omitempty"`
	DID       string            `json:"did,omitempty"`
	Method    string            `json:"method,omitempty"` // "key" or "web" for did_registered
	Timestamp time.Time         `json:"timestamp"`
}

// GlobalIdentityEventBus broadcasts identity events without blocking callers.
var GlobalIdentityEventBus = NewEventBus[IdentityEvent]()

// PublishAgentTagsApproved publishes an agent_tags_approved event.
func PublishAgentTagsApproved(nodeID string, tags []string, actor string) {
	tagsCopy := append([]string(nil), tags...)
	GlobalIdentityEventBus.Publish(IdentityEvent{
		Type:      AgentTagsApproved,
		NodeID:    nodeID,
		Tags:      tagsCopy,
		Actor:     actor,
		Timestamp: time.Now().UTC(),
	})
}

// PublishAgentTagsRejected publishes an agent_tags_rejected event.
func PublishAgentTagsRejected(nodeID string, tags []string, actor string, reason ...string) {
	tagsCopy := append([]string(nil), tags...)
	var reasonText string
	if len(reason) > 0 {
		reasonText = reason[0]
	}
	GlobalIdentityEventBus.Publish(IdentityEvent{
		Type:      AgentTagsRejected,
		NodeID:    nodeID,
		Tags:      tagsCopy,
		Actor:     actor,
		Reason:    reasonText,
		Timestamp: time.Now().UTC(),
	})
}

// PublishAgentTagsRevoked publishes an agent_tags_revoked event.
func PublishAgentTagsRevoked(nodeID string, tags []string, actor string) {
	tagsCopy := append([]string(nil), tags...)
	GlobalIdentityEventBus.Publish(IdentityEvent{
		Type:      AgentTagsRevoked,
		NodeID:    nodeID,
		Tags:      tagsCopy,
		Actor:     actor,
		Timestamp: time.Now().UTC(),
	})
}

// PublishDIDRegistered publishes a did_registered event with its DID method ("key" or "web").
func PublishDIDRegistered(nodeID, did, method string) {
	if method == "" {
		switch {
		case strings.HasPrefix(did, "did:key:"):
			method = "key"
		case strings.HasPrefix(did, "did:web:"):
			method = "web"
		}
	}
	GlobalIdentityEventBus.Publish(IdentityEvent{
		Type:      DIDRegistered,
		NodeID:    nodeID,
		DID:       did,
		Method:    method,
		Timestamp: time.Now().UTC(),
	})
}
