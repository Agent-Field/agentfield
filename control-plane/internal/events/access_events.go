package events

import (
	"time"
	"unicode/utf8"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// AccessEventType represents the type of access control event.
type AccessEventType string

const (
	AccessDecision AccessEventType = "access_decision"

	// MaxAccessEventStringBytes caps free-form string fields (reason, constraint actual)
	// in emitted access_decision events so untrusted inputs cannot bloat the event feed.
	MaxAccessEventStringBytes = 1024
	truncationEllipsis        = "…"
)

// AccessEvent represents an authorization decision made by the permission middleware.
type AccessEvent struct {
	Type             AccessEventType         `json:"type"`
	Decision         string                  `json:"decision"` // "allow" or "deny"
	PolicyID         int64                   `json:"policy_id,omitempty"`
	PolicyName       string                  `json:"policy_name,omitempty"`
	Reason           string                  `json:"reason,omitempty"`
	CallerNodeID     string                  `json:"caller_node_id,omitempty"`
	CallerDID        string                  `json:"caller_did,omitempty"`
	TargetNodeID     string                  `json:"target_node_id,omitempty"`
	TargetDID        string                  `json:"target_did,omitempty"`
	Function         string                  `json:"function,omitempty"`
	FailedConstraint *types.FailedConstraint `json:"failed_constraint,omitempty"`
	ExecutionID      string                  `json:"execution_id,omitempty"`
	WorkflowID       string                  `json:"workflow_id,omitempty"`
	Timestamp        time.Time               `json:"timestamp"`
}

// GlobalAccessEventBus broadcasts access decision events without blocking callers.
var GlobalAccessEventBus = NewEventBus[AccessEvent]()

// truncateUTF8String caps s to at most maxBytes UTF-8 bytes, appending "…" when truncated.
func truncateUTF8String(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	ellipsisLen := len(truncationEllipsis)
	if maxBytes <= ellipsisLen {
		return truncationEllipsis[:maxBytes]
	}
	limit := maxBytes - ellipsisLen
	for limit > 0 && !utf8.RuneStart(s[limit]) {
		limit--
	}
	return s[:limit] + truncationEllipsis
}

// PublishAccessDecision publishes an access_decision event on the global bus.
func PublishAccessDecision(event AccessEvent) {
	if event.Type == "" {
		event.Type = AccessDecision
	}
	if event.Timestamp.IsZero() {
		event.Timestamp = time.Now().UTC()
	}
	event.Reason = truncateUTF8String(event.Reason, MaxAccessEventStringBytes)
	if event.FailedConstraint != nil {
		fc := *event.FailedConstraint
		if actualStr, ok := fc.Actual.(string); ok {
			fc.Actual = truncateUTF8String(actualStr, MaxAccessEventStringBytes)
		}
		event.FailedConstraint = &fc
	}
	GlobalAccessEventBus.Publish(event)
}
