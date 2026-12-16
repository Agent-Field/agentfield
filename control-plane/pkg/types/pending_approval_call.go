package types

import "time"

const (
	PendingApprovalCallStateHeld       = "held"
	PendingApprovalCallStateReleasing  = "releasing"
	PendingApprovalCallStateDispatched = "dispatched"
	PendingApprovalCallStateFailed     = "failed"
	PendingApprovalCallStateTimedOut   = "timed_out"
	PendingApprovalCallStateCancelled  = "cancelled"

	PendingApprovalCallKindExecute        = "execute"
	PendingApprovalCallKindTrigger        = "trigger"
	PendingApprovalCallKindLegacyReasoner = "legacy_reasoner"
	PendingApprovalCallKindLegacySkill    = "legacy_skill"
)

// PendingApprovalCall represents a durable record of a call held while its
// target agent awaits manual tag approval.
type PendingApprovalCall struct {
	ID                      int64      `json:"id"`
	ExecutionID             string     `json:"execution_id"`
	AgentNodeID             string     `json:"agent_node_id"`
	Kind                    string     `json:"kind"`
	State                   string     `json:"state"`
	CallerDID               string     `json:"caller_did,omitempty"`
	TargetDID               string     `json:"target_did,omitempty"`
	TargetType              string     `json:"target_type,omitempty"`
	ExecutionMode           string     `json:"execution_mode,omitempty"`
	RoutedVersion           string     `json:"routed_version,omitempty"`
	ReplaySourceRunID       string     `json:"replay_source_run_id,omitempty"`
	ReplayBeforeExecutionID string     `json:"replay_before_execution_id,omitempty"`
	ReplayMode              string     `json:"replay_mode,omitempty"`
	InboundEventID          string     `json:"inbound_event_id,omitempty"`
	TriggerID               string     `json:"trigger_id,omitempty"`
	ParentVCID              string     `json:"parent_vc_id,omitempty"`
	RequestID               string     `json:"request_id,omitempty"`
	HeldAt                  time.Time  `json:"held_at"`
	ExpiresAt               time.Time  `json:"expires_at"`
	LeaseOwner              *string    `json:"lease_owner,omitempty"`
	LeaseExpiresAt          *time.Time `json:"lease_expires_at,omitempty"`
	SettledAt               *time.Time `json:"settled_at,omitempty"`
	UpdatedAt               time.Time  `json:"updated_at"`
}
