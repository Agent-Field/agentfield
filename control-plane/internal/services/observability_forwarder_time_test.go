package services

import (
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/stretchr/testify/require"
)

// Outgoing webhook events carry their time as UTC RFC 3339 with a fractional
// second (RFC3339Nano), so a receiver can order two events from the same second.

func newTimeTestForwarder() *observabilityForwarder {
	return NewObservabilityForwarder(newMockObservabilityStore(), ObservabilityForwarderConfig{}).(*observabilityForwarder)
}

func TestObservabilityForwarder_IdentityEventKeepsSubSecond(t *testing.T) {
	forwarder := newTimeTestForwarder()

	obsEvent := forwarder.transformIdentityEvent(events.IdentityEvent{
		Type:      events.AgentTagsApproved,
		NodeID:    "node-123",
		Actor:     "admin",
		Tags:      []string{"prod"},
		Timestamp: time.Date(2026, 12, 16, 10, 0, 0, 120_000_000, time.UTC),
	})

	require.Equal(t, "agent_tags_approved", obsEvent.EventType)
	require.Equal(t, "identity", obsEvent.EventSource)
	require.Equal(t, "2026-12-16T10:00:00.12Z", obsEvent.Timestamp)
}

func TestObservabilityForwarder_IdentityEventsSameSecondOrderByTimestamp(t *testing.T) {
	forwarder := newTimeTestForwarder()

	approve := forwarder.transformIdentityEvent(events.IdentityEvent{
		Type:      events.AgentTagsApproved,
		NodeID:    "node-123",
		Actor:     "admin",
		Timestamp: time.Date(2026, 12, 16, 10, 0, 0, 0, time.UTC),
	})
	revoke := forwarder.transformIdentityEvent(events.IdentityEvent{
		Type:      events.AgentTagsRevoked,
		NodeID:    "node-123",
		Actor:     "admin",
		Reason:    "mistake",
		Timestamp: time.Date(2026, 12, 16, 10, 0, 0, 120_000_000, time.UTC),
	})

	// Both fall in the same wall-clock second; only the fraction tells them apart.
	approveAt, err := time.Parse(time.RFC3339Nano, approve.Timestamp)
	require.NoError(t, err)
	revokeAt, err := time.Parse(time.RFC3339Nano, revoke.Timestamp)
	require.NoError(t, err)

	require.Equal(t, "2026-12-16T10:00:00Z", approve.Timestamp)
	require.Equal(t, "2026-12-16T10:00:00.12Z", revoke.Timestamp)
	require.True(t, approveAt.Before(revokeAt), "approve %s should precede revoke %s", approveAt, revokeAt)
	require.NotEqual(t, approve.Timestamp, revoke.Timestamp)
}

func TestObservabilityForwarder_IdentityEventNonUTCBecomesUTC(t *testing.T) {
	forwarder := newTimeTestForwarder()

	// 05:00 EST is 10:00 UTC; the receiver must see a "Z" timestamp, not "-05:00".
	local := time.FixedZone("EST", -5*60*60)
	obsEvent := forwarder.transformIdentityEvent(events.IdentityEvent{
		Type:      events.DIDRegistered,
		NodeID:    "node-123",
		DID:       "did:key:zabc",
		Method:    "key",
		Timestamp: time.Date(2026, 12, 16, 5, 0, 0, 120_000_000, local),
	})

	require.Equal(t, "2026-12-16T10:00:00.12Z", obsEvent.Timestamp)
}

func TestObservabilityForwarder_OtherTransformsKeepSubSecond(t *testing.T) {
	forwarder := newTimeTestForwarder()
	at := time.Date(2026, 12, 16, 10, 0, 0, 120_000_000, time.UTC)
	want := "2026-12-16T10:00:00.12Z"

	t.Run("credential", func(t *testing.T) {
		obsEvent := forwarder.transformCredentialEvent(events.CredentialEvent{
			Type:        events.ExecutionCredentialIssued,
			VCID:        "vc-1",
			ExecutionID: "exec-1",
			WorkflowID:  "wf-1",
			IssuerDID:   "did:key:zissuer",
			SubjectDID:  "did:key:zsubject",
			IssuedAt:    at,
			Timestamp:   at,
		})
		require.Equal(t, "credential", obsEvent.EventSource)
		require.Equal(t, want, obsEvent.Timestamp)
	})

	t.Run("access", func(t *testing.T) {
		obsEvent := forwarder.transformAccessEvent(events.AccessEvent{
			Type:         events.AccessDecision,
			Decision:     "allow",
			CallerNodeID: "node-123",
			Timestamp:    at,
		})
		require.Equal(t, "access", obsEvent.EventSource)
		require.Equal(t, want, obsEvent.Timestamp)
	})

	t.Run("execution", func(t *testing.T) {
		obsEvent := forwarder.transformExecutionEvent(events.ExecutionEvent{
			Type:        events.ExecutionCompleted,
			ExecutionID: "exec-1",
			Status:      "succeeded",
			Timestamp:   at,
		})
		require.Equal(t, "execution", obsEvent.EventSource)
		require.Equal(t, want, obsEvent.Timestamp)
	})
}
