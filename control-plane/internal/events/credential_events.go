package events

import "time"

// CredentialEventType represents the type of credential issuance event.
type CredentialEventType string

const (
	ExecutionCredentialIssued CredentialEventType = "execution_credential_issued"
	WorkflowCredentialIssued  CredentialEventType = "workflow_credential_issued"
)

// CredentialEvent represents a verifiable credential issuance event.
type CredentialEvent struct {
	Type        CredentialEventType `json:"type"`
	VCID        string              `json:"vc_id"`
	ExecutionID string              `json:"execution_id,omitempty"`
	WorkflowID  string              `json:"workflow_id,omitempty"`
	IssuerDID   string              `json:"issuer_did,omitempty"`
	SubjectDID  string              `json:"subject_did,omitempty"`
	IssuedAt    time.Time           `json:"issued_at"`
	Timestamp   time.Time           `json:"timestamp"`
}

// GlobalCredentialEventBus broadcasts credential issuance events without blocking callers.
var GlobalCredentialEventBus = NewEventBus[CredentialEvent]()

// PublishExecutionCredentialIssued publishes an execution_credential_issued event.
func PublishExecutionCredentialIssued(vcID, executionID, workflowID, issuerDID, subjectDID string, issuedAt time.Time) {
	if issuedAt.IsZero() {
		issuedAt = time.Now().UTC()
	}
	GlobalCredentialEventBus.Publish(CredentialEvent{
		Type:        ExecutionCredentialIssued,
		VCID:        vcID,
		ExecutionID: executionID,
		WorkflowID:  workflowID,
		IssuerDID:   issuerDID,
		SubjectDID:  subjectDID,
		IssuedAt:    issuedAt.UTC(),
		Timestamp:   time.Now().UTC(),
	})
}

// PublishWorkflowCredentialIssued publishes a workflow_credential_issued event.
func PublishWorkflowCredentialIssued(vcID, workflowID, issuerDID, subjectDID string, issuedAt time.Time) {
	if issuedAt.IsZero() {
		issuedAt = time.Now().UTC()
	}
	GlobalCredentialEventBus.Publish(CredentialEvent{
		Type:       WorkflowCredentialIssued,
		VCID:       vcID,
		WorkflowID: workflowID,
		IssuerDID:  issuerDID,
		SubjectDID: subjectDID,
		IssuedAt:   issuedAt.UTC(),
		Timestamp:  time.Now().UTC(),
	})
}
