package cli

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

func TestVerifyProvenanceJSON_LegacyChainEmptyComponents(t *testing.T) {
	legacy := types.WorkflowVCChainResponse{
		WorkflowID:   "wf-empty",
		ComponentVCs: []types.ExecutionVC{},
		WorkflowVC:   types.WorkflowVC{WorkflowID: "wf-empty"},
		Status:       "completed",
	}
	raw, err := json.Marshal(legacy)
	if err != nil {
		t.Fatal(err)
	}
	res := VerifyProvenanceJSON(raw, VerifyOptions{})
	if res.FormatValid != true || res.Type != "workflow" {
		t.Fatalf("expected workflow parse, got type=%q formatValid=%v", res.Type, res.FormatValid)
	}
}

func TestVerifyProvenanceJSON_ZeroCredentialsMessage(t *testing.T) {
	legacy := types.WorkflowVCChainResponse{
		WorkflowID:   "wf-no-vcs",
		ComponentVCs: []types.ExecutionVC{},
		WorkflowVC:   types.WorkflowVC{WorkflowID: "wf-no-vcs"},
		Status:       "completed",
		Verifiable:   true,
	}
	raw, err := json.Marshal(legacy)
	if err != nil {
		t.Fatal(err)
	}
	res := VerifyProvenanceJSON(raw, VerifyOptions{})
	if res.Valid {
		t.Fatalf("expected zero-credential workflow chain to fail verification, got valid=true")
	}
	if res.Comprehensive == nil || res.Comprehensive.OverallScore != 0 {
		t.Fatalf("expected score 0, got %+v", res.Comprehensive)
	}
	if len(res.Comprehensive.CriticalIssues) != 1 || res.Comprehensive.CriticalIssues[0].Type != "no_vcs_found" {
		t.Fatalf("expected single no_vcs_found issue, got %+v", res.Comprehensive.CriticalIssues)
	}
	if !strings.Contains(strings.ToLower(res.Message), "no verifiable credentials found") {
		t.Fatalf("expected zero-credential message, got %q", res.Message)
	}

	var buf bytes.Buffer
	renderPrettyResult(&buf, res, true)
	pretty := buf.String()
	if !strings.Contains(strings.ToLower(pretty), "no verifiable credentials found") {
		t.Fatalf("expected pretty CLI output to report no verifiable credentials found, got %q", pretty)
	}
}

func TestVerifyProvenanceJSON_InvalidJSON(t *testing.T) {
	res := VerifyProvenanceJSON([]byte(`not json`), VerifyOptions{})
	if res.FormatValid || res.Valid {
		t.Fatalf("expected invalid")
	}
}

func TestResolveWebDID_DecodesEncodedPortInHost(t *testing.T) {
	_, err := resolveWebDID("did:web:example.com%3A8443:agents:test-agent")
	if err == nil {
		t.Fatalf("expected network fetch to fail in test environment")
	}
	if strings.Contains(err.Error(), "invalid did:web domain") || strings.Contains(err.Error(), "invalid URL") {
		t.Fatalf("expected encoded port to be accepted before fetch, got %v", err)
	}
}
