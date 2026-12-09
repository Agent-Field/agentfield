package floo

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestClientSendsBearerAndListsTools(t *testing.T) {
	var gotAuth, gotMethod string
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Fatalf("decode body: %v", err)
		}
		gotMethod = gotBody["method"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"deploy_app"}]}}`))
	}))
	defer server.Close()

	client, err := NewClient(Config{MCPURL: server.URL, APIKey: "floo_test_key", HTTPClient: server.Client()})
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	out, err := client.ListTools(context.Background())
	if err != nil {
		t.Fatalf("ListTools: %v", err)
	}
	if gotAuth != "Bearer floo_test_key" {
		t.Fatalf("auth=%q", gotAuth)
	}
	if gotMethod != "tools/list" {
		t.Fatalf("method=%q", gotMethod)
	}
	if out == nil {
		t.Fatal("expected parsed result")
	}
}

func TestCallToolRequiresName(t *testing.T) {
	client, err := NewClient(Config{MCPURL: "https://api.getfloo.com/mcp", APIKey: "tok"})
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	if _, err := client.CallTool(context.Background(), "", nil); err == nil {
		t.Fatal("expected error for empty tool name")
	}
}

func TestNewClientRequiresAPIKey(t *testing.T) {
	if _, err := NewClient(Config{}); err == nil {
		t.Fatal("expected error without API key")
	}
}
