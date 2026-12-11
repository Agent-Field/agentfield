package capabilities

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Agent-Field/agentfield/integrations/floo/node/internal/config"
	"github.com/Agent-Field/agentfield/integrations/floo/node/internal/floo"
)

func TestRuntimeCapabilitiesUseFlooMCP(t *testing.T) {
	var calls []string
	var gotAuth string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode body: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		switch body["method"] {
		case "tools/list":
			calls = append(calls, "list_tools")
			_, _ = w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"deploy_app"}]}}`))
		case "tools/call":
			calls = append(calls, "call_tool")
			_, _ = w.Write([]byte(`{"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"deployed"}]}}`))
		default:
			t.Fatalf("unexpected method: %v", body["method"])
		}
	}))
	defer server.Close()

	client, err := floo.NewClient(floo.Config{MCPURL: server.URL, APIKey: "floo_test_key", HTTPClient: server.Client()})
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	rt := Runtime{Config: config.Config{NodeID: "floo-prod"}, Floo: client}

	health, err := rt.health(context.Background(), nil)
	if err != nil {
		t.Fatalf("health: %v", err)
	}
	if health.(map[string]any)["status"] != "ok" {
		t.Fatalf("health=%v", health)
	}
	if _, err := rt.callTool(context.Background(), map[string]any{"name": "deploy_app", "arguments": map[string]any{"app": "demo"}}); err != nil {
		t.Fatalf("callTool: %v", err)
	}
	if gotAuth != "Bearer floo_test_key" {
		t.Fatalf("auth=%q", gotAuth)
	}
	if strings.Join(calls, ",") != "list_tools,call_tool" {
		t.Fatalf("calls=%v", calls)
	}
}
