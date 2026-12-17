package capabilities

import (
	"context"

	"github.com/Agent-Field/agentfield/integrations/floo/node/internal/config"
	"github.com/Agent-Field/agentfield/integrations/floo/node/internal/floo"
	"github.com/Agent-Field/agentfield/sdk/go/inputs"
	afagent "github.com/Agent-Field/agentfield/sdk/go/agent"
)

type Runtime struct {
	Config config.Config
	Floo   *floo.Client
}

func Register(agent *afagent.Agent, rt Runtime) {
	agent.RegisterReasoner("health", rt.health, afagent.WithDescription("Report Floo MCP connectivity and configuration"))
	agent.RegisterReasoner("list_tools", rt.listTools, afagent.WithDescription("List the tools exposed by the Floo MCP server"))
	agent.RegisterReasoner("call_tool", rt.callTool, afagent.WithDescription("Call one Floo MCP tool by name with an arguments object"))
}

func (rt Runtime) health(ctx context.Context, _ map[string]any) (any, error) {
	out, err := rt.Floo.Health(ctx)
	if err != nil {
		return nil, err
	}
	return map[string]any{"status": "ok", "node_id": rt.Config.NodeID, "floo": out}, nil
}

func (rt Runtime) listTools(ctx context.Context, _ map[string]any) (any, error) {
	return rt.Floo.ListTools(ctx)
}

func (rt Runtime) callTool(ctx context.Context, input map[string]any) (any, error) {
	name, err := inputs.RequiredString(input, "name")
	if err != nil {
		return nil, err
	}
	arguments := map[string]any{}
	if raw, ok := input["arguments"].(map[string]any); ok && raw != nil {
		arguments = raw
	}
	return rt.Floo.CallTool(ctx, name, arguments)
}
