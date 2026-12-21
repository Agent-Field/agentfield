package main

import (
	"context"
	"log"
	"os"

	"github.com/Agent-Field/agentfield/integrations/floo/node/internal/capabilities"
	"github.com/Agent-Field/agentfield/integrations/floo/node/internal/config"
	"github.com/Agent-Field/agentfield/integrations/floo/node/internal/floo"
	afagent "github.com/Agent-Field/agentfield/sdk/go/agent"
)

func main() {
	cfg := config.Load()
	logger := log.New(os.Stdout, "[floo-node] ", log.LstdFlags)

	client, err := floo.NewClient(cfg.Floo)
	if err != nil {
		logger.Fatalf("initialize floo client: %v", err)
	}
	agentCfg := cfg.AgentConfig()
	agentCfg.Logger = logger
	agent, err := afagent.New(agentCfg)
	if err != nil {
		logger.Fatalf("initialize agent: %v", err)
	}
	capabilities.Register(agent, capabilities.Runtime{Config: cfg, Floo: client})
	if err := agent.Run(context.Background()); err != nil {
		logger.Fatal(err)
	}
}
