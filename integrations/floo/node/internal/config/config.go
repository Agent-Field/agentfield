package config

import (
	"os"
	"strconv"
	"strings"

	"github.com/Agent-Field/agentfield/integrations/floo/node/internal/floo"
	afagent "github.com/Agent-Field/agentfield/sdk/go/agent"
)

type Config struct {
	NodeID        string
	Version       string
	AgentFieldURL string
	ListenAddress string
	PublicURL     string
	Token         string
	Floo          floo.Config
}

func Load() Config {
	return Config{
		NodeID:        env("AGENTFIELD_NODE_ID", "floo"),
		Version:       env("FLOO_NODE_VERSION", "0.1.0"),
		AgentFieldURL: env("AGENTFIELD_SERVER", env("AGENTFIELD_URL", "http://localhost:8080")),
		ListenAddress: env("FLOO_NODE_LISTEN", ":8015"),
		PublicURL:     os.Getenv("FLOO_NODE_PUBLIC_URL"),
		Token:         os.Getenv("AGENTFIELD_TOKEN"),
		Floo: floo.Config{
			MCPURL:         env("FLOO_MCP_URL", "https://api.getfloo.com/mcp"),
			APIKey:         os.Getenv("FLOO_KEY"),
			TimeoutSeconds: envInt("FLOO_TIMEOUT_SECONDS", 30),
		},
	}
}

func (c Config) AgentConfig() afagent.Config {
	return afagent.Config{
		NodeID:        c.NodeID,
		Version:       c.Version,
		AgentFieldURL: c.AgentFieldURL,
		ListenAddress: c.ListenAddress,
		PublicURL:     c.PublicURL,
		Token:         c.Token,
		Tags:          []string{"floo", "mcp", "deployment"},
	}
}

func env(key, fallback string) string {
	if value := strings.TrimSpace(os.Getenv(key)); value != "" {
		return value
	}
	return fallback
}

func envInt(key string, fallback int) int {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	parsed, err := strconv.Atoi(value)
	if err != nil {
		return fallback
	}
	return parsed
}
