package services

import (
	"bytes"
	"path/filepath"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/rs/zerolog"
	"github.com/stretchr/testify/require"
)

func TestVCService_GenerateExecutionVC_LogsWarnWhenEnsureAgentDIDFails(t *testing.T) {
	provider, ctx := setupTestStorage(t)
	registry := NewDIDRegistryWithStorage(provider)
	require.NoError(t, registry.Initialize())

	keystoreDir := filepath.Join(t.TempDir(), "keys")
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: keystoreDir, Type: "local"})
	require.NoError(t, err)

	didCfg := &config.DIDConfig{
		Enabled:  true,
		Keystore: config.KeystoreConfig{Path: keystoreDir, Type: "local"},
		VCRequirements: config.VCRequirements{
			RequireVCForExecution: true,
			PersistExecutionVC:    true,
			HashSensitiveData:     true,
		},
	}

	// Intentionally leave didService uninitialized so EnsureAgentDID fails with
	// a registry-not-initialized error while DID & VC generation are enabled.
	didService := NewDIDService(didCfg, ks, registry)
	vcService := NewVCService(didCfg, didService, provider)
	require.NoError(t, vcService.Initialize())

	node := &types.AgentNode{
		ID:        "vc-ensure-fail-node",
		Version:   "1.0.0",
		BaseURL:   "http://127.0.0.1:9150",
		Reasoners: []types.ReasonerDefinition{{ID: "run"}},
	}
	require.NoError(t, provider.RegisterAgent(ctx, node))

	now := time.Now().UTC()
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-ensure-fail-1",
		RunID:       "run-ensure-fail-1",
		AgentNodeID: node.ID,
		ReasonerID:  "run",
		NodeID:      node.ID,
		Status:      types.ExecutionStatusSucceeded,
		StartedAt:   now,
		CompletedAt: &now,
		CreatedAt:   now,
		UpdatedAt:   now,
	}))

	var logBuf bytes.Buffer
	prevLogger := logger.Logger
	logger.Logger = zerolog.New(&logBuf)
	t.Cleanup(func() { logger.Logger = prevLogger })

	vc, err := vcService.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  "exec-ensure-fail-1",
		WorkflowID:   "run-ensure-fail-1",
		SessionID:    "session-1",
		CallerDID:    "",
		TargetDID:    "",
		AgentNodeDID: "",
		Timestamp:    now,
	}, []byte(`{"q":"hi"}`), []byte(`{"a":"ok"}`), "succeeded", nil, 15)

	require.NoError(t, err)
	require.Nil(t, vc, "VC generation must skip gracefully when EnsureAgentDID fails and no CallerDID exists")

	logged := logBuf.String()
	require.Contains(t, logged, `"level":"warn"`)
	require.Contains(t, logged, "Failed to ensure missing agent DID before execution VC issuance")
	require.Contains(t, logged, "exec-ensure-fail-1")
	require.Contains(t, logged, node.ID)
}
