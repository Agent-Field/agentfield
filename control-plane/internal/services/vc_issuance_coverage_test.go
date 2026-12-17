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

	didService := NewDIDService(didCfg, ks, registry)
	require.NoError(t, didService.Initialize("vc-ensure-warn-srv"))
	vcService := NewVCService(didCfg, didService, provider)
	require.NoError(t, vcService.Initialize())

	node := &types.AgentNode{
		ID:        "vc-ensure-fail-node",
		Version:   "1.0.0",
		BaseURL:   "http://127.0.0.1:9150",
		Reasoners: []types.ReasonerDefinition{{ID: "run"}},
	}
	require.NoError(t, provider.RegisterAgent(ctx, node))

	regResp, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: node.ID,
		Reasoners:   node.Reasoners,
	})
	require.NoError(t, err)
	require.True(t, regResp.Success)

	// Quarantine the agent DID so EnsureAgentDID fails while the control plane can still sign.
	registry.mu.Lock()
	registry.quarantined[regResp.IdentityPackage.AgentDID.DID] = "quarantined for warn test"
	registry.mu.Unlock()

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

	cpDID, cpErr := didService.GetControlPlaneIssuerDID()
	require.NoError(t, cpErr)
	require.NoError(t, err)
	require.NotNil(t, vc, "control plane must still issue a receipt when EnsureAgentDID fails")
	require.Equal(t, cpDID, vc.IssuerDID)
	require.Empty(t, vc.TargetDID)

	logged := logBuf.String()
	require.Contains(t, logged, `"level":"warn"`)
	require.Contains(t, logged, "Failed to ensure agent DID before execution VC issuance")
	require.Contains(t, logged, "exec-ensure-fail-1")
	require.Contains(t, logged, node.ID)
}
