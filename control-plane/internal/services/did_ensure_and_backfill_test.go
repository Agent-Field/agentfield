package services

import (
	"bytes"
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/rs/zerolog"
	"github.com/stretchr/testify/require"
)

func TestDIDService_EnsureAgentDID_Idempotent(t *testing.T) {
	service, _, provider, ctx, _ := setupDIDTestEnvironment(t)

	node := &types.AgentNode{
		ID:        "didless-stored-node",
		Version:   "1.0.0",
		BaseURL:   "http://127.0.0.1:9100",
		Reasoners: []types.ReasonerDefinition{{ID: "plan"}},
		Skills:    []types.SkillDefinition{{ID: "search"}},
	}
	require.NoError(t, provider.RegisterAgent(ctx, node))

	// Precondition: stored node has no DID yet.
	_, err := service.GetExistingAgentDID(node.ID)
	require.Error(t, err)

	// First EnsureAgentDID derives and stores a DID.
	first, err := service.EnsureAgentDID(ctx, node.ID, node.Reasoners, node.Skills)
	require.NoError(t, err)
	require.NotNil(t, first)
	require.NotEmpty(t, first.DID)
	require.Contains(t, first.Reasoners, "plan")
	require.Contains(t, first.Skills, "search")

	// Second EnsureAgentDID is a no-op and returns the exact same identity without mutating it.
	second, err := service.EnsureAgentDID(ctx, node.ID, nil, nil)
	require.NoError(t, err)
	require.NotNil(t, second)
	require.Equal(t, first.DID, second.DID)
	require.Equal(t, first.DerivationPath, second.DerivationPath)
	require.Contains(t, second.Reasoners, "plan")
	require.Contains(t, second.Skills, "search")
}

func TestVCService_GenerateExecutionVC_EnsuresMissingNodeDID(t *testing.T) {
	vcService, didService, provider, ctx := setupVCTestEnvironment(t)

	// Store an agent node without registering a DID for it.
	node := &types.AgentNode{
		ID:        "vc-didless-node",
		Version:   "1.0.0",
		BaseURL:   "http://127.0.0.1:9101",
		Reasoners: []types.ReasonerDefinition{{ID: "run"}},
	}
	require.NoError(t, provider.RegisterAgent(ctx, node))

	// Store an execution record referencing that DID-less node.
	now := time.Now().UTC()
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-ensure-did-1",
		RunID:       "run-ensure-did-1",
		AgentNodeID: node.ID,
		ReasonerID:  "run",
		NodeID:      node.ID,
		Status:      types.ExecutionStatusSucceeded,
		StartedAt:   now,
		CompletedAt: &now,
		CreatedAt:   now,
		UpdatedAt:   now,
	}))

	// Precondition: node has no DID yet.
	_, err := didService.GetExistingAgentDID(node.ID)
	require.Error(t, err)

	// GenerateExecutionVC with empty DIDs should ensure the stored node's DID and issue a VC.
	vc, err := vcService.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  "exec-ensure-did-1",
		WorkflowID:   "run-ensure-did-1",
		SessionID:    "session-1",
		CallerDID:    "",
		TargetDID:    "",
		AgentNodeDID: "",
		Timestamp:    now,
	}, []byte(`{"q":"hi"}`), []byte(`{"a":"ok"}`), "succeeded", nil, 42)
	require.NoError(t, err)
	require.NotNil(t, vc, "VC should be issued after EnsureAgentDID populates missing node DID")

	ensured, err := didService.GetExistingAgentDID(node.ID)
	require.NoError(t, err)
	require.NotEmpty(t, ensured.DID)
	cpDID, err := didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)
	require.Equal(t, cpDID, vc.IssuerDID)
	require.Equal(t, ensured.Reasoners["run"].DID, vc.TargetDID)
	require.Empty(t, vc.CallerDID, "execution with no recorded caller must not invent target agent as caller")
}

func TestDIDService_BackfillExistingNodes_DIDWebAndWarnCount(t *testing.T) {
	t.Run("creates did:web documents for pre-existing nodes", func(t *testing.T) {
		service, _, provider, ctx, _ := setupDIDTestEnvironment(t)
		didWebSvc := NewDIDWebService("localhost:8080", service, provider)
		service.SetDIDWebService(didWebSvc)

		// One node with no DID at all, one node that already had did:key but no did:web.
		nodeNoDID := &types.AgentNode{ID: "backfill-no-did", BaseURL: "http://127.0.0.1:9201"}
		nodeKeyOnly := &types.AgentNode{ID: "backfill-key-only", BaseURL: "http://127.0.0.1:9202"}
		require.NoError(t, provider.RegisterAgent(ctx, nodeNoDID))
		require.NoError(t, provider.RegisterAgent(ctx, nodeKeyOnly))

		resp, err := service.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: nodeKeyOnly.ID})
		require.NoError(t, err)
		require.True(t, resp.Success)

		require.NoError(t, service.BackfillExistingNodes(ctx, provider))

		for _, id := range []string{nodeNoDID.ID, nodeKeyOnly.ID} {
			didInfo, err := service.GetExistingAgentDID(id)
			require.NoError(t, err)
			require.NotEmpty(t, didInfo.DID)

			docRec, err := provider.GetDIDDocumentByAgentID(ctx, id)
			require.NoError(t, err, "backfill must create did:web document for %s", id)
			require.NotNil(t, docRec)
			require.Equal(t, id, docRec.AgentID)
		}
	})

	t.Run("logs warn with error count when per-node backfill fails", func(t *testing.T) {
		provider, ctx := setupTestStorage(t)
		registry := NewDIDRegistryWithStorage(provider)
		require.NoError(t, registry.Initialize())

		ksDir := filepath.Join(t.TempDir(), "keys")
		ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
		require.NoError(t, err)

		didCfg := &config.DIDConfig{
			Enabled:  true,
			Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"},
		}
		service := NewDIDService(didCfg, ks, registry)
		require.NoError(t, service.Initialize("backfill-warn-srv"))

		// Register a node with an empty ID? SQLite allows empty? Instead quarantine an existing node
		// or register a valid node and pass a failing DIDWebService / broken storage!
		// Even simpler: register a valid node and attach a failing didWebService stub.
		node := &types.AgentNode{ID: "backfill-bad-web", BaseURL: "http://127.0.0.1:9203"}
		require.NoError(t, provider.RegisterAgent(ctx, node))

		var logBuf bytes.Buffer
		prevLogger := logger.Logger
		logger.Logger = zerolog.New(&logBuf)
		t.Cleanup(func() { logger.Logger = prevLogger })

		service.SetDIDWebService(&failingDIDWebEnsurer{})
		err = service.BackfillExistingNodes(ctx, provider)
		require.Error(t, err, "BackfillExistingNodes should return an error summarizing per-node failures")
		require.Contains(t, err.Error(), "1")
		require.Contains(t, logBuf.String(), `"level":"warn"`)
		require.Contains(t, logBuf.String(), `"errors":1`)
	})
}

type failingDIDWebEnsurer struct{}

func (f *failingDIDWebEnsurer) GetOrCreateDIDDocument(ctx context.Context, agentID string) (*types.DIDWebDocument, string, error) {
	return nil, "", context.DeadlineExceeded
}
