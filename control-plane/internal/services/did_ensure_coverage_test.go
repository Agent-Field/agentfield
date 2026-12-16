package services

import (
	"bytes"
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/rs/zerolog"
	"github.com/stretchr/testify/require"
)

type twoPhaseAgentDIDStorage struct {
	storage.StorageProvider
	calls  int
	inject *types.AgentDIDInfo
}

func (s *twoPhaseAgentDIDStorage) GetActiveAgentDID(ctx context.Context, serverID, agentNodeID string) (*types.AgentDIDInfo, error) {
	s.calls++
	if s.calls == 1 {
		return nil, nil
	}
	return s.inject, nil
}

type failingAgentDIDLookupStorage struct {
	storage.StorageProvider
	err error
}

func (s *failingAgentDIDLookupStorage) GetActiveAgentDID(ctx context.Context, serverID, agentNodeID string) (*types.AgentDIDInfo, error) {
	return nil, s.err
}

type failingListAgentDIDsStorage struct {
	storage.StorageProvider
	fail bool
	err  error
}

func (s *failingListAgentDIDsStorage) ListAgentDIDs(ctx context.Context) ([]*types.AgentDIDInfo, error) {
	if s.fail {
		return nil, s.err
	}
	return s.StorageProvider.ListAgentDIDs(ctx)
}

func TestDIDService_SetDIDWebService_NilSafe(t *testing.T) {
	var nilSvc *DIDService
	require.NotPanics(t, func() {
		nilSvc.SetDIDWebService(&failingDIDWebEnsurer{})
	})
}

func TestDIDService_EnsureAgentDID_GuardAndErrorBranches(t *testing.T) {
	t.Run("nil service returns disabled error", func(t *testing.T) {
		var nilSvc *DIDService
		_, err := nilSvc.EnsureAgentDID(context.Background(), "node-1", nil, nil)
		require.ErrorContains(t, err, "DID system is disabled")
	})

	t.Run("disabled config returns disabled error", func(t *testing.T) {
		svc := NewDIDService(&config.DIDConfig{Enabled: false}, nil, nil)
		_, err := svc.EnsureAgentDID(context.Background(), "node-1", nil, nil)
		require.ErrorContains(t, err, "DID system is disabled")
	})

	t.Run("blank nodeID returns required error", func(t *testing.T) {
		svc, _, _, _, _ := setupDIDTestEnvironment(t)
		_, err := svc.EnsureAgentDID(context.Background(), "  \t ", nil, nil)
		require.ErrorContains(t, err, "agent node ID is required")
	})

	t.Run("nil context falls back to background and succeeds", func(t *testing.T) {
		svc, _, provider, ctx, _ := setupDIDTestEnvironment(t)
		node := &types.AgentNode{ID: "ensure-nil-ctx-node", BaseURL: "http://127.0.0.1:9160"}
		require.NoError(t, provider.RegisterAgent(ctx, node))

		//nolint:staticcheck // intentionally testing nil context fallback
		info, err := svc.EnsureAgentDID(nil, node.ID, nil, nil)
		require.NoError(t, err)
		require.NotNil(t, info)
		require.NotEmpty(t, info.DID)
	})

	t.Run("under-lock lookup error propagates non-not-found error", func(t *testing.T) {
		provider, ctx := setupTestStorage(t)
		wrapped := &failingAgentDIDLookupStorage{
			StorageProvider: provider,
			err:             errors.New("injected active agent lookup failure"),
		}
		registry := NewDIDRegistryWithStorage(wrapped)
		require.NoError(t, registry.Initialize())

		ksDir := filepath.Join(t.TempDir(), "keys")
		ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
		require.NoError(t, err)
		svc := NewDIDService(&config.DIDConfig{Enabled: true, Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"}}, ks, registry)
		require.NoError(t, svc.Initialize("lookup-err-srv"))

		_, err = svc.EnsureAgentDID(ctx, "node-lookup-err", nil, nil)
		require.Error(t, err)
		require.ErrorContains(t, err, "injected active agent lookup failure")
	})

	t.Run("under-lock read refuses identity quarantined after lock-free miss", func(t *testing.T) {
		provider, ctx := setupTestStorage(t)
		registry := NewDIDRegistryWithStorage(provider)
		require.NoError(t, registry.Initialize())

		ksDir := filepath.Join(t.TempDir(), "keys")
		ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
		require.NoError(t, err)
		svc := NewDIDService(&config.DIDConfig{Enabled: true, Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"}}, ks, registry)
		const serverID = "under-lock-quarantine-srv"
		require.NoError(t, svc.Initialize(serverID))

		const nodeID = "under-lock-quarantined-node"
		regResp, err := svc.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: nodeID})
		require.NoError(t, err)
		require.True(t, regResp.Success)

		stored, err := provider.GetActiveAgentDID(ctx, serverID, nodeID)
		require.NoError(t, err)
		require.NotNil(t, stored)

		// Remove from in-memory map and mark quarantined, then return nil on the
		// lock-free read and the quarantined record on the under-lock read.
		registry.mu.Lock()
		delete(registry.registries[serverID].AgentNodes, nodeID)
		registry.quarantined[stored.DID] = "quarantined between reads"
		twoPhase := &twoPhaseAgentDIDStorage{StorageProvider: provider, inject: stored}
		registry.storageProvider = twoPhase
		registry.mu.Unlock()

		_, err = svc.EnsureAgentDID(ctx, nodeID, nil, nil)
		require.Error(t, err)
		require.ErrorContains(t, err, "refusing to issue keys")
		require.Equal(t, 2, twoPhase.calls)
	})

	t.Run("unsuccessful allocation response returns formatted ensure error", func(t *testing.T) {
		provider, ctx := setupTestStorage(t)
		wrapped := &failingListAgentDIDsStorage{
			StorageProvider: provider,
			err:             errors.New("list agent dids unavailable"),
		}
		registry := NewDIDRegistryWithStorage(wrapped)
		require.NoError(t, registry.Initialize())

		ksDir := filepath.Join(t.TempDir(), "keys")
		ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
		require.NoError(t, err)
		svc := NewDIDService(&config.DIDConfig{Enabled: true, Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"}}, ks, registry)
		require.NoError(t, svc.Initialize("alloc-fail-srv"))

		wrapped.fail = true
		_, err = svc.EnsureAgentDID(ctx, "node-alloc-fail", nil, nil)
		require.Error(t, err)
		require.ErrorContains(t, err, "failed to ensure DID for node node-alloc-fail")
		require.ErrorContains(t, err, "list agent dids unavailable")
	})
}

func TestDIDService_BackfillExistingNodes_NilCtxAndValidationFailure(t *testing.T) {
	t.Run("nil context falls back to background and backfills stored node", func(t *testing.T) {
		svc, _, provider, ctx, _ := setupDIDTestEnvironment(t)
		node := &types.AgentNode{ID: "backfill-nil-ctx-node", BaseURL: "http://127.0.0.1:9161"}
		require.NoError(t, provider.RegisterAgent(ctx, node))

		//nolint:staticcheck // intentionally testing nil context fallback
		require.NoError(t, svc.BackfillExistingNodes(nil, provider))

		info, err := svc.GetExistingAgentDID(node.ID)
		require.NoError(t, err)
		require.NotEmpty(t, info.DID)
	})

	t.Run("uninitialized server registry logs once and returns validation error", func(t *testing.T) {
		provider, ctx := setupTestStorage(t)
		registry := NewDIDRegistryWithStorage(provider)
		require.NoError(t, registry.Initialize())

		ksDir := filepath.Join(t.TempDir(), "keys")
		ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
		require.NoError(t, err)
		svc := NewDIDService(&config.DIDConfig{Enabled: true, Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"}}, ks, registry)

		require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{ID: "backfill-uninit-node", BaseURL: "http://127.0.0.1:9162"}))

		var logBuf bytes.Buffer
		prevLogger := logger.Logger
		logger.Logger = zerolog.New(&logBuf)
		t.Cleanup(func() { logger.Logger = prevLogger })

		err = svc.BackfillExistingNodes(ctx, provider)
		require.Error(t, err)
		require.ErrorContains(t, err, "af server registry validation failed")
		require.Equal(t, 1, strings.Count(logBuf.String(), "DID backfill did not run"))
	})
}
