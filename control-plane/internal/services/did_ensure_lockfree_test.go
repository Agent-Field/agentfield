package services

import (
	"bytes"
	"context"
	"database/sql"
	"errors"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/rs/zerolog"
	"github.com/stretchr/testify/require"
)

// TestDIDService_EnsureAgentDID_RefusesQuarantinedIdentity stores an agent DID
// whose key can no longer be re-derived, restarts the service so startup
// quarantines it, and requires EnsureAgentDID to refuse it the same way
// RegisterAgent does instead of handing it out as a healthy identity.
func TestDIDService_EnsureAgentDID_RefusesQuarantinedIdentity(t *testing.T) {
	stateDir := t.TempDir()
	keyDir := filepath.Join(stateDir, "keys")
	provider := openReproStorage(t, stateDir)

	reg := NewDIDRegistryWithStorage(provider)
	require.NoError(t, reg.Initialize())
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: keyDir, Type: "local"})
	require.NoError(t, err)
	cfg := &config.DIDConfig{Enabled: true, Keystore: config.KeystoreConfig{Path: keyDir, Type: "local"}}
	svc := NewDIDService(cfg, ks, reg)
	require.NoError(t, svc.Initialize("quarantine-srv"))

	const nodeID = "quarantined-ensure-node"
	resp, err := svc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: nodeID,
		Reasoners:   []types.ReasonerDefinition{{ID: "r"}},
		Skills:      []types.SkillDefinition{{ID: "s"}},
	})
	require.NoError(t, err)
	require.True(t, resp.Success, resp.Error)
	originalDID := resp.IdentityPackage.AgentDID.DID
	require.NotEmpty(t, originalDID)

	// Replace the stored agent identity with a foreign key pair, as an
	// operator restoring a database from another deployment would. The agent
	// DID is the primary key, so its component rows follow it; startup can
	// then neither re-derive the DID at any path nor repair the public key.
	foreignDID, foreignJWK := foreignDIDKey(t)
	db, err := sql.Open("sqlite3", filepath.Join(stateDir, "agentfield.db"))
	require.NoError(t, err)
	_, err = db.Exec(`UPDATE agent_dids SET did = ?, public_key_jwk = ? WHERE did = ? AND agent_node_id = ?`,
		foreignDID, foreignJWK, originalDID, nodeID)
	require.NoError(t, err)
	_, err = db.Exec(`UPDATE component_dids SET agent_did = ? WHERE agent_did = ?`, foreignDID, originalDID)
	require.NoError(t, err)
	require.NoError(t, db.Close())

	// Restart: rebuild the registry and service from storage so startup quarantines the row.
	reg = NewDIDRegistryWithStorage(provider)
	require.NoError(t, reg.Initialize())
	svc = NewDIDService(cfg, ks, reg)
	require.NoError(t, svc.Initialize("quarantine-srv"))

	// The row is still readable under the foreign DID; it is the hand-out
	// that must be refused.
	info, err := svc.GetExistingAgentDID(nodeID)
	require.NoError(t, err)
	require.NotNil(t, info)
	require.Equal(t, foreignDID, info.DID)

	_, err = svc.EnsureAgentDID(context.Background(), nodeID, nil, nil)
	require.Error(t, err)
	require.Contains(t, err.Error(), "refusing to issue keys")

	// RegisterAgent must give the same refusal, so every path agrees.
	regResp, err := svc.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: nodeID})
	require.NoError(t, err)
	require.False(t, regResp.Success)
	require.Contains(t, regResp.Error, "refusing to issue keys")
}

// TestDIDService_EnsureAgentDID_ConcurrentOneDID runs EnsureAgentDID for one
// DID-less node from 8 goroutines and requires that all succeed with the same
// DID and that the registry holds exactly one identity for the node.
func TestDIDService_EnsureAgentDID_ConcurrentOneDID(t *testing.T) {
	service, registry, provider, ctx, serverID := setupDIDTestEnvironment(t)

	node := &types.AgentNode{
		ID:        "concurrent-ensure-node",
		Version:   "1.0.0",
		BaseURL:   "http://127.0.0.1:9102",
		Reasoners: []types.ReasonerDefinition{{ID: "plan"}},
		Skills:    []types.SkillDefinition{{ID: "search"}},
	}
	require.NoError(t, provider.RegisterAgent(ctx, node))

	const goroutines = 8
	results := make([]*types.AgentDIDInfo, goroutines)
	errs := make([]error, goroutines)
	var wg sync.WaitGroup
	for i := 0; i < goroutines; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i], errs[i] = service.EnsureAgentDID(ctx, node.ID, node.Reasoners, node.Skills)
		}(i)
	}
	wg.Wait()

	for i := 0; i < goroutines; i++ {
		require.NoError(t, errs[i], "goroutine %d", i)
		require.NotNil(t, results[i], "goroutine %d", i)
		require.NotEmpty(t, results[i].DID, "goroutine %d", i)
		require.Equal(t, results[0].DID, results[i].DID, "goroutine %d must see the same DID", i)
	}

	reg, err := registry.GetRegistry(serverID)
	require.NoError(t, err)
	require.Contains(t, reg.AgentNodes, node.ID)
	agent, ok := reg.AgentNodes[node.ID]
	require.True(t, ok)
	require.Equal(t, results[0].DID, agent.DID)

	// Exactly one stored identity belongs to the node: nothing was issued twice.
	rows, err := provider.ListAgentDIDs(ctx)
	require.NoError(t, err)
	owned := 0
	for _, row := range rows {
		if row.AgentNodeID == node.ID || row.DID == results[0].DID {
			owned++
		}
	}
	require.Equal(t, 1, owned, "exactly one stored identity for %s", node.ID)

	stored, err := service.GetExistingAgentDID(node.ID)
	require.NoError(t, err)
	require.Equal(t, results[0].DID, stored.DID)
}

// TestDIDService_BackfillExistingNodes_SkipsNodeWithDIDWhenNoWebService
// requires backfill not to call EnsureAgentDID for a node that already has a
// DID when no did:web service is attached. A quarantined node makes the
// distinction observable: EnsureAgentDID refuses it, so a backfill that still
// called it would fail, while the skip lets backfill succeed.
func TestDIDService_BackfillExistingNodes_SkipsNodeWithDIDWhenNoWebService(t *testing.T) {
	stateDir := t.TempDir()
	keyDir := filepath.Join(stateDir, "keys")
	provider := openReproStorage(t, stateDir)

	reg := NewDIDRegistryWithStorage(provider)
	require.NoError(t, reg.Initialize())
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: keyDir, Type: "local"})
	require.NoError(t, err)
	cfg := &config.DIDConfig{Enabled: true, Keystore: config.KeystoreConfig{Path: keyDir, Type: "local"}}
	svc := NewDIDService(cfg, ks, reg)
	require.NoError(t, svc.Initialize("skip-srv"))

	const nodeID = "backfill-skip-node"
	resp, err := svc.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: nodeID})
	require.NoError(t, err)
	require.True(t, resp.Success, resp.Error)
	originalDID := resp.IdentityPackage.AgentDID.DID

	foreignDID, foreignJWK := foreignDIDKey(t)
	db, err := sql.Open("sqlite3", filepath.Join(stateDir, "agentfield.db"))
	require.NoError(t, err)
	_, err = db.Exec(`UPDATE agent_dids SET did = ?, public_key_jwk = ? WHERE did = ? AND agent_node_id = ?`,
		foreignDID, foreignJWK, originalDID, nodeID)
	require.NoError(t, err)
	require.NoError(t, db.Close())

	// The stored agent node that backfill iterates over.
	require.NoError(t, provider.RegisterAgent(context.Background(), &types.AgentNode{ID: nodeID, BaseURL: "http://127.0.0.1:9298"}))

	reg = NewDIDRegistryWithStorage(provider)
	require.NoError(t, reg.Initialize())
	svc = NewDIDService(cfg, ks, reg)
	require.NoError(t, svc.Initialize("skip-srv"))

	// Quarantine is in effect: EnsureAgentDID refuses the identity...
	_, err = svc.EnsureAgentDID(context.Background(), nodeID, nil, nil)
	require.Error(t, err)
	require.Contains(t, err.Error(), "refusing to issue keys")

	// ...so backfill with no did:web service must have skipped the node
	// rather than call EnsureAgentDID for it.
	require.NoError(t, svc.BackfillExistingNodes(context.Background(), provider))
}

// TestDIDService_EnsureAgentDID_ExistingIdentityDoesNotTakeLock holds the
// service mutex, as an allocation in progress would, and requires a call for
// an identity that already exists to complete anyway: the lock-free read must
// serve it without queuing behind the lock.
func TestDIDService_EnsureAgentDID_ExistingIdentityDoesNotTakeLock(t *testing.T) {
	service, _, provider, ctx, _ := setupDIDTestEnvironment(t)

	const nodeID = "lockfree-existing-node"
	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{ID: nodeID, BaseURL: "http://127.0.0.1:9103"}))
	issued, err := service.EnsureAgentDID(ctx, nodeID, nil, nil)
	require.NoError(t, err)
	require.NotEmpty(t, issued.DID)

	service.mu.Lock()
	defer service.mu.Unlock()

	done := make(chan struct{})
	var got *types.AgentDIDInfo
	var ensureErr error
	go func() {
		defer close(done)
		got, ensureErr = service.EnsureAgentDID(ctx, nodeID, nil, nil)
	}()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("EnsureAgentDID for an existing identity blocked on the service mutex")
	}
	require.NoError(t, ensureErr)
	require.NotNil(t, got)
	require.Equal(t, issued.DID, got.DID)
}

// failingListAgentsStorage fails ListAgents, as a database that is not ready
// at startup would.
type failingListAgentsStorage struct {
	storage.StorageProvider
}

func (s *failingListAgentsStorage) ListAgents(ctx context.Context, filters types.AgentFilters) ([]*types.AgentNode, error) {
	return nil, errors.New("database is locked")
}

// TestDIDService_BackfillExistingNodes_LogsEarlyFailureOnce requires a
// backfill that fails before any node is processed to log that failure
// exactly once, since the server discards the returned error rather than
// logging it again.
func TestDIDService_BackfillExistingNodes_LogsEarlyFailureOnce(t *testing.T) {
	provider, ctx := setupTestStorage(t)
	registry := NewDIDRegistryWithStorage(provider)
	require.NoError(t, registry.Initialize())

	ksDir := filepath.Join(t.TempDir(), "keys")
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
	require.NoError(t, err)
	service := NewDIDService(&config.DIDConfig{Enabled: true, Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"}}, ks, registry)
	require.NoError(t, service.Initialize("backfill-early-fail-srv"))

	var logBuf bytes.Buffer
	prevLogger := logger.Logger
	logger.Logger = zerolog.New(&logBuf)
	t.Cleanup(func() { logger.Logger = prevLogger })

	err = service.BackfillExistingNodes(ctx, &failingListAgentsStorage{StorageProvider: provider})
	require.Error(t, err)
	require.Contains(t, err.Error(), "failed to list agents")

	logged := logBuf.String()
	require.Equal(t, 1, strings.Count(logged, "DID backfill did not run"), "the early failure is logged exactly once:\n%s", logged)
	require.Contains(t, logged, "database is locked")
	require.Contains(t, logged, `"level":"warn"`)
}

// TestDIDService_BackfillExistingNodes_PerNodeFailureLoggedOnce requires a
// node that already has a quarantined identity and a did:web service attached
// (so backfill does not skip it) to produce its own warn line exactly once
// plus the summary line with the error count, and nothing more.
func TestDIDService_BackfillExistingNodes_PerNodeFailureLoggedOnce(t *testing.T) {
	stateDir := t.TempDir()
	keyDir := filepath.Join(stateDir, "keys")
	provider := openReproStorage(t, stateDir)

	reg := NewDIDRegistryWithStorage(provider)
	require.NoError(t, reg.Initialize())
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: keyDir, Type: "local"})
	require.NoError(t, err)
	cfg := &config.DIDConfig{Enabled: true, Keystore: config.KeystoreConfig{Path: keyDir, Type: "local"}}
	svc := NewDIDService(cfg, ks, reg)
	require.NoError(t, svc.Initialize("warn-once-srv"))

	const nodeID = "backfill-quarantined-node"
	resp, err := svc.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: nodeID})
	require.NoError(t, err)
	require.True(t, resp.Success, resp.Error)
	originalDID := resp.IdentityPackage.AgentDID.DID

	foreignDID, foreignJWK := foreignDIDKey(t)
	db, err := sql.Open("sqlite3", filepath.Join(stateDir, "agentfield.db"))
	require.NoError(t, err)
	_, err = db.Exec(`UPDATE agent_dids SET did = ?, public_key_jwk = ? WHERE did = ? AND agent_node_id = ?`,
		foreignDID, foreignJWK, originalDID, nodeID)
	require.NoError(t, err)
	require.NoError(t, db.Close())
	require.NoError(t, provider.RegisterAgent(context.Background(), &types.AgentNode{ID: nodeID, BaseURL: "http://127.0.0.1:9205"}))

	// Restart so startup quarantines the stored identity.
	reg = NewDIDRegistryWithStorage(provider)
	require.NoError(t, reg.Initialize())
	svc = NewDIDService(cfg, ks, reg)
	require.NoError(t, svc.Initialize("warn-once-srv"))

	var logBuf bytes.Buffer
	prevLogger := logger.Logger
	logger.Logger = zerolog.New(&logBuf)
	t.Cleanup(func() { logger.Logger = prevLogger })

	// With a did:web service attached the node is not skipped, so
	// EnsureAgentDID runs and refuses the quarantined identity.
	svc.SetDIDWebService(&failingDIDWebEnsurer{})

	err = svc.BackfillExistingNodes(context.Background(), provider)
	require.Error(t, err)
	require.Contains(t, err.Error(), "1 error(s)")

	logged := logBuf.String()
	require.Equal(t, 1, strings.Count(logged, "Failed to backfill DID for existing node"), "each failed node is logged exactly once:\n%s", logged)
	require.Equal(t, 1, strings.Count(logged, "DID backfill completed with errors"), "the summary is logged exactly once:\n%s", logged)
	require.Contains(t, logged, `"errors":1`)
	require.Equal(t, 0, strings.Count(logged, "DID backfill did not run"), "no early-failure line for a per-node failure:\n%s", logged)
}
