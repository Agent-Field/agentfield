package services

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"

	"github.com/stretchr/testify/require"
)

// TestLegacyDuplicateReceiptLookupReturnsIndexedRow covers .review/LOWS.md L4:
// the existing-receipt lookup behind GenerateExecutionVC's existing-receipt
// fast path and IssueExecutionReceipt must return the row that holds the
// unique index slot (legacy_duplicate = FALSE), never a legacy_duplicate = TRUE
// row, even when the legacy duplicate is the newer row.
func TestLegacyDuplicateReceiptLookupReturnsIndexedRow(t *testing.T) {
	stateDir := t.TempDir()
	dbPath := filepath.Join(stateDir, "agentfield.db")
	provider := openLegacyDuplicateLookupStorage(t, stateDir)
	t.Cleanup(func() { _ = provider.Close(context.Background()) })

	ctx := context.Background()
	didService := openLegacyDuplicateLookupDIDService(t, provider, stateDir)
	vcService := NewVCService(didService.config, didService, provider)

	nodeID := "legacy-dup-node"
	register(t, didService, nodeID, []string{"reason"}, nil)

	execID := "exec-legacy-dup-1"
	completedAt := time.Now().UTC()
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   execID,
		AgentNodeID:   nodeID,
		ReasonerID:    "reason",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  []byte(`{"a":1}`),
		ResultPayload: []byte(`{"b":2}`),
		CompletedAt:   &completedAt,
	}))

	// Normal receipt: issued by the control plane, holds the unique index slot.
	normal, err := vcService.IssueExecutionReceipt(ctx, execID)
	require.NoError(t, err)
	require.NotNil(t, normal)
	require.NotEmpty(t, normal.VCID)

	// A later legacy duplicate for the same execution. The partial unique index
	// (execution_id, kind) WHERE legacy_duplicate = FALSE lets it exist, and
	// its later created_at makes it the first row under ORDER BY created_at DESC.
	insertLegacyDuplicateReceiptRow(t, dbPath, normal, completedAt.Add(time.Hour))

	// Direct lookup.
	got, err := vcService.vcStorage.GetExecutionReceiptByExecutionID(execID)
	require.NoError(t, err)
	require.NotNil(t, got, "expected the normal receipt to be found")
	require.Equal(t, normal.VCID, got.VCID, "lookup must return the indexed row, not the legacy duplicate")

	// IssueExecutionReceipt must reuse the indexed row rather than re-issue.
	again, err := vcService.IssueExecutionReceipt(ctx, execID)
	require.NoError(t, err)
	require.NotNil(t, again)
	require.Equal(t, normal.VCID, again.VCID, "IssueExecutionReceipt must return the indexed row, not the legacy duplicate")

	// GenerateExecutionVC's existing-receipt fast path must surface the same row.
	regenerated, err := vcService.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  execID,
		WorkflowID:   normal.WorkflowID,
		SessionID:    normal.SessionID,
		AgentNodeDID: nodeID,
	}, []byte(`{"a":1}`), []byte(`{"b":2}`), types.ExecutionStatusSucceeded, nil, 45)
	require.NoError(t, err)
	require.NotNil(t, regenerated)
	require.Equal(t, normal.VCID, regenerated.VCID, "GenerateExecutionVC fast path must return the indexed row, not the legacy duplicate")

	// The duplicate is still listed by the unfiltered list: only the receipt
	// lookup skips it.
	vcs, err := vcService.QueryExecutionVCs(&types.VCFilters{ExecutionID: &execID})
	require.NoError(t, err)
	require.Len(t, vcs, 2, "ListExecutionVCs must still list every row")
}

func openLegacyDuplicateLookupStorage(t *testing.T, dir string) storage.StorageProvider {
	t.Helper()
	cfg := storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(dir, "agentfield.db"),
			KVStorePath:  filepath.Join(dir, "agentfield.bolt"),
		},
	}
	provider := storage.NewLocalStorage(storage.LocalStorageConfig{})
	if err := provider.Initialize(context.Background(), cfg); err != nil {
		t.Fatalf("initialize storage: %v", err)
	}
	return provider
}

func openLegacyDuplicateLookupDIDService(t *testing.T, provider storage.StorageProvider, stateDir string) *DIDService {
	t.Helper()
	registry := NewDIDRegistryWithStorage(provider)
	if err := registry.Initialize(); err != nil {
		t.Fatalf("initialize registry: %v", err)
	}
	keyDir := filepath.Join(stateDir, "keys")
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: keyDir, Type: "local"})
	if err != nil {
		t.Fatalf("initialize keystore: %v", err)
	}
	cfg := &config.DIDConfig{
		Enabled:  true,
		Keystore: config.KeystoreConfig{Path: keyDir, Type: "local"},
		VCRequirements: config.VCRequirements{
			RequireVCForExecution: true,
			PersistExecutionVC:    true,
			HashSensitiveData:     true,
		},
	}
	service := NewDIDService(cfg, ks, registry)
	if err := service.Initialize("legacy-dup-server"); err != nil {
		t.Fatalf("initialize DID service: %v", err)
	}
	return service
}

// insertLegacyDuplicateReceiptRow writes a second kind=execution row for the
// same execution directly into SQLite with legacy_duplicate = TRUE, mimicking
// a pre-index duplicate that the migration marked instead of deleting.
func insertLegacyDuplicateReceiptRow(t *testing.T, dbPath string, normal *types.ExecutionVC, createdAt time.Time) {
	t.Helper()
	db, err := sql.Open("sqlite3", dbPath)
	require.NoError(t, err)
	defer db.Close()

	legacyVCID := normal.VCID + "-legacy-dup"
	_, err = db.ExecContext(context.Background(), `
		INSERT INTO execution_vcs (
			vc_id, execution_id, workflow_id, session_id, issuer_did, target_did, caller_did,
			input_hash, output_hash, status, created_at, vc_document, signature, storage_uri,
			document_size_bytes, kind, legacy_duplicate
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'execution', TRUE)`,
		legacyVCID, normal.ExecutionID, normal.WorkflowID, normal.SessionID, normal.IssuerDID, normal.TargetDID, normal.CallerDID,
		normal.InputHash, normal.OutputHash, normal.Status, createdAt,
		string(normal.VCDocument), normal.Signature, normal.StorageURI, normal.DocumentSize)
	require.NoError(t, err)
}
