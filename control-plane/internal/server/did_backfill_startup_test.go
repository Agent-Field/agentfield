package server

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestNewAgentFieldServer_StartupBackfillCreatesDIDWebAndHomeKeystore(t *testing.T) {
	tempDir := t.TempDir()
	t.Setenv("AGENTFIELD_HOME", tempDir)
	t.Setenv("AGENTFIELD_TELEMETRY_ENABLED", "false")

	dbPath := filepath.Join(tempDir, "data", "agentfield.db")
	kvPath := filepath.Join(tempDir, "data", "agentfield.bolt")
	require.NoError(t, os.MkdirAll(filepath.Dir(dbPath), 0o755))

	// Pre-populate a stored node before the control plane starts with DID enabled.
	seedStorage := storage.NewLocalStorage(storage.LocalStorageConfig{})
	err := seedStorage.Initialize(context.Background(), storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: dbPath,
			KVStorePath:  kvPath,
		},
	})
	if err != nil && strings.Contains(strings.ToLower(err.Error()), "fts5") {
		t.Skip("sqlite3 compiled without FTS5")
	}
	require.NoError(t, err)

	preNode := &types.AgentNode{
		ID:        "preexisting-node",
		Version:   "1.0.0",
		BaseURL:   "http://127.0.0.1:9900",
		Reasoners: []types.ReasonerDefinition{{ID: "summarize"}},
		Skills:    []types.SkillDefinition{{ID: "fetch"}},
	}
	require.NoError(t, seedStorage.RegisterAgent(context.Background(), preNode))
	require.NoError(t, seedStorage.Close(context.Background()))

	cfg := &config.Config{
		AgentField: config.AgentFieldConfig{Port: 0},
		Storage: storage.StorageConfig{
			Mode: "local",
			Local: storage.LocalStorageConfig{
				DatabasePath: dbPath,
				KVStorePath:  kvPath,
			},
		},
		UI: config.UIConfig{Enabled: false},
	}
	config.ApplyDefaults(cfg)

	srv, err := NewAgentFieldServer(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = srv.Stop() })

	require.NotNil(t, srv.didService, "DID service must be initialized by default")
	require.NotNil(t, srv.didWebService, "DID:web service must be initialized by default")

	// Keystore directory must be created under AGENTFIELD_HOME/data/keys (no passphrase prompt).
	expectedKeysDir := filepath.Join(tempDir, "data", "keys")
	info, statErr := os.Stat(expectedKeysDir)
	require.NoError(t, statErr, "keystore directory should exist under AGENTFIELD_HOME")
	require.True(t, info.IsDir())

	// Pre-existing node must have both a did:key and a did:web document after startup backfill.
	agentDID, err := srv.didService.GetExistingAgentDID(preNode.ID)
	require.NoError(t, err)
	require.NotEmpty(t, agentDID.DID)

	didWebRecord, err := srv.storage.GetDIDDocumentByAgentID(context.Background(), preNode.ID)
	require.NoError(t, err, "startup backfill must create a did:web document for pre-existing nodes")
	require.NotNil(t, didWebRecord)
	require.Equal(t, preNode.ID, didWebRecord.AgentID)
	require.NotEmpty(t, didWebRecord.DID)
}
