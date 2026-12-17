package storage

import (
	"context"
	"database/sql"
	"encoding/json"
	"path/filepath"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestLocalStorage_StoreWorkflowVCRecordAndGetFullWorkflowVC(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	ls := NewLocalStorage(LocalStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, StorageConfig{
		Mode: "local",
		Local: LocalStorageConfig{
			DatabasePath: filepath.Join(tmpDir, "wf-vc.db"),
			KVStorePath:  filepath.Join(tmpDir, "wf-vc.bolt"),
		},
	}))
	defer func() { _ = ls.Close(ctx) }()

	now := time.Now().UTC().Truncate(time.Second)

	// Cancelled context and nil record fail cleanly.
	cancelledCtx, cancel := context.WithCancel(ctx)
	cancel()
	require.Error(t, ls.StoreWorkflowVCRecord(cancelledCtx, &types.WorkflowVC{WorkflowVCID: "wvc-cancel"}))
	require.Error(t, ls.StoreWorkflowVCRecord(ctx, nil))

	// Missing workflow VC fails cleanly.
	_, _, err := ls.GetFullWorkflowVC("wvc-does-not-exist")
	require.Error(t, err)
	require.Contains(t, err.Error(), "not found")

	// Legacy metadata-only StoreWorkflowVC row has no document/signature and fails closed on GetFullWorkflowVC.
	require.NoError(t, ls.StoreWorkflowVC(ctx, "wvc-legacy-meta", "wf-legacy-meta", "sess-1", []string{"vc-1"}, "succeeded", &now, &now, 1, 1, "", 0))
	_, _, err = ls.GetFullWorkflowVC("wvc-legacy-meta")
	require.Error(t, err)
	require.Contains(t, err.Error(), "no stored document or signature")

	// Full record roundtrip with nil ComponentVCs and auto-computed DocumentSize.
	rawDoc := json.RawMessage(`{"id":"urn:agentfield:workflow-vc:wvc-full-1","issuer":"did:key:zAlpha","proof":{"proofValue":"sig-full-1"}}`)
	rec := &types.WorkflowVC{
		WorkflowVCID:   "wvc-full-1",
		WorkflowID:     "wf-full-1",
		SessionID:      "sess-full-1",
		ComponentVCs:   nil,
		Status:         "running",
		StartTime:      now,
		TotalSteps:     0,
		CompletedSteps: 0,
		IssuerDID:      "did:key:zAlpha",
		VCDocument:     rawDoc,
		Signature:      "sig-full-1",
	}
	require.NoError(t, ls.StoreWorkflowVCRecord(ctx, rec))

	gotDoc, gotSig, err := ls.GetFullWorkflowVC("wvc-full-1")
	require.NoError(t, err)
	require.Equal(t, string(rawDoc), string(gotDoc))
	require.Equal(t, "sig-full-1", gotSig)

	info, err := ls.GetWorkflowVC(ctx, "wvc-full-1")
	require.NoError(t, err)
	require.Equal(t, int64(len(rawDoc)), info.DocumentSize)
	require.Empty(t, info.ComponentVCIDs)

	// Upsert updates components, status, document, and signature.
	endTime := now.Add(time.Minute)
	updatedDoc := json.RawMessage(`{"id":"urn:agentfield:workflow-vc:wvc-full-1","issuer":"did:key:zAlpha","credentialSubject":{"workflowId":"wf-full-1","componentVcIds":["vc-a","vc-b"]},"proof":{"proofValue":"sig-full-2"}}`)
	rec.ComponentVCs = []string{"vc-a", "vc-b"}
	rec.Status = "succeeded"
	rec.EndTime = &endTime
	rec.TotalSteps = 2
	rec.CompletedSteps = 2
	rec.VCDocument = updatedDoc
	rec.Signature = "sig-full-2"
	rec.DocumentSize = int64(len(updatedDoc))
	require.NoError(t, ls.StoreWorkflowVCRecord(ctx, rec))

	gotDoc, gotSig, err = ls.GetFullWorkflowVC("wvc-full-1")
	require.NoError(t, err)
	require.Equal(t, string(updatedDoc), string(gotDoc))
	require.Equal(t, "sig-full-2", gotSig)

	info, err = ls.GetWorkflowVC(ctx, "wvc-full-1")
	require.NoError(t, err)
	require.Equal(t, []string{"vc-a", "vc-b"}, info.ComponentVCIDs)
	require.Equal(t, "succeeded", info.Status)
	require.Equal(t, 2, info.TotalSteps)
	require.Equal(t, 2, info.CompletedSteps)
}

func TestLocalStorage_MigratesPreExistingWorkflowVCsTable(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	dbPath := filepath.Join(tmpDir, "upgrade.db")
	kvPath := filepath.Join(tmpDir, "upgrade.bolt")

	// Simulate an existing database created before migrations 016-018 (exact pre-R5 workflow_vcs schema
	// without issuer_did/vc_document/signature columns).
	rawDB, err := sql.Open("sqlite3", dbPath)
	require.NoError(t, err)
	_, err = rawDB.Exec(`CREATE TABLE workflow_vcs (
  workflow_vc_id TEXT PRIMARY KEY,
  workflow_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  component_vc_ids TEXT DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('unknown', 'pending', 'in_progress', 'running', 'waiting', 'paused', 'succeeded', 'failed', 'cancelled', 'timeout')),
  start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  end_time TIMESTAMP,
  total_steps INTEGER DEFAULT 0,
  completed_steps INTEGER DEFAULT 0,
  storage_uri TEXT DEFAULT '',
  document_size_bytes INTEGER DEFAULT 0,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);`)
	require.NoError(t, err)
	_, err = rawDB.Exec(`
		INSERT INTO workflow_vcs (workflow_vc_id, workflow_id, session_id, component_vc_ids, status, total_steps, completed_steps)
		VALUES ('wvc-pre-upgrade', 'wf-pre-upgrade', 'sess-pre', '["vc-old"]', 'succeeded', 1, 1);
	`)
	require.NoError(t, err)
	require.NoError(t, rawDB.Close())

	// Opening LocalStorage upgrades workflow_vcs cleanly without losing pre-existing rows.
	ls := NewLocalStorage(LocalStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, StorageConfig{
		Mode: "local",
		Local: LocalStorageConfig{
			DatabasePath: dbPath,
			KVStorePath:  kvPath,
		},
	}))
	defer func() { _ = ls.Close(ctx) }()

	// Pre-upgrade row remains readable and fails closed on GetFullWorkflowVC (no document).
	preInfo, err := ls.GetWorkflowVC(ctx, "wvc-pre-upgrade")
	require.NoError(t, err)
	require.Equal(t, []string{"vc-old"}, preInfo.ComponentVCIDs)
	_, _, err = ls.GetFullWorkflowVC("wvc-pre-upgrade")
	require.Error(t, err)

	// New full workflow VC records persist and roundtrip after upgrade.
	now := time.Now().UTC().Truncate(time.Second)
	doc := json.RawMessage(`{"id":"urn:agentfield:workflow-vc:wvc-post","issuer":"did:key:zPost"}`)
	require.NoError(t, ls.StoreWorkflowVCRecord(ctx, &types.WorkflowVC{
		WorkflowVCID:   "wvc-post",
		WorkflowID:     "wf-post",
		SessionID:      "sess-post",
		ComponentVCs:   []string{"vc-post-1"},
		Status:         "succeeded",
		StartTime:      now,
		TotalSteps:     1,
		CompletedSteps: 1,
		IssuerDID:      "did:key:zPost",
		VCDocument:     doc,
		Signature:      "sig-post",
	}))
	gotDoc, gotSig, err := ls.GetFullWorkflowVC("wvc-post")
	require.NoError(t, err)
	require.Equal(t, string(doc), string(gotDoc))
	require.Equal(t, "sig-post", gotSig)
}

// A repeat POST of a workflow VC mints a new workflow_vc_id for the same
// (workflow_id, session_id); the store must leave one row, the newest one,
// instead of tripping idx_workflow_vcs_workflow_session.
func TestLocalStorage_StoreWorkflowVCRecord_SameWorkflowSessionReplacesRow(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	ls := NewLocalStorage(LocalStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, StorageConfig{
		Mode: "local",
		Local: LocalStorageConfig{
			DatabasePath: filepath.Join(tmpDir, "wf-vc-replace.db"),
			KVStorePath:  filepath.Join(tmpDir, "wf-vc-replace.bolt"),
		},
	}))
	defer func() { _ = ls.Close(ctx) }()

	now := time.Now().UTC().Truncate(time.Second)
	store := func(id, signature string) {
		t.Helper()
		require.NoError(t, ls.StoreWorkflowVCRecord(ctx, &types.WorkflowVC{
			WorkflowVCID:   id,
			WorkflowID:     "wf-replace",
			SessionID:      "sess-replace",
			ComponentVCs:   []string{"vc-1"},
			Status:         "succeeded",
			StartTime:      now,
			TotalSteps:     1,
			CompletedSteps: 1,
			IssuerDID:      "did:key:zAlpha",
			VCDocument:     json.RawMessage(`{"id":"urn:agentfield:workflow-vc:` + id + `","issuer":"did:key:zAlpha"}`),
			Signature:      signature,
		}))
	}

	store("wvc-replace-1", "sig-replace-1")
	store("wvc-replace-2", "sig-replace-2")

	// Exactly one row remains and it is the second one.
	var count int
	require.NoError(t, ls.db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM workflow_vcs WHERE workflow_id = ? AND session_id = ?`,
		"wf-replace", "sess-replace").Scan(&count))
	require.Equal(t, 1, count)

	infos, err := ls.ListWorkflowVCs(ctx, "wf-replace")
	require.NoError(t, err)
	require.Len(t, infos, 1)
	require.Equal(t, "wvc-replace-2", infos[0].WorkflowVCID)
	require.Equal(t, []string{"vc-1"}, infos[0].ComponentVCIDs)

	_, gotSig, err := ls.GetFullWorkflowVC("wvc-replace-2")
	require.NoError(t, err)
	require.Equal(t, "sig-replace-2", gotSig)
	_, _, err = ls.GetFullWorkflowVC("wvc-replace-1")
	require.Error(t, err)
	require.Contains(t, err.Error(), "not found")
}

// A different session for the same workflow is a distinct workflow VC and keeps its own row.
func TestLocalStorage_StoreWorkflowVCRecord_DifferentSessionKeepsBothRows(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()
	ls := NewLocalStorage(LocalStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, StorageConfig{
		Mode: "local",
		Local: LocalStorageConfig{
			DatabasePath: filepath.Join(tmpDir, "wf-vc-sessions.db"),
			KVStorePath:  filepath.Join(tmpDir, "wf-vc-sessions.bolt"),
		},
	}))
	defer func() { _ = ls.Close(ctx) }()

	now := time.Now().UTC().Truncate(time.Second)
	store := func(id, sessionID string) {
		t.Helper()
		require.NoError(t, ls.StoreWorkflowVCRecord(ctx, &types.WorkflowVC{
			WorkflowVCID:   id,
			WorkflowID:     "wf-sessions",
			SessionID:      sessionID,
			ComponentVCs:   []string{"vc-1"},
			Status:         "succeeded",
			StartTime:      now,
			TotalSteps:     1,
			CompletedSteps: 1,
			IssuerDID:      "did:key:zAlpha",
			VCDocument:     json.RawMessage(`{"id":"urn:agentfield:workflow-vc:` + id + `","issuer":"did:key:zAlpha"}`),
			Signature:      "sig-" + id,
		}))
	}

	store("wvc-sessions-a", "sess-a")
	store("wvc-sessions-b", "sess-b")

	var count int
	require.NoError(t, ls.db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM workflow_vcs WHERE workflow_id = ?`, "wf-sessions").Scan(&count))
	require.Equal(t, 2, count)

	for _, id := range []string{"wvc-sessions-a", "wvc-sessions-b"} {
		_, gotSig, err := ls.GetFullWorkflowVC(id)
		require.NoError(t, err)
		require.Equal(t, "sig-"+id, gotSig)
	}
}
