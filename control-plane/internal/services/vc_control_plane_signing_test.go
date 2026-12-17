package services

import (
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"math/big"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestVCService_QuarantinedAgentIdentity_StillIssuesControlPlaneReceipt(t *testing.T) {
	provider, ctx := setupTestStorage(t)
	registry := NewDIDRegistryWithStorage(provider)
	require.NoError(t, registry.Initialize())

	ksDir := filepath.Join(t.TempDir(), "keys")
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
	require.NoError(t, err)

	didCfg := &config.DIDConfig{
		Enabled:  true,
		Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"},
		VCRequirements: config.VCRequirements{
			RequireVCForExecution: true,
			PersistExecutionVC:    true,
			HashSensitiveData:     true,
		},
	}
	didService := NewDIDService(didCfg, ks, registry)
	const serverID = "quarantine-receipt-srv"
	require.NoError(t, didService.Initialize(serverID))

	vcService := NewVCService(didCfg, didService, provider)
	require.NoError(t, vcService.Initialize())

	const nodeID = "quarantined-agent-node"
	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{
		ID:        nodeID,
		BaseURL:   "http://127.0.0.1:9501",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))
	regResp, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: nodeID,
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	require.True(t, regResp.Success)

	// Quarantine the agent's DID so EnsureAgentDID fails.
	registry.mu.Lock()
	registry.quarantined[regResp.IdentityPackage.AgentDID.DID] = "quarantined identity for test"
	registry.mu.Unlock()

	_, ensureErr := didService.EnsureAgentDID(ctx, nodeID, nil, nil)
	require.Error(t, ensureErr, "precondition: EnsureAgentDID must fail for quarantined node")

	cpDID, err := didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	now := time.Now().UTC()
	for _, tc := range []struct {
		name      string
		execID    string
		runID     string
		issueFunc func(execID, runID string) (*types.ExecutionVC, error)
	}{
		{
			name:   "IssueExecutionReceipt",
			execID: "exec-quarantined-issue",
			runID:  "wf-quarantined-issue",
			issueFunc: func(execID, _ string) (*types.ExecutionVC, error) {
				return vcService.IssueExecutionReceipt(ctx, execID)
			},
		},
		{
			name:   "GenerateExecutionVC",
			execID: "exec-quarantined-generate",
			runID:  "wf-quarantined-generate",
			issueFunc: func(execID, runID string) (*types.ExecutionVC, error) {
				return vcService.GenerateExecutionVC(&types.ExecutionContext{
					ExecutionID: execID,
					WorkflowID:  runID,
					SessionID:   "sess-q",
					Timestamp:   now,
				}, []byte(`{"q":1}`), []byte(`{"a":2}`), "succeeded", nil, 15)
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
				ExecutionID:   tc.execID,
				RunID:         tc.runID,
				AgentNodeID:   nodeID,
				ReasonerID:    "work",
				NodeID:        nodeID,
				Status:        types.ExecutionStatusSucceeded,
				InputPayload:  json.RawMessage(`{"q":1}`),
				ResultPayload: json.RawMessage(`{"a":2}`),
				StartedAt:     now,
				CompletedAt:   &now,
				CreatedAt:     now,
				UpdatedAt:     now,
			}))

			vc, err := tc.issueFunc(tc.execID, tc.runID)
			require.NoError(t, err)
			require.NotNil(t, vc, "control plane must still issue a receipt when agent identity is quarantined")
			require.Equal(t, cpDID, vc.IssuerDID)
			require.Empty(t, vc.TargetDID, "target_did must stay empty when agent DID cannot be ensured")

			var vcDoc types.VCDocument
			require.NoError(t, json.Unmarshal(vc.VCDocument, &vcDoc))
			require.Equal(t, cpDID, vcDoc.Issuer)
			require.Equal(t, cpDID+"#key-1", vcDoc.Proof.VerificationMethod)
			require.Empty(t, vcDoc.CredentialSubject.Target.DID)
			require.Empty(t, vcDoc.CredentialSubject.Target.AgentNodeDID)
			require.Equal(t, "work", vcDoc.CredentialSubject.Target.FunctionName)
			require.Equal(t, "control_plane", vcDoc.CredentialSubject.Audit.Metadata["issuer_type"])
			require.Equal(t, nodeID, vcDoc.CredentialSubject.Audit.Metadata["agent_node_id"])

			verifyResp, err := vcService.VerifyVC(vc.VCDocument)
			require.NoError(t, err)
			require.True(t, verifyResp.Valid, "quarantined-agent receipt must verify: %+v", verifyResp)

			chain, err := vcService.GetWorkflowVCChain(tc.runID)
			require.NoError(t, err)
			require.True(t, chain.Verifiable)
			require.Empty(t, chain.UnresolvedDIDs)
			require.Equal(t, cpDID, chain.WorkflowVC.IssuerDID)
		})
	}
}

func TestVCService_ControlPlaneSignsExecutionReceipt_SubjectNamesTarget(t *testing.T) {
	vcService, didService, provider, ctx := setupVCTestEnvironment(t)

	cpDID, err := didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	alphaReg, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "alpha-subj",
		Reasoners:   []types.ReasonerDefinition{{ID: "call"}},
	})
	require.NoError(t, err)
	require.True(t, alphaReg.Success)

	betaReg, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "beta-subj",
		Reasoners:   []types.ReasonerDefinition{{ID: "quote"}},
	})
	require.NoError(t, err)
	require.True(t, betaReg.Success)

	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{
		ID:        "beta-subj",
		BaseURL:   "http://127.0.0.1:9502",
		Reasoners: []types.ReasonerDefinition{{ID: "quote"}},
	}))

	now := time.Now().UTC()
	execID := "exec-cp-subj-1"
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   execID,
		RunID:         "wf-cp-subj-1",
		AgentNodeID:   "beta-subj",
		ReasonerID:    "quote",
		NodeID:        "beta-subj",
		CallerDID:     alphaReg.IdentityPackage.AgentDID.DID,
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"symbol":"AF"}`),
		ResultPayload: json.RawMessage(`{"price":42}`),
		StartedAt:     now,
		CompletedAt:   &now,
		CreatedAt:     now,
		UpdatedAt:     now,
	}))

	subCh := events.GlobalCredentialEventBus.Subscribe("test-cp-subj")
	defer events.GlobalCredentialEventBus.Unsubscribe("test-cp-subj")

	vc, err := vcService.IssueExecutionReceipt(ctx, execID)
	require.NoError(t, err)
	require.NotNil(t, vc)

	betaQuoteDID := betaReg.IdentityPackage.ReasonerDIDs["quote"].DID
	betaAgentDID := betaReg.IdentityPackage.AgentDID.DID
	alphaAgentDID := alphaReg.IdentityPackage.AgentDID.DID

	require.Equal(t, cpDID, vc.IssuerDID)
	require.Equal(t, betaQuoteDID, vc.TargetDID)
	require.Equal(t, alphaAgentDID, vc.CallerDID)

	var vcDoc types.VCDocument
	require.NoError(t, json.Unmarshal(vc.VCDocument, &vcDoc))
	require.Equal(t, cpDID, vcDoc.Issuer)
	require.Equal(t, cpDID+"#key-1", vcDoc.Proof.VerificationMethod)
	require.Equal(t, betaQuoteDID, vcDoc.CredentialSubject.Target.DID)
	require.Equal(t, betaAgentDID, vcDoc.CredentialSubject.Target.AgentNodeDID)
	require.Equal(t, "quote", vcDoc.CredentialSubject.Target.FunctionName)
	require.Equal(t, alphaAgentDID, vcDoc.CredentialSubject.Caller.DID)
	require.Equal(t, "control_plane", vcDoc.CredentialSubject.Audit.Metadata["issuer_type"])

	// Verify published credential event names the control plane as issuer and target as subject.
	select {
	case ev := <-subCh:
		require.Equal(t, cpDID, ev.IssuerDID)
		require.Equal(t, betaQuoteDID, ev.SubjectDID)
		require.NotEqual(t, cpDID, ev.SubjectDID)
	case <-time.After(2 * time.Second):
		t.Fatal("expected execution credential issued event")
	}

	verifyResp, err := vcService.VerifyVC(vc.VCDocument)
	require.NoError(t, err)
	require.True(t, verifyResp.Valid, "%+v", verifyResp)

	// Stored did:web caller document resolves into the chain's DID resolution bundle.
	didWebSvc := NewDIDWebService("localhost:8080", didService, provider)
	didWebDoc, err := didWebSvc.CreateDIDDocument(ctx, "alpha-subj", json.RawMessage(alphaReg.IdentityPackage.AgentDID.PublicKeyJWK))
	require.NoError(t, err)
	bundle, unresolved := vcService.collectDIDResolutionBundle([]types.ExecutionVC{{
		IssuerDID:  cpDID,
		VCDocument: vc.VCDocument,
		CallerDID:  didWebDoc.ID,
		TargetDID:  betaQuoteDID,
	}}, &types.WorkflowVC{IssuerDID: cpDID})
	require.Empty(t, unresolved)
	require.Contains(t, bundle, didWebDoc.ID)
	require.Equal(t, "bundled", bundle[didWebDoc.ID].ResolvedFrom)

	// Nil DIDService fails cleanly in resolveControlPlaneIssuer.
	nilDIDVC := &VCService{config: vcService.config}
	_, err = nilDIDVC.resolveControlPlaneIssuer()
	require.ErrorContains(t, err, "DID service not configured")
}

func storeLegacyAgentSignedReceipt(
	t *testing.T,
	ctx context.Context,
	provider storage.StorageProvider,
	reg *types.DIDRegistrationResponse,
	vcID, execID, workflowID, reasonerID string,
	issuedAt time.Time,
) {
	t.Helper()
	agentDID := reg.IdentityPackage.AgentDID.DID
	reasonerDID := reg.IdentityPackage.ReasonerDIDs[reasonerID].DID
	doc := types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1", "https://agentfield.example.com/contexts/execution/v1"},
		Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
		ID:           "urn:agentfield:vc:" + vcID,
		Issuer:       agentDID,
		IssuanceDate: issuedAt.Format(time.RFC3339),
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: execID,
			WorkflowID:  workflowID,
			SessionID:   "sess-mixed",
			Caller:      types.VCCaller{DID: agentDID, Type: "agent", AgentNodeDID: agentDID},
			Target:      types.VCTarget{DID: reasonerDID, AgentNodeDID: agentDID, FunctionName: reasonerID},
			Execution: types.VCExecution{
				InputHash:  "hash-in-" + vcID,
				OutputHash: "hash-out-" + vcID,
				Timestamp:  issuedAt.Format(time.RFC3339),
				DurationMS: 12,
				Status:     "succeeded",
			},
			Audit: types.VCAudit{
				InputDataHash:  "hash-in-" + vcID,
				OutputDataHash: "hash-out-" + vcID,
				Metadata:       map[string]interface{}{"agentfield_version": "1.0.0", "vc_version": "1.0"},
			},
		},
	}
	canonicalBytes, err := json.Marshal(doc)
	require.NoError(t, err)
	var jwk map[string]any
	require.NoError(t, json.Unmarshal([]byte(reg.IdentityPackage.AgentDID.PrivateKeyJWK), &jwk))
	seed, err := base64.RawURLEncoding.DecodeString(jwk["d"].(string))
	require.NoError(t, err)
	sig := base64.RawURLEncoding.EncodeToString(ed25519.Sign(ed25519.NewKeyFromSeed(seed), canonicalBytes))
	doc.Proof = types.VCProof{
		Type:               "Ed25519Signature2020",
		Created:            issuedAt.Format(time.RFC3339),
		VerificationMethod: agentDID + "#key-1",
		ProofPurpose:       "assertionMethod",
		ProofValue:         sig,
	}
	docBytes, err := json.Marshal(doc)
	require.NoError(t, err)
	require.NoError(t, provider.StoreExecutionVC(
		ctx,
		vcID, execID, workflowID, "sess-mixed",
		agentDID, reasonerDID, agentDID,
		"hash-in-"+vcID, "hash-out-"+vcID, "succeeded",
		docBytes, sig, "", int64(len(docBytes)),
	))
}

func TestVCService_WorkflowVC_MixedChain_AlwaysSignedByControlPlane(t *testing.T) {
	vcService, didService, provider, ctx := setupVCTestEnvironment(t)

	cpDID, err := didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	reg, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "mixed-agent",
		Reasoners:   []types.ReasonerDefinition{{ID: "step"}},
	})
	require.NoError(t, err)
	require.True(t, reg.Success)
	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{
		ID:        "mixed-agent",
		BaseURL:   "http://127.0.0.1:9503",
		Reasoners: []types.ReasonerDefinition{{ID: "step"}},
	}))
	agentDID := reg.IdentityPackage.AgentDID.DID

	for _, tc := range []struct {
		name     string
		wfID     string
		oldFirst bool
	}{
		{name: "old_first_then_new", wfID: "wf-mixed-old-first", oldFirst: true},
		{name: "new_first_then_old", wfID: "wf-mixed-new-first", oldFirst: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t0 := time.Now().UTC().Add(-2 * time.Minute).Truncate(time.Second)
			t1 := t0.Add(time.Minute)

			issueNew := func(ts time.Time, execID string) {
				require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
					ExecutionID:   execID,
					RunID:         tc.wfID,
					AgentNodeID:   "mixed-agent",
					ReasonerID:    "step",
					NodeID:        "mixed-agent",
					Status:        types.ExecutionStatusSucceeded,
					InputPayload:  json.RawMessage(`{"new":true}`),
					ResultPayload: json.RawMessage(`{"ok":true}`),
					StartedAt:     ts,
					CompletedAt:   &ts,
					CreatedAt:     ts,
					UpdatedAt:     ts,
				}))
				vc, err := vcService.IssueExecutionReceipt(ctx, execID)
				require.NoError(t, err)
				require.NotNil(t, vc)
				require.Equal(t, cpDID, vc.IssuerDID)
			}

			if tc.oldFirst {
				storeLegacyAgentSignedReceipt(t, ctx, provider, reg, "vc-old-"+tc.name, "exec-old-"+tc.name, tc.wfID, "step", t0)
				issueNew(t1, "exec-new-"+tc.name)
			} else {
				issueNew(t0, "exec-new-"+tc.name)
				storeLegacyAgentSignedReceipt(t, ctx, provider, reg, "vc-old-"+tc.name, "exec-old-"+tc.name, tc.wfID, "step", t1)
			}

			chain, err := vcService.GetWorkflowVCChain(tc.wfID)
			require.NoError(t, err)
			require.True(t, chain.Verifiable, "mixed chain must be verifiable, unresolved=%v", chain.UnresolvedDIDs)
			require.Empty(t, chain.UnresolvedDIDs)
			require.Len(t, chain.ComponentVCs, 2)
			require.Equal(t, cpDID, chain.WorkflowVC.IssuerDID, "workflow VC must always be issued by the control plane, never an agent key")
			require.NotEqual(t, agentDID, chain.WorkflowVC.IssuerDID)

			var wfDoc types.WorkflowVCDocument
			require.NoError(t, json.Unmarshal(chain.WorkflowVC.VCDocument, &wfDoc))
			require.Equal(t, cpDID, wfDoc.Issuer)
			require.Equal(t, cpDID+"#key-1", wfDoc.Proof.VerificationMethod)

			verified, err := vcService.VerifyWorkflowVCComprehensive(tc.wfID)
			require.NoError(t, err)
			require.True(t, verified.Valid, "mixed chain comprehensive verification must pass: %+v", verified)
		})
	}
}

type transientAgentDIDStorage struct {
	storage.StorageProvider
	failGetActive atomic.Bool
	err           error
}

func (s *transientAgentDIDStorage) GetActiveAgentDID(ctx context.Context, serverID, agentNodeID string) (*types.AgentDIDInfo, error) {
	if s.failGetActive.Load() {
		return nil, s.err
	}
	return s.StorageProvider.GetActiveAgentDID(ctx, serverID, agentNodeID)
}

func TestVCService_IssueExecutionReceipt_RetriesTransientEnsureError(t *testing.T) {
	baseProvider, ctx := setupTestStorage(t)
	wrapped := &transientAgentDIDStorage{
		StorageProvider: baseProvider,
		err:             errors.New("transient sqlite busy"),
	}

	registry := NewDIDRegistryWithStorage(wrapped)
	require.NoError(t, registry.Initialize())

	ksDir := filepath.Join(t.TempDir(), "keys")
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
	require.NoError(t, err)

	didCfg := &config.DIDConfig{
		Enabled:  true,
		Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"},
		VCRequirements: config.VCRequirements{
			RequireVCForExecution: true,
			PersistExecutionVC:    true,
			HashSensitiveData:     true,
		},
	}
	didService := NewDIDService(didCfg, ks, registry)
	require.NoError(t, didService.Initialize("transient-ensure-srv"))

	vcService := NewVCService(didCfg, didService, wrapped)
	require.NoError(t, vcService.Initialize())

	const nodeID = "transient-agent-node"
	require.NoError(t, baseProvider.RegisterAgent(ctx, &types.AgentNode{
		ID:        nodeID,
		BaseURL:   "http://127.0.0.1:9504",
		Reasoners: []types.ReasonerDefinition{{ID: "run"}},
	}))

	now := time.Now().UTC()
	const execID = "exec-transient-ensure"
	require.NoError(t, baseProvider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   execID,
		RunID:         "wf-transient-ensure",
		AgentNodeID:   nodeID,
		ReasonerID:    "run",
		NodeID:        nodeID,
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"x":1}`),
		ResultPayload: json.RawMessage(`{"y":2}`),
		StartedAt:     now,
		CompletedAt:   &now,
		CreatedAt:     now,
		UpdatedAt:     now,
	}))

	// Inject a transient storage error during EnsureAgentDID.
	wrapped.failGetActive.Store(true)
	vc, err := vcService.IssueExecutionReceipt(ctx, execID)
	require.Error(t, err, "transient EnsureAgentDID failure must return an error so the receipt issuer retries")
	require.Nil(t, vc)

	// Verify no target-less receipt was permanently stored.
	stored, listErr := baseProvider.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: func() *string { s := execID; return &s }()})
	require.NoError(t, listErr)
	require.Empty(t, stored, "transient failure must not persist a permanent target-less receipt")

	// Clear the transient error and retry: issuance now succeeds with the real target DID.
	wrapped.failGetActive.Store(false)
	vc, err = vcService.IssueExecutionReceipt(ctx, execID)
	require.NoError(t, err)
	require.NotNil(t, vc)

	cpDID, err := didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)
	require.Equal(t, cpDID, vc.IssuerDID)
	require.NotEmpty(t, vc.TargetDID, "retried receipt must carry the ensured target DID")
	require.NotEqual(t, cpDID, vc.TargetDID)
}

func TestVCService_CredentialEventSubject_NeverFallsBackToCallerOrIssuer(t *testing.T) {
	provider, ctx := setupTestStorage(t)
	registry := NewDIDRegistryWithStorage(provider)
	require.NoError(t, registry.Initialize())

	ksDir := filepath.Join(t.TempDir(), "keys")
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
	require.NoError(t, err)

	didCfg := &config.DIDConfig{
		Enabled:  true,
		Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"},
		VCRequirements: config.VCRequirements{
			RequireVCForExecution: true,
			PersistExecutionVC:    true,
			HashSensitiveData:     true,
		},
	}
	didService := NewDIDService(didCfg, ks, registry)
	require.NoError(t, didService.Initialize("event-subject-srv"))

	vcService := NewVCService(didCfg, didService, provider)
	require.NoError(t, vcService.Initialize())

	cpDID, err := didService.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	callerReg, err := didService.RegisterAgent(&types.DIDRegistrationRequest{AgentNodeID: "caller-ev"})
	require.NoError(t, err)
	callerDID := callerReg.IdentityPackage.AgentDID.DID

	const quarantinedNode = "quarantined-ev-node"
	require.NoError(t, provider.RegisterAgent(ctx, &types.AgentNode{
		ID:        quarantinedNode,
		BaseURL:   "http://127.0.0.1:9505",
		Reasoners: []types.ReasonerDefinition{{ID: "work"}},
	}))
	qReg, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: quarantinedNode,
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	registry.mu.Lock()
	registry.quarantined[qReg.IdentityPackage.AgentDID.DID] = "quarantined for event subject test"
	registry.mu.Unlock()

	subCh := events.GlobalCredentialEventBus.Subscribe("test-event-subject-no-fallback")
	defer events.GlobalCredentialEventBus.Unsubscribe("test-event-subject-no-fallback")

	now := time.Now().UTC()
	cases := []struct {
		name        string
		execID      string
		agentNodeID string
		reasonerID  string
		callerDID   string
	}{
		{name: "quarantined_with_caller", execID: "exec-ev-q-caller", agentNodeID: quarantinedNode, reasonerID: "work", callerDID: callerDID},
		{name: "quarantined_without_caller", execID: "exec-ev-q-nocaller", agentNodeID: quarantinedNode, reasonerID: "work", callerDID: ""},
		{name: "external_ard_with_caller", execID: "exec-ev-ard-caller", agentNodeID: "external", reasonerID: "stripe.charge", callerDID: callerDID},
		{name: "external_ard_without_caller", execID: "exec-ev-ard-nocaller", agentNodeID: "external", reasonerID: "stripe.charge", callerDID: ""},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
				ExecutionID:   tc.execID,
				RunID:         "wf-" + tc.execID,
				AgentNodeID:   tc.agentNodeID,
				ReasonerID:    tc.reasonerID,
				NodeID:        tc.agentNodeID,
				CallerDID:     tc.callerDID,
				Status:        types.ExecutionStatusSucceeded,
				InputPayload:  json.RawMessage(`{"k":"v"}`),
				ResultPayload: json.RawMessage(`{"ok":true}`),
				StartedAt:     now,
				CompletedAt:   &now,
				CreatedAt:     now,
				UpdatedAt:     now,
			}))

			vc, err := vcService.IssueExecutionReceipt(ctx, tc.execID)
			require.NoError(t, err)
			require.NotNil(t, vc)
			require.Equal(t, cpDID, vc.IssuerDID)
			require.Empty(t, vc.TargetDID)

			select {
			case ev := <-subCh:
				require.Equal(t, tc.execID, ev.ExecutionID)
				require.Equal(t, cpDID, ev.IssuerDID)
				require.Empty(t, ev.SubjectDID, "event subject_did must stay empty when target DID is empty, never falling back to caller or issuer")
				require.NotEqual(t, cpDID, ev.SubjectDID)
				if tc.callerDID != "" {
					require.NotEqual(t, tc.callerDID, ev.SubjectDID)
				}
			case <-time.After(2 * time.Second):
				t.Fatalf("expected execution_credential_issued event for %s", tc.execID)
			}
		})
	}
}

func TestDIDService_TrustLookupHelpers(t *testing.T) {
	// Nil / disabled guards return empty cleanly.
	var nilSvc *DIDService
	require.Nil(t, nilSvc.ListTrustedControlPlaneDIDs())

	provider, _ := setupTestStorage(t)
	registryA := NewDIDRegistryWithStorage(provider)
	require.NoError(t, registryA.Initialize())

	ksDir := filepath.Join(t.TempDir(), "keys")
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
	require.NoError(t, err)
	didCfg := &config.DIDConfig{Enabled: true, Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"}}

	didA := NewDIDService(didCfg, ks, registryA)
	require.NoError(t, didA.Initialize("trust-server-a"))
	rootA, err := didA.GetControlPlaneIssuerDID()
	require.NoError(t, err)
	regA, err := didA.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "agent-lookup-a",
		Reasoners:   []types.ReasonerDefinition{{ID: "step-a"}},
		Skills:      []types.SkillDefinition{{ID: "skill-a"}},
	})
	require.NoError(t, err)

	// Second server registry sharing the same DB sees both control-plane roots and server-a's agent.
	registryB := NewDIDRegistryWithStorage(provider)
	require.NoError(t, registryB.Initialize())
	didB := NewDIDService(didCfg, ks, registryB)
	require.NoError(t, didB.Initialize("trust-server-b"))
	rootB, err := didB.GetControlPlaneIssuerDID()
	require.NoError(t, err)

	roots := didB.ListTrustedControlPlaneDIDs()
	require.Contains(t, roots, rootB)
	require.Contains(t, roots, rootA)

	// ResolveAgentNodeIDForDID resolves agent, reasoner, and skill DIDs across registries
	// and returns "" for nil/unknown/quarantined DIDs.
	regB, err := didB.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "agent-lookup-b",
		Reasoners:   []types.ReasonerDefinition{{ID: "step-b"}},
		Skills:      []types.SkillDefinition{{ID: "skill-b"}},
	})
	require.NoError(t, err)

	require.Equal(t, "agent-lookup-b", didB.ResolveAgentNodeIDForDID(regB.IdentityPackage.AgentDID.DID))
	require.Equal(t, "agent-lookup-b", didB.ResolveAgentNodeIDForDID(regB.IdentityPackage.ReasonerDIDs["step-b"].DID))
	require.Equal(t, "agent-lookup-b", didB.ResolveAgentNodeIDForDID(regB.IdentityPackage.SkillDIDs["skill-b"].DID))
	// Cross-registry lookup finds agent-lookup-a from server-a's intact registry.
	require.Equal(t, "agent-lookup-a", didB.ResolveAgentNodeIDForDID(regA.IdentityPackage.AgentDID.DID))
	require.Equal(t, "", didB.ResolveAgentNodeIDForDID(""))
	require.Equal(t, "", didB.ResolveAgentNodeIDForDID("did:key:unknown"))
	require.False(t, agentInfoOwnsDID(nil, regA.IdentityPackage.AgentDID.DID))

	var nilDID *DIDService
	require.Equal(t, "", nilDID.ResolveAgentNodeIDForDID(regA.IdentityPackage.AgentDID.DID))
}

func encodeBase58BTCForServiceTest(input []byte) string {
	const alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
	num := new(big.Int).SetBytes(input)
	base := big.NewInt(58)
	mod := new(big.Int)
	var out []byte
	for num.Sign() > 0 {
		num.DivMod(num, base, mod)
		out = append(out, alphabet[mod.Int64()])
	}
	for _, b := range input {
		if b != 0 {
			break
		}
		out = append(out, '1')
	}
	for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
		out[i], out[j] = out[j], out[i]
	}
	return string(out)
}

func TestPublicKeyFromDIDKey_StandardBase58AndAgentFieldFormats(t *testing.T) {
	seed := make([]byte, ed25519.SeedSize)
	for i := range seed {
		seed[i] = byte(i + 1)
	}
	pub := ed25519.NewKeyFromSeed(seed).Public().(ed25519.PublicKey)
	mc := append([]byte{0xed, 0x01}, pub...)

	standardDID := "did:key:z" + encodeBase58BTCForServiceTest(mc)
	agentFieldDID := "did:key:z" + base64.RawURLEncoding.EncodeToString(mc)

	gotStd, err := publicKeyFromDIDKey(standardDID)
	require.NoError(t, err)
	require.Equal(t, pub, gotStd)

	gotAF, err := publicKeyFromDIDKey(agentFieldDID)
	require.NoError(t, err)
	require.Equal(t, pub, gotAF)

	_, err = publicKeyFromDIDKey(standardDID + "x")
	require.Error(t, err)
	_, err = publicKeyFromDIDKey("did:key:z%%%invalid")
	require.Error(t, err)

	// Wrong multicodec prefixes (e.g., secp256k1 0xe701, X25519 0xec01, wrong Ed25519 version 0xed02) are rejected.
	for _, prefix := range [][]byte{{0xe7, 0x01}, {0xec, 0x01}, {0xed, 0x02}} {
		bad := append(append([]byte{}, prefix...), pub...)
		_, err = publicKeyFromDIDKey("did:key:z" + encodeBase58BTCForServiceTest(bad))
		require.Error(t, err)
		_, err = publicKeyFromDIDKey("did:key:z" + base64.RawURLEncoding.EncodeToString(bad))
		require.Error(t, err)
	}

	// Wrong key lengths (31 bytes, 33 bytes) are rejected in both encodings.
	short31 := append([]byte{0xed, 0x01}, pub[:31]...)
	long33 := append([]byte{0xed, 0x01}, append(append([]byte{}, pub...), 0x09)...)
	for _, raw := range [][]byte{short31, long33} {
		_, err = publicKeyFromDIDKey("did:key:z" + encodeBase58BTCForServiceTest(raw))
		require.Error(t, err)
		_, err = publicKeyFromDIDKey("did:key:z" + base64.RawURLEncoding.EncodeToString(raw))
		require.Error(t, err)
	}

	// Non-canonical trailing bits in base64url are rejected.
	afEncoded := strings.TrimPrefix(agentFieldDID, "did:key:z")
	const b64URLAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
	lastIdx := strings.IndexByte(b64URLAlphabet, afEncoded[len(afEncoded)-1])
	require.GreaterOrEqual(t, lastIdx, 0)
	nonCanonical := "did:key:z" + afEncoded[:len(afEncoded)-1] + string(b64URLAlphabet[lastIdx|0x01])
	_, err = publicKeyFromDIDKey(nonCanonical)
	require.Error(t, err)

	// M1: 80 KB attacker-supplied did:key is rejected quickly before decoding.
	oversized := "did:key:z" + strings.Repeat("6", 80*1024)
	start := time.Now()
	_, err = publicKeyFromDIDKey(oversized)
	elapsed := time.Since(start)
	require.Error(t, err)
	require.Less(t, elapsed, 200*time.Millisecond, "80 KB did:key must be refused quickly, took %v", elapsed)
}

func TestDetectStoredExecutionConflict_AndLocalSubCall(t *testing.T) {
	provider, ctx := setupTestStorage(t)
	registry := NewDIDRegistryWithStorage(provider)
	require.NoError(t, registry.Initialize())

	ksDir := filepath.Join(t.TempDir(), "keys")
	ks, err := NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
	require.NoError(t, err)
	didCfg := &config.DIDConfig{
		Enabled:  true,
		Keystore: config.KeystoreConfig{Path: ksDir, Type: "local"},
		VCRequirements: config.VCRequirements{
			RequireVCForExecution: true,
			PersistExecutionVC:    true,
			HashSensitiveData:     true,
		},
	}
	didSvc := NewDIDService(didCfg, ks, registry)
	require.NoError(t, didSvc.Initialize("conflict-test-srv"))
	vcSvc := NewVCService(didCfg, didSvc, provider)
	require.NoError(t, vcSvc.Initialize())

	reg, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "conflict-agent",
		Reasoners:   []types.ReasonerDefinition{{ID: "step"}},
	})
	require.NoError(t, err)

	// Nil store and empty execution ID never conflict.
	_, conflict := DetectStoredExecutionConflict(ctx, nil, "exec-1")
	require.False(t, conflict)
	_, conflict = DetectStoredExecutionConflict(ctx, provider, "   ")
	require.False(t, conflict)

	now := time.Now().UTC().Truncate(time.Second)
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID: "exec-stored-svc",
		RunID:       "wf-stored-svc",
		AgentNodeID: "conflict-agent",
		ReasonerID:  "step",
		NodeID:      "conflict-agent",
		Status:      types.ExecutionStatusRunning,
		StartedAt:   now,
	}))
	require.NoError(t, provider.StoreWorkflowExecution(ctx, &types.WorkflowExecution{
		WorkflowID:  "wf-legacy-svc",
		ExecutionID: "exec-legacy-svc",
		AgentNodeID: "conflict-agent",
		ReasonerID:  "step",
		Status:      string(types.ExecutionStatusSucceeded),
		StartedAt:   now,
	}))

	reason, conflict := DetectStoredExecutionConflict(ctx, provider, "exec-stored-svc")
	require.True(t, conflict)
	require.Contains(t, reason, "stored execution")

	reason, conflict = DetectStoredExecutionConflict(ctx, provider, "exec-legacy-svc")
	require.True(t, conflict)
	require.Contains(t, reason, "stored workflow execution")

	_, conflict = DetectStoredExecutionConflict(ctx, provider, "exec-brand-new")
	require.False(t, conflict)

	// GenerateExecutionVC refuses stored workflow_executions execution_id with ErrExecutionConflict.
	_, err = vcSvc.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  "exec-legacy-svc",
		WorkflowID:   "wf-novel-svc",
		CallerDID:    reg.IdentityPackage.AgentDID.DID,
		AgentNodeDID: reg.IdentityPackage.AgentDID.DID,
		Timestamp:    now,
	}, []byte(`{}`), []byte(`{}`), "succeeded", nil, 5)
	require.ErrorIs(t, err, ErrExecutionConflict)

	// GenerateExecutionVC allows a new execution_id under an existing workflow_id with facts_source="request".
	vc, err := vcSvc.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  "exec-subcall-svc",
		WorkflowID:   "wf-stored-svc",
		CallerDID:    reg.IdentityPackage.AgentDID.DID,
		TargetDID:    reg.IdentityPackage.ReasonerDIDs["step"].DID,
		AgentNodeDID: reg.IdentityPackage.AgentDID.DID,
		Timestamp:    now,
	}, []byte(`{"a":1}`), []byte(`{"b":2}`), "succeeded", nil, 5)
	require.NoError(t, err)
	require.NotNil(t, vc)
	var doc types.VCDocument
	require.NoError(t, json.Unmarshal(vc.VCDocument, &doc))
	require.Equal(t, "request", doc.CredentialSubject.Audit.Metadata["facts_source"])

	// M2: CheckStoredWorkflowLocalSubCallAuthorization enforces stored-workflow participation and body-DID consistency.
	regOther, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "outsider-svc",
		Reasoners:   []types.ReasonerDefinition{{ID: "inject"}},
	})
	require.NoError(t, err)
	ls, ok := provider.(*storage.LocalStorage)
	require.True(t, ok)
	require.NoError(t, ls.StoreWorkflowRun(ctx, &types.WorkflowRun{
		RunID:          "wf-run-only-svc",
		RootWorkflowID: "wf-run-only-svc",
		Status:         string(types.ExecutionStatusRunning),
		CreatedAt:      now,
		UpdatedAt:      now,
	}))
	require.NoError(t, provider.CreateOrUpdateWorkflow(ctx, &types.Workflow{
		WorkflowID: "wf-table-only-svc",
		Status:     string(types.ExecutionStatusRunning),
		StartedAt:  now,
	}))
	require.NoError(t, provider.StoreDIDDocument(ctx, &types.DIDDocumentRecord{
		DID:          "did:web:example.com:agents:conflict-agent",
		AgentID:      "conflict-agent",
		DIDDocument:  json.RawMessage(`{"id":"did:web:example.com:agents:conflict-agent"}`),
		PublicKeyJWK: `{"kty":"OKP","crv":"Ed25519","x":"AAAA"}`,
	}))

	// Nil store / nil context / empty workflow / novel workflow allow.
	require.NoError(t, CheckStoredWorkflowLocalSubCallAuthorization(ctx, nil, didSvc, nil))
	require.NoError(t, CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{WorkflowID: ""}))
	require.NoError(t, CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{WorkflowID: "wf-totally-novel"}))

	// Stored workflow via executions / workflow_executions / workflow_runs / workflows without execution for outsider is forbidden.
	for _, wf := range []string{"wf-stored-svc", "wf-legacy-svc", "wf-run-only-svc", "wf-table-only-svc"} {
		err = CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
			WorkflowID:   wf,
			CallerDID:    regOther.IdentityPackage.AgentDID.DID,
			TargetDID:    regOther.IdentityPackage.ReasonerDIDs["inject"].DID,
			AgentNodeDID: regOther.IdentityPackage.AgentDID.DID,
		})
		require.ErrorIs(t, err, ErrWorkflowExecutionForbidden, wf)
	}

	// Unresolved authenticated caller DID or unresolved body DID is refused.
	err = CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID:             "wf-stored-svc",
		AuthenticatedCallerDID: "did:web:unknown:agent",
	})
	require.ErrorIs(t, err, ErrWorkflowExecutionForbidden)
	err = CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID: "wf-stored-svc",
		CallerDID:  "did:key:unknown",
	})
	require.ErrorIs(t, err, ErrWorkflowExecutionForbidden)

	// Authenticated did:web caller resolves via did_documents and succeeds when body DIDs match.
	require.NoError(t, CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID:             "wf-stored-svc",
		AuthenticatedCallerDID: "did:web:example.com:agents:conflict-agent",
		CallerDID:              reg.IdentityPackage.AgentDID.DID,
		TargetDID:              reg.IdentityPackage.ReasonerDIDs["step"].DID,
		AgentNodeDID:           reg.IdentityPackage.AgentDID.DID,
	}))

	// Mismatched agent_node_did, target_did, or caller_did relative to posting agent is refused.
	err = CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID:                 "wf-stored-svc",
		AuthenticatedCallerAgentID: "conflict-agent",
		AgentNodeDID:               regOther.IdentityPackage.AgentDID.DID,
	})
	require.ErrorIs(t, err, ErrWorkflowExecutionForbidden)
	err = CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID:   "wf-stored-svc",
		AgentNodeDID: reg.IdentityPackage.AgentDID.DID,
		TargetDID:    regOther.IdentityPackage.ReasonerDIDs["inject"].DID,
		CallerDID:    reg.IdentityPackage.AgentDID.DID,
	})
	require.ErrorIs(t, err, ErrWorkflowExecutionForbidden)
	err = CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID:   "wf-stored-svc",
		AgentNodeDID: reg.IdentityPackage.AgentDID.DID,
		TargetDID:    reg.IdentityPackage.ReasonerDIDs["step"].DID,
		CallerDID:    regOther.IdentityPackage.AgentDID.DID,
	})
	require.ErrorIs(t, err, ErrWorkflowExecutionForbidden)

	// Legacy workflow_executions membership also allows the agent's own local sub-call.
	require.NoError(t, CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID:   "wf-legacy-svc",
		AgentNodeDID: reg.IdentityPackage.AgentDID.DID,
		TargetDID:    reg.IdentityPackage.ReasonerDIDs["step"].DID,
		CallerDID:    reg.IdentityPackage.AgentDID.DID,
	}))

	// GenerateExecutionVC surfaces ErrWorkflowExecutionForbidden directly for outsider requests.
	_, err = vcSvc.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  "exec-outsider-svc",
		WorkflowID:   "wf-stored-svc",
		CallerDID:    regOther.IdentityPackage.AgentDID.DID,
		TargetDID:    regOther.IdentityPackage.ReasonerDIDs["inject"].DID,
		AgentNodeDID: regOther.IdentityPackage.AgentDID.DID,
		Timestamp:    now,
	}, []byte(`{}`), []byte(`{}`), "succeeded", nil, 5)
	require.ErrorIs(t, err, ErrWorkflowExecutionForbidden)
	require.Contains(t, err.Error(), "consistency check, not authentication")

	// With RequireVerifiedCaller (DID auth enabled), missing verified caller DID is refused even when
	// AuthenticatedCallerAgentID and body DIDs name the participating agent.
	err = CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID:                 "wf-stored-svc",
		AuthenticatedCallerAgentID: "conflict-agent",
		RequireVerifiedCaller:      true,
		AgentNodeDID:               reg.IdentityPackage.AgentDID.DID,
		TargetDID:                  reg.IdentityPackage.ReasonerDIDs["step"].DID,
		CallerDID:                  reg.IdentityPackage.AgentDID.DID,
	})
	require.ErrorIs(t, err, ErrWorkflowExecutionForbidden)
	require.Contains(t, err.Error(), "verified caller DID")

	// With RequireVerifiedCaller and matching verified caller DID, the call succeeds.
	require.NoError(t, CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID:             "wf-stored-svc",
		AuthenticatedCallerDID: "did:web:example.com:agents:conflict-agent",
		RequireVerifiedCaller:  true,
		AgentNodeDID:           reg.IdentityPackage.AgentDID.DID,
		TargetDID:              reg.IdentityPackage.ReasonerDIDs["step"].DID,
		CallerDID:              reg.IdentityPackage.AgentDID.DID,
	}))

	// VCService.GenerateExecutionVC enforces RequireVerifiedCaller automatically when DIDAuthEnabled is true.
	vcSvcDIDAuth := NewVCService(&config.DIDConfig{
		Enabled: true,
		VCRequirements: config.VCRequirements{
			RequireVCForExecution: true,
			PersistExecutionVC:    true,
		},
		Authorization: config.AuthorizationConfig{
			DIDAuthEnabled: true,
		},
	}, didSvc, provider)
	_, err = vcSvcDIDAuth.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:                "exec-did-auth-missing-svc",
		WorkflowID:                 "wf-stored-svc",
		AuthenticatedCallerAgentID: "conflict-agent",
		AgentNodeDID:               reg.IdentityPackage.AgentDID.DID,
		TargetDID:                  reg.IdentityPackage.ReasonerDIDs["step"].DID,
		CallerDID:                  reg.IdentityPackage.AgentDID.DID,
		Timestamp:                  now,
	}, []byte(`{}`), []byte(`{}`), "succeeded", nil, 5)
	require.ErrorIs(t, err, ErrWorkflowExecutionForbidden)

	// L2: nested routed call where a second participant agent (or recorded upstream caller_did)
	// is forwarded as caller_did succeeds, while unrelated callers stay forbidden.
	regPeer, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "peer-svc",
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
	})
	require.NoError(t, err)
	require.NoError(t, provider.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:  "exec-peer-routed-svc",
		RunID:        "wf-stored-svc",
		AgentNodeID:  "peer-svc",
		ReasonerID:   "work",
		NodeID:       "peer-svc",
		CallerDID:    "did:web:external.example:client",
		Status:       types.ExecutionStatusSucceeded,
		InputPayload: json.RawMessage(`{}`),
		StartedAt:    now,
		CompletedAt:  &now,
	}))
	require.NoError(t, provider.StoreDIDDocument(ctx, &types.DIDDocumentRecord{
		DID:          "did:web:external.example:client",
		AgentID:      "",
		DIDDocument:  json.RawMessage(`{"id":"did:web:external.example:client"}`),
		PublicKeyJWK: `{"kty":"OKP","crv":"Ed25519","x":"AAAA"}`,
	}))

	// Participant peer-svc forwarding participant conflict-agent's DID (with empty AgentNodeDID falling back to TargetDID) succeeds.
	require.NoError(t, CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID: "wf-stored-svc",
		TargetDID:  regPeer.IdentityPackage.ReasonerDIDs["work"].DID,
		CallerDID:  reg.IdentityPackage.AgentDID.DID,
	}))

	// Participant peer-svc forwarding the recorded external CallerDID from its stored execution succeeds,
	// including through GenerateExecutionVC when CallerDID is a registered did:web document.
	require.NoError(t, CheckStoredWorkflowLocalSubCallAuthorization(ctx, provider, didSvc, &types.ExecutionContext{
		WorkflowID:   "wf-stored-svc",
		AgentNodeDID: regPeer.IdentityPackage.AgentDID.DID,
		TargetDID:    regPeer.IdentityPackage.ReasonerDIDs["work"].DID,
		CallerDID:    "did:web:external.example:client",
	}))
	webCallerVC, err := vcSvc.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  "exec-peer-web-caller-svc",
		WorkflowID:   "wf-stored-svc",
		AgentNodeDID: regPeer.IdentityPackage.AgentDID.DID,
		TargetDID:    regPeer.IdentityPackage.ReasonerDIDs["work"].DID,
		CallerDID:    "did:web:external.example:client",
		Timestamp:    now,
	}, []byte(`{}`), []byte(`{}`), "succeeded", nil, 5)
	require.NoError(t, err)
	require.NotNil(t, webCallerVC)
	require.Equal(t, "did:web:external.example:client", webCallerVC.CallerDID)

	// Helper defensive branches for isRegisteredDIDDocument and callerDIDRecordedOnAgentWorkflowExecution.
	require.False(t, (*VCService)(nil).isRegisteredDIDDocument(ctx, "did:web:external.example:client"))
	require.False(t, vcSvc.isRegisteredDIDDocument(ctx, ""))
	require.False(t, callerDIDRecordedOnAgentWorkflowExecution(ctx, struct{}{}, "wf-stored-svc", "peer-svc", "did:web:external.example:client"))

	// Request-sourced helper and CreateWorkflowVC branches (request-only / missing workflows -> ErrWorkflowNotFound,
	// stored workflow -> builds from stored VCs only and hydrates GetWorkflowVC from LocalStorage.GetFullWorkflowVC).
	require.False(t, isRequestSourcedExecutionVC(types.ExecutionVC{}))
	require.False(t, isRequestSourcedExecutionVC(types.ExecutionVC{VCDocument: []byte(`{bad`)}))
	require.True(t, isRequestSourcedExecutionVC(*webCallerVC))
	require.Equal(t, 0, vcSvc.countCompletedSteps([]types.ExecutionVC{*webCallerVC}))

	// Workflow with only a request-sourced execution VC (no stored execution VC) must return ErrWorkflowNotFound and write no row.
	onlyReqWF, err := vcSvc.CreateWorkflowVC("wf-stored-svc", "sess-req", []string{webCallerVC.VCID})
	require.ErrorIs(t, err, ErrWorkflowNotFound)
	require.Nil(t, onlyReqWF)
	noRows, err := provider.ListWorkflowVCs(ctx, "wf-stored-svc")
	require.NoError(t, err)
	require.Empty(t, noRows)

	// Non-existent workflow with synthetic IDs must return ErrWorkflowNotFound and write no row.
	synthWF, err := vcSvc.CreateWorkflowVC("wf-synth-svc", "sess-synth", []string{"vc-not-stored-1"})
	require.ErrorIs(t, err, ErrWorkflowNotFound)
	require.Nil(t, synthWF)
	synthRows, err := provider.ListWorkflowVCs(ctx, "wf-synth-svc")
	require.NoError(t, err)
	require.Empty(t, synthRows)

	// Nil vcStorage and storage lookup error guards return errors.
	nilStorageVC := &VCService{config: vcSvc.config}
	_, err = nilStorageVC.CreateWorkflowVC("wf-stored-svc", "", nil)
	require.Error(t, err)
	brokenStorageVC := &VCService{config: vcSvc.config, vcStorage: &VCStorage{}}
	_, err = brokenStorageVC.CreateWorkflowVC("wf-stored-svc", "", nil)
	require.Error(t, err)
	require.Contains(t, err.Error(), "failed to get execution VCs")

	// Issue a stored execution VC for exec-peer-routed-svc, then CreateWorkflowVC signs only that stored VC
	// (ignoring caller-supplied fake/request IDs) and VCStorage.GetWorkflowVC hydrates the stored document.
	storedPeerVC, err := vcSvc.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  "exec-peer-routed-svc",
		WorkflowID:   "wf-stored-svc",
		AgentNodeDID: regPeer.IdentityPackage.AgentDID.DID,
		TargetDID:    regPeer.IdentityPackage.ReasonerDIDs["work"].DID,
		Timestamp:    now,
	}, []byte(`{}`), []byte(`{}`), "succeeded", nil, 5)
	require.NoError(t, err)
	require.NotNil(t, storedPeerVC)

	// Missing DID service causes generateWorkflowVCDocument error propagation in CreateWorkflowVC.
	noDIDServiceVC := &VCService{config: vcSvc.config, vcStorage: vcSvc.vcStorage}
	_, err = noDIDServiceVC.CreateWorkflowVC("wf-stored-svc", "", nil)
	require.Error(t, err)
	require.Contains(t, err.Error(), "failed to generate workflow VC")

	storedWF, err := vcSvc.CreateWorkflowVC("wf-stored-svc", "ignored-sess", []string{"vc-fake-ignored", webCallerVC.VCID})
	require.NoError(t, err)
	require.Equal(t, "succeeded", storedWF.Status)
	require.Equal(t, 1, storedWF.TotalSteps)
	require.Equal(t, []string{storedPeerVC.VCID}, storedWF.ComponentVCs)
	require.NotEmpty(t, storedWF.VCDocument)
	require.NotEmpty(t, storedWF.Signature)

	// VCStorage.GetWorkflowVC hydrates VCDocument, Signature, and IssuerDID from LocalStorage.GetFullWorkflowVC.
	hydratedWF, err := vcSvc.vcStorage.GetWorkflowVC("wf-stored-svc")
	require.NoError(t, err)
	require.Equal(t, storedWF.WorkflowVCID, hydratedWF.WorkflowVCID)
	require.Equal(t, string(storedWF.VCDocument), string(hydratedWF.VCDocument))
	require.Equal(t, storedWF.Signature, hydratedWF.Signature)
	require.Equal(t, storedWF.IssuerDID, hydratedWF.IssuerDID)
}
