package cli

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/spf13/cobra"
	"github.com/stretchr/testify/require"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

func TestVCHelpersAndFormatting(t *testing.T) {
	require.Equal(t, "key", getDIDMethod("did:key:abc"))
	require.Equal(t, "unknown", getDIDMethod("invalid"))

	legacy := types.WorkflowVCChainResponse{
		WorkflowID: "wf-1",
		ComponentVCs: []types.ExecutionVC{
			{VCID: "vc-1"},
		},
		WorkflowVC: types.WorkflowVC{WorkflowID: "wf-1", Status: "completed"},
		Status:     "completed",
		DIDResolutionBundle: map[string]types.DIDResolutionEntry{
			"did:key:issuer": {
				Method:       "key",
				PublicKeyJWK: json.RawMessage(`{"x":"abc"}`),
				ResolvedFrom: "bundle",
				ResolvedAt:   "2026-01-01T00:00:00Z",
			},
		},
	}
	chain := convertLegacyChain(legacy)
	require.Equal(t, "wf-1", chain.WorkflowID)
	require.Len(t, chain.ExecutionVCs, 1)
	require.Len(t, chain.DIDResolutionBundle, 1)

	normalizeEnhancedChain(&chain)
	require.Equal(t, 1, chain.TotalExecutions)
	require.Equal(t, 1, chain.CompletedExecutions)
	require.Equal(t, "completed", chain.WorkflowStatus)

	execVC, raw, _ := signedExecutionVC(t, "did:key:issuer")
	parsed, ok := tryParseBareExecutionVC(raw)
	require.True(t, ok)
	require.Equal(t, execVC.WorkflowID, parsed.WorkflowID)
	require.Len(t, parsed.ExecutionVCs, 1)

	_, ok = tryParseBareExecutionVC([]byte(`{"type":["Other"]}`))
	require.False(t, ok)

	_, err := executionVCFromBareDocument([]byte(`{"type":["Other"]}`))
	require.ErrorContains(t, err, "missing VerifiableCredential type")

	result := VCVerificationResult{
		Valid:          true,
		Type:           "workflow",
		WorkflowID:     "wf-1",
		FormatValid:    true,
		SignatureValid: true,
		Message:        "verified",
		Summary:        VerificationSummary{TotalComponents: 1, ValidComponents: 1, TotalDIDs: 1, ResolvedDIDs: 1, TotalSignatures: 1, ValidSignatures: 1},
		VerificationSteps: []VerificationStep{
			{Step: 1, Description: "read", Success: true},
		},
		DIDResolutions: []DIDResolutionResult{
			{DID: "did:key:issuer", Success: true},
		},
	}
	output := captureOutput(t, func() {
		require.NoError(t, outputResult(result, VerifyOptions{OutputFormat: "pretty", Verbose: true}))
		require.NoError(t, outputResult(result, VerifyOptions{OutputFormat: "json"}))
	})
	require.Contains(t, output, "AgentField VC Verification: ✅ VALID")
	require.Contains(t, output, `"workflow_id": "wf-1"`)
}

func TestEnhancedVCVerifierCoverage(t *testing.T) {
	execVC, raw, resolution := signedExecutionVC(t, "did:key:issuer")
	verifier := NewEnhancedVCVerifier(map[string]DIDResolutionInfo{
		"did:key:issuer": resolution,
	}, false).WithTrustPolicy(newIssuerTrustPolicy(VerifyOptions{TrustedIssuers: []string{"did:key:issuer"}}))

	t.Run("verify execution vc comprehensive valid", func(t *testing.T) {
		result := verifier.verifyExecutionVCComprehensive(execVC)
		require.True(t, result.Valid)
		require.True(t, result.SignatureValid)
		require.True(t, result.FormatValid)
	})

	t.Run("verify execution vc comprehensive failures", func(t *testing.T) {
		badDocVC := execVC
		badDocVC.VCDocument = []byte(`not-json`)
		result := verifier.verifyExecutionVCComprehensive(badDocVC)
		require.False(t, result.Valid)
		require.False(t, result.FormatValid)

		mismatch := execVC
		mismatch.IssuerDID = "did:key:other"
		result = verifier.verifyExecutionVCComprehensive(mismatch)
		require.False(t, result.Valid)
		require.Contains(t, result.Error, "Issuer DID mismatch")

		missingResolutionVerifier := NewEnhancedVCVerifier(nil, false).WithTrustPolicy(newIssuerTrustPolicy(VerifyOptions{TrustedIssuers: []string{"did:key:issuer"}}))
		result = missingResolutionVerifier.verifyExecutionVCComprehensive(execVC)
		require.False(t, result.Valid)
		require.Contains(t, result.Error, "DID resolution failed")

		var doc types.VCDocument
		require.NoError(t, json.Unmarshal(execVC.VCDocument, &doc))
		cases := []struct {
			name   string
			mutate func(*types.ExecutionVC, *types.VCDocument)
			want   string
		}{
			{name: "execution id mismatch", mutate: func(vc *types.ExecutionVC, _ *types.VCDocument) { vc.ExecutionID = "other" }, want: "Execution ID mismatch"},
			{name: "workflow id mismatch", mutate: func(vc *types.ExecutionVC, _ *types.VCDocument) { vc.WorkflowID = "other" }, want: "Workflow ID mismatch"},
			{name: "session id mismatch", mutate: func(vc *types.ExecutionVC, _ *types.VCDocument) { vc.SessionID = "other" }, want: "Session ID mismatch"},
			{name: "caller did mismatch", mutate: func(vc *types.ExecutionVC, _ *types.VCDocument) { vc.CallerDID = "did:key:other" }, want: "Caller DID mismatch"},
			{name: "target did mismatch", mutate: func(vc *types.ExecutionVC, _ *types.VCDocument) { vc.TargetDID = "did:key:other" }, want: "Target DID mismatch"},
			{name: "status mismatch", mutate: func(vc *types.ExecutionVC, _ *types.VCDocument) { vc.Status = "failed" }, want: "Status mismatch"},
			{name: "input hash mismatch", mutate: func(vc *types.ExecutionVC, _ *types.VCDocument) { vc.InputHash = "other" }, want: "Input hash mismatch"},
			{name: "output hash mismatch", mutate: func(vc *types.ExecutionVC, _ *types.VCDocument) { vc.OutputHash = "other" }, want: "Output hash mismatch"},
			{name: "signature mismatch", mutate: func(vc *types.ExecutionVC, _ *types.VCDocument) { vc.Signature = "other" }, want: "Signature mismatch"},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				mutatedVC := execVC
				mutatedDoc := doc
				tc.mutate(&mutatedVC, &mutatedDoc)
				result := verifier.verifyExecutionVCComprehensive(mutatedVC)
				require.False(t, result.Valid)
				require.Contains(t, result.Error, tc.want)
			})
		}
	})

	t.Run("signature timestamp structure and compliance helpers", func(t *testing.T) {
		var vcDoc types.VCDocument
		require.NoError(t, json.Unmarshal(raw, &vcDoc))

		valid, err := verifier.verifyVCSignature(vcDoc, resolution)
		require.NoError(t, err)
		require.True(t, valid)

		invalidResolution := DIDResolutionInfo{PublicKeyJWK: map[string]interface{}{}}
		valid, err = verifier.verifyVCSignature(vcDoc, invalidResolution)
		require.ErrorContains(t, err, "public key JWK is empty")
		require.False(t, valid)

		require.NoError(t, verifier.validateTimestamp(vcDoc.IssuanceDate))
		require.Error(t, verifier.validateTimestamp("not-a-time"))

		require.NoError(t, verifier.validateVCStructure(vcDoc))
		require.ErrorContains(t, verifier.validateVCStructure(types.VCDocument{}), "missing @context")
		require.True(t, verifier.checkExecutionVCMetadataConsistency(execVC))
		require.False(t, verifier.checkExecutionVCMetadataConsistency(types.ExecutionVC{VCDocument: []byte(`bad`)}))
		require.True(t, verifier.checkW3CCompliance(vcDoc))
		vcDoc.Context = []string{"https://example.com"}
		require.False(t, verifier.checkW3CCompliance(vcDoc))
	})

	t.Run("workflow verification and aggregate checks", func(t *testing.T) {
		workflow := types.WorkflowVC{
			WorkflowID:   "wf-1",
			ComponentVCs: []string{"vc-1", "vc-2"},
			VCDocument:   []byte(`not-json`),
		}
		result := verifier.verifyWorkflowVC(workflow, []types.ExecutionVC{execVC})
		require.False(t, result.Valid)
		require.NotEmpty(t, result.Issues)

		workflow.VCDocument = []byte(`{"issuer":"did:key:missing"}`)
		result = verifier.verifyWorkflowVC(workflow, []types.ExecutionVC{execVC})
		require.False(t, result.Valid)
		require.False(t, result.ComponentConsistency)
		require.False(t, result.SignatureValid)
		require.False(t, verifier.checkComponentVCConsistency(workflow, []types.ExecutionVC{execVC}))
		require.True(t, verifier.checkComponentVCConsistency(types.WorkflowVC{ComponentVCs: []string{"vc-1"}}, []types.ExecutionVC{execVC}))

		chain := EnhancedVCChain{
			WorkflowID:   "wf-1",
			ExecutionVCs: []types.ExecutionVC{execVC},
			WorkflowVC:   types.WorkflowVC{},
		}
		integrity := verifier.performIntegrityChecks(chain)
		require.True(t, integrity.MetadataConsistency)
		require.Empty(t, integrity.Issues)

		tampered := execVC
		tampered.Status = "failed"
		security := verifier.performSecurityAnalysis(EnhancedVCChain{ExecutionVCs: []types.ExecutionVC{tampered}})
		require.Contains(t, security.TamperEvidence, "metadata_inconsistency")
		require.Less(t, security.SecurityScore, 100.0)

		compliance := verifier.performComplianceChecks(chain)
		require.True(t, compliance.W3CCompliance)

		invalidCompliance := verifier.performComplianceChecks(EnhancedVCChain{ExecutionVCs: []types.ExecutionVC{{VCID: "x", VCDocument: []byte(`{"@context":["https://example.com"]}`)}}})
		require.False(t, invalidCompliance.W3CCompliance)
		require.NotEmpty(t, invalidCompliance.Issues)

		full := verifier.VerifyEnhancedVCChain(chain)
		require.True(t, full.Valid)
		require.NotEmpty(t, full.ComponentResults)
		require.Greater(t, full.OverallScore, 0.0)
	})

	t.Run("score and status consistency", func(t *testing.T) {
		score := verifier.calculateOverallScore(&ComprehensiveVerificationResult{
			CriticalIssues:   []VerificationIssue{{}, {}},
			Warnings:         []VerificationIssue{{}},
			SecurityAnalysis: SecurityAnalysis{SecurityScore: 80},
		})
		require.Equal(t, 62.5, score)
		require.True(t, verifier.isStatusConsistent("completed", "success"))
		require.False(t, verifier.isStatusConsistent("failed", "success"))
	})
}

func TestVerifyVCAndResolutionHelpers(t *testing.T) {
	execVC, raw, resolution := signedExecutionVC(t, "did:key:issuer")
	chain := EnhancedVCChain{
		WorkflowID:          "wf-1",
		GeneratedAt:         "2026-01-02T03:04:05Z",
		TotalExecutions:     1,
		CompletedExecutions: 1,
		WorkflowStatus:      "completed",
		ExecutionVCs:        []types.ExecutionVC{execVC},
		ComponentVCs:        []types.ExecutionVC{execVC},
		DIDResolutionBundle: map[string]DIDResolutionInfo{"did:key:issuer": resolution},
	}
	path := filepath.Join(t.TempDir(), "chain.json")
	payload, err := json.Marshal(chain)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, payload, 0o644))

	output := captureOutput(t, func() {
		require.NoError(t, verifyVC(path, VerifyOptions{OutputFormat: "pretty", TrustedIssuers: []string{"did:key:issuer"}}))
	})
	require.Contains(t, output, "AgentField VC Verification:")

	dids := collectUniqueDIDs(chain)
	require.Equal(t, []string{"did:key:issuer"}, dids)

	resolved, err := resolveDID("did:key:issuer", chain.DIDResolutionBundle, VerifyOptions{})
	require.NoError(t, err)
	require.Equal(t, "bundled", resolved.ResolvedFrom)

	_, err = resolveDID("did:key:issuer", nil, VerifyOptions{ResolveWeb: true})
	require.ErrorContains(t, err, "disabled")
	_, err = resolveDID("did:key:issuer", nil, VerifyOptions{Resolver: "https://resolver.example"})
	require.ErrorContains(t, err, "disabled")
	_, err = resolveDID("did:key:missing", nil, VerifyOptions{})
	require.ErrorContains(t, err, "DID resolution failed")

	_, err = resolveKeyDID("bad")
	require.ErrorContains(t, err, "invalid did:key format")
	_, err = resolveKeyDID("did:key:abc")
	require.ErrorContains(t, err, "not fully implemented")

	var vcDoc types.VCDocument
	require.NoError(t, json.Unmarshal(raw, &vcDoc))
	valid, err := verifyVCSignature(vcDoc, resolution)
	require.NoError(t, err)
	require.True(t, valid)

	workflowDoc := types.WorkflowVCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1"},
		Type:         []string{"VerifiableCredential"},
		ID:           "workflow-vc-1",
		Issuer:       "did:key:issuer",
		IssuanceDate: "2026-01-02T03:04:05Z",
	}
	publicKey, privateKey, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err)
	workflowCanonical, err := json.Marshal(workflowDoc)
	require.NoError(t, err)
	workflowDoc.Proof = types.VCProof{ProofValue: base64.RawURLEncoding.EncodeToString(ed25519.Sign(privateKey, workflowCanonical))}
	valid, err = verifyWorkflowVCSignature(workflowDoc, DIDResolutionInfo{
		PublicKeyJWK: map[string]interface{}{"x": base64.RawURLEncoding.EncodeToString(publicKey)},
	})
	require.NoError(t, err)
	require.True(t, valid)
}

func TestInitModelInit(t *testing.T) {
	require.Nil(t, (initModel{}).Init())
}

func signedExecutionVC(t *testing.T, issuer string) (types.ExecutionVC, []byte, DIDResolutionInfo) {
	t.Helper()
	publicKey, priv, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err)

	doc := types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1"},
		Type:         []string{"VerifiableCredential"},
		ID:           "vc-1",
		Issuer:       issuer,
		IssuanceDate: "2026-01-02T03:04:05Z",
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-1",
			WorkflowID:  "wf-1",
			SessionID:   "session-1",
			Caller:      types.VCCaller{DID: "did:key:caller"},
			Target:      types.VCTarget{DID: "did:key:target"},
			Execution: types.VCExecution{
				InputHash:  "input-hash",
				OutputHash: "output-hash",
				Status:     "completed",
			},
		},
	}

	canonical, err := json.Marshal(doc)
	require.NoError(t, err)
	signature := ed25519.Sign(priv, canonical)
	doc.Proof = types.VCProof{ProofValue: base64.RawURLEncoding.EncodeToString(signature)}
	raw, err := json.Marshal(doc)
	require.NoError(t, err)

	return types.ExecutionVC{
			VCID:        "vc-1",
			ExecutionID: "exec-1",
			WorkflowID:  "wf-1",
			SessionID:   "session-1",
			IssuerDID:   issuer,
			TargetDID:   "did:key:target",
			CallerDID:   "did:key:caller",
			VCDocument:  raw,
			Signature:   doc.Proof.ProofValue,
			InputHash:   "input-hash",
			OutputHash:  "output-hash",
			Status:      "completed",
			CreatedAt:   mustParseRFC3339(t, doc.IssuanceDate),
		}, raw, DIDResolutionInfo{
			DID:    issuer,
			Method: "key",
			PublicKeyJWK: map[string]interface{}{
				"x": base64.RawURLEncoding.EncodeToString(publicKey),
			},
		}
}

func mustParseRFC3339(t *testing.T, value string) time.Time {
	t.Helper()
	ts, err := time.Parse(time.RFC3339, value)
	require.NoError(t, err)
	return ts
}

func setupRealControlPlaneForCLITest(t *testing.T) (*storage.LocalStorage, *services.DIDService, *services.VCService, string) {
	t.Helper()
	ctx := context.Background()
	tmpDir := t.TempDir()
	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tmpDir, "cli-vc-test.db"),
			KVStorePath:  filepath.Join(tmpDir, "cli-vc-test.bolt"),
		},
	}))
	t.Cleanup(func() { _ = ls.Close(context.Background()) })

	ksDir := filepath.Join(tmpDir, "keys")
	ks, err := services.NewKeystoreService(&config.KeystoreConfig{Path: ksDir, Type: "local"})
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
	reg := services.NewDIDRegistryWithStorage(ls)
	require.NoError(t, reg.Initialize())
	didSvc := services.NewDIDService(didCfg, ks, reg)
	require.NoError(t, didSvc.Initialize("cli-test-server"))
	vcSvc := services.NewVCService(didCfg, didSvc, ls)
	require.NoError(t, vcSvc.Initialize())

	cpDID, err := didSvc.GetControlPlaneIssuerDID()
	require.NoError(t, err)
	return ls, didSvc, vcSvc, cpDID
}

func TestResolveDID_SelfContainedDIDKeyAndRejectsBundledWeb(t *testing.T) {
	ls, didSvc, vcSvc, realCPDID := setupRealControlPlaneForCLITest(t)
	ctx := context.Background()

	// Self-contained real control-plane did:key decodes its embedded Ed25519 key.
	resolved, err := resolveDID(realCPDID, nil, VerifyOptions{})
	require.NoError(t, err)
	require.Equal(t, realCPDID, resolved.DID)
	require.Equal(t, "did_key", resolved.ResolvedFrom)
	require.NotEmpty(t, resolved.PublicKeyJWK["x"])

	// Issue a real control-plane execution receipt and verify trust is granted ONLY when pinned.
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "cli-real-agent",
		BaseURL:   "http://127.0.0.1:9510",
		Reasoners: []types.ReasonerDefinition{{ID: "quote"}},
	}))
	now := time.Now().UTC().Truncate(time.Second)
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-cli-real-1",
		RunID:         "wf-cli-real-1",
		AgentNodeID:   "cli-real-agent",
		ReasonerID:    "quote",
		NodeID:        "cli-real-agent",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"in":1}`),
		ResultPayload: json.RawMessage(`{"out":2}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))
	realVC, err := vcSvc.IssueExecutionReceipt(ctx, "exec-cli-real-1")
	require.NoError(t, err)
	require.Equal(t, realCPDID, realVC.IssuerDID)

	// Unpinned offline verification of a real receipt passes signature/integrity checks with a warning,
	// while keeping issuer_trusted=false until pinned with --issuer.
	unpinnedReal := VerifyProvenanceJSON(realVC.VCDocument, VerifyOptions{})
	require.True(t, unpinnedReal.Valid, "%+v", unpinnedReal.Comprehensive)
	require.True(t, unpinnedReal.SignatureValid)
	require.False(t, unpinnedReal.IssuerTrusted)
	require.Empty(t, unpinnedReal.Error)
	require.Less(t, unpinnedReal.Comprehensive.OverallScore, 100.0)
	require.Contains(t, unpinnedReal.Message, "issuer not pinned")
	require.Contains(t, unpinnedReal.Warnings, unpinnedIssuerWarning)
	require.False(t, unpinnedReal.Comprehensive.SecurityAnalysis.TrustedIssuer)
	require.Len(t, unpinnedReal.ComponentResults, 1)
	require.True(t, unpinnedReal.ComponentResults[0].Valid)
	require.True(t, unpinnedReal.ComponentResults[0].SignatureValid)
	require.False(t, unpinnedReal.ComponentResults[0].IssuerTrusted)
	require.Empty(t, unpinnedReal.ComponentResults[0].Error)

	// Pinned to the real control-plane DID: full pass with score 100.
	pinnedReal := VerifyProvenanceJSON(realVC.VCDocument, VerifyOptions{TrustedIssuers: []string{realCPDID}})
	require.True(t, pinnedReal.Valid, "%+v", pinnedReal.Comprehensive)
	require.True(t, pinnedReal.SignatureValid)
	require.True(t, pinnedReal.IssuerTrusted)
	require.Empty(t, pinnedReal.Warnings)
	require.Equal(t, 100.0, pinnedReal.Comprehensive.OverallScore)
	require.True(t, pinnedReal.ComponentResults[0].IssuerTrusted)

	// Exported chain naming control_plane_did in verification_metadata is still trusted ONLY when pinned,
	// while unpinned verification remains valid with a warning.
	realChain, err := vcSvc.GetWorkflowVCChain("wf-cli-real-1")
	require.NoError(t, err)
	exportedChain := EnhancedVCChain{
		WorkflowID:     realChain.WorkflowID,
		WorkflowStatus: realChain.Status,
		ExecutionVCs:   realChain.ComponentVCs,
		ComponentVCs:   realChain.ComponentVCs,
		WorkflowVC:     realChain.WorkflowVC,
		VerificationMetadata: VerificationMetadata{
			ExportVersion:   "1.0",
			ControlPlaneDID: realCPDID,
		},
	}
	exportedRaw, err := json.Marshal(exportedChain)
	require.NoError(t, err)
	unpinnedMeta := VerifyProvenanceJSON(exportedRaw, VerifyOptions{})
	require.True(t, unpinnedMeta.Valid, "%+v", unpinnedMeta.Comprehensive)
	require.True(t, unpinnedMeta.SignatureValid)
	require.False(t, unpinnedMeta.IssuerTrusted)
	require.Empty(t, unpinnedMeta.Error)
	require.Contains(t, unpinnedMeta.Message, "issuer not pinned")
	require.Contains(t, unpinnedMeta.Warnings, unpinnedIssuerWarning)
	require.Equal(t, unpinnedMeta.Summary.TotalComponents, unpinnedMeta.Summary.ValidComponents)
	require.NotNil(t, unpinnedMeta.Comprehensive.WorkflowVerification)
	require.True(t, unpinnedMeta.Comprehensive.WorkflowVerification.Valid)
	require.False(t, unpinnedMeta.Comprehensive.WorkflowVerification.IssuerTrusted)

	pinnedMeta := VerifyProvenanceJSON(exportedRaw, VerifyOptions{TrustedIssuers: []string{realCPDID}})
	require.True(t, pinnedMeta.Valid, "%+v", pinnedMeta.Comprehensive)
	require.True(t, pinnedMeta.IssuerTrusted)
	require.Empty(t, pinnedMeta.Warnings)
	require.Equal(t, 100.0, pinnedMeta.Comprehensive.OverallScore)

	// Matching bundle entry for a real did:key succeeds and returns decoded key.
	matchingBundle := map[string]DIDResolutionInfo{
		realCPDID: {
			DID:          realCPDID,
			Method:       "key",
			PublicKeyJWK: resolved.PublicKeyJWK,
			ResolvedFrom: "bundled",
		},
	}
	matched, err := resolveDID(realCPDID, matchingBundle, VerifyOptions{})
	require.NoError(t, err)
	require.Equal(t, "did_key", matched.ResolvedFrom)

	// A fake bundle entry for a real did:key that disagrees with the embedded key MUST fail.
	attackerPub, attackerPriv, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err)
	fakeBundle := map[string]DIDResolutionInfo{
		realCPDID: {
			DID:    realCPDID,
			Method: "key",
			PublicKeyJWK: map[string]interface{}{
				"kty": "OKP",
				"crv": "Ed25519",
				"x":   base64.RawURLEncoding.EncodeToString(attackerPub),
			},
			ResolvedFrom: "bundled",
		},
	}
	_, err = resolveDID(realCPDID, fakeBundle, VerifyOptions{})
	require.ErrorContains(t, err, "bundled key does not match did:key")

	// Also reject malformed/missing fields in a bundle entry for a real did:key.
	for _, badJWK := range []map[string]interface{}{
		nil,
		{"kty": "RSA", "crv": "Ed25519", "x": resolved.PublicKeyJWK["x"]},
		{"kty": "OKP", "crv": "P-256", "x": resolved.PublicKeyJWK["x"]},
		{"kty": "OKP", "crv": "Ed25519"},
	} {
		_, err = resolveDID(realCPDID, map[string]DIDResolutionInfo{
			realCPDID: {DID: realCPDID, Method: "key", PublicKeyJWK: badJWK},
		}, VerifyOptions{})
		require.ErrorContains(t, err, "bundled key does not match did:key")
	}

	// A forged receipt claiming the real control-plane DID signed by an attacker with a fake bundle fails,
	// even when realCPDID is pinned.
	forgedDoc := types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1"},
		Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
		ID:           "urn:agentfield:vc:forged-cp-1",
		Issuer:       realCPDID,
		IssuanceDate: "2026-01-02T03:04:05Z",
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-forged-1",
			WorkflowID:  "wf-forged-1",
			Target:      types.VCTarget{DID: "did:key:target", FunctionName: "quote"},
			Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Status: "succeeded"},
		},
	}
	forgedCanonical, err := json.Marshal(forgedDoc)
	require.NoError(t, err)
	forgedSig := base64.RawURLEncoding.EncodeToString(ed25519.Sign(attackerPriv, forgedCanonical))
	forgedDoc.Proof = types.VCProof{
		Type:               "Ed25519Signature2020",
		VerificationMethod: realCPDID + "#key-1",
		ProofPurpose:       "assertionMethod",
		ProofValue:         forgedSig,
	}
	forgedDocBytes, err := json.Marshal(forgedDoc)
	require.NoError(t, err)
	forgedChain := EnhancedVCChain{
		WorkflowID:     "wf-forged-1",
		WorkflowStatus: "succeeded",
		ExecutionVCs: []types.ExecutionVC{{
			VCID:        "urn:agentfield:vc:forged-cp-1",
			ExecutionID: "exec-forged-1",
			WorkflowID:  "wf-forged-1",
			IssuerDID:   realCPDID,
			TargetDID:   "did:key:target",
			VCDocument:  forgedDocBytes,
			Signature:   forgedSig,
			InputHash:   "in",
			OutputHash:  "out",
			Status:      "succeeded",
		}},
		DIDResolutionBundle: fakeBundle,
	}
	forgedChainBytes, err := json.Marshal(forgedChain)
	require.NoError(t, err)
	forgedRes := VerifyProvenanceJSON(forgedChainBytes, VerifyOptions{TrustedIssuers: []string{realCPDID}})
	require.False(t, forgedRes.Valid, "forged receipt under real control-plane DID with fake bundle must fail")
	require.False(t, forgedRes.SignatureValid)
	require.False(t, forgedRes.IssuerTrusted)

	// A random self-signed did:key receipt has a valid signature: unpinned offline verify checks
	// integrity with valid=true, issuer_trusted=false, and a warning; pinning to realCPDID rejects it.
	randomDID := "did:key:z" + base64.RawURLEncoding.EncodeToString(append([]byte{0xed, 0x01}, attackerPub...))
	randomDoc := forgedDoc
	randomDoc.ID = "urn:agentfield:vc:random-self-signed-1"
	randomDoc.Issuer = randomDID
	randomDoc.Proof = types.VCProof{}
	randomCanonical, err := json.Marshal(randomDoc)
	require.NoError(t, err)
	randomDoc.Proof = types.VCProof{
		Type:               "Ed25519Signature2020",
		VerificationMethod: randomDID + "#key-1",
		ProofPurpose:       "assertionMethod",
		ProofValue:         base64.RawURLEncoding.EncodeToString(ed25519.Sign(attackerPriv, randomCanonical)),
	}
	randomRaw, err := json.Marshal(randomDoc)
	require.NoError(t, err)

	randomUnpinned := VerifyProvenanceJSON(randomRaw, VerifyOptions{})
	require.True(t, randomUnpinned.Valid, "intact receipt without --issuer must remain valid")
	require.True(t, randomUnpinned.SignatureValid, "signature itself is cryptographically valid")
	require.False(t, randomUnpinned.IssuerTrusted)
	require.Empty(t, randomUnpinned.Error)
	require.Less(t, randomUnpinned.Comprehensive.OverallScore, 100.0)
	require.Contains(t, randomUnpinned.Message, "issuer not pinned")
	require.Contains(t, randomUnpinned.Warnings, unpinnedIssuerWarning)

	randomPinnedWrong := VerifyProvenanceJSON(randomRaw, VerifyOptions{TrustedIssuers: []string{realCPDID}})
	require.False(t, randomPinnedWrong.Valid, "random self-signed did:key must fail when pinned to another issuer")
	require.True(t, randomPinnedWrong.SignatureValid, "signature itself is cryptographically valid")
	require.False(t, randomPinnedWrong.IssuerTrusted)
	require.Less(t, randomPinnedWrong.Comprehensive.OverallScore, 100.0)
	require.Contains(t, randomPinnedWrong.Message, "issuer not trusted: pinned "+realCPDID+", receipt signed by "+randomDID)
	require.Contains(t, randomPinnedWrong.Error, "issuer not trusted: pinned "+realCPDID+", receipt signed by "+randomDID)

	// CLI --issuer flag is repeatable on both `af vc verify` and `af verify`.
	origExit := vcExitFunc
	defer func() { vcExitFunc = origExit }()
	for _, cmd := range []*cobra.Command{NewVCVerifyCommand(), NewVerifyAliasCommand()} {
		exitCalled := false
		vcExitFunc = func(code int) { exitCalled = true }
		vcPath := filepath.Join(t.TempDir(), "real-vc.json")
		require.NoError(t, os.WriteFile(vcPath, realVC.VCDocument, 0o600))
		cmd.SetArgs([]string{"--issuer", randomDID, "--issuer", realCPDID, "--format", "pretty", vcPath})
		out := captureOutput(t, func() {
			require.NoError(t, cmd.Execute())
		})
		require.False(t, exitCalled)
		require.Contains(t, out, "Issuer Trusted: true")
		require.Contains(t, out, "VALID")
	}

	// Malformed did:key:z... does not resolve, even when a bundle supplies a key.
	_, err = resolveDID("did:key:z%%%bad", map[string]DIDResolutionInfo{
		"did:key:z%%%bad": {
			DID:          "did:key:z%%%bad",
			Method:       "key",
			PublicKeyJWK: map[string]interface{}{"x": base64.RawURLEncoding.EncodeToString(attackerPub)},
		},
	}, VerifyOptions{})
	require.Error(t, err)

	// did:web issuers are NEVER trusted via bundle in the offline CLI verifier (M4).
	webDID := "did:web:localhost%3A8080:agents:alpha"
	webBundle := map[string]DIDResolutionInfo{
		webDID: {
			DID:          webDID,
			Method:       "web",
			PublicKeyJWK: map[string]interface{}{"x": base64.RawURLEncoding.EncodeToString(attackerPub)},
		},
	}
	_, err = resolveDID(webDID, webBundle, VerifyOptions{})
	require.ErrorContains(t, err, "online resolution is disabled")

	_, err = resolveDID(webDID, nil, VerifyOptions{})
	require.ErrorContains(t, err, "online resolution is disabled")
	_ = didSvc
}

func encodeBase58BTCForTest(input []byte) string {
	const alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
	if len(input) == 0 {
		return ""
	}
	num := new(big.Int).SetBytes(input)
	base := big.NewInt(58)
	mod := new(big.Int)
	var encoded []byte
	for num.Sign() > 0 {
		num.DivMod(num, base, mod)
		encoded = append(encoded, alphabet[mod.Int64()])
	}
	for _, b := range input {
		if b != 0 {
			break
		}
		encoded = append(encoded, '1')
	}
	for i, j := 0, len(encoded)-1; i < j; i, j = i+1, j-1 {
		encoded[i], encoded[j] = encoded[j], encoded[i]
	}
	return string(encoded)
}

func TestCLI_PinMessagesAndStartupValidation(t *testing.T) {
	ls, _, vcSvc, realCPDID := setupRealControlPlaneForCLITest(t)
	ctx := context.Background()

	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "pin-msg-agent",
		BaseURL:   "http://127.0.0.1:9541",
		Reasoners: []types.ReasonerDefinition{{ID: "run"}},
	}))
	now := time.Now().UTC().Truncate(time.Second)
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-pin-msg-1",
		RunID:         "wf-pin-msg-1",
		AgentNodeID:   "pin-msg-agent",
		ReasonerID:    "run",
		NodeID:        "pin-msg-agent",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"a":1}`),
		ResultPayload: json.RawMessage(`{"b":2}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))
	vc, err := vcSvc.IssueExecutionReceipt(ctx, "exec-pin-msg-1")
	require.NoError(t, err)

	otherPub, _, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err)
	wrongPinDID := "did:key:z" + base64.RawURLEncoding.EncodeToString(append([]byte{0xed, 0x01}, otherPub...))

	// No pin reports valid with warning; wrong pin fails with a specific untrusted-issuer error.
	noPin := VerifyProvenanceJSON(vc.VCDocument, VerifyOptions{})
	require.True(t, noPin.Valid)
	require.True(t, noPin.SignatureValid)
	require.False(t, noPin.IssuerTrusted)
	require.Contains(t, noPin.Message, "issuer not pinned")
	require.Empty(t, noPin.Error)
	require.Contains(t, noPin.Warnings, unpinnedIssuerWarning)

	wrongPin := VerifyProvenanceJSON(vc.VCDocument, VerifyOptions{TrustedIssuers: []string{wrongPinDID}})
	require.False(t, wrongPin.Valid)
	require.True(t, wrongPin.SignatureValid)
	require.False(t, wrongPin.IssuerTrusted)
	wantWrongMsg := "issuer not trusted: pinned " + wrongPinDID + ", receipt signed by " + realCPDID
	require.Contains(t, wrongPin.Message, wantWrongMsg)
	require.Contains(t, wrongPin.Error, wantWrongMsg)
	require.NotEqual(t, noPin.Message, wrongPin.Message)
	require.NotEqual(t, noPin.Error, wrongPin.Error)

	// Malformed --issuer pins fail at startup before reading any file.
	// Stub vcExitFunc so a regression that reaches file-read/outputResult fails
	// this test cleanly instead of killing the test binary via os.Exit.
	origExit := vcExitFunc
	defer func() { vcExitFunc = origExit }()

	missingFile := filepath.Join(t.TempDir(), "does-not-exist.json")
	for _, cmdCase := range []struct {
		name  string
		build func() *cobra.Command
	}{
		{"vc_verify", NewVCVerifyCommand},
		{"verify_alias", NewVerifyAliasCommand},
	} {
		t.Run("startup_pin_validation_"+cmdCase.name, func(t *testing.T) {
			for _, badPin := range []string{"", "  ", "not-a-did", realCPDID + "x", "did:KEY:abc", "did:key:z%%%bad"} {
				exitCalled := false
				vcExitFunc = func(code int) { exitCalled = true }

				cmd := cmdCase.build()
				cmd.SilenceErrors = true
				cmd.SilenceUsage = true
				cmd.SetArgs([]string{"--issuer", badPin, missingFile})
				var err error
				_ = captureOutput(t, func() {
					err = cmd.Execute()
				})
				require.False(t, exitCalled, "malformed --issuer %q must return a startup error without calling exit", badPin)
				require.Error(t, err, "malformed --issuer %q must fail at startup", badPin)
				require.NotContains(t, err.Error(), "Failed to read VC file")
			}
		})
	}
}

func TestEnhancedVCVerifier_NilTrustPolicyTrustsNoOne(t *testing.T) {
	execVC, _, resolution := signedExecutionVC(t, "did:key:issuer")
	workflowVC, wfResolution := signedWorkflowVCForTest(t, "did:key:issuer", []string{"vc-1"})

	var nilPolicy *IssuerTrustPolicy
	require.False(t, nilPolicy.isTrusted("did:key:issuer", &execVC))
	require.False(t, nilPolicy.isTrustedWorkflow("did:key:issuer", &workflowVC))

	verifier := NewEnhancedVCVerifier(map[string]DIDResolutionInfo{
		"did:key:issuer": resolution,
	}, false)
	comp := verifier.verifyExecutionVCComprehensive(execVC)
	require.False(t, comp.Valid, "nil trust policy must not trust execution VC")
	require.True(t, comp.SignatureValid)
	require.False(t, comp.IssuerTrusted)

	wfVerifier := NewEnhancedVCVerifier(map[string]DIDResolutionInfo{
		"did:key:issuer": wfResolution,
	}, false)
	wfRes := wfVerifier.verifyWorkflowVC(workflowVC, []types.ExecutionVC{execVC})
	require.False(t, wfRes.Valid, "nil trust policy must not trust workflow VC")
	require.True(t, wfRes.SignatureValid)
	require.False(t, wfRes.IssuerTrusted)
}

func TestResolveDID_StandardBase58AndAgentFieldDIDKey(t *testing.T) {
	// Official W3C Ed25519 did:key vector (32 zero-byte Ed25519 seed -> known pubkey).
	zeroSeed := make([]byte, ed25519.SeedSize)
	zeroPriv := ed25519.NewKeyFromSeed(zeroSeed)
	zeroPub := zeroPriv.Public().(ed25519.PublicKey)
	wantZeroHex, err := hex.DecodeString("3b6a27bcceb6a42d62a3a8d02a6f0d73653215771de243a63ac048a18b59da29")
	require.NoError(t, err)
	require.Equal(t, wantZeroHex, []byte(zeroPub))
	const w3cVectorDID = "did:key:z6MkiTBz1ymuepAQ4HEHYSF1H8quG5GLVVQR3djdX3mDooWp"
	require.Equal(t, w3cVectorDID, "did:key:z"+encodeBase58BTCForTest(append([]byte{0xed, 0x01}, zeroPub...)))

	vecRes, err := resolveDID(w3cVectorDID, nil, VerifyOptions{})
	require.NoError(t, err)
	require.Equal(t, "did_key", vecRes.ResolvedFrom)
	require.Equal(t, base64.RawURLEncoding.EncodeToString(zeroPub), vecRes.PublicKeyJWK["x"])

	// Fresh keypair encoded in BOTH standard multibase base58btc and AgentField base64url.
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err)
	otherPub, _, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err)

	multicodec := append([]byte{0xed, 0x01}, pub...)
	standardDID := "did:key:z" + encodeBase58BTCForTest(multicodec)
	agentFieldDID := "did:key:z" + base64.RawURLEncoding.EncodeToString(multicodec)

	for _, tc := range []struct {
		name string
		did  string
	}{
		{"standard_base58btc", standardDID},
		{"agentfield_base64url", agentFieldDID},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resolved, err := resolveDID(tc.did, nil, VerifyOptions{})
			require.NoError(t, err)
			require.Equal(t, tc.did, resolved.DID)
			require.Equal(t, "did_key", resolved.ResolvedFrom)
			require.Equal(t, base64.RawURLEncoding.EncodeToString(pub), resolved.PublicKeyJWK["x"])

			// Disagreeing bundle entry is still rejected for both formats.
			_, err = resolveDID(tc.did, map[string]DIDResolutionInfo{
				tc.did: {
					DID:          tc.did,
					Method:       "key",
					PublicKeyJWK: map[string]interface{}{"kty": "OKP", "crv": "Ed25519", "x": base64.RawURLEncoding.EncodeToString(otherPub)},
				},
			}, VerifyOptions{})
			require.ErrorContains(t, err, "bundled key does not match did:key")

			// Bare signed receipt verifies offline when pinned via VerifyProvenanceJSON and via CLI --issuer.
			doc := types.VCDocument{
				Context:      []string{"https://www.w3.org/2018/credentials/v1"},
				Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
				ID:           "urn:agentfield:vc:didkey-" + tc.name,
				Issuer:       tc.did,
				IssuanceDate: "2026-01-02T03:04:05Z",
				CredentialSubject: types.VCCredentialSubject{
					ExecutionID: "exec-" + tc.name,
					WorkflowID:  "wf-" + tc.name,
					Target:      types.VCTarget{DID: tc.did, FunctionName: "run"},
					Execution:   types.VCExecution{InputHash: "in", OutputHash: "out", Status: "succeeded"},
				},
			}
			canonical, err := json.Marshal(doc)
			require.NoError(t, err)
			doc.Proof = types.VCProof{
				Type:               "Ed25519Signature2020",
				VerificationMethod: tc.did + "#key-1",
				ProofPurpose:       "assertionMethod",
				ProofValue:         base64.RawURLEncoding.EncodeToString(ed25519.Sign(priv, canonical)),
			}
			raw, err := json.Marshal(doc)
			require.NoError(t, err)

			res := VerifyProvenanceJSON(raw, VerifyOptions{TrustedIssuers: []string{tc.did}})
			require.True(t, res.Valid, "%+v", res.Comprehensive)
			require.True(t, res.SignatureValid)
			require.True(t, res.IssuerTrusted)
			require.Equal(t, 100.0, res.Comprehensive.OverallScore)

			origExit := vcExitFunc
			defer func() { vcExitFunc = origExit }()
			exitCalled := false
			vcExitFunc = func(code int) { exitCalled = true }
			vcPath := filepath.Join(t.TempDir(), tc.name+".json")
			require.NoError(t, os.WriteFile(vcPath, raw, 0o600))
			cmd := NewVCVerifyCommand()
			cmd.SetArgs([]string{"--issuer", tc.did, "--format", "pretty", vcPath})
			out := captureOutput(t, func() {
				require.NoError(t, cmd.Execute())
			})
			require.False(t, exitCalled)
			require.Contains(t, out, "Issuer Trusted: true")
			require.Contains(t, out, "VALID")
		})
	}

	// L1: exact key-length checks (31-byte and 33-byte keys must be rejected in both encodings).
	shortKey31 := append([]byte{0xed, 0x01}, pub[:31]...)
	longKey33 := append([]byte{0xed, 0x01}, append(append([]byte{}, pub...), 0x42)...)
	for _, tc := range []struct {
		name string
		did  string
	}{
		{"short_31_base58", "did:key:z" + encodeBase58BTCForTest(shortKey31)},
		{"short_31_base64", "did:key:z" + base64.RawURLEncoding.EncodeToString(shortKey31)},
		{"long_33_base58", "did:key:z" + encodeBase58BTCForTest(longKey33)},
		{"long_33_base64", "did:key:z" + base64.RawURLEncoding.EncodeToString(longKey33)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, ok := decodeDIDKeyEd25519(tc.did)
			require.False(t, ok, "invalid key length must be rejected: %s", tc.name)
			_, err := resolveDID(tc.did, nil, VerifyOptions{})
			require.Error(t, err, "resolveDID must reject invalid key length: %s", tc.name)
		})
	}

	// L1: base64.RawURLEncoding.Strict() must reject non-canonical trailing bits on a 34-byte payload.
	// 34 bytes -> 46 base64url chars with 4 trailing unused low bits in the last character.
	afEncoded := strings.TrimPrefix(agentFieldDID, "did:key:z")
	const b64URLAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
	lastIdx := strings.IndexByte(b64URLAlphabet, afEncoded[len(afEncoded)-1])
	require.GreaterOrEqual(t, lastIdx, 0)
	require.Equal(t, 0, lastIdx&0x0f, "canonical 34-byte base64url must have zero low 4 bits")
	nonCanonicalAF := "did:key:z" + afEncoded[:len(afEncoded)-1] + string(b64URLAlphabet[lastIdx|0x01])
	// Sanity check: non-strict DecodeString would decode the exact same 34 bytes.
	nonStrictRaw, err := base64.RawURLEncoding.DecodeString(strings.TrimPrefix(nonCanonicalAF, "did:key:z"))
	require.NoError(t, err)
	require.Equal(t, multicodec, nonStrictRaw)
	_, ok := decodeDIDKeyEd25519(nonCanonicalAF)
	require.False(t, ok, "non-canonical trailing base64url bits must be rejected by Strict()")
	_, err = resolveDID(nonCanonicalAF, nil, VerifyOptions{})
	require.Error(t, err, "resolveDID must reject non-canonical base64url trailing bits")
}

func TestResolveDID_RejectsOversizedDIDKeyQuickly(t *testing.T) {
	// M1: an 80 KB attacker-supplied did:key must be rejected in O(1) before decoding.
	oversizedDID := "did:key:z" + strings.Repeat("6", 80*1024)

	start := time.Now()
	_, ok := decodeDIDKeyEd25519(oversizedDID)
	require.False(t, ok)
	_, err := resolveDID(oversizedDID, nil, VerifyOptions{})
	require.Error(t, err)
	_, err = validatePinnedDID(oversizedDID)
	require.Error(t, err)

	bareDoc, err := json.Marshal(types.VCDocument{
		Context:      []string{"https://www.w3.org/2018/credentials/v1"},
		Type:         []string{"VerifiableCredential", "AgentFieldExecutionCredential"},
		ID:           "urn:agentfield:vc:oversized-didkey",
		Issuer:       oversizedDID,
		IssuanceDate: "2026-01-02T03:04:05Z",
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-oversized",
			WorkflowID:  "wf-oversized",
		},
		Proof: types.VCProof{
			Type:               "Ed25519Signature2020",
			VerificationMethod: oversizedDID + "#key-1",
			ProofPurpose:       "assertionMethod",
			ProofValue:         "AAAA",
		},
	})
	require.NoError(t, err)

	res := VerifyProvenanceJSON(bareDoc, VerifyOptions{})
	elapsed := time.Since(start)
	require.False(t, res.Valid)
	require.False(t, res.SignatureValid)
	require.Less(t, elapsed, 200*time.Millisecond, "80 KB did:key must be refused quickly, took %v", elapsed)
}

func TestVerifyProvenance_ReportsFactsSourceAndLowersScoreForRequestFacts(t *testing.T) {
	ls, didSvc, vcSvc, realCPDID := setupRealControlPlaneForCLITest(t)
	ctx := context.Background()

	reg, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "facts-agent",
		Reasoners:   []types.ReasonerDefinition{{ID: "run"}, {ID: "helper"}},
	})
	require.NoError(t, err)
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "facts-agent",
		BaseURL:   "http://127.0.0.1:9549",
		Reasoners: []types.ReasonerDefinition{{ID: "run"}, {ID: "helper"}},
	}))

	now := time.Now().UTC().Truncate(time.Second)
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-facts-observed",
		RunID:         "wf-facts-1",
		AgentNodeID:   "facts-agent",
		ReasonerID:    "run",
		NodeID:        "facts-agent",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"step":1}`),
		ResultPayload: json.RawMessage(`{"ok":true}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))
	observedVC, err := vcSvc.IssueExecutionReceipt(ctx, "exec-facts-observed")
	require.NoError(t, err)

	// Observed receipt reports facts_source="control_plane", caller_reported_facts=false, score=100.
	obsRes := VerifyProvenanceJSON(observedVC.VCDocument, VerifyOptions{TrustedIssuers: []string{realCPDID}})
	require.True(t, obsRes.Valid)
	require.False(t, obsRes.CallerReportedFacts)
	require.Len(t, obsRes.ComponentResults, 1)
	require.Equal(t, "control_plane", obsRes.ComponentResults[0].FactsSource)
	require.False(t, obsRes.ComponentResults[0].CallerReported)
	require.Equal(t, 100.0, obsRes.Comprehensive.OverallScore)

	var obsPretty strings.Builder
	renderPrettyResult(&obsPretty, obsRes, false)
	require.Contains(t, obsPretty.String(), "facts_source=control_plane")
	require.NotContains(t, obsPretty.String(), "facts reported by the caller")

	// Request-sourced local sub-call receipt reports facts_source="request", caller_reported_facts=true,
	// warning facts_source_request, "facts reported by the caller", and score < 100.
	reqVC, err := vcSvc.GenerateExecutionVC(&types.ExecutionContext{
		ExecutionID:  "exec-facts-subcall",
		WorkflowID:   "wf-facts-1",
		CallerDID:    reg.IdentityPackage.AgentDID.DID,
		TargetDID:    reg.IdentityPackage.ReasonerDIDs["helper"].DID,
		AgentNodeDID: reg.IdentityPackage.AgentDID.DID,
		Timestamp:    now,
	}, []byte(`{"sub":1}`), []byte(`{"sub":2}`), "succeeded", nil, 8)
	require.NoError(t, err)

	reqRes := VerifyProvenanceJSON(reqVC.VCDocument, VerifyOptions{TrustedIssuers: []string{realCPDID}})
	require.True(t, reqRes.Valid)
	require.True(t, reqRes.SignatureValid)
	require.True(t, reqRes.IssuerTrusted)
	require.True(t, reqRes.CallerReportedFacts)
	require.True(t, reqRes.Comprehensive.CallerReportedFacts)
	require.Len(t, reqRes.ComponentResults, 1)
	require.Equal(t, "request", reqRes.ComponentResults[0].FactsSource)
	require.True(t, reqRes.ComponentResults[0].CallerReported)
	require.Less(t, reqRes.Comprehensive.OverallScore, 100.0)
	require.Contains(t, reqRes.Message, "facts reported by the caller")
	require.NotEmpty(t, reqRes.Comprehensive.Warnings)
	require.Equal(t, "facts_source_request", reqRes.Comprehensive.Warnings[0].Type)

	// Both non-verbose and verbose pretty outputs show "facts reported by the caller" and per-receipt facts_source.
	for _, verbose := range []bool{false, true} {
		var buf strings.Builder
		renderPrettyResult(&buf, reqRes, verbose)
		require.Contains(t, buf.String(), "facts reported by the caller")
		require.Contains(t, buf.String(), "facts_source=request")
	}

	// Mixed workflow chain (observed + local sub-call) lowers score below 100 and marks per-receipt facts_source.
	// Workflow VC itself lists only control-plane-stored receipts.
	chain, err := vcSvc.GetWorkflowVCChain("wf-facts-1")
	require.NoError(t, err)
	require.Equal(t, []string{observedVC.VCID}, chain.WorkflowVC.ComponentVCs)
	require.Equal(t, 1, chain.WorkflowVC.TotalSteps)
	chainBytes, err := json.Marshal(chain)
	require.NoError(t, err)
	chainRes := VerifyProvenanceJSON(chainBytes, VerifyOptions{TrustedIssuers: []string{realCPDID}})
	require.True(t, chainRes.Valid)
	require.True(t, chainRes.CallerReportedFacts)
	require.Less(t, chainRes.Comprehensive.OverallScore, 100.0)
	require.Contains(t, chainRes.Message, "includes facts reported by the caller")

	// checkComponentVCConsistency excludes request-sourced receipts, rejects duplicates,
	// rejects missing stored receipts, and handles empty/malformed documents safely.
	v := &EnhancedVCVerifier{}
	require.True(t, v.checkComponentVCConsistency(
		types.WorkflowVC{ComponentVCs: []string{observedVC.VCID}},
		[]types.ExecutionVC{*observedVC, *reqVC},
	))
	require.False(t, v.checkComponentVCConsistency(
		types.WorkflowVC{ComponentVCs: []string{observedVC.VCID, reqVC.VCID}},
		[]types.ExecutionVC{*observedVC, *reqVC},
	))
	require.False(t, v.checkComponentVCConsistency(
		types.WorkflowVC{ComponentVCs: []string{observedVC.VCID, observedVC.VCID}},
		[]types.ExecutionVC{*observedVC, {VCID: "vc-second-stored", VCDocument: []byte(`{invalid`)}},
	))
	require.False(t, v.checkComponentVCConsistency(
		types.WorkflowVC{ComponentVCs: []string{"vc-other"}},
		[]types.ExecutionVC{*observedVC},
	))
	require.False(t, isCallerReportedExecutionVC(types.ExecutionVC{}))
	require.False(t, isCallerReportedExecutionVC(types.ExecutionVC{VCDocument: []byte(`{invalid`)}))

	// Unspecified/legacy receipt without facts_source or issuer_type reports facts_source="unspecified".
	require.Equal(t, "facts_source=unspecified", formatFactsSourceLabel(ComponentVerification{}))
	legacyDoc := types.VCDocument{}
	require.Equal(t, "unspecified", extractFactsSource(legacyDoc))

	// Unpinned caller-reported receipt and mixed chain remain valid with both caller-reported and unpinned warnings.
	unpinnedReq := VerifyProvenanceJSON(reqVC.VCDocument, VerifyOptions{})
	require.True(t, unpinnedReq.Valid)
	require.True(t, unpinnedReq.SignatureValid)
	require.False(t, unpinnedReq.IssuerTrusted)
	require.True(t, unpinnedReq.CallerReportedFacts)
	require.Contains(t, unpinnedReq.Message, "facts reported by the caller")
	require.Contains(t, unpinnedReq.Message, "issuer not pinned")
	require.Contains(t, unpinnedReq.Warnings, unpinnedIssuerWarning)

	unpinnedChain := VerifyProvenanceJSON(chainBytes, VerifyOptions{})
	require.True(t, unpinnedChain.Valid)
	require.True(t, unpinnedChain.SignatureValid)
	require.False(t, unpinnedChain.IssuerTrusted)
	require.True(t, unpinnedChain.CallerReportedFacts)
	require.Contains(t, unpinnedChain.Message, "includes facts reported by the caller")
	require.Contains(t, unpinnedChain.Message, "issuer not pinned")
	require.Contains(t, unpinnedChain.Warnings, unpinnedIssuerWarning)
}

func TestCLI_OfflineVerifyWorkflowChainExitCodesAndPinning(t *testing.T) {
	ls, _, vcSvc, realCPDID := setupRealControlPlaneForCLITest(t)
	ctx := context.Background()

	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:        "cli-exit-agent",
		BaseURL:   "http://127.0.0.1:9551",
		Reasoners: []types.ReasonerDefinition{{ID: "attest_event"}},
	}))
	now := time.Now().UTC().Truncate(time.Second)
	require.NoError(t, ls.CreateExecutionRecord(ctx, &types.Execution{
		ExecutionID:   "exec-cli-exit-1",
		RunID:         "wf-cli-exit-1",
		AgentNodeID:   "cli-exit-agent",
		ReasonerID:    "attest_event",
		NodeID:        "cli-exit-agent",
		Status:        types.ExecutionStatusSucceeded,
		InputPayload:  json.RawMessage(`{"event_type":"vc_cli_test"}`),
		ResultPayload: json.RawMessage(`{"fingerprint":"vc_cli_test"}`),
		StartedAt:     now,
		CompletedAt:   &now,
	}))
	_, err := vcSvc.IssueExecutionReceipt(ctx, "exec-cli-exit-1")
	require.NoError(t, err)

	chain, err := vcSvc.GetWorkflowVCChain("wf-cli-exit-1")
	require.NoError(t, err)
	chainBytes, err := json.MarshalIndent(chain, "", "  ")
	require.NoError(t, err)

	otherPub, _, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err)
	otherDID := "did:key:z" + base64.RawURLEncoding.EncodeToString(append([]byte{0xed, 0x01}, otherPub...))

	tmpDir := t.TempDir()
	chainPath := filepath.Join(tmpDir, "wf-cli-exit-1-vc-chain.json")
	require.NoError(t, os.WriteFile(chainPath, chainBytes, 0o600))

	origExit := vcExitFunc
	defer func() { vcExitFunc = origExit }()

	runCLI := func(args ...string) (int, string) {
		exitCode := 0
		vcExitFunc = func(code int) { exitCode = code }
		cmd := NewVCVerifyCommand()
		cmd.SetArgs(args)
		out := captureOutput(t, func() {
			require.NoError(t, cmd.Execute())
		})
		return exitCode, out
	}

	// 1. Offline verify without --issuer mirrors test_vc_cli_verifies_workflow_chain:
	// exits 0, valid=true, signature_valid=true, issuer_trusted=false, warning present.
	code, out := runCLI(chainPath)
	require.Equal(t, 0, code, "unpinned `af vc verify` must exit 0 for intact chain")
	var unpinnedPayload VCVerificationResult
	require.NoError(t, json.Unmarshal([]byte(out), &unpinnedPayload))
	require.True(t, unpinnedPayload.Valid)
	require.True(t, unpinnedPayload.SignatureValid)
	require.False(t, unpinnedPayload.IssuerTrusted)
	require.Empty(t, unpinnedPayload.Error)
	require.Equal(t, "wf-cli-exit-1", unpinnedPayload.WorkflowID)
	require.Equal(t, 1, unpinnedPayload.Summary.TotalComponents)
	require.Equal(t, unpinnedPayload.Summary.TotalComponents, unpinnedPayload.Summary.ValidComponents)
	require.Contains(t, unpinnedPayload.Warnings, unpinnedIssuerWarning)
	require.NotNil(t, unpinnedPayload.Comprehensive)
	require.NotEmpty(t, unpinnedPayload.Comprehensive.Warnings)

	// Pretty format also exits 0 and surfaces the unpinned-issuer warning.
	prettyCode, prettyOut := runCLI("--format", "pretty", chainPath)
	require.Equal(t, 0, prettyCode)
	require.Contains(t, prettyOut, "VALID")
	require.Contains(t, prettyOut, "Issuer Trusted: false")
	require.Contains(t, prettyOut, "Warning: "+unpinnedIssuerWarning)

	// 2. --issuer <right DID>: exits 0, valid=true, issuer_trusted=true, no warnings.
	rightCode, rightOut := runCLI("--issuer", realCPDID, chainPath)
	require.Equal(t, 0, rightCode)
	var rightPayload VCVerificationResult
	require.NoError(t, json.Unmarshal([]byte(rightOut), &rightPayload))
	require.True(t, rightPayload.Valid)
	require.True(t, rightPayload.SignatureValid)
	require.True(t, rightPayload.IssuerTrusted)
	require.Empty(t, rightPayload.Warnings)
	require.Equal(t, 100.0, rightPayload.Comprehensive.OverallScore)

	// 3. --issuer <other DID>: exits 1, valid=false, issuer_trusted=false, specific error.
	wrongCode, wrongOut := runCLI("--issuer", otherDID, chainPath)
	require.Equal(t, 1, wrongCode, "`af vc verify --issuer <other>` must exit 1")
	var wrongPayload VCVerificationResult
	require.NoError(t, json.Unmarshal([]byte(wrongOut), &wrongPayload))
	require.False(t, wrongPayload.Valid)
	require.True(t, wrongPayload.SignatureValid)
	require.False(t, wrongPayload.IssuerTrusted)
	require.Contains(t, wrongPayload.Error, "issuer not trusted: pinned "+otherDID+", receipt signed by "+realCPDID)

	// 4. Tampered execution VC verified without --issuer: exits 1, valid=false.
	var execTampered map[string]any
	require.NoError(t, json.Unmarshal(chainBytes, &execTampered))
	compVCs := execTampered["component_vcs"].([]any)
	comp0 := compVCs[0].(map[string]any)
	compDoc := comp0["vc_document"].(map[string]any)
	compDoc["credentialSubject"].(map[string]any)["execution"].(map[string]any)["status"] = "tampered"
	execTamperedBytes, err := json.Marshal(execTampered)
	require.NoError(t, err)
	execTamperedPath := filepath.Join(tmpDir, "exec-tampered.json")
	require.NoError(t, os.WriteFile(execTamperedPath, execTamperedBytes, 0o600))

	execTamperedCode, execTamperedOut := runCLI(execTamperedPath)
	require.Equal(t, 1, execTamperedCode, "tampered execution VC must exit 1 even without --issuer")
	var execTamperedPayload VCVerificationResult
	require.NoError(t, json.Unmarshal([]byte(execTamperedOut), &execTamperedPayload))
	require.False(t, execTamperedPayload.Valid)

	// 5. Tampered workflow VC verified without --issuer: exits 1, valid=false.
	var wfTampered map[string]any
	require.NoError(t, json.Unmarshal(chainBytes, &wfTampered))
	wfDoc := wfTampered["workflow_vc"].(map[string]any)["vc_document"].(map[string]any)
	wfDoc["credentialSubject"].(map[string]any)["status"] = "tampered"
	wfTamperedBytes, err := json.Marshal(wfTampered)
	require.NoError(t, err)
	wfTamperedPath := filepath.Join(tmpDir, "wf-tampered.json")
	require.NoError(t, os.WriteFile(wfTamperedPath, wfTamperedBytes, 0o600))

	wfTamperedCode, wfTamperedOut := runCLI(wfTamperedPath)
	require.Equal(t, 1, wfTamperedCode, "tampered workflow VC must exit 1 even without --issuer")
	var wfTamperedPayload VCVerificationResult
	require.NoError(t, json.Unmarshal([]byte(wfTamperedOut), &wfTamperedPayload))
	require.False(t, wfTamperedPayload.Valid)

	// 6. Unpinned workflow VC with valid signature but inconsistent component list fails cleanly
	// without promoting the issuer_not_pinned warning into CriticalIssues.
	inconsistentChain := *chain
	inconsistentChain.WorkflowVC.ComponentVCs = []string{"vc-missing"}
	inconsistentBytes, err := json.Marshal(inconsistentChain)
	require.NoError(t, err)
	inconsistentRes := VerifyProvenanceJSON(inconsistentBytes, VerifyOptions{})
	require.False(t, inconsistentRes.Valid)
	require.NotNil(t, inconsistentRes.Comprehensive)
	for _, issue := range inconsistentRes.Comprehensive.CriticalIssues {
		require.NotEqual(t, "issuer_not_pinned", issue.Type)
	}
}
