package handlers

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestHandleVerifyAuditBundle_RejectsRemoteResolutionParams(t *testing.T) {
	gin.SetMode(gin.TestMode)

	router := gin.New()
	router.POST("/verify", HandleVerifyAuditBundle)

	req := httptest.NewRequest(
		http.MethodPost,
		"/verify?resolve_web=true&did_resolver=https://resolver.example",
		strings.NewReader(`{"workflow_id":"wf-1","workflow_vc":{"workflow_id":"wf-1"}}`),
	)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()

	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400, got %d body=%s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "remote DID resolution is only supported in the CLI") {
		t.Fatalf("unexpected body: %s", rec.Body.String())
	}
}

type cpOnlyDIDProvider struct{ did string }

func (p cpOnlyDIDProvider) GetControlPlaneIssuerDID() (string, error) { return p.did, nil }

type storedFullWorkflowVC struct {
	info *types.WorkflowVCInfo
	doc  json.RawMessage
	sig  string
}

type workflowVCFullStore struct {
	auditExecutionVCStore
	auditExecutionVCListStore
	workflows map[string]storedFullWorkflowVC
}

func (s *workflowVCFullStore) GetWorkflowVC(_ context.Context, workflowVCID string) (*types.WorkflowVCInfo, error) {
	rec, ok := s.workflows[workflowVCID]
	if !ok {
		return nil, http.ErrNoCookie
	}
	return rec.info, nil
}

func (s *workflowVCFullStore) GetFullWorkflowVC(workflowVCID string) (json.RawMessage, string, error) {
	rec, ok := s.workflows[workflowVCID]
	if !ok {
		return nil, "", http.ErrNoCookie
	}
	return rec.doc, rec.sig, nil
}

func TestBuildServerAuditTrustOptions_Branches(t *testing.T) {
	ls, didSvc, _, issuer := setupHandlerReceiptEnv(t)
	issuer.Stop()
	ctx := context.Background()

	// Nil DID service returns no trust anchors.
	issuers, fn, wfFn := buildServerAuditTrustOptions(ctx, nil, ls)
	require.Nil(t, issuers)
	require.Nil(t, fn)
	require.Nil(t, wfFn)

	// Minimal provider exposing only GetControlPlaneIssuerDID with nil store returns its root DID and nil dynamic checkers.
	issuers, fn, wfFn = buildServerAuditTrustOptions(ctx, cpOnlyDIDProvider{did: "did:key:cp-stub"}, nil)
	require.Equal(t, []string{"did:key:cp-stub"}, issuers)
	require.Nil(t, fn)
	require.Nil(t, wfFn)

	reg, err := didSvc.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "audit-trust-agent",
		Reasoners:   []types.ReasonerDefinition{{ID: "step"}},
		Skills:      []types.SkillDefinition{{ID: "skill-1"}},
	})
	require.NoError(t, err)
	agentDID := reg.IdentityPackage.AgentDID.DID
	reasonerDID := reg.IdentityPackage.ReasonerDIDs["step"].DID

	// Real LocalStorage now implements auditWorkflowVCStore (GetFullWorkflowVC + ListWorkflowVCs):
	// test exact-match, near-copy, legacy metadata-only fail-closed, and bare-ID lookup directly against it.
	_, _, localWFFn := buildServerAuditTrustOptions(ctx, didSvc, ls)
	require.NotNil(t, localWFFn)

	nowLocal := time.Now().UTC().Truncate(time.Second)
	localWFDocStruct := types.WorkflowVCDocument{
		ID:     "urn:agentfield:workflow-vc:wvc-real-doc-id",
		Issuer: agentDID,
		CredentialSubject: types.WorkflowVCCredentialSubject{
			WorkflowID:     "wf-real-local-1",
			ComponentVCIDs: []string{"vc-real-1", "vc-real-2"},
		},
		Proof: types.VCProof{Created: nowLocal.Format(time.RFC3339), ProofValue: "wfsig-real-local-1"},
	}
	localWFDocBytes, err := json.Marshal(localWFDocStruct)
	require.NoError(t, err)
	require.NoError(t, ls.StoreWorkflowVCRecord(ctx, &types.WorkflowVC{
		WorkflowVCID:   "wvc-real-db-id",
		WorkflowID:     "wf-real-local-1",
		SessionID:      "sess-real-1",
		ComponentVCs:   []string{"vc-real-1", "vc-real-2"},
		Status:         "succeeded",
		StartTime:      nowLocal,
		TotalSteps:     2,
		CompletedSteps: 2,
		IssuerDID:      agentDID,
		VCDocument:     localWFDocBytes,
		Signature:      "wfsig-real-local-1",
	}))

	// Exact match via DB ID on real LocalStorage -> trusted.
	require.True(t, localWFFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-real-db-id",
		WorkflowID:   "wf-real-local-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-real-local-1",
		ComponentVCs: []string{"vc-real-1", "vc-real-2"},
		VCDocument:   localWFDocBytes,
	}))
	// Exact match via ListWorkflowVCs fallback when submitted ID is the document ID (distinct from DB ID) -> trusted.
	require.True(t, localWFFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: localWFDocStruct.ID,
		WorkflowID:   "wf-real-local-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-real-local-1",
		ComponentVCs: []string{"vc-real-1", "vc-real-2"},
		VCDocument:   localWFDocBytes,
	}))
	// Truncated copy (dropping vc-real-2) on real LocalStorage -> untrusted.
	require.False(t, localWFFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-real-db-id",
		WorkflowID:   "wf-real-local-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-real-local-1",
		ComponentVCs: []string{"vc-real-1"},
		VCDocument:   localWFDocBytes,
	}))
	// Legacy metadata-only row on real LocalStorage fails closed.
	require.NoError(t, ls.StoreWorkflowVC(ctx, "wvc-legacy-no-doc", "wf-legacy-no-doc", "sess-leg", []string{"vc-leg-1"}, "succeeded", &nowLocal, &nowLocal, 1, 1, "", 0))
	legDocBytes, err := json.Marshal(types.WorkflowVCDocument{
		ID:     "urn:agentfield:workflow-vc:wvc-legacy-no-doc",
		Issuer: agentDID,
		CredentialSubject: types.WorkflowVCCredentialSubject{
			WorkflowID:     "wf-legacy-no-doc",
			ComponentVCIDs: []string{"vc-leg-1"},
		},
		Proof: types.VCProof{Created: nowLocal.Format(time.RFC3339), ProofValue: "wfsig-leg"},
	})
	require.NoError(t, err)
	require.False(t, localWFFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-legacy-no-doc",
		WorkflowID:   "wf-legacy-no-doc",
		IssuerDID:    agentDID,
		Signature:    "wfsig-leg",
		ComponentVCs: []string{"vc-leg-1"},
		VCDocument:   legDocBytes,
	}))

	wfFullStore := &workflowVCFullStore{
		auditExecutionVCStore:     ls,
		auditExecutionVCListStore: ls,
		workflows:                 make(map[string]storedFullWorkflowVC),
	}
	trustedCP, trustFn, wfTrustFn := buildServerAuditTrustOptions(ctx, didSvc, wfFullStore)
	require.NotEmpty(t, trustedCP)
	require.NotNil(t, trustFn)
	require.NotNil(t, wfTrustFn)

	// Nil inputs and invalid JSON are never trusted.
	require.False(t, trustFn(agentDID, nil))
	require.False(t, trustFn(agentDID, &types.ExecutionVC{VCDocument: json.RawMessage(`not-json`)}))
	require.False(t, wfTrustFn(agentDID, nil))
	require.False(t, wfTrustFn("", &types.WorkflowVC{}))
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{VCDocument: json.RawMessage(`not-json`)}))

	// Store an exact old receipt where DB vc_id differs from vcDoc.ID (bare-doc lookup coverage).
	now := time.Now().UTC().Truncate(time.Second)
	doc := types.VCDocument{
		ID:           "urn:agentfield:vc:vc-doc-uuid-1",
		Issuer:       agentDID,
		IssuanceDate: now.Format(time.RFC3339),
		CredentialSubject: types.VCCredentialSubject{
			ExecutionID: "exec-stored-bare-1",
			WorkflowID:  "wf-stored-bare-1",
			Target:      types.VCTarget{DID: reasonerDID, AgentNodeDID: agentDID},
		},
		Proof: types.VCProof{Created: now.Format(time.RFC3339), ProofValue: "sig-stored-bare-1"},
	}
	docBytes, err := json.Marshal(doc)
	require.NoError(t, err)
	require.NoError(t, ls.StoreExecutionVC(
		ctx, "vc-db-uuid-1", "exec-stored-bare-1", "wf-stored-bare-1", "",
		agentDID, reasonerDID, agentDID, "in", "out", "succeeded",
		docBytes, "sig-stored-bare-1", "", int64(len(docBytes)),
	))

	// Unstored receipt (even naming the agent as target) is untrusted.
	unstoredDoc := doc
	unstoredDoc.ID = "urn:agentfield:vc:vc-unstored"
	unstoredDoc.CredentialSubject.ExecutionID = "exec-unstored"
	unstoredBytes, err := json.Marshal(unstoredDoc)
	require.NoError(t, err)
	require.False(t, trustFn(agentDID, &types.ExecutionVC{
		VCID:        "vc-unstored",
		ExecutionID: "exec-unstored",
		Signature:   "sig-stored-bare-1",
		VCDocument:  unstoredBytes,
	}))

	// Signature mismatch or missing signature is untrusted.
	require.False(t, trustFn(agentDID, &types.ExecutionVC{
		VCID:        "vc-db-uuid-1",
		ExecutionID: "exec-stored-bare-1",
		Signature:   "sig-wrong",
		VCDocument:  docBytes,
	}))
	noSigDoc := doc
	noSigDoc.Proof.ProofValue = ""
	noSigBytes, err := json.Marshal(noSigDoc)
	require.NoError(t, err)
	require.False(t, trustFn(agentDID, &types.ExecutionVC{
		VCID:        "vc-db-uuid-1",
		ExecutionID: "exec-stored-bare-1",
		VCDocument:  noSigBytes,
	}))

	// Exact stored match via bare vcDoc.ID (separate DB vc_id) is trusted.
	require.True(t, trustFn(agentDID, &types.ExecutionVC{
		VCID:        doc.ID,
		ExecutionID: "exec-stored-bare-1",
		Signature:   "sig-stored-bare-1",
		VCDocument:  docBytes,
	}))

	// Exact stored match via DB vc_id is trusted.
	require.True(t, trustFn(agentDID, &types.ExecutionVC{
		VCID:        "vc-db-uuid-1",
		ExecutionID: "exec-stored-bare-1",
		Signature:   "sig-stored-bare-1",
		VCDocument:  docBytes,
	}))

	// L1: whole-document digest catches near-copies with identical vc_id, issuer, and signature:
	// 1. extra unknown top-level field
	var rawMap map[string]any
	require.NoError(t, json.Unmarshal(docBytes, &rawMap))
	rawMap["extra_field"] = "tampered"
	extraFieldBytes, err := json.Marshal(rawMap)
	require.NoError(t, err)
	require.False(t, trustFn(agentDID, &types.ExecutionVC{
		VCID:        "vc-db-uuid-1",
		ExecutionID: "exec-stored-bare-1",
		Signature:   "sig-stored-bare-1",
		VCDocument:  extraFieldBytes,
	}), "near-copy execution VC with extra field must fail digest check")

	// 2. changed unsigned proof.created field
	changedCreatedDoc := doc
	changedCreatedDoc.Proof.Created = "2099-01-01T00:00:00Z"
	changedCreatedBytes, err := json.Marshal(changedCreatedDoc)
	require.NoError(t, err)
	require.False(t, trustFn(agentDID, &types.ExecutionVC{
		VCID:        "vc-db-uuid-1",
		ExecutionID: "exec-stored-bare-1",
		Signature:   "sig-stored-bare-1",
		VCDocument:  changedCreatedBytes,
	}), "near-copy execution VC with altered proof.created must fail digest check")

	// M3: workflow VCs must match the exact stored VC (id, issuer, signature, whole-document hash).
	wfDocStruct := types.WorkflowVCDocument{
		ID:     "urn:agentfield:workflow-vc:wvc-stored-1",
		Issuer: agentDID,
		CredentialSubject: types.WorkflowVCCredentialSubject{
			WorkflowID:     "wf-stored-bare-1",
			ComponentVCIDs: []string{"vc-db-uuid-1"},
		},
		Proof: types.VCProof{Created: now.Format(time.RFC3339), ProofValue: "wfsig-stored-1"},
	}
	validWFDoc, err := json.Marshal(wfDocStruct)
	require.NoError(t, err)

	// Unstored workflow VC is untrusted even though agentDID has a trusted stored execution VC in wf-stored-bare-1.
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   validWFDoc,
	}))
	require.False(t, localWFFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   validWFDoc,
	}))

	// Store the exact workflow VC in wfFullStore -> exact match (compact and pretty-printed) is trusted.
	wfFullStore.workflows["wvc-stored-1"] = storedFullWorkflowVC{
		info: &types.WorkflowVCInfo{
			WorkflowVCID:   "wvc-stored-1",
			WorkflowID:     "wf-stored-bare-1",
			ComponentVCIDs: []string{"vc-db-uuid-1"},
		},
		doc: validWFDoc,
		sig: "wfsig-stored-1",
	}
	require.True(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   validWFDoc,
	}))

	// Pretty-printed exact same workflow VC document keeps identical canonical JSON digest -> trusted.
	var prettyWFDoc map[string]any
	require.NoError(t, json.Unmarshal(validWFDoc, &prettyWFDoc))
	prettyWFBytes, err := json.MarshalIndent(prettyWFDoc, "", "  ")
	require.NoError(t, err)
	require.True(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "urn:agentfield:workflow-vc:wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   prettyWFBytes,
	}))

	// Near-copy workflow VC (changed proof.created / extra field) fails whole-document digest check.
	wfAltered := wfDocStruct
	wfAltered.Proof.Created = "2099-01-01T00:00:00Z"
	wfAlteredBytes, err := json.Marshal(wfAltered)
	require.NoError(t, err)
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   wfAlteredBytes,
	}), "near-copy workflow VC with altered proof.created must fail digest check")

	// Mismatched issuer, mismatched workflow, mismatched signature, or mismatched components fail.
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    "did:key:other",
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   validWFDoc,
	}))
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-other",
		IssuerDID:    agentDID,
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   validWFDoc,
	}))
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-wrong",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   validWFDoc,
	}))
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-wrong"},
		VCDocument:   validWFDoc,
	}))

	// L1: empty component_vc_ids MUST be rejected even if stored identically in the store.
	emptyCompDocStruct := types.WorkflowVCDocument{
		ID:     "urn:agentfield:workflow-vc:wvc-empty-comp",
		Issuer: agentDID,
		CredentialSubject: types.WorkflowVCCredentialSubject{
			WorkflowID:     "wf-stored-bare-1",
			ComponentVCIDs: []string{},
		},
		Proof: types.VCProof{Created: now.Format(time.RFC3339), ProofValue: "wfsig-empty"},
	}
	emptyCompBytes, err := json.Marshal(emptyCompDocStruct)
	require.NoError(t, err)
	wfFullStore.workflows["wvc-empty-comp"] = storedFullWorkflowVC{
		info: &types.WorkflowVCInfo{
			WorkflowVCID:   "wvc-empty-comp",
			WorkflowID:     "wf-stored-bare-1",
			ComponentVCIDs: []string{},
		},
		doc: emptyCompBytes,
		sig: "wfsig-empty",
	}
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-empty-comp",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-empty",
		ComponentVCs: []string{},
		VCDocument:   emptyCompBytes,
	}), "workflow VC with empty component_vc_ids must be rejected")

	// canonicalJSONDigest rejects trailing garbage and sameStringSet handles length/content mismatches.
	_, ok := canonicalJSONDigest([]byte(`{"a":1}{"b":2}`))
	require.False(t, ok)
	require.False(t, sameStringSet([]string{"a"}, []string{"a", "b"}))
	require.False(t, sameStringSet([]string{"a", "a"}, []string{"a", "b"}))
	require.True(t, sameStringSet([]string{"a", "b"}, []string{"b", "a"}))

	// Additional defensive branches on execTrustFn and matchStoredWorkflowVC:
	// 1. Receipt claiming issuer_type=control_plane is never accepted under legacy execTrustFn.
	cpClaimDoc := doc
	cpClaimDoc.CredentialSubject.Audit.Metadata = map[string]interface{}{"issuer_type": "control_plane"}
	cpClaimBytes, err := json.Marshal(cpClaimDoc)
	require.NoError(t, err)
	require.False(t, trustFn(agentDID, &types.ExecutionVC{
		VCID:        "vc-db-uuid-1",
		ExecutionID: "exec-stored-bare-1",
		Signature:   "sig-stored-bare-1",
		VCDocument:  cpClaimBytes,
	}))

	// 2. matchStoredWorkflowVC defensive checks: nil inputs, doc issuer mismatch, empty proofValue,
	// trailing JSON garbage, and corrupted/mismatched stored rows.
	require.False(t, matchStoredWorkflowVC(ctx, nil, nil, agentDID, &types.WorkflowVC{}, &wfDocStruct))
	require.False(t, matchStoredWorkflowVC(ctx, wfFullStore, nil, "did:key:mismatch", &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   validWFDoc,
	}, &wfDocStruct))

	noSigWF := wfDocStruct
	noSigWF.Proof.ProofValue = ""
	noSigWFBytes, err := json.Marshal(noSigWF)
	require.NoError(t, err)
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   noSigWFBytes,
	}))

	// Trailing garbage on VCDocument rejected by canonicalJSONDigest.
	require.False(t, matchStoredWorkflowVC(ctx, wfFullStore, nil, agentDID, &types.WorkflowVC{
		WorkflowVCID: "wvc-stored-1",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   append(append([]byte{}, validWFDoc...), []byte(`{"extra":1}`)...),
	}, &wfDocStruct))

	// Stored row mismatches: wrong workflow ID, wrong components, wrong signature, invalid stored JSON,
	// wrong stored issuer, wrong stored doc ID, wrong envelope WorkflowVCID, empty WorkflowVCID candidate.
	wfFullStore.workflows["wvc-bad-wf"] = storedFullWorkflowVC{
		info: &types.WorkflowVCInfo{WorkflowVCID: "wvc-bad-wf", WorkflowID: "wf-different", ComponentVCIDs: []string{"vc-db-uuid-1"}},
		doc:  validWFDoc, sig: "wfsig-stored-1",
	}
	wfFullStore.workflows["wvc-bad-comps"] = storedFullWorkflowVC{
		info: &types.WorkflowVCInfo{WorkflowVCID: "wvc-bad-comps", WorkflowID: "wf-stored-bare-1", ComponentVCIDs: []string{"vc-other"}},
		doc:  validWFDoc, sig: "wfsig-stored-1",
	}
	wfFullStore.workflows["wvc-bad-sig"] = storedFullWorkflowVC{
		info: &types.WorkflowVCInfo{WorkflowVCID: "wvc-bad-sig", WorkflowID: "wf-stored-bare-1", ComponentVCIDs: []string{"vc-db-uuid-1"}},
		doc:  validWFDoc, sig: "wfsig-stored-mismatch",
	}
	wfFullStore.workflows["wvc-bad-json"] = storedFullWorkflowVC{
		info: &types.WorkflowVCInfo{WorkflowVCID: "wvc-bad-json", WorkflowID: "wf-stored-bare-1", ComponentVCIDs: []string{"vc-db-uuid-1"}},
		doc:  json.RawMessage(`not-json`), sig: "wfsig-stored-1",
	}
	otherIssuerDoc := wfDocStruct
	otherIssuerDoc.Issuer = "did:key:someone-else"
	otherIssuerBytes, _ := json.Marshal(otherIssuerDoc)
	wfFullStore.workflows["wvc-bad-issuer"] = storedFullWorkflowVC{
		info: &types.WorkflowVCInfo{WorkflowVCID: "wvc-bad-issuer", WorkflowID: "wf-stored-bare-1", ComponentVCIDs: []string{"vc-db-uuid-1"}},
		doc:  otherIssuerBytes, sig: "wfsig-stored-1",
	}
	otherIDDoc := wfDocStruct
	otherIDDoc.ID = "urn:agentfield:workflow-vc:different-id"
	otherIDBytes, _ := json.Marshal(otherIDDoc)
	wfFullStore.workflows["wvc-bad-id"] = storedFullWorkflowVC{
		info: &types.WorkflowVCInfo{WorkflowVCID: "wvc-bad-id", WorkflowID: "wf-stored-bare-1", ComponentVCIDs: []string{"vc-db-uuid-1"}},
		doc:  otherIDBytes, sig: "wfsig-stored-1",
	}
	for _, badID := range []string{"wvc-bad-wf", "wvc-bad-comps", "wvc-bad-sig", "wvc-bad-json", "wvc-bad-issuer", "wvc-bad-id"} {
		require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
			WorkflowVCID: badID,
			WorkflowID:   "wf-stored-bare-1",
			IssuerDID:    agentDID,
			Signature:    "wfsig-stored-1",
			ComponentVCs: []string{"vc-db-uuid-1"},
			VCDocument:   validWFDoc,
		}), badID)
	}
	// Empty WorkflowVCID falls back to submittedDoc.ID, and mismatched WorkflowVCID is rejected.
	require.False(t, wfTrustFn(agentDID, &types.WorkflowVC{
		WorkflowVCID: "",
		WorkflowID:   "wf-stored-bare-1",
		IssuerDID:    agentDID,
		Signature:    "wfsig-stored-1",
		ComponentVCs: []string{"vc-db-uuid-1"},
		VCDocument:   validWFDoc,
	}))
}
