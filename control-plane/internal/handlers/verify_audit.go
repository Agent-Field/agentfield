package handlers

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"

	afcli "github.com/Agent-Field/agentfield/control-plane/internal/cli"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

type auditTrustDIDService interface {
	ListTrustedControlPlaneDIDs() []string
}

type controlPlaneIssuerDIDProvider interface {
	GetControlPlaneIssuerDID() (string, error)
}

type auditExecutionVCStore interface {
	GetExecutionVC(ctx context.Context, vcID string) (*types.ExecutionVCInfo, error)
	GetFullExecutionVC(vcID string) (json.RawMessage, string, error)
}

type auditExecutionVCListStore interface {
	ListExecutionVCs(ctx context.Context, filters types.VCFilters) ([]*types.ExecutionVCInfo, error)
}

type auditWorkflowVCStore interface {
	GetWorkflowVC(ctx context.Context, workflowVCID string) (*types.WorkflowVCInfo, error)
	GetFullWorkflowVC(workflowVCID string) (json.RawMessage, string, error)
}

type auditWorkflowVCListStore interface {
	ListWorkflowVCs(ctx context.Context, workflowID string) ([]*types.WorkflowVCInfo, error)
}

// HandleVerifyAuditBundle reads, validates, and verifies an exported provenance JSON body
// without server trust anchors (for standalone callers/tests).
func HandleVerifyAuditBundle(c *gin.Context) {
	HandleVerifyAuditBundleWithTrust(c, nil, nil)
}

// HandleVerifyAuditBundleWithTrust reads, validates, and verifies an exported provenance JSON body.
// Shared by both the public API and UI handlers. It trusts this control plane's own DID(s) by
// signature, and trusts stored non-control-plane execution VCs (or any explicitly stored workflow VC)
// only when the control plane's own store holds that exact VC (same id, issuer, signature, and
// whole-document hash). Exports made before this version did not persist a workflow VC document,
// so their non-control-plane workflow summary is reported as untrusted while their per-step
// receipts are still checked.
func HandleVerifyAuditBundleWithTrust(c *gin.Context, didSvc any, execStore ExecutionRecordReader) {
	c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, afcli.MaxVerifyAuditBodyBytes)
	body, err := io.ReadAll(c.Request.Body)
	if err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			c.JSON(http.StatusRequestEntityTooLarge, gin.H{"error": "request body too large", "max_bytes": afcli.MaxVerifyAuditBodyBytes})
		} else {
			c.JSON(http.StatusBadRequest, gin.H{"error": "failed to read request body"})
		}
		return
	}
	if len(body) == 0 {
		c.JSON(http.StatusBadRequest, gin.H{"error": "empty body"})
		return
	}
	if c.Query("resolve_web") == "true" || c.Query("did_resolver") != "" {
		c.JSON(http.StatusBadRequest, gin.H{
			"error": "remote DID resolution is only supported in the CLI; upload a bundle with embedded DID data for HTTP verification",
		})
		return
	}
	trustedIssuers, trustFn, workflowTrustFn := buildServerAuditTrustOptions(c.Request.Context(), didSvc, execStore)
	opts := afcli.VerifyOptions{
		OutputFormat:              "json",
		Verbose:                   c.Query("verbose") == "true",
		TrustedIssuers:            trustedIssuers,
		TrustedIssuerFunc:         trustFn,
		TrustedWorkflowIssuerFunc: workflowTrustFn,
		ServerMode:                true,
	}
	result := afcli.VerifyProvenanceJSON(body, opts)
	if !result.FormatValid {
		c.JSON(http.StatusUnprocessableEntity, result)
		return
	}
	c.JSON(http.StatusOK, result)
}

func buildServerAuditTrustOptions(
	ctx context.Context,
	didSvc any,
	store any,
) (
	[]string,
	func(issuerDID string, execVC *types.ExecutionVC) bool,
	func(issuerDID string, workflowVC *types.WorkflowVC) bool,
) {
	if didSvc == nil {
		return nil, nil, nil
	}

	var trustedControlPlane []string
	if trustSvc, ok := didSvc.(auditTrustDIDService); ok {
		trustedControlPlane = trustSvc.ListTrustedControlPlaneDIDs()
	} else if cpProvider, ok := didSvc.(controlPlaneIssuerDIDProvider); ok {
		if cpDID, err := cpProvider.GetControlPlaneIssuerDID(); err == nil && strings.TrimSpace(cpDID) != "" {
			trustedControlPlane = []string{strings.TrimSpace(cpDID)}
		}
	}

	vcStore, hasVCStore := store.(auditExecutionVCStore)
	wfStore, hasWFStore := store.(auditWorkflowVCStore)
	if (!hasVCStore || vcStore == nil) && (!hasWFStore || wfStore == nil) {
		return trustedControlPlane, nil, nil
	}
	vcListStore, _ := store.(auditExecutionVCListStore)
	wfListStore, _ := store.(auditWorkflowVCListStore)

	var execTrustFn func(issuerDID string, execVC *types.ExecutionVC) bool
	if hasVCStore && vcStore != nil {
		execTrustFn = func(issuerDID string, execVC *types.ExecutionVC) bool {
			if execVC == nil {
				return false
			}
			var doc types.VCDocument
			if err := json.Unmarshal(execVC.VCDocument, &doc); err != nil {
				return false
			}
			// Receipts claiming control_plane issuance must be signed by a trusted control-plane DID,
			// never accepted under the legacy stored-receipt exception.
			if issuerType, _ := doc.CredentialSubject.Audit.Metadata["issuer_type"].(string); issuerType == "control_plane" {
				return false
			}

			_, matched := matchStoredExecutionVC(ctx, vcStore, vcListStore, issuerDID, execVC, &doc)
			return matched
		}
	}

	workflowTrustFn := func(issuerDID string, workflowVC *types.WorkflowVC) bool {
		if workflowVC == nil || wfStore == nil {
			return false
		}
		var wfDoc types.WorkflowVCDocument
		if err := json.Unmarshal(workflowVC.VCDocument, &wfDoc); err != nil {
			return false
		}
		return matchStoredWorkflowVC(ctx, wfStore, wfListStore, issuerDID, workflowVC, &wfDoc)
	}

	return trustedControlPlane, execTrustFn, workflowTrustFn
}

func matchStoredWorkflowVC(
	ctx context.Context,
	wfStore auditWorkflowVCStore,
	wfListStore auditWorkflowVCListStore,
	issuerDID string,
	workflowVC *types.WorkflowVC,
	submittedDoc *types.WorkflowVCDocument,
) bool {
	issuerDID = strings.TrimSpace(issuerDID)
	if wfStore == nil || issuerDID == "" || workflowVC == nil || submittedDoc == nil {
		return false
	}
	if strings.TrimSpace(submittedDoc.Issuer) != issuerDID {
		return false
	}
	if metaIssuer := strings.TrimSpace(workflowVC.IssuerDID); metaIssuer != "" && metaIssuer != issuerDID {
		return false
	}
	wfID := strings.TrimSpace(submittedDoc.CredentialSubject.WorkflowID)
	if wfID == "" || wfID != strings.TrimSpace(workflowVC.WorkflowID) {
		return false
	}
	if len(submittedDoc.CredentialSubject.ComponentVCIDs) == 0 {
		return false
	}
	if !sameStringSet(submittedDoc.CredentialSubject.ComponentVCIDs, workflowVC.ComponentVCs) {
		return false
	}
	submittedSig := strings.TrimSpace(submittedDoc.Proof.ProofValue)
	if submittedSig == "" {
		return false
	}
	if wfSig := strings.TrimSpace(workflowVC.Signature); wfSig != "" && wfSig != submittedSig {
		return false
	}
	submittedDigest, ok := canonicalJSONDigest(workflowVC.VCDocument)
	if !ok {
		return false
	}

	matchesRow := func(info *types.WorkflowVCInfo) bool {
		if info == nil || strings.TrimSpace(info.WorkflowID) != wfID {
			return false
		}
		if len(info.ComponentVCIDs) == 0 || !sameStringSet(info.ComponentVCIDs, submittedDoc.CredentialSubject.ComponentVCIDs) {
			return false
		}
		storedDocRaw, storedSig, err := wfStore.GetFullWorkflowVC(info.WorkflowVCID)
		if err != nil || strings.TrimSpace(storedSig) == "" || strings.TrimSpace(storedSig) != submittedSig {
			return false
		}
		var storedDoc types.WorkflowVCDocument
		if err := json.Unmarshal(storedDocRaw, &storedDoc); err != nil {
			return false
		}
		if strings.TrimSpace(storedDoc.Issuer) != issuerDID {
			return false
		}
		if storedDoc.ID == "" || submittedDoc.ID == "" || storedDoc.ID != submittedDoc.ID {
			return false
		}
		trimmedID := strings.TrimPrefix(strings.TrimPrefix(workflowVC.WorkflowVCID, "urn:agentfield:workflow-vc:"), "urn:agentfield:vc:")
		if workflowVC.WorkflowVCID != info.WorkflowVCID && trimmedID != info.WorkflowVCID && workflowVC.WorkflowVCID != storedDoc.ID {
			return false
		}
		storedDigest, ok := canonicalJSONDigest(storedDocRaw)
		return ok && storedDigest == submittedDigest
	}

	candidateIDs := make([]string, 0, 6)
	addCandidate := func(id string) {
		id = strings.TrimSpace(id)
		if id == "" {
			return
		}
		for _, existing := range candidateIDs {
			if existing == id {
				return
			}
		}
		candidateIDs = append(candidateIDs, id)
	}
	addCandidate(workflowVC.WorkflowVCID)
	addCandidate(strings.TrimPrefix(workflowVC.WorkflowVCID, "urn:agentfield:workflow-vc:"))
	addCandidate(strings.TrimPrefix(workflowVC.WorkflowVCID, "urn:agentfield:vc:"))
	addCandidate(submittedDoc.ID)
	addCandidate(strings.TrimPrefix(submittedDoc.ID, "urn:agentfield:workflow-vc:"))
	addCandidate(strings.TrimPrefix(submittedDoc.ID, "urn:agentfield:vc:"))

	for _, candidate := range candidateIDs {
		if info, err := wfStore.GetWorkflowVC(ctx, candidate); err == nil && matchesRow(info) {
			return true
		}
	}
	if wfListStore != nil {
		if infos, err := wfListStore.ListWorkflowVCs(ctx, wfID); err == nil {
			for _, info := range infos {
				if matchesRow(info) {
					return true
				}
			}
		}
	}
	return false
}

func matchStoredExecutionVC(
	ctx context.Context,
	vcStore auditExecutionVCStore,
	vcListStore auditExecutionVCListStore,
	issuerDID string,
	execVC *types.ExecutionVC,
	submittedDoc *types.VCDocument,
) (*types.ExecutionVCInfo, bool) {
	issuerDID = strings.TrimSpace(issuerDID)
	if issuerDID == "" || execVC == nil || submittedDoc == nil {
		return nil, false
	}
	submittedSig := strings.TrimSpace(submittedDoc.Proof.ProofValue)
	if submittedSig == "" {
		return nil, false
	}
	if execSig := strings.TrimSpace(execVC.Signature); execSig != "" && execSig != submittedSig {
		return nil, false
	}
	submittedDigest, ok := canonicalJSONDigest(execVC.VCDocument)
	if !ok {
		return nil, false
	}

	matchesRow := func(info *types.ExecutionVCInfo, allowBareDocIDMatch bool) bool {
		if info == nil || strings.TrimSpace(info.IssuerDID) != issuerDID {
			return false
		}
		storedDocRaw, storedSig, err := vcStore.GetFullExecutionVC(info.VCID)
		if err != nil || strings.TrimSpace(storedSig) == "" || strings.TrimSpace(storedSig) != submittedSig {
			return false
		}
		var storedDoc types.VCDocument
		if err := json.Unmarshal(storedDocRaw, &storedDoc); err != nil {
			return false
		}
		if strings.TrimSpace(storedDoc.Issuer) != issuerDID {
			return false
		}
		trimmedVCID := strings.TrimPrefix(execVC.VCID, "urn:agentfield:vc:")
		vcIDMatches := execVC.VCID == info.VCID || trimmedVCID == info.VCID
		if !vcIDMatches && allowBareDocIDMatch {
			vcIDMatches = execVC.VCID == submittedDoc.ID && storedDoc.ID != "" && storedDoc.ID == submittedDoc.ID
		}
		if !vcIDMatches {
			return false
		}
		storedDigest, ok := canonicalJSONDigest(storedDocRaw)
		return ok && storedDigest == submittedDigest
	}

	if execVC.VCID != "" {
		if info, err := vcStore.GetExecutionVC(ctx, execVC.VCID); err == nil && matchesRow(info, false) {
			return info, true
		}
		if trimmed := strings.TrimPrefix(execVC.VCID, "urn:agentfield:vc:"); trimmed != execVC.VCID && trimmed != "" {
			if info, err := vcStore.GetExecutionVC(ctx, trimmed); err == nil && matchesRow(info, false) {
				return info, true
			}
		}
	}

	// Bare W3C VC documents carry vcDoc.ID ("urn:agentfield:vc:...") as VCID, which
	// can differ from the database vc_id column on historical rows generated with
	// separate UUIDs. Look up by execution_id only for bare documents and still
	// require exact vcDoc.ID, issuer, signature, and document hash matches.
	if vcListStore != nil && execVC.VCID == submittedDoc.ID && strings.TrimSpace(execVC.ExecutionID) != "" {
		execID := strings.TrimSpace(execVC.ExecutionID)
		if infos, err := vcListStore.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &execID}); err == nil {
			for _, info := range infos {
				if matchesRow(info, true) {
					return info, true
				}
			}
		}
	}

	return nil, false
}

func canonicalJSONDigest(raw []byte) ([32]byte, bool) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var parsed any
	if err := dec.Decode(&parsed); err != nil {
		return [32]byte{}, false
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return [32]byte{}, false
	}
	canonical, err := json.Marshal(parsed)
	if err != nil {
		return [32]byte{}, false
	}
	return sha256.Sum256(canonical), true
}

func sameStringSet(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	counts := make(map[string]int, len(a))
	for _, item := range a {
		counts[item]++
	}
	for _, item := range b {
		if counts[item] == 0 {
			return false
		}
		counts[item]--
	}
	return true
}
