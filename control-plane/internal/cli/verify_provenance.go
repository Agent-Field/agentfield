package cli

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// MaxVerifyAuditBodyBytes is the maximum JSON body size for audit-bundle verification (HTTP handlers).
const MaxVerifyAuditBodyBytes = 10 << 20 // 10 MiB

// VerifyProvenanceJSON verifies AgentField provenance JSON: enhanced or legacy workflow chain,
// or a bare W3C VerifiableCredential document (same shape as UI "download VC document").
// It returns a structured result suitable for APIs and CLI output; it does not write to stdout.
func VerifyProvenanceJSON(vcData []byte, options VerifyOptions) VCVerificationResult {
	result := VCVerificationResult{
		VerifiedAt:        time.Now().UTC().Format(time.RFC3339),
		VerificationSteps: []VerificationStep{},
		DIDResolutions:    []DIDResolutionResult{},
		ComponentResults:  []ComponentVerification{},
	}

	step2 := VerificationStep{Step: 2, Description: "Parsing VC structure"}
	var enhancedChain EnhancedVCChain
	var parseKind string

	if chain, ok := tryParseEnhancedChain(vcData); ok {
		enhancedChain = chain
		normalizeEnhancedChain(&enhancedChain)
		step2.Success = true
		step2.Details = fmt.Sprintf("Parsed enhanced VC chain with %d execution VCs", len(enhancedChain.ExecutionVCs))
		parseKind = "workflow"
	} else if chain, ok := tryParseLegacyWorkflowChain(vcData); ok {
		enhancedChain = chain
		normalizeEnhancedChain(&enhancedChain)
		step2.Success = true
		step2.Details = fmt.Sprintf("Parsed legacy VC chain with %d execution VCs", len(enhancedChain.ExecutionVCs))
		parseKind = "workflow"
	} else if chain, ok := tryParseBareExecutionVC(vcData); ok {
		enhancedChain = chain
		normalizeEnhancedChain(&enhancedChain)
		step2.Success = true
		step2.Details = "Parsed bare W3C VerifiableCredential (execution VC document)"
		parseKind = "credential"
	} else {
		step2.Success = false
		step2.Error = "Invalid VC format: not a recognized AgentField VC structure or W3C VerifiableCredential"
		result.VerificationSteps = append(result.VerificationSteps, step2)
		result.Valid = false
		result.FormatValid = false
		result.Error = step2.Error
		return result
	}
	result.VerificationSteps = append(result.VerificationSteps, step2)

	if parseKind == "workflow" {
		result.Type = "workflow"
		result.WorkflowID = enhancedChain.WorkflowID
	} else {
		result.Type = "credential"
		if enhancedChain.WorkflowID != "" {
			result.WorkflowID = enhancedChain.WorkflowID
		}
	}
	result.FormatValid = true

	step3 := VerificationStep{Step: 3, Description: "Collecting unique DIDs"}
	uniqueDIDs := collectUniqueDIDs(enhancedChain)
	step3.Success = true
	step3.Details = fmt.Sprintf("Found %d unique DIDs", len(uniqueDIDs))
	result.VerificationSteps = append(result.VerificationSteps, step3)

	step4 := VerificationStep{Step: 4, Description: "Resolving DIDs"}
	didResolutions := make(map[string]DIDResolutionInfo)
	resolvedCount := 0

	if len(uniqueDIDs) == 0 {
		step4.Success = true
		step4.Details = "No DIDs to resolve"
		result.VerificationSteps = append(result.VerificationSteps, step4)
	} else {
		for _, did := range uniqueDIDs {
			resolution, err := resolveDID(did, enhancedChain.DIDResolutionBundle, options)
			didResult := DIDResolutionResult{
				DID:    did,
				Method: getDIDMethod(did),
			}

			if err != nil {
				didResult.Success = false
				didResult.Error = err.Error()
			} else {
				didResult.Success = true
				didResult.ResolvedFrom = resolution.ResolvedFrom
				if resolution.WebURL != "" {
					didResult.WebURL = resolution.WebURL
				}
				didResolutions[did] = resolution
				resolvedCount++
			}
			result.DIDResolutions = append(result.DIDResolutions, didResult)
		}

		step4.Success = resolvedCount > 0
		step4.Details = fmt.Sprintf("Resolved %d/%d DIDs", resolvedCount, len(uniqueDIDs))
		if resolvedCount == 0 {
			step4.Error = "Failed to resolve any DIDs"
		}
		result.VerificationSteps = append(result.VerificationSteps, step4)
	}

	step5 := VerificationStep{Step: 5, Description: "Performing comprehensive verification"}
	trustPolicy := newIssuerTrustPolicy(options)
	enhancedVerifier := NewEnhancedVCVerifier(didResolutions, options.Verbose).WithTrustPolicy(trustPolicy)
	comprehensiveResult := enhancedVerifier.VerifyEnhancedVCChain(enhancedChain)
	for _, didRes := range result.DIDResolutions {
		if !didRes.Success && strings.Contains(didRes.Error, "bundled key does not match did:key") {
			comprehensiveResult.CriticalIssues = append(comprehensiveResult.CriticalIssues, VerificationIssue{
				Type:        "did_key_bundle_mismatch",
				Severity:    "critical",
				Field:       "did_resolution_bundle",
				Actual:      didRes.DID,
				Description: didRes.Error,
			})
			comprehensiveResult.Valid = false
			comprehensiveResult.OverallScore = enhancedVerifier.calculateOverallScore(comprehensiveResult)
		}
	}
	if parseKind == "workflow" {
		var declared struct {
			Verifiable *bool `json:"verifiable"`
		}
		_ = json.Unmarshal(vcData, &declared)
		if declared.Verifiable != nil && !*declared.Verifiable {
			comprehensiveResult.CriticalIssues = append(comprehensiveResult.CriticalIssues, VerificationIssue{
				Type: "unverifiable_chain", Severity: "critical",
				Description: "Exporting control plane explicitly marked this chain verifiable:false",
			})
			comprehensiveResult.Valid = false
			if hasNoVCsFoundIssue(comprehensiveResult.CriticalIssues) {
				comprehensiveResult.OverallScore = 0
			} else {
				comprehensiveResult.OverallScore = enhancedVerifier.calculateOverallScore(comprehensiveResult)
			}
		}
		if unresolved := declaredUnresolvedDIDs(vcData); len(unresolved) > 0 {
			// The exporting control plane could not bundle keys for these DIDs,
			// so the chain cannot be fully verified even if every signature we
			// could check is valid.
			result.UnresolvedDIDs = unresolved
			comprehensiveResult.CriticalIssues = append(comprehensiveResult.CriticalIssues, VerificationIssue{
				Type:     "unresolved_dids",
				Severity: "critical",
				Description: fmt.Sprintf("Chain cannot be fully verified: %d DID(s) could not be resolved by the exporting control plane: %s",
					len(unresolved), strings.Join(unresolved, ", ")),
			})
			comprehensiveResult.Valid = false
			if hasNoVCsFoundIssue(comprehensiveResult.CriticalIssues) {
				comprehensiveResult.OverallScore = 0
			} else {
				comprehensiveResult.OverallScore = enhancedVerifier.calculateOverallScore(comprehensiveResult)
			}
		}
	}
	result.Comprehensive = comprehensiveResult

	validSignatures := 0
	totalSignatures := len(enhancedChain.ExecutionVCs)
	if enhancedChain.WorkflowVC.VCDocument != nil {
		totalSignatures++
	}

	validCount := 0
	for _, compResult := range comprehensiveResult.ComponentResults {
		if compResult.SignatureValid {
			validSignatures++
		}
		legacyResult := ComponentVerification{
			VCID:           compResult.VCID,
			ExecutionID:    compResult.ExecutionID,
			IssuerDID:      compResult.IssuerDID,
			Valid:          compResult.Valid,
			SignatureValid: compResult.SignatureValid,
			IssuerTrusted:  compResult.IssuerTrusted,
			FormatValid:    compResult.FormatValid,
			FactsSource:    compResult.FactsSource,
			CallerReported: compResult.CallerReported,
			Status:         compResult.Status,
			DurationMS:     compResult.DurationMS,
			Timestamp:      compResult.Timestamp,
			Error:          compResult.Error,
		}
		result.ComponentResults = append(result.ComponentResults, legacyResult)
		if compResult.Valid {
			validCount++
		}
	}
	if comprehensiveResult.WorkflowVerification != nil && comprehensiveResult.WorkflowVerification.SignatureValid {
		validSignatures++
	}

	step5.Success = comprehensiveResult.Valid
	step5.Details = fmt.Sprintf("Comprehensive verification completed - Score: %.1f/100", comprehensiveResult.OverallScore)
	if !comprehensiveResult.Valid {
		if hasNoVCsFoundIssue(comprehensiveResult.CriticalIssues) && len(comprehensiveResult.CriticalIssues) == 1 {
			step5.Error = "No verifiable credentials found for this workflow"
		} else {
			step5.Error = fmt.Sprintf("Found %d critical issues", len(comprehensiveResult.CriticalIssues))
		}
	}
	result.VerificationSteps = append(result.VerificationSteps, step5)

	if options.Verbose && len(comprehensiveResult.CriticalIssues) > 0 {
		step6 := VerificationStep{Step: 6, Description: "Critical Issues Detected"}
		step6.Success = false
		details := "Critical issues found:\n"
		for _, issue := range comprehensiveResult.CriticalIssues {
			details += fmt.Sprintf("  - %s: %s\n", issue.Type, issue.Description)
		}
		step6.Details = details
		result.VerificationSteps = append(result.VerificationSteps, step6)
	}

	result.SignatureValid = totalSignatures > 0 && validSignatures == totalSignatures && len(comprehensiveResult.SecurityAnalysis.TamperEvidence) == 0
	result.IssuerTrusted = comprehensiveResult.SecurityAnalysis.TrustedIssuer
	result.CallerReportedFacts = comprehensiveResult.CallerReportedFacts
	result.Valid = comprehensiveResult.Valid
	if len(comprehensiveResult.Warnings) > 0 {
		seenWarnings := make(map[string]struct{}, len(comprehensiveResult.Warnings))
		for _, w := range comprehensiveResult.Warnings {
			if w.Description == "" {
				continue
			}
			if _, ok := seenWarnings[w.Description]; ok {
				continue
			}
			seenWarnings[w.Description] = struct{}{}
			result.Warnings = append(result.Warnings, w.Description)
		}
	}

	if result.Valid {
		notes := make([]string, 0, 2)
		if result.CallerReportedFacts {
			if parseKind == "credential" {
				notes = append(notes, "facts reported by the caller")
			} else {
				notes = append(notes, "includes facts reported by the caller")
			}
		}
		if !result.IssuerTrusted {
			notes = append(notes, "issuer not pinned")
		}
		subject := "Workflow VC chain"
		if parseKind == "credential" {
			subject = "Verifiable credential"
		}
		if len(notes) > 0 {
			result.Message = fmt.Sprintf("%s verified (%s; Score: %.1f/100)", subject, strings.Join(notes, "; "), comprehensiveResult.OverallScore)
		} else {
			result.Message = fmt.Sprintf("%s verified successfully (Score: %.1f/100)", subject, comprehensiveResult.OverallScore)
		}
	} else {
		if hasNoVCsFoundIssue(comprehensiveResult.CriticalIssues) {
			result.Message = "No verifiable credentials found for this workflow"
			if len(comprehensiveResult.CriticalIssues) == 1 {
				result.Error = "no verifiable credentials found"
			} else {
				result.Error = fmt.Sprintf("%d critical issues detected", len(comprehensiveResult.CriticalIssues))
			}
		} else if result.SignatureValid && !result.IssuerTrusted && onlyTrustedIssuerIssues(comprehensiveResult.CriticalIssues) {
			untrustedIssuers := make([]string, 0, len(comprehensiveResult.CriticalIssues))
			for _, issue := range comprehensiveResult.CriticalIssues {
				if issue.Actual != "" {
					untrustedIssuers = append(untrustedIssuers, issue.Actual)
				}
			}
			untrustedMsg := trustPolicy.untrustedMessage(untrustedIssuers...)
			if parseKind == "credential" {
				result.Message = fmt.Sprintf("Verifiable credential: %s (Score: %.1f/100)", untrustedMsg, comprehensiveResult.OverallScore)
			} else {
				result.Message = fmt.Sprintf("Workflow VC chain: %s (Score: %.1f/100)", untrustedMsg, comprehensiveResult.OverallScore)
			}
			result.Error = untrustedMsg
		} else {
			if parseKind == "credential" {
				result.Message = fmt.Sprintf("Verifiable credential verification failed (Score: %.1f/100)", comprehensiveResult.OverallScore)
			} else {
				result.Message = fmt.Sprintf("Workflow VC chain verification failed (Score: %.1f/100)", comprehensiveResult.OverallScore)
			}
			if len(comprehensiveResult.CriticalIssues) > 0 {
				result.Error = fmt.Sprintf("%d critical issues detected", len(comprehensiveResult.CriticalIssues))
			}
		}
	}

	result.Summary = VerificationSummary{
		TotalComponents: len(enhancedChain.ExecutionVCs),
		ValidComponents: validCount,
		TotalDIDs:       len(uniqueDIDs),
		ResolvedDIDs:    resolvedCount,
		TotalSignatures: totalSignatures,
		ValidSignatures: validSignatures,
	}

	return result
}

func hasNoVCsFoundIssue(issues []VerificationIssue) bool {
	for _, issue := range issues {
		if issue.Type == "no_vcs_found" {
			return true
		}
	}
	return false
}

func onlyTrustedIssuerIssues(issues []VerificationIssue) bool {
	if len(issues) == 0 {
		return false
	}
	for _, issue := range issues {
		if issue.Type != "trusted_issuer" {
			return false
		}
	}
	return true
}

// declaredUnresolvedDIDs returns the DIDs an exported workflow chain reports
// as unresolvable (the unresolved_dids field of the VC chain API response).
func declaredUnresolvedDIDs(vcData []byte) []string {
	var declared struct {
		UnresolvedDIDs []string `json:"unresolved_dids"`
	}
	if err := json.Unmarshal(vcData, &declared); err != nil {
		return nil
	}
	// Empty and whitespace identifiers represent invalid required issuers too.
	return declared.UnresolvedDIDs
}

func tryParseEnhancedChain(vcData []byte) (EnhancedVCChain, bool) {
	var enhancedChain EnhancedVCChain
	if err := json.Unmarshal(vcData, &enhancedChain); err != nil {
		return EnhancedVCChain{}, false
	}
	if enhancedChain.WorkflowID == "" {
		return EnhancedVCChain{}, false
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(vcData, &raw); err == nil {
		if bundleRaw, ok := raw["did_resolution_bundle"]; ok && len(bundleRaw) > 0 && string(bundleRaw) != "null" {
			var bundle map[string]types.DIDResolutionEntry
			if err := json.Unmarshal(bundleRaw, &bundle); err == nil && len(bundle) > 0 {
				enhancedChain.DIDResolutionBundle = mergeDIDBundle(enhancedChain.DIDResolutionBundle, bundle)
			}
		}
	}
	return enhancedChain, true
}

func tryParseLegacyWorkflowChain(vcData []byte) (EnhancedVCChain, bool) {
	var workflowChain types.WorkflowVCChainResponse
	if err := json.Unmarshal(vcData, &workflowChain); err != nil {
		return EnhancedVCChain{}, false
	}
	if workflowChain.WorkflowID == "" {
		return EnhancedVCChain{}, false
	}
	return convertLegacyChain(workflowChain), true
}

func tryParseBareExecutionVC(vcData []byte) (EnhancedVCChain, bool) {
	execVC, err := executionVCFromBareDocument(json.RawMessage(vcData))
	if err != nil {
		return EnhancedVCChain{}, false
	}
	wfID := execVC.WorkflowID
	if wfID == "" {
		wfID = "standalone-vc"
	}
	chain := EnhancedVCChain{
		WorkflowID:          wfID,
		GeneratedAt:         time.Now().UTC().Format(time.RFC3339),
		TotalExecutions:     1,
		CompletedExecutions: 1,
		WorkflowStatus:      execVC.Status,
		ExecutionVCs:        []types.ExecutionVC{execVC},
		ComponentVCs:        []types.ExecutionVC{execVC},
		WorkflowVC:          types.WorkflowVC{},
	}
	return chain, true
}

func executionVCFromBareDocument(raw json.RawMessage) (types.ExecutionVC, error) {
	var vcDoc types.VCDocument
	if err := json.Unmarshal(raw, &vcDoc); err != nil {
		return types.ExecutionVC{}, err
	}
	hasVC := false
	for _, t := range vcDoc.Type {
		if t == "VerifiableCredential" {
			hasVC = true
			break
		}
	}
	if !hasVC {
		return types.ExecutionVC{}, fmt.Errorf("missing VerifiableCredential type")
	}

	sub := vcDoc.CredentialSubject
	wfID := sub.WorkflowID
	if wfID == "" {
		wfID = "standalone-vc"
	}

	createdAt := time.Now().UTC()
	if vcDoc.IssuanceDate != "" {
		if ts, err := time.Parse(time.RFC3339, vcDoc.IssuanceDate); err == nil {
			createdAt = ts
		}
	}

	vcID := vcDoc.ID
	if vcID == "" {
		vcID = "bare-vc"
	}

	return types.ExecutionVC{
		VCID:        vcID,
		ExecutionID: sub.ExecutionID,
		WorkflowID:  wfID,
		SessionID:   sub.SessionID,
		IssuerDID:   vcDoc.Issuer,
		TargetDID:   sub.Target.DID,
		CallerDID:   sub.Caller.DID,
		VCDocument:  raw,
		Signature:   vcDoc.Proof.ProofValue,
		InputHash:   sub.Execution.InputHash,
		OutputHash:  sub.Execution.OutputHash,
		Status:      sub.Execution.Status,
		CreatedAt:   createdAt,
	}, nil
}

func mergeDIDBundle(
	existing map[string]DIDResolutionInfo,
	entries map[string]types.DIDResolutionEntry,
) map[string]DIDResolutionInfo {
	out := make(map[string]DIDResolutionInfo, len(existing)+len(entries))
	for k, v := range existing {
		out[k] = v
	}
	for did, ent := range entries {
		var jwk map[string]interface{}
		_ = json.Unmarshal(ent.PublicKeyJWK, &jwk)
		out[did] = DIDResolutionInfo{
			DID:          did,
			Method:       ent.Method,
			PublicKeyJWK: jwk,
			ResolvedFrom: ent.ResolvedFrom,
			CachedAt:     ent.ResolvedAt,
		}
	}
	return out
}
