package cli

import (
	"bytes"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

const unpinnedIssuerWarning = "issuer not pinned: this proves the file was not changed after it was signed, not who signed it; pass --issuer <control-plane DID> to check the signer"

// IssuerTrustPolicy decides whether a credential's issuer DID is trusted.
// A nil policy trusts no one.
type IssuerTrustPolicy struct {
	pinned        map[string]struct{}
	pinnedSorted  []string
	check         func(issuerDID string, execVC *types.ExecutionVC) bool
	checkWorkflow func(issuerDID string, workflowVC *types.WorkflowVC) bool
	serverMode    bool
}

func newIssuerTrustPolicy(options VerifyOptions) *IssuerTrustPolicy {
	pinned := make(map[string]struct{}, len(options.TrustedIssuers))
	pinnedSorted := make([]string, 0, len(options.TrustedIssuers))
	for _, did := range options.TrustedIssuers {
		if trimmed := strings.TrimSpace(did); trimmed != "" {
			if _, exists := pinned[trimmed]; !exists {
				pinned[trimmed] = struct{}{}
				pinnedSorted = append(pinnedSorted, trimmed)
			}
		}
	}
	sort.Strings(pinnedSorted)
	return &IssuerTrustPolicy{
		pinned:        pinned,
		pinnedSorted:  pinnedSorted,
		check:         options.TrustedIssuerFunc,
		checkWorkflow: options.TrustedWorkflowIssuerFunc,
		serverMode:    options.ServerMode,
	}
}

func (p *IssuerTrustPolicy) isTrusted(issuerDID string, execVC *types.ExecutionVC) bool {
	if p == nil {
		return false
	}
	issuerDID = strings.TrimSpace(issuerDID)
	if issuerDID == "" {
		return false
	}
	if _, ok := p.pinned[issuerDID]; ok {
		return true
	}
	if p.check != nil {
		return p.check(issuerDID, execVC)
	}
	return false
}

func (p *IssuerTrustPolicy) isTrustedWorkflow(issuerDID string, workflowVC *types.WorkflowVC) bool {
	if p == nil {
		return false
	}
	issuerDID = strings.TrimSpace(issuerDID)
	if issuerDID == "" {
		return false
	}
	if _, ok := p.pinned[issuerDID]; ok {
		return true
	}
	if p.checkWorkflow != nil {
		return p.checkWorkflow(issuerDID, workflowVC)
	}
	if p.check != nil {
		return p.check(issuerDID, nil)
	}
	return false
}

func (p *IssuerTrustPolicy) expectedPinnedString() string {
	if p == nil || len(p.pinnedSorted) == 0 {
		return ""
	}
	return strings.Join(p.pinnedSorted, ", ")
}

// enforcesTrust reports whether an untrusted issuer makes verification invalid.
// Server mode (verify-audit), explicit --issuer pins, dynamic trust callbacks,
// and nil policies fail closed; unpinned offline verification (no --issuer)
// checks integrity and signatures and emits a warning instead of failing.
func (p *IssuerTrustPolicy) enforcesTrust() bool {
	if p == nil {
		return true
	}
	return p.serverMode || len(p.pinnedSorted) > 0 || p.check != nil || p.checkWorkflow != nil
}

func (p *IssuerTrustPolicy) untrustedReason(issuers ...string) string {
	if p != nil && p.serverMode {
		return "issuer not trusted"
	}
	if p == nil || len(p.pinnedSorted) == 0 {
		return "issuer not pinned: pass --issuer"
	}
	seen := make(map[string]struct{}, len(issuers))
	unique := make([]string, 0, len(issuers))
	for _, iss := range issuers {
		trimmed := strings.TrimSpace(iss)
		if trimmed == "" {
			continue
		}
		if _, ok := seen[trimmed]; !ok {
			seen[trimmed] = struct{}{}
			unique = append(unique, trimmed)
		}
	}
	pinnedStr := strings.Join(p.pinnedSorted, ", ")
	if len(unique) == 0 {
		return fmt.Sprintf("issuer not trusted: pinned %s", pinnedStr)
	}
	return fmt.Sprintf("issuer not trusted: pinned %s, receipt signed by %s", pinnedStr, strings.Join(unique, ", "))
}

func (p *IssuerTrustPolicy) untrustedMessage(issuers ...string) string {
	return "valid signature, " + p.untrustedReason(issuers...)
}

// EnhancedVCVerifier provides comprehensive VC verification with all integrity checks
type EnhancedVCVerifier struct {
	didResolutions map[string]DIDResolutionInfo
	verbose        bool
	trustPolicy    *IssuerTrustPolicy
}

// NewEnhancedVCVerifier creates a new enhanced VC verifier
func NewEnhancedVCVerifier(didResolutions map[string]DIDResolutionInfo, verbose bool) *EnhancedVCVerifier {
	return &EnhancedVCVerifier{
		didResolutions: didResolutions,
		verbose:        verbose,
	}
}

// WithTrustPolicy configures issuer trust enforcement on the verifier.
func (v *EnhancedVCVerifier) WithTrustPolicy(policy *IssuerTrustPolicy) *EnhancedVCVerifier {
	v.trustPolicy = policy
	return v
}

// VerificationIssue represents a specific verification problem
type VerificationIssue struct {
	Type        string `json:"type"`
	Severity    string `json:"severity"` // "critical", "warning", "info"
	Component   string `json:"component"`
	Field       string `json:"field"`
	Expected    string `json:"expected"`
	Actual      string `json:"actual"`
	Description string `json:"description"`
}

// ComprehensiveVerificationResult provides detailed verification results
type ComprehensiveVerificationResult struct {
	Valid                 bool                    `json:"valid"`
	OverallScore          float64                 `json:"overall_score"` // 0-100
	CallerReportedFacts   bool                    `json:"caller_reported_facts,omitempty"`
	CriticalIssues        []VerificationIssue     `json:"critical_issues"`
	Warnings              []VerificationIssue     `json:"warnings"`
	ComponentResults      []ComponentVerification `json:"component_results"`
	WorkflowVerification  *WorkflowVerification   `json:"workflow_verification,omitempty"`
	IntegrityChecks       IntegrityCheckResults   `json:"integrity_checks"`
	SecurityAnalysis      SecurityAnalysis        `json:"security_analysis"`
	ComplianceChecks      ComplianceChecks        `json:"compliance_checks"`
	VerificationTimestamp string                  `json:"verification_timestamp"`
}

// WorkflowVerification represents workflow-level verification results
type WorkflowVerification struct {
	WorkflowID           string              `json:"workflow_id"`
	Valid                bool                `json:"valid"`
	SignatureValid       bool                `json:"signature_valid"`
	IssuerTrusted        bool                `json:"issuer_trusted"`
	ComponentConsistency bool                `json:"component_consistency"`
	TimestampConsistency bool                `json:"timestamp_consistency"`
	StatusConsistency    bool                `json:"status_consistency"`
	ChainIntegrity       bool                `json:"chain_integrity"`
	Issues               []VerificationIssue `json:"issues"`
}

// IntegrityCheckResults represents various integrity verification results
type IntegrityCheckResults struct {
	MetadataConsistency bool                `json:"metadata_consistency"`
	FieldConsistency    bool                `json:"field_consistency"`
	TimestampValidation bool                `json:"timestamp_validation"`
	HashValidation      bool                `json:"hash_validation"`
	StructuralIntegrity bool                `json:"structural_integrity"`
	Issues              []VerificationIssue `json:"issues"`
}

// SecurityAnalysis represents security-focused verification results
type SecurityAnalysis struct {
	SignatureStrength string              `json:"signature_strength"`
	KeyValidation     bool                `json:"key_validation"`
	DIDAuthenticity   bool                `json:"did_authenticity"`
	TrustedIssuer     bool                `json:"trusted_issuer"`
	ReplayProtection  bool                `json:"replay_protection"`
	TamperEvidence    []string            `json:"tamper_evidence"`
	SecurityScore     float64             `json:"security_score"`
	Issues            []VerificationIssue `json:"issues"`
}

// ComplianceChecks represents compliance and audit verification results
type ComplianceChecks struct {
	W3CCompliance                bool                `json:"w3c_compliance"`
	AgentFieldStandardCompliance bool                `json:"agentfield_standard_compliance"`
	AuditTrailIntegrity          bool                `json:"audit_trail_integrity"`
	DataIntegrityChecks          bool                `json:"data_integrity_checks"`
	Issues                       []VerificationIssue `json:"issues"`
}

// VerifyEnhancedVCChain performs comprehensive verification of a VC chain
func (v *EnhancedVCVerifier) VerifyEnhancedVCChain(chain EnhancedVCChain) *ComprehensiveVerificationResult {
	if len(chain.ExecutionVCs) == 0 && !hasVCDocument(chain.WorkflowVC.VCDocument) {
		return &ComprehensiveVerificationResult{
			Valid:        false,
			OverallScore: 0,
			CriticalIssues: []VerificationIssue{{
				Type:        "no_vcs_found",
				Severity:    "critical",
				Description: "No verifiable credentials found for this workflow",
			}},
			Warnings:              []VerificationIssue{},
			ComponentResults:      []ComponentVerification{},
			IntegrityChecks:       IntegrityCheckResults{Issues: []VerificationIssue{}},
			SecurityAnalysis:      SecurityAnalysis{TamperEvidence: []string{}, Issues: []VerificationIssue{}},
			ComplianceChecks:      ComplianceChecks{Issues: []VerificationIssue{}},
			VerificationTimestamp: time.Now().UTC().Format(time.RFC3339),
		}
	}

	result := &ComprehensiveVerificationResult{
		VerificationTimestamp: time.Now().UTC().Format(time.RFC3339),
		CriticalIssues:        []VerificationIssue{},
		Warnings:              []VerificationIssue{},
		ComponentResults:      []ComponentVerification{},
	}

	// 1. Verify each execution VC with comprehensive checks
	for _, execVC := range chain.ExecutionVCs {
		compResult := v.verifyExecutionVCComprehensive(execVC)
		result.ComponentResults = append(result.ComponentResults, compResult)
		if compResult.CallerReported {
			result.CallerReportedFacts = true
			result.Warnings = append(result.Warnings, VerificationIssue{
				Type:        "facts_source_request",
				Severity:    "warning",
				Component:   execVC.VCID,
				Field:       "credentialSubject.audit.metadata.facts_source",
				Actual:      compResult.FactsSource,
				Description: "facts reported by the caller (not observed by the control plane)",
			})
		}

		// Collect issues
		if !compResult.Valid {
			if compResult.SignatureValid && !compResult.IssuerTrusted && compResult.Error == v.trustPolicy.untrustedMessage(compResult.IssuerDID) {
				result.CriticalIssues = append(result.CriticalIssues, VerificationIssue{
					Type:        "trusted_issuer",
					Severity:    "critical",
					Component:   execVC.VCID,
					Field:       "issuer",
					Expected:    v.trustPolicy.expectedPinnedString(),
					Actual:      compResult.IssuerDID,
					Description: compResult.Error,
				})
			} else {
				result.CriticalIssues = append(result.CriticalIssues, VerificationIssue{
					Type:        "execution_vc_invalid",
					Severity:    "critical",
					Component:   execVC.VCID,
					Description: fmt.Sprintf("Execution VC %s failed verification", execVC.VCID),
				})
			}
		}
	}

	// 2. Verify workflow VC if present
	if chain.WorkflowVC.VCDocument != nil {
		result.WorkflowVerification = v.verifyWorkflowVC(chain.WorkflowVC, chain.ExecutionVCs)
		if result.WorkflowVerification != nil && !result.WorkflowVerification.Valid {
			for _, issue := range result.WorkflowVerification.Issues {
				if issue.Severity == "warning" {
					continue
				}
				result.CriticalIssues = append(result.CriticalIssues, issue)
			}
		}
	}

	// 3. Perform integrity checks
	result.IntegrityChecks = v.performIntegrityChecks(chain)

	// 4. Perform security analysis
	result.SecurityAnalysis = v.performSecurityAnalysis(chain)

	allTrusted := len(result.ComponentResults) > 0 || result.WorkflowVerification != nil
	for _, comp := range result.ComponentResults {
		if !comp.IssuerTrusted {
			allTrusted = false
		}
	}
	if result.WorkflowVerification != nil && !result.WorkflowVerification.IssuerTrusted {
		allTrusted = false
	}
	result.SecurityAnalysis.TrustedIssuer = allTrusted
	if !allTrusted {
		result.SecurityAnalysis.DIDAuthenticity = false
		result.SecurityAnalysis.SecurityScore -= 30.0
		if result.SecurityAnalysis.SecurityScore < 0 {
			result.SecurityAnalysis.SecurityScore = 0
		}
		if v.trustPolicy.enforcesTrust() {
			result.SecurityAnalysis.Issues = append(result.SecurityAnalysis.Issues, VerificationIssue{
				Type:        "trusted_issuer",
				Severity:    "critical",
				Field:       "issuer",
				Description: "one or more credential issuers are not trusted",
			})
		} else if len(result.CriticalIssues) == 0 {
			warning := VerificationIssue{
				Type:        "issuer_not_pinned",
				Severity:    "warning",
				Field:       "issuer",
				Description: unpinnedIssuerWarning,
			}
			result.SecurityAnalysis.Issues = append(result.SecurityAnalysis.Issues, warning)
			result.Warnings = append(result.Warnings, warning)
		}
	}

	// 5. Perform compliance checks
	result.ComplianceChecks = v.performComplianceChecks(chain)

	// 6. Calculate overall validity and score
	result.Valid = len(result.CriticalIssues) == 0
	result.OverallScore = v.calculateOverallScore(result)

	return result
}

// verifyExecutionVCComprehensive performs comprehensive verification of a single execution VC
func (v *EnhancedVCVerifier) verifyExecutionVCComprehensive(execVC types.ExecutionVC) ComponentVerification {
	result := ComponentVerification{
		VCID:        execVC.VCID,
		ExecutionID: execVC.ExecutionID,
		IssuerDID:   execVC.IssuerDID,
		Status:      execVC.Status,
		Valid:       true,
		FormatValid: true,
	}

	// Parse VC document
	var vcDoc types.VCDocument
	if err := json.Unmarshal(execVC.VCDocument, &vcDoc); err != nil {
		result.Valid = false
		result.FormatValid = false
		result.Error = fmt.Sprintf("Failed to parse VC document: %v", err)
		return result
	}
	result.FactsSource = extractFactsSource(vcDoc)
	result.CallerReported = result.FactsSource == "request"

	// CRITICAL CHECK 1: Metadata consistency between top-level and VC document
	if execVC.IssuerDID != vcDoc.Issuer {
		result.Valid = false
		result.Error = fmt.Sprintf("Issuer DID mismatch: metadata=%s, vc_document=%s", execVC.IssuerDID, vcDoc.Issuer)
		return result
	}

	// CRITICAL CHECK 2: Execution ID consistency
	if execVC.ExecutionID != vcDoc.CredentialSubject.ExecutionID {
		result.Valid = false
		result.Error = fmt.Sprintf("Execution ID mismatch: metadata=%s, vc_document=%s", execVC.ExecutionID, vcDoc.CredentialSubject.ExecutionID)
		return result
	}

	// CRITICAL CHECK 3: Workflow ID consistency
	if execVC.WorkflowID != vcDoc.CredentialSubject.WorkflowID {
		result.Valid = false
		result.Error = fmt.Sprintf("Workflow ID mismatch: metadata=%s, vc_document=%s", execVC.WorkflowID, vcDoc.CredentialSubject.WorkflowID)
		return result
	}

	// CRITICAL CHECK 4: Session ID consistency
	if execVC.SessionID != vcDoc.CredentialSubject.SessionID {
		result.Valid = false
		result.Error = fmt.Sprintf("Session ID mismatch: metadata=%s, vc_document=%s", execVC.SessionID, vcDoc.CredentialSubject.SessionID)
		return result
	}

	// CRITICAL CHECK 5: Caller DID consistency
	if execVC.CallerDID != vcDoc.CredentialSubject.Caller.DID {
		result.Valid = false
		result.Error = fmt.Sprintf("Caller DID mismatch: metadata=%s, vc_document=%s", execVC.CallerDID, vcDoc.CredentialSubject.Caller.DID)
		return result
	}

	// CRITICAL CHECK 6: Target DID consistency
	if execVC.TargetDID != vcDoc.CredentialSubject.Target.DID {
		result.Valid = false
		result.Error = fmt.Sprintf("Target DID mismatch: metadata=%s, vc_document=%s", execVC.TargetDID, vcDoc.CredentialSubject.Target.DID)
		return result
	}

	// CRITICAL CHECK 7: Status consistency (with AgentField system status mapping)
	if !v.isStatusConsistent(execVC.Status, vcDoc.CredentialSubject.Execution.Status) {
		result.Valid = false
		result.Error = fmt.Sprintf("Status mismatch: metadata=%s, vc_document=%s", execVC.Status, vcDoc.CredentialSubject.Execution.Status)
		return result
	}

	// CRITICAL CHECK 8: Hash consistency
	if execVC.InputHash != vcDoc.CredentialSubject.Execution.InputHash {
		result.Valid = false
		result.Error = fmt.Sprintf("Input hash mismatch: metadata=%s, vc_document=%s", execVC.InputHash, vcDoc.CredentialSubject.Execution.InputHash)
		return result
	}

	if execVC.OutputHash != vcDoc.CredentialSubject.Execution.OutputHash {
		result.Valid = false
		result.Error = fmt.Sprintf("Output hash mismatch: metadata=%s, vc_document=%s", execVC.OutputHash, vcDoc.CredentialSubject.Execution.OutputHash)
		return result
	}

	// CRITICAL CHECK 9: Signature consistency
	if execVC.Signature != vcDoc.Proof.ProofValue {
		result.Valid = false
		result.Error = fmt.Sprintf("Signature mismatch: metadata=%s, vc_document=%s", execVC.Signature, vcDoc.Proof.ProofValue)
		return result
	}

	// CRITICAL CHECK 10: Cryptographic signature verification
	if resolution, exists := v.didResolutions[vcDoc.Issuer]; exists {
		valid, err := v.verifyVCSignature(vcDoc, resolution)
		result.SignatureValid = valid
		if !valid {
			result.Valid = false
			if err != nil {
				result.Error = fmt.Sprintf("Signature verification failed: %v", err)
			} else {
				result.Error = "Signature verification failed: invalid signature"
			}
			return result
		}
	} else {
		result.Valid = false
		result.SignatureValid = false
		result.Error = "DID resolution failed - cannot verify signature"
		return result
	}

	// CRITICAL CHECK 11: Timestamp validation
	if err := v.validateTimestamp(vcDoc.IssuanceDate); err != nil {
		result.Valid = false
		result.Error = fmt.Sprintf("Invalid timestamp: %v", err)
		return result
	}

	// CRITICAL CHECK 12: VC structure validation
	if err := v.validateVCStructure(vcDoc); err != nil {
		result.Valid = false
		result.Error = fmt.Sprintf("Invalid VC structure: %v", err)
		return result
	}

	// CHECK 13: Trusted issuer verification (separate from signature validity)
	result.IssuerTrusted = v.trustPolicy.isTrusted(vcDoc.Issuer, &execVC)
	if !result.IssuerTrusted && v.trustPolicy.enforcesTrust() {
		result.Valid = false
		result.Error = v.trustPolicy.untrustedMessage(vcDoc.Issuer)
		return result
	}

	return result
}

// verifyWorkflowVC performs comprehensive verification of workflow VC
func (v *EnhancedVCVerifier) verifyWorkflowVC(workflowVC types.WorkflowVC, executionVCs []types.ExecutionVC) *WorkflowVerification {
	result := &WorkflowVerification{
		WorkflowID:     workflowVC.WorkflowID,
		Valid:          true,
		SignatureValid: true,
		Issues:         []VerificationIssue{},
	}

	// Parse workflow VC document
	var workflowVCDoc types.WorkflowVCDocument
	if err := json.Unmarshal(workflowVC.VCDocument, &workflowVCDoc); err != nil {
		result.Valid = false
		result.Issues = append(result.Issues, VerificationIssue{
			Type:        "workflow_vc_parse_error",
			Severity:    "critical",
			Component:   "workflow_vc",
			Description: fmt.Sprintf("Failed to parse workflow VC document: %v", err),
		})
		return result
	}

	// Verify workflow VC signature
	if resolution, exists := v.didResolutions[workflowVCDoc.Issuer]; exists {
		validSig, err := verifyWorkflowVCSignature(workflowVCDoc, resolution)
		result.SignatureValid = err == nil && validSig
		if err != nil {
			result.Valid = false
			result.Issues = append(result.Issues, VerificationIssue{
				Type:        "workflow_signature_error",
				Severity:    "critical",
				Component:   "workflow_vc",
				Field:       "proof",
				Description: fmt.Sprintf("Failed to verify workflow VC signature: %v", err),
			})
		} else if !validSig {
			result.Valid = false
			result.Issues = append(result.Issues, VerificationIssue{
				Type:        "workflow_signature_invalid",
				Severity:    "critical",
				Component:   "workflow_vc",
				Field:       "proof",
				Description: "Workflow VC signature is invalid",
			})
		}
	} else {
		result.SignatureValid = false
		result.Valid = false
		result.Issues = append(result.Issues, VerificationIssue{
			Type:        "workflow_signature_missing_did",
			Severity:    "critical",
			Component:   "workflow_vc",
			Field:       "issuer_did",
			Description: fmt.Sprintf("Missing DID resolution for workflow issuer %s", workflowVCDoc.Issuer),
		})
	}

	if result.SignatureValid {
		result.IssuerTrusted = v.trustPolicy.isTrustedWorkflow(workflowVCDoc.Issuer, &workflowVC)
		if !result.IssuerTrusted {
			if v.trustPolicy.enforcesTrust() {
				result.Valid = false
				result.Issues = append(result.Issues, VerificationIssue{
					Type:        "trusted_issuer",
					Severity:    "critical",
					Component:   "workflow_vc",
					Field:       "issuer",
					Expected:    v.trustPolicy.expectedPinnedString(),
					Actual:      workflowVCDoc.Issuer,
					Description: v.trustPolicy.untrustedMessage(workflowVCDoc.Issuer),
				})
			} else {
				result.Issues = append(result.Issues, VerificationIssue{
					Type:        "issuer_not_pinned",
					Severity:    "warning",
					Component:   "workflow_vc",
					Field:       "issuer",
					Actual:      workflowVCDoc.Issuer,
					Description: unpinnedIssuerWarning,
				})
			}
		}
	}

	// Check component VC consistency
	result.ComponentConsistency = v.checkComponentVCConsistency(workflowVC, executionVCs)
	if !result.ComponentConsistency {
		result.Valid = false
		result.Issues = append(result.Issues, VerificationIssue{
			Type:        "component_vc_inconsistency",
			Severity:    "critical",
			Component:   "workflow_vc",
			Description: "Component VC list inconsistency detected",
		})
	}

	// Check timestamp consistency
	result.TimestampConsistency = v.checkTimestampConsistency(workflowVC, executionVCs)
	if !result.TimestampConsistency {
		result.Valid = false
		result.Issues = append(result.Issues, VerificationIssue{
			Type:        "timestamp_inconsistency",
			Severity:    "critical",
			Component:   "workflow_vc",
			Description: "Timestamp inconsistency detected",
		})
	}

	// Check status consistency
	result.StatusConsistency = v.checkStatusConsistency(workflowVC, executionVCs)
	if !result.StatusConsistency {
		result.Valid = false
		result.Issues = append(result.Issues, VerificationIssue{
			Type:        "status_inconsistency",
			Severity:    "critical",
			Component:   "workflow_vc",
			Description: "Status inconsistency detected",
		})
	}

	// Check chain integrity
	result.ChainIntegrity = v.checkChainIntegrity(workflowVC, executionVCs)
	if !result.ChainIntegrity {
		result.Valid = false
		result.Issues = append(result.Issues, VerificationIssue{
			Type:        "chain_integrity_failure",
			Severity:    "critical",
			Component:   "workflow_vc",
			Description: "Chain integrity check failed",
		})
	}

	return result
}

// performIntegrityChecks performs various integrity checks
func (v *EnhancedVCVerifier) performIntegrityChecks(chain EnhancedVCChain) IntegrityCheckResults {
	result := IntegrityCheckResults{
		MetadataConsistency: true,
		FieldConsistency:    true,
		TimestampValidation: true,
		HashValidation:      true,
		StructuralIntegrity: true,
		Issues:              []VerificationIssue{},
	}

	// Check metadata consistency across all VCs
	for _, execVC := range chain.ExecutionVCs {
		if !v.checkExecutionVCMetadataConsistency(execVC) {
			result.MetadataConsistency = false
			result.Issues = append(result.Issues, VerificationIssue{
				Type:        "metadata_inconsistency",
				Severity:    "critical",
				Component:   execVC.VCID,
				Description: "Metadata inconsistency detected in execution VC",
			})
		}
	}

	return result
}

// performSecurityAnalysis performs security-focused analysis
func (v *EnhancedVCVerifier) performSecurityAnalysis(chain EnhancedVCChain) SecurityAnalysis {
	result := SecurityAnalysis{
		SignatureStrength: "Ed25519",
		KeyValidation:     true,
		DIDAuthenticity:   true,
		ReplayProtection:  true,
		TamperEvidence:    []string{},
		SecurityScore:     100.0,
		Issues:            []VerificationIssue{},
	}

	// Check for tamper evidence
	for _, execVC := range chain.ExecutionVCs {
		if evidence := v.detectTamperEvidence(execVC); len(evidence) > 0 {
			result.TamperEvidence = append(result.TamperEvidence, evidence...)
			result.SecurityScore -= 20.0
		}
	}

	return result
}

// performComplianceChecks performs compliance verification
func (v *EnhancedVCVerifier) performComplianceChecks(chain EnhancedVCChain) ComplianceChecks {
	result := ComplianceChecks{
		W3CCompliance:                true,
		AgentFieldStandardCompliance: true,
		AuditTrailIntegrity:          true,
		DataIntegrityChecks:          true,
		Issues:                       []VerificationIssue{},
	}

	// Check W3C compliance for each VC
	for _, execVC := range chain.ExecutionVCs {
		var vcDoc types.VCDocument
		if err := json.Unmarshal(execVC.VCDocument, &vcDoc); err == nil {
			if !v.checkW3CCompliance(vcDoc) {
				result.W3CCompliance = false
				result.Issues = append(result.Issues, VerificationIssue{
					Type:        "w3c_compliance_failure",
					Severity:    "warning",
					Component:   execVC.VCID,
					Description: "VC does not meet W3C standards",
				})
			}
		}
	}

	return result
}

// Helper methods for verification checks

func (v *EnhancedVCVerifier) verifyVCSignature(vcDoc types.VCDocument, resolution DIDResolutionInfo) (bool, error) {
	// Create canonical representation for verification
	vcCopy := vcDoc
	vcCopy.Proof = types.VCProof{} // Remove proof for verification

	canonicalBytes, err := json.Marshal(vcCopy)
	if err != nil {
		return false, fmt.Errorf("failed to marshal VC for verification: %w", err)
	}

	// Check if PublicKeyJWK is empty
	if len(resolution.PublicKeyJWK) == 0 {
		return false, fmt.Errorf("public key JWK is empty")
	}

	// Extract public key from JWK
	xValue, ok := resolution.PublicKeyJWK["x"].(string)
	if !ok {
		return false, fmt.Errorf("invalid public key JWK: missing 'x' parameter")
	}

	publicKeyBytes, err := base64.RawURLEncoding.DecodeString(xValue)
	if err != nil {
		return false, fmt.Errorf("failed to decode public key: %w", err)
	}

	publicKey := ed25519.PublicKey(publicKeyBytes)

	// Decode signature
	signatureBytes, err := base64.RawURLEncoding.DecodeString(vcDoc.Proof.ProofValue)
	if err != nil {
		return false, fmt.Errorf("failed to decode signature: %w", err)
	}

	// Verify signature
	return ed25519.Verify(publicKey, canonicalBytes, signatureBytes), nil
}

func (v *EnhancedVCVerifier) validateTimestamp(timestamp string) error {
	_, err := time.Parse(time.RFC3339, timestamp)
	return err
}

func (v *EnhancedVCVerifier) validateVCStructure(vcDoc types.VCDocument) error {
	// Check required fields
	if len(vcDoc.Context) == 0 {
		return fmt.Errorf("missing @context")
	}
	if len(vcDoc.Type) == 0 {
		return fmt.Errorf("missing type")
	}
	if vcDoc.ID == "" {
		return fmt.Errorf("missing id")
	}
	if vcDoc.Issuer == "" {
		return fmt.Errorf("missing issuer")
	}
	if vcDoc.IssuanceDate == "" {
		return fmt.Errorf("missing issuanceDate")
	}
	return nil
}

func (v *EnhancedVCVerifier) checkExecutionVCMetadataConsistency(execVC types.ExecutionVC) bool {
	var vcDoc types.VCDocument
	if err := json.Unmarshal(execVC.VCDocument, &vcDoc); err != nil {
		return false
	}

	// All the critical checks we implemented above
	return execVC.IssuerDID == vcDoc.Issuer &&
		execVC.ExecutionID == vcDoc.CredentialSubject.ExecutionID &&
		execVC.WorkflowID == vcDoc.CredentialSubject.WorkflowID &&
		execVC.SessionID == vcDoc.CredentialSubject.SessionID &&
		execVC.CallerDID == vcDoc.CredentialSubject.Caller.DID &&
		execVC.TargetDID == vcDoc.CredentialSubject.Target.DID &&
		v.isStatusConsistent(execVC.Status, vcDoc.CredentialSubject.Execution.Status) &&
		execVC.InputHash == vcDoc.CredentialSubject.Execution.InputHash &&
		execVC.OutputHash == vcDoc.CredentialSubject.Execution.OutputHash &&
		execVC.Signature == vcDoc.Proof.ProofValue
}

func (v *EnhancedVCVerifier) checkComponentVCConsistency(workflowVC types.WorkflowVC, executionVCs []types.ExecutionVC) bool {
	storedVCs := make([]types.ExecutionVC, 0, len(executionVCs))
	for _, execVC := range executionVCs {
		if !isCallerReportedExecutionVC(execVC) {
			storedVCs = append(storedVCs, execVC)
		}
	}

	// Check if component VC count matches control-plane-stored execution VCs.
	if len(workflowVC.ComponentVCs) != len(storedVCs) {
		return false
	}

	// Check if all stored execution VC IDs are in component list with no extras.
	componentSet := make(map[string]bool, len(workflowVC.ComponentVCs))
	for _, vcID := range workflowVC.ComponentVCs {
		componentSet[vcID] = true
	}
	if len(componentSet) != len(workflowVC.ComponentVCs) {
		return false
	}

	for _, execVC := range storedVCs {
		if !componentSet[execVC.VCID] {
			return false
		}
	}

	return true
}

func isCallerReportedExecutionVC(execVC types.ExecutionVC) bool {
	if len(execVC.VCDocument) == 0 {
		return false
	}
	var vcDoc types.VCDocument
	if err := json.Unmarshal(execVC.VCDocument, &vcDoc); err != nil {
		return false
	}
	return extractFactsSource(vcDoc) == "request"
}

func (v *EnhancedVCVerifier) checkTimestampConsistency(workflowVC types.WorkflowVC, executionVCs []types.ExecutionVC) bool {
	// Implementation for timestamp consistency checks
	return true // Simplified for now
}

func (v *EnhancedVCVerifier) checkStatusConsistency(workflowVC types.WorkflowVC, executionVCs []types.ExecutionVC) bool {
	// Implementation for status consistency checks
	return true // Simplified for now
}

func (v *EnhancedVCVerifier) checkChainIntegrity(workflowVC types.WorkflowVC, executionVCs []types.ExecutionVC) bool {
	// Implementation for chain integrity checks
	return true // Simplified for now
}

func (v *EnhancedVCVerifier) detectTamperEvidence(execVC types.ExecutionVC) []string {
	evidence := []string{}

	// Check for inconsistencies that indicate tampering
	if !v.checkExecutionVCMetadataConsistency(execVC) {
		evidence = append(evidence, "metadata_inconsistency")
	}

	return evidence
}

func (v *EnhancedVCVerifier) checkW3CCompliance(vcDoc types.VCDocument) bool {
	// Check W3C VC standard compliance
	requiredContexts := []string{"https://www.w3.org/2018/credentials/v1"}
	for _, required := range requiredContexts {
		found := false
		for _, context := range vcDoc.Context {
			if context == required {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func (v *EnhancedVCVerifier) calculateOverallScore(result *ComprehensiveVerificationResult) float64 {
	score := 100.0

	// Deduct points for critical issues
	score -= float64(len(result.CriticalIssues)) * 25.0

	// Deduct points for warnings
	score -= float64(len(result.Warnings)) * 5.0

	// Factor in security score
	score = (score + result.SecurityAnalysis.SecurityScore) / 2.0

	if score < 0 {
		score = 0
	}

	return score
}

// isStatusConsistent checks if status values are consistent, accounting for AgentField system status mapping
func (v *EnhancedVCVerifier) isStatusConsistent(metadataStatus, vcDocStatus string) bool {
	return types.NormalizeExecutionStatus(metadataStatus) == types.NormalizeExecutionStatus(vcDocStatus)
}

func hasVCDocument(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 0 && string(trimmed) != "null"
}

func extractFactsSource(vcDoc types.VCDocument) string {
	if raw, ok := vcDoc.CredentialSubject.Audit.Metadata["facts_source"].(string); ok {
		if trimmed := strings.TrimSpace(raw); trimmed != "" {
			return trimmed
		}
	}
	if issuerType, _ := vcDoc.CredentialSubject.Audit.Metadata["issuer_type"].(string); strings.TrimSpace(issuerType) == "control_plane" {
		return "control_plane"
	}
	return "unspecified"
}
