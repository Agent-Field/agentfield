package cli

import (
	"bytes"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/didkey"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/spf13/cobra"
)

// NewVCCommand creates the vc command with subcommands
func NewVCCommand() *cobra.Command {
	vcCmd := &cobra.Command{
		Use:   "vc",
		Short: "Verifiable Credential operations",
		Long:  `Commands for working with AgentField Verifiable Credentials (VCs)`,
	}

	vcCmd.AddCommand(NewVCVerifyCommand())
	return vcCmd
}

// NewVerifyAliasCommand exposes `af verify <file>` as a top-level alias for
// `af vc verify <file>`. The trigger plugin documentation (and longstanding
// muscle memory) refers to the verifier as just `af verify` — without an
// alias, that command flat-out errors with "unknown command", which trips
// up operators who copy-paste from docs. The flag set + run target are
// inherited from the canonical subcommand, so the two paths are guaranteed
// to stay behaviourally identical.
func NewVerifyAliasCommand() *cobra.Command {
	canonical := NewVCVerifyCommand()
	canonical.Use = "verify <vc-file.json>"
	canonical.Long = canonical.Long + "\n\nThis is an alias for `af vc verify` — both produce identical output."
	return canonical
}

// NewVCVerifyCommand creates the vc verify subcommand
func NewVCVerifyCommand() *cobra.Command {
	var outputFormat string
	var resolveWeb bool
	var didResolver string
	var verbose bool
	var trustedIssuers []string

	verifyCmd := &cobra.Command{
		Use:   "verify <vc-file.json>",
		Short: "Verify a AgentField Verifiable Credential",
		Long: `Verify the cryptographic signature and integrity of a AgentField Verifiable Credential.
This command supports offline verification with bundled DIDs and optional pinned trusted issuers (--issuer).`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			vcFilePath := args[0]
			options := VerifyOptions{
				OutputFormat:   outputFormat,
				ResolveWeb:     resolveWeb,
				Resolver:       didResolver,
				Verbose:        verbose,
				TrustedIssuers: trustedIssuers,
			}
			return verifyVC(vcFilePath, options)
		},
	}

	verifyCmd.Flags().StringVarP(&outputFormat, "format", "f", "json", "Output format (json, pretty)")
	verifyCmd.Flags().BoolVar(&resolveWeb, "resolve-web", false, "Resolve all DIDs from web")
	verifyCmd.Flags().StringVar(&didResolver, "did-resolver", "", "Custom DID resolver URL")
	verifyCmd.Flags().BoolVarP(&verbose, "verbose", "v", false, "Verbose output with verification steps")
	verifyCmd.Flags().StringArrayVar(&trustedIssuers, "issuer", nil, "Trusted issuer DID (repeatable; pin a control-plane or agent DID)")
	return verifyCmd
}

// VerifyOptions holds verification configuration
type VerifyOptions struct {
	OutputFormat   string
	ResolveWeb     bool
	Resolver       string
	Verbose        bool
	TrustedIssuers []string
	// TrustedIssuerFunc optionally evaluates dynamic trust for an issuer DID
	// (e.g., server-side verify-audit matching a stored legacy receipt).
	TrustedIssuerFunc func(issuerDID string, execVC *types.ExecutionVC) bool
	// TrustedWorkflowIssuerFunc optionally evaluates dynamic trust for a
	// workflow VC issuer DID (e.g., server-side verify-audit matching a stored
	// legacy workflow VC by id, issuer, signature, and whole-document hash).
	TrustedWorkflowIssuerFunc func(issuerDID string, workflowVC *types.WorkflowVC) bool
	// ServerMode marks server-side HTTP verification (verify-audit), where
	// untrusted issuers report "valid signature, issuer not trusted" rather
	// than CLI --issuer pin hints.
	ServerMode bool
}

// DIDResolutionInfo represents DID resolution information
type DIDResolutionInfo struct {
	DID          string                 `json:"did"`
	Method       string                 `json:"method"`
	PublicKeyJWK map[string]interface{} `json:"public_key_jwk"`
	WebURL       string                 `json:"web_url,omitempty"`
	CachedAt     string                 `json:"cached_at,omitempty"`
	ResolvedFrom string                 `json:"resolved_from"`
}

// EnhancedVCChain represents a VC chain with DID resolution bundle
type EnhancedVCChain struct {
	WorkflowID           string                       `json:"workflow_id"`
	GeneratedAt          string                       `json:"generated_at"`
	TotalExecutions      int                          `json:"total_executions"`
	CompletedExecutions  int                          `json:"completed_executions"`
	WorkflowStatus       string                       `json:"workflow_status"`
	ExecutionVCs         []types.ExecutionVC          `json:"execution_vcs"`
	ComponentVCs         []types.ExecutionVC          `json:"component_vcs,omitempty"`
	WorkflowVC           types.WorkflowVC             `json:"workflow_vc"`
	DIDResolutionBundle  map[string]DIDResolutionInfo `json:"did_resolution_bundle,omitempty"`
	VerificationMetadata VerificationMetadata         `json:"verification_metadata,omitempty"`
}

// VerificationMetadata contains metadata about the verification process.
type VerificationMetadata = types.VerificationMetadata

// VCVerificationResult represents the comprehensive verification result
type VCVerificationResult struct {
	Valid               bool                             `json:"valid"`
	Type                string                           `json:"type"`
	WorkflowID          string                           `json:"workflow_id,omitempty"`
	SignatureValid      bool                             `json:"signature_valid"`
	IssuerTrusted       bool                             `json:"issuer_trusted"`
	FormatValid         bool                             `json:"format_valid"`
	CallerReportedFacts bool                             `json:"caller_reported_facts,omitempty"`
	Message             string                           `json:"message"`
	Error               string                           `json:"error,omitempty"`
	Warnings            []string                         `json:"warnings,omitempty"`
	VerifiedAt          string                           `json:"verified_at"`
	ComponentResults    []ComponentVerification          `json:"component_results,omitempty"`
	DIDResolutions      []DIDResolutionResult            `json:"did_resolutions,omitempty"`
	VerificationSteps   []VerificationStep               `json:"verification_steps,omitempty"`
	Summary             VerificationSummary              `json:"summary"`
	Comprehensive       *ComprehensiveVerificationResult `json:"comprehensive,omitempty"`
	// UnresolvedDIDs lists DIDs the exported chain declares as unresolvable.
	// When non-empty the chain is not fully verifiable and Valid is false.
	UnresolvedDIDs []string `json:"unresolved_dids,omitempty"`
}

// ComponentVerification represents verification result for a single component
type ComponentVerification struct {
	VCID           string `json:"vc_id"`
	ExecutionID    string `json:"execution_id"`
	IssuerDID      string `json:"issuer_did"`
	Valid          bool   `json:"valid"`
	SignatureValid bool   `json:"signature_valid"`
	IssuerTrusted  bool   `json:"issuer_trusted"`
	FormatValid    bool   `json:"format_valid"`
	FactsSource    string `json:"facts_source,omitempty"`
	CallerReported bool   `json:"caller_reported,omitempty"`
	Status         string `json:"status"`
	DurationMS     int    `json:"duration_ms"`
	Timestamp      string `json:"timestamp"`
	Error          string `json:"error,omitempty"`
}

// DIDResolutionResult represents the result of DID resolution
type DIDResolutionResult struct {
	DID          string `json:"did"`
	Method       string `json:"method"`
	ResolvedFrom string `json:"resolved_from"`
	Success      bool   `json:"success"`
	Error        string `json:"error,omitempty"`
	WebURL       string `json:"web_url,omitempty"`
}

// VerificationStep represents a single step in the verification process
type VerificationStep struct {
	Step        int    `json:"step"`
	Description string `json:"description"`
	Success     bool   `json:"success"`
	Details     string `json:"details,omitempty"`
	Error       string `json:"error,omitempty"`
}

// VerificationSummary provides a high-level summary
type VerificationSummary struct {
	TotalComponents int `json:"total_components"`
	ValidComponents int `json:"valid_components"`
	TotalDIDs       int `json:"total_dids"`
	ResolvedDIDs    int `json:"resolved_dids"`
	TotalSignatures int `json:"total_signatures"`
	ValidSignatures int `json:"valid_signatures"`
}

func verifyVC(vcFilePath string, options VerifyOptions) error {
	if err := validateTrustedIssuerPins(options.TrustedIssuers); err != nil {
		return err
	}

	step1 := VerificationStep{Step: 1, Description: "Reading VC file"}
	vcData, err := os.ReadFile(vcFilePath)
	if err != nil {
		result := VCVerificationResult{
			VerifiedAt:        time.Now().UTC().Format(time.RFC3339),
			VerificationSteps: []VerificationStep{},
			DIDResolutions:    []DIDResolutionResult{},
			ComponentResults:  []ComponentVerification{},
		}
		step1.Success = false
		step1.Error = fmt.Sprintf("Failed to read VC file: %v", err)
		result.VerificationSteps = append(result.VerificationSteps, step1)
		result.Valid = false
		result.Error = step1.Error
		return outputResult(result, options)
	}
	step1.Success = true
	step1.Details = fmt.Sprintf("Read %d bytes from %s", len(vcData), vcFilePath)

	result := VerifyProvenanceJSON(vcData, options)
	result.VerificationSteps = append([]VerificationStep{step1}, result.VerificationSteps...)
	return outputResult(result, options)
}

func collectUniqueDIDs(chain EnhancedVCChain) []string {
	didSet := make(map[string]bool)
	var dids []string

	// Collect from execution VCs
	for _, execVC := range chain.ExecutionVCs {
		var vcDoc types.VCDocument
		if err := json.Unmarshal(execVC.VCDocument, &vcDoc); err == nil {
			if !didSet[vcDoc.Issuer] {
				didSet[vcDoc.Issuer] = true
				dids = append(dids, vcDoc.Issuer)
			}
		}
	}

	// Collect from workflow VC
	if chain.WorkflowVC.VCDocument != nil {
		var workflowVCDoc types.WorkflowVCDocument
		if err := json.Unmarshal(chain.WorkflowVC.VCDocument, &workflowVCDoc); err == nil {
			if !didSet[workflowVCDoc.Issuer] {
				didSet[workflowVCDoc.Issuer] = true
				dids = append(dids, workflowVCDoc.Issuer)
			}
		}
	}

	return dids
}

func resolveDID(did string, bundle map[string]DIDResolutionInfo, options VerifyOptions) (DIDResolutionInfo, error) {
	if options.ResolveWeb {
		return DIDResolutionInfo{}, fmt.Errorf("web DID resolution is disabled in this CLI verifier; use bundled DID resolution instead")
	}
	if options.Resolver != "" {
		return DIDResolutionInfo{}, fmt.Errorf("custom DID resolvers are disabled in this CLI verifier; use bundled DID resolution instead")
	}

	// 1. did:web always requires web resolution; never trust bundled keys for did:web issuers.
	if strings.HasPrefix(did, "did:web:") {
		return resolveWebDID(did)
	}

	// 2. Self-certifying Ed25519 did:key:z...: the key decoded from the identifier
	// itself always wins. A bundle entry that disagrees with it is an error.
	if resolution, ok := resolveSelfContainedDIDKey(did); ok {
		if bundle != nil {
			if bundled, exists := bundle[did]; exists {
				if err := verifyBundledKeyMatchesDIDKey(did, resolution, bundled); err != nil {
					return DIDResolutionInfo{}, err
				}
			}
		}
		return resolution, nil
	}
	if strings.HasPrefix(did, "did:key:z") {
		return DIDResolutionInfo{}, fmt.Errorf("DID resolution failed: malformed did:key identifier %s", did)
	}

	// 3. Fallback: use bundled resolution for legacy/non-self-certifying DIDs.
	if bundle != nil {
		if resolution, exists := bundle[did]; exists {
			resolution.ResolvedFrom = "bundled"
			return resolution, nil
		}
	}

	return DIDResolutionInfo{}, fmt.Errorf("DID resolution failed: no resolution method available for %s", did)
}

// verifyBundledKeyMatchesDIDKey ensures a did_resolution_bundle entry for a
// self-certifying did:key agrees with the key embedded in the DID itself.
func verifyBundledKeyMatchesDIDKey(did string, decoded, bundled DIDResolutionInfo) error {
	expectedX, _ := decoded.PublicKeyJWK["x"].(string)
	expectedKey, err := base64.RawURLEncoding.DecodeString(expectedX)
	if err != nil {
		return fmt.Errorf("internal error decoding did:key %s: %w", did, err)
	}
	if len(bundled.PublicKeyJWK) == 0 {
		return fmt.Errorf("bundled key does not match did:key %s: missing public key JWK", did)
	}
	if kty, ok := bundled.PublicKeyJWK["kty"].(string); ok && kty != "" && kty != "OKP" {
		return fmt.Errorf("bundled key does not match did:key %s: unexpected kty %q", did, kty)
	}
	if crv, ok := bundled.PublicKeyJWK["crv"].(string); ok && crv != "" && crv != "Ed25519" {
		return fmt.Errorf("bundled key does not match did:key %s: unexpected crv %q", did, crv)
	}
	bundledX, ok := bundled.PublicKeyJWK["x"].(string)
	if !ok || bundledX == "" {
		return fmt.Errorf("bundled key does not match did:key %s: missing 'x' parameter", did)
	}
	bundledKey, err := base64.RawURLEncoding.DecodeString(bundledX)
	if err != nil || !bytes.Equal(expectedKey, bundledKey) {
		return fmt.Errorf("bundled key does not match did:key %s", did)
	}
	return nil
}

// validateTrustedIssuerPins ensures every user-supplied --issuer pin is a
// well-formed DID before any verification work begins.
func validateTrustedIssuerPins(pins []string) error {
	for _, pin := range pins {
		if _, err := validatePinnedDID(pin); err != nil {
			return err
		}
	}
	return nil
}

// validatePinnedDID validates a user-supplied --issuer pin value.
// It enforces W3C DID syntax (did:<method>:<method-specific-id>) with no
// whitespace, and when the pin uses the did:key:z... multibase form, requires
// a valid Ed25519 key payload (standard base58btc or AgentField base64url).
func validatePinnedDID(raw string) (string, error) {
	if raw == "" || strings.TrimSpace(raw) != raw || strings.ContainsAny(raw, " \t\r\n") {
		return "", fmt.Errorf("invalid --issuer DID %q: must be a well-formed DID (e.g., did:key:...)", raw)
	}
	parts := strings.SplitN(raw, ":", 3)
	if len(parts) != 3 || parts[0] != "did" || parts[1] == "" || parts[2] == "" {
		return "", fmt.Errorf("invalid --issuer DID %q: must be a well-formed DID (e.g., did:key:...)", raw)
	}
	for _, r := range parts[1] {
		if !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9')) {
			return "", fmt.Errorf("invalid --issuer DID %q: invalid DID method %q", raw, parts[1])
		}
	}
	if strings.HasPrefix(parts[2], ":") || strings.HasSuffix(parts[2], ":") {
		return "", fmt.Errorf("invalid --issuer DID %q: invalid method-specific identifier", raw)
	}
	for _, r := range parts[2] {
		isValid := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') ||
			r == '.' || r == '-' || r == '_' || r == ':' || r == '%'
		if !isValid {
			return "", fmt.Errorf("invalid --issuer DID %q: invalid character in method-specific identifier", raw)
		}
	}
	if strings.HasPrefix(raw, "did:key:z") {
		if _, ok := decodeDIDKeyEd25519(raw); !ok {
			return "", fmt.Errorf("invalid --issuer DID %q: malformed did:key identifier", raw)
		}
	}
	return raw, nil
}

// resolveSelfContainedDIDKey decodes an Ed25519 public key from either standard
// multibase base58btc did:key:z... (0xed01 || 32-byte pubkey) or AgentField's
// base64url did:key:z... format so standalone receipts verify offline without a bundle.
func resolveSelfContainedDIDKey(did string) (DIDResolutionInfo, bool) {
	pubKey, ok := decodeDIDKeyEd25519(did)
	if !ok {
		return DIDResolutionInfo{}, false
	}
	return DIDResolutionInfo{
		DID:    did,
		Method: "key",
		PublicKeyJWK: map[string]interface{}{
			"kty": "OKP",
			"crv": "Ed25519",
			"x":   base64.RawURLEncoding.EncodeToString(pubKey),
			"use": "sig",
			"alg": "EdDSA",
		},
		ResolvedFrom: "did_key",
	}, true
}

// decodeDIDKeyEd25519 extracts the 32-byte Ed25519 public key from a did:key:z...
// identifier using the shared bounded decoder.
func decodeDIDKeyEd25519(did string) (ed25519.PublicKey, bool) {
	pubKey, err := didkey.DecodeEd25519PublicKey(did)
	if err != nil {
		return nil, false
	}
	return pubKey, true
}

func resolveWebDID(did string) (DIDResolutionInfo, error) {
	// Parse did:web:domain:path format
	parts := strings.Split(did, ":")
	if len(parts) < 3 {
		return DIDResolutionInfo{}, fmt.Errorf("invalid did:web format")
	}

	domain, err := url.PathUnescape(parts[2])
	if err != nil {
		return DIDResolutionInfo{}, fmt.Errorf("invalid did:web domain: %w", err)
	}
	path := "/.well-known/did.json"

	if len(parts) > 3 {
		path = "/" + strings.Join(parts[3:], "/") + "/did.json"
	}

	didURL := fmt.Sprintf("https://%s%s", domain, path)
	return DIDResolutionInfo{}, fmt.Errorf("did:web online resolution is disabled in this CLI verifier; use bundled DID resolution for %s (%s)", did, didURL)
}

func resolveKeyDID(did string) (DIDResolutionInfo, error) {
	// Extract the key from did:key format
	if !strings.HasPrefix(did, "did:key:") {
		return DIDResolutionInfo{}, fmt.Errorf("invalid did:key format")
	}

	// For now, return a placeholder - in a full implementation,
	// we would decode the multibase-encoded key
	return DIDResolutionInfo{
		DID:          did,
		Method:       "key",
		ResolvedFrom: "local",
		// PublicKeyJWK would be extracted from the key encoding
	}, fmt.Errorf("did:key resolution not fully implemented")
}

//nolint:unused // Reserved for future signature verification
func verifyVCSignature(vcDoc types.VCDocument, resolution DIDResolutionInfo) (bool, error) {
	// Create canonical representation for verification
	vcCopy := vcDoc
	vcCopy.Proof = types.VCProof{} // Remove proof for verification

	canonicalBytes, err := json.Marshal(vcCopy)
	if err != nil {
		return false, fmt.Errorf("failed to marshal VC for verification: %w", err)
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

//nolint:unused // Reserved for future signature verification
func verifyWorkflowVCSignature(vcDoc types.WorkflowVCDocument, resolution DIDResolutionInfo) (bool, error) {
	// Create canonical representation for verification
	vcCopy := vcDoc
	vcCopy.Proof = types.VCProof{} // Remove proof for verification

	canonicalBytes, err := json.Marshal(vcCopy)
	if err != nil {
		return false, fmt.Errorf("failed to marshal workflow VC for verification: %w", err)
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

func getDIDMethod(did string) string {
	parts := strings.Split(did, ":")
	if len(parts) >= 2 {
		return parts[1]
	}
	return "unknown"
}

func convertLegacyChain(legacy types.WorkflowVCChainResponse) EnhancedVCChain {
	chain := EnhancedVCChain{
		WorkflowID:          legacy.WorkflowID,
		GeneratedAt:         time.Now().UTC().Format(time.RFC3339),
		TotalExecutions:     len(legacy.ComponentVCs),
		CompletedExecutions: len(legacy.ComponentVCs),
		WorkflowStatus:      legacy.Status,
		ExecutionVCs:        legacy.ComponentVCs,
		ComponentVCs:        legacy.ComponentVCs,
		WorkflowVC:          legacy.WorkflowVC,
	}
	if len(legacy.DIDResolutionBundle) > 0 {
		chain.DIDResolutionBundle = mergeDIDBundle(chain.DIDResolutionBundle, legacy.DIDResolutionBundle)
	}
	if legacy.VerificationMetadata != nil {
		chain.VerificationMetadata = *legacy.VerificationMetadata
	}
	return chain
}

func normalizeEnhancedChain(chain *EnhancedVCChain) {
	if chain == nil {
		return
	}

	// Keep both execution/component aliases in sync for backwards compatibility
	switch {
	case len(chain.ExecutionVCs) == 0 && len(chain.ComponentVCs) > 0:
		chain.ExecutionVCs = chain.ComponentVCs
	case len(chain.ComponentVCs) == 0 && len(chain.ExecutionVCs) > 0:
		chain.ComponentVCs = chain.ExecutionVCs
	}

	// Populate counts if omitted
	if chain.TotalExecutions == 0 {
		chain.TotalExecutions = len(chain.ExecutionVCs)
	}
	if chain.CompletedExecutions == 0 {
		chain.CompletedExecutions = len(chain.ExecutionVCs)
	}

	// Default workflow status from workflow VC if empty
	if chain.WorkflowStatus == "" && chain.WorkflowVC.Status != "" {
		chain.WorkflowStatus = chain.WorkflowVC.Status
	}
}

// vcExitFunc exits the process on CLI verification failure; stubbed in tests
// so a regression cannot terminate the test binary.
var vcExitFunc = os.Exit

func outputResult(result VCVerificationResult, options VerifyOptions) error {
	switch options.OutputFormat {
	case "pretty":
		return outputPretty(result, options.Verbose)
	case "json":
		fallthrough
	default:
		return outputJSON(result)
	}
}

func outputJSON(result VCVerificationResult) error {
	jsonData, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal result: %v", err)
	}
	fmt.Println(string(jsonData))
	if warning := unresolvedDIDsWarning(result); warning != "" {
		fmt.Fprintln(os.Stderr, warning)
	}

	// Exit with appropriate code
	if !result.Valid {
		vcExitFunc(1)
	}
	return nil
}

// unresolvedDIDsWarning returns a one-line warning (plus the DID list) for a
// chain that declares unresolvable DIDs, or "" when there are none.
func unresolvedDIDsWarning(result VCVerificationResult) string {
	if len(result.UnresolvedDIDs) == 0 {
		return ""
	}
	return fmt.Sprintf("WARNING: this audit chain cannot be fully verified: %d DID(s) could not be resolved: %s",
		len(result.UnresolvedDIDs), strings.Join(result.UnresolvedDIDs, ", "))
}

func outputPretty(result VCVerificationResult, verbose bool) error {
	renderPrettyResult(os.Stdout, result, verbose)

	// Exit with appropriate code
	if !result.Valid {
		vcExitFunc(1)
	}
	return nil
}

func renderPrettyResult(w io.Writer, result VCVerificationResult, verbose bool) {
	// Status indicator
	status := "❌ INVALID"
	if result.Valid {
		status = "✅ VALID"
	}

	fmt.Fprintf(w, "AgentField VC Verification: %s\n", status)
	fmt.Fprintf(w, "Type: %s\n", result.Type)

	if result.WorkflowID != "" {
		fmt.Fprintf(w, "Workflow ID: %s\n", result.WorkflowID)
	}

	fmt.Fprintf(w, "Format Valid: %t\n", result.FormatValid)
	fmt.Fprintf(w, "Signature Valid: %t\n", result.SignatureValid)
	fmt.Fprintf(w, "Issuer Trusted: %t\n", result.IssuerTrusted)
	if result.CallerReportedFacts {
		fmt.Fprintf(w, "Facts Source: facts reported by the caller (not observed by the control plane)\n")
	}
	fmt.Fprintf(w, "Message: %s\n", result.Message)

	if result.Error != "" {
		fmt.Fprintf(w, "Error: %s\n", result.Error)
	}
	for _, warning := range result.Warnings {
		fmt.Fprintf(w, "Warning: %s\n", warning)
	}
	if warning := unresolvedDIDsWarning(result); warning != "" {
		fmt.Fprintln(w, warning)
	}

	// Summary
	fmt.Fprintf(w, "\nSummary:\n")
	fmt.Fprintf(w, "  Components: %d/%d valid\n", result.Summary.ValidComponents, result.Summary.TotalComponents)
	fmt.Fprintf(w, "  DIDs: %d/%d resolved\n", result.Summary.ResolvedDIDs, result.Summary.TotalDIDs)
	fmt.Fprintf(w, "  Signatures: %d/%d valid\n", result.Summary.ValidSignatures, result.Summary.TotalSignatures)

	if len(result.ComponentResults) > 0 && !verbose {
		fmt.Fprintf(w, "\nReceipts:\n")
		for _, comp := range result.ComponentResults {
			compStatus := "✅"
			if !comp.Valid {
				compStatus = "❌"
			}
			fmt.Fprintf(w, "  %s %s (%s) - %s [%s]\n", compStatus, comp.VCID, comp.ExecutionID, comp.Status, formatFactsSourceLabel(comp))
		}
	}

	if verbose {
		fmt.Fprintf(w, "\nVerification Steps:\n")
		for _, step := range result.VerificationSteps {
			status := "✅"
			if !step.Success {
				status = "❌"
			}
			fmt.Fprintf(w, "  %s Step %d: %s\n", status, step.Step, step.Description)
			if step.Details != "" {
				fmt.Fprintf(w, "    Details: %s\n", step.Details)
			}
			if step.Error != "" {
				fmt.Fprintf(w, "    Error: %s\n", step.Error)
			}
		}

		if len(result.DIDResolutions) > 0 {
			fmt.Fprintf(w, "\nDID Resolutions:\n")
			for _, resolution := range result.DIDResolutions {
				status := "✅"
				if !resolution.Success {
					status = "❌"
				}
				fmt.Fprintf(w, "  %s %s (%s) - %s\n", status, resolution.DID, resolution.Method, resolution.ResolvedFrom)
				if resolution.Error != "" {
					fmt.Fprintf(w, "    Error: %s\n", resolution.Error)
				}
			}
		}

		if len(result.ComponentResults) > 0 {
			fmt.Fprintf(w, "\nComponent Verification:\n")
			for _, comp := range result.ComponentResults {
				status := "✅"
				if !comp.Valid {
					status = "❌"
				}
				fmt.Fprintf(w, "  %s %s (%s) - %s [%s]\n", status, comp.VCID, comp.ExecutionID, comp.Status, formatFactsSourceLabel(comp))
				if comp.Error != "" {
					fmt.Fprintf(w, "    Error: %s\n", comp.Error)
				}
			}
		}
	}

	fmt.Fprintf(w, "\nVerified At: %s\n", result.VerifiedAt)
}

func formatFactsSourceLabel(comp ComponentVerification) string {
	if comp.CallerReported {
		return "facts_source=request: facts reported by the caller"
	}
	if comp.FactsSource != "" {
		return "facts_source=" + comp.FactsSource
	}
	return "facts_source=unspecified"
}
