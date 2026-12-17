package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"

	"github.com/gin-gonic/gin"
	"github.com/go-playground/validator/v10"
)

// orphanReapWG tracks deferred orphan-reap goroutines so tests can wait for
// them before swapping globals. Only non-parallel tests call Wait.
var orphanReapWG sync.WaitGroup

// readCloser wraps a reader to implement io.ReadCloser
type readCloser struct {
	io.Reader
}

func (rc *readCloser) Close() error {
	return nil
}

var validate = validator.New()

// validateCallbackURL validates that a callback URL is properly formatted.
func validateCallbackURL(baseURL string) error {
	_, err := agenturl.Validate(context.Background(), baseURL)
	return err
}

func extractPortFromURL(rawURL string) string {
	if rawURL == "" {
		return ""
	}

	parsed, err := url.Parse(rawURL)
	if err != nil {
		return ""
	}

	if parsed.Port() != "" {
		return parsed.Port()
	}

	switch parsed.Scheme {
	case "https":
		return "443"
	case "http":
		return "80"
	default:
		return ""
	}
}

func gatherCallbackCandidates(baseURL string, discovery *types.CallbackDiscoveryInfo, clientIP string) ([]string, string) {
	seen := make(map[string]struct{})
	candidates := make([]string, 0)

	defaultPort := extractPortFromURL(baseURL)

	add := func(candidate string) {
		// Endpoint whitespace is rejected, never silently trimmed.
		if strings.TrimSpace(candidate) == "" {
			return
		}
		if _, exists := seen[candidate]; exists {
			return
		}
		seen[candidate] = struct{}{}
		candidates = append(candidates, candidate)
	}

	add(baseURL)

	if discovery != nil {
		if discovery.Preferred != "" {
			add(discovery.Preferred)
			if defaultPort == "" {
				defaultPort = extractPortFromURL(discovery.Preferred)
			}
		}
		for _, candidate := range discovery.Candidates {
			add(candidate)
			if defaultPort == "" {
				defaultPort = extractPortFromURL(candidate)
			}
		}
	}

	if clientIP != "" && defaultPort != "" {
		add((&url.URL{Scheme: "http", Host: net.JoinHostPort(clientIP, defaultPort)}).String())
	}

	return candidates, defaultPort
}

func normalizeCandidate(raw string, defaultPort string) (string, error) {
	if raw == "" {
		return "", fmt.Errorf("empty candidate")
	}

	if strings.ContainsFunc(raw, func(r rune) bool { return r <= ' ' }) {
		return "", fmt.Errorf("candidate contains whitespace")
	}
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	normalized, err := agenturl.Normalize(raw)
	if err != nil {
		return "", err
	}
	parsed, _ := url.Parse(normalized)
	if parsed.Port() == "" && defaultPort != "" {
		parsed.Host = net.JoinHostPort(parsed.Hostname(), defaultPort)
	}
	return agenturl.Normalize(parsed.String())
}

// One validator belongs to one registration request. Cache by normalized URL so
// base_url, invocation_url and callback selection share a single DNS check.
type registrationEndpointValidator struct {
	ctx     context.Context
	checked map[string]error
}

func newRegistrationEndpointValidator(ctx context.Context) *registrationEndpointValidator {
	return &registrationEndpointValidator{ctx: ctx, checked: make(map[string]error)}
}

func (v *registrationEndpointValidator) validate(raw string) (string, error) {
	normalized, err := agenturl.Normalize(raw)
	if err != nil {
		return "", err
	}
	if err, ok := v.checked[normalized]; ok {
		return normalized, err
	}
	_, err = agenturl.Validate(v.ctx, normalized)
	v.checked[normalized] = err
	return normalized, err
}

func (v *registrationEndpointValidator) resolveCallbackCandidates(rawCandidates []string, defaultPort string) (string, []string, []types.CallbackTestResult) {
	if len(rawCandidates) == 0 {
		return "", nil, nil
	}

	normalized := make([]string, 0, len(rawCandidates))
	seen := make(map[string]struct{})
	selected := ""

	for _, candidate := range rawCandidates {
		normalizedURL, err := normalizeCandidate(candidate, defaultPort)
		if err != nil {
			logger.Logger.Debug().Msgf("⚠️ Skipping invalid callback candidate '%s': %v", candidate, err)
			continue
		}

		if _, exists := seen[normalizedURL]; exists {
			continue
		}
		seen[normalizedURL] = struct{}{}
		if selected == "" {
			if _, err := v.validate(normalizedURL); err != nil {
				logger.Logger.Debug().Err(err).Msg("Skipping callback candidate refused by endpoint policy")
				continue
			}
			selected = normalizedURL
		}
		// Retain shape-valid candidates as discovery metadata without DNS
		// checks after an endpoint has been selected.
		normalized = append(normalized, normalizedURL)
	}

	if len(normalized) == 0 {
		return "", nil, nil
	}

	return selected, normalized, nil
}

// normalizeServerlessDiscoveryURL validates the caller-supplied invocation URL
// and rebuilds it from a restricted set of components. The returned URL carries
// only literal scheme values ("http"/"https"), a host whose hostname has been
// matched against an allowlist, an optional validated port, and a sanitized
// path — no user-info, query, or fragment is ever propagated. This breaks the
// request-forgery (SSRF) taint flow from user input into the outbound HTTP
// request, and defends against path-traversal sequences in the supplied path.
func normalizeServerlessDiscoveryURL(rawURL string, allowedHosts []string) (string, error) {
	safeURL, err := parseServerlessDiscoveryURL(rawURL, allowedHosts)
	if err != nil {
		return "", err
	}
	return safeURL.String(), nil
}

// parseServerlessDiscoveryURL performs the same validation as
// normalizeServerlessDiscoveryURL and returns a freshly constructed *url.URL
// assembled from validated components, so callers can compose a request URL
// (e.g. appending "/discover") without re-introducing untrusted data.
func parseServerlessDiscoveryURL(rawURL string, allowedHosts []string) (*url.URL, error) {
	normalized, err := agenturl.Normalize(rawURL)
	if err != nil {
		return nil, fmt.Errorf("invalid invocation_url: %w", err)
	}
	parsedURL, _ := url.Parse(normalized)
	hostname := parsedURL.Hostname()
	// Preserve the existing serverless wildcard-bind developer convenience.
	if hostname == "0.0.0.0" || hostname == "::" {
		port := parsedURL.Port()
		hostname = "localhost"
		parsedURL.Host = hostname
		if port != "" {
			parsedURL.Host = net.JoinHostPort(hostname, port)
		}
	}
	if !isServerlessDiscoveryHostAllowed(hostname, allowedHosts) {
		return nil, fmt.Errorf("invocation_url host %q is not allowlisted for server-side discovery; configure agentfield.registration.serverless_discovery_allowed_hosts or AGENTFIELD_REGISTRATION_SERVERLESS_DISCOVERY_ALLOWED_HOSTS", hostname)
	}
	return parsedURL, nil
}

func isServerlessDiscoveryHostAllowed(host string, allowedHosts []string) bool {
	if host == "" {
		return false
	}

	if strings.EqualFold(host, "localhost") {
		return true
	}

	if ip := net.ParseIP(host); ip != nil && ip.IsLoopback() {
		return true
	}

	hostLower := strings.ToLower(host)
	for _, entry := range allowedHosts {
		candidate := strings.ToLower(strings.TrimSpace(entry))
		if candidate == "" {
			continue
		}

		if _, network, err := net.ParseCIDR(candidate); err == nil {
			if ip := net.ParseIP(host); ip != nil && network.Contains(ip) {
				return true
			}
			continue
		}

		if strings.HasPrefix(candidate, "*.") {
			suffix := strings.TrimPrefix(candidate, "*")
			if strings.HasSuffix(hostLower, suffix) && hostLower != strings.TrimPrefix(suffix, ".") {
				return true
			}
			continue
		}

		if hostLower == candidate {
			return true
		}
	}

	return false
}

// instanceRegistrationLocks serialize pooled registrations of one node id
// (pool join, existing-row read and row write). Other nodes, and nodes that do
// not join a pool, never wait on it.
var instanceRegistrationLocks sync.Map

func lockInstanceRegistration(node string) func() {
	m, _ := instanceRegistrationLocks.LoadOrStore(node, &sync.Mutex{})
	mu := m.(*sync.Mutex)
	mu.Lock()
	var once sync.Once
	return func() { once.Do(mu.Unlock) }
}

// intersectTags returns the elements of source whose trimmed, lowercased value
// appears in allowed, preserving order and deduplicating by normalized value.
func intersectTags(source, allowed []string) []string {
	if len(source) == 0 || len(allowed) == 0 {
		return nil
	}
	allowedSet := make(map[string]struct{}, len(allowed))
	for _, t := range allowed {
		if norm := strings.ToLower(strings.TrimSpace(t)); norm != "" {
			allowedSet[norm] = struct{}{}
		}
	}
	seen := make(map[string]struct{}, len(source))
	var out []string
	for _, t := range source {
		norm := strings.ToLower(strings.TrimSpace(t))
		if norm == "" {
			continue
		}
		if _, ok := allowedSet[norm]; !ok {
			continue
		}
		if _, dup := seen[norm]; dup {
			continue
		}
		seen[norm] = struct{}{}
		out = append(out, t)
	}
	return out
}

// carryOverApprovedTags retains only previously approved tags that the agent
// still proposes across its node-level tags, reasoners, skills, and sessions.
func carryOverApprovedTags(node *types.AgentNode, existingApproved []string) {
	retained := intersectTags(existingApproved, services.CollectAllProposedTags(node))
	node.ApprovedTags = retained

	for i := range node.Reasoners {
		proposed := node.Reasoners[i].ProposedTags
		if len(proposed) == 0 {
			proposed = node.Reasoners[i].Tags
		}
		node.Reasoners[i].ApprovedTags = intersectTags(proposed, retained)
	}
	for i := range node.Skills {
		proposed := node.Skills[i].ProposedTags
		if len(proposed) == 0 {
			proposed = node.Skills[i].Tags
		}
		node.Skills[i].ApprovedTags = intersectTags(proposed, retained)
	}
	for i := range node.Sessions {
		proposed := node.Sessions[i].ProposedTags
		if len(proposed) == 0 {
			proposed = node.Sessions[i].Tags
		}
		node.Sessions[i].ApprovedTags = intersectTags(proposed, retained)
	}
	types.SyncAgentSessionsToMetadata(node)
}

// approvedTagsShrank reports whether any previously approved tag is no longer
// present in current (case-insensitive, trimmed).
func approvedTagsShrank(previous, current []string) bool {
	if len(previous) == 0 {
		return false
	}
	return len(intersectTags(previous, current)) < len(intersectTags(previous, previous))
}

// isAdminRevoked reports whether an existing agent row reflects an explicit
// admin revocation (pending_approval with no approved tags and not parked by
// registration evaluation).
func isAdminRevoked(existing *types.AgentNode) bool {
	return existing != nil &&
		existing.LifecycleStatus == types.AgentStatusPendingApproval &&
		len(existing.ApprovedTags) == 0 &&
		!services.IsRegistrationPendingApproval(existing)
}

var (
	errNeedShrinkTagVCRevoke          = errors.New("stale tag VC must be revoked before persisting shrunk approvals")
	errServerlessAgentPendingApproval = errors.New("serverless agent is awaiting tag approval")
)

func approvedTagsEqual(a, b []string) bool {
	return !approvedTagsShrank(a, b) && !approvedTagsShrank(b, a)
}

func cloneStringSlicePreserveEmpty(src []string) []string {
	if src == nil {
		return nil
	}
	return append(make([]string, 0, len(src)), src...)
}

func cloneAgentNodeForUpdate(src types.AgentNode) types.AgentNode {
	dst := src
	if src.Reasoners != nil {
		dst.Reasoners = make([]types.ReasonerDefinition, len(src.Reasoners))
		copy(dst.Reasoners, src.Reasoners)
		for i := range dst.Reasoners {
			dst.Reasoners[i].Tags = cloneStringSlicePreserveEmpty(src.Reasoners[i].Tags)
			dst.Reasoners[i].ProposedTags = cloneStringSlicePreserveEmpty(src.Reasoners[i].ProposedTags)
			dst.Reasoners[i].ApprovedTags = cloneStringSlicePreserveEmpty(src.Reasoners[i].ApprovedTags)
		}
	}
	if src.Skills != nil {
		dst.Skills = make([]types.SkillDefinition, len(src.Skills))
		copy(dst.Skills, src.Skills)
		for i := range dst.Skills {
			dst.Skills[i].Tags = cloneStringSlicePreserveEmpty(src.Skills[i].Tags)
			dst.Skills[i].ProposedTags = cloneStringSlicePreserveEmpty(src.Skills[i].ProposedTags)
			dst.Skills[i].ApprovedTags = cloneStringSlicePreserveEmpty(src.Skills[i].ApprovedTags)
		}
	}
	if src.Sessions != nil {
		dst.Sessions = make([]types.SessionDefinition, len(src.Sessions))
		copy(dst.Sessions, src.Sessions)
		for i := range dst.Sessions {
			dst.Sessions[i].Tags = cloneStringSlicePreserveEmpty(src.Sessions[i].Tags)
			dst.Sessions[i].ProposedTags = cloneStringSlicePreserveEmpty(src.Sessions[i].ProposedTags)
			dst.Sessions[i].ApprovedTags = cloneStringSlicePreserveEmpty(src.Sessions[i].ApprovedTags)
		}
	}
	dst.ProposedTags = cloneStringSlicePreserveEmpty(src.ProposedTags)
	dst.ApprovedTags = cloneStringSlicePreserveEmpty(src.ApprovedTags)
	if src.Metadata.Custom != nil {
		dst.Metadata.Custom = make(map[string]interface{}, len(src.Metadata.Custom))
		for k, v := range src.Metadata.Custom {
			dst.Metadata.Custom[k] = v
		}
	}
	return dst
}

func getCommittedAgent(ctx context.Context, storageProvider storage.StorageProvider, id, version string) (*types.AgentNode, error) {
	if version != "" {
		return storageProvider.GetAgentVersion(ctx, id, version)
	}
	return storageProvider.GetAgent(ctx, id)
}

// RegisterNodeHandler handles the registration of a new agent node.
func RegisterNodeHandler(storageProvider storage.StorageProvider, uiService *services.UIService, didService *services.DIDService, presenceManager *services.PresenceManager, didWebService *services.DIDWebService, tagApprovalService *services.TagApprovalService, resumeDependencies ...InterruptedRunResumeDependencies) gin.HandlerFunc {
	var resumeController *executionController
	if len(resumeDependencies) > 0 {
		if executionStore, ok := storageProvider.(ExecutionStore); ok {
			deps := resumeDependencies[0]
			resumeController = newExecutionController(executionStore, deps.Payloads, deps.Webhooks, deps.Timeout, deps.InternalToken)
		}
	}
	return func(c *gin.Context) {
		ctx := c.Request.Context()
		endpoints := newRegistrationEndpointValidator(ctx)
		var newNode types.AgentNode

		// Log the incoming request
		body, _ := c.GetRawData()
		c.Request.Body = http.NoBody // Reset body for ShouldBindJSON
		c.Request.Body = &readCloser{bytes.NewReader(body)}

		logger.Logger.Debug().Msgf("🔍 Received registration request: %s", string(body))

		if err := c.ShouldBindJSON(&newNode); err != nil {
			logger.Logger.Error().Err(err).Msg("❌ JSON binding error")
			c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid JSON format: " + err.Error()})
			return
		}

		logger.Logger.Debug().Msgf("✅ Successfully parsed node data for ID: %s", newNode.ID)

		// Validate the incoming node data
		if err := validate.Struct(newNode); err != nil {
			logger.Logger.Error().Err(err).Msg("❌ Validation error")
			c.JSON(http.StatusBadRequest, gin.H{"error": "Validation failed: " + err.Error()})
			return
		}

		logger.Logger.Debug().Msgf("✅ Node validation passed for ID: %s", newNode.ID)

		// Default group_id to agent id for backward compatibility
		if newNode.GroupID == "" {
			newNode.GroupID = newNode.ID
		}
		types.HydrateAgentSessions(&newNode)

		// Normalize proposed_tags → tags for backward compatibility.
		// If a skill/reasoner/session has proposed_tags but no tags, copy proposed_tags to tags.
		for i := range newNode.Reasoners {
			if len(newNode.Reasoners[i].ProposedTags) > 0 && len(newNode.Reasoners[i].Tags) == 0 {
				newNode.Reasoners[i].Tags = newNode.Reasoners[i].ProposedTags
			}
			if len(newNode.Reasoners[i].Tags) > 0 && len(newNode.Reasoners[i].ProposedTags) == 0 {
				newNode.Reasoners[i].ProposedTags = newNode.Reasoners[i].Tags
			}
		}
		for i := range newNode.Skills {
			if len(newNode.Skills[i].ProposedTags) > 0 && len(newNode.Skills[i].Tags) == 0 {
				newNode.Skills[i].Tags = newNode.Skills[i].ProposedTags
			}
			if len(newNode.Skills[i].Tags) > 0 && len(newNode.Skills[i].ProposedTags) == 0 {
				newNode.Skills[i].ProposedTags = newNode.Skills[i].Tags
			}
		}
		for i := range newNode.Sessions {
			if len(newNode.Sessions[i].ProposedTags) > 0 && len(newNode.Sessions[i].Tags) == 0 {
				newNode.Sessions[i].Tags = newNode.Sessions[i].ProposedTags
			}
			if len(newNode.Sessions[i].Tags) > 0 && len(newNode.Sessions[i].ProposedTags) == 0 {
				newNode.Sessions[i].ProposedTags = newNode.Sessions[i].Tags
			}
		}
		types.SyncAgentSessionsToMetadata(&newNode)

		for field, endpoint := range map[string]*string{"base_url": &newNode.BaseURL, "invocation_url": newNode.InvocationURL} {
			if endpoint == nil || (field == "base_url" && *endpoint == "") {
				continue
			}
			normalized, err := endpoints.validate(*endpoint)
			if err != nil {
				label := "Invalid " + field
				if field == "base_url" {
					label = "Invalid callback URL (base_url)"
				}
				c.JSON(http.StatusBadRequest, gin.H{"error": label + ": " + err.Error()})
				return
			}
			*endpoint = normalized
		}

		candidateList, defaultPort := gatherCallbackCandidates(newNode.BaseURL, newNode.CallbackDiscovery, c.ClientIP())
		resolvedBaseURL := ""
		var normalizedCandidates []string
		var probeResults []types.CallbackTestResult

		// Determine if auto-discovery should be skipped
		// Skip auto-discovery if:
		// 1. An explicit BaseURL was provided by the agent AND
		// 2. Either no discovery mode is set OR mode is explicitly "manual"/"explicit"
		skipAutoDiscovery := false
		if newNode.BaseURL != "" {
			// If callback discovery mode is explicitly set to manual/explicit, respect it
			if newNode.CallbackDiscovery != nil &&
				(newNode.CallbackDiscovery.Mode == "manual" || newNode.CallbackDiscovery.Mode == "explicit") {
				skipAutoDiscovery = true
				logger.Logger.Debug().Msgf("✅ Using explicit callback URL for %s (mode=%s): %s",
					newNode.ID, newNode.CallbackDiscovery.Mode, newNode.BaseURL)
			} else if newNode.CallbackDiscovery == nil || newNode.CallbackDiscovery.Mode == "" {
				// No discovery info provided - treat BaseURL as explicit
				skipAutoDiscovery = true
				logger.Logger.Debug().Msgf("✅ Using explicit callback URL for %s (no discovery mode): %s",
					newNode.ID, newNode.BaseURL)
			}
		}

		if len(candidateList) > 0 && !skipAutoDiscovery {
			logger.Logger.Debug().Msgf("🔍 Auto-discovering callback URL for %s from %d candidates", newNode.ID, len(candidateList))
			resolvedBaseURL, normalizedCandidates, probeResults = endpoints.resolveCallbackCandidates(candidateList, defaultPort)

			if resolvedBaseURL != "" && resolvedBaseURL != newNode.BaseURL {
				logger.Logger.Debug().Msgf("🔗 Auto-discovered callback URL for %s: %s (was %s)", newNode.ID, resolvedBaseURL, newNode.BaseURL)
				newNode.BaseURL = resolvedBaseURL
			}
		}

		// Persist discovery metadata for observability
		if newNode.CallbackDiscovery == nil {
			newNode.CallbackDiscovery = &types.CallbackDiscoveryInfo{}
		}

		if newNode.CallbackDiscovery.Mode == "" {
			newNode.CallbackDiscovery.Mode = "auto"
		}

		if newNode.CallbackDiscovery.Preferred == "" {
			newNode.CallbackDiscovery.Preferred = newNode.BaseURL
		}

		if resolvedBaseURL != "" {
			newNode.CallbackDiscovery.Resolved = resolvedBaseURL
		} else {
			newNode.CallbackDiscovery.Resolved = newNode.BaseURL
		}

		if len(normalizedCandidates) > 0 {
			newNode.CallbackDiscovery.Candidates = normalizedCandidates
		}

		if len(probeResults) > 0 {
			newNode.CallbackDiscovery.Tests = probeResults
		}

		newNode.CallbackDiscovery.SubmittedAt = time.Now().UTC().Format(time.RFC3339)

		// Check if node with the same ID and version already exists
		// Only a process that names itself in X-Agent-Instance-ID joins the node's
		// instance pool. SDKs that put instance_id in the body alone (older Python clients) keep the
		// single-slot behaviour: no pool, restart orphan cleanup below.
		pooledInstance := newNode.InstanceID != "" && c.GetHeader("X-Agent-Instance-ID") == newNode.InstanceID
		unlockRegistration := func() {}
		if pooledInstance {
			unlockRegistration = lockInstanceRegistration(newNode.ID)
		}
		defer unlockRegistration()
		// Clean up stale empty-version row if the agent is now registering with a proper version.
		// This handles upgrades from older SDKs that didn't send version during registration.
		if newNode.Version != "" {
			if stale, _ := storageProvider.GetAgentVersion(ctx, newNode.ID, ""); stale != nil {
				if err := storageProvider.DeleteAgentVersion(ctx, newNode.ID, ""); err != nil {
					logger.Logger.Warn().Err(err).Msgf("⚠️ Failed to clean up stale empty-version row for agent %s", newNode.ID)
				} else {
					logger.Logger.Info().Msgf("🧹 Cleaned up stale empty-version row for agent %s (now registering as %s)", newNode.ID, newNode.Version)
				}
			}
		}

		// Set initial health status to UNKNOWN for new registrations
		// The health monitor will determine the actual status based on heartbeats
		newNode.HealthStatus = types.HealthStatusUnknown

		// Never trust a client-supplied pending_approval_source marker, or a
		// client-supplied tag rejection: only an administrator records one.
		services.ClearPendingApprovalSource(&newNode)
		services.ClearTagRejection(&newNode)

		if newNode.Metadata.Custom == nil {
			newNode.Metadata.Custom = map[string]interface{}{}
		}
		newNode.Metadata.Custom["callback_discovery"] = newNode.CallbackDiscovery

		// Reject forbidden proposed tags before touching pool state or the agent row.
		if tagApprovalService != nil {
			if eval := tagApprovalService.EvaluateTags(services.CollectAllProposedTags(&newNode)); len(eval.Forbidden) > 0 {
				c.JSON(http.StatusForbidden, gin.H{
					"error":          "forbidden_tags",
					"message":        "Registration rejected: agent proposes forbidden tags",
					"forbidden_tags": eval.Forbidden,
				})
				return
			}
		}

		if pooledInstance {
			// An explicit boot joins the pool; only lease/link loss proves a sibling
			// is gone. Registration must never arm replacement orphan cleanup.
			if err := agenturl.RegisterInstance(ctx, &newNode); err != nil {
				c.JSON(http.StatusConflict, gin.H{"error": err.Error()})
				return
			}
		}

		// Serialise read-compute-write of the agent row in the database so concurrent
		// admin approve/reject/revoke operations cannot be overwritten by a stale read.
		// When re-registration shrinks approved tags, the first pass rolls back without
		// writing so we can capture VC provenance and revoke the stale Tag VC outside
		// the transaction (fail-closed) before re-reading and committing in pass two.
		baseNode := newNode
		var (
			existingNode            *types.AgentNode
			isReRegistration        bool
			adminRevoked            bool
			tagApprovalResult       *services.TagApprovalResult
			shouldReapOrphans       bool
			oldInstanceID           string
			reapCreatedBefore       time.Time
			persistedNode           types.AgentNode
			prevTagVCProvenance     *services.TagVCProvenance
			alreadyRevokedForShrink bool
			captureProvenance       bool
		)
		for pass := 0; pass < 2; pass++ {
			err := storageProvider.UpdateAgentLocked(ctx, baseNode.ID, baseNode.Version, func(existing *types.AgentNode) (*types.AgentNode, error) {
				candidate := cloneAgentNodeForUpdate(baseNode)
				now := time.Now().UTC()
				candidate.RegisteredAt = now
				candidate.LastHeartbeat = now

				reReg := existing != nil
				revoked := false
				if reReg {
					// Detect admin revocation: pending_approval with nil/empty approved tags
					// (and not parked by registration evaluation) means an admin explicitly
					// revoked this agent's tags. Force it to stay pending_approval until re-approved.
					revoked = isAdminRevoked(existing)

					if revoked {
						candidate.LifecycleStatus = types.AgentStatusPendingApproval
						carryOverApprovedTags(&candidate, nil)
					} else {
						// Preserve only previously approved tags the agent still proposes now.
						// The SDK never sends approved_tags (only proposed_tags), so without
						// this the UPSERT would overwrite approved_tags with an empty array,
						// forcing re-approval after every CP restart or re-registration, while
						// intersecting ensures dropped tags do not retain authority.
						//
						// IMPORTANT: We deliberately do NOT preserve existing.LifecycleStatus
						// here. The lifecycle state machine owns that field — a stale terminal
						// status (stopping/offline) from a previous shutdown would otherwise
						// leak into the fresh registration, causing the re-registered agent to
						// appear mid-shutdown, which breaks downstream status inference
						// (e.g. webhook event type determination, health monitoring, and the
						// docs-quick-start execution webhook contract test). The fallback
						// below resets empty/offline to AgentStatusStarting, and the state
						// machine takes it from there.
						carryOverApprovedTags(&candidate, existing.ApprovedTags)

						// If lifecycle was offline or empty, reset to starting so the
						// agent can go through normal startup.
						if candidate.LifecycleStatus == "" || candidate.LifecycleStatus == types.AgentStatusOffline {
							candidate.LifecycleStatus = types.AgentStatusStarting
						}
					}
				} else {
					// Never trust client-supplied approved_tags on a fresh registration
					// (including a new version string for an existing agent ID).
					carryOverApprovedTags(&candidate, nil)
					// For new registrations, use provided status or default to starting
					if candidate.LifecycleStatus == "" {
						candidate.LifecycleStatus = types.AgentStatusStarting
					}
				}

				// Evaluate tag approval rules whenever the service is available.
				// This must run even when default_mode is "auto" and no rules are
				// configured: ProcessRegistrationTags is what copies proposed tags
				// into approved_tags (agent-level and per reasoner/skill/session) so
				// that policy evaluation sees them. Skipping it left such agents with
				// approved_tags unset and no way to approve them later.
				var evalResult *services.TagApprovalResult
				if tagApprovalService != nil {
					var result services.TagApprovalResult
					if revoked {
						allProposed := services.CollectAllProposedTags(&candidate)
						candidate.ProposedTags = allProposed
						result = tagApprovalService.EvaluateTags(allProposed)
					} else {
						result = tagApprovalService.ProcessRegistrationTags(&candidate)
					}
					evalResult = &result
					if !revoked && candidate.LifecycleStatus == types.AgentStatusPendingApproval {
						services.MarkRegistrationPendingApproval(&candidate)
					}
				}

				shrank := reReg && !revoked && approvedTagsShrank(existing.ApprovedTags, candidate.ApprovedTags)
				if shrank && !alreadyRevokedForShrink {
					captureProvenance = tagApprovalService != nil && len(candidate.ApprovedTags) > 0
					return nil, errNeedShrinkTagVCRevoke
				}

				// Detect a mid-flight redeploy BEFORE storing the new row, so we can
				// compare the *previously stored* instance_id against the one the new
				// process is sending. If they're both non-empty and differ, the previous
				// OS process is gone — every in-flight Agent.call awaiting a result
				// inside that process is orphaned (its in-memory poll died with the
				// process). We must fail those rows or the parent reasoner sits in
				// `running` forever in the DAG. See PR #532 for the production trace
				// (run_1778004368903_9345a88f).
				//
				// Strict guard: BOTH must be non-empty. An empty stored value means
				// the prior process was on an older SDK that didn't report instance_id;
				// we can't safely conclude its work is dead, so we don't reap.
				// The feature gate prevents the deferred reap goroutine from being armed.
				reap := !pooledInstance && AgentOrphanReapEnabled() &&
					reReg &&
					existing != nil &&
					strings.TrimSpace(existing.InstanceID) != "" &&
					strings.TrimSpace(candidate.InstanceID) != "" &&
					existing.InstanceID != candidate.InstanceID
				prevInst := ""
				reapBefore := time.Time{}
				if reap {
					prevInst = existing.InstanceID
					// This wall-clock boundary is best-effort when multiple control-plane
					// replicas have skewed clocks. It prevents this instance-scoped reap
					// from claiming work created after the replacement registered; the
					// stale-execution sweep remains the backstop for missed old work.
					reapBefore = now
				}

				existingNode = existing
				isReRegistration = reReg
				adminRevoked = revoked
				tagApprovalResult = evalResult
				shouldReapOrphans = reap
				oldInstanceID = prevInst
				reapCreatedBefore = reapBefore
				persistedNode = candidate
				return &candidate, nil
			})
			if errors.Is(err, errNeedShrinkTagVCRevoke) {
				if captureProvenance {
					prevTagVCProvenance = tagApprovalService.CaptureActiveTagVCProvenance(ctx, baseNode.ID)
				}
				if revokeErr := storageProvider.RevokeAgentTagVC(ctx, baseNode.ID); revokeErr != nil {
					if errors.Is(revokeErr, storage.ErrNoActiveAgentTagVC) {
						logger.Logger.Debug().Err(revokeErr).Str("agent_id", baseNode.ID).Msg("No active agent tag VC to revoke before persisting shrunk approvals")
					} else {
						logger.Logger.Warn().Err(revokeErr).Str("agent_id", baseNode.ID).Msg("Failed to revoke stale agent tag VC before persisting shrunk approvals")
						c.JSON(http.StatusInternalServerError, gin.H{
							"error":   "Failed to revoke stale tag credential",
							"details": revokeErr.Error(),
						})
						return
					}
				}
				alreadyRevokedForShrink = true
				continue
			}
			if err != nil {
				logger.Logger.Error().Err(err).Msg("❌ Storage error")
				c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to store node: " + err.Error()})
				return
			}
			break
		}
		newNode = persistedNode
		if tagApprovalResult != nil && !tagApprovalResult.AllAutoApproved {
			logger.Logger.Info().
				Str("agent_id", newNode.ID).
				Strs("pending_tags", tagApprovalResult.ManualReview).
				Strs("auto_approved", tagApprovalResult.AutoApproved).
				Msg("Agent registration requires tag approval")
		}
		unlockRegistration()
		events.PublishNodeRegistered(newNode.ID, &newNode)
		InvalidateDiscoveryCache()

		if shouldReapOrphans {
			// Detach cleanup from the registration request. The departing pod may
			// still complete work during its termination grace period. This timer is
			// in-memory and is lost if the control plane restarts; the stale-execution
			// sweep is the backstop for any executions left non-terminal.
			nodeID, newInstanceID := newNode.ID, newNode.InstanceID
			orphanReapWG.Add(1)
			go func() {
				defer orphanReapWG.Done()
				grace := AgentDrainGrace()
				if grace > 0 {
					timer := time.NewTimer(grace)
					defer timer.Stop()
					<-timer.C
				}
				reason := fmt.Sprintf(
					"agent_restart_orphaned: previous instance %s is gone and the execution did not complete within the drain window",
					oldInstanceID,
				)
				reaper, ok := storageProvider.(interface {
					MarkAgentInstanceExecutionsOrphaned(context.Context, string, string, string, time.Time) (int, error)
				})
				if !ok {
					logger.Logger.Error().Str("agent_node_id", nodeID).Msg("storage does not support instance-scoped orphan cleanup; relying on stale sweep")
					return
				}
				reapCtx, cancelReap := context.WithTimeout(context.Background(), 30*time.Second)
				defer cancelReap()
				reaped, reapErr := reaper.MarkAgentInstanceExecutionsOrphaned(reapCtx, nodeID, oldInstanceID, reason, reapCreatedBefore)
				if errors.Is(reapCtx.Err(), context.DeadlineExceeded) {
					logger.Logger.Error().
						Str("agent_node_id", nodeID).
						Str("old_instance_id", oldInstanceID).
						Msg("⚠️ Timed out reaping orphaned executions on agent restart")
				}
				if reapErr != nil {
					// Best-effort: log loudly but don't fail the registration. The agent
					// is already persisted; the existing stale-execution sweep will
					// eventually clean these up via the 30-minute updated_at fallback.
					logger.Logger.Error().Err(reapErr).
						Str("agent_node_id", nodeID).
						Str("old_instance_id", oldInstanceID).
						Str("new_instance_id", newInstanceID).
						Msg("⚠️ Failed to reap orphaned executions on agent restart; falling back to stale-execution sweep")
				} else if reaped > 0 {
					logger.Logger.Warn().
						Int("orphans_reaped", reaped).
						Str("agent_node_id", nodeID).
						Str("old_instance_id", oldInstanceID).
						Str("new_instance_id", newInstanceID).
						Msg("🧹 Reaped in-flight executions orphaned by agent restart")
					if resumeController != nil {
						resumeController.handOffInterruptedAgentExecutions(reapCtx, nodeID, oldInstanceID)
					}
				} else {
					logger.Logger.Debug().
						Str("agent_node_id", nodeID).
						Str("old_instance_id", oldInstanceID).
						Str("new_instance_id", newInstanceID).
						Msg("Agent restart detected; no in-flight executions to reap")
				}
			}()
		}

		logger.Logger.Debug().Msgf("✅ Successfully registered node: %s", newNode.ID)

		// Enhanced DID registration integration
		// The enhanced DID service handles all scenarios automatically (new, re-registration, partial updates)
		var agentDID string
		if didService != nil {
			didReq := &types.DIDRegistrationRequest{
				AgentNodeID: newNode.ID,
				Reasoners:   newNode.Reasoners,
				Skills:      newNode.Skills,
			}

			didResponse, err := didService.RegisterAgent(didReq)
			if err != nil {
				logger.Logger.Error().Err(err).Msgf("❌ DID registration failed for node %s", newNode.ID)
				c.JSON(http.StatusInternalServerError, gin.H{
					"success": false,
					"error":   "DID registration failed",
					"details": fmt.Sprintf("Failed to register node %s with DID system: %v", newNode.ID, err),
				})
				return
			}

			if didResponse == nil || !didResponse.Success {
				errMsg := "unknown error"
				if didResponse != nil && didResponse.Error != "" {
					errMsg = didResponse.Error
				}
				logger.Logger.Error().Msgf("❌ DID registration unsuccessful for node %s: %s", newNode.ID, errMsg)
				c.JSON(http.StatusInternalServerError, gin.H{
					"success": false,
					"error":   "DID registration unsuccessful",
					"details": fmt.Sprintf("DID registration failed for node %s: %s", newNode.ID, errMsg),
				})
				return
			}

			agentDID = didResponse.IdentityPackage.AgentDID.DID
			if isReRegistration {
				logger.Logger.Debug().Msgf("✅ Node %s re-registered with DID service: %s", newNode.ID, didResponse.Message)
			} else {
				logger.Logger.Debug().Msgf("✅ Node %s registered with DID: %s", newNode.ID, agentDID)
			}
		}

		// Create DID:web document so the DID auth middleware can verify this agent.
		// This is non-fatal — DID:key registration above is the critical path.
		if didWebService != nil {
			if _, _, err := didWebService.GetOrCreateDIDDocument(ctx, newNode.ID); err != nil {
				logger.Logger.Warn().Err(err).Msgf("⚠️ DID:web document creation failed for node %s (non-fatal)", newNode.ID)
			} else {
				logger.Logger.Debug().Msgf("✅ DID:web document ensured for node %s", newNode.ID)
			}
		}

		// Issue or reconcile Tag VC now that agent + DID are stored.
		// Re-check the committed row first so any admin revoke/reject/approve
		// that committed after UpdateAgentLocked still wins, and always reconcile
		// admin-revoked agents with empty approved tags so any stranded active VC
		// is revoked.
		if tagApprovalService != nil {
			committedNode, committedErr := getCommittedAgent(ctx, storageProvider, newNode.ID, newNode.Version)
			if committedErr != nil {
				logger.Logger.Warn().Err(committedErr).Str("agent_id", newNode.ID).Msg("Failed to re-read committed agent before Tag VC reconciliation")
				if adminRevoked {
					tagApprovalService.ReconcileAgentTagVCForVersion(ctx, newNode.ID, newNode.Version, nil, "system:reregistration", nil)
				}
			} else if (committedNode != nil && isAdminRevoked(committedNode)) || (committedNode == nil && adminRevoked) {
				tagApprovalService.ReconcileAgentTagVCForVersion(ctx, newNode.ID, newNode.Version, nil, "system:reregistration", nil)
			} else {
				effectiveApproved := newNode.ApprovedTags
				if committedNode != nil {
					effectiveApproved = committedNode.ApprovedTags
				}
				if isReRegistration {
					defaultApprovedBy := "system:reregistration"
					if tagApprovalResult != nil && tagApprovalResult.AllAutoApproved {
						defaultApprovedBy = "system:auto-approved"
					}
					tagApprovalService.ReconcileAgentTagVCForVersion(ctx, newNode.ID, newNode.Version, effectiveApproved, defaultApprovedBy, prevTagVCProvenance)
				} else if committedNode != nil && !approvedTagsEqual(committedNode.ApprovedTags, newNode.ApprovedTags) {
					tagApprovalService.ReconcileAgentTagVCForVersion(ctx, newNode.ID, newNode.Version, effectiveApproved, "system:auto-approved", nil)
				} else if tagApprovalResult != nil && tagApprovalResult.AllAutoApproved && len(effectiveApproved) > 0 {
					tagApprovalService.IssueAutoApprovedTagsVCForVersion(ctx, newNode.ID, newNode.Version, effectiveApproved)
				}
			}
		}

		// If the agent was previously pending_approval and re-registration auto-approved it,
		// release any calls held waiting for its approval.
		if existingNode != nil && existingNode.LifecycleStatus == types.AgentStatusPendingApproval && newNode.LifecycleStatus != types.AgentStatusPendingApproval {
			if holdMgr := GetApprovalHoldManager(); holdMgr != nil {
				holdMgr.NotifyApproved(newNode.ID)
			}
		}

		// Note: Node registration events are now handled by the health monitor
		// The health monitor will detect the new node and emit appropriate events

		if presenceManager != nil {
			presenceManager.Touch(newNode.ID, newNode.Version, time.Now().UTC())
		}

		// Upsert code-managed triggers for any reasoner that declared bindings.
		// These rows are owned by agent code; the UI cannot delete them. We
		// echo the assigned trigger IDs back so the SDK can log public webhook
		// URLs at startup.
		triggerSummary := upsertCodeManagedTriggers(ctx, storageProvider, &newNode)

		responsePayload := gin.H{
			"success": true,
			"message": "Node registered successfully",
			"node_id": newNode.ID,
		}

		if agentDID != "" {
			responsePayload["agent_did"] = agentDID
		}

		if newNode.BaseURL != "" {
			responsePayload["resolved_base_url"] = newNode.BaseURL
		}

		if newNode.CallbackDiscovery != nil {
			responsePayload["callback_discovery"] = newNode.CallbackDiscovery
		}

		if len(triggerSummary) > 0 {
			responsePayload["triggers"] = triggerSummary
		}

		// Include tag approval status in response when agent is pending
		if newNode.LifecycleStatus == types.AgentStatusPendingApproval && tagApprovalResult != nil {
			responsePayload["status"] = "pending_approval"
			responsePayload["message"] = "Node registered but awaiting tag approval"
			responsePayload["proposed_tags"] = newNode.ProposedTags
			responsePayload["pending_tags"] = tagApprovalResult.ManualReview
			responsePayload["auto_approved_tags"] = tagApprovalResult.AutoApproved
		}

		c.JSON(http.StatusCreated, responsePayload)
	}
}

// RegisterServerlessAgentHandler handles the registration of a serverless agent node
// by discovering its capabilities via the /discover endpoint
func RegisterServerlessAgentHandler(storageProvider storage.StorageProvider, uiService *services.UIService, didService *services.DIDService, presenceManager *services.PresenceManager, didWebService *services.DIDWebService, allowedDiscoveryHosts []string) gin.HandlerFunc {
	return func(c *gin.Context) {
		ctx := c.Request.Context()

		var req struct {
			InvocationURL string `json:"invocation_url" binding:"required"`
		}

		if err := c.ShouldBindJSON(&req); err != nil {
			logger.Logger.Error().Err(err).Msg("❌ Invalid request body")
			c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid request: " + err.Error()})
			return
		}

		// Validate URL format
		if req.InvocationURL == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invocation_url is required"})
			return
		}

		// Validate the user-provided invocation URL and rebuild it (plus the
		// discovery endpoint URL) from checked components so no tainted string
		// flows into http.NewRequestWithContext — this is the SSRF sanitizer
		// boundary.
		safeInvocation, err := parseServerlessDiscoveryURL(req.InvocationURL, allowedDiscoveryHosts)
		if err == nil {
			_, err = agenturl.Validate(c.Request.Context(), safeInvocation.String())
		}
		if err != nil {
			logger.Logger.Warn().Err(err).Msgf("❌ Rejected serverless discovery URL: %s", req.InvocationURL)
			c.JSON(http.StatusBadRequest, gin.H{
				"error":   "Invalid invocation_url",
				"details": err.Error(),
			})
			return
		}

		normalizedURL := safeInvocation.String()
		discoveryEndpoint, err := agenturl.Join(normalizedURL, "discover")
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		discoveryURL := discoveryEndpoint.String()
		logger.Logger.Debug().Msg("discovering serverless agent")
		client := agenturl.NewClient(10 * time.Second)
		defer client.CloseIdleConnections()
		// Discovery has always refused all redirects, including same-origin ones.
		client.CheckRedirect = func(req *http.Request, via []*http.Request) error { return http.ErrUseLastResponse }

		discoveryCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()

		discoveryReq, err := http.NewRequestWithContext(discoveryCtx, "GET", discoveryURL, nil)
		if err != nil {
			logger.Logger.Error().Err(err).Msgf("❌ Failed to create discovery request: %s", discoveryURL)
			c.JSON(http.StatusBadGateway, gin.H{
				"error":   "Failed to discover serverless agent",
				"details": fmt.Sprintf("Could not create discovery request: %v", err),
			})
			return
		}

		resp, err := client.Do(discoveryReq)
		if err != nil {
			logger.Logger.Error().Err(err).Msgf("❌ Failed to call discovery endpoint: %s", discoveryURL)
			c.JSON(http.StatusBadGateway, gin.H{
				"error":   "Failed to discover serverless agent",
				"details": fmt.Sprintf("Could not reach discovery endpoint: %v", err),
			})
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			logger.Logger.Error().Msgf("❌ Discovery endpoint returned status %d", resp.StatusCode)
			c.JSON(http.StatusBadGateway, gin.H{
				"error":   "Discovery endpoint failed",
				"details": fmt.Sprintf("Discovery endpoint returned status %d", resp.StatusCode),
			})
			return
		}

		// Parse discovery response
		var discoveryData struct {
			NodeID       string `json:"node_id"`
			Version      string `json:"version"`
			AuthRequired bool   `json:"auth_required"`
			Reasoners    []struct {
				ID           string                 `json:"id"`
				Name         string                 `json:"name"`
				Description  string                 `json:"description"`
				InputSchema  map[string]interface{} `json:"input_schema"`
				OutputSchema map[string]interface{} `json:"output_schema"`
				Tags         []string               `json:"tags"`
			} `json:"reasoners"`
			Skills []struct {
				ID           string                 `json:"id"`
				Name         string                 `json:"name"`
				Description  string                 `json:"description"`
				InputSchema  map[string]interface{} `json:"input_schema"`
				OutputSchema map[string]interface{} `json:"output_schema"`
				Tags         []string               `json:"tags"`
			} `json:"skills"`
		}

		if err := json.NewDecoder(resp.Body).Decode(&discoveryData); err != nil {
			logger.Logger.Error().Err(err).Msg("❌ Failed to parse discovery response")
			c.JSON(http.StatusBadGateway, gin.H{
				"error":   "Invalid discovery response",
				"details": fmt.Sprintf("Could not parse discovery data: %v", err),
			})
			return
		}

		// Validate required fields
		if discoveryData.NodeID == "" {
			c.JSON(http.StatusBadRequest, gin.H{
				"error":   "Invalid discovery response",
				"details": "node_id is missing from discovery response",
			})
			return
		}

		logger.Logger.Info().Msgf("✅ Discovered serverless agent: %s (version: %s)", discoveryData.NodeID, discoveryData.Version)

		// Convert discovered reasoners to AgentNode format
		reasoners := make([]types.ReasonerDefinition, len(discoveryData.Reasoners))
		for i, r := range discoveryData.Reasoners {
			inputSchemaBytes, _ := json.Marshal(r.InputSchema)
			outputSchemaBytes, _ := json.Marshal(r.OutputSchema)
			reasoners[i] = types.ReasonerDefinition{
				ID:           r.ID,
				Description:  r.Description,
				InputSchema:  json.RawMessage(inputSchemaBytes),
				OutputSchema: json.RawMessage(outputSchemaBytes),
				Tags:         r.Tags,
			}
		}

		// Convert discovered skills to AgentNode format. Tags must be copied
		// here so the re-registration preservation path below (which filters
		// Skills[].Tags against existingNode.ApprovedTags) can actually do
		// its job; without this, skills carried no tags in production and
		// the preservation loop was silently a no-op for the Skills slice.
		skills := make([]types.SkillDefinition, len(discoveryData.Skills))
		for i, s := range discoveryData.Skills {
			inputSchemaBytes, _ := json.Marshal(s.InputSchema)
			skills[i] = types.SkillDefinition{
				ID:          s.ID,
				Description: s.Description,
				InputSchema: json.RawMessage(inputSchemaBytes),
				Tags:        s.Tags,
			}
		}

		// Create the agent node
		executionEndpoint, err := agenturl.Join(normalizedURL, "execute")
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		executionURL := executionEndpoint.String()

		newNode := types.AgentNode{
			ID:              discoveryData.NodeID,
			TeamID:          "default", // Default team for serverless agents
			BaseURL:         normalizedURL,
			Version:         discoveryData.Version,
			DeploymentType:  "serverless",
			InvocationURL:   &executionURL,
			Reasoners:       reasoners,
			Skills:          skills,
			RegisteredAt:    time.Now().UTC(),
			LastHeartbeat:   time.Now().UTC(),
			HealthStatus:    types.HealthStatusUnknown, // Serverless agents don't have persistent health
			LifecycleStatus: types.AgentStatusReady,    // Serverless agents are always ready
			Metadata: types.AgentMetadata{
				Custom: map[string]interface{}{
					"serverless":           true,
					"discovery_url":        discoveryURL,
					"origin_auth_required": discoveryData.AuthRequired,
				},
			},
		}

		// Validate the constructed node before persisting
		if err := validate.Struct(newNode); err != nil {
			logger.Logger.Error().Err(err).Msg("❌ Serverless agent validation error")
			c.JSON(http.StatusBadRequest, gin.H{"error": "Validation failed: " + err.Error()})
			return
		}

		// Fast-reject agents already pending_approval before calling DID registration.
		// Authoritative state is re-checked under UpdateAgentLocked below.
		if existingNode, err := storageProvider.GetAgent(ctx, newNode.ID); err == nil && existingNode != nil {
			if existingNode.LifecycleStatus == types.AgentStatusPendingApproval {
				logger.Logger.Warn().Msgf("⏸️ Rejecting serverless re-registration for node %s: agent is pending_approval (admin action required)", newNode.ID)
				c.JSON(http.StatusServiceUnavailable, gin.H{
					"error":   "agent_pending_approval",
					"message": fmt.Sprintf("agent node '%s' is awaiting tag approval and cannot re-register", existingNode.ID),
				})
				return
			}
		}

		// Register with DID service BEFORE persisting the node row, so a DID
		// failure returns an error and never leaves a DID-less serverless node.
		var agentDID string
		if didService != nil {
			didReq := &types.DIDRegistrationRequest{
				AgentNodeID: newNode.ID,
				Reasoners:   newNode.Reasoners,
				Skills:      newNode.Skills,
			}

			didResponse, err := didService.RegisterAgent(didReq)
			if err != nil {
				logger.Logger.Error().Err(err).Msgf("❌ DID registration failed for serverless agent %s", newNode.ID)
				c.JSON(http.StatusInternalServerError, gin.H{
					"success": false,
					"error":   "DID registration failed",
					"details": fmt.Sprintf("Failed to register serverless agent %s with DID system: %v", newNode.ID, err),
				})
				return
			}

			if didResponse == nil || !didResponse.Success {
				errMsg := "unknown error"
				if didResponse != nil && didResponse.Error != "" {
					errMsg = didResponse.Error
				}
				logger.Logger.Error().Msgf("❌ DID registration unsuccessful for serverless agent %s: %s", newNode.ID, errMsg)
				c.JSON(http.StatusInternalServerError, gin.H{
					"success": false,
					"error":   "DID registration unsuccessful",
					"details": fmt.Sprintf("DID registration failed for serverless agent %s: %s", newNode.ID, errMsg),
				})
				return
			}

			agentDID = didResponse.IdentityPackage.AgentDID.DID
			logger.Logger.Info().Msgf("✅ Serverless agent %s registered with DID: %s", newNode.ID, agentDID)
		}

		// Serialise read-compute-write of the serverless agent row in storage.
		// If approved tags shrank, roll back pass one so stale Tag VC revocation
		// runs fail-closed outside the transaction before committing in pass two.
		baseNode := newNode
		var (
			persistedNode           types.AgentNode
			alreadyRevokedForShrink bool
		)
		for pass := 0; pass < 2; pass++ {
			err := storageProvider.UpdateAgentLocked(ctx, baseNode.ID, "", func(existing *types.AgentNode) (*types.AgentNode, error) {
				candidate := cloneAgentNodeForUpdate(baseNode)
				if existing != nil {
					logger.Logger.Warn().Msgf("⚠️ Serverless agent %s already registered, updating...", candidate.ID)

					if existing.LifecycleStatus == types.AgentStatusPendingApproval {
						return nil, errServerlessAgentPendingApproval
					}

					// Preserve only previously approved tags the serverless agent still
					// declares on re-registration.
					//
					// IMPORTANT: We deliberately do NOT preserve existing.LifecycleStatus
					// here. The serverless node is constructed above with
					// LifecycleStatus = AgentStatusReady, which is the correct state for a
					// serverless agent that just completed discovery. Overwriting with a
					// stale terminal status from a previous row would break downstream
					// status inference (webhook event type, health monitoring, etc.).
					carryOverApprovedTags(&candidate, existing.ApprovedTags)
					if !alreadyRevokedForShrink && approvedTagsShrank(existing.ApprovedTags, candidate.ApprovedTags) {
						return nil, errNeedShrinkTagVCRevoke
					}
				}
				persistedNode = candidate
				return &candidate, nil
			})
			if errors.Is(err, errServerlessAgentPendingApproval) {
				logger.Logger.Warn().Msgf("⏸️ Rejecting serverless re-registration for node %s: agent is pending_approval (admin action required)", baseNode.ID)
				c.JSON(http.StatusServiceUnavailable, gin.H{
					"error":   "agent_pending_approval",
					"message": fmt.Sprintf("agent node '%s' is awaiting tag approval and cannot re-register", baseNode.ID),
				})
				return
			}
			if errors.Is(err, errNeedShrinkTagVCRevoke) {
				if revokeErr := storageProvider.RevokeAgentTagVC(ctx, baseNode.ID); revokeErr != nil {
					if errors.Is(revokeErr, storage.ErrNoActiveAgentTagVC) {
						logger.Logger.Debug().Err(revokeErr).Str("agent_id", baseNode.ID).Msg("No active agent tag VC to revoke after serverless approved tags shrank")
					} else {
						logger.Logger.Warn().Err(revokeErr).Str("agent_id", baseNode.ID).Msg("Failed to revoke stale agent tag VC before persisting shrunk serverless approvals")
						c.JSON(http.StatusInternalServerError, gin.H{
							"error":   "Failed to revoke stale tag credential",
							"details": revokeErr.Error(),
						})
						return
					}
				}
				alreadyRevokedForShrink = true
				continue
			}
			if err != nil {
				logger.Logger.Error().Err(err).Msg("❌ Failed to register serverless agent")
				c.JSON(http.StatusInternalServerError, gin.H{
					"error":   "Failed to register serverless agent",
					"details": err.Error(),
				})
				return
			}
			break
		}
		newNode = persistedNode
		events.PublishNodeRegistered(newNode.ID, &newNode)
		InvalidateDiscoveryCache()

		logger.Logger.Info().Msgf("✅ Successfully registered serverless agent: %s", newNode.ID)

		// Create DID:web document so the DID auth middleware can verify this agent.
		// This is non-fatal — DID:key registration above is the critical path.
		if didWebService != nil {
			if _, _, err := didWebService.GetOrCreateDIDDocument(ctx, newNode.ID); err != nil {
				logger.Logger.Warn().Err(err).Msgf("⚠️ DID:web document creation failed for serverless agent %s (non-fatal)", newNode.ID)
			} else {
				logger.Logger.Debug().Msgf("✅ DID:web document ensured for serverless agent %s", newNode.ID)
			}
		}

		// Touch presence manager
		if presenceManager != nil {
			presenceManager.Touch(newNode.ID, newNode.Version, time.Now().UTC())
		}

		nodePayload := gin.H{
			"id":              newNode.ID,
			"version":         newNode.Version,
			"deployment_type": newNode.DeploymentType,
			"invocation_url":  newNode.InvocationURL,
			"reasoners_count": len(newNode.Reasoners),
			"skills_count":    len(newNode.Skills),
		}
		responsePayload := gin.H{
			"success": true,
			"message": "Serverless agent registered successfully",
			"node":    nodePayload,
		}
		if agentDID != "" {
			nodePayload["agent_did"] = agentDID
			responsePayload["agent_did"] = agentDID
		}
		c.JSON(http.StatusCreated, responsePayload)
	}
}
