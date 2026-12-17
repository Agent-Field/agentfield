package services

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/google/uuid"
)

// ErrNotPendingApproval indicates the agent is not in pending_approval status.
var ErrNotPendingApproval = errors.New("agent is not pending approval")

var errTagsAlreadyRevoked = errors.New("already_revoked: agent tags are already revoked")

const postCommitVCRevokeTimeout = 5 * time.Second

const (
	pendingApprovalSourceKey          = "pending_approval_source"
	pendingApprovalSourceRegistration = "registration"

	// tagRejectionReasonKey and rejectedTagsKey hold, in the node's existing
	// Metadata.Custom blob, the administrator's tag-rejection reason and the
	// tags that were rejected, so GET /api/v1/nodes/:id can surface them.
	tagRejectionReasonKey = "tag_rejection_reason"
	rejectedTagsKey       = "rejected_tags"
)

// RecordTagRejection stores the rejection reason and rejected tags on the agent's
// metadata. Called inside the agent row update so no extra write is needed.
func RecordTagRejection(agent *types.AgentNode, reason string, rejectedTags []string) {
	if agent == nil {
		return
	}
	if agent.Metadata.Custom == nil {
		agent.Metadata.Custom = map[string]interface{}{}
	}
	agent.Metadata.Custom[tagRejectionReasonKey] = strings.TrimSpace(reason)
	if len(rejectedTags) > 0 {
		agent.Metadata.Custom[rejectedTagsKey] = append([]string(nil), rejectedTags...)
	} else {
		delete(agent.Metadata.Custom, rejectedTagsKey)
	}
}

// ClearTagRejection removes any stored tag-rejection reason and tags from the
// agent's metadata, used when the agent moves on to another approval state.
func ClearTagRejection(agent *types.AgentNode) {
	if agent == nil || agent.Metadata.Custom == nil {
		return
	}
	delete(agent.Metadata.Custom, tagRejectionReasonKey)
	delete(agent.Metadata.Custom, rejectedTagsKey)
}

// TagRejectionFromMetadata reads a stored tag rejection (if any) from the
// agent's metadata onto its wire-facing fields.
func TagRejectionFromMetadata(agent *types.AgentNode) {
	if agent == nil {
		return
	}
	reason, _ := agent.Metadata.Custom[tagRejectionReasonKey].(string)
	agent.TagRejectionReason = reason
	if raw, ok := agent.Metadata.Custom[rejectedTagsKey]; ok {
		if tags, ok := raw.([]string); ok {
			agent.RejectedTags = append([]string(nil), tags...)
		} else if anys, ok := raw.([]interface{}); ok {
			for _, a := range anys {
				if s, ok := a.(string); ok {
					agent.RejectedTags = append(agent.RejectedTags, s)
				}
			}
		}
	}
	if len(agent.RejectedTags) == 0 {
		agent.RejectedTags = nil
	}
}

// IsRegistrationPendingApproval reports whether an agent's pending_approval
// state originated from registration tag evaluation rather than an explicit
// admin revocation.
func IsRegistrationPendingApproval(agent *types.AgentNode) bool {
	if agent == nil || agent.Metadata.Custom == nil {
		return false
	}
	source, _ := agent.Metadata.Custom[pendingApprovalSourceKey].(string)
	return source == pendingApprovalSourceRegistration
}

// MarkRegistrationPendingApproval records that the agent's pending_approval
// status came from registration tag evaluation rather than admin revocation.
func MarkRegistrationPendingApproval(agent *types.AgentNode) {
	if agent == nil {
		return
	}
	if agent.Metadata.Custom == nil {
		agent.Metadata.Custom = map[string]interface{}{}
	}
	agent.Metadata.Custom[pendingApprovalSourceKey] = pendingApprovalSourceRegistration
}

// ClearPendingApprovalSource removes the registration-pending marker so that
// untrusted registration payloads cannot spoof it and admin transitions start clean.
func ClearPendingApprovalSource(agent *types.AgentNode) {
	if agent == nil || agent.Metadata.Custom == nil {
		return
	}
	delete(agent.Metadata.Custom, pendingApprovalSourceKey)
}

func applyApprovedTagsToItems(agent *types.AgentNode, approvedSet map[string]struct{}) {
	for i := range agent.Reasoners {
		var approved []string
		proposed := agent.Reasoners[i].ProposedTags
		if len(proposed) == 0 {
			proposed = agent.Reasoners[i].Tags
		}
		for _, t := range proposed {
			if _, ok := approvedSet[strings.ToLower(strings.TrimSpace(t))]; ok {
				approved = append(approved, t)
			}
		}
		agent.Reasoners[i].ApprovedTags = approved
	}

	for i := range agent.Skills {
		var approved []string
		proposed := agent.Skills[i].ProposedTags
		if len(proposed) == 0 {
			proposed = agent.Skills[i].Tags
		}
		for _, t := range proposed {
			if _, ok := approvedSet[strings.ToLower(strings.TrimSpace(t))]; ok {
				approved = append(approved, t)
			}
		}
		agent.Skills[i].ApprovedTags = approved
	}

	types.HydrateAgentSessions(agent)
	for i := range agent.Sessions {
		var approved []string
		proposed := agent.Sessions[i].ProposedTags
		if len(proposed) == 0 {
			proposed = agent.Sessions[i].Tags
		}
		for _, t := range proposed {
			if _, ok := approvedSet[strings.ToLower(strings.TrimSpace(t))]; ok {
				approved = append(approved, t)
			}
		}
		agent.Sessions[i].ApprovedTags = approved
	}
	types.SyncAgentSessionsToMetadata(agent)
}

// TagApprovalResult holds the outcome of evaluating proposed tags against approval rules.
type TagApprovalResult struct {
	AutoApproved    []string
	ManualReview    []string
	Forbidden       []string
	AllAutoApproved bool
}

// TagApprovalStorage defines storage operations needed by the tag approval service.
type TagApprovalStorage interface {
	GetAgent(ctx context.Context, id string) (*types.AgentNode, error)
	RegisterAgent(ctx context.Context, node *types.AgentNode) error
	UpdateAgentLocked(ctx context.Context, id, version string, fn func(existing *types.AgentNode) (*types.AgentNode, error)) error
	ListAgentsByLifecycleStatus(ctx context.Context, status types.AgentLifecycleStatus) ([]*types.AgentNode, error)
	GetAgentDID(ctx context.Context, agentID string) (*types.AgentDIDInfo, error)
	StoreAgentTagVC(ctx context.Context, agentID, agentDID, vcID, vcDocument, signature string, issuedAt time.Time, expiresAt *time.Time) error
	RevokeAgentTagVC(ctx context.Context, agentID string) error
}

type agentTagVCReader interface {
	GetAgentTagVC(ctx context.Context, agentID string) (*types.AgentTagVCRecord, error)
}

type agentVersionReader interface {
	GetAgentVersion(ctx context.Context, id, version string) (*types.AgentNode, error)
}

// TagApprovalVCService defines the VC signing operations needed by the tag approval service.
type TagApprovalVCService interface {
	GetDIDService() *DIDService
	SignAgentTagVC(vc *types.AgentTagVCDocument) (*types.VCProof, error)
}

// TagApprovalService evaluates proposed tags against approval rules and manages
// the tag approval workflow for agents.
type TagApprovalService struct {
	config    config.TagApprovalRulesConfig
	storage   TagApprovalStorage
	vcService TagApprovalVCService // optional, can be nil
	onRevoke  func(ctx context.Context, agentID string)
	onApprove func(ctx context.Context, agentID string)
	onReject  func(ctx context.Context, agentID, reason string)
	mu        sync.RWMutex
}

// NewTagApprovalService creates a new tag approval service.
func NewTagApprovalService(cfg config.TagApprovalRulesConfig, storage TagApprovalStorage) *TagApprovalService {
	defaultMode := cfg.DefaultMode
	if defaultMode == "" {
		defaultMode = "auto"
	}
	cfg.DefaultMode = defaultMode

	return &TagApprovalService{
		config:  cfg,
		storage: storage,
	}
}

// SetOnRevokeCallback sets a callback invoked after tags are revoked,
// used to clear status caches and presence leases.
// Must be called during initialization before any concurrent use.
func (s *TagApprovalService) SetOnRevokeCallback(fn func(ctx context.Context, agentID string)) {
	s.onRevoke = fn
}

// SetOnApproveCallback sets a callback invoked after tags are approved.
// Must be called during initialization before any concurrent use.
func (s *TagApprovalService) SetOnApproveCallback(fn func(ctx context.Context, agentID string)) {
	s.onApprove = fn
}

// SetOnRejectCallback sets a callback invoked after tags are rejected.
// Must be called during initialization before any concurrent use.
func (s *TagApprovalService) SetOnRejectCallback(fn func(ctx context.Context, agentID, reason string)) {
	s.onReject = fn
}

// SetVCService sets the VC service for tag VC issuance (optional dependency).
// Must be called during initialization before any concurrent use.
func (s *TagApprovalService) SetVCService(vcService TagApprovalVCService) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.vcService = vcService
}

// IsEnabled returns true if any tag approval rules require non-auto behavior.
func (s *TagApprovalService) IsEnabled() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.config.Rules) > 0 || s.config.DefaultMode != "auto"
}

// EvaluateTags evaluates a set of proposed tags against the configured approval rules.
func (s *TagApprovalService) EvaluateTags(proposedTags []string) TagApprovalResult {
	s.mu.RLock()
	defer s.mu.RUnlock()

	result := TagApprovalResult{}

	for _, tag := range proposedTags {
		normalized := strings.ToLower(strings.TrimSpace(tag))
		if normalized == "" {
			continue
		}

		mode := s.getTagApprovalMode(normalized)
		switch mode {
		case "auto":
			result.AutoApproved = append(result.AutoApproved, normalized)
		case "manual":
			result.ManualReview = append(result.ManualReview, normalized)
		case "forbidden":
			result.Forbidden = append(result.Forbidden, normalized)
		default:
			// Unknown mode treated as manual for safety
			result.ManualReview = append(result.ManualReview, normalized)
		}
	}

	result.AllAutoApproved = len(result.ManualReview) == 0 && len(result.Forbidden) == 0
	return result
}

// getTagApprovalMode returns the approval mode for a specific tag.
func (s *TagApprovalService) getTagApprovalMode(tag string) string {
	for _, rule := range s.config.Rules {
		for _, ruleTag := range rule.Tags {
			normalized := strings.ToLower(strings.TrimSpace(ruleTag))
			if normalized == tag {
				return rule.Approval
			}
		}
	}
	return s.config.DefaultMode
}

// CollectAllProposedTags extracts all proposed tags from an agent's reasoners, skills,
// and agent-level ProposedTags field.
func CollectAllProposedTags(agent *types.AgentNode) []string {
	seen := make(map[string]struct{})
	var tags []string

	add := func(tag string) {
		normalized := strings.ToLower(strings.TrimSpace(tag))
		if normalized == "" {
			return
		}
		if _, exists := seen[normalized]; exists {
			return
		}
		seen[normalized] = struct{}{}
		tags = append(tags, normalized)
	}

	// Collect agent-level proposed tags (sent by SDKs as top-level proposed_tags).
	for _, t := range agent.ProposedTags {
		add(t)
	}

	for _, r := range agent.Reasoners {
		proposed := r.ProposedTags
		if len(proposed) == 0 {
			proposed = r.Tags
		}
		for _, t := range proposed {
			add(t)
		}
	}

	for _, sk := range agent.Skills {
		proposed := sk.ProposedTags
		if len(proposed) == 0 {
			proposed = sk.Tags
		}
		for _, t := range proposed {
			add(t)
		}
	}

	types.HydrateAgentSessions(agent)
	for _, session := range agent.Sessions {
		proposed := session.ProposedTags
		if len(proposed) == 0 {
			proposed = session.Tags
		}
		for _, t := range proposed {
			add(t)
		}
	}

	return tags
}

func requireExistingAgent(agent *types.AgentNode, agentID string) error {
	if agent == nil {
		return fmt.Errorf("agent node with ID '%s' not found", agentID)
	}
	return nil
}

// ApproveAgentTags approves an agent's tags, setting approved_tags and transitioning
// the lifecycle status from pending_approval to starting.
func (s *TagApprovalService) ApproveAgentTags(ctx context.Context, agentID string, approvedTags []string, approvedBy string) error {
	var approvedVersion string
	err := s.storage.UpdateAgentLocked(ctx, agentID, "", func(agent *types.AgentNode) (*types.AgentNode, error) {
		if err := requireExistingAgent(agent, agentID); err != nil {
			return nil, err
		}
		if agent.LifecycleStatus != types.AgentStatusPendingApproval {
			return nil, fmt.Errorf("%w: agent %s (current status: %s)", ErrNotPendingApproval, agentID, agent.LifecycleStatus)
		}

		agent.ApprovedTags = approvedTags
		agent.LifecycleStatus = types.AgentStatusStarting
		ClearPendingApprovalSource(agent)
		ClearTagRejection(agent)

		// Set approved tags on each reasoner, skill, and session
		approvedSet := make(map[string]struct{})
		for _, t := range approvedTags {
			approvedSet[strings.ToLower(strings.TrimSpace(t))] = struct{}{}
		}
		applyApprovedTagsToItems(agent, approvedSet)
		approvedVersion = agent.Version
		return agent, nil
	})
	if err != nil {
		return err
	}

	logger.Logger.Info().
		Str("agent_id", agentID).
		Strs("approved_tags", approvedTags).
		Str("approved_by", approvedBy).
		Msg("Agent tags approved")

	events.PublishAgentTagsApproved(agentID, approvedTags, approvedBy)

	// Issue a signed Agent Tag VC (non-fatal on failure)
	// The row has committed: a client that goes away now must not leave it without its VC.
	vcIssueCtx, cancelIssue := context.WithTimeout(context.WithoutCancel(ctx), postCommitVCRevokeTimeout)
	s.issueTagVCForVersion(vcIssueCtx, agentID, approvedVersion, approvedTags, approvedBy)
	cancelIssue()

	if s.onApprove != nil {
		s.onApprove(ctx, agentID)
	}

	return nil
}

// ApproveAgentTagsPerSkill approves tags at per-skill/per-reasoner/per-session granularity.
func (s *TagApprovalService) ApproveAgentTagsPerSkill(ctx context.Context, agentID string, skillTags map[string][]string, reasonerTags map[string][]string, sessionTags map[string][]string, approvedBy string) error {
	var allApproved []string
	var approvedVersion string
	err := s.storage.UpdateAgentLocked(ctx, agentID, "", func(agent *types.AgentNode) (*types.AgentNode, error) {
		if err := requireExistingAgent(agent, agentID); err != nil {
			return nil, err
		}
		if agent.LifecycleStatus != types.AgentStatusPendingApproval {
			return nil, fmt.Errorf("%w: agent %s (current status: %s)", ErrNotPendingApproval, agentID, agent.LifecycleStatus)
		}

		for i := range agent.Reasoners {
			if tags, ok := reasonerTags[agent.Reasoners[i].ID]; ok {
				agent.Reasoners[i].ApprovedTags = tags
			}
		}

		for i := range agent.Skills {
			if tags, ok := skillTags[agent.Skills[i].ID]; ok {
				agent.Skills[i].ApprovedTags = tags
			}
		}
		types.HydrateAgentSessions(agent)
		for i := range agent.Sessions {
			if tags, ok := sessionTags[agent.Sessions[i].Name]; ok {
				agent.Sessions[i].ApprovedTags = tags
			}
		}
		types.SyncAgentSessionsToMetadata(agent)

		// Collect all approved tags for the agent-level field
		seen := make(map[string]struct{})
		var collected []string
		for _, r := range agent.Reasoners {
			for _, t := range r.ApprovedTags {
				normalized := strings.ToLower(strings.TrimSpace(t))
				if _, exists := seen[normalized]; !exists {
					seen[normalized] = struct{}{}
					collected = append(collected, normalized)
				}
			}
		}
		for _, sk := range agent.Skills {
			for _, t := range sk.ApprovedTags {
				normalized := strings.ToLower(strings.TrimSpace(t))
				if _, exists := seen[normalized]; !exists {
					seen[normalized] = struct{}{}
					collected = append(collected, normalized)
				}
			}
		}
		for _, session := range agent.Sessions {
			for _, t := range session.ApprovedTags {
				normalized := strings.ToLower(strings.TrimSpace(t))
				if _, exists := seen[normalized]; !exists {
					seen[normalized] = struct{}{}
					collected = append(collected, normalized)
				}
			}
		}

		agent.ApprovedTags = collected
		agent.LifecycleStatus = types.AgentStatusStarting
		ClearPendingApprovalSource(agent)
		allApproved = collected
		approvedVersion = agent.Version
		return agent, nil
	})
	if err != nil {
		return err
	}

	logger.Logger.Info().
		Str("agent_id", agentID).
		Str("approved_by", approvedBy).
		Msg("Agent tags approved (per-skill)")

	events.PublishAgentTagsApproved(agentID, allApproved, approvedBy)

	// Issue a signed Agent Tag VC (non-fatal on failure)
	// The row has committed: a client that goes away now must not leave it without its VC.
	vcIssueCtx, cancelIssue := context.WithTimeout(context.WithoutCancel(ctx), postCommitVCRevokeTimeout)
	s.issueTagVCForVersion(vcIssueCtx, agentID, approvedVersion, allApproved, approvedBy)
	cancelIssue()

	if s.onApprove != nil {
		s.onApprove(ctx, agentID)
	}

	return nil
}

// RejectAgentTags rejects an agent's proposed tags.
func (s *TagApprovalService) RejectAgentTags(ctx context.Context, agentID string, rejectedBy string, reason string) error {
	var rejectedTags []string
	err := s.storage.UpdateAgentLocked(ctx, agentID, "", func(agent *types.AgentNode) (*types.AgentNode, error) {
		if err := requireExistingAgent(agent, agentID); err != nil {
			return nil, err
		}
		if agent.LifecycleStatus != types.AgentStatusPendingApproval {
			return nil, fmt.Errorf("%w: agent %s (current status: %s)", ErrNotPendingApproval, agentID, agent.LifecycleStatus)
		}

		tags := append([]string(nil), agent.ProposedTags...)
		if len(tags) == 0 {
			tags = CollectAllProposedTags(agent)
		}

		agent.LifecycleStatus = types.AgentStatusOffline
		agent.ApprovedTags = nil
		ClearPendingApprovalSource(agent)

		// Clear approved tags on all skills/reasoners
		for i := range agent.Reasoners {
			agent.Reasoners[i].ApprovedTags = nil
		}
		for i := range agent.Skills {
			agent.Skills[i].ApprovedTags = nil
		}
		types.HydrateAgentSessions(agent)
		for i := range agent.Sessions {
			agent.Sessions[i].ApprovedTags = nil
		}
		types.SyncAgentSessionsToMetadata(agent)
		RecordTagRejection(agent, reason, tags)

		rejectedTags = tags
		return agent, nil
	})
	if err != nil {
		return err
	}

	logger.Logger.Info().
		Str("agent_id", agentID).
		Str("rejected_by", rejectedBy).
		Str("reason", reason).
		Msg("Agent tags rejected")

	events.PublishAgentTagsRejected(agentID, rejectedTags, rejectedBy, reason)

	if s.onReject != nil {
		s.onReject(ctx, agentID, reason)
	}

	return nil
}

// RevokeAgentTags revokes an agent's approved tags, transitions it back to
// pending_approval, and revokes its tag VC. Works on agents in any lifecycle status.
func (s *TagApprovalService) RevokeAgentTags(ctx context.Context, agentID string, revokedBy string, reason string) error {
	var revokedTags []string
	err := s.storage.UpdateAgentLocked(ctx, agentID, "", func(agent *types.AgentNode) (*types.AgentNode, error) {
		if err := requireExistingAgent(agent, agentID); err != nil {
			return nil, err
		}

		// Check if agent tags are already revoked (no approved tags, already pending,
		// and not merely parked by registration evaluation).
		if agent.LifecycleStatus == types.AgentStatusPendingApproval && len(agent.ApprovedTags) == 0 && !IsRegistrationPendingApproval(agent) {
			return nil, errTagsAlreadyRevoked
		}

		tags := append([]string(nil), agent.ApprovedTags...)

		// Clear approved tags
		agent.ApprovedTags = nil
		for i := range agent.Reasoners {
			agent.Reasoners[i].ApprovedTags = nil
		}
		for i := range agent.Skills {
			agent.Skills[i].ApprovedTags = nil
		}
		types.HydrateAgentSessions(agent)
		for i := range agent.Sessions {
			agent.Sessions[i].ApprovedTags = nil
		}
		types.SyncAgentSessionsToMetadata(agent)
		agent.LifecycleStatus = types.AgentStatusPendingApproval
		ClearPendingApprovalSource(agent)
		ClearTagRejection(agent)

		revokedTags = tags
		return agent, nil
	})
	if err != nil {
		if errors.Is(err, errTagsAlreadyRevoked) {
			// Idempotent repair: if a previous revoke committed the row but failed
			// before revoking the tag VC, revoke any surviving active VC unless a
			// concurrent approval has since granted tags.
			vcRevokeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), postCommitVCRevokeTimeout)
			defer cancel()
			if currentAgent, agentErr := s.storage.GetAgent(vcRevokeCtx, agentID); agentErr != nil || currentAgent == nil || len(currentAgent.ApprovedTags) == 0 {
				s.revokeTagVCWithLogging(vcRevokeCtx, agentID, "repairing tag VC on already-revoked agent")
			}
		}
		return err
	}

	// Revoke the agent tag VC AFTER committing the revoked agent row so any
	// racing registration sees the revoked row and cannot resurrect a VC.
	// Detach from caller cancellation with a short timeout so a client disconnect
	// after the row commit cannot strand an active tag VC.
	vcRevokeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), postCommitVCRevokeTimeout)
	defer cancel()
	s.revokeTagVCWithLogging(vcRevokeCtx, agentID, "revoking agent tags")

	logger.Logger.Info().
		Str("agent_id", agentID).
		Str("revoked_by", revokedBy).
		Str("reason", reason).
		Msg("Agent tags revoked")

	events.PublishAgentTagsRevoked(agentID, revokedTags, revokedBy)

	if s.onRevoke != nil {
		s.onRevoke(ctx, agentID)
	}

	return nil
}

// ListPendingAgents returns all agents currently in pending_approval status.
func (s *TagApprovalService) ListPendingAgents(ctx context.Context) ([]*types.AgentNode, error) {
	return s.storage.ListAgentsByLifecycleStatus(ctx, types.AgentStatusPendingApproval)
}

// ProcessRegistrationTags evaluates tags at registration time and returns the result.
// The caller should use this to decide whether to set the agent to pending or auto-approve.
//
// If the agent already carries ApprovedTags (preserved from a previous registration),
// and the proposed tags haven't changed, the existing approval state is kept intact.
// This prevents forcing re-approval after every CP restart or agent reconnect.
func (s *TagApprovalService) ProcessRegistrationTags(agent *types.AgentNode) TagApprovalResult {
	allProposed := CollectAllProposedTags(agent)
	agent.ProposedTags = allProposed

	result := s.EvaluateTags(allProposed)

	// If the agent already has approved tags (re-registration), check whether the
	// proposed tags are still covered by the existing approval. If so, keep the
	// current approval state and don't force the agent back to pending_approval.
	if len(agent.ApprovedTags) > 0 {
		existingApproved := make(map[string]struct{})
		for _, t := range agent.ApprovedTags {
			existingApproved[strings.ToLower(strings.TrimSpace(t))] = struct{}{}
		}

		// Check that every manual-review tag is already approved.
		allCovered := true
		for _, t := range result.ManualReview {
			if _, ok := existingApproved[strings.ToLower(strings.TrimSpace(t))]; !ok {
				allCovered = false
				break
			}
		}

		if allCovered {
			// Existing approval covers all manual-review tags. Also include any
			// newly proposed auto-approved tags so they take effect immediately.
			addedAuto := false
			for _, t := range result.AutoApproved {
				if _, ok := existingApproved[t]; !ok {
					existingApproved[t] = struct{}{}
					agent.ApprovedTags = append(agent.ApprovedTags, t)
					addedAuto = true
				}
			}
			if addedAuto {
				applyApprovedTagsToItems(agent, existingApproved)
			}
			return result
		}

		// Some new tags need approval. Only require approval for the new ones;
		// keep previously-approved tags in the approved set.
		for _, t := range result.AutoApproved {
			existingApproved[strings.ToLower(strings.TrimSpace(t))] = struct{}{}
		}
		merged := make([]string, 0, len(existingApproved))
		for t := range existingApproved {
			merged = append(merged, t)
		}
		agent.ApprovedTags = merged
		applyApprovedTagsToItems(agent, existingApproved)
		agent.LifecycleStatus = types.AgentStatusPendingApproval
		return result
	}

	if result.AllAutoApproved {
		// Auto-approve: set approved tags immediately from the evaluated set
		// so legacy item.Tags cannot leak unapproved tags when proposed_tags differs.
		agent.ApprovedTags = result.AutoApproved
		applyApprovedTagsToItems(agent, normalizeTagSet(result.AutoApproved))
	} else {
		// Needs approval: only auto-approved tags are set
		agent.ApprovedTags = result.AutoApproved
		agent.LifecycleStatus = types.AgentStatusPendingApproval
	}

	return result
}

// TagVCProvenance captures the tag set and approval metadata from an active
// Agent Tag VC before it is revoked or replaced during re-registration.
type TagVCProvenance struct {
	Tags       []string
	ApprovedBy string
	ApprovedAt string
}

func normalizeTagSet(tags []string) map[string]struct{} {
	set := make(map[string]struct{}, len(tags))
	for _, t := range tags {
		if norm := strings.ToLower(strings.TrimSpace(t)); norm != "" {
			set[norm] = struct{}{}
		}
	}
	return set
}

func tagSetsEqual(a, b []string) bool {
	setA := normalizeTagSet(a)
	setB := normalizeTagSet(b)
	if len(setA) != len(setB) {
		return false
	}
	for k := range setA {
		if _, ok := setB[k]; !ok {
			return false
		}
	}
	return true
}

func isTagSubset(subset, superset []string) bool {
	sub := normalizeTagSet(subset)
	if len(sub) == 0 {
		return false
	}
	super := normalizeTagSet(superset)
	for k := range sub {
		if _, ok := super[k]; !ok {
			return false
		}
	}
	return true
}

func parseActiveTagVCProvenance(record *types.AgentTagVCRecord) (*TagVCProvenance, bool) {
	if record == nil || record.RevokedAt != nil || strings.TrimSpace(record.VCDocument) == "" {
		return nil, false
	}
	var doc types.AgentTagVCDocument
	if err := json.Unmarshal([]byte(record.VCDocument), &doc); err != nil {
		return nil, false
	}
	return &TagVCProvenance{
		Tags:       doc.CredentialSubject.Permissions.Tags,
		ApprovedBy: doc.CredentialSubject.ApprovedBy,
		ApprovedAt: doc.CredentialSubject.ApprovedAt,
	}, true
}

func (s *TagApprovalService) revokeTagVCWithLogging(ctx context.Context, agentID string, reason string) {
	if s.storage == nil {
		return
	}
	if err := s.storage.RevokeAgentTagVC(ctx, agentID); err != nil {
		if errors.Is(err, storage.ErrNoActiveAgentTagVC) {
			logger.Logger.Debug().Err(err).Str("agent_id", agentID).Str("reason", reason).Msg("No active agent tag VC to revoke")
			return
		}
		logger.Logger.Warn().Err(err).Str("agent_id", agentID).Str("reason", reason).Msg("Failed to revoke agent tag VC")
	}
}

// CaptureActiveTagVCProvenance reads the currently active Tag VC for an agent
// so its ApprovedBy/ApprovedAt provenance can be preserved if it is revoked and
// reissued for a subset of its already-approved tags.
func (s *TagApprovalService) CaptureActiveTagVCProvenance(ctx context.Context, agentID string) *TagVCProvenance {
	reader, ok := s.storage.(agentTagVCReader)
	if !ok {
		return nil
	}
	record, err := reader.GetAgentTagVC(ctx, agentID)
	if err != nil {
		if !errors.Is(err, storage.ErrAgentTagVCNotFound) {
			logger.Logger.Warn().Err(err).Str("agent_id", agentID).Msg("Failed to load active agent tag VC provenance")
		}
		return nil
	}
	prov, ok := parseActiveTagVCProvenance(record)
	if !ok {
		return nil
	}
	return prov
}

func (s *TagApprovalService) getAgentForVersion(ctx context.Context, agentID, version string) (*types.AgentNode, error) {
	if version != "" {
		if reader, ok := s.storage.(agentVersionReader); ok {
			return reader.GetAgentVersion(ctx, agentID, version)
		}
	}
	return s.storage.GetAgent(ctx, agentID)
}

// IssueAutoApprovedTagsVC issues a Tag VC for auto-approved agents during registration.
// This must be called AFTER the agent is stored and DID is registered.
func (s *TagApprovalService) IssueAutoApprovedTagsVC(ctx context.Context, agentID string, approvedTags []string) {
	s.IssueAutoApprovedTagsVCForVersion(ctx, agentID, "", approvedTags)
}

// IssueAutoApprovedTagsVCForVersion issues a Tag VC for a specific registered agent version.
func (s *TagApprovalService) IssueAutoApprovedTagsVCForVersion(ctx context.Context, agentID, version string, approvedTags []string) {
	s.issueTagVCForVersion(ctx, agentID, version, approvedTags, "system:auto-approved")
}

// SyncAgentTagVC reconciles an agent's Tag VC against approvedTags using
// default re-registration provenance.
func (s *TagApprovalService) SyncAgentTagVC(ctx context.Context, agentID string, approvedTags []string) {
	s.ReconcileAgentTagVCForVersion(ctx, agentID, "", approvedTags, "system:reregistration", nil)
}

// ReconcileAgentTagVC performs level-triggered reconciliation of an agent's
// Tag VC against approvedTags:
//   - When approvedTags is empty, revokes any active VC.
//   - When approvedTags is non-empty, compares the active VC's normalized tags
//     to approvedTags and leaves it intact if equal; otherwise reissues a signed
//     VC (preserving ApprovedBy/ApprovedAt from the replaced VC when all
//     retained tags were already approved). If issuance is unavailable or fails,
//     revokes any active VC so stale tags fail closed.
func (s *TagApprovalService) ReconcileAgentTagVC(ctx context.Context, agentID string, approvedTags []string, defaultApprovedBy string, previous *TagVCProvenance) {
	s.ReconcileAgentTagVCForVersion(ctx, agentID, "", approvedTags, defaultApprovedBy, previous)
}

// ReconcileAgentTagVCForVersion reconciles an agent's Tag VC against the row
// for a specific registered version (or default/newest version when empty).
func (s *TagApprovalService) ReconcileAgentTagVCForVersion(ctx context.Context, agentID, version string, approvedTags []string, defaultApprovedBy string, previous *TagVCProvenance) {
	if s.storage == nil {
		return
	}

	var (
		record       *types.AgentTagVCRecord
		err          error
		activeRecord bool
		readErr      bool
	)
	if reader, ok := s.storage.(agentTagVCReader); ok {
		record, err = reader.GetAgentTagVC(ctx, agentID)
		readErr = err != nil && !errors.Is(err, storage.ErrAgentTagVCNotFound)
		if readErr {
			logger.Logger.Warn().Err(err).Str("agent_id", agentID).Msg("Failed to read agent tag VC for reconciliation")
		} else if err == nil && record != nil && record.RevokedAt == nil {
			activeRecord = true
		}
	} else {
		// Without a VC reader we cannot verify whether an active VC exists;
		// treat as unknown so empty approved sets or failed reissues still revoke.
		readErr = true
	}

	if len(approvedTags) == 0 {
		if activeRecord || readErr {
			// Re-check the committed row for this version so a concurrent admin
			// approval that just issued a Tag VC is not revoked by a stale empty snapshot.
			if currentAgent, agentErr := s.getAgentForVersion(ctx, agentID, version); agentErr == nil && currentAgent != nil && len(currentAgent.ApprovedTags) > 0 {
				return
			}
			s.revokeTagVCWithLogging(ctx, agentID, "approved tags empty")
		}
		return
	}

	prov := previous
	if activeRecord {
		if activeProv, ok := parseActiveTagVCProvenance(record); ok {
			if tagSetsEqual(activeProv.Tags, approvedTags) {
				return
			}
			prov = activeProv
		}
	}

	approvedBy := defaultApprovedBy
	if approvedBy == "" {
		approvedBy = "system:reregistration"
	}
	approvedAt := ""
	if prov != nil && isTagSubset(approvedTags, prov.Tags) {
		if prov.ApprovedBy != "" {
			approvedBy = prov.ApprovedBy
		}
		if prov.ApprovedAt != "" {
			approvedAt = prov.ApprovedAt
		}
	}

	if s.issueTagVCWithProvenance(ctx, agentID, version, approvedTags, approvedBy, approvedAt) {
		return
	}

	if activeRecord || readErr {
		s.revokeTagVCWithLogging(ctx, agentID, "tag VC reissue failed during reconciliation")
	}
}

// issueTagVC creates and stores a signed Agent Tag VC for an agent.
// Returns true if the VC was signed and stored. Non-fatal on failure.
func (s *TagApprovalService) issueTagVC(ctx context.Context, agentID string, approvedTags []string, approvedBy string) bool {
	return s.issueTagVCForVersion(ctx, agentID, "", approvedTags, approvedBy)
}

func (s *TagApprovalService) issueTagVCForVersion(ctx context.Context, agentID, version string, approvedTags []string, approvedBy string) bool {
	return s.issueTagVCWithProvenance(ctx, agentID, version, approvedTags, approvedBy, "")
}

func (s *TagApprovalService) issueTagVCWithProvenance(ctx context.Context, agentID, version string, approvedTags []string, approvedBy string, approvedAt string) bool {
	s.mu.RLock()
	vcSvc := s.vcService
	s.mu.RUnlock()
	if vcSvc == nil || s.storage == nil {
		return false
	}

	// Get agent's DID
	agentDIDInfo, err := s.storage.GetAgentDID(ctx, agentID)
	if err != nil {
		logger.Logger.Warn().Err(err).Str("agent_id", agentID).Msg("Cannot issue tag VC: agent DID not found")
		return false
	}

	// Get control plane issuer DID
	var issuerDID string
	didService := vcSvc.GetDIDService()
	if didService != nil {
		if rootDID, err := didService.GetControlPlaneIssuerDID(); err == nil {
			issuerDID = rootDID
		}
	}
	if issuerDID == "" {
		logger.Logger.Warn().Str("agent_id", agentID).Msg("Cannot issue tag VC: no issuer DID available")
		return false
	}

	currentTags := append([]string(nil), approvedTags...)
	currentApprovedBy := approvedBy
	currentApprovedAt := approvedAt

	const maxPostStoreReissues = 2
	for attempt := 0; attempt <= maxPostStoreReissues; attempt++ {
		now := time.Now()
		effectiveApprovedAt := currentApprovedAt
		if effectiveApprovedAt == "" {
			effectiveApprovedAt = now.Format(time.RFC3339)
		}
		vcID := fmt.Sprintf("urn:agentfield:agent-tag-vc:%s", uuid.New().String())

		vc := &types.AgentTagVCDocument{
			Context: []string{
				"https://www.w3.org/2018/credentials/v1",
			},
			Type: []string{
				"VerifiableCredential",
				"AgentTagCredential",
			},
			ID:           vcID,
			Issuer:       issuerDID,
			IssuanceDate: now.Format(time.RFC3339),
			CredentialSubject: types.AgentTagVCCredentialSubject{
				ID:      agentDIDInfo.DID,
				AgentID: agentID,
				Permissions: types.AgentTagVCPermissions{
					Tags:           currentTags,
					AllowedCallees: []string{"*"},
				},
				ApprovedBy: currentApprovedBy,
				ApprovedAt: effectiveApprovedAt,
			},
		}

		// Sign the VC
		proof, err := vcSvc.SignAgentTagVC(vc)
		if err != nil {
			logger.Logger.Warn().Err(err).Str("agent_id", agentID).Msg("Failed to sign agent tag VC")
			if attempt > 0 {
				s.revokeTagVCWithLogging(ctx, agentID, "corrective tag VC signing failed")
			}
			return false
		}
		vc.Proof = proof

		// Serialize the VC document
		vcDocJSON, err := json.Marshal(vc)
		if err != nil {
			logger.Logger.Warn().Err(err).Str("agent_id", agentID).Msg("Failed to marshal agent tag VC")
			if attempt > 0 {
				s.revokeTagVCWithLogging(ctx, agentID, "corrective tag VC marshal failed")
			}
			return false
		}

		// Extract signature value for storage
		signature := ""
		if proof != nil {
			signature = proof.ProofValue
		}

		// Store the VC
		if err := s.storage.StoreAgentTagVC(ctx, agentID, agentDIDInfo.DID, vcID, string(vcDocJSON), signature, now, nil); err != nil {
			logger.Logger.Warn().Err(err).Str("agent_id", agentID).Msg("Failed to store agent tag VC")
			if attempt > 0 {
				s.revokeTagVCWithLogging(ctx, agentID, "corrective tag VC storage failed")
			}
			return false
		}

		// Re-read the committed agent row for this version to ensure a concurrent
		// admin revocation, rejection, or approval change did not race with VC
		// signing/storage (StoreAgentTagVC upserts with revoked_at = NULL).
		currentAgent, err := s.getAgentForVersion(ctx, agentID, version)
		if err != nil {
			logger.Logger.Warn().Err(err).Str("agent_id", agentID).Msg("Failed to re-read agent after storing tag VC")
		} else if currentAgent != nil {
			if len(currentAgent.ApprovedTags) == 0 && (currentAgent.LifecycleStatus == types.AgentStatusPendingApproval || len(currentTags) > 0) {
				s.revokeTagVCWithLogging(ctx, agentID, "concurrent revocation detected after storing tag VC")
				return false
			}
			if !tagSetsEqual(currentTags, currentAgent.ApprovedTags) {
				if attempt == maxPostStoreReissues {
					s.revokeTagVCWithLogging(ctx, agentID, "tag approvals kept changing after storing tag VC")
					return false
				}
				if !isTagSubset(currentAgent.ApprovedTags, currentTags) {
					currentApprovedAt = ""
				}
				currentTags = append([]string(nil), currentAgent.ApprovedTags...)
				continue
			}
		}

		proofType := "none"
		if proof != nil {
			proofType = proof.Type
		}
		logger.Logger.Info().
			Str("agent_id", agentID).
			Str("vc_id", vcID).
			Str("proof_type", proofType).
			Msg("Agent tag VC issued")
		return true
	}

	return false
}
