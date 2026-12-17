package services

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/agenturl"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/internal/utils"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// TriggerDispatcher hands off persisted inbound events to their target reasoner
// over HTTP. It mirrors the proxy logic in handlers/reasoners.go but is
// invoked from non-HTTP code paths (the public ingest handler and the cron
// loop runner) so it must be safe to call concurrently and must not assume
// access to a gin.Context.
//
// When vcService is set and DID is enabled, the dispatcher mints a trigger
// event VC immediately before dispatch and propagates its ID via the
// X-Parent-VC-ID header so the resulting execution VC chains back. VC
// failures are best-effort — they're logged but never block the 200 response
// already returned to the provider.
type TriggerDispatcher struct {
	storage    storage.StorageProvider
	vcService  *VCService
	httpClient *http.Client
	// internalToken is sent as Authorization: Bearer on every dispatch,
	// exactly as the execute controller and the cancel dispatcher send it,
	// so a node running with origin auth can refuse anyone else.
	internalToken string
	// link is the node-initiated link hub. When the target node holds a live
	// link (or has no base_url to reach it on), the dispatch goes down the
	// link instead of over HTTP. nil keeps HTTP for every node.
	link *nodelink.Hub
	// watchedRuns caches positive RunOwner answers because an owner never moves.
	watchedRuns sync.Map
	// authConfig controls pending_approval hold behavior (defaults to wait mode).
	authConfig config.AuthorizationConfig
	// onPendingApprovalSettle is invoked after a TOCTOU re-check detects that a
	// target agent left pending_approval while a trigger hold row was inserted.
	onPendingApprovalSettle func(agentID string)
}

// WithInternalToken sets the bearer every dispatch carries.
func (d *TriggerDispatcher) WithInternalToken(token string) *TriggerDispatcher {
	d.internalToken = token
	return d
}

// WithLink routes dispatches to linked nodes down their link.
func (d *TriggerDispatcher) WithLink(h *nodelink.Hub) *TriggerDispatcher {
	d.link = h
	return d
}

// WithAuthorizationConfig configures pending-approval hold behavior for triggers.
func (d *TriggerDispatcher) WithAuthorizationConfig(cfg config.AuthorizationConfig) *TriggerDispatcher {
	d.authConfig = cfg
	return d
}

// WithPendingApprovalSettleCallback registers the TOCTOU settlement callback.
func (d *TriggerDispatcher) WithPendingApprovalSettleCallback(fn func(agentID string)) *TriggerDispatcher {
	d.onPendingApprovalSettle = fn
	return d
}

// runOwnerSetter is the store's record of who owns a run (storage/relay.go).
type runOwnerSetter interface {
	SetRunOwner(ctx context.Context, runID, owner string) error
}

type runOwnerReader interface {
	RunOwner(ctx context.Context, runID string) (string, error)
}

// isRunWatched reports whether runID has a recorded owner. Positive answers are
// cached in memory because a run's owner never moves; negative answers stay
// uncached.
func (d *TriggerDispatcher) isRunWatched(ctx context.Context, runID string) bool {
	runID = strings.TrimSpace(runID)
	if runID == "" || d.storage == nil {
		return false
	}
	if _, ok := d.watchedRuns.Load(runID); ok {
		return true
	}
	owners, ok := d.storage.(runOwnerReader)
	if !ok {
		return false
	}
	owner, err := owners.RunOwner(ctx, runID)
	if err != nil || strings.TrimSpace(owner) == "" {
		return false
	}
	d.watchedRuns.Store(runID, struct{}{})
	return true
}

// NewTriggerDispatcher returns a dispatcher with sensible defaults.
// vcService may be nil when DID isn't configured — dispatch still works,
// just without VC chain extension.
func NewTriggerDispatcher(storage storage.StorageProvider, vcService *VCService) *TriggerDispatcher {
	return &TriggerDispatcher{
		storage:    storage,
		vcService:  vcService,
		httpClient: agenturl.NewClient(30 * time.Second),
	}
}

// DispatchEvent invokes the trigger's target reasoner with the event payload.
// It is fire-and-forget from the ingest handler's perspective: the caller has
// already persisted the InboundEvent and returned 200 to the provider before
// reaching this point. Failures here update the event row's status only.
//
// The reasoner receives the normalized payload as input and a metadata
// envelope containing source name, event type, and trigger id so handlers can
// route on those when they fan in multiple sources.
func (d *TriggerDispatcher) DispatchEvent(ctx context.Context, trig *types.Trigger, ev *types.InboundEvent) {
	if trig == nil || ev == nil {
		return
	}

	node, err := d.storage.GetAgent(ctx, trig.TargetNodeID)
	if err != nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("target node %q not found: %v", trig.TargetNodeID, err))
		return
	}
	if node == nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("target node %q not found", trig.TargetNodeID))
		return
	}
	if node.Suspension != nil {
		d.markFailed(ctx, ev.ID, "agent_suspended")
		return
	}
	if node.LifecycleStatus == types.AgentStatusPendingApproval && d.authConfig.HoldPendingApprovalEnabled() {
		d.handlePendingApprovalEvent(ctx, node, trig, ev)
		return
	}
	// A linked node takes the dispatch as a dispatch frame (codeaf's factory
	// node) or as the HTTP request itself carried down the link (the Go SDK,
	// whose hello accepts "http").
	linkDispatch := d.link != nil && d.link.LiveFor(node.ID, nodelink.KindDispatch)
	linkHTTP := d.link != nil && d.link.LiveFor(node.ID, nodelink.KindHTTP)
	linked := linkDispatch || linkHTTP
	// A linked node is reached down its link, so an HTTP health probe that
	// cannot reach it (it is behind NAT, or has no base_url) says nothing.
	if !linked && (node.HealthStatus == types.HealthStatusInactive || node.LifecycleStatus == types.AgentStatusOffline) {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("target node %q unreachable (health=%s lifecycle=%s)", trig.TargetNodeID, node.HealthStatus, node.LifecycleStatus))
		return
	}

	reasonerExists := false
	for _, r := range node.Reasoners {
		if r.ID == trig.TargetReasoner {
			reasonerExists = true
			break
		}
	}
	if !reasonerExists {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("reasoner %q not found on node %q", trig.TargetReasoner, trig.TargetNodeID))
		return
	}

	// Mint or reuse a trigger event VC so the resulting execution VC chains
	// back to a CP-rooted credential. For replays, ev.VCID is already set
	// from the original event — reuse it so the chain still terminates at
	// the original signed inbound payload's evidence.
	parentVCID := ev.VCID
	if parentVCID == "" && d.vcService != nil {
		triggerVC, err := d.vcService.GenerateTriggerEventVC(ctx, TriggerEventInput{
			TriggerID:  trig.ID,
			SourceName: trig.SourceName,
			EventType:  ev.EventType,
			EventID:    ev.ID,
			Payload:    ev.RawPayload,
			ReceivedAt: ev.ReceivedAt,
			Verification: types.VCTriggerVerification{
				Passed:    true,
				Algorithm: trig.SourceName,
				Detail:    "verified at ingest",
			},
		})
		if err != nil {
			logger.Logger.Warn().
				Err(err).
				Str("event_id", ev.ID).
				Str("trigger_id", trig.ID).
				Msg("trigger event VC mint failed; dispatching without parent chain")
		} else if triggerVC != nil {
			parentVCID = triggerVC.VCID
			ev.VCID = triggerVC.VCID
		}
	}

	// Build the reasoner input. We hand off the normalized event as `event` and
	// keep `_meta` for trigger context — handlers can ignore the meta when they
	// only care about payload.
	var normalized any
	if len(ev.NormalizedPayload) > 0 {
		_ = json.Unmarshal(ev.NormalizedPayload, &normalized)
	}
	body, err := json.Marshal(map[string]any{
		"event": normalized,
		"_meta": map[string]any{
			"trigger_id":      trig.ID,
			"source":          trig.SourceName,
			"event_type":      ev.EventType,
			"event_id":        ev.ID,
			"idempotency_key": ev.IdempotencyKey,
			"received_at":     ev.ReceivedAt.UTC().Format(time.RFC3339),
		},
	})
	if err != nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("marshal dispatch body: %v", err))
		return
	}

	dispatchWorkflowID := utils.GenerateWorkflowID()
	dispatchExecutionID := utils.GenerateExecutionID()
	requestID := utils.GenerateAgentFieldRequestID()

	// Down the link: a node with a live link, or one with no address at all
	// (it waits in the hub's queue for the node to connect, up to the
	// dispatch expiry). Everything else is HTTP exactly as before.
	if d.link != nil && (linkDispatch || (node.BaseURL == "" && !linkHTTP)) {
		d.dispatchOverLink(ctx, node, trig, ev, dispatchWorkflowID, dispatchExecutionID, requestID, parentVCID, body)
		return
	}

	// A node whose link carries HTTP is reached on its link host, so the
	// request below rides the link (agenturl/link.go) whatever base_url it
	// registered; every other node is dialled exactly as before.
	base := node.BaseURL
	if linkHTTP {
		base = "http://" + agenturl.LinkHost(node.ID)
	}
	endpoint, err := agenturl.ForNode(node.ID, base, "reasoners", trig.TargetReasoner)
	if err != nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("build request: %v", err))
		return
	}
	url := endpoint.String()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("build request: %v", err))
		return
	}
	if err := d.createDispatchRecords(ctx, node, trig, ev, dispatchWorkflowID, dispatchExecutionID, requestID, body); err != nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("create dispatch execution record: %v", err))
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Workflow-ID", dispatchWorkflowID)
	// THE RUN IS THE WORKFLOW. createDispatchRecords files the root under
	// run_id = workflow id; a node that is not told that run mints a fresh one
	// for every child it calls, and the CP then cannot link any child to its
	// parent, so a trigger-started run had a one-node tree.
	req.Header.Set("X-Run-ID", dispatchWorkflowID)
	req.Header.Set("X-Execution-ID", dispatchExecutionID)
	if d.link != nil {
		instance := d.link.ExecutionInstance(ctx, node.ID, dispatchExecutionID)
		req.Header.Set("X-Agent-Instance-ID", instance)
		if endpoint := d.link.InstanceEndpoint(node.ID, instance); endpoint != "" && !linkHTTP {
			if target, err := agenturl.ForNode(node.ID, endpoint, "reasoners", trig.TargetReasoner); err == nil {
				req.URL = target
			}
		}
	}
	if d.isRunWatched(ctx, dispatchWorkflowID) {
		req.Header.Set(nodelink.RunWatchedHeader, "1")
	}
	// Record the workflow ID against the inbound event so the runs-list
	// and run-dag handlers can correlate a triggered run back to this
	// event without walking the DID/VC chain (which only exists when DID
	// is fully wired). Best-effort — failure here doesn't block dispatch.
	if err := d.storage.SetInboundEventDispatchedWorkflow(ctx, ev.ID, dispatchWorkflowID); err != nil {
		logger.Logger.Warn().
			Err(err).
			Str("event_id", ev.ID).
			Str("workflow_id", dispatchWorkflowID).
			Msg("failed to record dispatched workflow id on inbound event")
	}
	req.Header.Set("X-AgentField-Request-ID", requestID)
	req.Header.Set("X-Trigger-ID", trig.ID)
	req.Header.Set("X-Source-Name", trig.SourceName)
	req.Header.Set("X-Event-Type", ev.EventType)
	req.Header.Set("X-Event-ID", ev.ID)
	if parentVCID != "" {
		req.Header.Set("X-Parent-VC-ID", parentVCID)
	}
	if d.internalToken != "" {
		req.Header.Set("Authorization", "Bearer "+d.internalToken)
	}

	resp, err := d.httpClient.Do(req)
	agenturl.WarnNode(node.ID, err)
	if err != nil {
		msg := fmt.Sprintf("dispatch request failed: %v", err)
		d.failDispatchExecution(ctx, dispatchExecutionID, msg)
		d.markFailed(ctx, ev.ID, msg)
		return
	}
	defer resp.Body.Close()
	respBody, _ := io.ReadAll(resp.Body)

	d.settle(ctx, ev.ID, dispatchExecutionID, parentVCID, resp.StatusCode, respBody)
}

// settle is what a node's answer to a dispatch means, whichever carrier
// brought it: >=400 fails the execution and the event; 202 leaves the
// execution running for the node to report on; any other 2xx completes it
// with the answer as its result.
func (d *TriggerDispatcher) settle(ctx context.Context, eventID, executionID, parentVCID string, status int, respBody []byte) {
	if status >= 400 {
		msg := fmt.Sprintf("agent returned %d: %s", status, truncate(respBody, 256))
		d.failDispatchExecution(ctx, executionID, msg)
		d.markFailed(ctx, eventID, msg)
		return
	}
	// Record the trigger event VC ID on the inbound event before completing
	// the execution so the control-plane receipt issuer immediately observes
	// ev.VCID when the terminal execution hook fires.
	if err := d.storage.MarkInboundEventProcessed(ctx, eventID, types.InboundEventStatusDispatched, "", parentVCID); err != nil {
		logger.Logger.Warn().
			Err(err).
			Str("event_id", eventID).
			Msg("failed to mark inbound event dispatched")
	}

	// 2xx other than 202 means the node handled the work synchronously, so
	// we can close the execution out now. 202 Accepted means the node took
	// the work and will report final status via a later async callback (the
	// reasoner-result/event ingestion path), so we leave the execution in
	// Running and let that path complete it.
	if status != http.StatusAccepted {
		d.completeDispatchExecution(ctx, executionID, respBody)
	}
}

// dispatchOverLink writes the same execution records the HTTP path writes and
// hands the same body and headers to the node's link. The node's ack settles
// it the way an HTTP answer would: accepted is 202, done is 200 with its
// result, rejected is 422 with its error. A delivery no link took before it
// expired fails the way an unreachable node does today.
func (d *TriggerDispatcher) dispatchOverLink(ctx context.Context, node *types.AgentNode, trig *types.Trigger, ev *types.InboundEvent, workflowID, executionID, requestID, parentVCID string, body []byte) {
	if err := d.createDispatchRecords(ctx, node, trig, ev, workflowID, executionID, requestID, body); err != nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("create dispatch execution record: %v", err))
		return
	}
	if err := d.storage.SetInboundEventDispatchedWorkflow(ctx, ev.ID, workflowID); err != nil {
		logger.Logger.Warn().Err(err).Str("event_id", ev.ID).Msg("failed to record dispatched workflow id on inbound event")
	}
	headers := map[string]string{
		"X-Workflow-ID":           workflowID,
		"X-Run-ID":                workflowID,
		"X-Execution-ID":          executionID,
		"X-AgentField-Request-ID": requestID,
		"X-Trigger-ID":            trig.ID,
		"X-Source-Name":           trig.SourceName,
		"X-Event-Type":            ev.EventType,
		"X-Event-ID":              ev.ID,
	}
	if parentVCID != "" {
		headers["X-Parent-VC-ID"] = parentVCID
	}
	if d.isRunWatched(ctx, workflowID) {
		headers[nodelink.RunWatchedHeader] = "1"
	}
	instance := d.link.ExecutionInstance(ctx, node.ID, executionID)
	headers["X-Agent-Instance-ID"] = instance
	eventID := ev.ID
	settleCtx := context.WithoutCancel(ctx)
	d.link.Deliver(node.ID, nodelink.Delivery{
		InstanceID:  instance,
		Kind:        nodelink.KindDispatch,
		ExecutionID: executionID,
		Dedupe:      ev.IdempotencyKey,
		Dispatch:    &nodelink.Dispatch{Reasoner: trig.TargetReasoner, Input: body, Headers: headers},
		OnSettle: func(o nodelink.Outcome) {
			switch o.Outcome {
			case nodelink.OutcomeAccepted, nodelink.OutcomeDuplicate:
				d.settle(settleCtx, eventID, executionID, parentVCID, http.StatusAccepted, nil)
			case nodelink.OutcomeDone:
				d.settle(settleCtx, eventID, executionID, parentVCID, http.StatusOK, o.Result)
			case nodelink.OutcomeExpired:
				msg := "dispatch request failed: no link from node " + node.ID + " took it before it expired"
				d.failDispatchExecution(settleCtx, executionID, msg)
				d.markFailed(settleCtx, eventID, msg)
			default:
				d.settle(settleCtx, eventID, executionID, parentVCID, http.StatusUnprocessableEntity, []byte(o.Error))
			}
		},
	})
}

func (d *TriggerDispatcher) createDispatchRecords(ctx context.Context, node *types.AgentNode, trig *types.Trigger, ev *types.InboundEvent, workflowID, executionID, requestID string, input []byte) error {
	now := time.Now().UTC()
	runID := workflowID
	workflowName := fmt.Sprintf("%s.%s", node.ID, trig.TargetReasoner)
	rootWorkflowID := workflowID

	exec := &types.Execution{
		ExecutionID:  executionID,
		RunID:        runID,
		AgentNodeID:  node.ID,
		ReasonerID:   trig.TargetReasoner,
		NodeID:       node.ID,
		Status:       types.ExecutionStatusRunning,
		InputPayload: json.RawMessage(cloneBytes(input)),
		StartedAt:    now,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
	if d.link != nil {
		id, _, err := d.link.AssignExecution(ctx, exec)
		if err != nil {
			return err
		}
		exec.InstanceID = id
	}
	if err := d.storage.CreateExecutionRecord(ctx, exec); err != nil {
		if d.link != nil {
			d.link.ReleaseAssignment(ctx, node.ID, executionID)
		}
		return err
	}
	// The node a trigger routed the run to owns it: it is the subscriber the
	// pipe sends this run's tree and harness entries to (nodelink/pipe.go).
	if owners, ok := d.storage.(runOwnerSetter); ok {
		if err := owners.SetRunOwner(ctx, runID, node.ID); err != nil {
			logger.Logger.Warn().Err(err).Str("run_id", runID).Msg("failed to record the run's owner")
		}
	}

	workflowExec := &types.WorkflowExecution{
		WorkflowID:          workflowID,
		ExecutionID:         executionID,
		AgentFieldRequestID: requestID,
		RunID:               &runID,
		AgentNodeID:         node.ID,
		RootWorkflowID:      &rootWorkflowID,
		WorkflowDepth:       0,
		ReasonerID:          trig.TargetReasoner,
		InputData:           json.RawMessage(cloneBytes(input)),
		InputSize:           len(input),
		WorkflowName:        &workflowName,
		WorkflowTags:        []string{"trigger", trig.SourceName},
		Status:              string(types.ExecutionStatusRunning),
		StartedAt:           now,
		CreatedAt:           now,
		UpdatedAt:           now,
		Notes: []types.ExecutionNote{{
			Message:   fmt.Sprintf("Dispatched %s event %s from trigger %s", trig.SourceName, ev.EventType, trig.ID),
			Tags:      []string{"trigger", trig.SourceName},
			Timestamp: now,
		}},
	}
	if err := d.storage.StoreWorkflowExecution(ctx, workflowExec); err != nil {
		// The Execution row was already inserted; without this cleanup it would
		// stay in Running forever as a zombie row. Fail it so the partial state
		// is observable and consistent with the returned error.
		d.failDispatchExecution(ctx, executionID, fmt.Sprintf("store workflow execution: %v", err))
		return err
	}

	return nil
}

func (d *TriggerDispatcher) completeDispatchExecution(ctx context.Context, executionID string, result []byte) {
	now := time.Now().UTC()
	var resultPayload json.RawMessage
	if len(result) > 0 {
		resultPayload = json.RawMessage(cloneBytes(result))
	}
	_, err := d.storage.UpdateExecutionRecord(ctx, executionID, func(current *types.Execution) (*types.Execution, error) {
		if current == nil {
			return nil, fmt.Errorf("execution %s not found", executionID)
		}
		current.Status = types.ExecutionStatusSucceeded
		current.ErrorMessage = nil
		current.ResultPayload = resultPayload
		current.CompletedAt = &now
		if current.DurationMS == nil && !current.StartedAt.IsZero() {
			duration := now.Sub(current.StartedAt).Milliseconds()
			current.DurationMS = &duration
		}
		return current, nil
	})
	if err != nil {
		logger.Logger.Warn().
			Err(err).
			Str("execution_id", executionID).
			Msg("failed to mark trigger dispatch execution succeeded")
	}
	d.updateDispatchWorkflowExecution(ctx, executionID, string(types.ExecutionStatusSucceeded), resultPayload, nil, now)
}

func (d *TriggerDispatcher) failDispatchExecution(ctx context.Context, executionID, msg string) {
	now := time.Now().UTC()
	_, err := d.storage.UpdateExecutionRecord(ctx, executionID, func(current *types.Execution) (*types.Execution, error) {
		if current == nil {
			return nil, fmt.Errorf("execution %s not found", executionID)
		}
		current.Status = types.ExecutionStatusFailed
		current.ErrorMessage = &msg
		current.CompletedAt = &now
		if current.DurationMS == nil && !current.StartedAt.IsZero() {
			duration := now.Sub(current.StartedAt).Milliseconds()
			current.DurationMS = &duration
		}
		return current, nil
	})
	if err != nil {
		logger.Logger.Warn().
			Err(err).
			Str("execution_id", executionID).
			Msg("failed to mark trigger dispatch execution failed")
	}
	d.updateDispatchWorkflowExecution(ctx, executionID, string(types.ExecutionStatusFailed), nil, &msg, now)
}

func (d *TriggerDispatcher) updateDispatchWorkflowExecution(ctx context.Context, executionID, status string, result json.RawMessage, errorMessage *string, completedAt time.Time) {
	err := d.storage.UpdateWorkflowExecution(ctx, executionID, func(current *types.WorkflowExecution) (*types.WorkflowExecution, error) {
		if current == nil {
			return nil, fmt.Errorf("workflow execution %s not found", executionID)
		}
		current.Status = status
		current.CompletedAt = &completedAt
		current.UpdatedAt = completedAt
		if len(result) > 0 {
			current.OutputData = result
			current.OutputSize = len(result)
		}
		current.ErrorMessage = errorMessage
		if current.DurationMS == nil && !current.StartedAt.IsZero() {
			duration := completedAt.Sub(current.StartedAt).Milliseconds()
			current.DurationMS = &duration
		}
		return current, nil
	})
	if err != nil {
		logger.Logger.Warn().
			Err(err).
			Str("execution_id", executionID).
			Msg("failed to update trigger dispatch workflow execution")
	}
}

func (d *TriggerDispatcher) markFailed(ctx context.Context, eventID, msg string) {
	logger.Logger.Warn().
		Str("event_id", eventID).
		Msg("trigger dispatch failed: " + msg)
	if err := d.storage.MarkInboundEventProcessed(ctx, eventID, types.InboundEventStatusFailed, msg, ""); err != nil {
		logger.Logger.Error().Err(err).Str("event_id", eventID).Msg("failed to mark inbound event failed")
	}
}

// FailHeldEvent marks a held trigger's inbound_events row as failed.
func (d *TriggerDispatcher) FailHeldEvent(ctx context.Context, eventID, msg string) {
	if strings.TrimSpace(eventID) == "" {
		return
	}
	d.markFailed(ctx, eventID, msg)
}

func (d *TriggerDispatcher) handlePendingApprovalEvent(ctx context.Context, node *types.AgentNode, trig *types.Trigger, ev *types.InboundEvent) {
	if !d.authConfig.HoldPendingApprovalEnabled() {
		d.markFailed(ctx, ev.ID, "agent_pending_approval")
		return
	}

	reasonerExists := false
	for _, r := range node.Reasoners {
		if r.ID == trig.TargetReasoner {
			reasonerExists = true
			break
		}
	}
	if !reasonerExists {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("reasoner %q not found on node %q", trig.TargetReasoner, trig.TargetNodeID))
		return
	}

	holdStore, hasHoldStore := d.storage.(storage.PendingApprovalCallStore)
	if !hasHoldStore {
		d.markFailed(ctx, ev.ID, "agent_pending_approval")
		return
	}
	maxPerAgent := d.authConfig.EffectiveMaxPendingApprovalCallsPerAgent()
	maxTotal := d.authConfig.EffectiveMaxPendingApprovalCallsTotal()
	if cnt, err := holdStore.CountActivePendingApprovalCalls(ctx, node.ID); err != nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("check pending approval queue cap: %v", err))
		return
	} else if cnt >= maxPerAgent {
		d.markFailed(ctx, ev.ID, "agent_approval_queue_full")
		return
	}
	if total, err := holdStore.CountTotalActivePendingApprovalCalls(ctx); err != nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("check global pending approval queue cap: %v", err))
		return
	} else if total >= maxTotal {
		d.markFailed(ctx, ev.ID, "agent_approval_queue_full")
		return
	}

	parentVCID := ev.VCID
	if parentVCID == "" && d.vcService != nil {
		triggerVC, err := d.vcService.GenerateTriggerEventVC(ctx, TriggerEventInput{
			TriggerID:  trig.ID,
			SourceName: trig.SourceName,
			EventType:  ev.EventType,
			EventID:    ev.ID,
			Payload:    ev.RawPayload,
			ReceivedAt: ev.ReceivedAt,
			Verification: types.VCTriggerVerification{
				Passed:    true,
				Algorithm: trig.SourceName,
				Detail:    "verified at ingest",
			},
		})
		if err != nil {
			logger.Logger.Warn().Err(err).Str("event_id", ev.ID).Str("trigger_id", trig.ID).Msg("trigger event VC mint failed while holding for approval")
		} else if triggerVC != nil {
			parentVCID = triggerVC.VCID
			ev.VCID = triggerVC.VCID
		}
	}

	var normalized any
	if len(ev.NormalizedPayload) > 0 {
		_ = json.Unmarshal(ev.NormalizedPayload, &normalized)
	}
	body, err := json.Marshal(map[string]any{
		"event": normalized,
		"_meta": map[string]any{
			"trigger_id":      trig.ID,
			"source":          trig.SourceName,
			"event_type":      ev.EventType,
			"event_id":        ev.ID,
			"idempotency_key": ev.IdempotencyKey,
			"received_at":     ev.ReceivedAt.UTC().Format(time.RFC3339),
		},
	})
	if err != nil {
		d.markFailed(ctx, ev.ID, fmt.Sprintf("marshal dispatch body: %v", err))
		return
	}

	now := time.Now().UTC()
	waitTimeout := d.authConfig.EffectivePendingApprovalWaitTimeout()
	expiresAt := now.Add(waitTimeout)
	dispatchWorkflowID := utils.GenerateWorkflowID()
	dispatchExecutionID := utils.GenerateExecutionID()
	requestID := utils.GenerateAgentFieldRequestID()
	waitingReason := types.ExecutionReasonWaitingForAgentApproval

	hold := &types.PendingApprovalCall{
		ExecutionID:    dispatchExecutionID,
		AgentNodeID:    node.ID,
		Kind:           types.PendingApprovalCallKindTrigger,
		State:          types.PendingApprovalCallStateHeld,
		TargetType:     "reasoner",
		ExecutionMode:  "async",
		InboundEventID: ev.ID,
		TriggerID:      trig.ID,
		ParentVCID:     parentVCID,
		RequestID:      requestID,
		HeldAt:         now,
		ExpiresAt:      expiresAt,
	}
	if err := d.createWaitingDispatchRecords(ctx, holdStore, node, trig, ev, dispatchWorkflowID, dispatchExecutionID, requestID, body, waitingReason, hold, maxPerAgent, maxTotal); err != nil {
		if errors.Is(err, storage.ErrPendingApprovalAgentCapExceeded) || errors.Is(err, storage.ErrPendingApprovalTotalCapExceeded) {
			d.markFailed(ctx, ev.ID, "agent_approval_queue_full")
			return
		}
		d.markFailed(ctx, ev.ID, fmt.Sprintf("create held dispatch execution record: %v", err))
		return
	}
	if err := d.storage.SetInboundEventDispatchedWorkflow(ctx, ev.ID, dispatchWorkflowID); err != nil {
		logger.Logger.Warn().Err(err).Str("event_id", ev.ID).Str("workflow_id", dispatchWorkflowID).Msg("failed to record dispatched workflow id on held inbound event")
	}
	if err := d.storage.MarkInboundEventProcessed(ctx, ev.ID, types.InboundEventStatusWaitingApproval, "", parentVCID); err != nil {
		logger.Logger.Warn().Err(err).Str("event_id", ev.ID).Msg("failed to mark inbound event waiting_approval")
	}

	pendingTags := CollectAllProposedTags(node)
	eventPayload, _ := json.Marshal(map[string]interface{}{
		"status_reason":  waitingReason,
		"wait_kind":      "agent_approval",
		"target_node_id": node.ID,
		"pending_tags":   pendingTags,
		"expires_at":     expiresAt.Format(time.RFC3339),
	})
	waitingStatus := types.ExecutionStatusWaiting
	_ = d.storage.StoreWorkflowExecutionEvent(ctx, &types.WorkflowExecutionEvent{
		ExecutionID:  dispatchExecutionID,
		WorkflowID:   dispatchWorkflowID,
		RunID:        &dispatchWorkflowID,
		EventType:    "execution.waiting",
		Status:       &waitingStatus,
		StatusReason: &waitingReason,
		Payload:      eventPayload,
		EmittedAt:    now,
	})
	busData := map[string]interface{}{
		"status_reason":  waitingReason,
		"wait_kind":      "agent_approval",
		"target_node_id": node.ID,
		"pending_tags":   pendingTags,
		"expires_at":     expiresAt.Format(time.RFC3339),
	}
	if bus := d.storage.GetExecutionEventBus(); bus != nil {
		bus.Publish(events.ExecutionEvent{
			Type:        events.ExecutionWaiting,
			ExecutionID: dispatchExecutionID,
			WorkflowID:  dispatchWorkflowID,
			AgentNodeID: node.ID,
			Status:      types.ExecutionStatusWaiting,
			Timestamp:   now,
			Data:        busData,
		})
	}
	events.PublishExecutionWaiting(dispatchExecutionID, dispatchWorkflowID, node.ID, busData)

	// TOCTOU re-check: if the agent left pending_approval while we were inserting, settle now.
	if refreshed, err := d.storage.GetAgent(ctx, node.ID); err != nil || refreshed == nil || refreshed.LifecycleStatus != types.AgentStatusPendingApproval {
		if d.onPendingApprovalSettle != nil {
			d.onPendingApprovalSettle(node.ID)
		}
	}
}

func (d *TriggerDispatcher) createWaitingDispatchRecords(
	ctx context.Context,
	holdStore storage.PendingApprovalCallStore,
	node *types.AgentNode,
	trig *types.Trigger,
	ev *types.InboundEvent,
	workflowID, executionID, requestID string,
	input []byte,
	reason string,
	hold *types.PendingApprovalCall,
	maxPerAgent, maxTotal int,
) error {
	now := time.Now().UTC()
	runID := workflowID
	workflowName := fmt.Sprintf("%s.%s", node.ID, trig.TargetReasoner)
	rootWorkflowID := workflowID

	exec := &types.Execution{
		ExecutionID:  executionID,
		RunID:        runID,
		AgentNodeID:  node.ID,
		ReasonerID:   trig.TargetReasoner,
		NodeID:       node.ID,
		Status:       types.ExecutionStatusWaiting,
		StatusReason: &reason,
		InputPayload: json.RawMessage(cloneBytes(input)),
		StartedAt:    now,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
	if err := holdStore.CreateExecutionWithPendingApprovalCall(ctx, exec, hold, maxPerAgent, maxTotal); err != nil {
		return err
	}
	if owners, ok := d.storage.(runOwnerSetter); ok {
		if err := owners.SetRunOwner(ctx, runID, node.ID); err != nil {
			logger.Logger.Warn().Err(err).Str("run_id", runID).Msg("failed to record the run's owner")
		}
	}

	workflowExec := &types.WorkflowExecution{
		WorkflowID:          workflowID,
		ExecutionID:         executionID,
		AgentFieldRequestID: requestID,
		RunID:               &runID,
		AgentNodeID:         node.ID,
		RootWorkflowID:      &rootWorkflowID,
		WorkflowDepth:       0,
		ReasonerID:          trig.TargetReasoner,
		InputData:           json.RawMessage(cloneBytes(input)),
		InputSize:           len(input),
		WorkflowName:        &workflowName,
		WorkflowTags:        []string{"trigger", trig.SourceName},
		Status:              string(types.ExecutionStatusWaiting),
		StatusReason:        &reason,
		StartedAt:           now,
		CreatedAt:           now,
		UpdatedAt:           now,
		Notes: []types.ExecutionNote{{
			Message:   fmt.Sprintf("Held %s event %s from trigger %s awaiting tag approval", trig.SourceName, ev.EventType, trig.ID),
			Tags:      []string{"trigger", trig.SourceName},
			Timestamp: now,
		}},
	}
	if err := d.storage.StoreWorkflowExecution(ctx, workflowExec); err != nil {
		d.failDispatchExecution(ctx, executionID, fmt.Sprintf("store workflow execution: %v", err))
		_ = holdStore.SettlePendingApprovalCall(ctx, executionID, types.PendingApprovalCallStateFailed, time.Now().UTC())
		return err
	}
	return nil
}

// DispatchHeldEvent dispatches a trigger event that was previously held while
// its target agent awaited tag approval.
func (d *TriggerDispatcher) DispatchHeldEvent(ctx context.Context, call *types.PendingApprovalCall, node *types.AgentNode) error {
	if call == nil || node == nil {
		return fmt.Errorf("missing hold call or node")
	}
	exec, err := d.storage.GetExecutionRecord(ctx, call.ExecutionID)
	if err != nil {
		return err
	}
	if exec == nil {
		d.FailHeldEvent(ctx, call.InboundEventID, "held execution record not found")
		return nil
	}
	if exec.Status != types.ExecutionStatusWaiting {
		if exec.Status == types.ExecutionStatusCancelled {
			d.FailHeldEvent(ctx, call.InboundEventID, "execution cancelled")
		}
		return nil
	}

	trig, err := d.storage.GetTrigger(ctx, call.TriggerID)
	if err != nil || trig == nil {
		msg := fmt.Sprintf("trigger %q not found", call.TriggerID)
		d.failDispatchExecution(ctx, call.ExecutionID, msg)
		d.FailHeldEvent(ctx, call.InboundEventID, msg)
		return nil
	}
	ev, err := d.storage.GetInboundEvent(ctx, call.InboundEventID)
	if err != nil || ev == nil {
		msg := fmt.Sprintf("inbound event %q not found", call.InboundEventID)
		d.failDispatchExecution(ctx, call.ExecutionID, msg)
		return nil
	}

	reasonerExists := false
	for _, r := range node.Reasoners {
		if r.ID == trig.TargetReasoner {
			reasonerExists = true
			break
		}
	}
	if !reasonerExists {
		msg := fmt.Sprintf("reasoner %q not found on node %q", trig.TargetReasoner, trig.TargetNodeID)
		d.failDispatchExecution(ctx, call.ExecutionID, msg)
		d.FailHeldEvent(ctx, ev.ID, msg)
		return nil
	}

	now := time.Now().UTC()
	var instanceID string
	if d.link != nil {
		id, _, assignErr := d.link.AssignExecution(ctx, exec)
		if assignErr != nil {
			msg := fmt.Sprintf("assign execution instance: %v", assignErr)
			d.failDispatchExecution(ctx, call.ExecutionID, msg)
			d.FailHeldEvent(ctx, ev.ID, msg)
			return nil
		}
		instanceID = id
	}

	// Guarded transition waiting -> running so a concurrent cancel wins cleanly.
	var transitioned bool
	updatedExec, err := d.storage.UpdateExecutionRecord(ctx, call.ExecutionID, func(current *types.Execution) (*types.Execution, error) {
		if current == nil {
			return nil, fmt.Errorf("execution %s not found", call.ExecutionID)
		}
		if current.Status != types.ExecutionStatusWaiting {
			return current, nil
		}
		current.Status = types.ExecutionStatusRunning
		current.StatusReason = nil
		if instanceID != "" {
			current.InstanceID = instanceID
		}
		current.UpdatedAt = now
		transitioned = true
		return current, nil
	})
	if err != nil {
		if d.link != nil {
			d.link.ReleaseAssignment(ctx, node.ID, call.ExecutionID)
		}
		return err
	}
	if !transitioned {
		if d.link != nil {
			d.link.ReleaseAssignment(ctx, node.ID, call.ExecutionID)
		}
		if updatedExec != nil && updatedExec.Status == types.ExecutionStatusCancelled {
			d.FailHeldEvent(ctx, ev.ID, "execution cancelled")
		}
		return nil
	}
	_ = d.storage.UpdateWorkflowExecution(ctx, call.ExecutionID, func(current *types.WorkflowExecution) (*types.WorkflowExecution, error) {
		if current == nil {
			return nil, nil
		}
		if current.Status != string(types.ExecutionStatusWaiting) {
			return current, nil
		}
		current.Status = string(types.ExecutionStatusRunning)
		current.StatusReason = nil
		if instanceID != "" {
			current.InstanceID = instanceID
		}
		current.UpdatedAt = now
		return current, nil
	})

	body := cloneBytes(exec.InputPayload)
	workflowID := exec.RunID
	executionID := exec.ExecutionID
	requestID := call.RequestID
	if requestID == "" {
		requestID = utils.GenerateAgentFieldRequestID()
	}
	parentVCID := call.ParentVCID

	linkDispatch := d.link != nil && d.link.LiveFor(node.ID, nodelink.KindDispatch)
	linkHTTP := d.link != nil && d.link.LiveFor(node.ID, nodelink.KindHTTP)
	if d.link != nil && (linkDispatch || (node.BaseURL == "" && !linkHTTP)) {
		headers := map[string]string{
			"X-Workflow-ID":           workflowID,
			"X-Run-ID":                workflowID,
			"X-Execution-ID":          executionID,
			"X-AgentField-Request-ID": requestID,
			"X-Trigger-ID":            trig.ID,
			"X-Source-Name":           trig.SourceName,
			"X-Event-Type":            ev.EventType,
			"X-Event-ID":              ev.ID,
		}
		if parentVCID != "" {
			headers["X-Parent-VC-ID"] = parentVCID
		}
		if d.isRunWatched(ctx, workflowID) {
			headers[nodelink.RunWatchedHeader] = "1"
		}
		if instanceID == "" {
			instanceID = d.link.ExecutionInstance(ctx, node.ID, executionID)
		}
		headers["X-Agent-Instance-ID"] = instanceID
		eventID := ev.ID
		settleCtx := context.WithoutCancel(ctx)
		d.link.Deliver(node.ID, nodelink.Delivery{
			InstanceID:  instanceID,
			Kind:        nodelink.KindDispatch,
			ExecutionID: executionID,
			Dedupe:      ev.IdempotencyKey,
			Dispatch:    &nodelink.Dispatch{Reasoner: trig.TargetReasoner, Input: body, Headers: headers},
			OnSettle: func(o nodelink.Outcome) {
				switch o.Outcome {
				case nodelink.OutcomeAccepted, nodelink.OutcomeDuplicate:
					d.settle(settleCtx, eventID, executionID, parentVCID, http.StatusAccepted, nil)
				case nodelink.OutcomeDone:
					d.settle(settleCtx, eventID, executionID, parentVCID, http.StatusOK, o.Result)
				case nodelink.OutcomeExpired:
					msg := "dispatch request failed: no link from node " + node.ID + " took it before it expired"
					d.failDispatchExecution(settleCtx, executionID, msg)
					d.markFailed(settleCtx, eventID, msg)
				default:
					d.settle(settleCtx, eventID, executionID, parentVCID, http.StatusUnprocessableEntity, []byte(o.Error))
				}
			},
		})
		return nil
	}

	base := node.BaseURL
	if linkHTTP {
		base = "http://" + agenturl.LinkHost(node.ID)
	}
	endpoint, err := agenturl.ForNode(node.ID, base, "reasoners", trig.TargetReasoner)
	if err != nil {
		msg := fmt.Sprintf("build request: %v", err)
		d.failDispatchExecution(ctx, executionID, msg)
		d.markFailed(ctx, ev.ID, msg)
		return nil
	}

	buildReq := func() (*http.Request, error) {
		req, reqErr := http.NewRequestWithContext(ctx, http.MethodPost, endpoint.String(), bytes.NewReader(body))
		if reqErr != nil {
			return nil, reqErr
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Workflow-ID", workflowID)
		req.Header.Set("X-Run-ID", workflowID)
		req.Header.Set("X-Execution-ID", executionID)
		if d.link != nil {
			inst := instanceID
			if inst == "" {
				inst = d.link.ExecutionInstance(ctx, node.ID, executionID)
			}
			req.Header.Set("X-Agent-Instance-ID", inst)
			if ep := d.link.InstanceEndpoint(node.ID, inst); ep != "" && !linkHTTP {
				if target, err := agenturl.ForNode(node.ID, ep, "reasoners", trig.TargetReasoner); err == nil {
					req.URL = target
				}
			}
		}
		if d.isRunWatched(ctx, workflowID) {
			req.Header.Set(nodelink.RunWatchedHeader, "1")
		}
		req.Header.Set("X-AgentField-Request-ID", requestID)
		req.Header.Set("X-Trigger-ID", trig.ID)
		req.Header.Set("X-Source-Name", trig.SourceName)
		req.Header.Set("X-Event-Type", ev.EventType)
		req.Header.Set("X-Event-ID", ev.ID)
		if parentVCID != "" {
			req.Header.Set("X-Parent-VC-ID", parentVCID)
		}
		if d.internalToken != "" {
			req.Header.Set("Authorization", "Bearer "+d.internalToken)
		}
		return req, nil
	}

	grace := d.authConfig.EffectivePostApprovalReadyGrace()
	deadline := time.Now().Add(grace)
	var resp *http.Response
	var callErr error
	for {
		req, reqErr := buildReq()
		if reqErr != nil {
			msg := fmt.Sprintf("build request: %v", reqErr)
			d.failDispatchExecution(ctx, executionID, msg)
			d.markFailed(ctx, ev.ID, msg)
			return nil
		}
		resp, callErr = d.httpClient.Do(req)
		agenturl.WarnNode(node.ID, callErr)
		if callErr == nil || !isTriggerDialRefused(callErr) || time.Now().After(deadline) {
			break
		}
		timer := time.NewTimer(500 * time.Millisecond)
		select {
		case <-ctx.Done():
			timer.Stop()
			callErr = ctx.Err()
			goto done
		case <-timer.C:
		}
	}
done:
	if callErr != nil {
		msg := fmt.Sprintf("dispatch request failed: %v", callErr)
		d.failDispatchExecution(ctx, executionID, msg)
		d.markFailed(ctx, ev.ID, msg)
		return nil
	}
	defer resp.Body.Close()
	respBody, _ := io.ReadAll(resp.Body)
	d.settle(ctx, ev.ID, executionID, parentVCID, resp.StatusCode, respBody)
	return nil
}

func isTriggerDialRefused(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) && opErr.Op == "dial" {
		return true
	}
	return strings.Contains(strings.ToLower(err.Error()), "connection refused")
}

func truncate(b []byte, n int) string {
	if len(b) <= n {
		return string(b)
	}
	return string(b[:n]) + "...[truncated]"
}

func cloneBytes(in []byte) []byte {
	if len(in) == 0 {
		return nil
	}
	out := make([]byte, len(in))
	copy(out, in)
	return out
}
