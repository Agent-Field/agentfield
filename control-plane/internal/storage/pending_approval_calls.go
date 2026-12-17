package storage

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"gorm.io/gorm"
)

var (
	// ErrPendingApprovalAgentCapExceeded indicates the per-agent active hold cap was reached.
	ErrPendingApprovalAgentCapExceeded = errors.New("pending approval per-agent cap exceeded")
	// ErrPendingApprovalTotalCapExceeded indicates the global active hold cap was reached.
	ErrPendingApprovalTotalCapExceeded = errors.New("pending approval total cap exceeded")
)

const pendingApprovalPostgresLockTimeout = "5s"

var pendingApprovalAdmissionLockKey = func() int64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte("agentfield:pending-approval-admission"))
	return int64(h.Sum64())
}()

// PendingApprovalCallStore defines durable persistence for calls held while
// their target agent awaits manual tag approval. LocalStorage implements this
// for both SQLite and PostgreSQL backends.
type PendingApprovalCallStore interface {
	CountActivePendingApprovalCalls(ctx context.Context, agentNodeID string) (int, error)
	CountTotalActivePendingApprovalCalls(ctx context.Context) (int, error)
	CreatePendingApprovalCall(ctx context.Context, call *types.PendingApprovalCall) error
	CreateExecutionWithPendingApprovalCall(ctx context.Context, exec *types.Execution, call *types.PendingApprovalCall, maxPerAgent, maxTotal int) error
	GetPendingApprovalCall(ctx context.Context, executionID string) (*types.PendingApprovalCall, error)
	ListPendingApprovalCalls(ctx context.Context, agentNodeID string, states []string, limit int) ([]*types.PendingApprovalCall, error)
	ListReleasablePendingApprovalCalls(ctx context.Context, agentNodeID string, now time.Time, limit int) ([]*types.PendingApprovalCall, error)
	ListExpiredPendingApprovalCalls(ctx context.Context, now time.Time, limit int) ([]*types.PendingApprovalCall, error)
	ListDistinctPendingApprovalNodeIDs(ctx context.Context) ([]string, error)
	ClaimPendingApprovalCall(ctx context.Context, executionID, leaseOwner string, leaseUntil time.Time) (bool, error)
	ReleasePendingApprovalCallClaim(ctx context.Context, executionID, leaseOwner string) error
	SettlePendingApprovalCall(ctx context.Context, executionID, finalState string, settledAt time.Time) error
	SettleClaimedPendingApprovalCall(ctx context.Context, executionID, leaseOwner, finalState string, settledAt time.Time) (bool, error)
	CleanupSettledPendingApprovalCalls(ctx context.Context, olderThan time.Duration, limit int) (int, error)
}

var _ PendingApprovalCallStore = (*LocalStorage)(nil)

func pendingApprovalCallToModel(c *types.PendingApprovalCall) PendingApprovalCallModel {
	state := strings.TrimSpace(c.State)
	if state == "" {
		state = types.PendingApprovalCallStateHeld
	}
	kind := strings.TrimSpace(c.Kind)
	if kind == "" {
		kind = types.PendingApprovalCallKindExecute
	}
	mode := strings.TrimSpace(c.ExecutionMode)
	if mode == "" {
		mode = "async"
	}
	heldAt := c.HeldAt.UTC()
	if heldAt.IsZero() {
		heldAt = time.Now().UTC()
	}
	updatedAt := c.UpdatedAt.UTC()
	if updatedAt.IsZero() {
		updatedAt = heldAt
	}
	return PendingApprovalCallModel{
		ID:                      c.ID,
		ExecutionID:             c.ExecutionID,
		AgentNodeID:             c.AgentNodeID,
		Kind:                    kind,
		State:                   state,
		CallerDID:               c.CallerDID,
		TargetDID:               c.TargetDID,
		TargetType:              c.TargetType,
		ExecutionMode:           mode,
		RoutedVersion:           c.RoutedVersion,
		ReplaySourceRunID:       c.ReplaySourceRunID,
		ReplayBeforeExecutionID: c.ReplayBeforeExecutionID,
		ReplayMode:              c.ReplayMode,
		InboundEventID:          c.InboundEventID,
		TriggerID:               c.TriggerID,
		ParentVCID:              c.ParentVCID,
		RequestID:               c.RequestID,
		HeldAt:                  heldAt,
		ExpiresAt:               c.ExpiresAt.UTC(),
		LeaseOwner:              c.LeaseOwner,
		LeaseExpiresAt:          c.LeaseExpiresAt,
		SettledAt:               c.SettledAt,
		UpdatedAt:               updatedAt,
	}
}

func modelToPendingApprovalCall(m PendingApprovalCallModel) *types.PendingApprovalCall {
	return &types.PendingApprovalCall{
		ID:                      m.ID,
		ExecutionID:             m.ExecutionID,
		AgentNodeID:             m.AgentNodeID,
		Kind:                    m.Kind,
		State:                   m.State,
		CallerDID:               m.CallerDID,
		TargetDID:               m.TargetDID,
		TargetType:              m.TargetType,
		ExecutionMode:           m.ExecutionMode,
		RoutedVersion:           m.RoutedVersion,
		ReplaySourceRunID:       m.ReplaySourceRunID,
		ReplayBeforeExecutionID: m.ReplayBeforeExecutionID,
		ReplayMode:              m.ReplayMode,
		InboundEventID:          m.InboundEventID,
		TriggerID:               m.TriggerID,
		ParentVCID:              m.ParentVCID,
		RequestID:               m.RequestID,
		HeldAt:                  m.HeldAt.UTC(),
		ExpiresAt:               m.ExpiresAt.UTC(),
		LeaseOwner:              m.LeaseOwner,
		LeaseExpiresAt:          m.LeaseExpiresAt,
		SettledAt:               m.SettledAt,
		UpdatedAt:               m.UpdatedAt.UTC(),
	}
}

func (ls *LocalStorage) CountActivePendingApprovalCalls(ctx context.Context, agentNodeID string) (int, error) {
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return 0, err
	}
	var count int64
	err = gormDB.Model(&PendingApprovalCallModel{}).
		Where("agent_node_id = ? AND state IN ?", agentNodeID, []string{
			types.PendingApprovalCallStateHeld,
			types.PendingApprovalCallStateReleasing,
		}).
		Count(&count).Error
	if err != nil {
		return 0, fmt.Errorf("count active pending approval calls for %s: %w", agentNodeID, err)
	}
	return int(count), nil
}

func (ls *LocalStorage) CountTotalActivePendingApprovalCalls(ctx context.Context) (int, error) {
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return 0, err
	}
	var count int64
	err = gormDB.Model(&PendingApprovalCallModel{}).
		Where("state IN ?", []string{
			types.PendingApprovalCallStateHeld,
			types.PendingApprovalCallStateReleasing,
		}).
		Count(&count).Error
	if err != nil {
		return 0, fmt.Errorf("count total active pending approval calls: %w", err)
	}
	return int(count), nil
}

func (ls *LocalStorage) CreatePendingApprovalCall(ctx context.Context, call *types.PendingApprovalCall) error {
	if call == nil {
		return errors.New("pending approval call is nil")
	}
	if strings.TrimSpace(call.ExecutionID) == "" {
		return errors.New("execution_id is required")
	}
	if strings.TrimSpace(call.AgentNodeID) == "" {
		return errors.New("agent_node_id is required")
	}
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return err
	}
	model := pendingApprovalCallToModel(call)
	if err := gormDB.Create(&model).Error; err != nil {
		return fmt.Errorf("create pending approval call %s: %w", call.ExecutionID, err)
	}
	call.ID = model.ID
	call.HeldAt = model.HeldAt
	call.UpdatedAt = model.UpdatedAt
	return nil
}

// CreateExecutionWithPendingApprovalCall atomically enforces per-agent and global
// active hold caps and inserts both the execution row and the pending_approval_calls
// row within a single database transaction.
//
// On SQLite, connections use _txlock=immediate (and an in-process mutex prevents
// contention spikes); on PostgreSQL, a transaction-scoped advisory lock serializes
// concurrent admissions across replicas.
func (ls *LocalStorage) CreateExecutionWithPendingApprovalCall(
	ctx context.Context,
	exec *types.Execution,
	call *types.PendingApprovalCall,
	maxPerAgent, maxTotal int,
) error {
	if exec == nil {
		return errors.New("nil execution payload")
	}
	if call == nil {
		return errors.New("pending approval call is nil")
	}
	if strings.TrimSpace(call.ExecutionID) == "" {
		return errors.New("execution_id is required")
	}
	if strings.TrimSpace(call.AgentNodeID) == "" {
		return errors.New("agent_node_id is required")
	}

	db := ls.requireSQLDB()

	if ls.mode != "postgres" {
		ls.pendingApprovalAdmissionMu.Lock()
		defer ls.pendingApprovalAdmissionMu.Unlock()
	}

	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("begin pending approval admission tx: %w", err)
	}
	defer rollbackTx(tx, "CreateExecutionWithPendingApprovalCall")

	if ls.mode == "postgres" {
		if _, err := tx.ExecContext(ctx, "SET LOCAL lock_timeout = '"+pendingApprovalPostgresLockTimeout+"'"); err != nil {
			return fmt.Errorf("set pending approval lock timeout: %w", err)
		}
		if _, err := tx.ExecContext(ctx, "SELECT pg_advisory_xact_lock(?)", pendingApprovalAdmissionLockKey); err != nil {
			return fmt.Errorf("acquire pending approval admission lock: %w", err)
		}
	}

	if maxPerAgent > 0 {
		var agentCount int
		if err := tx.QueryRowContext(
			ctx,
			`SELECT COUNT(*) FROM pending_approval_calls WHERE agent_node_id = ? AND state IN (?, ?)`,
			call.AgentNodeID,
			types.PendingApprovalCallStateHeld,
			types.PendingApprovalCallStateReleasing,
		).Scan(&agentCount); err != nil {
			return fmt.Errorf("count active pending approval calls for %s: %w", call.AgentNodeID, err)
		}
		if agentCount >= maxPerAgent {
			return fmt.Errorf("%w (%d/%d for agent %s)", ErrPendingApprovalAgentCapExceeded, agentCount, maxPerAgent, call.AgentNodeID)
		}
	}

	if maxTotal > 0 {
		var totalCount int
		if err := tx.QueryRowContext(
			ctx,
			`SELECT COUNT(*) FROM pending_approval_calls WHERE state IN (?, ?)`,
			types.PendingApprovalCallStateHeld,
			types.PendingApprovalCallStateReleasing,
		).Scan(&totalCount); err != nil {
			return fmt.Errorf("count total active pending approval calls: %w", err)
		}
		if totalCount >= maxTotal {
			return fmt.Errorf("%w (%d/%d)", ErrPendingApprovalTotalCapExceeded, totalCount, maxTotal)
		}
	}

	now := time.Now().UTC()
	if exec.StartedAt.IsZero() {
		exec.StartedAt = now
	}
	exec.CreatedAt = now
	exec.UpdatedAt = now

	var notesJSON []byte
	if len(exec.Notes) > 0 {
		notesJSON, err = json.Marshal(exec.Notes)
		if err != nil {
			return fmt.Errorf("marshal notes: %w", err)
		}
	}

	execInsert := `
		INSERT INTO executions (
			execution_id, run_id, parent_execution_id,
			agent_node_id, instance_id, restarted_as_execution_id, reasoner_id, node_id, caller_did,
			status, status_reason, input_payload, result_payload, error_message,
			input_uri, result_uri,
			session_id, actor_id,
			started_at, completed_at, duration_ms,
			notes,
			created_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`

	if _, err := tx.ExecContext(
		ctx,
		execInsert,
		exec.ExecutionID,
		exec.RunID,
		exec.ParentExecutionID,
		exec.AgentNodeID,
		exec.InstanceID,
		exec.RestartedAsExecutionID,
		exec.ReasonerID,
		exec.NodeID,
		exec.CallerDID,
		exec.Status,
		exec.StatusReason,
		bytesOrNil(exec.InputPayload),
		bytesOrNil(exec.ResultPayload),
		exec.ErrorMessage,
		exec.InputURI,
		exec.ResultURI,
		exec.SessionID,
		exec.ActorID,
		exec.StartedAt.UTC(),
		exec.CompletedAt,
		exec.DurationMS,
		notesJSON,
		exec.CreatedAt,
		exec.UpdatedAt,
	); err != nil {
		return fmt.Errorf("create execution record %s: %w", exec.ExecutionID, err)
	}

	model := pendingApprovalCallToModel(call)
	holdInsert := `
		INSERT INTO pending_approval_calls (
			execution_id, agent_node_id, kind, state,
			caller_did, target_did, target_type, execution_mode, routed_version,
			replay_source_run_id, replay_before_execution_id, replay_mode,
			inbound_event_id, trigger_id, parent_vc_id, request_id,
			held_at, expires_at, lease_owner, lease_expires_at, settled_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`

	holdArgs := []interface{}{
		model.ExecutionID,
		model.AgentNodeID,
		model.Kind,
		model.State,
		model.CallerDID,
		model.TargetDID,
		model.TargetType,
		model.ExecutionMode,
		model.RoutedVersion,
		model.ReplaySourceRunID,
		model.ReplayBeforeExecutionID,
		model.ReplayMode,
		model.InboundEventID,
		model.TriggerID,
		model.ParentVCID,
		model.RequestID,
		model.HeldAt,
		model.ExpiresAt,
		model.LeaseOwner,
		model.LeaseExpiresAt,
		model.SettledAt,
		model.UpdatedAt,
	}

	if ls.mode == "postgres" {
		if err := tx.QueryRowContext(ctx, holdInsert+" RETURNING id", holdArgs...).Scan(&model.ID); err != nil {
			return fmt.Errorf("create pending approval call %s: %w", call.ExecutionID, err)
		}
	} else {
		res, err := tx.ExecContext(ctx, holdInsert, holdArgs...)
		if err != nil {
			return fmt.Errorf("create pending approval call %s: %w", call.ExecutionID, err)
		}
		if id, idErr := res.LastInsertId(); idErr == nil {
			model.ID = id
		}
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit pending approval admission %s: %w", call.ExecutionID, err)
	}
	call.ID = model.ID
	call.HeldAt = model.HeldAt
	call.UpdatedAt = model.UpdatedAt
	return nil
}

func (ls *LocalStorage) GetPendingApprovalCall(ctx context.Context, executionID string) (*types.PendingApprovalCall, error) {
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return nil, err
	}
	var model PendingApprovalCallModel
	err = gormDB.Where("execution_id = ?", executionID).First(&model).Error
	if errors.Is(err, gorm.ErrRecordNotFound) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("get pending approval call %s: %w", executionID, err)
	}
	return modelToPendingApprovalCall(model), nil
}

func (ls *LocalStorage) ListPendingApprovalCalls(ctx context.Context, agentNodeID string, states []string, limit int) ([]*types.PendingApprovalCall, error) {
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return nil, err
	}
	q := gormDB.Model(&PendingApprovalCallModel{})
	if strings.TrimSpace(agentNodeID) != "" {
		q = q.Where("agent_node_id = ?", agentNodeID)
	}
	if len(states) > 0 {
		q = q.Where("state IN ?", states)
	}
	q = q.Order("held_at ASC, id ASC")
	if limit > 0 {
		q = q.Limit(limit)
	}
	var rows []PendingApprovalCallModel
	if err := q.Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("list pending approval calls: %w", err)
	}
	out := make([]*types.PendingApprovalCall, 0, len(rows))
	for _, r := range rows {
		out = append(out, modelToPendingApprovalCall(r))
	}
	return out, nil
}

// ListReleasablePendingApprovalCalls returns held calls and abandoned releasing calls
// whose claim lease has expired (or is NULL), ordered FIFO by held_at, id.
func (ls *LocalStorage) ListReleasablePendingApprovalCalls(ctx context.Context, agentNodeID string, now time.Time, limit int) ([]*types.PendingApprovalCall, error) {
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return nil, err
	}
	nowUTC := now.UTC()
	q := gormDB.Model(&PendingApprovalCallModel{})
	if strings.TrimSpace(agentNodeID) != "" {
		q = q.Where("agent_node_id = ?", agentNodeID)
	}
	q = q.Where(
		"(state = ? OR (state = ? AND (lease_expires_at IS NULL OR lease_expires_at < ?)))",
		types.PendingApprovalCallStateHeld,
		types.PendingApprovalCallStateReleasing,
		nowUTC,
	).Order("held_at ASC, id ASC")
	if limit > 0 {
		q = q.Limit(limit)
	}
	var rows []PendingApprovalCallModel
	if err := q.Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("list releasable pending approval calls: %w", err)
	}
	out := make([]*types.PendingApprovalCall, 0, len(rows))
	for _, r := range rows {
		out = append(out, modelToPendingApprovalCall(r))
	}
	return out, nil
}

func (ls *LocalStorage) ListExpiredPendingApprovalCalls(ctx context.Context, now time.Time, limit int) ([]*types.PendingApprovalCall, error) {
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return nil, err
	}
	nowUTC := now.UTC()
	q := gormDB.Model(&PendingApprovalCallModel{}).
		Where(
			"(state = ? AND expires_at <= ?) OR (state = ? AND expires_at <= ? AND (lease_expires_at IS NULL OR lease_expires_at < ?))",
			types.PendingApprovalCallStateHeld, nowUTC,
			types.PendingApprovalCallStateReleasing, nowUTC, nowUTC,
		).
		Order("expires_at ASC, id ASC")
	if limit > 0 {
		q = q.Limit(limit)
	}
	var rows []PendingApprovalCallModel
	if err := q.Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("list expired pending approval calls: %w", err)
	}
	out := make([]*types.PendingApprovalCall, 0, len(rows))
	for _, r := range rows {
		out = append(out, modelToPendingApprovalCall(r))
	}
	return out, nil
}

func (ls *LocalStorage) ListDistinctPendingApprovalNodeIDs(ctx context.Context) ([]string, error) {
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return nil, err
	}
	var ids []string
	err = gormDB.Model(&PendingApprovalCallModel{}).
		Distinct("agent_node_id").
		Where("state IN ?", []string{
			types.PendingApprovalCallStateHeld,
			types.PendingApprovalCallStateReleasing,
		}).
		Order("agent_node_id ASC").
		Pluck("agent_node_id", &ids).Error
	if err != nil {
		return nil, fmt.Errorf("list distinct pending approval node ids: %w", err)
	}
	return ids, nil
}

func (ls *LocalStorage) ClaimPendingApprovalCall(ctx context.Context, executionID, leaseOwner string, leaseUntil time.Time) (bool, error) {
	if strings.TrimSpace(executionID) == "" || strings.TrimSpace(leaseOwner) == "" {
		return false, errors.New("execution_id and lease_owner are required")
	}
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return false, err
	}
	now := time.Now().UTC()
	leaseUntilUTC := leaseUntil.UTC()
	res := gormDB.Model(&PendingApprovalCallModel{}).
		Where(
			"execution_id = ? AND (state = ? OR (state = ? AND (lease_expires_at IS NULL OR lease_expires_at < ?)))",
			executionID,
			types.PendingApprovalCallStateHeld,
			types.PendingApprovalCallStateReleasing,
			now,
		).
		Updates(map[string]interface{}{
			"state":            types.PendingApprovalCallStateReleasing,
			"lease_owner":      leaseOwner,
			"lease_expires_at": leaseUntilUTC,
			"updated_at":       now,
		})
	if res.Error != nil {
		return false, fmt.Errorf("claim pending approval call %s: %w", executionID, res.Error)
	}
	return res.RowsAffected > 0, nil
}

func (ls *LocalStorage) ReleasePendingApprovalCallClaim(ctx context.Context, executionID, leaseOwner string) error {
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return err
	}
	now := time.Now().UTC()
	res := gormDB.Model(&PendingApprovalCallModel{}).
		Where("execution_id = ? AND state = ? AND lease_owner = ?", executionID, types.PendingApprovalCallStateReleasing, leaseOwner).
		Updates(map[string]interface{}{
			"state":            types.PendingApprovalCallStateHeld,
			"lease_owner":      nil,
			"lease_expires_at": nil,
			"updated_at":       now,
		})
	if res.Error != nil {
		return fmt.Errorf("release pending approval call claim %s: %w", executionID, res.Error)
	}
	return nil
}

func (ls *LocalStorage) SettlePendingApprovalCall(ctx context.Context, executionID, finalState string, settledAt time.Time) error {
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return err
	}
	settledUTC := settledAt.UTC()
	if settledUTC.IsZero() {
		settledUTC = time.Now().UTC()
	}
	res := gormDB.Model(&PendingApprovalCallModel{}).
		Where("execution_id = ? AND state IN ?", executionID, []string{
			types.PendingApprovalCallStateHeld,
			types.PendingApprovalCallStateReleasing,
		}).
		Updates(map[string]interface{}{
			"state":            finalState,
			"lease_owner":      nil,
			"lease_expires_at": nil,
			"settled_at":       settledUTC,
			"updated_at":       settledUTC,
		})
	if res.Error != nil {
		return fmt.Errorf("settle pending approval call %s: %w", executionID, res.Error)
	}
	return nil
}

// SettleClaimedPendingApprovalCall settles a row only if it is still claimed by leaseOwner,
// returning whether this caller won the update.
func (ls *LocalStorage) SettleClaimedPendingApprovalCall(ctx context.Context, executionID, leaseOwner, finalState string, settledAt time.Time) (bool, error) {
	if strings.TrimSpace(executionID) == "" || strings.TrimSpace(leaseOwner) == "" {
		return false, errors.New("execution_id and lease_owner are required")
	}
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return false, err
	}
	settledUTC := settledAt.UTC()
	if settledUTC.IsZero() {
		settledUTC = time.Now().UTC()
	}
	res := gormDB.Model(&PendingApprovalCallModel{}).
		Where("execution_id = ? AND state = ? AND lease_owner = ?", executionID, types.PendingApprovalCallStateReleasing, leaseOwner).
		Updates(map[string]interface{}{
			"state":            finalState,
			"lease_owner":      nil,
			"lease_expires_at": nil,
			"settled_at":       settledUTC,
			"updated_at":       settledUTC,
		})
	if res.Error != nil {
		return false, fmt.Errorf("settle claimed pending approval call %s: %w", executionID, res.Error)
	}
	return res.RowsAffected > 0, nil
}

func (ls *LocalStorage) CleanupSettledPendingApprovalCalls(ctx context.Context, olderThan time.Duration, limit int) (int, error) {
	if olderThan <= 0 || limit <= 0 {
		return 0, nil
	}
	gormDB, err := ls.gormWithContext(ctx)
	if err != nil {
		return 0, err
	}
	cutoff := time.Now().UTC().Add(-olderThan)
	var ids []int64
	err = gormDB.Model(&PendingApprovalCallModel{}).
		Where("state NOT IN ? AND settled_at IS NOT NULL AND settled_at < ?", []string{
			types.PendingApprovalCallStateHeld,
			types.PendingApprovalCallStateReleasing,
		}, cutoff).
		Order("settled_at ASC").
		Limit(limit).
		Pluck("id", &ids).Error
	if err != nil {
		return 0, fmt.Errorf("list settled pending approval calls for cleanup: %w", err)
	}
	if len(ids) == 0 {
		return 0, nil
	}
	res := gormDB.Where("id IN ?", ids).Delete(&PendingApprovalCallModel{})
	if res.Error != nil {
		return 0, fmt.Errorf("delete settled pending approval calls: %w", res.Error)
	}
	return int(res.RowsAffected), nil
}
