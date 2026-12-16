package storage

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"gorm.io/gorm"
)

// PendingApprovalCallStore defines durable persistence for calls held while
// their target agent awaits manual tag approval. LocalStorage implements this
// for both SQLite and PostgreSQL backends.
type PendingApprovalCallStore interface {
	CountActivePendingApprovalCalls(ctx context.Context, agentNodeID string) (int, error)
	CountTotalActivePendingApprovalCalls(ctx context.Context) (int, error)
	CreatePendingApprovalCall(ctx context.Context, call *types.PendingApprovalCall) error
	GetPendingApprovalCall(ctx context.Context, executionID string) (*types.PendingApprovalCall, error)
	ListPendingApprovalCalls(ctx context.Context, agentNodeID string, states []string, limit int) ([]*types.PendingApprovalCall, error)
	ListExpiredPendingApprovalCalls(ctx context.Context, now time.Time, limit int) ([]*types.PendingApprovalCall, error)
	ListDistinctPendingApprovalNodeIDs(ctx context.Context) ([]string, error)
	ClaimPendingApprovalCall(ctx context.Context, executionID, leaseOwner string, leaseUntil time.Time) (bool, error)
	ReleasePendingApprovalCallClaim(ctx context.Context, executionID, leaseOwner string) error
	SettlePendingApprovalCall(ctx context.Context, executionID, finalState string, settledAt time.Time) error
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
