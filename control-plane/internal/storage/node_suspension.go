package storage

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

// ErrNodeNotFound is returned when an operation targets a node ID that does not exist.
var ErrNodeNotFound = errors.New("node not found")

// SuspendNode persists a suspension for nodeID across all versions.
// If the node is already suspended, reason and actor are updated while the
// original suspended_at timestamp is preserved. The returned boolean is true
// only when the node transitioned from not suspended to suspended.
func (ls *LocalStorage) SuspendNode(ctx context.Context, nodeID, reason, actor string) (*types.SuspendedNode, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, fmt.Errorf("context cancelled during suspend node: %w", err)
	}

	tx, err := ls.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, false, fmt.Errorf("failed to begin transaction for node suspension: %w", err)
	}
	defer rollbackTx(tx, "SuspendNode:"+nodeID)

	var exists int
	if err := tx.QueryRowContext(ctx, `SELECT 1 FROM agent_nodes WHERE id = ? LIMIT 1`, nodeID).Scan(&exists); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return nil, false, fmt.Errorf("agent node '%s': %w", nodeID, ErrNodeNotFound)
		}
		return nil, false, fmt.Errorf("failed to verify node '%s': %w", nodeID, err)
	}

	var already int
	alreadySuspended := false
	if err := tx.QueryRowContext(ctx, `SELECT 1 FROM node_suspensions WHERE node_id = ?`, nodeID).Scan(&already); err == nil {
		alreadySuspended = true
	} else if !errors.Is(err, sql.ErrNoRows) {
		return nil, false, fmt.Errorf("failed to check existing suspension for node '%s': %w", nodeID, err)
	}

	now := time.Now().UTC().Truncate(time.Microsecond)
	upsertQuery := `
		INSERT INTO node_suspensions (node_id, reason, actor, suspended_at, updated_at)
		VALUES (?, ?, ?, ?, ?)
		ON CONFLICT(node_id) DO UPDATE SET
			reason = excluded.reason,
			actor = excluded.actor,
			updated_at = excluded.updated_at`
	if _, err := tx.ExecContext(ctx, upsertQuery, nodeID, reason, actor, now, now); err != nil {
		return nil, false, fmt.Errorf("failed to suspend node '%s': %w", nodeID, err)
	}

	res := &types.SuspendedNode{}
	var suspendedAt sql.NullTime
	selectQuery := `SELECT node_id, reason, actor, suspended_at FROM node_suspensions WHERE node_id = ?`
	if err := tx.QueryRowContext(ctx, selectQuery, nodeID).Scan(&res.NodeID, &res.Reason, &res.Actor, &suspendedAt); err != nil {
		return nil, false, fmt.Errorf("failed to read suspended node '%s': %w", nodeID, err)
	}
	if suspendedAt.Valid {
		res.SuspendedAt = suspendedAt.Time.UTC()
	}

	if err := tx.Commit(); err != nil {
		return nil, false, fmt.Errorf("failed to commit node suspension transaction: %w", err)
	}

	return res, !alreadySuspended, nil
}

// ResumeNode removes any suspension for nodeID.
// Returns true if a suspension existed and was removed, or false if the call was a no-op.
func (ls *LocalStorage) ResumeNode(ctx context.Context, nodeID string) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, fmt.Errorf("context cancelled during resume node: %w", err)
	}

	result, err := ls.db.ExecContext(ctx, `DELETE FROM node_suspensions WHERE node_id = ?`, nodeID)
	if err != nil {
		return false, fmt.Errorf("failed to resume node '%s': %w", nodeID, err)
	}

	rowsAffected, err := result.RowsAffected()
	if err != nil {
		return false, fmt.Errorf("failed to check rows affected resuming node '%s': %w", nodeID, err)
	}

	return rowsAffected > 0, nil
}

// GetNodeSuspension returns the active suspension for nodeID, or (nil, nil) if not suspended.
func (ls *LocalStorage) GetNodeSuspension(ctx context.Context, nodeID string) (*types.SuspendedNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("context cancelled during get node suspension: %w", err)
	}

	res := &types.SuspendedNode{}
	var suspendedAt sql.NullTime
	err := ls.db.QueryRowContext(
		ctx,
		`SELECT node_id, reason, actor, suspended_at FROM node_suspensions WHERE node_id = ?`,
		nodeID,
	).Scan(&res.NodeID, &res.Reason, &res.Actor, &suspendedAt)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return nil, nil
		}
		return nil, fmt.Errorf("failed to get suspension for node '%s': %w", nodeID, err)
	}
	if suspendedAt.Valid {
		res.SuspendedAt = suspendedAt.Time.UTC()
	}
	return res, nil
}

// ListSuspendedNodes returns all currently suspended nodes ordered by suspended_at ascending.
func (ls *LocalStorage) ListSuspendedNodes(ctx context.Context) ([]*types.SuspendedNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("context cancelled during list suspended nodes: %w", err)
	}

	rows, err := ls.db.QueryContext(
		ctx,
		`SELECT node_id, reason, actor, suspended_at FROM node_suspensions ORDER BY suspended_at ASC, node_id ASC`,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to list suspended nodes: %w", err)
	}
	defer rows.Close()

	suspended := []*types.SuspendedNode{}
	for rows.Next() {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("context cancelled during list suspended nodes iteration: %w", err)
		}
		item := &types.SuspendedNode{}
		var suspendedAt sql.NullTime
		if err := rows.Scan(&item.NodeID, &item.Reason, &item.Actor, &suspendedAt); err != nil {
			return nil, fmt.Errorf("failed to scan suspended node row: %w", err)
		}
		if suspendedAt.Valid {
			item.SuspendedAt = suspendedAt.Time.UTC()
		}
		suspended = append(suspended, item)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("error iterating suspended nodes: %w", err)
	}

	return suspended, nil
}
