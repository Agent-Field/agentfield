package storage

import (
	"context"
	"database/sql"
	"fmt"
	"hash/fnv"
	"strings"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
)

const agentPostgresLockTimeout = "15s"

// lockAgentTransaction serializes read-modify-write mutations for a single agent ID.
// SQLite connections use _txlock=immediate (BEGIN IMMEDIATE); Postgres uses a
// transaction-scoped advisory lock with a bounded lock_timeout so it also works
// before any row exists for the agent.
func (ls *LocalStorage) lockAgentTransaction(ctx context.Context, tx *sqlTx, agentID string) error {
	if ls.mode == "postgres" {
		if _, err := tx.ExecContext(ctx, "SET LOCAL lock_timeout = '"+agentPostgresLockTimeout+"'"); err != nil {
			return fmt.Errorf("failed to set agent transaction lock timeout: %w", err)
		}
		hash := fnv.New64a()
		_, _ = hash.Write([]byte("agentfield:agent:" + agentID))
		if _, err := tx.ExecContext(ctx, "SELECT pg_advisory_xact_lock(?)", int64(hash.Sum64())); err != nil {
			return fmt.Errorf("failed to lock agent transaction: %w", err)
		}
	}
	return nil
}

func (ls *LocalStorage) queryAgentNodeTx(ctx context.Context, tx *sqlTx, id, version string) (*types.AgentNode, error) {
	var row *sql.Row
	if version != "" {
		query := `
		SELECT
			a.id, a.version, a.group_id, a.team_id, a.base_url, a.traffic_weight, a.deployment_type, a.invocation_url, a.reasoners, a.skills,
			a.communication_config, a.health_status, a.lifecycle_status, a.last_heartbeat,
			a.registered_at, a.features, a.metadata, a.proposed_tags, a.approved_tags, COALESCE(a.instance_id, ''),
			ns.node_id, ns.reason, ns.actor, ns.suspended_at
		FROM agent_nodes a
		LEFT JOIN node_suspensions ns ON ns.node_id = a.id
		WHERE a.id = ? AND a.version = ?`
		row = tx.QueryRowContext(ctx, query, id, version)
	} else {
		query := `
		SELECT
			a.id, a.version, a.group_id, a.team_id, a.base_url, a.traffic_weight, a.deployment_type, a.invocation_url, a.reasoners, a.skills,
			a.communication_config, a.health_status, a.lifecycle_status, a.last_heartbeat,
			a.registered_at, a.features, a.metadata, a.proposed_tags, a.approved_tags, COALESCE(a.instance_id, ''),
			ns.node_id, ns.reason, ns.actor, ns.suspended_at
		FROM agent_nodes a
		LEFT JOIN node_suspensions ns ON ns.node_id = a.id
		WHERE a.id = ?
		ORDER BY CASE WHEN a.version = '' THEN 0 ELSE 1 END, a.registered_at DESC, a.version DESC
		LIMIT 1`
		row = tx.QueryRowContext(ctx, query, id)
	}

	agent, err := ls.scanAgentNodeRow(row)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, nil
		}
		return nil, err
	}
	return agent, nil
}

// UpdateAgentLocked serializes a read-modify-write of a single agent row in one
// database transaction. On SQLite, connections open with _txlock=immediate so
// BeginTx acquires the write reservation before reading; on Postgres, a bounded
// transaction-scoped advisory lock on "agentfield:agent:"+id serializes writers
// across replicas even before a row exists. The callback fn must perform only
// in-memory computation and must not call storage or acquire other locks.
func (ls *LocalStorage) UpdateAgentLocked(
	ctx context.Context,
	id string,
	version string,
	fn func(existing *types.AgentNode) (*types.AgentNode, error),
) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("context cancelled during update agent locked: %w", err)
	}
	if strings.TrimSpace(id) == "" {
		return fmt.Errorf("agent id cannot be empty")
	}
	if fn == nil {
		return fmt.Errorf("agent updater cannot be nil")
	}

	operationID := "UpdateAgentLocked:" + id
	return ls.retryDatabaseOperation(ctx, operationID, func() error {
		db := ls.requireSQLDB()
		tx, err := db.BeginTx(ctx, nil)
		if err != nil {
			return fmt.Errorf("failed to begin transaction for agent update: %w", err)
		}
		defer rollbackTx(tx, operationID)

		if err := ls.lockAgentTransaction(ctx, tx, id); err != nil {
			return err
		}

		existing, err := ls.queryAgentNodeTx(ctx, tx, id, version)
		if err != nil {
			return err
		}

		updated, err := fn(existing)
		if err != nil {
			return err
		}
		if updated == nil {
			return nil
		}

		if strings.TrimSpace(updated.DeploymentType) == "" {
			updated.DeploymentType = "long_running"
		}
		if err := ls.executeRegisterAgent(ctx, tx, updated); err != nil {
			return err
		}

		if err := tx.Commit(); err != nil {
			return fmt.Errorf("failed to commit agent update transaction: %w", err)
		}
		return nil
	})
}
