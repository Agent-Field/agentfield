-- Migration: Pending approval call holds
-- Description: Durable queue of calls held while their target agent awaits manual tag approval.
--              Supports FIFO release on approval, multi-replica claim leases, expiry sweeps,
--              and control-plane restart recovery across SQLite and PostgreSQL.

-- +goose Up
-- +goose StatementBegin
CREATE TABLE IF NOT EXISTS pending_approval_calls (
    id                         BIGSERIAL PRIMARY KEY,
    execution_id               TEXT NOT NULL UNIQUE,
    agent_node_id              TEXT NOT NULL,
    kind                       TEXT NOT NULL DEFAULT 'execute',
    state                      TEXT NOT NULL DEFAULT 'held',
    caller_did                 TEXT NOT NULL DEFAULT '',
    target_did                 TEXT NOT NULL DEFAULT '',
    target_type                TEXT NOT NULL DEFAULT '',
    execution_mode             TEXT NOT NULL DEFAULT 'async',
    routed_version             TEXT NOT NULL DEFAULT '',
    replay_source_run_id       TEXT NOT NULL DEFAULT '',
    replay_before_execution_id TEXT NOT NULL DEFAULT '',
    replay_mode                TEXT NOT NULL DEFAULT '',
    inbound_event_id           TEXT NOT NULL DEFAULT '',
    trigger_id                 TEXT NOT NULL DEFAULT '',
    parent_vc_id               TEXT NOT NULL DEFAULT '',
    request_id                 TEXT NOT NULL DEFAULT '',
    held_at                    TIMESTAMP WITH TIME ZONE NOT NULL,
    expires_at                 TIMESTAMP WITH TIME ZONE NOT NULL,
    lease_owner                TEXT,
    lease_expires_at           TIMESTAMP WITH TIME ZONE,
    settled_at                 TIMESTAMP WITH TIME ZONE,
    updated_at                 TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pending_approval_node_state ON pending_approval_calls(agent_node_id, state);
CREATE INDEX IF NOT EXISTS idx_pending_approval_state_exp ON pending_approval_calls(state, expires_at);
-- +goose StatementEnd

-- +goose Down
-- +goose StatementBegin
DROP INDEX IF EXISTS idx_pending_approval_state_exp;
DROP INDEX IF EXISTS idx_pending_approval_node_state;
DROP TABLE IF EXISTS pending_approval_calls;
-- +goose StatementEnd
