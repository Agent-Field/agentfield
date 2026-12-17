-- Migration: Execution caller DID
-- Description: Records the verified caller DID on each execution (executions.caller_did).
--              Written by the control plane when a call is accepted; empty when DID auth is off.

-- +goose Up
-- +goose StatementBegin
ALTER TABLE executions ADD COLUMN IF NOT EXISTS caller_did TEXT NOT NULL DEFAULT '';
-- +goose StatementEnd

-- +goose Down
-- +goose StatementBegin
ALTER TABLE executions DROP COLUMN IF EXISTS caller_did;
-- +goose StatementEnd
