-- Migration: Execution receipt legacy duplicates
-- Description: Adds execution_vcs.legacy_duplicate. During the upgrade to one receipt per execution,
--              pre-existing duplicate receipts (all but the earliest per execution_id) are flagged
--              instead of deleted, so the partial unique index on new receipts can be built.

-- +goose Up
-- +goose StatementBegin
ALTER TABLE execution_vcs ADD COLUMN IF NOT EXISTS legacy_duplicate BOOLEAN NOT NULL DEFAULT FALSE;
-- +goose StatementEnd

-- +goose Down
-- +goose StatementBegin
ALTER TABLE execution_vcs DROP COLUMN IF EXISTS legacy_duplicate;
-- +goose StatementEnd
