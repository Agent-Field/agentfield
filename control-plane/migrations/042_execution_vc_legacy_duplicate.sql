-- +goose Up
-- +goose StatementBegin
ALTER TABLE execution_vcs ADD COLUMN IF NOT EXISTS legacy_duplicate BOOLEAN NOT NULL DEFAULT FALSE;
-- +goose StatementEnd

-- +goose Down
-- +goose StatementBegin
ALTER TABLE execution_vcs DROP COLUMN IF EXISTS legacy_duplicate;
-- +goose StatementEnd
