-- +goose Up
-- +goose StatementBegin
ALTER TABLE executions ADD COLUMN IF NOT EXISTS caller_did TEXT NOT NULL DEFAULT '';
-- +goose StatementEnd

-- +goose Down
-- +goose StatementBegin
ALTER TABLE executions DROP COLUMN IF EXISTS caller_did;
-- +goose StatementEnd
