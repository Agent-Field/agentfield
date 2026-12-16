-- +goose Up
-- +goose StatementBegin
ALTER TABLE observability_dead_letter_queue ADD COLUMN IF NOT EXISTS event_id TEXT NOT NULL DEFAULT '';
-- +goose StatementEnd

-- +goose Down
-- +goose StatementBegin
ALTER TABLE observability_dead_letter_queue DROP COLUMN IF EXISTS event_id;
-- +goose StatementEnd
