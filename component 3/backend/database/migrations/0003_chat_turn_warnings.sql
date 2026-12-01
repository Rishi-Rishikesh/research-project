-- Persist grounded-generation abstention and validation details with turns.
-- Apply after 0001_conversations_and_feedback.sql and 0002_dataset_analysis_links.sql.
BEGIN;

ALTER TABLE chat_turns
    ADD COLUMN IF NOT EXISTS warnings JSON NOT NULL DEFAULT '[]'::json;

COMMIT;
