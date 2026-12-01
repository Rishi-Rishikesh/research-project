-- Additive dataset-driven analysis, conversation anchoring, and feedback links.
-- Apply after 0001_conversations_and_feedback.sql. No existing rows are removed.
BEGIN;

CREATE TABLE IF NOT EXISTS analysis_records (
    analysis_id VARCHAR(64) PRIMARY KEY,
    content_id VARCHAR(256) NOT NULL REFERENCES content_records(content_id),
    dataset_id VARCHAR(128) REFERENCES datasets(dataset_id),
    question TEXT,
    explanation TEXT,
    evidence_ids JSON NOT NULL DEFAULT '[]'::json,
    evidence_snapshot JSON NOT NULL DEFAULT '[]'::json,
    ground_truth_label VARCHAR(128),
    status VARCHAR(16) NOT NULL,
    warnings JSON NOT NULL DEFAULT '[]'::json,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT ck_analysis_records_status CHECK (status IN ('succeeded', 'abstained', 'failed'))
);
CREATE INDEX IF NOT EXISTS ix_analysis_records_content_id ON analysis_records(content_id);
CREATE INDEX IF NOT EXISTS ix_analysis_records_dataset_id ON analysis_records(dataset_id);
CREATE INDEX IF NOT EXISTS ix_analysis_records_created_at ON analysis_records(created_at);

ALTER TABLE conversations ADD COLUMN IF NOT EXISTS content_id VARCHAR(256);
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS analysis_id VARCHAR(64);
ALTER TABLE user_feedback ADD COLUMN IF NOT EXISTS analysis_id VARCHAR(64);

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_conversations_content_id') THEN
        ALTER TABLE conversations ADD CONSTRAINT fk_conversations_content_id
            FOREIGN KEY (content_id) REFERENCES content_records(content_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_conversations_analysis_id') THEN
        ALTER TABLE conversations ADD CONSTRAINT fk_conversations_analysis_id
            FOREIGN KEY (analysis_id) REFERENCES analysis_records(analysis_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_user_feedback_analysis_id') THEN
        ALTER TABLE user_feedback ADD CONSTRAINT fk_user_feedback_analysis_id
            FOREIGN KEY (analysis_id) REFERENCES analysis_records(analysis_id) ON DELETE SET NULL;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS ix_conversations_content_id ON conversations(content_id);
CREATE INDEX IF NOT EXISTS ix_conversations_analysis_id ON conversations(analysis_id);
CREATE INDEX IF NOT EXISTS ix_user_feedback_analysis_id ON user_feedback(analysis_id);

COMMIT;
