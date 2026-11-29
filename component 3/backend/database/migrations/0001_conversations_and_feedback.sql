-- TruthLens C3 API storage migration 0001.
-- Apply explicitly to the configured PostgreSQL database before using the
-- conversation and feedback endpoints. This migration is intentionally not
-- executed by application startup.
BEGIN;

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id VARCHAR(64) PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    dataset_id VARCHAR(128) REFERENCES datasets(dataset_id),
    status VARCHAR(16) NOT NULL DEFAULT 'active',
    CONSTRAINT ck_conversations_status CHECK (status IN ('active', 'closed'))
);
CREATE INDEX IF NOT EXISTS ix_conversations_dataset_id ON conversations(dataset_id);

CREATE TABLE IF NOT EXISTS chat_turns (
    turn_id VARCHAR(64) PRIMARY KEY,
    conversation_id VARCHAR(64) NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    sequence INTEGER NOT NULL,
    role VARCHAR(16) NOT NULL,
    content TEXT NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    evidence_ids JSON NOT NULL DEFAULT '[]'::json,
    evidence_snapshot JSON NOT NULL DEFAULT '[]'::json,
    generation_status VARCHAR(24) NOT NULL,
    CONSTRAINT uq_chat_turns_conversation_sequence UNIQUE (conversation_id, sequence),
    CONSTRAINT ck_chat_turns_role CHECK (role IN ('user', 'assistant')),
    CONSTRAINT ck_chat_turns_generation_status CHECK (
        generation_status IN ('not_applicable', 'pending', 'succeeded', 'abstained', 'failed')
    )
);
CREATE INDEX IF NOT EXISTS ix_chat_turns_conversation_id ON chat_turns(conversation_id);

CREATE TABLE IF NOT EXISTS user_feedback (
    feedback_id VARCHAR(36) PRIMARY KEY,
    rating INTEGER NOT NULL,
    comment TEXT,
    content_id VARCHAR(256),
    conversation_id VARCHAR(64) REFERENCES conversations(conversation_id) ON DELETE SET NULL,
    assistant_turn_id VARCHAR(64) REFERENCES chat_turns(turn_id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT ck_user_feedback_rating CHECK (rating BETWEEN 1 AND 5)
);
CREATE INDEX IF NOT EXISTS ix_user_feedback_content_id ON user_feedback(content_id);
CREATE INDEX IF NOT EXISTS ix_user_feedback_conversation_id ON user_feedback(conversation_id);
CREATE INDEX IF NOT EXISTS ix_user_feedback_assistant_turn_id ON user_feedback(assistant_turn_id);

COMMIT;
