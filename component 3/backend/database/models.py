"""Relational provenance models and optional pgvector storage."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

try:
    from pgvector.sqlalchemy import Vector
except ImportError:  # SQLite unit tests and installations without pgvector package
    Vector = None


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"
    dataset_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    name: Mapped[str] = mapped_column(String(512), nullable=False)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    content_records: Mapped[list["ContentRecord"]] = relationship(back_populates="dataset")
    conversations: Mapped[list["ConversationModel"]] = relationship(back_populates="dataset")
    analyses: Mapped[list["AnalysisModel"]] = relationship(back_populates="dataset")


class AnalysisModel(Base):
    """Persisted C3 analysis result and the evidence snapshot it used."""

    __tablename__ = "analysis_records"
    __table_args__ = (
        CheckConstraint("status IN ('succeeded', 'abstained', 'failed')", name="ck_analysis_records_status"),
    )

    analysis_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    content_id: Mapped[str] = mapped_column(ForeignKey("content_records.content_id"), nullable=False, index=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.dataset_id"), index=True)
    question: Mapped[str | None] = mapped_column(Text)
    explanation: Mapped[str | None] = mapped_column(Text)
    evidence_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    evidence_snapshot: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    ground_truth_label: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    dataset: Mapped[Dataset | None] = relationship(back_populates="analyses")
    content: Mapped["ContentRecord"] = relationship()
    conversations: Mapped[list["ConversationModel"]] = relationship(back_populates="analysis")


class ConversationModel(Base):
    """Persistent metadata for an isolated conversation."""

    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'closed')", name="ck_conversations_status"),
    )

    conversation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )
    dataset_id: Mapped[str | None] = mapped_column(
        ForeignKey("datasets.dataset_id"), index=True
    )
    content_id: Mapped[str | None] = mapped_column(ForeignKey("content_records.content_id"), index=True)
    analysis_id: Mapped[str | None] = mapped_column(ForeignKey("analysis_records.analysis_id"), index=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")

    dataset: Mapped[Dataset | None] = relationship(back_populates="conversations")
    analysis: Mapped[AnalysisModel | None] = relationship(back_populates="conversations")
    turns: Mapped[list["ChatTurnModel"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", passive_deletes=True
    )


class ChatTurnModel(Base):
    """Persistent conversation message and answer-evidence association."""

    __tablename__ = "chat_turns"
    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence", name="uq_chat_turns_conversation_sequence"),
        CheckConstraint("role IN ('user', 'assistant')", name="ck_chat_turns_role"),
        CheckConstraint(
            "generation_status IN ('not_applicable', 'pending', 'succeeded', 'abstained', 'failed')",
            name="ck_chat_turns_generation_status",
        ),
    )

    turn_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.conversation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    evidence_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    evidence_snapshot: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    generation_status: Mapped[str] = mapped_column(String(24), nullable=False)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)

    conversation: Mapped[ConversationModel] = relationship(back_populates="turns")


class UserFeedbackModel(Base):
    """User rating and optional context references for API feedback."""

    __tablename__ = "user_feedback"
    __table_args__ = (
        CheckConstraint("rating BETWEEN 1 AND 5", name="ck_user_feedback_rating"),
    )

    feedback_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    rating: Mapped[int] = mapped_column(Integer, nullable=False)
    comment: Mapped[str | None] = mapped_column(Text)
    content_id: Mapped[str | None] = mapped_column(String(256), index=True)
    conversation_id: Mapped[str | None] = mapped_column(
        ForeignKey("conversations.conversation_id", ondelete="SET NULL"), index=True
    )
    assistant_turn_id: Mapped[str | None] = mapped_column(
        ForeignKey("chat_turns.turn_id", ondelete="SET NULL"), index=True
    )
    analysis_id: Mapped[str | None] = mapped_column(ForeignKey("analysis_records.analysis_id", ondelete="SET NULL"), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ContentRecord(Base):
    __tablename__ = "content_records"
    content_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.dataset_id"), index=True)
    input_source: Mapped[str] = mapped_column(String(32), nullable=False)
    modality: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    content: Mapped[str | None] = mapped_column(Text)
    media_path: Mapped[str | None] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(Text)
    ground_truth: Mapped[str | None] = mapped_column(String(128))
    prediction: Mapped[str | None] = mapped_column(String(128))
    credibility_score: Mapped[float | None] = mapped_column(Float)
    xai_outputs: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    dataset: Mapped[Dataset | None] = relationship(back_populates="content_records")
    evidence_records: Mapped[list["EvidenceRecordModel"]] = relationship(back_populates="content")


class EvidenceRecordModel(Base):
    __tablename__ = "evidence_records"
    evidence_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    content_id: Mapped[str] = mapped_column(ForeignKey("content_records.content_id"), nullable=False, index=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.dataset_id"), index=True)
    modality: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    evidence_type: Mapped[str] = mapped_column(String(32), nullable=False)
    extracted_content: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str | None] = mapped_column(Text)
    media_path: Mapped[str | None] = mapped_column(Text)
    media_id: Mapped[str | None] = mapped_column(String(256))
    frame_id: Mapped[str | None] = mapped_column(String(256))
    timestamp: Mapped[float | None] = mapped_column(Float)
    ocr_text: Mapped[str | None] = mapped_column(Text)
    transcript: Mapped[str | None] = mapped_column(Text)
    visual_description: Mapped[str | None] = mapped_column(Text)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict, nullable=False)
    processing_model: Mapped[str | None] = mapped_column(String(512))
    processing_status: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    content: Mapped[ContentRecord] = relationship(back_populates="evidence_records")
    embedding: Mapped["EmbeddingRecord | None"] = relationship(back_populates="evidence", uselist=False)


class EmbeddingRecord(Base):
    __tablename__ = "embeddings"
    embedding_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    evidence_id: Mapped[str] = mapped_column(ForeignKey("evidence_records.evidence_id"), unique=True, nullable=False)
    model_name: Mapped[str] = mapped_column(String(512), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    values: Mapped[list[float]] = mapped_column(JSON if Vector is None else Vector(768), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    evidence: Mapped[EvidenceRecordModel] = relationship(back_populates="embedding")
