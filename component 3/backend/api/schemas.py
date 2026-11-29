"""Validated HTTP request and response contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, field_validator

from backend.schemas import (
    ChatTurn,
    ChatbotErrorResponse,
)


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class HealthResponse(APIModel):
    status: Literal["ok"] = "ok"
    service: str = "truthlens-c3-api"
    api_version: str = "1"


class AnalysisRequest(APIModel):
    content: str = Field(min_length=1, max_length=20_000)
    question: str | None = Field(default=None, min_length=1, max_length=20_000)
    dataset_id: str | None = Field(default=None, min_length=1, max_length=128)
    source_url: AnyHttpUrl | None = None
    content_id: str | None = Field(default=None, min_length=1, max_length=256)

    @field_validator("content", "question", "dataset_id", "content_id")
    @classmethod
    def reject_blank_strings(cls, value):
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value


class EvidenceSearchRequest(APIModel):
    query: str = Field(min_length=1, max_length=20_000)
    dataset_id: str | None = Field(default=None, min_length=1, max_length=128)
    top_k: int = Field(default=5, ge=1, le=100)
    modality: Literal["text", "image"] | None = None

    @field_validator("query", "dataset_id")
    @classmethod
    def reject_blank_strings(cls, value):
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value


class EvidenceSearchResponse(APIModel):
    query: str
    dataset_id: str | None
    count: int = Field(ge=0)
    score_semantics: str = "similarity and cosine_distance are vector scores, not truth probabilities"
    results: list[dict[str, Any]]


class AnalysisResponse(APIModel):
    content_id: str
    dataset_id: str | None
    submitted_source_url: str | None = None
    explanation: str
    evidence: list[dict[str, Any]]
    prediction: str | None = None
    credibility_score: float | None = None
    xai_outputs: dict[str, Any] | None = None
    grounded_generation: dict[str, Any] | None = None
    abstained: bool = False
    warnings: list[str] = Field(default_factory=list)


class CreateConversationRequest(APIModel):
    dataset_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("dataset_id")
    @classmethod
    def reject_blank_dataset(cls, value):
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value


class ChatMessageRequest(APIModel):
    message: str = Field(min_length=1, max_length=20_000)

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value):
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class ChatMessageResponse(APIModel):
    conversation_id: str
    user_turn: ChatTurn
    assistant_turn: ChatTurn
    explanation: str | None = None
    claims: list[dict[str, Any]] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    abstained: bool = False
    retrieval_query: str | None = None
    follow_up: bool = False
    generation_status: Literal["succeeded", "abstained", "failed"]
    error: ChatbotErrorResponse | None = None


class FeedbackRequest(APIModel):
    rating: int = Field(ge=1, le=5)
    comment: str | None = Field(default=None, max_length=2_000)
    content_id: str | None = Field(default=None, min_length=1, max_length=256)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=64)
    assistant_turn_id: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("comment", "content_id", "conversation_id", "assistant_turn_id")
    @classmethod
    def reject_blank_optional_values(cls, value):
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("assistant_turn_id")
    @classmethod
    def assistant_turn_requires_conversation(cls, value, info):
        if value is not None and not info.data.get("conversation_id"):
            raise ValueError("conversation_id is required with assistant_turn_id")
        return value


class FeedbackResponse(APIModel):
    feedback_id: str
    rating: int
    comment: str | None
    content_id: str | None
    conversation_id: str | None
    assistant_turn_id: str | None
    created_at: datetime


