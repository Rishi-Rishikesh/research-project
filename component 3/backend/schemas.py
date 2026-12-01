import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Modality = Literal["text", "image", "video", "audio", "meme"]
InputSource = Literal["dataset", "url", "c1_c2", "user_submission"]
ConversationStatus = Literal["active", "closed"]
ChatRole = Literal["user", "assistant"]
GenerationStatus = Literal[
    "not_applicable", "pending", "succeeded", "abstained", "failed"
]
CitationReferenceStatus = Literal["resolved", "missing_snapshot", "invalid_reference"]
CitationResolutionStatus = Literal["resolved", "partial", "invalid_turn", "not_citable"]
ChatbotErrorCode = Literal[
    "provider_configuration",
    "provider_unavailable",
    "request_timeout",
    "model_loading_failure",
    "generation_failure",
    "invalid_provider_response",
    "request_failed",
]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Conversation(BaseModel):
    """Metadata for one isolated chat conversation."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)
    dataset_id: str | None = Field(default=None, min_length=1)
    content_id: str | None = Field(default=None, min_length=1)
    analysis_id: str | None = Field(default=None, min_length=1)
    status: ConversationStatus = "active"

    @field_validator("conversation_id", "dataset_id", "content_id", "analysis_id")
    @classmethod
    def conversation_strings_must_not_be_blank(cls, value):
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value


class ChatTurn(BaseModel):
    """One user or assistant message and its generation/evidence bookkeeping."""

    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    sequence: int = Field(default=1, ge=1)
    role: ChatRole
    content: str
    timestamp: datetime = Field(default_factory=_utc_now)
    evidence_ids: list[str] = Field(default_factory=list)
    evidence_snapshot: list[dict[str, Any]] = Field(default_factory=list)
    generation_status: GenerationStatus
    warnings: list[str] = Field(default_factory=list)

    @field_validator("turn_id", "conversation_id")
    @classmethod
    def turn_identifiers_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("content")
    @classmethod
    def message_content_must_be_valid(cls, value):
        if not isinstance(value, str):
            raise ValueError("content must be a string")
        return value

    @field_validator("evidence_ids")
    @classmethod
    def validate_evidence_ids(cls, values):
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("evidence IDs must be non-empty strings")
        return list(values)

    @field_validator("evidence_snapshot")
    @classmethod
    def validate_and_copy_evidence_snapshot(cls, values):
        if any(not isinstance(value, dict) for value in values):
            raise ValueError("each evidence snapshot must be an object")
        try:
            # Ensure detached, JSON-safe data before it reaches JSON storage.
            return json.loads(json.dumps(values, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("evidence snapshots must contain JSON-safe values") from exc

    @model_validator(mode="after")
    def validate_role_specific_fields(self):
        if self.role == "user":
            if self.evidence_ids or self.evidence_snapshot:
                raise ValueError("user turns cannot carry retrieved evidence")
            if self.generation_status != "not_applicable":
                raise ValueError("user turns must use generation_status='not_applicable'")
            if not self.content.strip():
                raise ValueError("user message content must not be blank")
        else:
            if self.generation_status == "not_applicable":
                raise ValueError("assistant turns require a generation status")
            if not self.content.strip() and self.generation_status not in {"pending", "failed"}:
                raise ValueError("successful assistant message content must not be blank")
            if any(item.get("evidence_id") not in self.evidence_ids for item in self.evidence_snapshot):
                raise ValueError("evidence snapshots must refer to an associated evidence ID")
        return self


class ConversationHistory(BaseModel):
    """A conversation and its turns in stable chronological order."""

    model_config = ConfigDict(extra="forbid")

    conversation: Conversation
    turns: list[ChatTurn] = Field(default_factory=list)


class ResolvedCitation(BaseModel):
    """A citation resolved only from the immutable snapshot on an assistant turn."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    source_identifier: str | None = None
    source_name: str | None = None
    source_url: str | None = None
    evidence_excerpt: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    extraction_method: str | None = None
    processing_model: str | None = None
    dataset_id: str | None = None
    citation_status: CitationReferenceStatus


class CitationResolution(BaseModel):
    """Structured citation lookup result scoped to one conversation turn."""

    model_config = ConfigDict(extra="forbid")

    assistant_turn_id: str
    conversation_id: str
    generation_status: GenerationStatus | None = None
    resolution_status: CitationResolutionStatus
    citations: list[ResolvedCitation] = Field(default_factory=list)


class ChatbotErrorResponse(BaseModel):
    """Safe public error data; intentionally excludes exception details."""

    model_config = ConfigDict(extra="forbid")

    code: ChatbotErrorCode
    message: str
    retryable: bool


class C3Input(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    content_id: str = Field(min_length=1)
    dataset_id: str | None = Field(default=None, min_length=1)
    input_source: InputSource
    modality: Modality = "text"
    content: str | None = None
    media_path: str | None = Field(default=None, min_length=1)
    source_url: str | None = Field(default=None, min_length=1)
    prediction: str | None = None
    ground_truth: str | None = None
    credibility_score: float | None = Field(default=None, ge=0, le=1)
    xai_outputs: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content_id", "dataset_id", "media_path", "source_url")
    @classmethod
    def nonblank_optional_strings(cls, value):
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @model_validator(mode="after")
    def require_content_or_media(self):
        if not (self.content and self.content.strip()) and not self.media_path:
            raise ValueError("content or media_path is required")
        return self


class EvidenceRecord(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    evidence_id: str = Field(min_length=1)
    content_id: str = Field(min_length=1)
    dataset_id: str | None = Field(default=None, min_length=1)
    modality: Modality
    evidence_type: Literal["text", "ocr", "transcript", "visual_description"]
    extracted_content: str = Field(min_length=1)
    source_url: str | None = Field(default=None, min_length=1)
    media_path: str | None = Field(default=None, min_length=1)
    media_id: str | None = None
    frame_id: str | None = None
    timestamp: float | None = Field(default=None, ge=0)
    ocr_text: str | None = None
    transcript: str | None = None
    visual_description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    processing_model: str | None = None
    processing_status: Literal["pending", "succeeded", "failed"] = "succeeded"
    embedding_id: str | None = None

    @field_validator("evidence_id", "content_id", "dataset_id", "source_url", "media_path")
    @classmethod
    def nonblank_optional_strings(cls, value):
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @model_validator(mode="after")
    def video_frame_has_timestamp(self):
        if self.modality == "video" and (self.frame_id is None or self.timestamp is None):
            raise ValueError("video evidence requires frame_id and timestamp")
        return self
