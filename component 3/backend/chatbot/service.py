"""Conversation lifecycle and turn-management service."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Literal

from backend.llm.grounded_generation import GroundedGenerationResult
from backend.schemas import ChatTurn, Conversation, ConversationHistory

from .errors import (
    ConversationAccessDeniedError,
    ConversationClosedError,
    ConversationNotFoundError,
)
from .store import ConversationStore


class ConversationService:
    """Manage conversation state independently from storage and RAG logic.

    The service records messages and grounded evidence references; it does not
    call retrieval or generation. A caller controls the SQLAlchemy transaction
    when using the database-backed store. Conversation IDs are lookup keys,
    not proof of ownership. An authenticated application adapter may inject
    ``access_policy`` bound to its current principal; otherwise these methods
    are suitable only behind a trusted/internal boundary.
    """

    def __init__(
        self,
        store: ConversationStore,
        *,
        access_policy: Callable[[str], bool] | None = None,
    ) -> None:
        self.store = store
        if access_policy is not None and not callable(access_policy):
            raise TypeError("access_policy must be callable or None")
        self.access_policy = access_policy

    def create_conversation(
        self, *, dataset_id: str | None = None, content_id: str | None = None, analysis_id: str | None = None
    ) -> Conversation:
        now = datetime.now(timezone.utc)
        conversation = Conversation(
            conversation_id=str(uuid.uuid4()),
            created_at=now,
            updated_at=now,
            dataset_id=dataset_id,
            content_id=content_id,
            analysis_id=analysis_id,
            status="active",
        )
        return self.store.create_conversation(conversation)

    def get_conversation(self, conversation_id: str) -> Conversation:
        self._validate_identifier(conversation_id, "conversation_id")
        self._authorize(conversation_id)
        conversation = self.store.get_conversation(conversation_id)
        if conversation is None:
            raise ConversationNotFoundError(conversation_id)
        return conversation

    def add_user_message(self, conversation_id: str, content: str) -> ChatTurn:
        self._require_active(conversation_id)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("user message content must be a non-empty string")
        return self.store.append_turn(
            ChatTurn(
                turn_id=str(uuid.uuid4()),
                conversation_id=conversation_id,
                role="user",
                content=content,
                generation_status="not_applicable",
            )
        )

    def add_assistant_response(
        self,
        conversation_id: str,
        content: str,
        *,
        evidence_ids: Sequence[str] = (),
        evidence_snapshot: Sequence[Mapping[str, Any]] = (),
        generation_status: Literal["pending", "succeeded", "abstained", "failed"] = "succeeded",
        warnings: Sequence[str] = (),
    ) -> ChatTurn:
        self._require_active(conversation_id)
        if isinstance(evidence_ids, (str, bytes)) or not isinstance(evidence_ids, Sequence):
            raise ValueError("evidence_ids must be a sequence of evidence ID strings")
        if isinstance(evidence_snapshot, (str, bytes)) or not isinstance(
            evidence_snapshot, Sequence
        ):
            raise ValueError("evidence_snapshot must be a sequence of evidence records")
        if any(not isinstance(record, Mapping) for record in evidence_snapshot):
            raise ValueError("each evidence snapshot must be a mapping")
        return self.store.append_turn(
            ChatTurn(
                turn_id=str(uuid.uuid4()),
                conversation_id=conversation_id,
                role="assistant",
                content=content,
                evidence_ids=list(evidence_ids),
                evidence_snapshot=[dict(record) for record in evidence_snapshot],
                generation_status=generation_status,
                warnings=list(warnings),
            )
        )

    def add_grounded_response(
        self,
        conversation_id: str,
        result: GroundedGenerationResult,
        *,
        evidence_records: Sequence[Mapping[str, Any]],
    ) -> ChatTurn:
        """Persist a grounded result with snapshots of exactly its cited context.

        Evidence IDs alone are references, not immutable evidence. The JSON
        snapshots preserve the retrieved text and provenance used for this
        answer. The supplied raw retrieval records are matched to the evidence
        IDs retained by the grounded-generation context builder.
        """
        if not isinstance(result, GroundedGenerationResult):
            raise TypeError("result must be a GroundedGenerationResult")
        if isinstance(evidence_records, (str, bytes)) or not isinstance(
            evidence_records, Sequence
        ):
            raise ValueError("evidence_records must be a sequence of mappings")
        records_by_id: dict[str, Mapping[str, Any]] = {}
        for record in evidence_records:
            if isinstance(record, Mapping):
                evidence_id = record.get("evidence_id")
                if isinstance(evidence_id, str) and evidence_id.strip():
                    records_by_id.setdefault(evidence_id, record)
        missing_ids = [item for item in result.evidence_ids if item not in records_by_id]
        if missing_ids:
            raise ValueError("evidence records are missing for one or more grounded evidence IDs")
        snapshots = [dict(records_by_id[item]) for item in result.evidence_ids]
        return self.add_assistant_response(
            conversation_id,
            result.explanation,
            evidence_ids=result.evidence_ids,
            evidence_snapshot=snapshots,
            generation_status="abstained" if result.abstained else "succeeded",
            warnings=result.warnings,
        )

    def replace_failed_grounded_response(
        self,
        failed_turn: ChatTurn,
        result: GroundedGenerationResult,
        *,
        evidence_records: Sequence[Mapping[str, Any]],
    ) -> ChatTurn:
        """Replace a failed attempt with its retry result at the same sequence."""
        if failed_turn.role != "assistant" or failed_turn.generation_status != "failed":
            raise ValueError("failed_turn must be a failed assistant turn")
        if not isinstance(result, GroundedGenerationResult):
            raise TypeError("result must be a GroundedGenerationResult")
        if isinstance(evidence_records, (str, bytes)) or not isinstance(
            evidence_records, Sequence
        ):
            raise ValueError("evidence_records must be a sequence of mappings")
        records_by_id: dict[str, Mapping[str, Any]] = {}
        for record in evidence_records:
            if isinstance(record, Mapping):
                evidence_id = record.get("evidence_id")
                if isinstance(evidence_id, str) and evidence_id.strip():
                    records_by_id.setdefault(evidence_id, record)
        if any(item not in records_by_id for item in result.evidence_ids):
            raise ValueError("evidence records are missing for one or more grounded evidence IDs")
        snapshots = [dict(records_by_id[item]) for item in result.evidence_ids]
        replacement = ChatTurn(
            turn_id=failed_turn.turn_id,
            conversation_id=failed_turn.conversation_id,
            sequence=failed_turn.sequence,
            role="assistant",
            content=result.explanation,
            evidence_ids=list(result.evidence_ids),
            evidence_snapshot=snapshots,
            generation_status="abstained" if result.abstained else "succeeded",
            warnings=list(result.warnings),
        )
        self._require_active(failed_turn.conversation_id)
        return self.store.replace_failed_turn(replacement)

    def get_history(self, conversation_id: str) -> ConversationHistory:
        conversation = self.get_conversation(conversation_id)
        turns = self.store.list_turns(conversation_id)
        turns.sort(key=lambda turn: (turn.sequence, turn.timestamp, turn.turn_id))
        return ConversationHistory(conversation=conversation, turns=turns)

    def get_turn(self, conversation_id: str, turn_id: str) -> ChatTurn | None:
        """Return a turn only when it belongs to the requested conversation."""
        self._validate_identifier(conversation_id, "conversation_id")
        self._validate_identifier(turn_id, "turn_id")
        # Validate the conversation first so unknown and cross-conversation turn
        # IDs have the same safe lookup behavior at the citation API boundary.
        self.get_conversation(conversation_id)
        return self.store.get_turn(conversation_id, turn_id)

    def close_conversation(self, conversation_id: str) -> Conversation:
        self._require_active(conversation_id)
        return self.store.set_status(
            conversation_id, "closed", datetime.now(timezone.utc)
        )

    def _require_active(self, conversation_id: str) -> Conversation:
        conversation = self.get_conversation(conversation_id)
        if conversation.status != "active":
            raise ConversationClosedError(conversation_id)
        return conversation

    def _authorize(self, conversation_id: str) -> None:
        if self.access_policy is not None and not self.access_policy(conversation_id):
            raise ConversationAccessDeniedError("access to this conversation is denied")

    @staticmethod
    def _validate_identifier(value: str, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
