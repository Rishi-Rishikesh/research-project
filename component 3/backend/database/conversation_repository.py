"""SQLAlchemy-backed storage for conversations and chat turns."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.chatbot.errors import ConversationClosedError, ConversationNotFoundError
from backend.database.models import ChatTurnModel, ConversationModel
from backend.schemas import ChatTurn, Conversation, ConversationStatus


class SQLAlchemyConversationStore:
    """Persist conversation records using a caller-managed SQLAlchemy session.

    Methods flush but do not commit. The application owns transaction
    boundaries, consistent with the existing database session utilities.
    """

    def __init__(self, session: Session) -> None:
        self.session = session

    def create_conversation(self, conversation: Conversation) -> Conversation:
        row = ConversationModel(
            conversation_id=conversation.conversation_id,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            dataset_id=conversation.dataset_id,
            content_id=conversation.content_id,
            analysis_id=conversation.analysis_id,
            status=conversation.status,
        )
        self.session.add(row)
        self.session.flush()
        return self._conversation_schema(row)

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        row = self.session.get(ConversationModel, conversation_id)
        return self._conversation_schema(row) if row is not None else None

    def append_turn(self, turn: ChatTurn) -> ChatTurn:
        conversation = self.session.scalar(
            select(ConversationModel)
            .where(ConversationModel.conversation_id == turn.conversation_id)
            .with_for_update()
        )
        if conversation is None:
            raise ConversationNotFoundError(turn.conversation_id)
        if conversation.status != "active":
            raise ConversationClosedError(turn.conversation_id)

        last_sequence = self.session.scalar(
            select(func.max(ChatTurnModel.sequence)).where(
                ChatTurnModel.conversation_id == turn.conversation_id
            )
        )
        sequence = (last_sequence or 0) + 1
        row = ChatTurnModel(
            turn_id=turn.turn_id,
            conversation_id=turn.conversation_id,
            sequence=sequence,
            role=turn.role,
            content=turn.content,
            timestamp=turn.timestamp,
            evidence_ids=list(turn.evidence_ids),
            evidence_snapshot=[dict(item) for item in turn.evidence_snapshot],
            generation_status=turn.generation_status,
            warnings=list(turn.warnings),
        )
        conversation.updated_at = datetime.now(timezone.utc)
        self.session.add(row)
        self.session.flush()
        return self._turn_schema(row)

    def get_turn(self, conversation_id: str, turn_id: str) -> ChatTurn | None:
        """Find a turn only inside the supplied conversation."""
        row = self.session.scalar(
            select(ChatTurnModel).where(
                ChatTurnModel.conversation_id == conversation_id,
                ChatTurnModel.turn_id == turn_id,
            )
        )
        return self._turn_schema(row) if row is not None else None

    def replace_failed_turn(self, turn: ChatTurn) -> ChatTurn:
        """Update a failed assistant attempt without adding a duplicate turn."""
        row = self.session.scalar(
            select(ChatTurnModel)
            .where(
                ChatTurnModel.turn_id == turn.turn_id,
                ChatTurnModel.conversation_id == turn.conversation_id,
            )
            .with_for_update()
        )
        if row is None:
            raise ValueError("failed assistant turn was not found")
        if row.role != "assistant" or row.generation_status != "failed":
            raise ValueError("only a failed assistant turn can be retried")
        conversation = self.session.scalar(
            select(ConversationModel)
            .where(ConversationModel.conversation_id == turn.conversation_id)
            .with_for_update()
        )
        if conversation is None:
            raise ConversationNotFoundError(turn.conversation_id)
        if conversation.status != "active":
            raise ConversationClosedError(turn.conversation_id)
        row.content = turn.content
        row.timestamp = turn.timestamp
        row.evidence_ids = list(turn.evidence_ids)
        row.evidence_snapshot = [dict(item) for item in turn.evidence_snapshot]
        row.generation_status = turn.generation_status
        row.warnings = list(turn.warnings)
        conversation.updated_at = datetime.now(timezone.utc)
        self.session.flush()
        return self._turn_schema(row)

    def list_turns(self, conversation_id: str) -> list[ChatTurn]:
        exists = self.session.get(ConversationModel, conversation_id)
        if exists is None:
            raise ConversationNotFoundError(conversation_id)
        rows = self.session.scalars(
            select(ChatTurnModel)
            .where(ChatTurnModel.conversation_id == conversation_id)
            .order_by(ChatTurnModel.sequence, ChatTurnModel.timestamp, ChatTurnModel.turn_id)
        ).all()
        return [self._turn_schema(row) for row in rows]

    def set_status(
        self, conversation_id: str, status: ConversationStatus, updated_at: datetime
    ) -> Conversation:
        row = self.session.scalar(
            select(ConversationModel)
            .where(ConversationModel.conversation_id == conversation_id)
            .with_for_update()
        )
        if row is None:
            raise ConversationNotFoundError(conversation_id)
        row.status = status
        row.updated_at = updated_at
        self.session.flush()
        return self._conversation_schema(row)

    @staticmethod
    def _conversation_schema(row: ConversationModel) -> Conversation:
        return Conversation(
            conversation_id=row.conversation_id,
            created_at=row.created_at,
            updated_at=row.updated_at,
            dataset_id=row.dataset_id,
            content_id=row.content_id,
            analysis_id=row.analysis_id,
            status=row.status,
        )

    @staticmethod
    def _turn_schema(row: ChatTurnModel) -> ChatTurn:
        return ChatTurn(
            turn_id=row.turn_id,
            conversation_id=row.conversation_id,
            sequence=row.sequence,
            role=row.role,
            content=row.content,
            timestamp=row.timestamp,
            evidence_ids=list(row.evidence_ids or []),
            evidence_snapshot=[dict(item) for item in (row.evidence_snapshot or [])],
            generation_status=row.generation_status,
            warnings=list(row.warnings or []),
        )
