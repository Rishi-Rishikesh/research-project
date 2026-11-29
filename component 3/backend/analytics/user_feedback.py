"""Persistence and validation for user-submitted API feedback."""

from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from backend.api.schemas import FeedbackRequest
from backend.chatbot.errors import ConversationNotFoundError
from backend.database.models import ChatTurnModel, ConversationModel, UserFeedbackModel


class UserFeedbackService:
    """Store ratings and comments against an analysis or assistant turn."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def submit(self, request: FeedbackRequest) -> UserFeedbackModel:
        if request.assistant_turn_id is not None:
            conversation = self.session.get(ConversationModel, request.conversation_id)
            if conversation is None:
                raise ConversationNotFoundError(request.conversation_id)
            turn = self.session.get(ChatTurnModel, request.assistant_turn_id)
            if (
                turn is None
                or turn.conversation_id != request.conversation_id
                or turn.role != "assistant"
            ):
                raise ValueError("assistant_turn_id must identify an assistant turn in conversation_id")
        elif request.conversation_id is not None:
            if self.session.get(ConversationModel, request.conversation_id) is None:
                raise ConversationNotFoundError(request.conversation_id)

        record = UserFeedbackModel(
            feedback_id=str(uuid.uuid4()),
            rating=request.rating,
            comment=request.comment,
            content_id=request.content_id,
            conversation_id=request.conversation_id,
            assistant_turn_id=request.assistant_turn_id,
        )
        self.session.add(record)
        self.session.flush()
        return record
