"""Persistence and validation for user-submitted API feedback."""

from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from backend.api.schemas import FeedbackRequest
from backend.chatbot.errors import AnalysisNotFoundError, ContentNotFoundError, ConversationNotFoundError
from backend.database.models import AnalysisModel, ChatTurnModel, ContentRecord, ConversationModel, UserFeedbackModel


class UserFeedbackService:
    """Store ratings and comments against an analysis or assistant turn."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def submit(self, request: FeedbackRequest) -> UserFeedbackModel:
        analysis = None
        if request.analysis_id is not None:
            analysis = self.session.get(AnalysisModel, request.analysis_id)
            if analysis is None:
                raise AnalysisNotFoundError(request.analysis_id)
            if request.content_id is not None and request.content_id != analysis.content_id:
                raise ValueError("content_id must match the selected analysis")
            if request.content_id is None:
                request.content_id = analysis.content_id
            if request.conversation_id is not None:
                conversation = self.session.get(ConversationModel, request.conversation_id)
                if conversation is None:
                    raise ConversationNotFoundError(request.conversation_id)
                if conversation.analysis_id != analysis.analysis_id:
                    raise ValueError("conversation_id must be anchored to analysis_id")
        if request.content_id is not None and self.session.get(ContentRecord, request.content_id) is None:
            raise ContentNotFoundError(request.content_id)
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
            if conversation.content_id is not None and request.content_id is not None and conversation.content_id != request.content_id:
                raise ValueError("content_id must match the selected conversation post")
            if conversation.analysis_id is not None and request.analysis_id is not None and conversation.analysis_id != request.analysis_id:
                raise ValueError("analysis_id must match the selected conversation analysis")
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
            analysis_id=request.analysis_id,
        )
        self.session.add(record)
        self.session.flush()
        return record
