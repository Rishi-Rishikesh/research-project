"""Conversation storage contract and isolated in-memory implementation."""

from __future__ import annotations

from datetime import datetime
from threading import RLock
from typing import Protocol

from backend.schemas import ChatTurn, Conversation, ConversationStatus

from .errors import ConversationClosedError, ConversationNotFoundError


class ConversationStore(Protocol):
    """Persistence operations used by the conversation service."""

    def create_conversation(self, conversation: Conversation) -> Conversation: ...

    def get_conversation(self, conversation_id: str) -> Conversation | None: ...

    def append_turn(self, turn: ChatTurn) -> ChatTurn: ...

    def get_turn(self, conversation_id: str, turn_id: str) -> ChatTurn | None: ...

    def replace_failed_turn(self, turn: ChatTurn) -> ChatTurn: ...

    def list_turns(self, conversation_id: str) -> list[ChatTurn]: ...

    def set_status(
        self, conversation_id: str, status: ConversationStatus, updated_at: datetime
    ) -> Conversation: ...


class InMemoryConversationStore:
    """Thread-safe in-memory store intended for tests and isolated sessions."""

    def __init__(self) -> None:
        self._conversations: dict[str, Conversation] = {}
        self._turns: dict[str, list[ChatTurn]] = {}
        self._lock = RLock()

    def create_conversation(self, conversation: Conversation) -> Conversation:
        with self._lock:
            if conversation.conversation_id in self._conversations:
                raise ValueError("conversation_id already exists")
            stored = conversation.model_copy(deep=True)
            self._conversations[stored.conversation_id] = stored
            self._turns[stored.conversation_id] = []
            return stored.model_copy(deep=True)

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        with self._lock:
            value = self._conversations.get(conversation_id)
            return value.model_copy(deep=True) if value is not None else None

    def append_turn(self, turn: ChatTurn) -> ChatTurn:
        with self._lock:
            conversation = self._conversations.get(turn.conversation_id)
            if conversation is None:
                raise ConversationNotFoundError(turn.conversation_id)
            if conversation.status != "active":
                raise ConversationClosedError(turn.conversation_id)
            turns = self._turns[turn.conversation_id]
            stored = turn.model_copy(update={"sequence": len(turns) + 1}, deep=True)
            turns.append(stored)
            self._conversations[turn.conversation_id] = conversation.model_copy(
                update={"updated_at": max(conversation.updated_at, turn.timestamp)},
                deep=True,
            )
            return stored.model_copy(deep=True)

    def get_turn(self, conversation_id: str, turn_id: str) -> ChatTurn | None:
        """Find a turn only inside the supplied conversation."""
        with self._lock:
            if conversation_id not in self._conversations:
                raise ConversationNotFoundError(conversation_id)
            for turn in self._turns[conversation_id]:
                if turn.turn_id == turn_id:
                    return turn.model_copy(deep=True)
            return None

    def replace_failed_turn(self, turn: ChatTurn) -> ChatTurn:
        """Replace a failed assistant attempt while preserving its sequence."""
        with self._lock:
            conversation = self._conversations.get(turn.conversation_id)
            if conversation is None:
                raise ConversationNotFoundError(turn.conversation_id)
            if conversation.status != "active":
                raise ConversationClosedError(turn.conversation_id)
            turns = self._turns[turn.conversation_id]
            for index, existing in enumerate(turns):
                if existing.turn_id == turn.turn_id:
                    if existing.role != "assistant" or existing.generation_status != "failed":
                        raise ValueError("only a failed assistant turn can be retried")
                    stored = turn.model_copy(update={"sequence": existing.sequence}, deep=True)
                    turns[index] = stored
                    self._conversations[turn.conversation_id] = conversation.model_copy(
                        update={"updated_at": max(conversation.updated_at, turn.timestamp)},
                        deep=True,
                    )
                    return stored.model_copy(deep=True)
            raise ValueError("failed assistant turn was not found")

    def list_turns(self, conversation_id: str) -> list[ChatTurn]:
        with self._lock:
            if conversation_id not in self._conversations:
                raise ConversationNotFoundError(conversation_id)
            return [turn.model_copy(deep=True) for turn in self._turns[conversation_id]]

    def set_status(
        self, conversation_id: str, status: ConversationStatus, updated_at: datetime
    ) -> Conversation:
        with self._lock:
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                raise ConversationNotFoundError(conversation_id)
            updated = conversation.model_copy(
                update={"status": status, "updated_at": max(conversation.updated_at, updated_at)},
                deep=True,
            )
            self._conversations[conversation_id] = updated
            return updated.model_copy(deep=True)
