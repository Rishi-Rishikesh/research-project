from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from backend.chatbot.errors import ConversationClosedError, ConversationNotFoundError
from backend.chatbot.service import ConversationService
from backend.chatbot.store import InMemoryConversationStore
from backend.llm.grounded_generation import GroundedGenerationResult
from backend.schemas import ChatTurn


@pytest.fixture
def service():
    return ConversationService(InMemoryConversationStore())


def test_create_conversation_sets_identity_scope_and_timestamps(service):
    conversation = service.create_conversation(dataset_id="dataset-1")

    assert conversation.conversation_id
    assert conversation.dataset_id == "dataset-1"
    assert conversation.status == "active"
    assert conversation.created_at.tzinfo is not None
    assert conversation.updated_at >= conversation.created_at


def test_user_and_assistant_turns_are_returned_in_sequence(service):
    conversation = service.create_conversation()

    user_turn = service.add_user_message(conversation.conversation_id, "What happened?")
    assistant_turn = service.add_assistant_response(
        conversation.conversation_id,
        "The supplied text reports an event.",
        evidence_ids=["evidence-1"],
    )
    history = service.get_history(conversation.conversation_id)

    assert [turn.role for turn in history.turns] == ["user", "assistant"]
    assert [turn.sequence for turn in history.turns] == [1, 2]
    assert user_turn.generation_status == "not_applicable"
    assert assistant_turn.generation_status == "succeeded"
    assert history.turns[1].evidence_ids == ["evidence-1"]


def test_conversations_and_their_turns_remain_isolated(service):
    first = service.create_conversation()
    second = service.create_conversation()
    service.add_user_message(first.conversation_id, "First conversation")
    service.add_user_message(second.conversation_id, "Second conversation")

    assert [turn.content for turn in service.get_history(first.conversation_id).turns] == [
        "First conversation"
    ]
    assert [turn.content for turn in service.get_history(second.conversation_id).turns] == [
        "Second conversation"
    ]


def test_grounded_result_ids_and_evidence_snapshot_are_attached_to_its_answer(service):
    conversation = service.create_conversation()
    result = GroundedGenerationResult(
        explanation="The supplied evidence states: The bridge reopened. [e-2; supplied text].",
        evidence_ids=["e-2"],
        warnings=[],
        abstained=False,
    )
    evidence = [{
        "evidence_id": "e-2",
        "content_id": "c-1",
        "extracted_content": "The bridge reopened.",
        "source_url": "https://example.test/bridge",
        "metadata": {"publisher": "Example"},
    }]

    turn = service.add_grounded_response(
        conversation.conversation_id, result, evidence_records=evidence
    )
    evidence[0]["metadata"]["publisher"] = "mutated after storage"
    history_turn = service.get_history(conversation.conversation_id).turns[0]

    assert turn.role == "assistant"
    assert turn.evidence_ids == ["e-2"]
    assert turn.evidence_snapshot[0]["source_url"] == "https://example.test/bridge"
    assert history_turn.evidence_snapshot[0]["metadata"] == {"publisher": "Example"}


def test_grounded_response_requires_a_snapshot_for_each_included_evidence_id(service):
    conversation = service.create_conversation()
    result = GroundedGenerationResult(
        explanation="A supported answer.", evidence_ids=["missing"], warnings=[]
    )

    with pytest.raises(ValueError, match="missing for one or more"):
        service.add_grounded_response(
            conversation.conversation_id, result, evidence_records=[]
        )


def test_grounded_abstention_is_recorded_as_abstained_not_successful_answer(service):
    conversation = service.create_conversation()
    result = GroundedGenerationResult(
        explanation="I can't verify an answer from the supplied evidence.",
        evidence_ids=[],
        warnings=["No evidence was available."],
        abstained=True,
    )

    turn = service.add_grounded_response(
        conversation.conversation_id, result, evidence_records=[]
    )

    assert turn.generation_status == "abstained"
    assert turn.evidence_ids == []


def test_nonexistent_conversation_is_reported(service):
    with pytest.raises(ConversationNotFoundError):
        service.get_history("does-not-exist")
    with pytest.raises(ConversationNotFoundError):
        service.add_user_message("does-not-exist", "Hello")


def test_invalid_turn_data_is_rejected():
    now = datetime.now(timezone.utc)
    base = {
        "turn_id": "turn-1",
        "conversation_id": "conversation-1",
        "timestamp": now,
    }

    with pytest.raises(ValidationError, match="user message content"):
        ChatTurn(
            **base,
            role="user",
            content=" ",
            generation_status="not_applicable",
        )
    with pytest.raises(ValidationError, match="cannot carry retrieved evidence"):
        ChatTurn(
            **base,
            role="user",
            content="Hello",
            evidence_ids=["e-1"],
            generation_status="not_applicable",
        )
    with pytest.raises(ValidationError, match="refer to an associated evidence ID"):
        ChatTurn(
            **base,
            role="assistant",
            content="Answer",
            evidence_ids=["e-1"],
            evidence_snapshot=[{"evidence_id": "e-2"}],
            generation_status="succeeded",
        )


def test_invalid_message_content_and_evidence_ids_are_rejected(service):
    conversation = service.create_conversation()
    with pytest.raises(ValueError, match="non-empty string"):
        service.add_user_message(conversation.conversation_id, "  ")
    with pytest.raises(ValidationError, match="evidence IDs"):
        service.add_assistant_response(
            conversation.conversation_id, "Answer", evidence_ids=[" "]
        )
    with pytest.raises(ValueError, match="sequence of evidence ID strings"):
        service.add_assistant_response(
            conversation.conversation_id, "Answer", evidence_ids="not-a-sequence-of-ids"
        )
    with pytest.raises(ValueError, match="each evidence snapshot must be a mapping"):
        service.add_assistant_response(
            conversation.conversation_id, "Answer", evidence_snapshot=["malformed"]
        )


def test_closed_conversation_rejects_new_turns(service):
    conversation = service.create_conversation()
    closed = service.close_conversation(conversation.conversation_id)

    assert closed.status == "closed"
    with pytest.raises(ConversationClosedError):
        service.add_user_message(conversation.conversation_id, "Too late")
