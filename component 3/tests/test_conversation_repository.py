from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.chatbot.orchestrator import ConversationOrchestrator
from backend.chatbot.service import ConversationService
from backend.chatbot.store import InMemoryConversationStore
from backend.database.conversation_repository import SQLAlchemyConversationStore
from backend.database.models import Base
from backend.llm.grounded_generation import GroundedGenerationResult


def test_sqlalchemy_conversation_store_persists_order_status_and_evidence_snapshot():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    try:
        with factory() as session:
            service = ConversationService(SQLAlchemyConversationStore(session))
            conversation = service.create_conversation()
            service.add_user_message(conversation.conversation_id, "Question")
            assistant = service.add_assistant_response(
                conversation.conversation_id,
                "Answer",
                evidence_ids=["e-1"],
                evidence_snapshot=[
                    {"evidence_id": "e-1", "extracted_content": "Evidence text"}
                ],
            )
            session.commit()

        with factory() as session:
            history = ConversationService(
                SQLAlchemyConversationStore(session)
            ).get_history(conversation.conversation_id)

        assert history.conversation.conversation_id == conversation.conversation_id
        assert [turn.sequence for turn in history.turns] == [1, 2]
        assert history.turns[1].turn_id == assistant.turn_id
        assert history.turns[1].evidence_ids == ["e-1"]
        assert history.turns[1].evidence_snapshot[0]["extracted_content"] == "Evidence text"
    finally:
        engine.dispose()


def test_sqlalchemy_conversation_store_does_not_create_turns_for_other_conversation():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    try:
        with factory() as session:
            service = ConversationService(SQLAlchemyConversationStore(session))
            first = service.create_conversation()
            second = service.create_conversation()
            service.add_user_message(first.conversation_id, "Only first")
            service.add_user_message(second.conversation_id, "Only second")
            session.commit()

        with factory() as session:
            store = SQLAlchemyConversationStore(session)
            assert [turn.content for turn in store.list_turns(first.conversation_id)] == [
                "Only first"
            ]
            assert [turn.content for turn in store.list_turns(second.conversation_id)] == [
                "Only second"
            ]
    finally:
        engine.dispose()


def test_sqlalchemy_failed_retry_replaces_turn_and_caller_can_rollback():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    try:
        with factory() as session:
            service = ConversationService(SQLAlchemyConversationStore(session))
            conversation = service.create_conversation()
            session.commit()

        with factory() as session:
            service = ConversationService(SQLAlchemyConversationStore(session))
            user = service.add_user_message(conversation.conversation_id, "Question")
            failed = service.add_assistant_response(
                conversation.conversation_id, "", generation_status="failed"
            )
            retried = service.replace_failed_grounded_response(
                failed,
                GroundedGenerationResult(
                    explanation="Grounded answer.", evidence_ids=[], warnings=[], abstained=True
                ),
                evidence_records=[],
            )
            assert retried.turn_id == failed.turn_id
            assert [turn.role for turn in service.get_history(conversation.conversation_id).turns] == [
                "user", "assistant"
            ]
            assert retried.generation_status == "abstained"
            # The store flushes writes but does not commit the caller's transaction.
            session.rollback()

        with factory() as session:
            turns = ConversationService(SQLAlchemyConversationStore(session)).get_history(
                conversation.conversation_id
            ).turns
            assert turns == []
    finally:
        engine.dispose()
