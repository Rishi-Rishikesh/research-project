"""Citation lookup must use the exact evidence snapshot attached to an answer."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.chatbot.citations import CitationResolutionService
from backend.chatbot.service import ConversationService
from backend.chatbot.store import InMemoryConversationStore
from backend.database.conversation_repository import SQLAlchemyConversationStore
from backend.database.models import Base, ContentRecord, EvidenceRecordModel
from backend.llm.grounded_generation import GroundedGenerationResult


def snapshot(evidence_id, *, dataset_id=None, text=None):
    return {
        "evidence_id": evidence_id,
        "dataset_id": dataset_id,
        "content_id": f"content-{evidence_id}",
        "source_reference": f"source-ref-{evidence_id}",
        "source_name": f"Source {evidence_id}",
        "source_url": f"https://source.test/{evidence_id}",
        "extracted_content": text or f"Historical evidence {evidence_id}.",
        "evidence_type": "ocr",
        "modality": "image",
        "processing_model": "OCR model v1",
        "processing_status": "succeeded",
        "extraction_method": "ocr",
        "metadata": {"publisher": f"Publisher {evidence_id}", "source_reference": f"meta-{evidence_id}"},
    }


def add_answer(service, conversation_id, records, *, status="succeeded"):
    return service.add_assistant_response(
        conversation_id,
        "Validated answer." if status == "succeeded" else "I can't verify an answer from the supplied evidence.",
        evidence_ids=[record["evidence_id"] for record in records],
        evidence_snapshot=records,
        generation_status=status,
    )


def test_resolves_structured_citation_from_turn_snapshot_without_inventing_fields():
    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation(dataset_id="ds-1")
    record = snapshot("ev-1", dataset_id="ds-1")
    turn = add_answer(service, conversation.conversation_id, [record])

    result = CitationResolutionService(service).resolve(
        conversation.conversation_id, turn.turn_id
    )

    assert result.resolution_status == "resolved"
    citation = result.citations[0]
    assert citation.evidence_id == "ev-1"
    assert citation.source_identifier == "source-ref-ev-1"
    assert citation.source_name == "Source ev-1"
    assert citation.source_url == "https://source.test/ev-1"
    assert citation.evidence_excerpt == "Historical evidence ev-1."
    assert citation.extraction_method == "ocr"
    assert citation.processing_model == "OCR model v1"
    assert citation.dataset_id == "ds-1"
    assert citation.provenance["metadata"]["publisher"] == "Publisher ev-1"
    assert citation.citation_status == "resolved"

    no_source = snapshot("ev-2", dataset_id="ds-1")
    no_source.pop("source_name")
    no_source.pop("source_reference")
    no_source.pop("source_url")
    no_source["metadata"] = {}
    other = add_answer(service, conversation.conversation_id, [no_source])
    optional = CitationResolutionService(service).resolve(conversation.conversation_id, other.turn_id).citations[0]
    assert optional.source_name is None
    assert optional.source_identifier is None
    assert optional.source_url is None


def test_resolves_nested_publisher_reference_and_url_from_snapshot_metadata():
    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation(dataset_id="ds-1")
    record = snapshot("nested", dataset_id="ds-1")
    record.pop("source_name")
    record.pop("source_reference")
    record.pop("source_url")
    record["metadata"] = {"source": {
        "name": "Department of Census and Statistics",
        "title": "Monthly bulletin",
        "url": "https://stats.test/bulletin",
        "document_reference": "DCS-2026-11",
    }}
    turn = add_answer(service, conversation.conversation_id, [record])

    citation = CitationResolutionService(service).resolve(
        conversation.conversation_id, turn.turn_id
    ).citations[0]

    assert citation.source_name == "Department of Census and Statistics"
    assert citation.source_identifier == "DCS-2026-11"
    assert citation.source_url == "https://stats.test/bulletin"


def test_new_answers_and_live_evidence_updates_do_not_change_historical_snapshot():
    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation(dataset_id="ds-1")
    live_record = snapshot("ev-1", dataset_id="ds-1", text="Original evidence text.")
    earlier = add_answer(service, conversation.conversation_id, [live_record])

    live_record["extracted_content"] = "Edited current evidence text."
    live_record["source_url"] = "https://source.test/edited"
    add_answer(service, conversation.conversation_id, [snapshot("ev-2", dataset_id="ds-1")])

    result = CitationResolutionService(service).resolve(conversation.conversation_id, earlier.turn_id)
    assert result.citations[0].evidence_excerpt == "Original evidence text."
    assert result.citations[0].source_url == "https://source.test/ev-1"


def test_missing_snapshot_and_unassociated_ids_are_reported_safely():
    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation()
    turn = service.add_assistant_response(
        conversation.conversation_id,
        "An answer with an unavailable record.",
        evidence_ids=["missing-snapshot"],
        generation_status="succeeded",
    )

    result = CitationResolutionService(service).resolve(
        conversation.conversation_id,
        turn.turn_id,
        citation_ids=["missing-snapshot", "not-associated"],
    )

    assert result.resolution_status == "partial"
    assert [item.citation_status for item in result.citations] == [
        "missing_snapshot", "invalid_reference"
    ]
    assert [item.evidence_id for item in result.citations] == [
        "missing-snapshot", "not-associated"
    ]
    assert all(item.source_url is None and item.evidence_excerpt is None for item in result.citations)


def test_invalid_turn_and_cross_conversation_turn_are_indistinguishable():
    service = ConversationService(InMemoryConversationStore())
    first = service.create_conversation()
    second = service.create_conversation()
    turn = add_answer(service, first.conversation_id, [snapshot("ev-1")])
    resolver = CitationResolutionService(service)

    foreign = resolver.resolve(second.conversation_id, turn.turn_id)
    missing = resolver.resolve(second.conversation_id, "not-a-turn")
    malformed = resolver.resolve(second.conversation_id, " ")
    assert foreign.resolution_status == missing.resolution_status == malformed.resolution_status == "invalid_turn"
    assert foreign.citations == missing.citations == malformed.citations == []


def test_citation_from_another_turn_in_same_conversation_is_not_resolved():
    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation()
    earlier = add_answer(service, conversation.conversation_id, [snapshot("earlier-only")])
    current = add_answer(service, conversation.conversation_id, [snapshot("current-only")])

    result = CitationResolutionService(service).resolve(
        conversation.conversation_id, current.turn_id, ["earlier-only"]
    )

    assert result.resolution_status == "partial"
    assert len(result.citations) == 1
    assert result.citations[0].evidence_id == "earlier-only"
    assert result.citations[0].citation_status == "invalid_reference"
    assert result.citations[0].evidence_excerpt is None
    assert earlier.turn_id != current.turn_id


def test_dataset_mismatch_is_invalid_and_snapshot_details_are_not_exposed():
    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation(dataset_id="ds-allowed")
    turn = add_answer(service, conversation.conversation_id, [snapshot("ev-foreign", dataset_id="ds-other")])

    result = CitationResolutionService(service).resolve(conversation.conversation_id, turn.turn_id)

    assert result.resolution_status == "partial"
    citation = result.citations[0]
    assert citation.citation_status == "invalid_reference"
    assert citation.dataset_id is None
    assert citation.source_url is None
    assert citation.evidence_excerpt is None


def test_citation_order_follows_original_turn_evidence_order():
    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation()
    records = [snapshot("ev-b"), snapshot("ev-a"), snapshot("ev-c")]
    turn = add_answer(service, conversation.conversation_id, records)

    result = CitationResolutionService(service).resolve(
        conversation.conversation_id, turn.turn_id, citation_ids=["ev-c", "ev-a"]
    )

    assert [citation.evidence_id for citation in result.citations] == ["ev-a", "ev-c"]


def test_abstained_and_failed_turns_never_expose_citations():
    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation()
    resolver = CitationResolutionService(service)
    for status in ("abstained", "failed"):
        turn = add_answer(service, conversation.conversation_id, [snapshot(f"ev-{status}")], status=status)
        result = resolver.resolve(conversation.conversation_id, turn.turn_id)
        assert result.resolution_status == "not_citable"
        assert result.citations == []


def test_sql_backed_citation_resolution_survives_live_evidence_update():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    try:
        with factory() as session:
            service = ConversationService(SQLAlchemyConversationStore(session))
            conversation = service.create_conversation(dataset_id=None)
            original = snapshot("sql-ev")
            session.add(ContentRecord(
                content_id="content-sql-ev",
                input_source="dataset",
                modality="image",
                content="original source",
                metadata_json={},
            ))
            session.add(EvidenceRecordModel(
                evidence_id="sql-ev",
                content_id="content-sql-ev",
                dataset_id=None,
                modality="image",
                evidence_type="ocr",
                extracted_content=original["extracted_content"],
                source_url=original["source_url"],
                metadata_json=original["metadata"],
                processing_model=original["processing_model"],
                processing_status="succeeded",
            ))
            turn = add_answer(service, conversation.conversation_id, [original])
            session.commit()
            conversation_id, turn_id = conversation.conversation_id, turn.turn_id

        with factory() as session:
            live = session.get(EvidenceRecordModel, "sql-ev")
            live.extracted_content = "Edited live evidence."
            live.source_url = "https://source.test/edited"
            live.metadata_json = {"source_reference": "edited-ref"}
            session.commit()

        with factory() as session:
            service = ConversationService(SQLAlchemyConversationStore(session))
            result = CitationResolutionService(service).resolve(conversation_id, turn_id)
            assert result.citations[0].evidence_id == "sql-ev"
            assert result.citations[0].evidence_excerpt == "Historical evidence sql-ev."
            assert result.citations[0].source_identifier == "source-ref-sql-ev"
            assert result.citations[0].source_url == "https://source.test/sql-ev"
    finally:
        engine.dispose()
