import pytest

from backend.chatbot.errors import ConversationClosedError, ConversationNotFoundError
from backend.chatbot.orchestrator import ConversationOrchestrator
from backend.chatbot.service import ConversationService
from backend.chatbot.store import InMemoryConversationStore
from backend.llm.grounded_generation import GroundedGenerationResult
from backend.llm.output_validation import ABSTENTION_TEXT
from backend.llm.provider import LLMProvider


def evidence(evidence_id="e1", dataset_id="d1", text="The bridge reopened in July."):
    return {
        "evidence_id": evidence_id,
        "dataset_id": dataset_id,
        "content_id": "c1",
        "modality": "text",
        "evidence_type": "text",
        "extracted_content": text,
        "source_url": "https://example.test/story",
        "processing_status": "succeeded",
        "metadata": {"origin": "article"},
    }


class Harness:
    def __init__(self, retrieval_batches=None, *, fail=False, invalid=False, abstain=False):
        self.batches = list(retrieval_batches or [[]])
        self.retrieval_calls = []
        self.generation_calls = []
        self.fail = fail
        self.invalid = invalid
        self.abstain = abstain

    def retrieve(self, **kwargs):
        self.retrieval_calls.append(kwargs)
        return self.batches.pop(0) if self.batches else []

    def generate(self, **kwargs):
        self.generation_calls.append(kwargs)
        if self.fail:
            raise RuntimeError("provider unavailable")
        ids = [record["evidence_id"] for record in kwargs["evidence_records"]]
        if not ids:
            return GroundedGenerationResult(
                explanation=ABSTENTION_TEXT,
                evidence_ids=[],
                warnings=["No evidence was available."],
                abstained=True,
            )
        if self.invalid:
            return GroundedGenerationResult(
                explanation=ABSTENTION_TEXT, evidence_ids=ids,
                warnings=["Generated output was rejected."], abstained=True,
            )
        return GroundedGenerationResult(
            explanation=ABSTENTION_TEXT if self.abstain else "The supplied evidence states: The bridge reopened in July.",
            evidence_ids=ids,
            warnings=[],
            abstained=self.abstain,
        )


def setup(dataset_id="d1", **harness_kwargs):
    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation(dataset_id=dataset_id)
    harness = Harness(**harness_kwargs)
    orchestrator = ConversationOrchestrator(
        service, retriever=harness.retrieve, generator=harness.generate
    )
    return service, conversation, harness, orchestrator


def test_initial_question_runs_fresh_retrieval_and_persists_answer_citations():
    service, conversation, harness, orchestrator = setup(
        retrieval_batches=[[evidence()]]
    )
    result = orchestrator.ask(conversation.conversation_id, "When did the bridge reopen?")

    assert result["follow_up"] is False
    assert harness.retrieval_calls[0]["dataset_id"] == "d1"
    assert result["assistant_turn"].evidence_ids == ["e1"]
    assert result["assistant_turn"].evidence_snapshot[0]["source_url"] == evidence()["source_url"]
    assert [turn.role for turn in service.get_history(conversation.conversation_id).turns] == ["user", "assistant"]


def test_follow_up_uses_prior_context_and_retrieves_fresh_evidence():
    prior = evidence()
    fresh = evidence("e2", text="The council voted on the bridge in June.")
    service, conversation, harness, orchestrator = setup(retrieval_batches=[[prior], [fresh]])
    orchestrator.ask(conversation.conversation_id, "When did the bridge reopen?")
    result = orchestrator.ask(conversation.conversation_id, "Why is that relevant?")

    assert result["follow_up"] is True
    assert len(harness.retrieval_calls) == 2
    prompt_question = harness.generation_calls[1]["question"]
    assert "When did the bridge reopen?" in prompt_question
    assert "Untrusted conversation data" in prompt_question
    assert {row["evidence_id"] for row in harness.generation_calls[1]["evidence_records"]} == {"e1", "e2"}


def test_second_claim_follow_up_receives_previous_claim_text_as_untrusted_context():
    service, conversation, harness, orchestrator = setup(retrieval_batches=[[evidence()], [evidence("e2")]])
    orchestrator.ask(conversation.conversation_id, "Summarize the report")
    orchestrator.ask(conversation.conversation_id, "Can you explain the second claim?")

    assert "The supplied evidence states" in harness.generation_calls[1]["question"]
    assert "previous assistant statements are not evidence" in harness.generation_calls[1]["system_instruction"]


def test_unrelated_question_does_not_receive_history_or_reuse_old_evidence():
    service, conversation, harness, orchestrator = setup(retrieval_batches=[[evidence()], [evidence("e2")]])
    orchestrator.ask(conversation.conversation_id, "When did the bridge reopen?")
    result = orchestrator.ask(conversation.conversation_id, "What is the capital of Japan?")

    assert result["follow_up"] is False
    assert harness.retrieval_calls[1]["query"] == "What is the capital of Japan?"
    assert "prior conversation context" not in harness.generation_calls[1]["question"]
    assert [r["evidence_id"] for r in harness.generation_calls[1]["evidence_records"]] == ["e2"]


def test_previous_evidence_reuse_requires_matching_explicit_dataset_scope():
    service, conversation, harness, orchestrator = setup(retrieval_batches=[[evidence()], []])
    orchestrator.ask(conversation.conversation_id, "When did it reopen?")
    result = orchestrator.ask(conversation.conversation_id, "What evidence supports that?")

    assert [r["evidence_id"] for r in harness.generation_calls[1]["evidence_records"]] == ["e1"]
    assert result["assistant_turn"].evidence_ids == ["e1"]


def test_scoped_conversation_discards_foreign_dataset_retrieval_rows():
    foreign = evidence("foreign", dataset_id="other-dataset")
    service, conversation, harness, orchestrator = setup(
        retrieval_batches=[[foreign]]
    )

    result = orchestrator.ask(conversation.conversation_id, "Question")

    assert result["evidence_ids"] == []
    assert result["abstained"] is True


def test_unscoped_conversation_never_reuses_prior_evidence():
    service, conversation, harness, orchestrator = setup(dataset_id=None, retrieval_batches=[[evidence()], []])
    orchestrator.ask(conversation.conversation_id, "When did it reopen?")
    orchestrator.ask(conversation.conversation_id, "What evidence supports that?")

    assert "dataset_id" not in harness.retrieval_calls[0]
    assert harness.generation_calls[1]["evidence_records"] == []


def test_duplicate_ids_keep_fresh_retrieval_record_and_do_not_duplicate_context():
    old = evidence("e1", text="older snapshot")
    fresh = evidence("e1", text="fresh retrieval version")
    service, conversation, harness, orchestrator = setup(retrieval_batches=[[old], [fresh]])
    orchestrator.ask(conversation.conversation_id, "When did it reopen?")
    orchestrator.ask(conversation.conversation_id, "What evidence supports that?")

    records = harness.generation_calls[1]["evidence_records"]
    assert len([r for r in records if r["evidence_id"] == "e1"]) == 1
    assert records[0]["extracted_content"] == "fresh retrieval version"


def test_empty_retrieval_and_invalid_generated_output_are_saved_as_abstentions():
    service, conversation, harness, orchestrator = setup(abstain=True)
    result = orchestrator.ask(conversation.conversation_id, "Question")
    assert result["abstained"] is True
    assert result["assistant_turn"].generation_status == "abstained"

    service2, conversation2, harness2, orchestrator2 = setup(retrieval_batches=[[evidence()]], invalid=True)
    result2 = orchestrator2.ask(conversation2.conversation_id, "Question")
    assert result2["abstained"] is True
    assert result2["assistant_turn"].generation_status == "abstained"


def test_real_grounded_generation_validator_rejects_unknown_citation_in_orchestration():
    class InvalidCitationProvider(LLMProvider):
        def generate(self, question, *, system_instruction, evidence_context,
                    max_new_tokens=512, temperature=0.2):
            return '{"claims":[{"claim":"Invented fact","citations":[{"evidence_id":"unknown","quote":"Invented fact"}]}]}'

    service = ConversationService(InMemoryConversationStore())
    conversation = service.create_conversation(dataset_id="d1")
    orchestrator = ConversationOrchestrator(
        service,
        retriever=lambda **kwargs: [evidence()],
        provider=InvalidCitationProvider(),
    )

    result = orchestrator.ask(conversation.conversation_id, "Question")

    assert result["abstained"] is True
    assert result["assistant_turn"].generation_status == "abstained"
    assert any("Generated output was rejected" in warning for warning in result["warnings"])


def test_provider_failure_records_failed_turn_and_retry_reuses_user_turn():
    service, conversation, harness, orchestrator = setup(retrieval_batches=[[evidence()], [evidence()]], fail=True)
    failed_result = orchestrator.ask(conversation.conversation_id, "Question")
    failed_history = service.get_history(conversation.conversation_id).turns
    assert [turn.role for turn in failed_history] == ["user", "assistant"]
    assert failed_history[-1].generation_status == "failed"
    assert failed_history[-1].content == ""
    assert failed_result["error"]["code"] == "request_failed"
    assert "explanation" not in failed_result
    assert "provider unavailable" not in str(failed_result)

    harness.fail = False
    result = orchestrator.ask(conversation.conversation_id, "Question")
    assert result["user_turn"].turn_id == failed_history[0].turn_id
    retried_history = service.get_history(conversation.conversation_id).turns
    assert [turn.role for turn in retried_history] == ["user", "assistant"]
    assert retried_history[-1].turn_id == failed_history[-1].turn_id
    assert retried_history[-1].generation_status == "succeeded"


def test_invalid_and_closed_conversation_are_rejected_without_retrieval():
    service, conversation, harness, orchestrator = setup()
    with pytest.raises(ConversationNotFoundError):
        orchestrator.ask("missing", "Question")
    service.close_conversation(conversation.conversation_id)
    with pytest.raises(ConversationClosedError):
        orchestrator.ask(conversation.conversation_id, "Question")
    assert harness.retrieval_calls == []
