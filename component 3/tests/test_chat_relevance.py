import numpy as np
import pytest

from backend.chatbot.relevance import assess_question_relevance, configured_minimum_relevance


class FixedEmbedder:
    def __init__(self, vectors):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.inputs = None

    def encode(self, texts):
        self.inputs = list(texts)
        return self.vectors


def vector(index):
    result = np.zeros(768, dtype=np.float32)
    result[index] = 1
    return result


def test_relevance_gate_allows_related_questions_and_rejects_out_of_context_text():
    matching = vector(0)
    related = np.zeros(768, dtype=np.float32)
    related[0], related[1] = 0.7, np.sqrt(1 - 0.7**2)
    unrelated = vector(1)
    records = [{"evidence_id": "ev-topic", "extracted_content": "Post evidence"}]

    allowed = assess_question_relevance(
        "When is the event?", records, embedder=FixedEmbedder([matching, related])
    )
    refused = assess_question_relevance(
        "What is Japan's capital?", records, embedder=FixedEmbedder([unrelated, matching])
    )

    assert allowed.relevant is True
    assert allowed.similarity == pytest.approx(0.7)
    assert refused.relevant is False
    assert "selected post" in refused.reason


def test_explicit_evidence_question_and_identifier_do_not_get_misclassified():
    record = {"evidence_id": "ev-record-17", "extracted_content": "A source passage."}
    no_encode = FixedEmbedder([])

    assert assess_question_relevance(
        "Explain the first evidence record.", [record], embedder=no_encode
    ).relevant
    assert assess_question_relevance(
        "Explain ev-record-17.", [record], embedder=no_encode
    ).relevant
    assert no_encode.inputs is None


def test_relevance_threshold_is_configurable(monkeypatch):
    monkeypatch.setenv("TRUTHLENS_CHAT_MIN_RELEVANCE", "0.52")
    assert configured_minimum_relevance() == 0.52
