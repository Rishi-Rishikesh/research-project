import pytest
from pydantic import ValidationError

from backend.api.schemas import AnalysisRequest, ChatMessageRequest, EvidenceSearchRequest, FeedbackRequest


def test_analysis_request_accepts_content_and_rejects_client_prediction_fields():
    request = AnalysisRequest(content="A suspicious statement")
    assert request.question is None
    with pytest.raises(ValidationError):
        AnalysisRequest(content="A statement", prediction="Fake")


@pytest.mark.parametrize("content", ["", "   "])
def test_analysis_request_rejects_blank_content(content):
    with pytest.raises(ValidationError):
        AnalysisRequest(content=content)


def test_evidence_request_bounds_top_k_and_rejects_extra_fields():
    assert EvidenceSearchRequest(query="claim", top_k=100).top_k == 100
    with pytest.raises(ValidationError):
        EvidenceSearchRequest(query="claim", top_k=101)
    with pytest.raises(ValidationError):
        EvidenceSearchRequest(query="claim", similarity_threshold=0.8)


def test_chat_and_feedback_request_validation():
    with pytest.raises(ValidationError):
        ChatMessageRequest(message=" ")
    with pytest.raises(ValidationError):
        FeedbackRequest(rating=6)
    with pytest.raises(ValidationError):
        FeedbackRequest(rating=5, assistant_turn_id="turn-without-conversation")
