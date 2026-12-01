from collections.abc import Mapping

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.api.main import create_app
from backend.database.models import (
    AnalysisModel,
    Base,
    ChatTurnModel,
    ContentRecord,
    ConversationModel,
    Dataset,
    UserFeedbackModel,
)
from backend.llm.grounded_generation import GroundedGenerationResult
from backend.llm.provider import LLMUnavailableError
from backend.rag.retrieval import EvidenceRetrievalError
import main as c3_module


def test_app_selects_one_lazy_provider_instance(monkeypatch):
    selected = object()
    calls = []

    def select_provider():
        calls.append(True)
        return selected

    monkeypatch.setattr("backend.api.main.get_llm_provider", select_provider)
    app = create_app()

    assert app.state.provider is selected
    assert calls == [True]


@pytest.fixture
def api_client():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory.begin() as session:
        session.add(Dataset(dataset_id="sample", name="Sample dataset", provenance={}))

    retrieval_calls = []

    def retriever(**kwargs):
        retrieval_calls.append(kwargs)
        return [{
            "evidence_id": "ev-sample",
            "content_id": "content-sample",
            "dataset_id": kwargs.get("dataset_id"),
            "extracted_content": "The source supports the sample statement.",
            "source_url": "https://example.org/source",
            "metadata": {"source_name": "Example"},
            "similarity": 0.91,
            "cosine_distance": 0.09,
        }]

    analysis_inputs = []

    def analysis_runner(c3_input, question, *, provider):
        analysis_inputs.append(c3_input)
        assert c3_input.ground_truth is None
        assert c3_input.source_url == "https://example.org/source"
        return {
            "content_id": c3_input.content_id,
            "dataset_id": c3_input.dataset_id,
            "source_url": c3_input.source_url,
            "explanation": "The evidence supports this limited explanation.",
            "evidence": [{"evidence_id": "ev-sample", "extracted_content": "Evidence."}],
            "prediction": c3_input.prediction,
            "credibility_score": c3_input.credibility_score,
            "xai_outputs": c3_input.xai_outputs,
            "grounded_generation": {"abstained": False, "warnings": []},
        }

    def generator(*, question, evidence_records, provider, system_instruction):
        return GroundedGenerationResult(
            explanation="The source supports the statement.",
            evidence_ids=["ev-sample"],
            warnings=[],
        )

    app = create_app(
        session_factory=factory,
        retriever=retriever,
        analysis_runner=analysis_runner,
        conversation_generator=generator,
    )
    client = TestClient(app)
    client.retrieval_calls = retrieval_calls
    client.analysis_inputs = analysis_inputs
    client.session_factory = factory
    client.engine = engine
    yield client
    client.close()
    engine.dispose()


def test_health_and_openapi_are_available_without_database_access(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "truthlens-c3-api"
    assert api_client.get("/openapi.json").status_code == 200
    paths = api_client.get("/openapi.json").json()["paths"]
    assert "/api/v1/analysis/explanations" in paths
    assert "/api/v1/conversations/{conversation_id}/history" in paths
    assert "/api/v1/feedback" in paths
    assert "/api/v1/feedback/review" in paths


def test_csv_upload_lists_dataset_and_preserves_ground_truth_as_a_label(api_client):
    uploaded = api_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("claims.csv", b"statement,label,speaker\nA claim,false,Reporter\n", "text/csv")},
    )
    assert uploaded.status_code == 201, uploaded.text
    upload_data = uploaded.json()
    assert upload_data["content_count"] == 1
    assert upload_data["label_column"] == "label"

    datasets = api_client.get("/api/v1/datasets")
    assert datasets.status_code == 200
    assert any(item["dataset_id"] == upload_data["dataset_id"] for item in datasets.json()["datasets"])

    posts = api_client.get(f"/api/v1/datasets/{upload_data['dataset_id']}/posts")
    assert posts.status_code == 200
    post = posts.json()["posts"][0]
    assert post["content"] == "A claim"
    assert post["ground_truth_label"] == "false"
    assert post["prediction"] is None
    assert post["metadata"]["original_fields"]["speaker"] == "Reporter"


def test_csv_upload_rejects_unsupported_and_malformed_files(api_client):
    wrong_type = api_client.post("/api/v1/datasets/upload", files={"file": ("data.txt", b"x", "text/plain")})
    assert wrong_type.status_code == 422
    malformed = api_client.post("/api/v1/datasets/upload", files={"file": ("data.csv", b"label\nfalse\n", "text/csv")})
    assert malformed.status_code == 422


def test_selected_csv_post_is_persisted_and_retrieves_within_its_dataset(api_client):
    uploaded = api_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("claims.csv", b"statement,label,source_url\nA selected claim,false,https://example.org/source\n", "text/csv")},
    ).json()
    post = api_client.get(f"/api/v1/datasets/{uploaded['dataset_id']}/posts").json()["posts"][0]
    response = api_client.post("/api/v1/analysis/explanations", json={
        "content": post["content"], "dataset_id": uploaded["dataset_id"], "content_id": post["content_id"],
    })
    assert response.status_code == 200, response.text
    assert response.json()["dataset_id"] == uploaded["dataset_id"]
    assert response.json()["ground_truth_label"] == "false"
    assert api_client.analysis_inputs[-1].dataset_id is None
    with api_client.session_factory() as session:
        analysis = session.get(AnalysisModel, response.json()["analysis_id"])
        assert analysis is not None
        assert analysis.dataset_id == uploaded["dataset_id"]
    conversation = api_client.post("/api/v1/conversations", json={"analysis_id": response.json()["analysis_id"]})
    assert conversation.status_code == 201, conversation.text
    assert conversation.json()["content_id"] == post["content_id"]
    chat = api_client.post(
        f"/api/v1/conversations/{conversation.json()['conversation_id']}/messages",
        json={"message": "What evidence relates to this claim?"},
    )
    assert chat.status_code == 200, chat.text
    assert api_client.retrieval_calls[-1]["dataset_id"] == uploaded["dataset_id"]


def test_selected_post_passes_stored_c2_and_xai_values_to_analysis_without_label_leakage(api_client):
    xai_outputs = {
        "method": "SHAP",
        "feature_importance": [{"feature": "headline", "value": 0.72}],
    }
    with api_client.session_factory.begin() as session:
        session.add(ContentRecord(
            content_id="c2-post",
            dataset_id="sample",
            input_source="c1_c2",
            modality="text",
            content="A post with an upstream prediction.",
            source_url="https://example.org/source",
            ground_truth="FAKE",
            prediction="Fake",
            credibility_score=0.81,
            xai_outputs=xai_outputs,
            metadata_json={"original_fields": {"headline": "Example headline"}},
        ))

    response = api_client.post("/api/v1/analysis/explanations", json={
        "content": "A post with an upstream prediction.",
        "dataset_id": "sample",
        "content_id": "c2-post",
    })

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["content_id"] == "c2-post"
    assert payload["dataset_id"] == "sample"
    assert payload["ground_truth_label"] == "FAKE"
    assert payload["prediction"] == "Fake"
    assert payload["credibility_score"] == pytest.approx(0.81)
    assert payload["xai_outputs"] == xai_outputs
    assert api_client.analysis_inputs[-1].prediction == "Fake"
    assert api_client.analysis_inputs[-1].xai_outputs == xai_outputs
    assert api_client.analysis_inputs[-1].ground_truth is None
    with api_client.session_factory() as session:
        saved = session.get(AnalysisModel, payload["analysis_id"])
        assert saved is not None
        assert saved.content_id == "c2-post"
        assert saved.dataset_id == "sample"


def test_analysis_uses_existing_c3_input_without_fabricating_c2_labels(api_client):
    response = api_client.post(
        "/api/v1/analysis/explanations",
        json={"content": "A suspicious post", "dataset_id": "sample", "source_url": "https://example.org/source"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["explanation"].startswith("The evidence")
    assert payload["prediction"] is None
    assert payload["credibility_score"] is None
    assert payload["xai_outputs"] is None
    assert payload["submitted_source_url"] == "https://example.org/source"


def test_analysis_api_runs_existing_c3_pipeline_with_retrieved_provenance(monkeypatch, api_client):
    evidence_record = {
        "evidence_id": "ev-c3",
        "dataset_id": None,
        "content_id": "content-c3",
        "extracted_content": "A record returned by the retrieval service.",
        "source_url": "https://example.org/evidence",
        "metadata": {"source_name": "Source record"},
        "similarity": 0.87,
    }
    monkeypatch.setattr(c3_module, "retrieve_evidence", lambda **_kwargs: [evidence_record])
    monkeypatch.setattr(
        c3_module,
        "generate_grounded_explanation",
        lambda **_kwargs: GroundedGenerationResult(
            explanation="The supplied evidence states: a record returned by retrieval.",
            evidence_ids=["ev-c3"],
            warnings=["Source authenticity is not verified."],
            abstained=False,
        ),
    )
    client = TestClient(create_app(session_factory=api_client.session_factory, analysis_runner=c3_module.run_c3))

    response = client.post(
        "/api/v1/analysis/explanations",
        json={"content": "A news claim", "source_url": "https://example.org/post"},
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["prediction"] is None
    assert result["credibility_score"] is None
    assert result["submitted_source_url"] == "https://example.org/post"
    assert result["evidence"][0]["evidence_id"] == "ev-c3"
    assert result["evidence"][0]["source_url"] == "https://example.org/evidence"
    assert result["grounded_generation"]["evidence_ids"] == ["ev-c3"]
    assert result["warnings"] == ["Source authenticity is not verified."]


def test_evidence_search_passes_production_retrieval_options(api_client):
    response = api_client.post(
        "/api/v1/evidence/search",
        json={"query": "sample claim", "dataset_id": "sample", "top_k": 7},
    )
    assert response.status_code == 200
    assert response.json()["results"][0]["evidence_id"] == "ev-sample"
    call = api_client.retrieval_calls[-1]
    assert call["dataset_id"] == "sample"
    assert call["top_k"] == 7
    assert call["rerank"] is False
    assert call["deduplicate"] is True
    assert call["prioritize_named_sources"] is True


def test_retrieval_errors_return_safe_retryable_response(api_client):
    def unavailable(**_kwargs):
        raise EvidenceRetrievalError("private database connection detail")

    api_client.app.state.retriever = unavailable
    response = api_client.post("/api/v1/evidence/search", json={"query": "a claim"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "retrieval_unavailable"
    assert response.json()["error"]["retryable"] is True
    assert "private database" not in response.text


def test_conversation_message_history_citations_and_feedback_persist(api_client):
    created = api_client.post("/api/v1/conversations", json={"dataset_id": "sample"})
    assert created.status_code == 201
    conversation_id = created.json()["conversation_id"]

    sent = api_client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"message": "What supports the post?"},
    )
    assert sent.status_code == 200, sent.text
    message = sent.json()
    assistant_turn_id = message["assistant_turn"]["turn_id"]
    assert message["evidence_ids"] == ["ev-sample"]
    assert message["generation_status"] == "succeeded"

    history = api_client.get(f"/api/v1/conversations/{conversation_id}/history")
    assert history.status_code == 200
    assert [turn["role"] for turn in history.json()["turns"]] == ["user", "assistant"]

    citations = api_client.get(
        f"/api/v1/conversations/{conversation_id}/turns/{assistant_turn_id}/citations"
    )
    assert citations.status_code == 200
    assert citations.json()["resolution_status"] == "resolved"
    assert citations.json()["citations"][0]["source_url"] == "https://example.org/source"

    feedback = api_client.post(
        "/api/v1/feedback",
        json={"rating": 5, "comment": "Helpful", "conversation_id": conversation_id,
              "assistant_turn_id": assistant_turn_id},
    )
    assert feedback.status_code == 201, feedback.text
    assert set(feedback.json()) == {"feedback_id", "created_at"}

    with api_client.session_factory() as session:
        assert session.scalar(select(func.count()).select_from(ConversationModel)) == 1
        assert session.scalar(select(func.count()).select_from(ChatTurnModel)) == 2
        assert session.scalar(select(func.count()).select_from(UserFeedbackModel)) == 1


def test_feedback_is_private_and_developer_review_requires_token(api_client, monkeypatch):
    monkeypatch.delenv("TRUTHLENS_FEEDBACK_REVIEW_TOKEN", raising=False)
    submitted = api_client.post(
        "/api/v1/feedback", json={"rating": 4, "comment": "Private reviewer note"}
    )
    assert submitted.status_code == 201
    assert "comment" not in submitted.json()
    assert "rating" not in submitted.json()

    assert api_client.get("/api/v1/feedback/review").status_code == 503
    monkeypatch.setenv("TRUTHLENS_FEEDBACK_REVIEW_TOKEN", "developer-only-test-token")
    unauthorized = api_client.get(
        "/api/v1/feedback/review",
        headers={"X-TruthLens-Review-Token": "wrong-token"},
    )
    assert unauthorized.status_code == 401
    reviewed = api_client.get(
        "/api/v1/feedback/review",
        headers={"X-TruthLens-Review-Token": "developer-only-test-token"},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["total"] == 1
    assert reviewed.json()["feedback"][0]["comment"] == "Private reviewer note"

    analytics = api_client.get("/api/v1/analytics")
    assert analytics.status_code == 200
    assert "feedback_count" not in analytics.json()
    assert "average_feedback_rating" not in analytics.json()


def test_provider_failure_is_safe_and_failure_turns_are_saved(api_client):
    def failing_generator(**_kwargs):
        raise LLMUnavailableError("credential or token must never appear in response")

    api_client.app.state.conversation_generator = failing_generator
    conversation_id = api_client.post("/api/v1/conversations", json={}).json()["conversation_id"]
    response = api_client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"message": "Please explain."},
    )
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_unavailable"
    assert "credential" not in response.text
    with api_client.session_factory() as session:
        rows = session.scalars(
            select(ChatTurnModel).where(ChatTurnModel.conversation_id == conversation_id)
        ).all()
        assert [row.generation_status for row in rows] == ["not_applicable", "failed"]


def test_chat_abstention_reason_is_persisted_and_returned_in_history(api_client):
    api_client.app.state.conversation_generator = lambda **_kwargs: GroundedGenerationResult(
        explanation="I can't verify an answer from the supplied evidence.",
        evidence_ids=[],
        warnings=["The generated citation did not match retrieved evidence."],
        abstained=True,
    )
    conversation_id = api_client.post("/api/v1/conversations", json={}).json()["conversation_id"]
    response = api_client.post(
        f"/api/v1/conversations/{conversation_id}/messages", json={"message": "Question"}
    )
    assert response.status_code == 200
    assert response.json()["generation_status"] == "abstained"
    assert response.json()["assistant_turn"]["warnings"] == [
        "The generated citation did not match retrieved evidence."
    ]
    history = api_client.get(f"/api/v1/conversations/{conversation_id}/history")
    assert history.json()["turns"][1]["warnings"] == response.json()["assistant_turn"]["warnings"]


def test_invalid_requests_and_unknown_references_have_stable_statuses(api_client):
    assert api_client.post("/api/v1/analysis/explanations", json={"content": " "}).status_code == 422
    assert api_client.post("/api/v1/conversations", json={"dataset_id": "missing"}).status_code == 404
    response = api_client.get("/api/v1/conversations/missing/history")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "conversation_not_found"


def test_feedback_cannot_reference_an_assistant_turn_from_another_conversation(api_client):
    first = api_client.post("/api/v1/conversations", json={}).json()["conversation_id"]
    second = api_client.post("/api/v1/conversations", json={}).json()["conversation_id"]
    sent = api_client.post(
        f"/api/v1/conversations/{first}/messages", json={"message": "Question"}
    )
    turn_id = sent.json()["assistant_turn"]["turn_id"]
    response = api_client.post(
        "/api/v1/feedback",
        json={"rating": 4, "conversation_id": second, "assistant_turn_id": turn_id},
    )
    assert response.status_code == 422
