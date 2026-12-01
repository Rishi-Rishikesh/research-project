import json

import numpy as np
import pytest

from backend.inputs.c2_input import convert_c2_result
from backend.llm import LLMProvider
from backend.llm.grounded_generation import GroundedGenerationResult
from backend.rag import retrieval
from backend.schemas import C3Input


class FakeEngine:
    def __init__(self):
        self.disposed = False

    def dispose(self):
        self.disposed = True


class FakeSession:
    def __init__(self):
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True


class FakeEmbedder:
    def __init__(self, vector=None, error=None):
        self.vector = vector if vector is not None else np.eye(1, 768, 0, dtype=np.float32)[0]
        self.error = error
        self.queries = []
        self.model_name = "BAAI/bge-base-en-v1.5"

    def encode_one(self, query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.vector


class FakeRepository:
    def __init__(self, session, rows=None, error=None):
        self.session = session
        self.rows = rows if rows is not None else []
        self.error = error
        self.call = None

    def semantic_search(self, vector, **kwargs):
        self.call = (vector, kwargs)
        if self.error:
            raise self.error
        return self.rows


def patch_retrieval(monkeypatch, *, embedder=None, rows=None, database_error=None):
    engine = FakeEngine()
    session = FakeSession()
    fake_embedder = embedder or FakeEmbedder()
    fake_repository = FakeRepository(session, rows=rows, error=database_error)
    monkeypatch.setattr(retrieval, "get_default_embedder", lambda: fake_embedder)
    monkeypatch.setattr(retrieval, "database_url", lambda: "sqlite://")
    monkeypatch.setattr(retrieval, "make_engine", lambda url: engine)
    monkeypatch.setattr(retrieval, "make_session_factory", lambda value: lambda: session)
    monkeypatch.setattr(retrieval, "TruthLensRepository", lambda value: fake_repository)
    return fake_embedder, fake_repository, session, engine


def test_query_is_embedded_and_mixed_modality_is_default(monkeypatch):
    rows = [
        {"evidence_id": "text-1", "modality": "text", "extracted_content": "text result"},
        {"evidence_id": "image-1", "modality": "image", "extracted_content": "OCR result"},
    ]
    embedder, repo, session, engine = patch_retrieval(monkeypatch, rows=rows)

    result = retrieval.retrieve_evidence("  claim text  ", top_k=3)

    assert embedder.queries == ["claim text"]
    np.testing.assert_allclose(np.linalg.norm(repo.call[0]), 1.0)
    assert repo.call[1] == {
        "top_k": 3,
        "modality": None,
        "model_name": "BAAI/bge-base-en-v1.5",
        "include_provenance": True,
    }
    assert result == rows
    assert session.closed is True
    assert engine.disposed is True


def test_dataset_id_is_forwarded_as_a_retrieval_filter(monkeypatch):
    _, repo, _, _ = patch_retrieval(monkeypatch)

    retrieval.retrieve_evidence("claim", dataset_id="dataset-7")

    assert repo.call[1]["dataset_id"] == "dataset-7"


@pytest.mark.parametrize("dataset_id", ["", "  ", 42])
def test_invalid_dataset_filter_is_rejected(dataset_id):
    with pytest.raises(ValueError, match="dataset_id"):
        retrieval.retrieve_evidence("claim", dataset_id=dataset_id)


def test_reranking_is_opt_in_and_preserves_the_default_retrieval_shape(monkeypatch):
    rows = [{"evidence_id": "ev-1", "extracted_content": "query", "similarity": 0.8}]
    patch_retrieval(monkeypatch, rows=rows)

    result = retrieval.retrieve_evidence("query")

    assert result == rows
    assert "reranking_score" not in result[0]


def test_reranking_can_be_enabled_with_injected_scorer(monkeypatch):
    rows = [
        {"evidence_id": "low", "extracted_content": "irrelevant", "similarity": 0.95},
        {"evidence_id": "high", "extracted_content": "query match", "similarity": 0.2},
    ]
    patch_retrieval(monkeypatch, rows=rows)

    class Scorer:
        def score(self, query, documents):
            assert query == "query"
            assert documents == ["irrelevant", "query match"]
            return [0.1, 0.9]

    result = retrieval.retrieve_evidence("query", rerank=True, scorer=Scorer())

    assert [row["evidence_id"] for row in result] == ["high", "low"]
    assert [row["similarity"] for row in result] == [0.2, 0.95]
    assert [row["reranking_score"] for row in result] == [0.9, 0.1]


def test_deduplication_runs_after_optional_reranking(monkeypatch):
    rows = [
        {
            "evidence_id": "lower", "content_id": "content-1", "dataset_id": "ds-1",
            "modality": "text", "evidence_type": "text",
            "extracted_content": "bridge   closed", "source_url": "https://source.test/a",
            "metadata": {"chunk_index": 0}, "similarity": 0.95, "distance": 0.05,
        },
        {
            "evidence_id": "higher", "content_id": "content-1", "dataset_id": "ds-1",
            "modality": "text", "evidence_type": "text",
            "extracted_content": "bridge closed", "source_url": "https://source.test/a",
            "metadata": {"chunk_index": 0}, "similarity": 0.4, "distance": 0.6,
        },
    ]
    patch_retrieval(monkeypatch, rows=rows)

    class Scorer:
        def score(self, query, documents):
            return [0.1, 0.9]

    results = retrieval.retrieve_evidence(
        "bridge closed", rerank=True, scorer=Scorer(), deduplicate=True
    )

    assert [row["evidence_id"] for row in results] == ["higher"]
    assert results[0]["similarity"] == 0.4
    assert results[0]["distance"] == 0.6
    assert results[0]["reranking_score"] == 0.9
    assert results[0]["duplicate_lineage"][0]["evidence_id"] == "lower"


def test_deduplication_remains_disabled_by_default(monkeypatch):
    rows = [
        {
            "evidence_id": "first", "content_id": "content-1", "dataset_id": "ds-1",
            "modality": "text", "evidence_type": "text", "extracted_content": "same",
            "source_url": "https://source.test/a", "metadata": {"chunk_index": 0},
        },
        {
            "evidence_id": "second", "content_id": "content-1", "dataset_id": "ds-1",
            "modality": "text", "evidence_type": "text", "extracted_content": "same",
            "source_url": "https://source.test/a", "metadata": {"chunk_index": 0},
        },
    ]
    patch_retrieval(monkeypatch, rows=rows)

    results = retrieval.retrieve_evidence("same")

    assert results == rows
    assert all("duplicate_lineage" not in row for row in results)


def test_named_source_priority_uses_nested_attribution_and_overfetches(monkeypatch):
    rows = [
        {"evidence_id": "vector-first", "extracted_content": "similar wording", "metadata": {"source": {"name": "Other Publisher"}}, "similarity": 0.9},
        {"evidence_id": "named-source", "extracted_content": "supporting passage", "metadata": {"source": {"name": "Department of Census and Statistics, Sri Lanka", "url": "https://stats.gov.lk/story"}}, "similarity": 0.6},
    ]
    _, repo, _, _ = patch_retrieval(monkeypatch, rows=rows)

    result = retrieval.retrieve_evidence(
        "According to the Department of Census and Statistics, what changed?",
        top_k=1, prioritize_named_sources=True,
    )

    assert repo.call[1]["top_k"] == 3
    assert [item["evidence_id"] for item in result] == ["named-source"]
    assert result[0]["similarity"] == 0.6
    assert result[0]["named_source_match"] is True


def test_named_source_priority_leaves_unmatched_query_order_stable(monkeypatch):
    rows = [
        {"evidence_id": "first", "extracted_content": "A", "metadata": {}},
        {"evidence_id": "second", "extracted_content": "B", "metadata": {"source": {"name": "Census Department"}}},
    ]
    patch_retrieval(monkeypatch, rows=rows)

    result = retrieval.retrieve_evidence("How many people were counted?", prioritize_named_sources=True)

    assert [item["evidence_id"] for item in result] == ["first", "second"]
    assert [item["named_source_match"] for item in result] == [False, False]


def test_duplicate_filter_uses_wider_candidates_then_returns_requested_count(monkeypatch):
    rows = [
        {"evidence_id": "duplicate-a", "extracted_content": "same", "content_id": "c1", "dataset_id": "d1", "modality": "text", "evidence_type": "text", "source_url": "https://x.test/a", "metadata": {"chunk_index": 0}},
        {"evidence_id": "duplicate-b", "extracted_content": "same", "content_id": "c1", "dataset_id": "d1", "modality": "text", "evidence_type": "text", "source_url": "https://x.test/a", "metadata": {"chunk_index": 0}},
        {"evidence_id": "unique", "extracted_content": "different", "content_id": "c2", "dataset_id": "d1", "modality": "text", "evidence_type": "text", "source_url": "https://x.test/b", "metadata": {"chunk_index": 0}},
    ]
    _, repo, _, _ = patch_retrieval(monkeypatch, rows=rows)

    result = retrieval.retrieve_evidence("same", top_k=2, deduplicate=True)

    assert repo.call[1]["top_k"] == 6
    assert [item["evidence_id"] for item in result] == ["duplicate-a", "unique"]


@pytest.mark.parametrize("modality", ["text", "image"])
def test_explicit_modality_filters_are_forwarded(monkeypatch, modality):
    _, repo, _, _ = patch_retrieval(monkeypatch)

    retrieval.retrieve_evidence("a textual query", modality=modality)

    assert repo.call[1]["modality"] == modality


@pytest.mark.parametrize("query", [None, "", " \n\t ", 42])
def test_missing_or_blank_or_nontext_query_is_rejected_before_dependencies(query):
    with pytest.raises(ValueError, match="non-empty textual query"):
        retrieval.retrieve_evidence(query)


def test_database_errors_are_wrapped_and_resources_are_closed(monkeypatch):
    _, _, session, engine = patch_retrieval(
        monkeypatch, database_error=RuntimeError("database offline")
    )

    with pytest.raises(retrieval.EvidenceRetrievalError, match="database offline"):
        retrieval.retrieve_evidence("a textual query")

    assert session.closed is True
    assert engine.disposed is True


def test_embedding_errors_are_wrapped_before_database_is_opened(monkeypatch):
    embedder = FakeEmbedder(error=RuntimeError("encoder unavailable"))
    engine = FakeEngine()
    monkeypatch.setattr(retrieval, "get_default_embedder", lambda: embedder)
    monkeypatch.setattr(retrieval, "make_engine", lambda url: engine)

    with pytest.raises(retrieval.QueryEmbeddingError, match="encoder unavailable"):
        retrieval.retrieve_evidence("a textual query")

    assert engine.disposed is False


def test_invalid_non_normalized_query_embedding_is_reported(monkeypatch):
    vector = np.ones(768, dtype=np.float32)
    embedder = FakeEmbedder(vector=vector)
    monkeypatch.setattr(retrieval, "get_default_embedder", lambda: embedder)

    with pytest.raises(retrieval.QueryEmbeddingError, match="normalized"):
        retrieval.retrieve_evidence("a textual query")


@pytest.mark.parametrize(
    "vector",
    [
        np.ones(12, dtype=np.float32),
        np.asarray([float("inf")] + [0.0] * 767, dtype=np.float32),
    ],
)
def test_invalid_query_embedding_dimension_or_values_are_reported(monkeypatch, vector):
    embedder = FakeEmbedder(vector=vector)
    monkeypatch.setattr(retrieval, "get_default_embedder", lambda: embedder)

    with pytest.raises(retrieval.QueryEmbeddingError, match="finite 768-dimensional"):
        retrieval.retrieve_evidence("a textual query")


def test_retrieval_filters_with_injected_embedder_model_name(monkeypatch):
    embedder, repo, _, _ = patch_retrieval(monkeypatch)
    embedder.model_name = "compatible-test-model"

    retrieval.retrieve_evidence("a textual query", embedder=embedder)

    assert repo.call[1]["model_name"] == "compatible-test-model"


def test_retrieval_preserves_image_provenance(monkeypatch):
    rows = [{
        "evidence_id": "caption-1",
        "extracted_content": "A person holding a sign",
        "evidence_type": "visual_description",
        "processing_model": "florence-community/Florence-2-base",
        "metadata": {"is_ai_generated": True, "is_verified": False},
        "modality": "image",
        "similarity": 0.91,
        "distance": 0.09,
    }]
    patch_retrieval(monkeypatch, rows=rows)

    results = retrieval.retrieve_evidence("what is shown?")

    assert results[0]["evidence_type"] == "visual_description"
    assert results[0]["processing_model"] == "florence-community/Florence-2-base"
    assert results[0]["metadata"] == {"is_ai_generated": True, "is_verified": False}


def test_default_embedder_is_reused(monkeypatch):
    from backend.embeddings import embedder as embedder_module

    calls = []
    instance = FakeEmbedder()
    monkeypatch.setattr(
        embedder_module,
        "BGEEmbedder",
        lambda: calls.append("create") or instance,
    )
    retrieval.get_default_embedder.cache_clear()

    first = retrieval.get_default_embedder()
    second = retrieval.get_default_embedder()

    assert first is second is instance
    assert calls == ["create"]
    retrieval.get_default_embedder.cache_clear()


def test_retrieval_returns_mixed_evidence_types_and_provenance(monkeypatch):
    rows = [
        {
            "evidence_id": "text-1", "content_id": "content-text",
            "dataset_id": "ds-1", "modality": "text", "evidence_type": "text",
            "extracted_content": "Original passage", "source_url": "https://source.test/a",
            "media_path": None, "media_id": None, "frame_id": None, "timestamp": None,
            "processing_model": None, "processing_status": "succeeded", "metadata": {},
        },
        {
            "evidence_id": "ocr-1", "content_id": "content-image",
            "dataset_id": "ds-1", "modality": "image", "evidence_type": "ocr",
            "extracted_content": "SALE TODAY", "source_url": "https://source.test/b",
            "media_path": "sign.png", "media_id": "media-1", "frame_id": None,
            "timestamp": None, "processing_model": "RapidOCR",
            "processing_status": "succeeded", "metadata": {"regions": []},
        },
        {
            "evidence_id": "visual-1", "content_id": "content-image",
            "dataset_id": "ds-1", "modality": "image",
            "evidence_type": "visual_description", "extracted_content": "A sale sign",
            "source_url": "https://source.test/b", "media_path": "sign.png",
            "media_id": "media-1", "frame_id": None, "timestamp": None,
            "processing_model": "Florence-2", "processing_status": "succeeded",
            "metadata": {"is_ai_generated": True, "is_verified": False},
        },
    ]
    patch_retrieval(monkeypatch, rows=rows)

    results = retrieval.retrieve_evidence("What does the source say?")

    assert [row["evidence_type"] for row in results] == [
        "text", "ocr", "visual_description"
    ]
    assert results[1]["source_url"] == "https://source.test/b"
    assert results[1]["media_id"] == "media-1"
    assert results[2]["processing_model"] == "Florence-2"


def test_main_text_input_and_question_use_only_text_query(monkeypatch):
    import main

    captured = []
    monkeypatch.setattr(main, "retrieve_evidence", lambda **kwargs: captured.append(kwargs["query"]) or [])
    item = C3Input(
        content_id="text-1", input_source="dataset", modality="text", content="A claim."
    )

    result = main.run_c3(item, "Is it accurate?", explanation_generator=lambda context: "done")

    assert captured == ["A claim.\nIs it accurate?"]
    assert result["explanation"] == "done"


def test_image_only_main_input_requires_question_and_never_uses_media_path(monkeypatch):
    import main

    captured = []
    monkeypatch.setattr(main, "retrieve_evidence", lambda **kwargs: captured.append(kwargs["query"]) or [])
    item = C3Input(
        content_id="image-1", input_source="url", modality="image", media_path="C:/private/photo.png"
    )

    with pytest.raises(ValueError, match="separate textual question or claim"):
        main.run_c3(item, explanation_generator=lambda context: "unused")

    result = main.run_c3(item, "What does this image claim?", explanation_generator=lambda context: "done")

    assert captured == ["What does this image claim?"]
    assert "C:/private/photo.png" not in captured[0]
    assert result["explanation"] == "done"


def test_main_can_opt_into_reranking_without_changing_default_call(monkeypatch):
    import main

    calls = []
    monkeypatch.setattr(
        main,
        "retrieve_evidence",
        lambda **kwargs: calls.append(kwargs) or [],
    )
    item = C3Input(
        content_id="text-2", input_source="dataset", modality="text", content="A claim."
    )

    main.run_c3(item, explanation_generator=lambda context: "done")
    main.run_c3(item, explanation_generator=lambda context: "done", rerank=True)
    main.run_c3(
        item, explanation_generator=lambda context: "done", rerank=True, deduplicate=True
    )

    assert calls == [
        {"query": "A claim.", "deduplicate": True, "prioritize_named_sources": True},
        {"query": "A claim.", "rerank": True, "deduplicate": True, "prioritize_named_sources": True},
        {"query": "A claim.", "rerank": True, "deduplicate": True, "prioritize_named_sources": True},
    ]


class JSONProvider(LLMProvider):
    def __init__(self, output=None, error=None):
        self.output = output or json.dumps({
            "claims": [{
                "claim": "A statement appears here.",
                "citations": [{
                    "evidence_id": "ev-1",
                    "quote": "A statement appears here.",
                }],
            }]
        })
        self.error = error
        self.request = None
        self.calls = 0

    def generate(
        self,
        question,
        *,
        system_instruction,
        evidence_context,
        max_new_tokens=512,
        temperature=0.2,
    ):
        self.calls += 1
        self.request = {
            "question": question,
            "system_instruction": system_instruction,
            "evidence_context": evidence_context,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        }
        if self.error is not None:
            raise self.error
        return self.output


def test_c2_conversion_preserves_dataset_scope_and_metadata():
    item = convert_c2_result({
        "content_id": "content-1",
        "dataset_id": "dataset-1",
        "content": "A claim.",
        "prediction": "Fake",
        "credibility_score": 0.2,
        "xai_outputs": {"feature": "claim"},
        "metadata": {"model": "C2"},
    })

    assert item.dataset_id == "dataset-1"
    assert item.prediction == "Fake"
    assert item.credibility_score == 0.2
    assert item.xai_outputs == {"feature": "claim"}
    assert item.metadata == {"model": "C2"}


def test_run_c3_connects_retrieval_to_grounded_generation_without_label_leakage(monkeypatch):
    import main

    record = {
        "evidence_id": "ev-1",
        "content_id": "source-content",
        "dataset_id": "dataset-1",
        "extracted_content": "A statement appears here.",
        "evidence_type": "text",
        "modality": "text",
        "source_url": "https://source.test/article",
        "timestamp": 3.5,
        "processing_status": "succeeded",
        "similarity": 0.81,
        "distance": 0.19,
        "reranking_score": 1.25,
        "duplicate_lineage": [{"evidence_id": "ev-duplicate"}],
        "metadata": {"source_reference": "article-1"},
    }
    retrieval_calls = []
    monkeypatch.setattr(
        main, "retrieve_evidence",
        lambda **kwargs: retrieval_calls.append(kwargs) or [record],
    )
    provider = JSONProvider()
    item = C3Input(
        content_id="content-input",
        dataset_id="dataset-1",
        input_source="c1_c2",
        content="A claim.",
        prediction="Fake",
        ground_truth="gold-only",
        credibility_score=0.17,
        xai_outputs={"private_marker": "xai-only"},
        metadata={"input_marker": "metadata-preserved"},
    )

    result = main.run_c3(
        item, "What does the source state?", provider=provider,
        rerank=True, deduplicate=True,
    )

    assert retrieval_calls == [{
        "query": "A claim.\nWhat does the source state?",
        "dataset_id": "dataset-1",
        "rerank": True,
        "deduplicate": True,
        "prioritize_named_sources": True,
    }]
    assert provider.request["question"] == "What does the source state?"
    context = json.loads(provider.request["evidence_context"])
    serialized_record = context["records"][0]
    assert serialized_record["evidence_id"] == "ev-1"
    assert serialized_record["source_url"] == "https://source.test/article"
    assert serialized_record["processing_status"] == "succeeded"
    assert serialized_record["timestamp"] == 3.5
    assert serialized_record["similarity"] == 0.81
    assert serialized_record["distance"] == 0.19
    assert serialized_record["reranking_score"] == 1.25
    assert serialized_record["duplicate_lineage"][0]["evidence_id"] == "ev-duplicate"
    full_prompt = json.dumps(provider.request)
    assert "gold-only" not in full_prompt
    assert "xai-only" not in full_prompt
    assert "Fake" not in full_prompt

    assert result["content_id"] == "content-input"
    assert result["evidence"] == [record]
    assert result["prediction"] == "Fake"
    assert result["ground_truth"] == "gold-only"
    assert result["credibility_score"] == 0.17
    assert result["xai_outputs"] == {"private_marker": "xai-only"}
    assert result["metadata"] == {"input_marker": "metadata-preserved"}
    assert result["dataset_id"] == "dataset-1"
    assert result["grounded_generation"]["abstained"] is False
    assert result["grounded_generation"]["claims"][0]["citations"] == [
        {"evidence_id": "ev-1"}
    ]


def test_run_c3_uses_text_content_as_fallback_generation_question(monkeypatch):
    import main

    captured = {}
    monkeypatch.setattr(main, "retrieve_evidence", lambda **kwargs: [])

    def grounded_generation(*, question, evidence_records, provider=None, max_new_tokens=512):
        captured.update(question=question, evidence_records=evidence_records)
        return GroundedGenerationResult(
            explanation="I can't verify an answer from the supplied evidence.",
            evidence_ids=[], warnings=[], claims=[], abstained=True,
        )

    monkeypatch.setattr(main, "generate_grounded_explanation", grounded_generation)
    item = C3Input(
        content_id="text-1", input_source="dataset", content="A textual claim."
    )

    result = main.run_c3(item)

    assert captured == {"question": "A textual claim.", "evidence_records": []}
    assert result["explanation"] == "I can't verify an answer from the supplied evidence."
    assert result["grounded_generation"]["abstained"] is True


def test_run_c3_empty_evidence_abstains_without_provider_call(monkeypatch):
    import main

    monkeypatch.setattr(main, "retrieve_evidence", lambda **kwargs: [])
    provider = JSONProvider()
    item = C3Input(
        content_id="text-1", input_source="dataset", content="A claim."
    )

    result = main.run_c3(item, provider=provider)

    assert provider.calls == 0
    assert result["grounded_generation"]["abstained"] is True
    assert result["grounded_generation"]["claims"] == []
    assert "can't verify" in result["explanation"]


def test_run_c3_invalid_provider_output_abstains_and_provider_failure_propagates(monkeypatch):
    import main

    monkeypatch.setattr(main, "retrieve_evidence", lambda **kwargs: [{
        "evidence_id": "ev-1",
        "extracted_content": "A statement appears here.",
        "evidence_type": "text",
        "modality": "text",
        "metadata": {},
    }])
    item = C3Input(
        content_id="text-1", input_source="dataset", content="A claim."
    )

    invalid_result = main.run_c3(item, provider=JSONProvider(output="not JSON"))
    assert invalid_result["grounded_generation"]["abstained"] is True
    assert "can't verify" in invalid_result["explanation"]
    assert any("not valid JSON" in warning for warning in invalid_result["grounded_generation"]["warnings"])

    with pytest.raises(RuntimeError, match="provider unavailable"):
        main.run_c3(item, provider=JSONProvider(error=RuntimeError("provider unavailable")))


def test_run_c3_legacy_callback_contract_and_result_fields_are_preserved(monkeypatch):
    import main

    monkeypatch.setattr(main, "retrieve_evidence", lambda **kwargs: [])
    item = C3Input(
        content_id="c2-1", input_source="c1_c2", content="Claim.",
        prediction="Real", credibility_score=0.75,
        xai_outputs={"signal": "feature"}, metadata={"source": "C2"},
    )
    captured = {}

    def legacy_callback(context):
        captured.update(context)
        return "legacy response"

    result = main.run_c3(item, explanation_generator=legacy_callback)

    assert captured["content"] == "Claim."
    assert captured["prediction"] == "Real"
    assert captured["credibility_score"] == 0.75
    assert captured["xai_outputs"] == {"signal": "feature"}
    assert result["explanation"] == "legacy response"
    assert result["content_id"] == "c2-1"
    assert result["evidence"] == []
    assert result["prediction"] == "Real"
    assert result["credibility_score"] == 0.75
    assert result["xai_outputs"] == {"signal": "feature"}
    assert result["metadata"] == {"source": "C2"}
    assert "grounded_generation" not in result
