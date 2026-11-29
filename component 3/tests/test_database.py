import numpy as np
import pytest
from unittest.mock import Mock
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database.models import Base
from backend.database.repository import TruthLensRepository


@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory() as value:
        yield value
    engine.dispose()


def seed(repo):
    repo.save_dataset("D1", "Dataset one")
    repo.save_content({"content_id": "C1", "dataset_id": "D1", "input_source": "dataset",
                       "modality": "text", "content": "claim", "ground_truth": "false",
                       "prediction": "Real", "metadata": {"split": "test"}})
    repo.save_content({"content_id": "C2", "dataset_id": "D1", "input_source": "dataset",
                       "modality": "image", "media_path": "a.png", "ground_truth": "true"})
    repo.save_evidence({"evidence_id": "E1", "content_id": "C1", "dataset_id": "D1",
                        "modality": "text", "evidence_type": "text", "extracted_content": "passage",
                        "processing_status": "succeeded", "metadata": {"origin": "article"}})
    repo.save_evidence({"evidence_id": "E2", "content_id": "C2", "dataset_id": "D1",
                        "modality": "image", "evidence_type": "ocr", "extracted_content": "visible text",
                        "processing_status": "succeeded"})


def test_persist_retrieve_ids_metadata_and_label_separation(session):
    repo = TruthLensRepository(session)
    seed(repo)
    session.commit()
    session.close()
    reopened = sessionmaker(session.get_bind(), expire_on_commit=False)()
    try:
        repo = TruthLensRepository(reopened)
        content = repo.get_content("C1")
        assert content.ground_truth == "false"
        assert content.prediction == "Real"
        assert content.metadata_json == {"split": "test"}
        assert repo.get_dataset("D1").name == "Dataset one"
        assert repo.get_evidence("E1").extracted_content == "passage"
    finally:
        reopened.close()


def test_evidence_filters_dataset_and_modality(session):
    repo = TruthLensRepository(session)
    seed(repo)
    assert [r.evidence_id for r in repo.filter_evidence(dataset_id="D1", modality="image")] == ["E2"]


def test_embedding_normalization_dimension_and_round_trip(session):
    repo = TruthLensRepository(session)
    seed(repo)
    vector = np.zeros(768, dtype=np.float32)
    vector[0] = 1
    repo.save_embedding("EM1", "E1", "BAAI/bge-base-en-v1.5", vector)
    session.commit()
    assert repo.get_embedding("EM1").dimension == 768
    with pytest.raises(ValueError, match="normalized"):
        repo.save_embedding("EM2", "E1", "model", np.ones(768))
    with pytest.raises(ValueError, match="768"):
        repo.save_embedding("EM3", "E1", "model", [1.0, 0.0])


def test_semantic_search_maps_results_and_builds_filtered_sql():
    session = Mock()
    session.execute.return_value.mappings.return_value.all.return_value = [
        {"evidence_id": "E1", "extracted_content": "matching text", "modality": "text",
         "dataset_id": "D1", "cosine_distance": 0.125}
    ]
    repo = TruthLensRepository(session)

    results = repo.semantic_search(
        [1.0] + [0.0] * 767, top_k=3, dataset_id="D1", modality="text",
        model_name="BAAI/bge-base-en-v1.5",
    )

    assert results == [{
        "evidence_id": "E1", "extracted_content": "matching text", "modality": "text",
        "dataset_id": "D1", "cosine_distance": 0.125, "similarity": 0.875,
    }]
    stmt = session.execute.call_args.args[0]
    sql = str(stmt.compile(dialect=__import__("sqlalchemy.dialects.postgresql", fromlist=["dialect"]).dialect()))
    compiled = stmt.compile(
        dialect=__import__("sqlalchemy.dialects.postgresql", fromlist=["dialect"]).dialect()
    )
    assert "<=>" in sql
    assert "JOIN embeddings" in sql
    assert "evidence_records.dataset_id" in sql and "evidence_records.modality" in sql
    assert "embeddings.model_name" in sql
    assert "BAAI/bge-base-en-v1.5" in compiled.params.values()
    assert "LIMIT" in sql


def test_semantic_search_can_include_provenance_without_changing_default_shape():
    session = Mock()
    session.execute.return_value.mappings.return_value.all.return_value = [{
        "evidence_id": "EV-IMAGE",
        "extracted_content": "A person holding a sign",
        "modality": "image",
        "dataset_id": "D1",
        "cosine_distance": 0.09,
        "evidence_type": "visual_description",
        "processing_model": "florence-community/Florence-2-base",
        "metadata": {"is_ai_generated": True, "is_verified": False},
        "content_id": "C1",
        "source_url": "https://source.test/image",
        "media_path": "image.png",
        "media_id": "M1",
        "frame_id": None,
        "timestamp": None,
        "processing_status": "succeeded",
    }]
    repo = TruthLensRepository(session)
    query_vector = [1.0] + [0.0] * 767

    result = repo.semantic_search(query_vector, include_provenance=True)

    assert result == [{
        "evidence_id": "EV-IMAGE",
        "extracted_content": "A person holding a sign",
        "modality": "image",
        "dataset_id": "D1",
        "cosine_distance": 0.09,
        "similarity": 0.91,
        "evidence_type": "visual_description",
        "content_id": "C1",
        "source_url": "https://source.test/image",
        "media_path": "image.png",
        "media_id": "M1",
        "frame_id": None,
        "timestamp": None,
        "processing_model": "florence-community/Florence-2-base",
        "processing_status": "succeeded",
        "metadata": {"is_ai_generated": True, "is_verified": False},
        "distance": 0.09,
    }]
    sql = str(session.execute.call_args.args[0].compile(
        dialect=__import__("sqlalchemy.dialects.postgresql", fromlist=["dialect"]).dialect()
    ))
    assert "evidence_records.evidence_type" in sql
    assert "evidence_records.processing_model" in sql
    assert "evidence_records.metadata" in sql
    assert "evidence_records.content_id" in sql
    assert "evidence_records.processing_status" in sql


def test_semantic_search_preserves_available_and_missing_provenance_fields():
    session = Mock()
    session.execute.return_value.mappings.return_value.all.return_value = [{
        "evidence_id": "EV-FRAME",
        "content_id": "C-FRAME",
        "dataset_id": "D-FRAME",
        "modality": "video",
        "evidence_type": "visual_description",
        "extracted_content": "A person near a sign",
        "source_url": None,
        "media_path": "clip.mp4",
        "media_id": "media-1",
        "frame_id": "frame-3",
        "timestamp": 2.5,
        "processing_model": "Florence-2",
        "processing_status": "succeeded",
        "metadata": {"is_ai_generated": True, "is_verified": False},
        "cosine_distance": 0.2,
    }]

    result = TruthLensRepository(session).semantic_search(
        [1.0] + [0.0] * 767,
        model_name="BAAI/bge-base-en-v1.5",
        include_provenance=True,
    )[0]

    assert result["evidence_id"] == "EV-FRAME"
    assert result["content_id"] == "C-FRAME"
    assert result["dataset_id"] == "D-FRAME"
    assert result["modality"] == "video"
    assert result["evidence_type"] == "visual_description"
    assert result["extracted_content"] == "A person near a sign"
    assert result["source_url"] is None
    assert result["media_path"] == "clip.mp4"
    assert result["media_id"] == "media-1"
    assert result["frame_id"] == "frame-3"
    assert result["timestamp"] == 2.5
    assert result["processing_model"] == "Florence-2"
    assert result["processing_status"] == "succeeded"
    assert result["metadata"] == {"is_ai_generated": True, "is_verified": False}


def test_semantic_search_rejects_missing_embedding_model_name():
    repo = TruthLensRepository(Mock())
    with pytest.raises(ValueError, match="model_name"):
        repo.semantic_search([1.0] + [0.0] * 767, model_name=" ")


def test_semantic_search_provenance_flag_must_be_boolean():
    repo = TruthLensRepository(Mock())
    with pytest.raises(TypeError, match="include_provenance"):
        repo.semantic_search([1.0] + [0.0] * 767, include_provenance=1)


@pytest.mark.parametrize("vector", [
    [1.0, 0.0],
    [float("nan")] + [0.0] * 767,
    [0.0] * 768,
])
def test_semantic_search_rejects_invalid_query_vectors(vector):
    repo = TruthLensRepository(Mock())
    with pytest.raises(ValueError):
        repo.semantic_search(vector)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_semantic_search_rejects_invalid_top_k(top_k):
    repo = TruthLensRepository(Mock())
    with pytest.raises(ValueError, match="top_k"):
        repo.semantic_search([1.0] + [0.0] * 767, top_k=top_k)
