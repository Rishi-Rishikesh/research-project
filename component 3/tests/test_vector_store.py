import numpy as np
import pytest

from backend.retrieval.vector_store import InMemoryVectorStore


@pytest.fixture
def store():
    result = InMemoryVectorStore()
    result.add(
        [
            {"chunk_id": "a", "chunk_text": "first", "dataset_id": "d1", "modality": "text"},
            {"chunk_id": "b", "chunk_text": "second", "dataset_id": "d2", "modality": "text"},
            {"chunk_id": "c", "chunk_text": "third", "dataset_id": "d1", "modality": "image"},
        ],
        [[1, 0], [0, 1], [0.8, 0.6]],
    )
    return result


def test_empty_index_search():
    assert InMemoryVectorStore().search([1, 0]) == []


def test_cosine_ranking_and_scores(store):
    results = store.search([1, 0], top_k=2)
    assert [r["chunk_id"] for r in results] == ["a", "c"]
    assert results[0]["similarity"] == pytest.approx(1.0)
    assert results[1]["similarity"] == pytest.approx(0.8)


def test_metadata_filter_applied_before_top_k(store):
    results = store.search([1, 0], top_k=1, filters={"dataset_id": "d1", "modality": "image"})
    assert [r["chunk_id"] for r in results] == ["c"]


def test_top_k_and_chunk_metadata(store):
    results = store.search([0, 1], top_k=1)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "b"
    assert results[0]["chunk_text"] == "second"


def test_dimension_mismatch_and_invalid_inputs(store):
    with pytest.raises(ValueError, match="dimension mismatch"):
        store.search([1, 0, 0])
    with pytest.raises(ValueError, match="dimension mismatch"):
        store.add([{"chunk_id": "d"}], [[1, 0, 0]])
    with pytest.raises(ValueError):
        store.search([1, 0], top_k=0)


def test_add_embeddings_from_chunk_records():
    target = InMemoryVectorStore()
    target.add([{"chunk_id": "x", "embedding": [2, 0], "dataset_id": "D"}])
    assert target.search([1, 0])[0]["chunk_id"] == "x"
