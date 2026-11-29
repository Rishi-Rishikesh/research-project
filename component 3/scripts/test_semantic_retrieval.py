"""Seed idempotent fake-news examples and exercise PostgreSQL vector search.

Run from the repository root with DATABASE_URL configured:
    python -m scripts.test_semantic_retrieval

The six records are synthetic test fixtures (five text and one OCR-style image
record). They are kept in a clearly marked dataset and are never deleted.
"""

from __future__ import annotations

from uuid import uuid4

import numpy as np
from sqlalchemy import select

from backend.database.connection import database_url, make_engine, make_session_factory
from backend.database.models import Dataset
from backend.database.repository import TruthLensRepository
from backend.embeddings.embedder import BGEEmbedder


MARKER = "truthlens-semantic-retrieval-real-bge-demo-v1"
BASE_DATASET_ID = "truthlens-semantic-demo-v1"
EVIDENCE = [
    {
        "modality": "text",
        "evidence_type": "fact_check_summary",
        "text": (
            "Fact-check demonstration: A viral post says NASA confirmed the Sun will go dark for six minutes in 2027. "
            "This is false; the prediction confuses an ordinary solar eclipse, when the Moon briefly blocks the Sun "
            "from some locations, with the Sun itself going dark."
        ),
    },
    {
        "modality": "text",
        "evidence_type": "fact_check_summary",
        "text": (
            "Fact-check demonstration: Social posts claim garlic water or hot water cures COVID-19. These are "
            "unsupported home-remedy claims; neither drink is an established treatment or prevents infection, and "
            "the posts provide no credible clinical evidence."
        ),
    },
    {
        "modality": "text",
        "evidence_type": "fact_check_summary",
        "text": (
            "Fact-check demonstration: A widely shared image purports to show a shark swimming on a flooded city "
            "highway after a hurricane. The image is a fabricated viral photo composite, not a verified photograph "
            "from the claimed storm."
        ),
    },
    {
        "modality": "text",
        "evidence_type": "fact_check_summary",
        "text": (
            "Fact-check demonstration: A short election video is captioned as showing ballots being destroyed. "
            "The clip is taken out of context; the visible activity is routine handling of discarded sample "
            "materials, and the post supplies no evidence of real ballots being destroyed."
        ),
    },
    {
        "modality": "text",
        "evidence_type": "fact_check_summary",
        "text": (
            "Fact-check demonstration: A message claims a new banking rule will automatically erase everyone's "
            "mortgage debt next month. This is a recurring financial hoax; it cites no enacted law, official "
            "notice, or reliable source for debt cancellation."
        ),
    },
    {
        "modality": "image",
        "evidence_type": "ocr_summary",
        "text": (
            "Synthetic image fixture for modality-filter validation. OCR text on the mock viral graphic: "
            "BREAKING: secret cure confirmed. This demonstration record is not a real health notice or verified evidence."
        ),
    },
]
QUERIES = [
    "Will the Sun go dark for six minutes in 2027 according to NASA?",
    "Can garlic water or hot water cure COVID-19?",
    "Is the viral photograph of a shark swimming through a flooded highway real?",
]


def _owned_dataset(repo: TruthLensRepository) -> Dataset | None:
    return next(
        (
            dataset
            for dataset in repo.session.scalars(select(Dataset)).all()
            if (dataset.provenance or {}).get("semantic_test_key") == MARKER
        ),
        None,
    )


def main() -> None:
    embedder = BGEEmbedder()
    evidence_vectors = embedder.encode([item["text"] for item in EVIDENCE])
    query_vectors = embedder.encode(QUERIES)
    assert evidence_vectors.shape == (len(EVIDENCE), 768)
    assert np.allclose(np.linalg.norm(evidence_vectors, axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(query_vectors, axis=1), 1.0, atol=1e-4)
    print(f"Generated {len(EVIDENCE)} evidence and {len(QUERIES)} query vectors with {embedder.model_name}.")

    engine = make_engine(database_url())
    factory = make_session_factory(engine)
    try:
        with factory() as session:
            repo = TruthLensRepository(session)
            dataset = _owned_dataset(repo)
            if dataset is None:
                dataset_id = BASE_DATASET_ID
                if session.get(Dataset, dataset_id) is not None:
                    dataset_id = f"{BASE_DATASET_ID}-{uuid4().hex[:12]}"
                repo.save_dataset(dataset_id, "Synthetic semantic retrieval validation examples", {
                    "semantic_test_key": MARKER,
                    "description": "Synthetic, clearly labeled, idempotent retrieval test fixtures.",
                })
                print("Created marked validation dataset:", dataset_id)
            else:
                dataset_id = dataset.dataset_id
                print("Reusing marked validation dataset:", dataset_id)

            for index, (item, vector) in enumerate(zip(EVIDENCE, evidence_vectors), start=1):
                content_id = f"{dataset_id}-content-{index}"
                evidence_id = f"{dataset_id}-evidence-{index}"
                metadata = {"semantic_test_key": MARKER, "synthetic_demo": True}
                repo.save_content({
                    "content_id": content_id,
                    "dataset_id": dataset_id,
                    "input_source": "dataset",
                    "modality": item["modality"],
                    "content": item["text"],
                    "metadata": metadata,
                })
                repo.save_evidence({
                    "evidence_id": evidence_id,
                    "content_id": content_id,
                    "dataset_id": dataset_id,
                    "modality": item["modality"],
                    "evidence_type": item["evidence_type"],
                    "extracted_content": item["text"],
                    "processing_status": "succeeded",
                    "metadata": metadata,
                })
                repo.save_embedding(
                    f"{dataset_id}-embedding-{index}", evidence_id, embedder.model_name, vector
                )
            session.commit()
            print("Stored/upserted 5 text and 1 image/OCR evidence records; no records were deleted.")

            for query, query_vector in zip(QUERIES, query_vectors):
                results = repo.semantic_search(query_vector, top_k=5, dataset_id=dataset_id)
                distances = [item["cosine_distance"] for item in results]
                assert len(results) == 5, f"Expected Top-5 results for query {query!r}; got {len(results)}"
                assert distances == sorted(distances), "Cosine distances are not sorted in ascending order"
                print(f"\nQUERY: {query}\nTop-K=5; ascending distance: PASS")
                for rank, item in enumerate(results, start=1):
                    assert np.isclose(item["similarity"], 1.0 - item["cosine_distance"])
                    print(f"{rank}. evidence_id: {item['evidence_id']}")
                    print(f"   extracted_content: {item['extracted_content']}")
                    print(f"   cosine_distance: {item['cosine_distance']:.6f}")
                    print(f"   similarity: {item['similarity']:.6f}")

            dataset_results = repo.semantic_search(query_vectors[0], top_k=5, dataset_id=dataset_id)
            text_results = repo.semantic_search(
                query_vectors[0], top_k=5, dataset_id=dataset_id, modality="text"
            )
            image_results = repo.semantic_search(
                query_vectors[0], top_k=5, dataset_id=dataset_id, modality="image"
            )
            assert len(dataset_results) == 5 and all(x["dataset_id"] == dataset_id for x in dataset_results)
            assert len(text_results) == 5 and all(x["modality"] == "text" for x in text_results)
            assert len(image_results) == 1 and all(x["modality"] == "image" for x in image_results)
            print(
                f"\nFILTER CHECKS: PASS (dataset_id={dataset_id}; "
                f"modality=text returned {len(text_results)}; modality=image returned {len(image_results)})"
            )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
