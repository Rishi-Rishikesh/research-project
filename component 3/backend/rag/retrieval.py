"""Text-query retrieval over text and image-derived evidence in PostgreSQL."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from backend.database.connection import database_url, make_engine, make_session_factory
from backend.database.repository import TruthLensRepository
from backend.embeddings.embedder import BGEEmbedder, get_default_embedder
from backend.rag.deduplication import deduplicate_evidence
from backend.rag.reranker import EvidenceScorer, rerank_evidence


ModalityFilter = Literal["text", "image"] | None


class QueryEmbeddingError(RuntimeError):
    """The text query could not be converted to a valid BGE vector."""


class EvidenceRetrievalError(RuntimeError):
    """PostgreSQL evidence retrieval failed."""


def retrieve_evidence(
    query: str,
    top_k: int = 5,
    modality: ModalityFilter = None,
    *,
    dataset_id: str | None = None,
    embedder: BGEEmbedder | None = None,
    rerank: bool = False,
    scorer: EvidenceScorer | None = None,
    deduplicate: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve semantically similar evidence for a nonempty textual query.

    With no modality filter, results may include text evidence and text derived
    from images, such as OCR and AI-generated visual descriptions. This embeds
    only ``query``; media paths and image bytes are never accepted as queries.
    Returned rows include evidence and source provenance. Similarity and
    distance describe vector relevance only; they are not truth probabilities.
    A caller may inject an embedder; otherwise the lazy default instance is
    reused across retrieval calls.
    Reranking is opt-in for backward compatibility. When enabled, a
    dependency-free BM25 scorer reorders the retrieved candidates and adds a
    separate ``reranking_score`` while retaining vector similarity.
    Exact duplicate removal is also opt-in and runs after optional reranking.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty textual query")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if modality not in (None, "text", "image"):
        raise ValueError("modality must be None, 'text', or 'image'")
    if dataset_id is not None and (not isinstance(dataset_id, str) or not dataset_id.strip()):
        raise ValueError("dataset_id must be a non-empty string or None")
    if not isinstance(rerank, bool):
        raise TypeError("rerank must be a bool")
    if not isinstance(deduplicate, bool):
        raise TypeError("deduplicate must be a bool")

    try:
        selected_embedder = (
            embedder if embedder is not None else get_default_embedder()
        )
        vector = np.asarray(
            selected_embedder.encode_one(query.strip()), dtype=np.float32
        )
        if vector.shape != (768,) or not np.isfinite(vector).all():
            raise ValueError("embedder must return a finite 768-dimensional vector")
        norm = float(np.linalg.norm(vector))
        if norm == 0 or not np.isclose(norm, 1.0, atol=1e-4):
            raise ValueError("embedder must return a normalized query vector")
    except Exception as exc:
        raise QueryEmbeddingError(f"could not embed retrieval query: {exc}") from exc

    engine = None
    try:
        engine = make_engine(database_url())
        factory = make_session_factory(engine)
        with factory() as session:
            search_options = {
                "top_k": top_k,
                "modality": modality,
                "model_name": selected_embedder.model_name,
                "include_provenance": True,
            }
            # Omitting dataset_id preserves the established unscoped behavior.
            if dataset_id is not None:
                search_options["dataset_id"] = dataset_id
            results = TruthLensRepository(session).semantic_search(vector, **search_options)
            if rerank:
                results = rerank_evidence(query, results, scorer=scorer)
            if deduplicate:
                results = deduplicate_evidence(results)
            return results
    except Exception as exc:
        raise EvidenceRetrievalError(f"could not retrieve evidence from the database: {exc}") from exc
    finally:
        if engine is not None:
            engine.dispose()
