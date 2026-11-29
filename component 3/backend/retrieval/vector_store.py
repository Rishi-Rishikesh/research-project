"""Backend-independent in-memory cosine similarity vector store."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


class InMemoryVectorStore:
    def __init__(self):
        self._vectors: list[np.ndarray] = []
        self._records: list[dict[str, Any]] = []
        self._dimension: int | None = None

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def add(self, chunks: Sequence[Mapping[str, Any]], embeddings: Any | None = None) -> None:
        items = list(chunks)
        if not items:
            return
        if embeddings is None:
            if any("embedding" not in item for item in items):
                raise ValueError("embeddings are required, or each chunk must contain one")
            vectors = np.asarray([item["embedding"] for item in items], dtype=np.float32)
        else:
            vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim == 1 and len(items) == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or vectors.shape[0] != len(items) or vectors.shape[1] == 0:
            raise ValueError("embeddings must be a 2D matrix with one row per chunk")
        if not np.isfinite(vectors).all():
            raise ValueError("embeddings must contain only finite values")
        if self._dimension is not None and vectors.shape[1] != self._dimension:
            raise ValueError(f"embedding dimension mismatch: expected {self._dimension}, got {vectors.shape[1]}")
        ids = [item.get("chunk_id") for item in items]
        if any(not isinstance(cid, str) or not cid for cid in ids):
            raise ValueError("each chunk requires a non-empty chunk_id")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("embeddings must not be zero vectors")
        normalized = vectors / norms
        if self._dimension is None:
            self._dimension = vectors.shape[1]
        self._vectors.extend(normalized)
        self._records.extend({k: v for k, v in item.items() if k != "embedding"} for item in items)

    def search(self, query_embedding: Any, *, top_k: int = 5, filters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim != 1 or query.size == 0:
            raise ValueError("query_embedding must be a non-empty 1D vector")
        if not np.isfinite(query).all():
            raise ValueError("query_embedding must contain only finite values")
        if not self._records:
            return []
        if query.size != self._dimension:
            raise ValueError(f"query dimension mismatch: expected {self._dimension}, got {query.size}")
        norm = np.linalg.norm(query)
        if norm == 0:
            raise ValueError("query_embedding must not be a zero vector")
        query = query / norm
        filters = dict(filters or {})
        candidates = [i for i, record in enumerate(self._records)
                      if all(record.get(key) == value for key, value in filters.items())]
        if not candidates:
            return []
        scores = np.asarray([np.dot(self._vectors[i], query) for i in candidates])
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [{**self._records[candidates[pos]], "similarity": float(scores[pos])} for pos in order]

    def __len__(self) -> int:
        return len(self._records)
