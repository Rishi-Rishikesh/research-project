"""Lazy, normalized sentence-transformer embeddings with chunk provenance."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from threading import Lock
from typing import Any

import numpy as np


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"


class BGEEmbedder:
    MODEL_NAME = DEFAULT_EMBEDDING_MODEL

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None, model: Any = None):
        self.model_name = model_name
        self.device = device or self._default_device()
        self._model = model
        self._model_lock = Lock()

    @staticmethod
    def _default_device() -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except (ImportError, RuntimeError):
            return "cpu"

    def _get_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer
                    self._model = SentenceTransformer(
                        self.model_name, device=self.device
                    )
        return self._model

    @staticmethod
    def _validate_texts(texts: Iterable[str]) -> list[str]:
        if isinstance(texts, str):
            texts = [texts]
        try:
            result = list(texts)
        except TypeError as exc:
            raise TypeError("texts must be a string or iterable of strings") from exc
        if not result:
            raise ValueError("at least one text is required")
        if any(not isinstance(text, str) for text in result):
            raise TypeError("every item must be a string")
        if any(not text.strip() for text in result):
            raise ValueError("texts must not be empty or whitespace-only")
        return result

    def encode(self, texts: str | Iterable[str], *, batch_size: int = 32) -> np.ndarray:
        values = self._validate_texts(texts)
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        vectors = self._get_model().encode(
            values, batch_size=batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or vectors.shape[0] != len(values):
            raise ValueError("model returned embeddings with an unexpected shape")
        if not np.isfinite(vectors).all():
            raise ValueError("model returned non-finite embedding values")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("model returned a zero-length embedding")
        return vectors / norms

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode(text)[0]

    def embed_chunks(self, chunks: Iterable[Mapping[str, Any]], *, batch_size: int = 32) -> list[dict[str, Any]]:
        items = list(chunks)
        if not items:
            return []
        for item in items:
            if not isinstance(item, Mapping) or not isinstance(item.get("chunk_text"), str):
                raise TypeError("each chunk must be a mapping with string chunk_text")
            if not item.get("chunk_id"):
                raise ValueError("each chunk must have a non-empty chunk_id")
        vectors = self.encode([item["chunk_text"] for item in items], batch_size=batch_size)
        return [{**dict(item), "embedding": vector} for item, vector in zip(items, vectors)]


@lru_cache(maxsize=1)
def get_default_embedder() -> BGEEmbedder:
    """Return the shared lazy default embedder for ingestion and retrieval."""
    return BGEEmbedder()
