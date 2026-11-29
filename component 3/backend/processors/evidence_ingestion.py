"""Shared helpers for embedding and identifying persisted evidence."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from sqlalchemy.orm import Session

from backend.embeddings.embedder import BGEEmbedder
from backend.schemas import EvidenceRecord


EMBEDDING_DIMENSION = 768


@contextmanager
def evidence_write_transaction(session: Session) -> Iterator[None]:
    """Use an operation transaction or a savepoint inside the caller's one."""
    if session.in_transaction():
        # Python's sqlite3 legacy transaction mode does not BEGIN for SELECT
        # (or for a virtual Session.begin()). A SAVEPOINT released before the
        # first real BEGIN can otherwise commit independently of the caller's
        # later rollback, so establish the outer SQLite transaction first.
        connection = session.connection()
        if connection.dialect.name == "sqlite":
            driver_connection = connection.connection.driver_connection
            if not driver_connection.in_transaction:
                connection.exec_driver_sql("BEGIN")
        transaction = session.begin_nested()
    else:
        transaction = session.begin()
    with transaction:
        yield


def embedding_id_for_evidence(evidence_id: str) -> str:
    """Return the stable database ID used for an evidence embedding."""
    return f"embedding_{uuid5(NAMESPACE_URL, f'truthlens:embedding\0{evidence_id}').hex}"


def encode_evidence_records(
    evidence_records: Sequence[EvidenceRecord], embedder: BGEEmbedder
) -> tuple[list[EvidenceRecord], np.ndarray]:
    """Encode nonempty evidence and validate normalized BGE vector shape."""
    nonempty = [
        record for record in evidence_records
        if isinstance(record.extracted_content, str) and record.extracted_content.strip()
    ]
    if not nonempty:
        return [], np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

    vectors = np.asarray(
        embedder.encode([record.extracted_content for record in nonempty]),
        dtype=np.float32,
    )
    expected_shape = (len(nonempty), EMBEDDING_DIMENSION)
    if vectors.shape != expected_shape:
        raise ValueError(
            f"BGE embedder must return shape {expected_shape}; got {vectors.shape}"
        )
    if not np.isfinite(vectors).all():
        raise ValueError("BGE embedder returned non-finite embedding values")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0) or not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("BGE embedder must return non-zero normalized vectors")
    return nonempty, vectors
