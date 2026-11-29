"""Transactional persistence and embedding for M6.4 image evidence bundles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from backend.database.models import ContentRecord, EmbeddingRecord, EvidenceRecordModel
from backend.database.repository import TruthLensRepository
from backend.embeddings.embedder import BGEEmbedder, get_default_embedder
from backend.processors.evidence_ingestion import (
    EMBEDDING_DIMENSION as EVIDENCE_EMBEDDING_DIMENSION,
    evidence_write_transaction,
    embedding_id_for_evidence,
    encode_evidence_records,
)
from backend.processors.image_evidence_builder import ImageEvidenceBundle
from backend.schemas import C3Input, EvidenceRecord


@dataclass(frozen=True, slots=True)
class ImageIngestionResult:
    """Persisted rows corresponding to one M6.4 image evidence bundle."""

    content_record: ContentRecord
    evidence_records: list[EvidenceRecordModel]
    embedding_records: list[EmbeddingRecord]


class ImageIngestionService:
    """Embed textual image evidence and save it through the shared repository.

    This service owns its transaction when the session is idle and uses a
    savepoint inside a caller-managed transaction. Content, evidence, and
    embedding rows are persisted atomically.
    """

    EMBEDDING_DIMENSION = EVIDENCE_EMBEDDING_DIMENSION

    def __init__(self, session: Session, embedder: BGEEmbedder | None = None):
        self.session = session
        self.repository = TruthLensRepository(session)
        self.embedder = embedder if embedder is not None else get_default_embedder()

    @staticmethod
    def _validate_bundle(bundle: ImageEvidenceBundle) -> None:
        if not isinstance(bundle, ImageEvidenceBundle):
            raise TypeError("bundle must be an ImageEvidenceBundle from ImageEvidenceBuilder")
        if not isinstance(bundle.content_record, C3Input):
            raise TypeError("bundle.content_record must be a C3Input")
        if not isinstance(bundle.evidence_records, list):
            raise TypeError("bundle.evidence_records must be a list")
        seen_ids: set[str] = set()
        for evidence in bundle.evidence_records:
            if not isinstance(evidence, EvidenceRecord):
                raise TypeError("each evidence record must be an EvidenceRecord")
            if evidence.content_id != bundle.content_record.content_id:
                raise ValueError("evidence content_id must match the shared image content_id")
            if evidence.evidence_id in seen_ids:
                raise ValueError("evidence IDs must be unique within an image bundle")
            seen_ids.add(evidence.evidence_id)

    def ingest(self, bundle: ImageEvidenceBundle) -> ImageIngestionResult:
        """Persist one shared content record and its separate evidence/embeddings."""
        self._validate_bundle(bundle)
        embedded_evidence, vectors = encode_evidence_records(
            bundle.evidence_records, self.embedder
        )
        vector_by_evidence_id = {
            evidence.evidence_id: vector
            for evidence, vector in zip(embedded_evidence, vectors)
        }

        content_record: ContentRecord
        saved_evidence: list[EvidenceRecordModel] = []
        saved_embeddings: list[EmbeddingRecord] = []
        with evidence_write_transaction(self.session):
            # C3Input is the validated common content shape. Its model_dump()
            # matches repository.save_content(), including the metadata alias.
            content_record = self.repository.save_content(
                bundle.content_record.model_dump(mode="python")
            )

            for evidence in bundle.evidence_records:
                # The schema includes embedding_id for downstream use, while
                # EvidenceRecordModel has no corresponding database column.
                evidence_data: dict[str, Any] = evidence.model_dump(
                    mode="python", exclude={"embedding_id"}
                )
                saved_evidence.append(self.repository.save_evidence(evidence_data))

                vector = vector_by_evidence_id.get(evidence.evidence_id)
                if vector is None:
                    # Empty/whitespace evidence is retained as an evidence row
                    # but is never sent to the embedder or stored as a vector.
                    continue
                saved_embeddings.append(self.repository.save_embedding(
                    embedding_id_for_evidence(evidence.evidence_id),
                    evidence.evidence_id,
                    self.embedder.model_name,
                    vector,
                ))

        return ImageIngestionResult(content_record, saved_evidence, saved_embeddings)
