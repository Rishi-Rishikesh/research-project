"""Transactional embedding and persistence for source-text evidence."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy.orm import Session

from backend.database.models import ContentRecord, EmbeddingRecord, EvidenceRecordModel
from backend.database.repository import TruthLensRepository
from backend.embeddings.embedder import BGEEmbedder, get_default_embedder
from backend.processors.evidence_ingestion import (
    evidence_write_transaction,
    embedding_id_for_evidence,
    encode_evidence_records,
)
from backend.processors.text_processor import process_text_input
from backend.schemas import C3Input, EvidenceRecord


@dataclass(frozen=True, slots=True)
class TextIngestionResult:
    """Persisted source content, text chunks, and their embeddings."""

    content_record: ContentRecord
    evidence_records: list[EvidenceRecordModel]
    embedding_records: list[EmbeddingRecord]


class TextIngestionService:
    """Chunk, embed, and persist a text C3 input using the shared repository.

    The service owns its transaction when the session is idle and uses a
    savepoint when called inside a caller-managed transaction. Source text and
    any prediction or ground-truth labels remain on the content row; only
    source text chunks become searchable evidence.
    """

    def __init__(self, session: Session, embedder: BGEEmbedder | None = None):
        self.session = session
        self.repository = TruthLensRepository(session)
        self.embedder = embedder if embedder is not None else get_default_embedder()

    @staticmethod
    def _evidence_id(chunk_id: str) -> str:
        return f"text_{uuid5(NAMESPACE_URL, f'truthlens:text-evidence\0{chunk_id}').hex}"

    def ingest(
        self,
        item: C3Input,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
    ) -> TextIngestionResult:
        """Persist one source record and deterministic text-chunk evidence."""
        if not isinstance(item, C3Input):
            raise TypeError("item must be a C3Input")
        if item.modality != "text":
            raise ValueError("TextIngestionService accepts text modality only")
        if not isinstance(item.content, str) or not item.content.strip():
            raise ValueError("text input must contain non-empty source content")

        chunks = process_text_input(
            item, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        evidence = [
            EvidenceRecord(
                evidence_id=self._evidence_id(chunk["chunk_id"]),
                content_id=item.content_id,
                dataset_id=item.dataset_id,
                modality="text",
                evidence_type="text",
                extracted_content=chunk["chunk_text"],
                source_url=item.source_url,
                processing_status="succeeded",
                metadata={
                    **chunk["metadata"],
                    "chunk_id": chunk["chunk_id"],
                    "chunk_index": chunk["chunk_index"],
                },
            )
            for chunk in chunks
        ]
        embedded_evidence, vectors = encode_evidence_records(evidence, self.embedder)
        vector_by_evidence_id = {
            record.evidence_id: vector
            for record, vector in zip(embedded_evidence, vectors)
        }

        saved_evidence: list[EvidenceRecordModel] = []
        saved_embeddings: list[EmbeddingRecord] = []
        with evidence_write_transaction(self.session):
            content_record = self.repository.save_content(item.model_dump(mode="python"))
            for record in evidence:
                saved_evidence.append(
                    self.repository.save_evidence(
                        record.model_dump(mode="python", exclude={"embedding_id"})
                    )
                )
                vector = vector_by_evidence_id.get(record.evidence_id)
                if vector is not None:
                    saved_embeddings.append(
                        self.repository.save_embedding(
                            embedding_id_for_evidence(record.evidence_id),
                            record.evidence_id,
                            self.embedder.model_name,
                            vector,
                        )
                    )
            self.repository.delete_stale_evidence(
                item.content_id,
                modality="text",
                retained_evidence_ids=[record.evidence_id for record in evidence],
            )

        return TextIngestionResult(
            content_record, saved_evidence, saved_embeddings
        )
