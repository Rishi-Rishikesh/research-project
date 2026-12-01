"""Persistence operations independent of the embedding model."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.embeddings.embedder import DEFAULT_EMBEDDING_MODEL

from .models import ContentRecord, Dataset, EmbeddingRecord, EvidenceRecordModel


class TruthLensRepository:
    def __init__(self, session: Session):
        self.session = session

    def save_dataset(self, dataset_id: str, name: str, provenance: Mapping[str, Any] | None = None) -> Dataset:
        record = self.session.get(Dataset, dataset_id)
        if record is None:
            record = Dataset(dataset_id=dataset_id, name=name, provenance=dict(provenance or {}))
            self.session.add(record)
        else:
            record.name, record.provenance = name, dict(provenance or {})
        self.session.flush()
        return record

    def save_content(self, data: Mapping[str, Any]) -> ContentRecord:
        values = dict(data)
        if "metadata" in values:
            values["metadata_json"] = values.pop("metadata")
        record = self.session.get(ContentRecord, values["content_id"])
        if record is None:
            record = ContentRecord(**values)
            self.session.add(record)
        else:
            for key, value in values.items():
                setattr(record, key, value)
        self.session.flush()
        return record

    def save_evidence(self, data: Mapping[str, Any]) -> EvidenceRecordModel:
        values = dict(data)
        if "metadata" in values:
            values["metadata_json"] = values.pop("metadata")
        record = self.session.get(EvidenceRecordModel, values["evidence_id"])
        if record is None:
            record = EvidenceRecordModel(**values)
            self.session.add(record)
        else:
            for key, value in values.items():
                setattr(record, key, value)
        self.session.flush()
        return record

    def save_embedding(self, embedding_id: str, evidence_id: str, model_name: str, vector: Sequence[float]) -> EmbeddingRecord:
        values = np.asarray(vector, dtype=np.float32)
        if values.ndim != 1 or values.size != 768 or not np.isfinite(values).all():
            raise ValueError("BGE embeddings must be finite 768-dimensional vectors")
        norm = float(np.linalg.norm(values))
        if not np.isclose(norm, 1.0, atol=1e-4):
            raise ValueError("embedding must be normalized")
        record = self.session.get(EmbeddingRecord, embedding_id)
        if record is None:
            record = EmbeddingRecord(embedding_id=embedding_id, evidence_id=evidence_id,
                                     model_name=model_name, dimension=768, values=values.tolist())
            self.session.add(record)
        else:
            record.evidence_id, record.model_name, record.values = evidence_id, model_name, values.tolist()
        self.session.flush()
        return record

    def get_dataset(self, dataset_id: str):
        return self.session.get(Dataset, dataset_id)

    def list_datasets(self) -> list[dict[str, Any]]:
        """Return registered datasets with actual content counts."""
        rows = self.session.execute(
            select(Dataset, func.count(ContentRecord.content_id))
            .outerjoin(ContentRecord, ContentRecord.dataset_id == Dataset.dataset_id)
            .group_by(Dataset.dataset_id)
            .order_by(Dataset.created_at.desc(), Dataset.dataset_id)
        ).all()
        return [
            {
                "dataset_id": dataset.dataset_id,
                "name": dataset.name,
                "provenance": dict(dataset.provenance or {}),
                "created_at": dataset.created_at,
                "content_count": int(count),
            }
            for dataset, count in rows
        ]

    def list_dataset_content(
        self, dataset_id: str, *, limit: int = 100, offset: int = 0
    ) -> tuple[list[ContentRecord], int]:
        """Page through stored dataset posts in their original CSV row order."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer from 1 to 500")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        total = int(self.session.scalar(
            select(func.count(ContentRecord.content_id)).where(
                ContentRecord.dataset_id == dataset_id
            )
        ) or 0)
        records = list(self.session.scalars(
            select(ContentRecord)
            .where(ContentRecord.dataset_id == dataset_id)
            .order_by(ContentRecord.created_at, ContentRecord.content_id)
        ).all())
        records.sort(key=lambda item: (int((item.metadata_json or {}).get("csv_row", 0)), item.content_id))
        return records[offset:offset + limit], total

    def get_content(self, content_id: str):
        return self.session.get(ContentRecord, content_id)

    def get_evidence(self, evidence_id: str):
        return self.session.get(EvidenceRecordModel, evidence_id)

    def get_embedding(self, embedding_id: str):
        return self.session.get(EmbeddingRecord, embedding_id)

    def filter_evidence(self, *, dataset_id: str | None = None, modality: str | None = None):
        stmt = select(EvidenceRecordModel)
        if dataset_id is not None:
            stmt = stmt.where(EvidenceRecordModel.dataset_id == dataset_id)
        if modality is not None:
            stmt = stmt.where(EvidenceRecordModel.modality == modality)
        return list(self.session.scalars(stmt).all())

    def delete_stale_evidence(
        self,
        content_id: str,
        *,
        modality: str,
        retained_evidence_ids: Sequence[str],
    ) -> list[str]:
        """Delete obsolete evidence and vectors for one content/modality pair."""
        if not isinstance(content_id, str) or not content_id:
            raise ValueError("content_id must be a non-empty string")
        if not isinstance(modality, str) or not modality:
            raise ValueError("modality must be a non-empty string")

        stmt = select(EvidenceRecordModel.evidence_id).where(
            EvidenceRecordModel.content_id == content_id,
            EvidenceRecordModel.modality == modality,
        )
        retained_ids = tuple(retained_evidence_ids)
        if retained_ids:
            stmt = stmt.where(EvidenceRecordModel.evidence_id.not_in(retained_ids))
        stale_ids = list(self.session.scalars(stmt).all())
        if not stale_ids:
            return []

        self.session.execute(
            delete(EmbeddingRecord).where(EmbeddingRecord.evidence_id.in_(stale_ids))
        )
        self.session.execute(
            delete(EvidenceRecordModel).where(
                EvidenceRecordModel.evidence_id.in_(stale_ids)
            )
        )
        self.session.flush()
        return stale_ids

    def semantic_search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        *,
        dataset_id: str | None = None,
        modality: str | None = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        include_provenance: bool = False,
    ) -> list[dict[str, Any]]:
        """Find evidence by PostgreSQL pgvector cosine distance.

        The database performs ranking; this method only converts the returned
        distance to cosine similarity (1 - distance).
        """
        vector = np.asarray(query_embedding, dtype=np.float32)
        if vector.ndim != 1 or vector.size != 768 or not np.isfinite(vector).all():
            raise ValueError("query embedding must contain 768 finite values")
        if not np.isclose(float(np.linalg.norm(vector)), 1.0, atol=1e-4):
            raise ValueError("query embedding must be normalized")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(include_provenance, bool):
            raise TypeError("include_provenance must be a bool")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")

        distance = EmbeddingRecord.values.cosine_distance(vector.tolist()).label("cosine_distance")
        columns = [
            EvidenceRecordModel.evidence_id,
            EvidenceRecordModel.extracted_content,
            EvidenceRecordModel.modality,
            EvidenceRecordModel.dataset_id,
            distance,
        ]
        if include_provenance:
            columns.extend([
                EvidenceRecordModel.content_id,
                EvidenceRecordModel.evidence_type,
                EvidenceRecordModel.source_url,
                EvidenceRecordModel.media_path,
                EvidenceRecordModel.media_id,
                EvidenceRecordModel.frame_id,
                EvidenceRecordModel.timestamp,
                EvidenceRecordModel.processing_model,
                EvidenceRecordModel.processing_status,
                EvidenceRecordModel.metadata_json.label("metadata"),
            ])
        stmt = select(*columns).join(
            EmbeddingRecord, EmbeddingRecord.evidence_id == EvidenceRecordModel.evidence_id
        )
        if dataset_id is not None:
            stmt = stmt.where(EvidenceRecordModel.dataset_id == dataset_id)
        if modality is not None:
            stmt = stmt.where(EvidenceRecordModel.modality == modality)
        stmt = stmt.where(EmbeddingRecord.model_name == model_name)
        stmt = stmt.order_by(distance).limit(top_k)

        rows = self.session.execute(stmt).mappings().all()
        results = []
        for row in rows:
            result = {
                "evidence_id": row["evidence_id"],
                "extracted_content": row["extracted_content"],
                "modality": row["modality"],
                "dataset_id": row["dataset_id"],
                "cosine_distance": float(row["cosine_distance"]),
                "similarity": 1.0 - float(row["cosine_distance"]),
            }
            if include_provenance:
                result.update({
                    "content_id": row["content_id"],
                    "evidence_type": row["evidence_type"],
                    "source_url": row["source_url"],
                    "media_path": row["media_path"],
                    "media_id": row["media_id"],
                    "frame_id": row["frame_id"],
                    "timestamp": row["timestamp"],
                    "processing_model": row["processing_model"],
                    "processing_status": row["processing_status"],
                    "metadata": row["metadata"],
                    "distance": float(row["cosine_distance"]),
                })
            results.append(result)
        return results
