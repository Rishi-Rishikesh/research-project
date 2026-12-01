"""Resolve historical citations from assistant-turn evidence snapshots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from backend.schemas import CitationResolution, ResolvedCitation

from .service import ConversationService


class CitationResolutionService:
    """Resolve references without consulting live retrieval or evidence rows.

    Both the conversation ID and assistant turn ID are required so the lookup
    cannot cross conversation boundaries. Snapshots remain authoritative even
    if the underlying evidence record is later edited or removed.
    """

    def __init__(self, conversations: ConversationService) -> None:
        self.conversations = conversations

    def resolve(
        self,
        conversation_id: str,
        assistant_turn_id: str,
        citation_ids: Sequence[str] | None = None,
    ) -> CitationResolution:
        """Resolve the requested IDs in their original assistant-turn order.

        If ``citation_ids`` is omitted, all evidence IDs associated with the
        assistant turn are resolved. Invalid IDs are reported with
        ``invalid_reference``; IDs associated with the answer but missing a
        snapshot are reported with ``missing_snapshot``.
        """
        if citation_ids is not None:
            if isinstance(citation_ids, (str, bytes)) or not isinstance(citation_ids, Sequence):
                raise ValueError("citation_ids must be a sequence of evidence ID strings")
            if any(not isinstance(item, str) or not item.strip() for item in citation_ids):
                raise ValueError("citation IDs must be non-empty strings")

        conversation = self.conversations.get_conversation(conversation_id)
        if not isinstance(assistant_turn_id, str) or not assistant_turn_id.strip():
            return CitationResolution(
                assistant_turn_id=assistant_turn_id if isinstance(assistant_turn_id, str) else "",
                conversation_id=conversation_id,
                resolution_status="invalid_turn",
                citations=[],
            )
        turn = self.conversations.get_turn(conversation_id, assistant_turn_id)
        if turn is None or turn.role != "assistant":
            return CitationResolution(
                assistant_turn_id=assistant_turn_id,
                conversation_id=conversation_id,
                resolution_status="invalid_turn",
                citations=[],
            )

        # Failed, pending, and abstained responses have no supported citations
        # to display even when a context snapshot was retained for auditing.
        if turn.generation_status != "succeeded":
            return CitationResolution(
                assistant_turn_id=assistant_turn_id,
                conversation_id=conversation_id,
                generation_status=turn.generation_status,
                resolution_status="not_citable",
                citations=[],
            )

        associated = list(dict.fromkeys(turn.evidence_ids))
        requested = associated if citation_ids is None else list(dict.fromkeys(citation_ids))
        requested_set = set(requested)
        ordered_associated = [item for item in associated if item in requested_set]
        invalid_requested = [item for item in requested if item not in set(associated)]

        snapshots: dict[str, Mapping[str, Any]] = {}
        for snapshot in turn.evidence_snapshot:
            evidence_id = snapshot.get("evidence_id")
            if isinstance(evidence_id, str) and evidence_id in requested_set:
                snapshots.setdefault(evidence_id, snapshot)

        citations: list[ResolvedCitation] = []
        for evidence_id in ordered_associated:
            snapshot = snapshots.get(evidence_id)
            if snapshot is None:
                citations.append(ResolvedCitation(
                    evidence_id=evidence_id,
                    citation_status="missing_snapshot",
                ))
                continue
            if (
                conversation.dataset_id is not None
                and snapshot.get("dataset_id") != conversation.dataset_id
            ):
                citations.append(ResolvedCitation(
                    evidence_id=evidence_id,
                    citation_status="invalid_reference",
                ))
                continue
            citations.append(self._from_snapshot(evidence_id, snapshot))

        citations.extend(
            ResolvedCitation(
                evidence_id=evidence_id,
                citation_status="invalid_reference",
            )
            for evidence_id in invalid_requested
        )
        status = (
            "partial"
            if any(item.citation_status != "resolved" for item in citations)
            else "resolved"
        )
        return CitationResolution(
            assistant_turn_id=assistant_turn_id,
            conversation_id=conversation_id,
            generation_status=turn.generation_status,
            resolution_status=status,
            citations=citations,
        )

    @classmethod
    def _from_snapshot(
        cls, evidence_id: str, snapshot: Mapping[str, Any]
    ) -> ResolvedCitation:
        metadata = snapshot.get("metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        nested_source = metadata.get("source")
        nested_source = nested_source if isinstance(nested_source, Mapping) else {}
        source_identifier = cls._string(snapshot.get("source_identifier")) or cls._string(
            snapshot.get("source_reference")
        )
        if source_identifier is None:
            source_identifier = cls._string(metadata.get("source_identifier")) or cls._string(
                metadata.get("source_reference")
            )
        if source_identifier is None:
            source_identifier = cls._string(metadata.get("source"))
        source_identifier = source_identifier or cls._string(nested_source.get("document_reference"))
        source_name = (
            cls._string(snapshot.get("source_name"))
            or cls._string(metadata.get("source_name"))
            or cls._string(metadata.get("publisher"))
            or cls._string(nested_source.get("name"))
        )
        source_url = (
            cls._string(snapshot.get("source_url"))
            or cls._string(metadata.get("source_url"))
            or cls._string(nested_source.get("url"))
        )
        extraction_method = cls._string(snapshot.get("extraction_method")) or cls._string(
            metadata.get("extraction_method")
        )
        evidence_excerpt = cls._string(snapshot.get("extracted_content"))

        provenance_keys = (
            "content_id", "evidence_type", "modality", "processing_model",
            "processing_status", "media_path", "media_id", "frame_id",
            "timestamp", "similarity", "distance", "reranking_score",
        )
        provenance = {
            key: snapshot[key] for key in provenance_keys if key in snapshot
        }
        if metadata:
            provenance["metadata"] = dict(metadata)
        if source_identifier is not None:
            provenance["source_identifier"] = source_identifier

        return ResolvedCitation(
            evidence_id=evidence_id,
            source_identifier=source_identifier,
            source_name=source_name,
            source_url=source_url,
            evidence_excerpt=evidence_excerpt,
            provenance=provenance,
            extraction_method=extraction_method,
            processing_model=cls._string(snapshot.get("processing_model")),
            dataset_id=cls._string(snapshot.get("dataset_id")),
            citation_status="resolved",
        )

    @staticmethod
    def _string(value: Any) -> str | None:
        return value.strip() if isinstance(value, str) and value.strip() else None
