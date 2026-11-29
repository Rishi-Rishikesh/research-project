"""Conservative, retrieval-only removal of exact duplicate evidence."""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any


_LINEAGE_FIELDS = (
    "evidence_id",
    "content_id",
    "dataset_id",
    "modality",
    "evidence_type",
    "source_url",
    "source_reference",
    "media_path",
    "media_id",
    "frame_id",
    "timestamp",
    "processing_model",
    "processing_status",
    "similarity",
    "distance",
    "cosine_distance",
    "reranking_score",
)


def _nonblank_string(record: Mapping[str, Any], key: str) -> str | None:
    value = record.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _normalized_text(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    canonical = unicodedata.normalize("NFC", value)
    return " ".join(canonical.split())


def _json_value(value: Any) -> Any:
    """Copy a JSON value into deterministic, finite, plain Python data."""
    return json.loads(json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ))


def _lineage_entry(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return the available, JSON-safe source and ranking provenance."""
    entry: dict[str, Any] = {}
    for key in _LINEAGE_FIELDS:
        if key not in record:
            continue
        value = record[key]
        try:
            entry[key] = _json_value(value)
        except (TypeError, ValueError, OverflowError, RecursionError):
            # Other safe attribution fields remain useful if one optional value
            # came from a malformed caller rather than the JSON database row.
            continue

    content = record.get("extracted_content")
    if isinstance(content, str):
        entry["extracted_content"] = content
    metadata = record.get("metadata")
    if isinstance(metadata, Mapping):
        try:
            entry["metadata"] = _json_value(metadata)
        except (TypeError, ValueError, OverflowError, RecursionError):
            pass
    return entry


def _compatible_text_key(record: Mapping[str, Any]) -> tuple[Any, ...] | None:
    """Build an exact-text key only when source/occurrence identity is clear."""
    evidence_id = _nonblank_string(record, "evidence_id")
    modality = _nonblank_string(record, "modality")
    evidence_type = _nonblank_string(record, "evidence_type")
    dataset_id = _nonblank_string(record, "dataset_id")
    content_id = _nonblank_string(record, "content_id")
    text = _normalized_text(record.get("extracted_content"))
    if not all((evidence_id, modality, evidence_type, dataset_id, content_id, text)):
        return None

    source_url = _nonblank_string(record, "source_url")
    # A content ID is the fallback source identity when no URL is available.
    source_identity = ("url", source_url) if source_url else ("content", content_id)

    metadata_value = record.get("metadata", {})
    if metadata_value is None:
        metadata_value = {}
    if not isinstance(metadata_value, Mapping):
        return None
    metadata = dict(metadata_value)

    if modality == "text":
        # Text chunks can repeat inside one source. Require a chunk position so
        # identical wording at distinct positions is not collapsed together.
        chunk_index = metadata.get("chunk_index")
        chunk_id = _nonblank_string(metadata, "chunk_id")
        if isinstance(chunk_index, int) and not isinstance(chunk_index, bool) and chunk_index >= 0:
            occurrence: tuple[Any, ...] = ("chunk_index", chunk_index)
        elif chunk_id:
            occurrence = ("chunk_id", chunk_id)
        else:
            return None
        # Ingestion's chunk ID hashes the raw chunk; it can differ for NFC or
        # whitespace-only variants at the same position, so do not compare it
        # when chunk_index is the occurrence key.
        if occurrence[0] == "chunk_index":
            metadata.pop("chunk_id", None)
    else:
        # For image-derived evidence, content_id/media_id identifies the
        # source occurrence. Frame/time and media path remain part of its key.
        media_id = _nonblank_string(record, "media_id")
        if not content_id and not media_id:
            return None
        occurrence = ("media", content_id, media_id)

    timestamp = record.get("timestamp")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        if timestamp is not None:
            return None
    elif not math.isfinite(float(timestamp)):
        return None

    try:
        metadata_key = json.dumps(
            _json_value(metadata),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None

    return (
        modality,
        evidence_type,
        dataset_id,
        source_identity,
        occurrence,
        text,
        # These locators must agree exactly. In particular, a missing value
        # never acts as a wildcard for a supplied source/occurrence value.
        source_url,
        content_id,
        _nonblank_string(record, "source_reference"),
        _nonblank_string(record, "media_path"),
        _nonblank_string(record, "media_id"),
        _nonblank_string(record, "frame_id"),
        timestamp,
        _nonblank_string(record, "processing_model"),
        metadata_key,
    )


def _append_lineage(representative: dict[str, Any], duplicate: Mapping[str, Any]) -> None:
    lineage = representative.get("duplicate_lineage")
    if lineage is None:
        lineage = []
    elif not isinstance(lineage, list):
        # Do not overwrite a caller-supplied field whose shape is unknown.
        # Keep the duplicate rather than lose existing lineage.
        raise ValueError("duplicate_lineage must be a list")
    else:
        lineage = list(lineage)

    entry = _lineage_entry(duplicate)
    # Validate the complete lineage before mutating the copied representative.
    _json_value([*lineage, entry])
    lineage.append(entry)
    representative["duplicate_lineage"] = lineage


def deduplicate_evidence(evidence_records: Sequence[Any] | None) -> list[Any]:
    """Remove repeated evidence IDs and compatible exact normalized text.

    The first input record is retained as the representative, preserving its
    ranking position, vector scores, reranking score, and fields. Removed
    records are recorded in its top-level ``duplicate_lineage`` list. This
    function never changes stored evidence or its database row.

    Text matching uses NFC and whitespace collapse only. Case, punctuation,
    and numbers remain significant. Normalized-text matching requires valid
    evidence/source identity, dataset, type, modality, and occurrence data.
    """
    if evidence_records is None:
        return []
    if isinstance(evidence_records, (str, bytes)) or not isinstance(evidence_records, Sequence):
        raise TypeError("evidence_records must be a sequence of evidence records or None")

    output: list[Any] = []
    seen_ids: dict[str, int] = {}
    seen_text: dict[tuple[Any, ...], int] = {}

    for original in evidence_records:
        record: Any = dict(original) if isinstance(original, Mapping) else original
        if not isinstance(record, Mapping):
            output.append(record)
            continue

        evidence_id = _nonblank_string(record, "evidence_id")
        duplicate_index: int | None = None
        if evidence_id and evidence_id in seen_ids:
            duplicate_index = seen_ids[evidence_id]
        else:
            text_key = _compatible_text_key(record)
            if text_key is not None and text_key in seen_text:
                duplicate_index = seen_text[text_key]

        if duplicate_index is not None:
            representative = output[duplicate_index]
            if isinstance(representative, dict):
                try:
                    _append_lineage(representative, record)
                except (TypeError, ValueError, OverflowError, RecursionError):
                    # Preserve the evidence if lineage cannot be serialized.
                    output.append(record)
            else:
                output.append(record)
            continue

        output_index = len(output)
        output.append(record)
        if evidence_id:
            seen_ids.setdefault(evidence_id, output_index)
        text_key = _compatible_text_key(record)
        if text_key is not None:
            seen_text.setdefault(text_key, output_index)

    return output
