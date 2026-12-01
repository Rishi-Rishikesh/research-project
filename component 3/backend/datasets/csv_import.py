"""Safe, deterministic CSV registration for dataset-backed C3 analysis."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy.orm import Session

from backend.database.repository import TruthLensRepository

MAX_CSV_BYTES = 20 * 1024 * 1024
MAX_ROWS = 50_000
TEXT_COLUMNS = ("statement", "text", "content", "post", "claim", "article")
LABEL_COLUMNS = ("label", "ground_truth", "truth", "veracity")
URL_COLUMNS = ("source_url", "url", "link")


class DatasetImportError(ValueError):
    """A CSV cannot be safely mapped to C3 content records."""


@dataclass(frozen=True, slots=True)
class DatasetImportResult:
    dataset_id: str
    dataset_name: str
    row_count: int
    duplicate_rows: int
    skipped_rows: int
    text_column: str
    label_column: str | None
    warnings: tuple[str, ...]


def _header_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def import_csv_dataset(
    session: Session,
    filename: str,
    raw: bytes,
) -> DatasetImportResult:
    """Register CSV rows as content while retaining labels as ground truth.

    Exact duplicate rows are counted and skipped; rows with the same text but
    different metadata or labels remain separate records. Every original field
    is retained in content metadata. This service intentionally creates no
    evidence records or model predictions from dataset labels.
    """
    if not isinstance(raw, bytes) or not raw:
        raise DatasetImportError("The uploaded CSV is empty.")
    if len(raw) > MAX_CSV_BYTES:
        raise DatasetImportError("The CSV exceeds the 20 MiB upload limit.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetImportError("The CSV must use UTF-8 encoding.") from exc

    try:
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        if not reader.fieldnames:
            raise DatasetImportError("The CSV must include a header row.")
        original_headers = [h.strip() if h else "" for h in reader.fieldnames]
        if any(not h for h in original_headers):
            raise DatasetImportError("The CSV contains an empty column name.")
        header_map: dict[str, str] = {}
        for original in original_headers:
            key = _header_key(original)
            if key in header_map:
                raise DatasetImportError(f"Duplicate column after normalization: {key}.")
            header_map[key] = original
        text_column = next((header_map[key] for key in TEXT_COLUMNS if key in header_map), None)
        if text_column is None:
            raise DatasetImportError(
                "No supported text column found. Use one of: statement, text, content, post, claim, article."
            )
        label_column = next((header_map[key] for key in LABEL_COLUMNS if key in header_map), None)
        url_column = next((header_map[key] for key in URL_COLUMNS if key in header_map), None)
        rows: list[tuple[int, dict[str, str], str, str | None, str | None]] = []
        seen: set[str] = set()
        duplicate_rows = 0
        skipped_rows = 0
        for row_number, row in enumerate(reader, start=2):
            if row_number - 1 > MAX_ROWS:
                raise DatasetImportError("The CSV exceeds the 50,000 row limit.")
            if None in row:
                raise DatasetImportError(f"Row {row_number} contains more values than the header.")
            values = {str(key): (value or "").strip() for key, value in row.items() if key is not None}
            content = values.get(text_column, "").strip()
            if not content:
                skipped_rows += 1
                continue
            canonical = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            row_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if row_hash in seen:
                duplicate_rows += 1
                continue
            seen.add(row_hash)
            label = values.get(label_column) if label_column else None
            if label is not None and len(label) > 128:
                raise DatasetImportError(f"Ground-truth label in row {row_number} exceeds 128 characters.")
            source_url = values.get(url_column) if url_column else None
            rows.append((row_number, values, content, label or None, source_url or None))
    except csv.Error as exc:
        raise DatasetImportError(f"Malformed CSV: {exc}") from exc

    if not rows:
        raise DatasetImportError("No non-empty content rows were found.")

    digest = hashlib.sha256(raw).hexdigest()
    dataset_id = f"csv-{digest[:24]}"
    dataset_name = filename.strip()[:512] or "Uploaded CSV dataset"
    repository = TruthLensRepository(session)
    repository.save_dataset(
        dataset_id,
        dataset_name,
        {
            "source": "user_csv_upload",
            "filename": dataset_name,
            "sha256": digest,
            "row_count": len(rows),
            "text_column": text_column,
            "label_column": label_column,
        },
    )
    for row_number, values, content, label, source_url in rows:
        content_id = f"csv-{uuid5(NAMESPACE_URL, f'truthlens:csv:{digest}:{row_number}').hex}"
        repository.save_content({
            "content_id": content_id,
            "dataset_id": dataset_id,
            "input_source": "dataset",
            "modality": "text",
            "content": content,
            "source_url": source_url,
            "ground_truth": label,
            "prediction": None,
            "credibility_score": None,
            "xai_outputs": None,
            "metadata": {"csv_row": row_number, "original_fields": values},
        })

    warnings = []
    if duplicate_rows:
        warnings.append(f"Skipped {duplicate_rows} exact duplicate row(s).")
    if skipped_rows:
        warnings.append(f"Skipped {skipped_rows} row(s) with empty content.")
    if label_column is None:
        warnings.append("No recognized ground-truth label column was found; labels were not inferred.")
    return DatasetImportResult(
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        row_count=len(rows),
        duplicate_rows=duplicate_rows,
        skipped_rows=skipped_rows,
        text_column=text_column,
        label_column=label_column,
        warnings=tuple(warnings),
    )
