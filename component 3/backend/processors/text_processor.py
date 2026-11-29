"""Text validation, whitespace normalization, and deterministic chunking."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from backend.schemas import C3Input


def clean_text(text: str | None) -> str:
    """Normalize whitespace while preserving punctuation, numbers, and Unicode.

    ``None`` and whitespace-only input produce an empty string. Other non-string
    values are rejected rather than silently converted.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        raise TypeError("text must be a string or None")
    # Split/join normalizes runs of spaces, tabs, and line breaks without
    # modifying the characters that carry meaning.
    return " ".join(text.split())


def _sentence_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    sentences = re.findall(r"\S.*?(?:[.!?](?=\s|$)|$)", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        # Split unusually long sentences at whitespace so the size limit holds.
        pieces = [sentence]
        if len(sentence) > chunk_size:
            words = sentence.split()
            pieces, part = [], ""
            for word in words:
                candidate = f"{part} {word}" if part else word
                if len(candidate) > chunk_size and part:
                    pieces.append(part)
                    part = word
                else:
                    part = candidate
            if part:
                pieces.append(part)

        for piece in pieces:
            candidate = f"{current} {piece}" if current else piece
            if len(candidate) <= chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(current)
                overlap = current[-chunk_overlap:].lstrip() if chunk_overlap else ""
                while overlap and len(f"{overlap} {piece}") > chunk_size:
                    overlap = overlap.split(" ", 1)[-1] if " " in overlap else ""
                current = f"{overlap} {piece}".strip()
            else:
                current = piece

    if current:
        chunks.append(current)

    # Defensive bound in case a sentence splitter returns an oversized unit.
    bounded: list[str] = []
    for chunk in chunks:
        if len(chunk) > chunk_size:
            chunk = chunk[-chunk_size:].lstrip()
        if chunk:
            bounded.append(chunk)
    return bounded


def chunk_text(
    text: str | None,
    *,
    content_id: str,
    dataset_id: str | None = None,
    modality: str = "text",
    source_url: str | None = None,
    metadata: dict[str, Any] | None = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> list[dict[str, Any]]:
    """Return normalized text chunks with source metadata and stable IDs.

    Chunk sizes and overlap are measured in characters. IDs are deterministic
    for a content ID, chunk index, and chunk text combination.
    """
    if not isinstance(content_id, str) or not content_id.strip():
        raise ValueError("content_id must be a non-empty string")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool) or chunk_overlap < 0:
        raise ValueError("chunk_overlap must be a non-negative integer")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if modality != "text":
        raise ValueError("text processor requires modality='text'")

    normalized = clean_text(text)
    if not normalized:
        return []

    raw_chunks = _sentence_chunks(normalized, chunk_size, chunk_overlap)
    result = []
    for index, chunk in enumerate(raw_chunks):
        digest = hashlib.sha256(f"{content_id}\0{index}\0{chunk}".encode("utf-8")).hexdigest()[:16]
        result.append({
            "chunk_id": f"{content_id}:chunk:{digest}",
            "content_id": content_id,
            "dataset_id": dataset_id,
            "modality": modality,
            "source_url": source_url,
            "chunk_index": index,
            "metadata": dict(metadata or {}),
            "original_content": text,
            "chunk_text": chunk,
        })
    return result


def process_text_input(
    item: C3Input, *, chunk_size: int = 1000, chunk_overlap: int = 100
) -> list[dict[str, Any]]:
    """Chunk a text C3Input while carrying its IDs and source metadata."""
    if not isinstance(item, C3Input):
        raise TypeError("item must be a C3Input")
    if item.modality != "text":
        raise ValueError("process_text_input accepts text modality only")
    return chunk_text(
        item.content,
        content_id=item.content_id,
        dataset_id=item.dataset_id,
        modality=item.modality,
        source_url=item.source_url,
        metadata=item.metadata,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
