"""Conservative query-to-post relevance checks for anchored chat threads."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from backend.embeddings.embedder import BGEEmbedder, get_default_embedder


# Pilot calibration on selected-post, follow-up, unrelated-news and gibberish
# questions kept 0.50 above the largest observed out-of-scope similarity.
DEFAULT_MIN_QUESTION_RELEVANCE = 0.50
_EXPLICIT_EVIDENCE_QUESTION = re.compile(
    r"\b(?:explain|describe|summari[sz]e|show)\b.{0,60}\b(?:evidence|record|citation)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class QuestionRelevance:
    relevant: bool
    similarity: float | None
    reason: str | None


def configured_minimum_relevance() -> float:
    raw = os.getenv("TRUTHLENS_CHAT_MIN_RELEVANCE")
    if raw is None:
        return DEFAULT_MIN_QUESTION_RELEVANCE
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("TRUTHLENS_CHAT_MIN_RELEVANCE must be between 0 and 1") from None
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("TRUTHLENS_CHAT_MIN_RELEVANCE must be between 0 and 1")
    return value


def assess_question_relevance(
    question: str,
    evidence_records: Sequence[Mapping[str, object]],
    *,
    anchor_content: str | None = None,
    minimum_similarity: float | None = None,
    embedder: BGEEmbedder | None = None,
) -> QuestionRelevance:
    """Compare the current user question with the selected post and evidence.

    This score is a conversational scope check only. It is not an evidence,
    credibility, or truth score. Evidence support is still validated separately.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if minimum_similarity is None:
        minimum_similarity = configured_minimum_relevance()
    if (
        isinstance(minimum_similarity, bool)
        or not isinstance(minimum_similarity, (int, float))
        or not np.isfinite(minimum_similarity)
        or not 0 <= minimum_similarity <= 1
    ):
        raise ValueError("minimum_similarity must be between 0 and 1")

    references: list[str] = []
    if isinstance(anchor_content, str) and anchor_content.strip():
        references.append(anchor_content.strip())
    for record in evidence_records:
        text = record.get("extracted_content")
        if isinstance(text, str) and text.strip():
            references.append(text.strip())
    if not references:
        return QuestionRelevance(False, None, "No post or evidence text was available for scope checking.")

    if _EXPLICIT_EVIDENCE_QUESTION.search(question):
        return QuestionRelevance(True, None, None)

    folded_question = question.casefold()
    for record in evidence_records:
        evidence_id = record.get("evidence_id")
        if isinstance(evidence_id, str) and evidence_id.strip():
            escaped_id = re.escape(evidence_id.strip())
            if re.search(rf"(?<![\w-]){escaped_id}(?![\w-])", folded_question, re.IGNORECASE):
                return QuestionRelevance(True, None, None)

    selected_embedder = embedder if embedder is not None else get_default_embedder()
    vectors = np.asarray(
        selected_embedder.encode([question.strip(), *references]), dtype=np.float32
    )
    if vectors.shape != (len(references) + 1, 768) or not np.isfinite(vectors).all():
        raise ValueError("question relevance embedder must return finite 768-dimensional vectors")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0) or not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("question relevance embedder must return normalized vectors")
    score = float(np.max(vectors[1:] @ vectors[0]))
    if score < minimum_similarity:
        return QuestionRelevance(
            False,
            score,
            "This question could not be matched to the selected post or retrieved evidence. "
            "Please rephrase it or ask about the post or one of its evidence records.",
        )
    return QuestionRelevance(True, score, None)
