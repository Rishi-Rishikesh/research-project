"""CPU-only reranking for retrieved textual evidence.

The default scorer uses BM25-style lexical relevance over extracted evidence
text. Applications can inject another scorer without requiring a model or
downloading weights here. A reranking score is a query relevance signal, not a
probability that evidence is true.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any, Protocol


class EvidenceScorer(Protocol):
    """Score each evidence string against one query, in input order."""

    def score(self, query: str, documents: Sequence[str]) -> Sequence[float]: ...


class BM25EvidenceScorer:
    """Dependency-free BM25-style score over the supplied candidate set.

    Each query term uses a smoothed positive ``log1p`` inverse-document-
    frequency and the usual BM25 term-frequency saturation/document-length
    normalization. Repeated query terms scale that term's contribution
    linearly. IDF is computed over the supplied candidates, not a corpus-wide
    index; scores are therefore for ordering this candidate batch only.
    """

    def __init__(self, *, k1: float = 1.5, b: float = 0.75):
        if (
            isinstance(k1, bool)
            or not isinstance(k1, Real)
            or not math.isfinite(k1)
            or k1 <= 0
        ):
            raise ValueError("k1 must be a positive finite number")
        if (
            isinstance(b, bool)
            or not isinstance(b, Real)
            or not math.isfinite(b)
            or not 0 <= b <= 1
        ):
            raise ValueError("b must be between 0 and 1")
        self.k1 = float(k1)
        self.b = float(b)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        query_terms = self._tokens(query)
        tokenized = [self._tokens(document) for document in documents]
        if not documents or not query_terms:
            return [0.0] * len(documents)

        document_frequency = Counter(
            term for terms in tokenized for term in set(terms)
        )
        average_length = sum(map(len, tokenized)) / len(tokenized) or 1.0
        query_frequency = Counter(query_terms)
        scores: list[float] = []

        for terms in tokenized:
            term_frequency = Counter(terms)
            length = len(terms)
            score = 0.0
            for term, query_count in query_frequency.items():
                frequency = term_frequency[term]
                if not frequency:
                    continue
                doc_frequency = document_frequency[term]
                inverse_frequency = math.log1p(
                    (len(tokenized) - doc_frequency + 0.5)
                    / (doc_frequency + 0.5)
                )
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / average_length
                )
                score += (
                    inverse_frequency
                    * frequency
                    * (self.k1 + 1)
                    / denominator
                    * query_count
                )
            scores.append(score)
        return scores


_DEFAULT_SCORER = BM25EvidenceScorer()


def rerank_evidence(
    query: str,
    evidence_records: Sequence[Any] | None,
    *,
    scorer: EvidenceScorer | None = None,
) -> list[Any]:
    """Return copied evidence mappings sorted by relevance, preserving ties.

    Every input item remains in the output. Mappings receive a separate
    ``reranking_score`` field; the original ``similarity``/``distance`` and
    every provenance field are retained verbatim. Malformed records are kept
    after scored records. Scoring failures keep the original order and attach
    a non-sensitive error label instead of discarding evidence.
    """
    if evidence_records is None:
        return []
    if (
        isinstance(evidence_records, (str, bytes))
        or not isinstance(evidence_records, Sequence)
    ):
        raise TypeError("evidence_records must be a sequence of evidence records or None")
    records = list(evidence_records)
    if not records:
        return []
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty textual query")
    query = query.strip()

    copied: list[Any] = [
        dict(record) if isinstance(record, Mapping) else record
        for record in records
    ]
    valid_indices: list[int] = []
    documents: list[str] = []
    for index, record in enumerate(copied):
        if isinstance(record, Mapping):
            content = record.get("extracted_content")
            if isinstance(content, str) and content.strip():
                valid_indices.append(index)
                documents.append(content.strip())
            else:
                record["reranking_score"] = None
                record["reranking_error"] = "missing or blank extracted_content"

    scores: list[float] = []
    if valid_indices:
        try:
            selected_scorer = scorer if scorer is not None else _DEFAULT_SCORER
            raw_scores = selected_scorer.score(query, documents)
            if (
                isinstance(raw_scores, (str, bytes))
                or len(raw_scores) != len(documents)
            ):
                raise ValueError("scorer returned the wrong number of scores")
            scores = []
            for value in raw_scores:
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError("scorer returned a non-numeric score")
                score = float(value)
                if not math.isfinite(score):
                    raise ValueError("scorer returned a non-finite score")
                scores.append(score)
        except Exception as exc:
            error_label = f"scoring failed: {type(exc).__name__}"
            for index in valid_indices:
                copied[index]["reranking_score"] = None
                copied[index]["reranking_error"] = error_label
            return copied

        for index, score in zip(valid_indices, scores):
            copied[index]["reranking_score"] = score

    # Python's sort is stable; original position resolves equal scores.
    return [
        record for _, record in sorted(
            enumerate(copied),
            key=lambda pair: (
                pair[1].get("reranking_score")
                if isinstance(pair[1], Mapping)
                and isinstance(pair[1].get("reranking_score"), (int, float))
                else float("-inf"),
                -pair[0],
            ),
            reverse=True,
        )
    ]
