"""Deterministic validation for structured grounded-generation output.

The checks here establish only textual support against supplied records. They
do not determine whether a source is accurate or whether the world matches it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from backend.rag.context_builder import ContentOrigin, EvidenceContext


ClaimSupportStatus = Literal["supported", "unsupported", "unverifiable"]

ABSTENTION_TEXT = "I can't verify an answer from the supplied evidence."


@dataclass(frozen=True, slots=True)
class ClaimAssessment:
    """A claim's text-support assessment and its distinct content provenance."""

    claim: str
    support_status: ClaimSupportStatus
    evidence_ids: list[str]
    provenance: list[ContentOrigin]
    reason: str


@dataclass(frozen=True, slots=True)
class OutputValidationResult:
    """Validated claim assessments and safe display text."""

    explanation: str
    claims: list[ClaimAssessment]
    warnings: list[str]
    abstained: bool


class MalformedGenerationOutput(ValueError):
    """The provider output did not meet the strict claim-and-quote schema."""


_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_SOURCE_WORD_PATTERN = re.compile(r"\b(?:source|reference)\b", re.IGNORECASE)
_JSON_CODE_FENCE = re.compile(r"\A\s*```(?:json)?\s*(.*?)\s*```\s*\Z", re.IGNORECASE | re.DOTALL)
_WORD_PATTERN = re.compile(r"\b[a-z0-9]{3,}\b", re.IGNORECASE)
_NON_CONTENT_WORDS = {
    "about", "after", "all", "also", "and", "are", "because", "been", "before",
    "being", "between", "but", "can", "could", "did", "does", "during", "each",
    "from", "had", "has", "have", "into", "its", "may", "more", "most", "not",
    "occur", "occurs", "only", "other", "over", "says", "should", "some", "such",
    "than", "that", "the", "their", "them", "there", "these", "they", "this", "those",
    "through", "under", "was", "were", "when", "where", "which", "while", "will", "with",
}


def _normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _substantive_terms(value: str) -> set[str]:
    return {word.casefold() for word in _WORD_PATTERN.findall(value)} - _NON_CONTENT_WORDS


def _strict_object(value: object, required: set[str], location: str) -> dict:
    if not isinstance(value, dict) or set(value) != required:
        raise MalformedGenerationOutput(
            f"{location} must be an object with exactly these fields: {', '.join(sorted(required))}."
        )
    return value


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise MalformedGenerationOutput(f"Provider output contains duplicate field {key!r}.")
        result[key] = value
    return result


def _parse_output(raw_output: str) -> list[tuple[str, list[tuple[str, str]]]]:
    if not isinstance(raw_output, str):
        raise MalformedGenerationOutput("Provider output must be a JSON string.")
    candidate = raw_output.strip()
    fenced = _JSON_CODE_FENCE.fullmatch(candidate)
    if fenced is not None:
        candidate = fenced.group(1).strip()
    try:
        payload = json.loads(candidate, object_pairs_hook=_reject_duplicate_keys)
    except MalformedGenerationOutput:
        raise
    except (json.JSONDecodeError, TypeError, RecursionError):
        raise MalformedGenerationOutput("Provider output was not valid JSON.") from None

    root = _strict_object(payload, {"claims"}, "Provider output")
    if not isinstance(root["claims"], list):
        raise MalformedGenerationOutput("The claims field must be a list.")

    parsed: list[tuple[str, list[tuple[str, str]]]] = []
    for index, raw_claim in enumerate(root["claims"]):
        claim_object = _strict_object(raw_claim, {"claim", "citations"}, f"Claim {index}")
        claim = claim_object["claim"]
        citations = claim_object["citations"]
        if not isinstance(claim, str) or not claim.strip():
            raise MalformedGenerationOutput(f"Claim {index} must contain non-empty text.")
        if _URL_PATTERN.search(claim) or _SOURCE_WORD_PATTERN.search(claim):
            raise MalformedGenerationOutput(
                f"Claim {index} contains a source URL or source/reference text; sources are derived from context."
            )
        if not isinstance(citations, list):
            raise MalformedGenerationOutput(f"Claim {index} citations must be a list.")
        parsed_citations: list[tuple[str, str]] = []
        for citation_index, raw_citation in enumerate(citations):
            citation = _strict_object(
                raw_citation,
                {"evidence_id", "quote"},
                f"Claim {index} citation {citation_index}",
            )
            evidence_id, quote = citation["evidence_id"], citation["quote"]
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise MalformedGenerationOutput(
                    f"Claim {index} citation {citation_index} has an invalid evidence ID."
                )
            if not isinstance(quote, str) or not quote.strip():
                raise MalformedGenerationOutput(
                    f"Claim {index} citation {citation_index} must include a non-empty exact quote."
                )
            parsed_citations.append((evidence_id, quote))
        parsed.append((claim.strip(), parsed_citations))
    return parsed


def project_claims_to_verbatim_citations(raw_output: str, evidence_context: EvidenceContext) -> tuple[str, bool]:
    """Use a model-selected, verified source quote as the claim when needed.

    Small instruction models may paraphrase the ``claim`` while still selecting
    a valid exact quote. This projects the displayed claim to that exact quote;
    it never repairs an ID or quote, and the normal validator still checks the
    resulting response. AI-generated visual descriptions are not eligible.
    """
    try:
        parsed = _parse_output(raw_output)
    except MalformedGenerationOutput:
        return raw_output, False

    records_by_id = {record.evidence_id: record for record in evidence_context.included_records}
    projected: list[dict[str, object]] = []
    changed = False
    for claim, citations in parsed:
        candidate = claim
        if not any(
            evidence_id in records_by_id
            and records_by_id[evidence_id].content_origin in {"original", "extracted"}
            and _normalize_text(quote) in _normalize_text(records_by_id[evidence_id].content)
            for evidence_id, quote in citations
        ):
            projected.append({
                "claim": claim,
                "citations": [
                    {"evidence_id": evidence_id, "quote": quote}
                    for evidence_id, quote in citations
                ],
            })
            continue

        if not any(
            _normalize_text(claim) in _normalize_text(quote)
            for _, quote in citations
        ):
            claim_terms = _substantive_terms(claim)
            for evidence_id, quote in citations:
                record = records_by_id.get(evidence_id)
                shared_terms = claim_terms & _substantive_terms(quote)
                if (
                    record is not None
                    and record.content_origin in {"original", "extracted"}
                    and _normalize_text(quote) in _normalize_text(record.content)
                    and len(shared_terms) >= 3
                ):
                    candidate = quote
                    changed = True
                    break
        projected.append({
            "claim": candidate,
            "citations": [
                {"evidence_id": evidence_id, "quote": quote}
                for evidence_id, quote in citations
            ],
        })
    if not changed:
        return raw_output, False
    return json.dumps({"claims": projected}, ensure_ascii=False), True


def validate_generated_output(raw_output: str, evidence_context: EvidenceContext) -> OutputValidationResult:
    """Validate IDs and exact quotes, then derive conservative claim statuses.

    Unknown evidence IDs make the whole response malformed and fail closed.
    A supported status means only that the claim text occurs in a quote that
    occurs in an original or OCR-extracted record. AI-generated descriptions
    are never considered support for factual claims.
    """
    try:
        parsed_claims = _parse_output(raw_output)
        records_by_id = {record.evidence_id: record for record in evidence_context.included_records}
        for claim_index, (_claim_text, citations) in enumerate(parsed_claims):
            for evidence_id, _ in citations:
                if evidence_id not in records_by_id:
                    raise MalformedGenerationOutput(
                        f"Claim {claim_index} cites evidence ID {evidence_id!r} absent from the supplied context."
                    )
    except MalformedGenerationOutput as exc:
        return OutputValidationResult(
            explanation=ABSTENTION_TEXT,
            claims=[],
            warnings=[f"Generated output was rejected: {exc}"],
            abstained=True,
        )

    assessments: list[ClaimAssessment] = []
    for claim, citations in parsed_claims:
        evidence_ids: list[str] = []
        provenance: list[ContentOrigin] = []
        exact_quote_records = []
        normalized_claim = _normalize_text(claim)

        for evidence_id, quote in citations:
            record = records_by_id[evidence_id]
            if evidence_id not in evidence_ids:
                evidence_ids.append(evidence_id)
            if record.content_origin not in provenance:
                provenance.append(record.content_origin)
            quote_in_record = _normalize_text(quote) in _normalize_text(record.content)
            if quote_in_record:
                exact_quote_records.append((record, _normalize_text(quote)))

        exact_direct_match = any(
            record.content_origin in {"original", "extracted"}
            and normalized_claim in normalized_quote
            for record, normalized_quote in exact_quote_records
        )
        if exact_direct_match:
            status: ClaimSupportStatus = "supported"
            reason = "Claim text occurs in an exact quote from supplied original or extracted text."
        elif exact_quote_records:
            status = "unverifiable"
            if all(record.content_origin == "ai_generated_unverified" for record, _ in exact_quote_records):
                reason = "The quote occurs only in an AI-generated visual description, which is unverified."
            else:
                reason = "The quote is present, but the claim is not an exact text match to it."
        else:
            status = "unsupported"
            reason = "No cited quote was found in its evidence record."

        assessments.append(ClaimAssessment(
            claim=claim,
            support_status=status,
            evidence_ids=evidence_ids,
            provenance=provenance,
            reason=reason,
        ))

    supported = [claim for claim in assessments if claim.support_status == "supported"]
    if not supported:
        warnings = [
            f"Claim was classified {claim.support_status}: {claim.reason}"
            for claim in assessments
        ]
        if not assessments:
            warnings.append("Provider returned no claims.")
        return OutputValidationResult(
            explanation=ABSTENTION_TEXT,
            claims=assessments,
            warnings=warnings,
            abstained=True,
        )

    rendered_claims = []
    for claim in supported:
        ids = ", ".join(claim.evidence_ids)
        if "extracted" in claim.provenance:
            citation_label = f"{ids}; extracted text, not independently verified"
        else:
            citation_label = f"{ids}; supplied text"
        rendered_claims.append(f"The supplied evidence states: {claim.claim} [{citation_label}].")

    warnings = [
        f"Claim was classified {claim.support_status}: {claim.reason}"
        for claim in assessments
        if claim.support_status != "supported"
    ]
    return OutputValidationResult(
        explanation=" ".join(rendered_claims),
        claims=assessments,
        warnings=warnings,
        abstained=False,
    )
