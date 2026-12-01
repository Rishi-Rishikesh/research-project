import json

import pytest

from backend.llm.output_validation import ABSTENTION_TEXT, validate_generated_output
from backend.rag.context_builder import EvidenceContextBuilder


def record(evidence_id, content, evidence_type="text", modality="text"):
    return {
        "evidence_id": evidence_id,
        "extracted_content": content,
        "evidence_type": evidence_type,
        "modality": modality,
        "metadata": {},
    }


def context(*records):
    return EvidenceContextBuilder().build(list(records))


def output(*claims):
    return json.dumps({"claims": list(claims)})


def claim(text, evidence_id="ev-1", quote="The event happened Monday."):
    return {
        "claim": text,
        "citations": [{"evidence_id": evidence_id, "quote": quote}],
    }


def test_exact_original_text_match_is_textually_supported():
    result = validate_generated_output(
        output(claim("The event happened Monday.")),
        context(record("ev-1", "The event happened Monday.")),
    )

    assessment = result.claims[0]
    assert assessment.support_status == "supported"
    assert assessment.provenance == ["original"]
    assert "The supplied evidence states" in result.explanation
    assert not result.abstained


def test_json_markdown_fence_is_parsed_but_claim_and_quote_validation_remains_strict():
    payload = output(claim("The event happened Monday."))
    accepted = validate_generated_output(
        f"```json\n{payload}\n```", context(record("ev-1", "The event happened Monday."))
    )
    rejected = validate_generated_output(
        f"```json\n{output(claim('The event happened Monday.', quote='It happened Tuesday.'))}\n```",
        context(record("ev-1", "The event happened Monday.")),
    )

    assert accepted.abstained is False
    assert rejected.abstained is True
    assert rejected.claims[0].support_status == "unsupported"


def test_quote_must_exist_and_claim_must_be_literal_text_match():
    supplied = context(record("ev-1", "The event happened Monday."))
    mismatched_quote = validate_generated_output(
        output(claim("The event happened Monday.", quote="It happened Tuesday.")), supplied
    )
    paraphrase = validate_generated_output(
        output(claim("It occurred at the start of the week.", quote="The event happened Monday.")),
        supplied,
    )

    assert mismatched_quote.claims[0].support_status == "unsupported"
    assert mismatched_quote.abstained
    assert paraphrase.claims[0].support_status == "unverifiable"
    assert paraphrase.abstained


def test_unknown_evidence_id_fails_closed():
    result = validate_generated_output(
        output(claim("The event happened Monday.", evidence_id="fabricated-id")),
        context(record("ev-1", "The event happened Monday.")),
    )

    assert result.abstained
    assert result.explanation == ABSTENTION_TEXT
    assert result.claims == []
    assert any("absent from the supplied context" in warning for warning in result.warnings)


def test_visual_description_is_never_supported_factual_evidence():
    result = validate_generated_output(
        output(claim("A red sign is visible.", quote="A red sign is visible.")),
        context(record("ev-1", "A red sign is visible.", "visual_description", "image")),
    )

    assert result.claims[0].support_status == "unverifiable"
    assert result.claims[0].provenance == ["ai_generated_unverified"]
    assert result.abstained
    assert "A red sign is visible." not in result.explanation


def test_ocr_exact_match_has_extracted_provenance_and_explicit_qualification():
    result = validate_generated_output(
        output(claim("SALE TODAY", quote="SALE TODAY")),
        context(record("ev-1", "SALE TODAY", "ocr", "image")),
    )

    assert result.claims[0].support_status == "supported"
    assert result.claims[0].provenance == ["extracted"]
    assert "not independently verified" in result.explanation


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        json.dumps({"claims": [], "support_status": "supported"}),
        json.dumps({"claims": [{"claim": "Fact", "citations": [], "support_status": "supported"}]}),
        json.dumps({"claims": [{"claim": "Fact https://fake.test", "citations": []}]}),
        json.dumps({"claims": [{"claim": "The source says Fact", "citations": []}]}),
        json.dumps({"claims": [{"claim": "Fact", "citations": [{"evidence_id": "ev-1", "quote": "Fact", "source_reference": "made-up"}]}]}),
    ],
)
def test_malformed_or_model_authored_source_fields_fail_closed(payload):
    result = validate_generated_output(payload, context(record("ev-1", "Fact")))

    assert result.abstained
    assert result.explanation == ABSTENTION_TEXT
    assert result.warnings


def test_mixed_claims_display_only_textually_supported_claims():
    result = validate_generated_output(
        output(
            claim("The event happened Monday."),
            claim("It happened in Paris.", quote="The event happened Monday."),
        ),
        context(record("ev-1", "The event happened Monday.")),
    )

    assert [item.support_status for item in result.claims] == ["supported", "unverifiable"]
    assert "The event happened Monday." in result.explanation
    assert "It happened in Paris." not in result.explanation
    assert not result.abstained
    assert result.warnings


def test_no_claims_is_explicit_abstention():
    result = validate_generated_output(output(), context(record("ev-1", "Evidence text.")))

    assert result.abstained
    assert result.explanation == ABSTENTION_TEXT
    assert any("no claims" in warning for warning in result.warnings)
