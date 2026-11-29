import json

import pytest

from backend.rag.deduplication import deduplicate_evidence
from backend.rag.reranker import rerank_evidence


def record(
    evidence_id,
    content,
    *,
    modality="text",
    evidence_type="text",
    dataset_id="dataset-1",
    content_id="content-1",
    source_url="https://source.test/article",
    metadata=None,
    **extra,
):
    values = {
        "evidence_id": evidence_id,
        "content_id": content_id,
        "dataset_id": dataset_id,
        "modality": modality,
        "evidence_type": evidence_type,
        "extracted_content": content,
        "source_url": source_url,
        "metadata": metadata if metadata is not None else {"chunk_index": 0},
        "similarity": 0.8,
        "distance": 0.2,
    }
    values.update(extra)
    return values


def test_repeated_evidence_ids_keep_first_ranked_and_record_lineage():
    first = record(
        "same-id", "First version", source_url="https://source.test/first",
        metadata={"keep": "representative metadata"}, similarity=0.95,
    )
    duplicate = record(
        "same-id", "Other version", source_url="https://source.test/second",
        content_id="content-2", metadata={"duplicate": True}, similarity=0.2,
    )
    other = record("other-id", "Different evidence")

    results = deduplicate_evidence([first, duplicate, other])

    assert [item["evidence_id"] for item in results] == ["same-id", "other-id"]
    assert results[0]["extracted_content"] == "First version"
    assert results[0]["similarity"] == 0.95
    assert results[0]["metadata"] == {"keep": "representative metadata"}
    assert results[0]["duplicate_lineage"] == [{
        "evidence_id": "same-id",
        "content_id": "content-2",
        "dataset_id": "dataset-1",
        "modality": "text",
        "evidence_type": "text",
        "source_url": "https://source.test/second",
        "metadata": {"duplicate": True},
        "similarity": 0.2,
        "distance": 0.2,
        "extracted_content": "Other version",
    }]
    assert first["metadata"] == {"keep": "representative metadata"}


def test_exact_normalized_text_duplicate_uses_nfc_and_preserves_lineage():
    first = record("first", "Cafe\u0301   opens", metadata={
        "chunk_index": 2, "chunk_id": "raw-hash-a", "author": "A"
    })
    second = record("second", "Café\n opens", metadata={
        "chunk_index": 2, "chunk_id": "raw-hash-b", "author": "A"
    })

    results = deduplicate_evidence([first, second])

    assert [item["evidence_id"] for item in results] == ["first"]
    assert results[0]["duplicate_lineage"][0]["evidence_id"] == "second"
    assert results[0]["duplicate_lineage"][0]["metadata"]["chunk_id"] == "raw-hash-b"
    assert json.loads(json.dumps(results[0]["duplicate_lineage"]))


def test_whitespace_normalization_collapses_runs_but_not_case_punctuation_or_numbers():
    base = record("base", "Bridge  closes\ton Monday.")
    same = record("same", "Bridge closes on\nMonday.")
    case_difference = record("case", "bridge closes on Monday.")
    punctuation_difference = record("punctuation", "Bridge closes on Monday!")
    number_difference = record("number", "Bridge closes on Monday 2.")

    results = deduplicate_evidence([
        base, same, case_difference, punctuation_difference, number_difference,
    ])

    assert [item["evidence_id"] for item in results] == [
        "base", "case", "punctuation", "number"
    ]
    assert results[0]["duplicate_lineage"][0]["evidence_id"] == "same"


@pytest.mark.parametrize("field,value", [
    ("source_url", "https://other.test/article"),
    ("dataset_id", "dataset-2"),
    ("content_id", "content-2"),
    ("media_id", "media-2"),
    ("media_path", "other.png"),
    ("frame_id", "frame-2"),
    ("timestamp", 2.0),
    ("processing_model", "another-model"),
])
def test_provenance_differences_keep_normalized_text_distinct(field, value):
    first = record(
        "first", "BRIDGE CLOSED", modality="image", evidence_type="ocr",
        content_id="image-1", media_id="media-1", media_path="image.png",
        source_url="https://source.test/image", timestamp=1.0, frame_id="frame-1",
        processing_model="RapidOCR", metadata={"regions": []},
    )
    second = dict(first, evidence_id="second", extracted_content="BRIDGE   CLOSED")
    second[field] = value

    results = deduplicate_evidence([first, second])

    assert [item["evidence_id"] for item in results] == ["first", "second"]


def test_missing_or_ambiguous_source_dataset_or_text_occurrence_keeps_records():
    no_dataset_a = record("a", "same", dataset_id=None)
    no_dataset_b = record("b", "same", dataset_id=None)
    no_chunk_a = record("c", "same", metadata={})
    no_chunk_b = record("d", "same", metadata={})
    no_source_a = record("e", "same", content_id=None, source_url=None)
    no_source_b = record("f", "same", content_id=None, source_url=None)

    results = deduplicate_evidence([
        no_dataset_a, no_dataset_b, no_chunk_a, no_chunk_b, no_source_a, no_source_b,
    ])

    assert [item["evidence_id"] for item in results] == ["a", "b", "c", "d", "e", "f"]


def test_text_ocr_and_visual_descriptions_are_never_cross_grouped():
    text = record("text", "A red sign", evidence_type="text")
    ocr = record(
        "ocr", "A red sign", modality="image", evidence_type="ocr",
        content_id="image-1", metadata={"regions": []},
    )
    visual = record(
        "visual", "A red sign", modality="image", evidence_type="visual_description",
        content_id="image-1", metadata={"is_ai_generated": True, "is_verified": False},
    )

    results = deduplicate_evidence([text, ocr, visual])

    assert [item["evidence_id"] for item in results] == ["text", "ocr", "visual"]


def test_same_type_ocr_and_visual_duplicates_keep_the_first_and_lineage():
    ocr_a = record(
        "ocr-a", "SALE TODAY", modality="image", evidence_type="ocr",
        content_id="image-1", metadata={"regions": []},
    )
    ocr_b = dict(ocr_a, evidence_id="ocr-b", extracted_content="SALE\nTODAY")
    visual_a = record(
        "visual-a", "A red sign", modality="image", evidence_type="visual_description",
        content_id="image-1", metadata={"is_ai_generated": True},
    )
    visual_b = dict(visual_a, evidence_id="visual-b", extracted_content="A red   sign")

    results = deduplicate_evidence([ocr_a, ocr_b, visual_a, visual_b])

    assert [item["evidence_id"] for item in results] == ["ocr-a", "visual-a"]
    assert results[0]["duplicate_lineage"][0]["evidence_id"] == "ocr-b"
    assert results[1]["duplicate_lineage"][0]["evidence_id"] == "visual-b"


def test_empty_input_and_records_without_ids_are_preserved():
    malformed_a = {"extracted_content": "same"}
    malformed_b = {"extracted_content": "same"}

    assert deduplicate_evidence(None) == []
    assert deduplicate_evidence([]) == []
    results = deduplicate_evidence([None, "bad record", malformed_a, malformed_b])
    assert results == [None, "bad record", malformed_a, malformed_b]


def test_deduplication_after_reranking_keeps_highest_ranked_duplicate():
    first = record("first", "bridge   closed", metadata={"chunk_index": 1}, similarity=0.9)
    second = record("second", "bridge closed", metadata={"chunk_index": 1}, similarity=0.4)

    class RankingScorer:
        def score(self, query, documents):
            return [0.1, 0.9]

    ranked = rerank_evidence("bridge closed", [first, second], scorer=RankingScorer())
    results = deduplicate_evidence(ranked)

    assert [item["evidence_id"] for item in results] == ["second"]
    assert results[0]["similarity"] == 0.4
    assert results[0]["reranking_score"] == 0.9
    assert results[0]["duplicate_lineage"][0]["evidence_id"] == "first"
    assert results[0]["duplicate_lineage"][0]["similarity"] == 0.9


def test_duplicate_lineage_appends_without_overwriting_existing_metadata_or_lineage():
    first = record(
        "first", "same", metadata={"chunk_index": 0, "application": {"keep": True}},
        duplicate_lineage=[{"evidence_id": "prior", "source_url": "https://prior.test"}],
    )
    second = record("second", "same", metadata={"chunk_index": 0, "application": {"keep": True}})

    result = deduplicate_evidence([first, second])[0]

    assert result["metadata"] == {"chunk_index": 0, "application": {"keep": True}}
    assert [entry["evidence_id"] for entry in result["duplicate_lineage"]] == [
        "prior", "second"
    ]
