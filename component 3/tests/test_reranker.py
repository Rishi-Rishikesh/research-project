import pytest

from backend.rag.reranker import BM25EvidenceScorer, rerank_evidence


class FixedScorer:
    def __init__(self, scores=None, error=None):
        self.scores = scores
        self.error = error
        self.call = None

    def score(self, query, documents):
        self.call = (query, list(documents))
        if self.error:
            raise self.error
        return self.scores


def test_bm25_orders_query_relevant_text_evidence_first():
    records = [
        {"evidence_id": "unrelated", "extracted_content": "The garden needs water."},
        {"evidence_id": "relevant", "extracted_content": "The city opened a new bridge."},
    ]

    results = rerank_evidence("city bridge", records)

    assert [row["evidence_id"] for row in results] == ["relevant", "unrelated"]
    assert results[0]["reranking_score"] > results[1]["reranking_score"]


def test_bm25_ranks_full_and_partial_matches_with_mixed_case_punctuation():
    records = [
        {"evidence_id": "partial", "extracted_content": "Bridge traffic is slow."},
        {"evidence_id": "full", "extracted_content": "BRIDGE, CLOSED!"},
        {"evidence_id": "unrelated", "extracted_content": "A garden is open."},
    ]

    results = rerank_evidence("bridge, CLOSED!", records)

    assert [row["evidence_id"] for row in results] == ["full", "partial", "unrelated"]
    assert results[0]["reranking_score"] > results[1]["reranking_score"] > results[2]["reranking_score"]


def test_scores_sort_descending_and_ties_keep_original_order():
    records = [
        {"evidence_id": "first", "extracted_content": "one"},
        {"evidence_id": "second", "extracted_content": "two"},
        {"evidence_id": "third", "extracted_content": "three"},
    ]

    results = rerank_evidence("query", records, scorer=FixedScorer([2.0, 5.0, 2.0]))

    assert [row["evidence_id"] for row in results] == ["second", "first", "third"]
    assert [row["reranking_score"] for row in results] == [5.0, 2.0, 2.0]


def test_empty_evidence_returns_empty_even_without_a_query():
    assert rerank_evidence("", []) == []
    assert rerank_evidence("query", None) == []


@pytest.mark.parametrize("query", [None, "", "  \n", 42])
def test_invalid_or_blank_query_is_rejected_when_evidence_exists(query):
    with pytest.raises(ValueError, match="non-empty textual query"):
        rerank_evidence(query, [{"evidence_id": "ev", "extracted_content": "text"}])


@pytest.mark.parametrize("record", [
    {"evidence_id": "missing-text"},
    {"evidence_id": "blank-text", "extracted_content": "  "},
    None,
])
def test_malformed_or_missing_text_is_preserved_after_scored_records(record):
    scorer = FixedScorer([1.0])
    result = rerank_evidence("query", [record, {
        "evidence_id": "valid", "extracted_content": "some evidence"
    }], scorer=scorer)

    assert result[0]["evidence_id"] == "valid"
    assert result[1] == record or result[1]["evidence_id"] == record["evidence_id"]
    if isinstance(result[1], dict):
        assert result[1]["reranking_score"] is None
        assert "reranking_error" in result[1]


def test_ocr_visual_description_and_text_are_all_scored_and_provenance_is_preserved():
    records = [
        {
            "evidence_id": "text", "content_id": "content-text", "modality": "text",
            "evidence_type": "text", "extracted_content": "The source reports a bridge closure.",
            "source_url": "https://example.test/article", "timestamp": 10.5,
            "metadata": {"origin": "article"}, "similarity": 0.96, "distance": 0.04,
        },
        {
            "evidence_id": "ocr", "content_id": "content-image", "modality": "image",
            "evidence_type": "ocr", "extracted_content": "BRIDGE CLOSED",
            "source_url": "https://example.test/image", "timestamp": 12,
            "metadata": {"regions": 1}, "similarity": 0.8,
        },
        {
            "evidence_id": "visual", "content_id": "content-image", "modality": "image",
            "evidence_type": "visual_description", "extracted_content": "A closed bridge with barriers.",
            "source_url": "https://example.test/image", "timestamp": 12,
            "metadata": {"is_ai_generated": True, "is_verified": False}, "similarity": 0.7,
        },
    ]
    scorer = FixedScorer([0.3, 0.9, 0.6])

    results = rerank_evidence("bridge closed", records, scorer=scorer)

    assert [row["evidence_type"] for row in results] == [
        "ocr", "visual_description", "text"
    ]
    original_by_id = {row["evidence_id"]: row for row in records}
    for row in results:
        original = original_by_id[row["evidence_id"]]
        for field in (
            "evidence_id", "content_id", "modality", "evidence_type", "source_url",
            "timestamp", "metadata", "similarity", "distance",
        ):
            if field in original:
                assert row[field] == original[field]
    assert results[0]["similarity"] == 0.8
    assert results[0]["reranking_score"] == 0.9
    assert "probability" not in results[0]
    assert "reranking_score" not in records[0]


def test_scoring_failure_preserves_input_order_and_original_scores():
    records = [
        {"evidence_id": "a", "extracted_content": "alpha", "similarity": 0.2},
        {"evidence_id": "b", "extracted_content": "beta", "similarity": 0.9},
    ]

    results = rerank_evidence(
        "query", records, scorer=FixedScorer(error=RuntimeError("private detail"))
    )

    assert [row["evidence_id"] for row in results] == ["a", "b"]
    assert [row["similarity"] for row in results] == [0.2, 0.9]
    assert all(row["reranking_score"] is None for row in results)
    assert all(row["reranking_error"] == "scoring failed: RuntimeError" for row in results)
    assert all("private detail" not in row["reranking_error"] for row in results)


@pytest.mark.parametrize("scores", [[1.0], [float("nan"), 0.0], [True, 0.0]])
def test_invalid_scorer_output_falls_back_safely(scores):
    records = [
        {"evidence_id": "a", "extracted_content": "alpha"},
        {"evidence_id": "b", "extracted_content": "beta"},
    ]

    results = rerank_evidence("query", records, scorer=FixedScorer(scores))

    assert [row["evidence_id"] for row in results] == ["a", "b"]
    assert all(row["reranking_score"] is None for row in results)
    assert all(row["reranking_error"].startswith("scoring failed:") for row in results)


def test_bm25_configuration_is_validated():
    with pytest.raises(ValueError, match="k1"):
        BM25EvidenceScorer(k1=0)
    with pytest.raises(ValueError, match="b"):
        BM25EvidenceScorer(b=1.1)


def test_bm25_document_length_normalization_prefers_shorter_equal_match():
    scorer = BM25EvidenceScorer()
    short = "bridge"
    long = "bridge " + "filler " * 40

    short_score, long_score = scorer.score("bridge", [short, long])

    assert short_score > long_score


def test_bm25_term_frequency_increases_with_saturation():
    scorer = BM25EvidenceScorer(b=0)
    scores = scorer.score(
        "bridge",
        ["bridge filler", "bridge bridge filler", "bridge bridge bridge filler"],
    )

    assert scores[0] < scores[1] < scores[2]
    assert scores[2] - scores[1] < scores[1] - scores[0]


def test_bm25_inverse_document_frequency_weights_rare_candidate_term_more():
    scorer = BM25EvidenceScorer(b=0)
    common_score, rare_score, other_common_score = scorer.score(
        "common rare",
        ["common filler", "rare filler", "common filler"],
    )

    assert rare_score > common_score
    assert rare_score > other_common_score
    assert common_score == other_common_score


def test_bm25_repeated_query_terms_scale_the_term_contribution():
    scorer = BM25EvidenceScorer()
    once, repeated = scorer.score("bridge", ["bridge"])[0], scorer.score(
        "bridge bridge", ["bridge"]
    )[0]

    assert repeated == pytest.approx(2 * once)


def test_blank_evidence_is_kept_but_does_not_affect_bm25_scores():
    records = [
        {"evidence_id": "blank", "extracted_content": "  \n"},
        {"evidence_id": "match", "extracted_content": "Bridge closed."},
    ]

    results = rerank_evidence("bridge closed", records)

    assert [row["evidence_id"] for row in results] == ["match", "blank"]
    assert results[0]["reranking_score"] > 0
    assert results[1]["reranking_score"] is None
    assert results[1]["reranking_error"] == "missing or blank extracted_content"


def test_bm25_scores_text_ocr_and_visual_descriptions_by_their_text():
    records = [
        {
            "evidence_id": "visual", "modality": "image",
            "evidence_type": "visual_description",
            "extracted_content": "A road barrier stands across the bridge.",
            "metadata": {"is_ai_generated": True, "is_verified": False},
        },
        {
            "evidence_id": "text", "modality": "text", "evidence_type": "text",
            "extracted_content": "The city bridge is closed today.",
            "source_url": "https://example.test/report", "metadata": {"source": "report"},
        },
        {
            "evidence_id": "ocr", "modality": "image", "evidence_type": "ocr",
            "extracted_content": "BRIDGE CLOSED", "source_url": "https://example.test/sign",
            "media_id": "media-7", "metadata": {"regions": 1},
        },
    ]

    results = rerank_evidence("bridge closed", records)

    assert [row["evidence_id"] for row in results] == ["ocr", "text", "visual"]
    assert results[0]["evidence_type"] == "ocr"
    assert results[1]["evidence_type"] == "text"
    assert results[2]["evidence_type"] == "visual_description"
    assert results[0]["media_id"] == "media-7"
    assert results[1]["source_url"] == "https://example.test/report"
    assert results[2]["metadata"] == {"is_ai_generated": True, "is_verified": False}
