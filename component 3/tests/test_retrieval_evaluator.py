import json
import math
import shutil

import pytest

from evaluation.retrieval.evaluator import (
    EvaluationInputError,
    evaluate_query,
    evaluate_rankings,
    load_frozen_qrels,
    load_rankings_snapshot,
)


def test_query_metrics_use_binary_relevance_and_graded_ndcg():
    qrels = {"a": 2, "b": 1, "c": 0, "d": 0}
    result = evaluate_query(qrels, ["c", "a", "b"], k=2)

    assert result.precision_at_k == pytest.approx(0.5)
    assert result.recall_at_k == pytest.approx(0.5)
    assert result.mrr_at_k == pytest.approx(0.5)
    dcg = 3 / math.log2(3)
    idcg = 3 + 1 / math.log2(3)
    assert result.ndcg_at_k == pytest.approx(dcg / idcg)


def test_precision_uses_k_denominator_when_fewer_than_k_results():
    result = evaluate_query({"a": 2, "b": 1, "c": 0}, ["a"], k=5)

    assert result.precision_at_k == pytest.approx(0.2)
    assert result.recall_at_k == pytest.approx(0.5)
    assert result.mrr_at_k == pytest.approx(1.0)


def test_zero_relevant_qrels_have_zero_recall_mrr_and_ndcg():
    result = evaluate_query({"a": 0, "b": 0}, ["a", "b"], k=2)

    assert result.precision_at_k == 0
    assert result.recall_at_k == 0
    assert result.mrr_at_k == 0
    assert result.ndcg_at_k == 0


def test_unknown_retrieved_evidence_is_not_silently_irrelevant():
    with pytest.raises(EvaluationInputError, match="without judgments"):
        evaluate_query({"judged": 1}, ["not-in-qrels"], k=5)


def test_duplicate_ranked_evidence_is_rejected():
    with pytest.raises(EvaluationInputError, match="duplicate evidence IDs"):
        evaluate_query({"a": 2, "b": 0}, ["a", "a"], k=5)


def test_aggregate_is_macro_mean_and_requires_all_queries():
    qrels = {"q1": {"a": 2, "b": 0}, "q2": {"a": 0, "b": 1}}
    result = evaluate_rankings(qrels, {"q1": ["a"], "q2": ["b"]}, k=1)

    assert result["per_query"]["q1"]["precision_at_k"] == 1
    assert result["per_query"]["q2"]["recall_at_k"] == 1
    assert result["aggregate_macro_mean"]["precision_at_k"] == 1
    with pytest.raises(EvaluationInputError, match="missing query rankings"):
        evaluate_rankings(qrels, {"q1": ["a"]}, k=1)


def test_k_must_be_positive_integer():
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_query({"a": 1}, ["a"], k=0)


def test_frozen_benchmark_qrels_load_and_hash_check():
    from evaluation.retrieval.evaluator import DEFAULT_ANNOTATIONS, DEFAULT_MANIFEST

    dataset_id, qrels, evidence_ids = load_frozen_qrels()

    assert dataset_id == "sri-lanka-india-retrieval-evaluation-v1"
    assert len(qrels) == 5
    assert len(evidence_ids) == 8
    assert sum(len(rows) for rows in qrels.values()) == 40

    assert DEFAULT_ANNOTATIONS.exists()


def test_frozen_qrels_reject_csv_hash_mismatch(tmp_path):
    from evaluation.retrieval.evaluator import DEFAULT_ANNOTATIONS, DEFAULT_MANIFEST

    manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8-sig"))
    manifest["annotation"]["csv_sha256"] = "0" * 64
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    csv_path = tmp_path / "annotations.csv"
    shutil.copyfile(DEFAULT_ANNOTATIONS, csv_path)

    with pytest.raises(EvaluationInputError, match="SHA-256"):
        load_frozen_qrels(manifest_path, csv_path)


def test_rankings_snapshot_requires_exact_corpus_inventory(tmp_path):
    path = tmp_path / "rankings.json"
    path.write_text(
        json.dumps(
            {
                "dataset_id": "dataset",
                "corpus_evidence_ids": ["a", "b"],
                "rankings": {"q": ["a"]},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(EvaluationInputError, match="corpus inventory"):
        load_rankings_snapshot(
            path, dataset_id="dataset", query_ids=["q"], evidence_ids=["a", "b", "c"]
        )
