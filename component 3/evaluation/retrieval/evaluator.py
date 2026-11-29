"""Offline metrics for the frozen Sri Lanka-India retrieval benchmark.

This module consumes a verified ranked-results snapshot. It never calls the
production retrieval pipeline and never infers relevance for unjudged IDs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_DATASET_ID = "sri-lanka-india-retrieval-evaluation-v1"
DEFAULT_MANIFEST = Path(__file__).with_name(
    "sri_lanka_india_retrieval_benchmark_v1_manifest.json"
)
DEFAULT_ANNOTATIONS = Path(__file__).with_name(
    "sri_lanka_india_human_annotation_final_v1.csv"
)


class EvaluationInputError(ValueError):
    """Raised when an evaluation input is incomplete or inconsistent."""


@dataclass(frozen=True)
class QueryMetrics:
    precision_at_k: float
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")


def _validate_qrels(qrels: Mapping[str, Mapping[str, int]]) -> None:
    if not isinstance(qrels, Mapping) or not qrels:
        raise EvaluationInputError("qrels must be a non-empty query-to-evidence mapping")
    for query_id, evidence_scores in qrels.items():
        if not isinstance(query_id, str) or not query_id.strip():
            raise EvaluationInputError("qrels contains an invalid query ID")
        if not isinstance(evidence_scores, Mapping) or not evidence_scores:
            raise EvaluationInputError(f"qrels for {query_id!r} must contain judged evidence")
        for evidence_id, score in evidence_scores.items():
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise EvaluationInputError(f"qrels for {query_id!r} contains an invalid evidence ID")
            if not isinstance(score, int) or isinstance(score, bool) or score not in (0, 1, 2):
                raise EvaluationInputError(
                    f"relevance for {query_id!r}/{evidence_id!r} must be an integer from 0 to 2"
                )


def evaluate_query(
    qrels: Mapping[str, int], ranked_evidence_ids: Sequence[str], k: int = 5
) -> QueryMetrics:
    """Calculate P@K, R@K, MRR@K and graded nDCG@K for one query.

    Every returned evidence ID must have a qrel. Unknown IDs fail closed rather
    than being silently counted as irrelevant; duplicate ranked IDs are invalid.
    Precision uses K as its denominator even when fewer than K results are
    returned. A query with no relevant qrels receives zero for recall, MRR and
    nDCG, avoiding division by zero while retaining it in macro averages.
    """
    _validate_k(k)
    if not isinstance(qrels, Mapping) or not qrels:
        raise EvaluationInputError("qrels for a query must be a non-empty mapping")
    for evidence_id, score in qrels.items():
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise EvaluationInputError("qrels contains an invalid evidence ID")
        if not isinstance(score, int) or isinstance(score, bool) or score not in (0, 1, 2):
            raise EvaluationInputError("relevance scores must be integer values from 0 to 2")
    if isinstance(ranked_evidence_ids, (str, bytes)) or not isinstance(ranked_evidence_ids, Sequence):
        raise EvaluationInputError("ranked evidence IDs must be a sequence of strings")
    if any(not isinstance(value, str) or not value.strip() for value in ranked_evidence_ids):
        raise EvaluationInputError("ranked evidence IDs must be non-empty strings")
    if len(set(ranked_evidence_ids)) != len(ranked_evidence_ids):
        raise EvaluationInputError("ranked results contain duplicate evidence IDs")
    unjudged = sorted(set(ranked_evidence_ids) - set(qrels))
    if unjudged:
        raise EvaluationInputError(
            "ranked results contain evidence without judgments for this query: "
            + ", ".join(unjudged)
        )

    top = list(ranked_evidence_ids[:k])
    relevant_ids = {evidence_id for evidence_id, score in qrels.items() if score >= 1}
    hits = sum(evidence_id in relevant_ids for evidence_id in top)
    precision = hits / k
    recall = hits / len(relevant_ids) if relevant_ids else 0.0

    reciprocal_rank = 0.0
    for rank, evidence_id in enumerate(top, start=1):
        if evidence_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    def gain(score: int) -> int:
        return (2**score) - 1

    dcg = sum(
        gain(qrels[evidence_id]) / math.log2(rank + 1)
        for rank, evidence_id in enumerate(top, start=1)
    )
    ideal_scores = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum(
        gain(score) / math.log2(rank + 1)
        for rank, score in enumerate(ideal_scores, start=1)
    )
    ndcg = dcg / idcg if idcg else 0.0

    return QueryMetrics(precision, recall, reciprocal_rank, ndcg)


def evaluate_rankings(
    qrels_by_query: Mapping[str, Mapping[str, int]],
    rankings_by_query: Mapping[str, Sequence[str]],
    k: int = 5,
) -> dict[str, Any]:
    """Evaluate all queries and return per-query and macro-average metrics."""
    _validate_k(k)
    _validate_qrels(qrels_by_query)
    if not isinstance(rankings_by_query, Mapping):
        raise EvaluationInputError("rankings must be a query-to-ranked-ID mapping")
    expected_queries, received_queries = set(qrels_by_query), set(rankings_by_query)
    if expected_queries != received_queries:
        missing = sorted(expected_queries - received_queries)
        extra = sorted(received_queries - expected_queries)
        details = []
        if missing:
            details.append("missing query rankings: " + ", ".join(missing))
        if extra:
            details.append("unknown query rankings: " + ", ".join(extra))
        raise EvaluationInputError("; ".join(details))

    per_query: dict[str, dict[str, float]] = {}
    for query_id in qrels_by_query:
        metrics = evaluate_query(qrels_by_query[query_id], rankings_by_query[query_id], k)
        per_query[query_id] = asdict(metrics)
    metric_names = tuple(next(iter(per_query.values())))
    aggregate = {
        name: sum(per_query[qid][name] for qid in per_query) / len(per_query)
        for name in metric_names
    }
    return {"k": k, "per_query": per_query, "aggregate_macro_mean": aggregate}


def load_frozen_qrels(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    annotations_path: str | Path = DEFAULT_ANNOTATIONS,
) -> tuple[str, dict[str, dict[str, int]], list[str]]:
    """Load qrels only if the frozen manifest and annotation CSV agree."""
    manifest_path, annotations_path = Path(manifest_path), Path(annotations_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationInputError(f"cannot read benchmark manifest: {exc}") from exc
    if manifest.get("frozen") is not True or manifest.get("manifest_status") != "frozen":
        raise EvaluationInputError("benchmark manifest is not frozen")
    dataset_id = manifest.get("dataset_id")
    if dataset_id != DEFAULT_DATASET_ID:
        raise EvaluationInputError(f"unexpected benchmark dataset ID: {dataset_id!r}")
    annotation_info = manifest.get("annotation", {})
    expected_hash = annotation_info.get("csv_sha256")
    actual_hash = hashlib.sha256(annotations_path.read_bytes()).hexdigest().upper()
    if not isinstance(expected_hash, str) or actual_hash != expected_hash.upper():
        raise EvaluationInputError("annotation CSV SHA-256 does not match the frozen manifest")

    query_ids = annotation_info.get("query_ids")
    evidence_ids = annotation_info.get("evidence_ids")
    if not isinstance(query_ids, list) or not isinstance(evidence_ids, list):
        raise EvaluationInputError("manifest is missing query or evidence IDs")
    if len(set(query_ids)) != len(query_ids) or len(set(evidence_ids)) != len(evidence_ids):
        raise EvaluationInputError("manifest contains duplicate query or evidence IDs")

    qrels: dict[str, dict[str, int]] = {query_id: {} for query_id in query_ids}
    try:
        with annotations_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            required = {"query_id", "evidence_id", "relevance_score", "rationale", "annotator"}
            if not required.issubset(reader.fieldnames or []):
                raise EvaluationInputError("annotation CSV is missing required columns")
            rows = list(reader)
    except OSError as exc:
        raise EvaluationInputError(f"cannot read annotation CSV: {exc}") from exc

    expected_pairs = {(qid, eid) for qid in query_ids for eid in evidence_ids}
    observed_pairs: set[tuple[str, str]] = set()
    for row in rows:
        query_id, evidence_id = row["query_id"], row["evidence_id"]
        pair = (query_id, evidence_id)
        if pair not in expected_pairs:
            raise EvaluationInputError(f"annotation has a query/evidence ID outside manifest: {pair!r}")
        if pair in observed_pairs:
            raise EvaluationInputError(f"duplicate annotation pair: {pair!r}")
        observed_pairs.add(pair)
        try:
            score = int(row["relevance_score"])
        except (TypeError, ValueError) as exc:
            raise EvaluationInputError(f"invalid relevance score for {pair!r}") from exc
        if str(score) != row["relevance_score"].strip() or score not in (0, 1, 2):
            raise EvaluationInputError(f"score for {pair!r} must be an integer from 0 to 2")
        if not row["rationale"].strip() or not row["annotator"].strip():
            raise EvaluationInputError(f"annotation rationale or annotator is empty for {pair!r}")
        qrels[query_id][evidence_id] = score
    if observed_pairs != expected_pairs:
        missing = sorted(expected_pairs - observed_pairs)
        raise EvaluationInputError(f"annotation CSV is missing judged pairs: {missing!r}")
    if len(rows) != annotation_info.get("judged_pair_count"):
        raise EvaluationInputError("annotation row count disagrees with the manifest")

    actual_distribution = {
        str(score): sum(value == score for evidence_scores in qrels.values() for value in evidence_scores.values())
        for score in (0, 1, 2)
    }
    if annotation_info.get("score_distribution") != actual_distribution:
        raise EvaluationInputError("annotation score distribution disagrees with the manifest")

    manifest_pair_rows = annotation_info.get("judged_pairs", [])
    if not isinstance(manifest_pair_rows, list) or len(manifest_pair_rows) != len(expected_pairs):
        raise EvaluationInputError("manifest judged-pair list has an unexpected count")
    manifest_pairs = {
        (item.get("query_id"), item.get("evidence_id")): item.get("relevance_score")
        for item in manifest_pair_rows
        if isinstance(item, dict)
    }
    csv_pairs = {
        (query_id, evidence_id): score
        for query_id, evidence_scores in qrels.items()
        for evidence_id, score in evidence_scores.items()
    }
    if len(manifest_pairs) != len(manifest_pair_rows) or manifest_pairs != csv_pairs:
        raise EvaluationInputError("manifest judged pairs/scores disagree with annotation CSV")
    return dataset_id, qrels, evidence_ids


def load_rankings_snapshot(
    path: str | Path,
    *,
    dataset_id: str,
    query_ids: Sequence[str],
    evidence_ids: Sequence[str],
) -> dict[str, list[str]]:
    """Validate a ranking snapshot and its claimed corpus inventory.

    Snapshot format: ``{"dataset_id": ..., "corpus_evidence_ids": [...],
    "rankings": {query_id: [evidence_id, ...]}}``. The full corpus inventory
    must equal the judged benchmark evidence pool; extra or absent corpus IDs
    make this closed-pool evaluation invalid.
    """
    try:
        snapshot = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationInputError(f"cannot read ranked-results snapshot: {exc}") from exc
    if snapshot.get("dataset_id") != dataset_id:
        raise EvaluationInputError("ranked-results dataset ID does not match the frozen benchmark")
    corpus_ids = snapshot.get("corpus_evidence_ids")
    if not isinstance(corpus_ids, list) or any(not isinstance(value, str) for value in corpus_ids):
        raise EvaluationInputError("snapshot must include corpus_evidence_ids as a string list")
    if len(set(corpus_ids)) != len(corpus_ids):
        raise EvaluationInputError("snapshot corpus inventory contains duplicate evidence IDs")
    if set(corpus_ids) != set(evidence_ids):
        missing = sorted(set(evidence_ids) - set(corpus_ids))
        extra = sorted(set(corpus_ids) - set(evidence_ids))
        raise EvaluationInputError(
            f"corpus inventory does not equal judged evidence pool (missing={missing}, extra={extra})"
        )
    rankings = snapshot.get("rankings")
    if not isinstance(rankings, dict) or set(rankings) != set(query_ids):
        raise EvaluationInputError("snapshot rankings must contain exactly the frozen query IDs")
    normalized: dict[str, list[str]] = {}
    for query_id, ids in rankings.items():
        if not isinstance(ids, list) or any(not isinstance(value, str) for value in ids):
            raise EvaluationInputError(f"ranking for {query_id!r} must be a list of evidence IDs")
        unknown = sorted(set(ids) - set(evidence_ids))
        if unknown:
            raise EvaluationInputError(
                f"ranking for {query_id!r} contains unjudged evidence IDs: {unknown}"
            )
        normalized[query_id] = ids
    return normalized


def evaluate_snapshot(
    manifest_path: str | Path,
    annotations_path: str | Path,
    rankings_path: str | Path,
    *,
    k: int = 5,
) -> dict[str, Any]:
    dataset_id, qrels, evidence_ids = load_frozen_qrels(manifest_path, annotations_path)
    rankings = load_rankings_snapshot(
        rankings_path,
        dataset_id=dataset_id,
        query_ids=list(qrels),
        evidence_ids=evidence_ids,
    )
    metrics = evaluate_rankings(qrels, rankings, k=k)
    return {
        "dataset_id": dataset_id,
        "benchmark_version": "v1",
        "k": k,
        "relevance_policy": {
            "precision_recall_mrr": "scores 1 and 2 are relevant",
            "ndcg_gain": "2^relevance_score - 1",
        },
        **metrics,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", required=True, help="verified ranked-results JSON snapshot")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", help="optional JSON output path; defaults to stdout")
    args = parser.parse_args(argv)
    try:
        result = evaluate_snapshot(
            args.manifest, args.annotations, args.rankings, k=args.k
        )
    except (EvaluationInputError, ValueError) as exc:
        print(f"evaluation input error: {exc}", file=sys.stderr)
        return 2
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(serialized, encoding="utf-8")
    else:
        sys.stdout.write(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
