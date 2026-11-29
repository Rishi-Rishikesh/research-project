# Retrieval evaluation pilot - M9.2.6 annotation worksheet preparation

## Status

The researcher selected **all five replacement proposals**, including `rp-v1-003`, and retained the revised wording for `rp-v1-005`. The original five queries and original qrels remain unchanged. The selection decision is recorded in `benchmark_manifest_v1.json` (`approval_status: query_selection_approved_by_researcher`).

Annotation has **not started**. All relevance scores, rationales, and annotator fields remain null. The benchmark is **not frozen** (`frozen: false`). This is an annotation-ready candidate pool, not a completed or metrics-ready benchmark.

## Selected proposed queries

The manifest selects `rp-v1-001` through `rp-v1-005`. These proposal IDs retain their links to the original query IDs rq-001 through rq-005. The proposals remain in the separate versioned proposal file; no proposal was copied into or activated in `queries.jsonl`.

- `rp-v1-001`: NASA's 2027 eclipse catalogue detail.
- `rp-v1-002`: Peschak's account of his shark photograph during Hurricane Irene.
- `rp-v1-003`: later storm-related recirculations described by Peschak.
- `rp-v1-004`: the identified AFP Fact Check report about the Jamaica/Hurricane Melissa video.
- `rp-v1-005`: retained with the revised wording that explicitly names WHO's 2020 Q&A and asks about the formulations tested in the two clinical studies.

**Overlap note:** `rp-v1-002` and `rp-v1-003` use the same National Geographic source and may have overlapping information needs. The researcher chose to retain both for this pilot. Interpret their results with that overlap in mind; do not treat them as independent source coverage.

## Evidence and annotation pool

The candidate pool contains six evidence documents: NASA, National Geographic, WHO, two clinical study records, and AFP Fact Check. IDs and provenance are listed in `evidence.jsonl` and `replacement_evidence_v1.jsonl`; query source-basis links are in `replacement_proposals_v1.jsonl` and the manifest.

`replacement_qrels_template_v1.jsonl` contains **30 pairs**, the full cross product of five selected proposed queries and six evidence documents. Pair inclusion is only for human review; it does not mark relevance. All relevance scores, annotation rationales, and annotator IDs/roles are null. The original `qrels_template.jsonl` is separate and remains unchanged with its original six blank rows.

The pool has plausible source-basis candidates and cross-topic documents that may serve as non-relevant candidates, but only human annotators can establish relevance. Because the query prompts were drafted from known documents and the pool is small, use the results as exploratory pilot data rather than a broad estimate of retrieval quality.

## Human annotation

Score each query-evidence pair in `human_annotation_worksheet_v1.csv` using this scale. Leave the score, rationale, and annotator cells blank until a human annotates the pair. Record one score per pair:

- `0` — Not relevant.
- `1` — Partially relevant.
- `2` — Relevant.
- `3` — Highly relevant.

Annotators should review query/document pairs without retrieval rank or score where practical, provide a rationale, and record an approved role or pseudonymous ID. Use a second reviewer and adjudicate disagreements where feasible. A source-basis link is not a relevance judgment. Do not use C1/C2 labels or retrieval scores as qrels.

Keep the formulation differences in `rp-v1-005` explicit: WHO guidance discusses eating garlic, one trial tests fortified garlic-extract capsules, and the other tests a multi-ingredient garlic-based capsule. Neither trial tested garlic water. The WHO Q&A is dated 2020-08-14 and is no longer updated; the revised query asks what that historical page said.

After annotation and adjudication, update the manifest's annotation status and create a frozen, versioned snapshot only when the researcher approves it. No metrics should be reported before then.

## Human annotation worksheet

`human_annotation_worksheet_v1.csv` is a convenience worksheet generated from the approved selection in the manifest. It contains the complete cross product of five query IDs and six evidence IDs: **30 unique query-evidence pairs**. Each row includes the full proposed query text, evidence ID and title, the available evidence summary/excerpt, and source URL. The `relevance_score`, `rationale`, and `annotator` cells are intentionally blank.

For every row, review the cited source and judge how useful that evidence is for the query's information need. Enter one score from the 0-3 scale above, a concise rationale, and an approved annotator ID or role. Leave no row silently unreviewed: if a pair cannot be judged, record that outside the score fields and refer it to the annotation lead. Do not infer a score from the source-basis link or the ordering of rows. In particular, rp-v1-002 and rp-v1-003 share a source; review and score their rows independently.

Keep this CSV as the working worksheet. Do not overwrite the JSONL qrels templates during annotation. After review and adjudication, transfer approved judgments into a separately versioned qrels file, update annotation status in the manifest, and obtain researcher approval before any benchmark freeze. At present `annotation_status` remains `not_started` and `frozen` remains false.


## M9.3 — frozen Sri Lanka-India benchmark evaluator

The instructions above describe the earlier retrieval pilot and its unannotated 30-pair worksheet. The separately frozen benchmark is `sri-lanka-india-retrieval-evaluation-v1`, defined by `sri_lanka_india_retrieval_benchmark_v1_manifest.json` and judged in `sri_lanka_india_human_annotation_final_v1.csv`. Its candidate pool has five queries and eight evidence IDs (40 judgments). Its rubric is 0 = unrelated, 1 = partially relevant, and 2 = directly relevant.

`evaluator.py` calculates metrics from a saved ranked-results snapshot; it does not call `retrieve_evidence()` or access the database. It verifies that the manifest is frozen, the annotation CSV hash matches the manifest, all 40 manifest judgments match the CSV, and the ranked snapshot declares exactly the same dataset and evidence inventory. Unknown, unjudged, or duplicate retrieved IDs are errors; they are never silently assigned relevance 0.

### Readiness gate

Do not create or evaluate a ranked snapshot until the source evidence records and their embeddings have been loaded into the retrieval corpus under the exact benchmark dataset ID and all eight evidence IDs have been checked. Include the complete set of evidence IDs for that dataset in the snapshot. The current readiness report records that the database has no matching dataset or evidence records, so final retrieval evaluation is not ready to run.

The existing retrieval API accepts each query's `query_text` and an optional `dataset_id` without any production code change. Once the corpus is verified, the normal call shape is:

```python
from backend.rag.retrieval import retrieve_evidence

results = retrieve_evidence(
    query_text,
    top_k=5,
    dataset_id="sri-lanka-india-retrieval-evaluation-v1",
)
```

The resulting evidence IDs, in returned order, can be placed in a ranked snapshot with this structure. `corpus_evidence_ids` must come from an inventory of the verified dataset, not from the annotation CSV alone. Include all five query IDs in `rankings`, even if a verified retrieval returns an empty list.

```json
{
  "dataset_id": "sri-lanka-india-retrieval-evaluation-v1",
  "corpus_evidence_ids": ["... all eight verified IDs ..."],
  "rankings": {
    "lk-v1-001": ["evidence-id-at-rank-1", "evidence-id-at-rank-2"],
    "lk-v1-002": [],
    "lk-v1-003": [],
    "lk-v1-004": [],
    "lk-v1-005": []
  }
}
```

### Run metrics

After the readiness gate passes and a ranked snapshot has been saved, run from the repository root (K defaults to 5):

```powershell
.venv/Scripts/python.exe -m evaluation.retrieval.evaluator `
  --rankings evaluation/retrieval/ranked_results_snapshot.json `
  --k 5 `
  --output evaluation/retrieval/metrics_k5.json
```

Use `--k N` for another positive cutoff. The evaluator reports each metric for each query plus an unweighted macro mean across the five queries.

Metric definitions and denominator rules:

- **Precision@K:** retrieved relevant results in the first K divided by K. A short result list keeps K as the denominator; unfilled positions add no hits.
- **Recall@K:** relevant results retrieved in the first K divided by all score-1-or-2 judgments for that query.
- **MRR@K:** reciprocal rank of the first score-1-or-2 result within the first K; zero if none is found there.
- **nDCG@K:** DCG divided by ideal DCG using graded gain `2^score - 1` and rank discount `log2(rank + 1)`.
- If a query has no relevant judgments, its Recall@K, MRR@K, and nDCG@K are defined as 0 to avoid a zero denominator; it remains in the macro mean.
- Aggregates are arithmetic means of per-query scores, so each query has equal weight. Scores 1 and 2 are relevant for Precision, Recall, and MRR; nDCG uses all three grades.

Only the human annotation CSV is used as retrieval qrels. Classification ground-truth labels, predictions, and model scores are not read by the evaluator. No final evaluation should be run until the corpus IDs and dataset scope have been verified.

Metric unit tests use controlled examples and can be run with:

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_retrieval_evaluator.py
```
