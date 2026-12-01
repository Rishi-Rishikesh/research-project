"""Application entry point for the TruthLens C3 retrieval/explanation flow."""

from collections.abc import Callable
from typing import Any

from backend.llm import GroundedGenerationResult, LLMProvider, generate_grounded_explanation
from backend.rag.retrieval import retrieve_evidence


def _grounded_result_payload(result: GroundedGenerationResult) -> dict[str, Any]:
    """Return a JSON-friendly view of the validated grounded result.

    Citation evidence IDs refer to the supplied records. Quotes are validated
    by the generation pipeline but are not retained in its public result type.
    """
    return {
        "explanation": result.explanation,
        "evidence_ids": list(result.evidence_ids),
        "claims": [
            {
                "claim": claim.claim,
                "support_status": claim.support_status,
                "citations": [
                    {"evidence_id": evidence_id}
                    for evidence_id in claim.evidence_ids
                ],
                "provenance": list(claim.provenance),
                "reason": claim.reason,
            }
            for claim in result.claims
        ],
        "warnings": list(result.warnings),
        "abstained": result.abstained,
        "prompt_budget": {
            "prompt_tokens": result.prompt_tokens,
            "token_count_exact": result.prompt_token_count_exact,
            "context_window_tokens": result.context_window_tokens,
            "context_window_verified": result.context_window_verified,
            "reserved_output_tokens": result.reserved_output_tokens,
            "safety_margin_tokens": result.safety_margin_tokens,
            "enforced": result.budget_enforced,
        },
    }


def run_c3(
    c3_input,
    question: str | None = None,
    *,
    explanation_generator: Callable[[dict[str, Any]], Any] | None = None,
    provider: LLMProvider | None = None,
    max_new_tokens: int = 256,
    rerank: bool = False,
    deduplicate: bool = True,
    prioritize_named_sources: bool = True,
) -> dict[str, Any]:
    """Retrieve evidence and return a grounded or legacy-generated C3 result.

    When ``explanation_generator`` is supplied, it receives the same legacy
    context dictionary as before. Otherwise the grounded-generation pipeline
    receives only a textual question and raw retrieved evidence; input labels,
    credibility values, and XAI outputs are kept out of that evidence prompt.
    The grounded pipeline constructs the M7.4 context, validates citations, and
    reports abstention without this function inventing a successful answer.
    """
    content = c3_input.content
    if question is not None and not isinstance(question, str):
        raise TypeError("question must be a string or None")

    explicit_question = question.strip() if isinstance(question, str) and question.strip() else None
    textual_content = content.strip() if isinstance(content, str) and content.strip() else None
    query_parts = [value for value in (textual_content, explicit_question) if value]
    query = "\n".join(query_parts)
    if not query:
        if c3_input.modality == "image":
            raise ValueError("image-only inputs require a separate textual question or claim")
        raise ValueError("a non-empty textual query is required for retrieval")

    # An explicit question wins. Text content is a reasonable fallback for
    # text-bearing inputs; image-only inputs still require a separate question.
    generation_question = explicit_question or textual_content
    if generation_question is None:
        raise ValueError("image-only inputs require a separate textual question or claim")

    if not isinstance(rerank, bool):
        raise TypeError("rerank must be a bool")
    if not isinstance(deduplicate, bool):
        raise TypeError("deduplicate must be a bool")
    if not isinstance(prioritize_named_sources, bool):
        raise TypeError("prioritize_named_sources must be a bool")
    retrieval_options: dict[str, Any] = {}
    if c3_input.dataset_id is not None:
        retrieval_options["dataset_id"] = c3_input.dataset_id
    if rerank:
        retrieval_options["rerank"] = True
    if deduplicate:
        retrieval_options["deduplicate"] = True
    if prioritize_named_sources:
        retrieval_options["prioritize_named_sources"] = True
    evidence = retrieve_evidence(query=query, **retrieval_options)

    legacy_context = {
        "content": content,
        "prediction": c3_input.prediction,
        "ground_truth": c3_input.ground_truth,
        "credibility_score": c3_input.credibility_score,
        "xai_outputs": c3_input.xai_outputs,
        "evidence": evidence,
        "question": question,
        "input_source": c3_input.input_source,
    }

    generation_payload = None
    if explanation_generator is not None:
        # Preserve the existing one-argument callback contract and context keys.
        response = explanation_generator(legacy_context)
    else:
        generated = generate_grounded_explanation(
            question=generation_question,
            evidence_records=evidence,
            provider=provider,
            max_new_tokens=max_new_tokens,
        )
        response = generated.explanation
        generation_payload = _grounded_result_payload(generated)

    # These legacy C2 fields remain separate response metadata for compatibility.
    # They are not inserted into the grounded explanation or evidence context.
    result = {
        "content_id": c3_input.content_id,
        "explanation": response,
        "evidence": evidence,
        "prediction": c3_input.prediction,
        "ground_truth": c3_input.ground_truth,
        "credibility_score": c3_input.credibility_score,
        "xai_outputs": c3_input.xai_outputs,
        "metadata": c3_input.metadata,
        "input_source": c3_input.input_source,
        "dataset_id": c3_input.dataset_id,
        "source_url": c3_input.source_url,
        "media_path": c3_input.media_path,
        "modality": c3_input.modality,
    }
    if generation_payload is not None:
        result["grounded_generation"] = generation_payload
    return result
