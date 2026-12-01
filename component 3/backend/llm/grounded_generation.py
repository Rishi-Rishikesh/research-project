"""Integrate retrieved evidence context with provider-neutral generation.

This layer prepares evidence for a generation request and returns the context
builder's bookkeeping alongside the response. It does not validate generated
claims or guarantee factual grounding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from backend.rag.context_builder import EvidenceContextBuilder

from .explanation import DEFAULT_SYSTEM_INSTRUCTION, generate_explanation
from .output_validation import (
    ABSTENTION_TEXT,
    ClaimAssessment,
    project_claims_to_verbatim_citations,
    validate_generated_output,
)
from .provider import LLMConfigurationError, LLMProvider
from .prompt_budget import PromptBudgetConfig, PromptTokenCount
from .selection import get_llm_provider


@dataclass(frozen=True, slots=True)
class GroundedGenerationResult:
    """Validated response, evidence bookkeeping, and per-claim assessments."""

    explanation: str
    evidence_ids: list[str]
    warnings: list[str]
    claims: list[ClaimAssessment] = field(default_factory=list)
    abstained: bool = False
    prompt_tokens: int | None = None
    prompt_token_count_exact: bool | None = None
    context_window_tokens: int | None = None
    context_window_verified: bool | None = None
    reserved_output_tokens: int | None = None
    safety_margin_tokens: int | None = None
    budget_enforced: bool = False


def generate_grounded_explanation(
    question: str,
    evidence_records: Sequence[Mapping[str, Any]] | None,
    *,
    provider: LLMProvider | None = None,
    context_builder: EvidenceContextBuilder | None = None,
    system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
) -> GroundedGenerationResult:
    """Build retrieved evidence context, generate, and validate before return.

    Empty evidence produces an explicit abstention without a provider call.
    Provider errors are allowed to propagate unchanged. Claim validation is
    deterministic and establishes text support only, not factual correctness.
    """
    if (
        not isinstance(max_new_tokens, int)
        or isinstance(max_new_tokens, bool)
        or max_new_tokens < 1
    ):
        raise ValueError("max_new_tokens must be a positive integer")

    builder = context_builder if context_builder is not None else EvidenceContextBuilder()
    context = builder.build(evidence_records)
    if not context.included_records:
        warnings = [*context.warnings, "No evidence was available; generation was abstained."]
        return GroundedGenerationResult(
            explanation=ABSTENTION_TEXT,
            evidence_ids=list(context.evidence_ids),
            warnings=warnings,
            claims=[],
            abstained=True,
        )

    validation_instruction = (
        f"{system_instruction}\n\n"
        "Return only strict JSON of the form {\"claims\":[{\"claim\":string,"
        "\"citations\":[{\"evidence_id\":string,\"quote\":string}]}]}. "
        "Return exactly one concise claim when evidence answers the question, otherwise "
        "return {\"claims\":[]}. Set the claim to exactly the same text as its quote; "
        "do not paraphrase or add words. Copy the quote verbatim as a contiguous span "
        "from that evidence record, preserving punctuation. "
        "Use only evidence IDs in the supplied "
        "context. Do not output source URLs, source references, or support labels. "
        "Do not present AI-generated visual descriptions as verified facts."
    )

    selected_provider = provider if provider is not None else get_llm_provider()
    raw_config = getattr(selected_provider, "prompt_budget_config", PromptBudgetConfig())
    if not isinstance(raw_config, PromptBudgetConfig):
        raise LLMConfigurationError("provider prompt_budget_config is invalid")
    budget_config = raw_config
    budget_warnings: list[str] = []
    prompt_count: PromptTokenCount | None = None
    budget_enforced = False
    fitted = context

    if budget_config.strict and budget_config.context_window_tokens is None:
        raise LLMConfigurationError(
            "strict prompt budgeting requires an explicitly configured context window"
        )
    if budget_config.strict and not budget_config.context_window_verified:
        raise LLMConfigurationError(
            "strict prompt budgeting requires a verified context window"
        )

    if budget_config.context_window_tokens is None:
        if budget_config.strict:
            raise LLMConfigurationError("strict prompt budgeting is not configured")
        budget_warnings.append(
            "Prompt token budget was not enforced because the provider context window is not configured."
        )
    else:
        if not budget_config.context_window_verified:
            budget_warnings.append(
                "Prompt token budgeting uses an unverified context-window limit."
            )
        available_prompt_tokens = (
            budget_config.context_window_tokens
            - max_new_tokens
            - budget_config.safety_margin_tokens
        )
        if available_prompt_tokens < 1:
            raise LLMConfigurationError(
                "configured context window must exceed reserved output tokens and safety margin"
            )

        count_method = getattr(selected_provider, "count_prompt_tokens", None)
        if not callable(count_method):
            count_method = None

        try:
            prompt_count = (
                count_method(
                    question,
                    system_instruction=validation_instruction,
                    evidence_context=context.formatted_context,
                )
                if count_method is not None
                else None
            )
        except Exception as exc:
            if budget_config.strict:
                raise LLMConfigurationError(
                    f"strict prompt token counting failed ({type(exc).__name__})"
                ) from None
            budget_warnings.append(
                f"Prompt token budget was not enforced because counting failed ({type(exc).__name__})."
            )
            prompt_count = None

        if prompt_count is None:
            if budget_config.strict:
                raise LLMConfigurationError(
                    "strict prompt budgeting requires a compatible provider token counter"
                )
            if not budget_warnings:
                budget_warnings.append(
                    "Prompt token budget was not enforced because the provider has no compatible token counter."
                )
        elif not isinstance(prompt_count, PromptTokenCount):
            raise LLMConfigurationError("provider returned an invalid prompt token count")
        elif budget_config.strict and not prompt_count.exact:
            raise LLMConfigurationError(
                "strict prompt budgeting requires an exact provider-compatible token count"
            )
        else:
            if not prompt_count.exact:
                budget_warnings.append(
                    "Prompt token budget uses an estimate; actual provider token use may differ."
                )

            builder_token_limit = getattr(builder, "max_context_tokens", None)
            builder_token_counter = getattr(builder, "token_counter", None)
            if builder_token_limit is not None and builder_token_counter is None:
                raise LLMConfigurationError(
                    "the context builder's token limit requires its configured token counter"
                )
            combined_token_limit = available_prompt_tokens
            if builder_token_limit is not None:
                combined_token_limit *= builder_token_limit

            def count_complete_prompt(serialized_context: str) -> int:
                nonlocal prompt_count
                count = count_method(
                    question,
                    system_instruction=validation_instruction,
                    evidence_context=serialized_context,
                )
                if not isinstance(count, PromptTokenCount):
                    raise ValueError("provider returned no compatible prompt token count")
                if budget_config.strict and not count.exact:
                    raise ValueError("strict prompt counting returned an estimate")
                prompt_count = count
                if builder_token_limit is None:
                    return count.tokens
                builder_tokens = builder._count_tokens(
                    builder_token_counter, serialized_context
                )
                # Encode both independent limits into one monotonic comparison:
                # value <= prompt_limit * context_limit iff both limits fit.
                return max(
                    count.tokens * builder_token_limit,
                    builder_tokens * available_prompt_tokens,
                )

            try:
                fitted = builder.build(
                    evidence_records,
                    max_context_tokens=combined_token_limit,
                    token_counter=count_complete_prompt,
                )
            except ValueError as exc:
                if "empty context envelope" in str(exc):
                    empty_context = builder.build([])
                    reason = (
                        "All evidence was excluded because the complete prompt envelope "
                        "exceeds the available input-token budget."
                    )
                    fitted = replace(
                        empty_context,
                        excluded_records=list(context.excluded_records),
                        warnings=list(dict.fromkeys([*context.warnings, reason])),
                    )
                    budget_enforced = True
                    # No provider call follows this abstention, so do not do
                    # additional tokenizer work for an envelope that cannot fit.
                    prompt_count = None
                elif "token_counter failed" in str(exc):
                    if budget_config.strict:
                        raise LLMConfigurationError(
                            "strict prompt token counting failed while fitting evidence"
                        ) from None
                    budget_warnings.append(
                        "Prompt token budget was not enforced because counting failed while fitting evidence."
                    )
                    fitted = context
                    prompt_count = None
                else:
                    raise
            else:
                budget_enforced = True
                try:
                    prompt_count = count_method(
                        question,
                        system_instruction=validation_instruction,
                        evidence_context=fitted.formatted_context,
                    )
                    if not isinstance(prompt_count, PromptTokenCount):
                        raise ValueError("provider returned no compatible prompt token count")
                    if budget_config.strict and not prompt_count.exact:
                        raise ValueError("strict prompt counting returned an estimate")
                except Exception as exc:
                    if budget_config.strict:
                        raise LLMConfigurationError(
                            f"strict prompt token counting failed ({type(exc).__name__})"
                        ) from None
                    budget_warnings.append(
                        f"Final prompt token count failed ({type(exc).__name__}); the fitting decision was already enforced."
                    )
                    prompt_count = None
        if context.included_records and prompt_count is not None:
            required = (
                prompt_count.tokens
                + max_new_tokens
                + budget_config.safety_margin_tokens
            )
            if required > budget_config.context_window_tokens:
                raise LLMConfigurationError(
                    "complete prompt exceeds the configured model context window"
                )
        context = fitted

    if not context.included_records:
        warnings = [
            *context.warnings,
            *budget_warnings,
            "No evidence was available within the configured prompt budget; generation was abstained.",
        ]
        return GroundedGenerationResult(
            explanation=ABSTENTION_TEXT,
            evidence_ids=list(context.evidence_ids),
            warnings=warnings,
            claims=[],
            abstained=True,
            prompt_tokens=prompt_count.tokens if prompt_count is not None else None,
            prompt_token_count_exact=prompt_count.exact if prompt_count is not None else None,
            context_window_tokens=budget_config.context_window_tokens,
            context_window_verified=budget_config.context_window_verified,
            reserved_output_tokens=max_new_tokens,
            safety_margin_tokens=budget_config.safety_margin_tokens,
            budget_enforced=budget_enforced,
        )

    raw_output = generate_explanation(
        question,
        evidence_context=context.formatted_context,
        system_instruction=validation_instruction,
        provider=selected_provider,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    raw_output, projected_quote = project_claims_to_verbatim_citations(raw_output, context)
    validation = validate_generated_output(raw_output, context)
    retry_warnings: list[str] = []
    if (
        validation.abstained
        and validation.warnings
        and validation.warnings[0].startswith("Generated output was rejected:")
    ):
        retry_warnings.append("The first structured response failed validation; one strict JSON retry was attempted.")
        retry_instruction = (
            validation_instruction
            + "\n\nSTRICT FORMAT RETRY: Output exactly one valid JSON object with the required keys. "
            "Do not use markdown fences, comments, trailing commas, or text before or after the JSON. "
            "Every evidence_id and quote must be copied exactly from the supplied context."
        )
        retry_output = generate_explanation(
            question,
            evidence_context=context.formatted_context,
            system_instruction=retry_instruction,
            provider=selected_provider,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        retry_output, retry_projected_quote = project_claims_to_verbatim_citations(retry_output, context)
        projected_quote = projected_quote or retry_projected_quote
        retry_validation = validate_generated_output(retry_output, context)
        if not retry_validation.abstained or not retry_validation.warnings[0].startswith(
            "Generated output was rejected:"
        ):
            validation = retry_validation
        else:
            validation = retry_validation
    if projected_quote:
        retry_warnings.append("Displayed claim uses the exact text of a verified cited evidence quote.")
    return GroundedGenerationResult(
        explanation=validation.explanation,
        evidence_ids=list(context.evidence_ids),
        warnings=[*context.warnings, *budget_warnings, *retry_warnings, *validation.warnings],
        claims=validation.claims,
        abstained=validation.abstained,
        prompt_tokens=prompt_count.tokens if prompt_count is not None else None,
        prompt_token_count_exact=prompt_count.exact if prompt_count is not None else None,
        context_window_tokens=budget_config.context_window_tokens,
        context_window_verified=budget_config.context_window_verified,
        reserved_output_tokens=max_new_tokens,
        safety_margin_tokens=budget_config.safety_margin_tokens,
        budget_enforced=budget_enforced,
    )
