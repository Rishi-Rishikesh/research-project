"""Provider-neutral explanation call; evidence preparation belongs elsewhere."""

from __future__ import annotations

from .provider import LLMProvider
from .selection import get_llm_provider


DEFAULT_SYSTEM_INSTRUCTION = (
    "Answer the question using only the prepared evidence context. Do not invent "
    "supporting evidence, source references, URLs, evidence IDs, or factual claims "
    "as verified. Clearly say when the supplied context does not support an answer. "
    "Descriptions marked AI-generated or unverified must remain unverified."
)


def generate_explanation(
    question: str,
    *,
    evidence_context: str,
    system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
    provider: LLMProvider | None = None,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
) -> str:
    """Forward explicit inputs through the selected common provider interface.

    The instruction communicates TruthLens policy, but prompts alone cannot
    guarantee factual grounding. Evidence validation is a later milestone.
    This function does not build or assess evidence context.
    """
    selected = provider or get_llm_provider()
    return selected.generate(
        question,
        system_instruction=system_instruction,
        evidence_context=evidence_context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
