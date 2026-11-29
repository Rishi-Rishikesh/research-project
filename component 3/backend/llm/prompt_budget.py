"""Provider-aware prompt budget configuration and token-count results."""

from __future__ import annotations

import os
from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True, slots=True)
class PromptBudgetConfig:
    """Explicit model capacity and safety policy for one provider instance."""

    context_window_tokens: int | None = None
    context_window_verified: bool = False
    safety_margin_tokens: int = 0
    strict: bool = False

    def __post_init__(self) -> None:
        if self.context_window_tokens is not None and (
            isinstance(self.context_window_tokens, bool)
            or not isinstance(self.context_window_tokens, int)
            or self.context_window_tokens < 1
        ):
            raise ValueError("context_window_tokens must be a positive integer or None")
        if not isinstance(self.context_window_verified, bool):
            raise TypeError("context_window_verified must be a bool")
        if self.context_window_verified and self.context_window_tokens is None:
            raise ValueError("a verified context window must have a configured token limit")
        if (
            isinstance(self.safety_margin_tokens, bool)
            or not isinstance(self.safety_margin_tokens, int)
            or self.safety_margin_tokens < 0
        ):
            raise ValueError("safety_margin_tokens must be a non-negative integer")
        if not isinstance(self.strict, bool):
            raise TypeError("strict must be a bool")


@dataclass(frozen=True, slots=True)
class PromptTokenCount:
    """Input-token count and whether the counter matches provider tokenization."""

    tokens: int
    exact: bool

    def __post_init__(self) -> None:
        if isinstance(self.tokens, bool) or not isinstance(self.tokens, Integral) or self.tokens < 0:
            raise ValueError("tokens must be a non-negative integer")
        if not isinstance(self.exact, bool):
            raise TypeError("exact must be a bool")


def configured_prompt_budget(
    *,
    context_window_env: str,
    context_window_tokens: int | None,
    context_window_verified: bool | None,
    safety_margin_tokens: int | None,
    strict: bool | None,
) -> PromptBudgetConfig:
    """Resolve explicit constructor values and documented environment settings.

    Context windows have no fallback: provider/model names are not used to
    guess capacity. A zero safety margin and non-strict compatibility mode are
    retained unless callers configure them.
    """
    if context_window_tokens is None:
        raw_window = os.getenv(context_window_env)
        if raw_window is not None:
            try:
                context_window_tokens = int(raw_window)
            except ValueError:
                raise ValueError(f"{context_window_env} must be a positive integer") from None

    verified_env = f"{context_window_env.removesuffix('_TOKENS')}_VERIFIED"
    if context_window_verified is None:
        raw_verified = os.getenv(verified_env, "false").strip().lower()
        if raw_verified not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            raise ValueError(f"{verified_env} must be a boolean value")
        context_window_verified = raw_verified in {"true", "1", "yes", "on"}

    if safety_margin_tokens is None:
        raw_margin = os.getenv("TRUTHLENS_LLM_SAFETY_MARGIN_TOKENS")
        if raw_margin is None:
            safety_margin_tokens = 0
        else:
            try:
                safety_margin_tokens = int(raw_margin)
            except ValueError:
                raise ValueError(
                    "TRUTHLENS_LLM_SAFETY_MARGIN_TOKENS must be a non-negative integer"
                ) from None

    if strict is None:
        raw_strict = os.getenv("TRUTHLENS_LLM_STRICT_BUDGETING", "false").strip().lower()
        if raw_strict not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            raise ValueError(
                "TRUTHLENS_LLM_STRICT_BUDGETING must be a boolean value"
            )
        strict = raw_strict in {"true", "1", "yes", "on"}

    return PromptBudgetConfig(
        context_window_tokens=context_window_tokens,
        context_window_verified=context_window_verified,
        safety_margin_tokens=safety_margin_tokens,
        strict=strict,
    )
