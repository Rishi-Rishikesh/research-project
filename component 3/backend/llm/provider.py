"""Provider-independent LLM generation contract and shared validation."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .prompt_budget import PromptBudgetConfig, PromptTokenCount


class LLMProviderError(RuntimeError):
    """Base class for safe, user-facing LLM provider errors."""


class LLMConfigurationError(LLMProviderError):
    """Required provider configuration is missing or invalid."""


class LLMGenerationError(LLMProviderError):
    """A provider could not generate a valid response."""


class LLMTimeoutError(LLMGenerationError):
    """Provider generation exceeded its configured time limit."""


class LLMUnavailableError(LLMGenerationError):
    """A configured provider could not be reached or is temporarily unavailable."""


class LLMInvalidResponseError(LLMGenerationError):
    """A provider response did not match its expected transport format."""


class LLMModelLoadError(LLMConfigurationError):
    """A local model or tokenizer could not be loaded."""


def validate_generation_request(
    question: str,
    system_instruction: str,
    evidence_context: str,
    max_new_tokens: int,
    temperature: float,
) -> None:
    for name, value in (
        ("question", question),
        ("system_instruction", system_instruction),
        ("evidence_context", evidence_context),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise ValueError("temperature must be a number between 0 and 2")
    if not 0 <= float(temperature) <= 2:
        raise ValueError("temperature must be a number between 0 and 2")


class LLMProvider(ABC):
    """Common interface for local and external text-generation providers.

    Providers can receive evidence context, but this interface does not
    validate factual claims or guarantee grounded output.
    """

    @property
    def prompt_budget_config(self) -> PromptBudgetConfig:
        """Return explicit provider capacity settings, if available."""
        return PromptBudgetConfig()

    def count_prompt_tokens(
        self,
        question: str,
        *,
        system_instruction: str,
        evidence_context: str,
    ) -> PromptTokenCount | None:
        """Count the exact rendered provider prompt when supported.

        Returning ``None`` means this provider has no compatible counter. The
        non-abstract default preserves existing third-party provider classes.
        """
        return None

    def validate_prompt_budget(
        self,
        question: str,
        *,
        system_instruction: str,
        evidence_context: str,
        max_new_tokens: int,
    ) -> PromptTokenCount | None:
        """Validate direct provider calls against configured capacity."""
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens < 1
        ):
            raise ValueError("max_new_tokens must be a positive integer")

        config = self.prompt_budget_config
        if config.context_window_tokens is None and not config.strict:
            return None
        try:
            count = self.count_prompt_tokens(
                question,
                system_instruction=system_instruction,
                evidence_context=evidence_context,
            )
        except Exception as exc:
            if config.strict:
                raise LLMConfigurationError(
                    f"strict prompt token counting failed ({type(exc).__name__})"
                ) from None
            return None
        if config.strict:
            if config.context_window_tokens is None:
                raise LLMConfigurationError(
                    "strict prompt budgeting requires an explicitly configured context window"
                )
            if not config.context_window_verified:
                raise LLMConfigurationError(
                    "strict prompt budgeting requires a verified context window"
                )
            if count is None:
                raise LLMConfigurationError(
                    "strict prompt budgeting requires a compatible provider token counter"
                )
            if not count.exact:
                raise LLMConfigurationError(
                    "strict prompt budgeting requires an exact provider-compatible token count"
                )

        if config.context_window_tokens is None or count is None:
            return count
        required = count.tokens + max_new_tokens + config.safety_margin_tokens
        if required > config.context_window_tokens:
            raise LLMGenerationError(
                "complete prompt exceeds the configured model context window "
                f"({count.tokens} prompt + {max_new_tokens} output + "
                f"{config.safety_margin_tokens} safety tokens > "
                f"{config.context_window_tokens})"
            )
        return count

    @abstractmethod
    def generate(
        self,
        question: str,
        *,
        system_instruction: str,
        evidence_context: str,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        """Generate a response from a question and prepared evidence context."""

