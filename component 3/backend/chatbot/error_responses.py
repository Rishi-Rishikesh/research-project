"""Map internal failures to stable, safe chatbot error responses."""

from __future__ import annotations

from backend.llm.provider import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMInvalidResponseError,
    LLMModelLoadError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from backend.schemas import ChatbotErrorResponse


def serialize_chatbot_error(error: Exception) -> ChatbotErrorResponse:
    """Return a user-safe error code/message without serializing exception text."""
    if isinstance(error, LLMModelLoadError):
        return ChatbotErrorResponse(
            code="model_loading_failure",
            message="The language model could not be loaded.",
            retryable=True,
        )
    if isinstance(error, LLMConfigurationError):
        return ChatbotErrorResponse(
            code="provider_configuration",
            message="The language model is not configured correctly.",
            retryable=False,
        )
    if isinstance(error, LLMTimeoutError):
        return ChatbotErrorResponse(
            code="request_timeout",
            message="The language model request timed out.",
            retryable=True,
        )
    if isinstance(error, LLMUnavailableError):
        return ChatbotErrorResponse(
            code="provider_unavailable",
            message="The language model service is temporarily unavailable.",
            retryable=True,
        )
    if isinstance(error, LLMInvalidResponseError):
        return ChatbotErrorResponse(
            code="invalid_provider_response",
            message="The language model returned an invalid response.",
            retryable=True,
        )
    if isinstance(error, LLMGenerationError):
        return ChatbotErrorResponse(
            code="generation_failure",
            message="The language model could not generate a response.",
            retryable=True,
        )
    if isinstance(error, (TypeError, ValueError)):
        return ChatbotErrorResponse(
            code="invalid_provider_response",
            message="The language model returned an invalid response.",
            retryable=False,
        )
    return ChatbotErrorResponse(
        code="request_failed",
        message="The request could not be completed.",
        retryable=False,
    )
