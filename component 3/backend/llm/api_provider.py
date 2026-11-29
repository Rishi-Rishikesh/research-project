"""OpenAI-compatible API provider implemented with Python's standard library."""

from __future__ import annotations

import json
import math
import os
import socket
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .provider import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMInvalidResponseError,
    LLMProvider,
    LLMProviderError,
    LLMTimeoutError,
    LLMUnavailableError,
    validate_generation_request,
)
from .prompt_budget import PromptBudgetConfig, PromptTokenCount, configured_prompt_budget


APITokenCounter = Callable[[Sequence[Mapping[str, str]]], int]


class JSONHTTPClient(Protocol):
    def post_json(self, url: str, *, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON and decode a JSON object response."""


class UrllibJSONClient:
    """Synchronous JSON transport with a bounded socket timeout."""

    def __init__(self, timeout: float = 60.0):
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number")
        self.timeout = timeout

    def post_json(self, url: str, *, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                value = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code in {408, 504}:
                raise LLMTimeoutError("LLM API request timed out") from None
            if exc.code in {401, 403}:
                raise LLMConfigurationError("LLM API credentials were rejected") from None
            if exc.code == 429 or exc.code >= 500:
                raise LLMUnavailableError("LLM API provider is temporarily unavailable") from None
            raise LLMGenerationError("LLM API request failed") from None
        except (TimeoutError, socket.timeout) as exc:
            raise LLMTimeoutError("LLM API request timed out") from None
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise LLMTimeoutError("LLM API request timed out") from None
            raise LLMUnavailableError("LLM API provider is unavailable") from None
        except json.JSONDecodeError:
            raise LLMInvalidResponseError("LLM API returned invalid JSON") from None
        except OSError:
            raise LLMUnavailableError("LLM API provider is unavailable") from None
        if not isinstance(value, dict):
            raise LLMInvalidResponseError("LLM API returned an invalid JSON response")
        return value


class APIProvider(LLMProvider):
    """Call an OpenAI-compatible chat-completions endpoint.

    The verified model context limit must be supplied with
    ``context_window_tokens`` or ``TRUTHLENS_API_CONTEXT_WINDOW_TOKENS`` and
    explicitly marked with ``context_window_verified=True`` or
    ``TRUTHLENS_API_CONTEXT_WINDOW_VERIFIED``. A
    compatible message token counter may be injected. Counters are estimates
    unless ``token_counter_is_exact=True`` is explicitly asserted by the
    caller; strict budgeting requires that exact assertion.

    ``request_timeout_seconds`` bounds blocking socket operations. It is not
    a total wall-clock deadline if the server continuously sends data.
    """

    DEFAULT_BASE_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        base_url: str | None = None,
        client: JSONHTTPClient | None = None,
        context_window_tokens: int | None = None,
        context_window_verified: bool | None = None,
        safety_margin_tokens: int | None = None,
        strict_budgeting: bool | None = None,
        token_counter: APITokenCounter | None = None,
        token_counter_is_exact: bool = False,
        request_timeout_seconds: float = 60.0,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("TRUTHLENS_LLM_API_KEY")
        self.model = model if model is not None else os.getenv("TRUTHLENS_LLM_API_MODEL")
        self.base_url = base_url or os.getenv("TRUTHLENS_LLM_API_BASE_URL") or self.DEFAULT_BASE_URL
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise LLMConfigurationError("TRUTHLENS_LLM_API_KEY is required for the API provider")
        if not isinstance(self.model, str) or not self.model.strip():
            raise LLMConfigurationError("TRUTHLENS_LLM_API_MODEL is required for the API provider")
        if not isinstance(self.base_url, str) or not self.base_url.startswith(("https://", "http://")):
            raise LLMConfigurationError("TRUTHLENS_LLM_API_BASE_URL must be an HTTP(S) URL")
        self.model = self.model.strip()
        if (
            not isinstance(request_timeout_seconds, (int, float))
            or isinstance(request_timeout_seconds, bool)
            or not math.isfinite(request_timeout_seconds)
            or request_timeout_seconds <= 0
        ):
            raise ValueError("request_timeout_seconds must be a positive number")
        self.request_timeout_seconds = float(request_timeout_seconds)
        self.client = client or UrllibJSONClient(timeout=self.request_timeout_seconds)
        self._prompt_budget_config = configured_prompt_budget(
            context_window_env="TRUTHLENS_API_CONTEXT_WINDOW_TOKENS",
            context_window_tokens=context_window_tokens,
            context_window_verified=context_window_verified,
            safety_margin_tokens=safety_margin_tokens,
            strict=strict_budgeting,
        )
        if token_counter is not None and not callable(token_counter):
            raise TypeError("token_counter must be callable or None")
        if not isinstance(token_counter_is_exact, bool):
            raise TypeError("token_counter_is_exact must be a bool")
        if token_counter_is_exact and token_counter is None:
            raise ValueError("token_counter_is_exact requires an injected token_counter")
        self.token_counter = token_counter
        self.token_counter_is_exact = token_counter_is_exact

    @property
    def prompt_budget_config(self) -> PromptBudgetConfig:
        return self._prompt_budget_config

    @staticmethod
    def _messages(
        question: str, system_instruction: str, evidence_context: str
    ) -> list[dict[str, str]]:
        user_content = (
            f"Question:\n{question.strip()}\n\n"
            f"Prepared evidence context:\n{evidence_context.strip()}"
        )
        return [
            {"role": "system", "content": system_instruction.strip()},
            {"role": "user", "content": user_content},
        ]

    def count_prompt_tokens(
        self,
        question: str,
        *,
        system_instruction: str,
        evidence_context: str,
    ) -> PromptTokenCount | None:
        if self.token_counter is None:
            return None
        messages = self._messages(question, system_instruction, evidence_context)
        try:
            count = self.token_counter(messages)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("counter returned an invalid token count")
            return PromptTokenCount(count, exact=self.token_counter_is_exact)
        except Exception as exc:
            raise LLMConfigurationError(
                f"API prompt token counting failed ({type(exc).__name__})"
            ) from None

    def generate(
        self,
        question: str,
        *,
        system_instruction: str,
        evidence_context: str,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        validate_generation_request(
            question, system_instruction, evidence_context, max_new_tokens, temperature
        )
        self.validate_prompt_budget(
            question,
            system_instruction=system_instruction,
            evidence_context=evidence_context,
            max_new_tokens=max_new_tokens,
        )
        payload = {
            "model": self.model,
            "messages": self._messages(question, system_instruction, evidence_context),
            "max_tokens": max_new_tokens,
            "temperature": float(temperature),
        }
        try:
            response = self.client.post_json(
                self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                payload=payload,
            )
        except LLMProviderError:
            raise
        except (TimeoutError, socket.timeout):
            raise LLMTimeoutError("LLM API request timed out") from None
        except Exception:
            raise LLMUnavailableError("LLM API provider is unavailable") from None

        try:
            content = response["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError
            return content.strip()
        except Exception:
            # Do not include provider response content or transport details.
            raise LLMInvalidResponseError("LLM API returned an invalid response") from None
