"""Lazy Hugging Face Transformers causal language model provider."""

from __future__ import annotations

import os
import math
import time
from typing import Any

from .provider import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMModelLoadError,
    LLMProvider,
    LLMTimeoutError,
    validate_generation_request,
)
from .prompt_budget import PromptBudgetConfig, PromptTokenCount, configured_prompt_budget


class HuggingFaceProvider(LLMProvider):
    """Run a local instruction model, loading components only when needed.

    Prompt limits must be explicitly configured with ``context_window_tokens``
    or ``TRUTHLENS_HF_CONTEXT_WINDOW_TOKENS`` and marked verified with
    ``context_window_verified=True`` or ``TRUTHLENS_HF_CONTEXT_WINDOW_VERIFIED``.
    The shared safety margin and
    strict-mode settings use ``TRUTHLENS_LLM_SAFETY_MARGIN_TOKENS`` and
    ``TRUTHLENS_LLM_STRICT_BUDGETING``. No capacity is inferred from model IDs.
    ``generation_timeout_seconds`` uses Transformers' cooperative ``max_time``;
    it cannot interrupt model loading or a blocked device operation.
    """

    DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str = "auto",
        model: Any | None = None,
        tokenizer: Any | None = None,
        context_window_tokens: int | None = None,
        context_window_verified: bool | None = None,
        safety_margin_tokens: int | None = None,
        strict_budgeting: bool | None = None,
        generation_timeout_seconds: float = 60.0,
    ):
        selected_model = model_name or os.getenv("TRUTHLENS_HF_MODEL") or self.DEFAULT_MODEL
        if not isinstance(selected_model, str) or not selected_model.strip():
            raise LLMConfigurationError("TRUTHLENS_HF_MODEL must not be blank")
        self.model_name = selected_model.strip()
        if not isinstance(device, str) or device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
        self.requested_device = device
        self.device = device
        if (
            not isinstance(generation_timeout_seconds, (int, float))
            or isinstance(generation_timeout_seconds, bool)
            or not math.isfinite(generation_timeout_seconds)
            or generation_timeout_seconds <= 0
        ):
            raise ValueError("generation_timeout_seconds must be a positive number")
        self.generation_timeout_seconds = float(generation_timeout_seconds)
        self._model = model
        self._tokenizer = tokenizer
        self._prompt_budget_config = configured_prompt_budget(
            context_window_env="TRUTHLENS_HF_CONTEXT_WINDOW_TOKENS",
            context_window_tokens=context_window_tokens,
            context_window_verified=context_window_verified,
            safety_margin_tokens=safety_margin_tokens,
            strict=strict_budgeting,
        )
        if (model is None) != (tokenizer is None):
            raise ValueError("model and tokenizer must be supplied together")

    @property
    def prompt_budget_config(self) -> PromptBudgetConfig:
        return self._prompt_budget_config

    def _resolve_device(self, torch: Any) -> str:
        if self.requested_device == "cuda":
            if not torch.cuda.is_available():
                raise LLMConfigurationError("CUDA was requested but is unavailable")
            return "cuda"
        if self.requested_device == "cpu":
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_tokenizer(self) -> Any:
        try:
            from transformers import AutoTokenizer
        except Exception as exc:
            raise LLMConfigurationError(
                f"Transformers tokenizer support is unavailable ({type(exc).__name__})"
            ) from None

        try:
            return AutoTokenizer.from_pretrained(self.model_name)
        except Exception as exc:
            raise LLMModelLoadError(
                f"Could not load tokenizer for '{self.model_name}' ({type(exc).__name__})"
            ) from None

    def _load_components(self) -> tuple[Any, Any]:
        try:
            import torch
            from transformers import AutoModelForCausalLM
        except Exception as exc:
            raise LLMConfigurationError(
                f"Transformers/PyTorch are unavailable ({type(exc).__name__})"
            ) from None

        self.device = self._resolve_device(torch)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            tokenizer = self._tokenizer if self._tokenizer is not None else self._load_tokenizer()
            model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype)
            model.to(self.device)
            model.eval()
        except Exception as exc:
            # Avoid including arbitrary exception text, which could contain
            # local paths, request headers, or authentication material.
            raise LLMModelLoadError(
                f"Could not load Hugging Face model '{self.model_name}' ({type(exc).__name__})"
            ) from None
        return model, tokenizer

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = self._load_tokenizer()
        return self._tokenizer

    def _get_components(self) -> tuple[Any, Any]:
        if self._model is None:
            self._model, self._tokenizer = self._load_components()
        return self._model, self._tokenizer

    @staticmethod
    def _messages(question: str, system_instruction: str, evidence_context: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_instruction},
            {
                "role": "user",
                "content": (
                    f"Question:\n{question.strip()}\n\n"
                    f"Prepared evidence context:\n{evidence_context.strip()}"
                ),
            },
        ]

    @staticmethod
    def _fallback_prompt(question: str, system_instruction: str, evidence_context: str) -> str:
        return (
            f"System instruction:\n{system_instruction.strip()}\n\n"
            f"Question:\n{question.strip()}\n\n"
            f"Prepared evidence context:\n{evidence_context.strip()}\n\nResponse:"
        )

    @classmethod
    def _prepare_input_ids(
        cls,
        tokenizer: Any,
        question: str,
        system_instruction: str,
        evidence_context: str,
    ) -> Any:
        """Render the one prompt representation used by both count and generate."""
        messages = cls._messages(question, system_instruction, evidence_context)
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        encoded = tokenizer(
            cls._fallback_prompt(question, system_instruction, evidence_context),
            return_tensors="pt",
        )
        return encoded["input_ids"]

    def count_prompt_tokens(
        self,
        question: str,
        *,
        system_instruction: str,
        evidence_context: str,
    ) -> PromptTokenCount:
        try:
            tokenizer = self._get_tokenizer()
            input_ids = self._prepare_input_ids(
                tokenizer, question, system_instruction, evidence_context
            )
            return PromptTokenCount(tokens=int(input_ids.shape[-1]), exact=True)
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise LLMConfigurationError(
                f"Could not count the rendered Hugging Face prompt ({type(exc).__name__})"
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
        model, tokenizer = self._get_components()
        started_at = time.monotonic()
        try:
            import torch

            input_ids = self._prepare_input_ids(
                tokenizer, question, system_instruction, evidence_context
            )
            input_ids = input_ids.to(self.device)
            kwargs = {"input_ids": input_ids, "max_new_tokens": max_new_tokens}
            if temperature > 0:
                kwargs.update({"do_sample": True, "temperature": float(temperature)})
            else:
                kwargs["do_sample"] = False
            # Transformers checks max_time between decoding steps. This is
            # cooperative and cannot interrupt model loading or a blocked
            # device kernel; the elapsed-time check below rejects late output.
            kwargs["max_time"] = self.generation_timeout_seconds
            with torch.inference_mode():
                generated = model.generate(**kwargs)
            if time.monotonic() - started_at > self.generation_timeout_seconds:
                raise LLMTimeoutError("Hugging Face generation timed out")
            sequences = getattr(generated, "sequences", generated)
            response_ids = sequences[0][input_ids.shape[-1]:]
            response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
            if not response:
                raise ValueError("model returned an empty response")
            return response
        except LLMGenerationError:
            raise
        except TimeoutError:
            raise LLMTimeoutError("Hugging Face generation timed out") from None
        except Exception as exc:
            raise LLMGenerationError(
                f"Hugging Face generation failed ({type(exc).__name__})"
            ) from None
