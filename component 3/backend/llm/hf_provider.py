"""Lazy Hugging Face Transformers causal language model provider."""

from __future__ import annotations

import os
import math
import logging
import re
import threading
import time
import traceback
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


logger = logging.getLogger("truthlens.llm.huggingface")


def _redact_diagnostic(text: str, private_values: tuple[str, ...]) -> str:
    """Remove prompts and configured credentials from diagnostic tracebacks."""
    for value in sorted((v for v in private_values if v), key=len, reverse=True):
        text = text.replace(value, "[REDACTED]")
    return text


def _gpu_memory_diagnostic(torch: Any) -> str:
    if not torch.cuda.is_available():
        return "unavailable"
    try:
        device = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(device) / (1024 * 1024)
        reserved = torch.cuda.memory_reserved(device) / (1024 * 1024)
        peak = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        free, total = torch.cuda.mem_get_info(device)
        return (
            f"allocated_mb={allocated:.1f},reserved_mb={reserved:.1f},"
            f"peak_allocated_mb={peak:.1f},free_mb={free / (1024 * 1024):.1f},"
            f"total_mb={total / (1024 * 1024):.1f}"
        )
    except Exception as exc:
        return f"unavailable({type(exc).__name__})"


def _log_generation_failure(
    *, exc: Exception, model_name: str, device: str, torch: Any,
    input_tokens: int | None, output_tokens: int | None,
    private_values: tuple[str, ...],
) -> None:
    trace = _redact_diagnostic(
        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        private_values,
    )
    logger.error(
        "hf_generation_failed model=%s device=%s input_tokens=%s output_tokens=%s "
        "gpu_memory={%s} provider_error=%s: %s\n%s",
        model_name,
        device,
        input_tokens,
        output_tokens,
        _gpu_memory_diagnostic(torch) if torch is not None else "unavailable",
        type(exc).__name__,
        _redact_diagnostic(str(exc), private_values),
        trace,
    )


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
    # Verified from the loaded Qwen2.5-1.5B-Instruct config in this deployment.
    DEFAULT_CONTEXT_WINDOW_TOKENS = 32_768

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
        self._load_lock = threading.Lock()
        self._generation_lock = threading.Lock()
        window_env = "TRUTHLENS_HF_CONTEXT_WINDOW_TOKENS"
        verified_env = "TRUTHLENS_HF_CONTEXT_WINDOW_VERIFIED"
        margin_env = "TRUTHLENS_LLM_SAFETY_MARGIN_TOKENS"
        strict_env = "TRUTHLENS_LLM_STRICT_BUDGETING"
        use_verified_model_default = (
            self.model_name == self.DEFAULT_MODEL
            and context_window_tokens is None
            and os.getenv(window_env) is None
            and context_window_verified is None
            and os.getenv(verified_env) is None
        )
        if use_verified_model_default:
            context_window_tokens = self.DEFAULT_CONTEXT_WINDOW_TOKENS
            context_window_verified = True
        if safety_margin_tokens is None and os.getenv(margin_env) is None:
            safety_margin_tokens = 512 if use_verified_model_default else 0
        if strict_budgeting is None and os.getenv(strict_env) is None:
            strict_budgeting = use_verified_model_default or (
                context_window_tokens is not None
                and (
                    context_window_verified is True
                    or os.getenv(verified_env, "").strip().lower() in {"true", "1", "yes", "on"}
                )
            )
        self._prompt_budget_config = configured_prompt_budget(
            context_window_env=window_env,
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
            with self._load_lock:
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
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            # Transformers releases differ here: some return the tensor
            # directly, while newer releases can return a BatchEncoding.
            return getattr(rendered, "input_ids", rendered)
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
        input_token_count = None
        output_token_count = None
        torch = None
        try:
            import torch

            input_ids = self._prepare_input_ids(
                tokenizer, question, system_instruction, evidence_context
            )
            input_token_count = int(input_ids.shape[-1])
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
            # The app reuses one model across requests. Serialize decoding to
            # avoid overlapping GPU generation buffers on constrained devices.
            with self._generation_lock, torch.inference_mode():
                generated = model.generate(**kwargs)
            sequences = getattr(generated, "sequences", generated)
            output_token_count = max(0, int(sequences.shape[-1]) - input_token_count)
            if time.monotonic() - started_at > self.generation_timeout_seconds:
                raise LLMTimeoutError("Hugging Face generation timed out")
            response_ids = sequences[0][input_ids.shape[-1]:]
            response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
            if not response:
                raise ValueError("model returned an empty response")
            logger.info(
                "hf_generation_completed model=%s device=%s input_tokens=%s "
                "output_tokens=%s elapsed_seconds=%.2f gpu_memory={%s}",
                self.model_name,
                self.device,
                input_token_count,
                output_token_count,
                time.monotonic() - started_at,
                _gpu_memory_diagnostic(torch),
            )
            return response
        except LLMGenerationError as exc:
            private_values = [question, system_instruction, evidence_context]
            private_values.extend(
                value
                for name, value in os.environ.items()
                if re.search(r"(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", name, re.IGNORECASE)
            )
            _log_generation_failure(
                exc=exc, model_name=self.model_name, device=self.device, torch=torch,
                input_tokens=input_token_count, output_tokens=output_token_count,
                private_values=tuple(private_values),
            )
            raise
        except TimeoutError as exc:
            _log_generation_failure(
                exc=exc, model_name=self.model_name, device=self.device, torch=torch,
                input_tokens=input_token_count, output_tokens=output_token_count,
                private_values=(question, system_instruction, evidence_context),
            )
            raise LLMTimeoutError("Hugging Face generation timed out") from exc
        except Exception as exc:
            private_values = [question, system_instruction, evidence_context]
            private_values.extend(
                value
                for name, value in os.environ.items()
                if re.search(r"(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", name, re.IGNORECASE)
            )
            _log_generation_failure(
                exc=exc, model_name=self.model_name, device=self.device, torch=torch,
                input_tokens=input_token_count, output_tokens=output_token_count,
                private_values=tuple(private_values),
            )
            raise LLMGenerationError(
                f"Hugging Face generation failed ({type(exc).__name__})"
            ) from exc
