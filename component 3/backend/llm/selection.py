"""Environment-based selection for the provider-independent LLM interface."""

from __future__ import annotations

import os

from .api_provider import APIProvider
from .hf_provider import HuggingFaceProvider
from .provider import LLMConfigurationError, LLMProvider


def get_llm_provider(provider_name: str | None = None) -> LLMProvider:
    """Create a provider without loading a local model or making an API call."""
    selected = (provider_name or os.getenv("TRUTHLENS_LLM_PROVIDER", "huggingface")).strip().lower()
    if selected in {"huggingface", "hf"}:
        return HuggingFaceProvider(model_name=os.getenv("TRUTHLENS_HF_MODEL"))
    if selected == "api":
        return APIProvider()
    raise LLMConfigurationError(
        "TRUTHLENS_LLM_PROVIDER must be 'huggingface' or 'api'"
    )
