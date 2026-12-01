import json

import pytest

from backend.llm import APIProvider, HuggingFaceProvider, LLMConfigurationError, LLMGenerationError
from backend.llm.grounded_generation import generate_grounded_explanation
from backend.llm.prompt_budget import PromptBudgetConfig, PromptTokenCount
from backend.llm.provider import LLMProvider


def evidence(evidence_id, content):
    return {
        "evidence_id": evidence_id,
        "content_id": f"content-{evidence_id}",
        "dataset_id": "ds-1",
        "extracted_content": content,
        "evidence_type": "text",
        "modality": "text",
        "source_url": f"https://evidence.test/{evidence_id}",
        "processing_status": "succeeded",
        "similarity": 0.8,
        "distance": 0.2,
        "metadata": {"source_reference": evidence_id},
    }


class CountingProvider(LLMProvider):
    def __init__(self, *, context_window_tokens=None, safety_margin_tokens=0, strict=True, exact=True, error=None):
        self._prompt_budget_config = PromptBudgetConfig(
            context_window_tokens=context_window_tokens,
            context_window_verified=context_window_tokens is not None,
            safety_margin_tokens=safety_margin_tokens,
            strict=strict,
        )
        self.exact = exact
        self.error = error
        self.count_calls = []
        self.requests = []

    @property
    def prompt_budget_config(self):
        return self._prompt_budget_config

    def count_prompt_tokens(self, question, *, system_instruction, evidence_context):
        if self.error:
            raise RuntimeError("counter private detail")
        messages = [
            {"role": "system", "content": system_instruction.strip()},
            {
                "role": "user",
                "content": (
                    f"Question:\n{question.strip()}\n\n"
                    f"Prepared evidence context:\n{evidence_context.strip()}"
                ),
            },
        ]
        self.count_calls.append(messages)
        return PromptTokenCount(
            len(json.dumps(messages, ensure_ascii=False, separators=(",", ":"))),
            exact=self.exact,
        )

    def generate(
        self,
        question,
        *,
        system_instruction,
        evidence_context,
        max_new_tokens=512,
        temperature=0.2,
    ):
        self.requests.append({
            "question": question,
            "system_instruction": system_instruction,
            "evidence_context": evidence_context,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        })
        records = json.loads(evidence_context)["records"]
        if records:
            record = records[0]
            quote = record["content"]
            output = {"claims": [{
                "claim": quote,
                "citations": [{"evidence_id": record["evidence_id"], "quote": quote}],
            }]}
        else:
            output = {"claims": []}
        return json.dumps(output)


class FakeTokenizer:
    def __init__(self):
        self.template_calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append((messages, kwargs))
        # Deterministic token IDs stand in for the selected model tokenizer.
        import torch

        return torch.tensor([[11, 22, 33]])

    def decode(self, tokens, *, skip_special_tokens):
        return "generated"


class FallbackTokenizer:
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, *, return_tensors):
        self.prompts.append(prompt)
        import torch

        return {"input_ids": torch.tensor([[1, 2, 3, 4]])}

    def decode(self, tokens, *, skip_special_tokens):
        return "generated"


class FakeModel:
    def __init__(self):
        self.generate_calls = []

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        import torch

        return torch.tensor([[11, 22, 33, 44]])

    def to(self, device):
        return self

    def eval(self):
        return self


class FakeAPIClient:
    def __init__(self):
        self.request = None

    def post_json(self, url, *, headers, payload):
        self.request = payload
        return {"choices": [{"message": {"content": "response"}}]}


def test_prompt_budget_config_validates_window_margin_and_strict_flag():
    with pytest.raises(ValueError, match="context_window_tokens"):
        PromptBudgetConfig(context_window_tokens=0)
    with pytest.raises(ValueError, match="safety_margin_tokens"):
        PromptBudgetConfig(safety_margin_tokens=-1)
    with pytest.raises(TypeError, match="strict"):
        PromptBudgetConfig(strict=1)


def test_provider_budget_configuration_uses_explicit_environment_values(monkeypatch):
    monkeypatch.setenv("TRUTHLENS_HF_CONTEXT_WINDOW_TOKENS", "8192")
    monkeypatch.setenv("TRUTHLENS_HF_CONTEXT_WINDOW_VERIFIED", "true")
    monkeypatch.setenv("TRUTHLENS_LLM_SAFETY_MARGIN_TOKENS", "128")
    monkeypatch.setenv("TRUTHLENS_LLM_STRICT_BUDGETING", "true")
    provider = HuggingFaceProvider(model_name="test/no-download")

    assert provider.prompt_budget_config == PromptBudgetConfig(
        context_window_tokens=8192, context_window_verified=True,
        safety_margin_tokens=128, strict=True
    )


def test_default_qwen_uses_verified_config_window_and_strict_budgeting(monkeypatch):
    for name in (
        "TRUTHLENS_HF_CONTEXT_WINDOW_TOKENS",
        "TRUTHLENS_HF_CONTEXT_WINDOW_VERIFIED",
        "TRUTHLENS_LLM_SAFETY_MARGIN_TOKENS",
        "TRUTHLENS_LLM_STRICT_BUDGETING",
    ):
        monkeypatch.delenv(name, raising=False)

    provider = HuggingFaceProvider()

    assert provider.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert provider.prompt_budget_config == PromptBudgetConfig(
        context_window_tokens=32768,
        context_window_verified=True,
        safety_margin_tokens=512,
        strict=True,
    )


def test_huggingface_count_and_generation_use_the_same_chat_template():
    tokenizer = FakeTokenizer()
    model = FakeModel()
    provider = HuggingFaceProvider(
        model_name="test/no-download",
        model=model,
        tokenizer=tokenizer,
        device="cpu",
        context_window_tokens=10,
        context_window_verified=True,
        safety_margin_tokens=2,
        strict_budgeting=True,
    )

    count = provider.count_prompt_tokens(
        "Question?", system_instruction="System policy.", evidence_context="{\"records\":[]}"
    )
    response = provider.generate(
        "Question?", system_instruction="System policy.", evidence_context="{\"records\":[]}",
        max_new_tokens=5, temperature=0,
    )

    assert count == PromptTokenCount(tokens=3, exact=True)
    assert response == "generated"
    assert len(tokenizer.template_calls) == 3
    assert tokenizer.template_calls[0] == tokenizer.template_calls[1] == tokenizer.template_calls[2]
    assert tokenizer.template_calls[0][1] == {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": "pt",
    }
    assert model.generate_calls[0]["max_new_tokens"] == 5


def test_huggingface_fallback_prompt_is_shared_by_count_and_generation(monkeypatch):
    tokenizer = FallbackTokenizer()
    model = FakeModel()
    provider = HuggingFaceProvider(
        model_name="test/no-download", model=model, tokenizer=tokenizer, device="cpu",
        context_window_tokens=20, context_window_verified=True, strict_budgeting=True,
    )

    count = provider.count_prompt_tokens(
        "Question?", system_instruction="Policy.", evidence_context="Evidence JSON."
    )
    provider.generate(
        "Question?", system_instruction="Policy.", evidence_context="Evidence JSON.",
        max_new_tokens=5,
    )

    assert count == PromptTokenCount(tokens=4, exact=True)
    assert tokenizer.prompts[0] == tokenizer.prompts[1] == (
        "System instruction:\nPolicy.\n\nQuestion:\nQuestion?\n\n"
        "Prepared evidence context:\nEvidence JSON.\n\nResponse:"
    )


def test_huggingface_budget_includes_output_reservation_and_safety_margin():
    tokenizer = FakeTokenizer()
    provider = HuggingFaceProvider(
        model_name="test/no-download",
        model=FakeModel(),
        tokenizer=tokenizer,
        device="cpu",
        context_window_tokens=10,
        context_window_verified=True,
        safety_margin_tokens=2,
        strict_budgeting=True,
    )
    # Prompt=3, output reservation=5, margin=2 is an exact fit.
    provider.generate(
        "Q", system_instruction="S", evidence_context="E", max_new_tokens=5
    )

    too_small = HuggingFaceProvider(
        model_name="test/no-download",
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        device="cpu",
        context_window_tokens=9,
        context_window_verified=True,
        safety_margin_tokens=2,
        strict_budgeting=True,
    )
    with pytest.raises(LLMGenerationError, match="complete prompt exceeds"):
        too_small.generate("Q", system_instruction="S", evidence_context="E", max_new_tokens=5)


def test_huggingface_requires_explicit_context_limit_and_stays_lazy_when_missing():
    provider = HuggingFaceProvider(
        model_name="test/no-download", strict_budgeting=True
    )
    assert provider._tokenizer is None
    assert provider._model is None
    with pytest.raises(LLMConfigurationError, match="explicitly configured context window"):
        generate_grounded_explanation(
            "Question?", [evidence("ev-1", "Brief fact.")], provider=provider
        )
    assert provider._tokenizer is None
    assert provider._model is None


def test_empty_context_does_not_load_huggingface_tokenizer_or_model():
    provider = HuggingFaceProvider(model_name="test/no-download", strict_budgeting=True)

    result = generate_grounded_explanation("Question?", [], provider=provider)

    assert result.abstained is True
    assert provider._tokenizer is None
    assert provider._model is None


def test_huggingface_token_counting_does_not_load_model(monkeypatch):
    provider = HuggingFaceProvider(
        model_name="test/no-download", context_window_tokens=100,
        context_window_verified=True, strict_budgeting=True,
    )
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(provider, "_load_tokenizer", lambda: tokenizer)

    count = provider.count_prompt_tokens(
        "Question?", system_instruction="Policy.", evidence_context="Evidence."
    )

    assert count == PromptTokenCount(tokens=3, exact=True)
    assert provider._tokenizer is tokenizer
    assert provider._model is None


def test_full_prompt_budget_keeps_exact_fit_and_excludes_oversized_ranked_record():
    small = evidence("small", "Brief fact.")
    measuring = CountingProvider(context_window_tokens=100_000, safety_margin_tokens=7)
    baseline = generate_grounded_explanation(
        "Question?", [small], provider=measuring, max_new_tokens=11
    )
    exact_window = baseline.prompt_tokens + 11 + 7
    provider = CountingProvider(
        context_window_tokens=exact_window, safety_margin_tokens=7
    )

    exact = generate_grounded_explanation(
        "Question?", [small], provider=provider, max_new_tokens=11
    )
    assert exact.abstained is False
    assert exact.evidence_ids == ["small"]
    assert exact.prompt_tokens + exact.reserved_output_tokens + exact.safety_margin_tokens == exact.context_window_tokens
    assert exact.budget_enforced is True
    assert exact.prompt_token_count_exact is True

    large = evidence("large", "Verbose record " * 100)
    provider.requests.clear()
    provider.count_calls.clear()
    fitted = generate_grounded_explanation(
        "Question?", [large, small], provider=provider, max_new_tokens=11
    )
    assert fitted.evidence_ids == ["small"]
    assert fitted.abstained is False
    assert len(fitted.warnings) >= 1
    assert json.loads(provider.requests[0]["evidence_context"])["records"][0]["evidence_id"] == "small"
    assert fitted.claims[0].evidence_ids == ["small"]

    underfit_provider = CountingProvider(
        context_window_tokens=exact_window - 1, safety_margin_tokens=7
    )
    underfit = generate_grounded_explanation(
        "Question?", [small], provider=underfit_provider, max_new_tokens=11
    )
    assert underfit.abstained is True
    assert underfit.evidence_ids == []
    assert underfit_provider.requests == []


def test_full_prompt_budget_counts_system_question_context_and_keeps_provenance():
    provider = CountingProvider(context_window_tokens=100_000, safety_margin_tokens=9)
    record = evidence("ev-1", "Brief fact.")
    result = generate_grounded_explanation(
        "What happened?", [record], provider=provider, max_new_tokens=13
    )

    counted_messages = provider.count_calls[-1]
    assert "strict JSON" in counted_messages[0]["content"]
    assert "What happened?" in counted_messages[1]["content"]
    assert "Brief fact." in counted_messages[1]["content"]
    final_context = json.loads(provider.requests[0]["evidence_context"])
    final_record = final_context["records"][0]
    assert final_record["evidence_id"] == "ev-1"
    assert final_record["source_url"] == "https://evidence.test/ev-1"
    assert final_record["processing_status"] == "succeeded"
    assert result.prompt_tokens == len(json.dumps(counted_messages, ensure_ascii=False, separators=(",", ":")))
    assert result.prompt_tokens + 13 + 9 <= result.context_window_tokens


def test_strict_and_non_strict_counter_failures_are_explicit():
    strict = CountingProvider(context_window_tokens=10_000, strict=True, error=True)
    with pytest.raises(LLMConfigurationError, match="strict prompt token counting failed"):
        generate_grounded_explanation("Question?", [evidence("ev-1", "Fact.")], provider=strict)

    non_strict = CountingProvider(
        context_window_tokens=10_000, strict=False, error=True
    )
    result = generate_grounded_explanation(
        "Question?", [evidence("ev-1", "Fact.")], provider=non_strict
    )
    assert non_strict.requests
    assert result.budget_enforced is False
    assert any("counting failed" in warning for warning in result.warnings)


def test_strict_api_requires_configured_limit_and_exact_counter():
    missing_client = FakeAPIClient()
    missing = APIProvider(
        api_key="test", model="test-model", client=missing_client,
        strict_budgeting=True,
    )
    with pytest.raises(LLMConfigurationError, match="explicitly configured context window"):
        generate_grounded_explanation(
            "Question?", [evidence("ev-1", "Fact.")], provider=missing
        )
    assert missing_client.request is None

    no_counter = APIProvider(
        api_key="test", model="test-model", client=FakeAPIClient(),
        context_window_tokens=10_000,
        context_window_verified=True,
        strict_budgeting=True,
    )
    with pytest.raises(LLMConfigurationError, match="compatible provider token counter"):
        generate_grounded_explanation(
            "Question?", [evidence("ev-1", "Fact.")], provider=no_counter
        )

    unverified = APIProvider(
        api_key="test", model="test-model", client=FakeAPIClient(),
        context_window_tokens=10_000,
        strict_budgeting=True,
        token_counter=lambda messages: sum(len(message["content"]) for message in messages),
        token_counter_is_exact=True,
    )
    with pytest.raises(LLMConfigurationError, match="verified context window"):
        generate_grounded_explanation(
            "Question?", [evidence("ev-1", "Fact.")], provider=unverified
        )

    estimate = APIProvider(
        api_key="test", model="test-model", client=FakeAPIClient(),
        context_window_tokens=10_000,
        context_window_verified=True,
        strict_budgeting=True,
        token_counter=lambda messages: sum(len(message["content"]) for message in messages),
    )
    with pytest.raises(LLMConfigurationError, match="exact provider-compatible"):
        generate_grounded_explanation(
            "Question?", [evidence("ev-1", "Fact.")], provider=estimate
        )


def test_api_counter_uses_same_messages_as_generation_and_marks_estimates():
    client = FakeAPIClient()
    counted_messages = []

    def approximate_counter(messages):
        counted_messages.append(messages)
        return sum(len(message["content"]) for message in messages)

    provider = APIProvider(
        api_key="test", model="test-model", client=client,
        context_window_tokens=10_000,
        safety_margin_tokens=17,
        strict_budgeting=False,
        token_counter=approximate_counter,
    )
    result = generate_grounded_explanation(
        "Question?", [evidence("ev-1", "Fact.")], provider=provider, max_new_tokens=31
    )

    assert client.request["messages"] == counted_messages[-1]
    assert result.prompt_token_count_exact is False
    assert result.reserved_output_tokens == 31
    assert result.safety_margin_tokens == 17
    assert any("uses an estimate" in warning for warning in result.warnings)


def test_api_strict_budget_accepts_explicit_exact_counter_and_verified_window():
    client = FakeAPIClient()
    provider = APIProvider(
        api_key="test", model="test-model", client=client,
        context_window_tokens=10_000,
        context_window_verified=True,
        strict_budgeting=True,
        token_counter=lambda messages: sum(len(message["content"]) for message in messages),
        token_counter_is_exact=True,
    )

    result = generate_grounded_explanation(
        "Question?", [evidence("ev-1", "Fact.")], provider=provider, max_new_tokens=31
    )

    assert client.request is not None
    assert result.context_window_verified is True
    assert result.prompt_token_count_exact is True
    assert result.budget_enforced is True
    assert result.reserved_output_tokens == 31


def test_non_strict_api_without_limit_or_counter_reports_unbudgeted_prompt():
    client = FakeAPIClient()
    provider = APIProvider(api_key="test", model="test-model", client=client)
    result = generate_grounded_explanation(
        "Question?", [evidence("ev-1", "Fact.")], provider=provider
    )

    assert client.request is not None
    assert result.budget_enforced is False
    assert result.prompt_tokens is None
    assert any("context window is not configured" in warning for warning in result.warnings)


def test_non_strict_api_with_limit_but_no_counter_warns_and_proceeds():
    client = FakeAPIClient()
    provider = APIProvider(
        api_key="test", model="test-model", client=client,
        context_window_tokens=10_000,
        context_window_verified=True,
    )
    result = generate_grounded_explanation(
        "Question?", [evidence("ev-1", "Fact.")], provider=provider
    )

    assert client.request is not None
    assert result.budget_enforced is False
    assert any("no compatible token counter" in warning for warning in result.warnings)


def test_non_strict_api_counter_failure_warns_and_proceeds():
    client = FakeAPIClient()
    provider = APIProvider(
        api_key="test", model="test-model", client=client,
        context_window_tokens=10_000,
        token_counter=lambda messages: (_ for _ in ()).throw(RuntimeError("counter failed")),
    )

    result = generate_grounded_explanation(
        "Question?", [evidence("ev-1", "Fact.")], provider=provider
    )

    assert client.request is not None
    assert result.budget_enforced is False
    assert any("counting failed" in warning for warning in result.warnings)


def test_empty_evidence_abstains_before_provider_counter_or_generation():
    provider = CountingProvider(context_window_tokens=10_000)
    result = generate_grounded_explanation("Question?", [], provider=provider)

    assert result.abstained is True
    assert provider.count_calls == []
    assert provider.requests == []
