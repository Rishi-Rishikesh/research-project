import pytest
import torch
from types import SimpleNamespace

from backend.llm import (
    APIProvider,
    HuggingFaceProvider,
    LLMConfigurationError,
    LLMGenerationError,
    LLMInvalidResponseError,
    LLMModelLoadError,
    LLMProvider,
    LLMTimeoutError,
    LLMUnavailableError,
    generate_explanation,
    get_llm_provider,
)


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self):
        self.messages = None
        self.decoded = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return torch.tensor([[1, 2]])

    def decode(self, tokens, *, skip_special_tokens):
        self.decoded = tokens
        return " grounded response "


class FakeModel:
    def __init__(self, output=None, error=None):
        self.output = output if output is not None else torch.tensor([[1, 2, 3, 4]])
        self.error = error
        self.kwargs = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.output


class FakeAPIClient:
    def __init__(self, response=None, error=None):
        self.response = response if response is not None else {"choices": [{"message": {"content": "API response"}}]}
        self.error = error
        self.request = None

    def post_json(self, url, *, headers, payload):
        self.request = (url, headers, payload)
        if self.error:
            raise self.error
        return self.response


def test_common_provider_interface_is_abstract():
    with pytest.raises(TypeError):
        LLMProvider()


def test_huggingface_provider_is_lazy_and_uses_configured_model(monkeypatch):
    monkeypatch.setenv("TRUTHLENS_HF_MODEL", "org/test-small-model")
    provider = HuggingFaceProvider()
    assert provider.model_name == "org/test-small-model"
    assert provider._model is None
    assert provider._tokenizer is None


def test_huggingface_mocked_generation_receives_question_system_and_evidence():
    model, tokenizer = FakeModel(), FakeTokenizer()
    provider = HuggingFaceProvider(model_name="mock/small", device="cpu", model=model, tokenizer=tokenizer)

    result = provider.generate(
        "What happened?", system_instruction="Use provided evidence.",
        evidence_context="Evidence: a person holds a sign.", max_new_tokens=20, temperature=0,
    )

    assert result == "grounded response"
    assert tokenizer.messages[0] == {"role": "system", "content": "Use provided evidence."}
    assert "What happened?" in tokenizer.messages[1]["content"]
    assert "Evidence: a person holds a sign." in tokenizer.messages[1]["content"]
    assert model.kwargs["max_new_tokens"] == 20
    assert model.kwargs["do_sample"] is False


def test_huggingface_generation_accepts_batch_encoding_chat_template_result():
    class BatchEncodingTokenizer(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            return SimpleNamespace(input_ids=torch.tensor([[1, 2]]))

    model, tokenizer = FakeModel(), BatchEncodingTokenizer()
    provider = HuggingFaceProvider(
        model_name="mock/small", device="cpu", model=model, tokenizer=tokenizer
    )
    assert provider.generate(
        "What happened?", system_instruction="Use evidence.",
        evidence_context="The event happened Tuesday.", max_new_tokens=20, temperature=0,
    ) == "grounded response"


def test_huggingface_generation_errors_are_safe():
    provider = HuggingFaceProvider(
        model_name="mock/small", device="cpu", model=FakeModel(error=RuntimeError("private detail")),
        tokenizer=FakeTokenizer(),
    )

    with pytest.raises(LLMGenerationError, match="RuntimeError") as exc:
        provider.generate("Question", system_instruction="Instruction", evidence_context="Evidence")
    assert "private detail" not in str(exc.value)


def test_huggingface_generation_timeout_rejects_late_output(monkeypatch):
    model, tokenizer = FakeModel(), FakeTokenizer()
    provider = HuggingFaceProvider(
        model_name="mock/small", device="cpu", model=model, tokenizer=tokenizer,
        generation_timeout_seconds=1,
    )
    times = iter((10.0, 12.0))
    monkeypatch.setattr("backend.llm.hf_provider.time.monotonic", lambda: next(times))
    with pytest.raises(LLMTimeoutError):
        provider.generate("Question", system_instruction="Instruction", evidence_context="Evidence")
    assert model.kwargs["max_time"] == 1


def test_huggingface_model_loading_failure_is_reported_without_exception_detail():
    provider = HuggingFaceProvider(model_name="mock/missing")
    provider._load_components = lambda: (_ for _ in ()).throw(
        LLMConfigurationError("Could not load Hugging Face model 'mock/missing' (OSError)")
    )

    with pytest.raises(LLMConfigurationError, match="OSError") as exc:
        provider.generate("Question", system_instruction="Instruction", evidence_context="Evidence")
    assert "secret-like detail" not in str(exc.value)


def test_huggingface_model_load_failure_has_typed_error():
    provider = HuggingFaceProvider(model_name="mock/missing")
    provider._load_components = lambda: (_ for _ in ()).throw(LLMModelLoadError("private path"))
    with pytest.raises(LLMModelLoadError):
        provider.generate("Question", system_instruction="Instruction", evidence_context="Evidence")


def test_api_provider_uses_environment_configuration_and_mock_client(monkeypatch):
    monkeypatch.setenv("TRUTHLENS_LLM_API_KEY", "test-token-never-log")
    monkeypatch.setenv("TRUTHLENS_LLM_API_MODEL", "mock-api-model")
    client = FakeAPIClient()
    provider = APIProvider(client=client)

    result = provider.generate(
        "Question", system_instruction="Ground in evidence.", evidence_context="Source text.",
        max_new_tokens=73, temperature=0.1,
    )

    assert result == "API response"
    url, headers, payload = client.request
    assert url == APIProvider.DEFAULT_BASE_URL
    assert headers["Authorization"] == "Bearer test-token-never-log"
    assert payload["model"] == "mock-api-model"
    assert payload["max_tokens"] == 73
    assert payload["messages"][0]["content"] == "Ground in evidence."
    assert "Source text." in payload["messages"][1]["content"]


def test_api_missing_credentials_and_model_are_clear(monkeypatch):
    monkeypatch.delenv("TRUTHLENS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("TRUTHLENS_LLM_API_MODEL", raising=False)
    with pytest.raises(LLMConfigurationError, match="API_KEY"):
        APIProvider()
    with pytest.raises(LLMConfigurationError, match="API_MODEL"):
        APIProvider(api_key="secret", model=None)


def test_api_errors_do_not_expose_credentials_or_arbitrary_response_details():
    provider = APIProvider(
        api_key="private-key", model="mock", client=FakeAPIClient(error=RuntimeError("private-key echoed"))
    )
    with pytest.raises(LLMGenerationError) as exc:
        provider.generate("Question", system_instruction="Instruction", evidence_context="Evidence")
    assert "private-key" not in str(exc.value)
    assert "echoed" not in str(exc.value)
    assert isinstance(exc.value, LLMUnavailableError)


def test_api_timeout_is_reported_without_transport_details():
    provider = APIProvider(
        api_key="private-key", model="mock", client=FakeAPIClient(error=TimeoutError("private-key"))
    )
    with pytest.raises(LLMTimeoutError) as exc:
        provider.generate("Question", system_instruction="Instruction", evidence_context="Evidence")
    assert "private-key" not in str(exc.value)


@pytest.mark.parametrize(
    "response", [{}, {"choices": []}, {"choices": [{"message": {"content": " "}}]}]
)
def test_api_invalid_response_has_typed_safe_error(response):
    provider = APIProvider(api_key="private-key", model="mock", client=FakeAPIClient(response=response))
    with pytest.raises(LLMInvalidResponseError) as exc:
        provider.generate("Question", system_instruction="Instruction", evidence_context="Evidence")
    assert "private-key" not in str(exc.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"question": " "},
        {"system_instruction": ""},
        {"evidence_context": "\t"},
        {"max_new_tokens": 0},
        {"temperature": 3},
    ],
)
def test_invalid_generation_inputs_are_rejected(kwargs):
    args = {
        "question": "Question",
        "system_instruction": "Instruction",
        "evidence_context": "Evidence",
        "max_new_tokens": 32,
        "temperature": 0.2,
    }
    args.update(kwargs)
    provider = APIProvider(api_key="test", model="mock", client=FakeAPIClient())
    with pytest.raises(ValueError):
        provider.generate(
            args.pop("question"),
            system_instruction=args.pop("system_instruction"),
            evidence_context=args.pop("evidence_context"),
            **args,
        )


def test_provider_selection_defaults_to_huggingface_and_can_switch(monkeypatch):
    monkeypatch.delenv("TRUTHLENS_LLM_PROVIDER", raising=False)
    assert isinstance(get_llm_provider(), HuggingFaceProvider)
    monkeypatch.setenv("TRUTHLENS_LLM_PROVIDER", "api")
    monkeypatch.setenv("TRUTHLENS_LLM_API_KEY", "mock-key")
    monkeypatch.setenv("TRUTHLENS_LLM_API_MODEL", "mock-model")
    assert isinstance(get_llm_provider(), APIProvider)


def test_missing_api_configuration_and_unknown_provider_are_reported(monkeypatch):
    monkeypatch.setenv("TRUTHLENS_LLM_PROVIDER", "api")
    monkeypatch.delenv("TRUTHLENS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("TRUTHLENS_LLM_API_MODEL", raising=False)
    with pytest.raises(LLMConfigurationError):
        get_llm_provider()
    with pytest.raises(LLMConfigurationError, match="TRUTHLENS_LLM_PROVIDER"):
        get_llm_provider("other")


def test_same_caller_switches_provider_through_common_interface():
    hf_provider = HuggingFaceProvider(
        model_name="mock/small", model=FakeModel(), tokenizer=FakeTokenizer(), device="cpu"
    )
    api_client = FakeAPIClient()
    api_provider = APIProvider(api_key="mock-key", model="mock-model", client=api_client)
    request = {
        "question": "Question",
        "system_instruction": "Instruction",
        "evidence_context": "Evidence",
    }

    assert generate_explanation(**request, provider=hf_provider) == "grounded response"
    assert generate_explanation(**request, provider=api_provider) == "API response"
