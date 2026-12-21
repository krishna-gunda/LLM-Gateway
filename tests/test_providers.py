"""Offline tests for the Gemini provider layer.

No real API calls. We use fake client objects.
"""

from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import types

from app.core.providers import (
    AuthenticationError,
    BadRequestError,
    ConnectionError,
    EmptyResponseError,
    GeminiProvider,
    ModelNotFoundError,
    ProviderError,
    RateLimitError,
    ServerError,
    TimeoutError,
    UnknownProviderError,
)


class FakeUsage:
    def __init__(self, prompt_token_count=None, candidates_token_count=None, thoughts_token_count=None, total_token_count=None):
        self.prompt_token_count = prompt_token_count
        self.candidates_token_count = candidates_token_count
        self.thoughts_token_count = thoughts_token_count
        self.total_token_count = total_token_count


class FakeCandidate:
    def __init__(self, finish_reason=None):
        self.finish_reason = finish_reason


class FakeResponse:
    def __init__(self, text=None, usage_metadata=None, candidates=None):
        self.text = text
        self.usage_metadata = usage_metadata
        self.candidates = candidates or []


class FakeModels:
    def __init__(self, response=None, exc=None, recorder=None):
        self._response = response
        self._exc = exc
        self.recorder = recorder if recorder is not None else {}

    def generate_content(self, *, model, contents, config):
        self.recorder["calls"] = self.recorder.get("calls", 0) + 1
        self.recorder["model"] = model
        self.recorder["contents"] = contents
        self.recorder["config"] = config
        if self._exc is not None:
            raise self._exc
        return self._response


class FakeClient:
    def __init__(self, response=None, exc=None, recorder=None):
        self.models = FakeModels(response=response, exc=exc, recorder=recorder)


def make_provider(fake_client: FakeClient) -> GeminiProvider:
    return GeminiProvider(
        api_key="test-key",
        timeout_seconds=30,
        max_output_tokens=2048,
        client=fake_client,
    )


def sample_messages():
    return [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "How are you?"}]


def test_provider_success_returns_text_tokens_and_latency() -> None:
    recorder = {}
    response = FakeResponse(
        text="Python is great.",
        usage_metadata=FakeUsage(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=2, total_token_count=17),
        candidates=[FakeCandidate(finish_reason="STOP")],
    )
    provider = make_provider(FakeClient(response=response, recorder=recorder))

    result = provider.complete("models/gemini-test", sample_messages())

    assert result.text == "Python is great."
    assert result.model == "models/gemini-test"
    assert result.input_tokens == 10
    assert result.output_tokens == 7  # candidates + thoughts
    assert result.total_tokens == 17
    assert result.latency_ms >= 0
    assert recorder["calls"] == 1
    assert recorder["config"].max_output_tokens == 2048
    # assistant role converted to model
    assert recorder["contents"][1].role == "model"
    assert recorder["contents"][0].role == "user"


def test_output_tokens_include_thinking_tokens_and_none_handled() -> None:
    response = FakeResponse(
        text="ok",
        usage_metadata=FakeUsage(prompt_token_count=None, candidates_token_count=3, thoughts_token_count=None, total_token_count=None),
    )
    provider = make_provider(FakeClient(response=response))

    result = provider.complete("m", [{"role": "user", "content": "hi"}])

    assert result.input_tokens == 0
    assert result.output_tokens == 3  # 3 + 0
    assert result.total_tokens == 3  # fallback to sum


def test_empty_response_raises_empty_response_error() -> None:
    response = FakeResponse(
        text="",
        usage_metadata=FakeUsage(prompt_token_count=1, candidates_token_count=0, thoughts_token_count=0, total_token_count=1),
        candidates=[FakeCandidate(finish_reason="SAFETY")],
    )
    provider = make_provider(FakeClient(response=response))

    with pytest.raises(EmptyResponseError) as exc_info:
        provider.complete("m", [{"role": "user", "content": "hi"}])

    err = exc_info.value
    assert err.retryable is False
    assert err.finish_reason == "SAFETY"


def test_no_hidden_retry_429_called_exactly_once() -> None:
    recorder = {}
    exc = genai_errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}})
    provider = make_provider(FakeClient(exc=exc, recorder=recorder))

    with pytest.raises(RateLimitError):
        provider.complete("m", [{"role": "user", "content": "hi"}])

    assert recorder["calls"] == 1


def _status_error(code: int, *, status: str | None = None, reason: str | None = None, response_json=None):
    # Build real SDK error classes as installed.
    payload = {}
    if status is not None or reason is not None or response_json is not None:
        err = {}
        if status is not None:
            err["status"] = status
        if reason is not None:
            err["details"] = [{"reason": reason}]
        if response_json is not None:
            payload = response_json
        else:
            payload = {"error": err}
    else:
        payload = {"error": {"message": "err"}}
    if code >= 500:
        return genai_errors.ServerError(code, payload)
    if code >= 400:
        return genai_errors.ClientError(code, payload)
    return genai_errors.APIError(code, payload)


@pytest.mark.parametrize(
    "exc,expected_type,expected_retryable,expected_status",
    [
        (_status_error(429, status="RESOURCE_EXHAUSTED"), RateLimitError, True, 429),
        (_status_error(408), TimeoutError, True, 408),
        (_status_error(504), TimeoutError, True, 504),
        (_status_error(500), ServerError, True, 500),
        (_status_error(502), ServerError, True, 502),
        (_status_error(503), ServerError, True, 503),
        (_status_error(401), AuthenticationError, False, 401),
        (_status_error(403), AuthenticationError, False, 403),
        (_status_error(404), ModelNotFoundError, False, 404),
        (_status_error(400, status="INVALID_ARGUMENT"), BadRequestError, False, 400),
        (_status_error(418), UnknownProviderError, False, 418),
    ],
)
def test_http_error_mapping(exc, expected_type, expected_retryable, expected_status) -> None:
    provider = make_provider(FakeClient(exc=exc))

    with pytest.raises(ProviderError) as exc_info:
        provider.complete("m", [{"role": "user", "content": "hi"}])

    err = exc_info.value
    assert isinstance(err, expected_type)
    assert err.retryable is expected_retryable
    assert err.status_code == expected_status
    assert err.original_error_type == type(exc).__name__


def test_400_invalid_api_key_detected_from_details_reason() -> None:
    # No message text matching; detection uses status/details fields.
    exc = _status_error(
        400,
        response_json={
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "API_KEY_INVALID",
                        "domain": "googleapis.com",
                    }
                ],
            }
        },
    )
    provider = make_provider(FakeClient(exc=exc))

    with pytest.raises(AuthenticationError) as exc_info:
        provider.complete("m", [{"role": "user", "content": "hi"}])

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False


def test_400_without_api_key_reason_is_bad_request() -> None:
    # Details exist but no API_KEY_INVALID reason => BadRequest.
    exc = _status_error(
        400,
        response_json={
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "SOMETHING_ELSE"}],
            }
        },
    )
    provider = make_provider(FakeClient(exc=exc))

    with pytest.raises(BadRequestError) as exc_info:
        provider.complete("m", [{"role": "user", "content": "hi"}])

    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    "exc,expected_type",
    [
        (httpx.ReadTimeout("timeout"), TimeoutError),
        (httpx.ConnectError("connect"), ConnectionError),
        (httpx.RemoteProtocolError("protocol"), ConnectionError),
    ],
)
def test_httpx_exceptions_mapped(exc, expected_type) -> None:
    provider = make_provider(FakeClient(exc=exc))

    with pytest.raises(expected_type) as exc_info:
        provider.complete("m", [{"role": "user", "content": "hi"}])

    assert exc_info.value.retryable is True
    assert exc_info.value.original_error_type == type(exc).__name__


def test_timeout_is_converted_to_milliseconds_and_retry_disabled(monkeypatch) -> None:
    captured = {}

    class FakeModelsReal:
        def generate_content(self, *, model, contents, config):
            return FakeResponse(text="ok", usage_metadata=FakeUsage(1, 1, 0, 2))

    class FakeClientReal:
        def __init__(self):
            self.models = FakeModelsReal()

    def fake_client_ctor(*, api_key, http_options):
        captured["api_key"] = api_key
        captured["http_options"] = http_options
        return FakeClientReal()

    monkeypatch.setattr("app.core.providers.genai.Client", fake_client_ctor)

    provider = GeminiProvider(api_key="secret-key", timeout_seconds=12.5, max_output_tokens=256)
    result = provider.complete("m", [{"role": "user", "content": "hi"}])

    assert result.text == "ok"
    assert captured["api_key"] == "secret-key"
    assert captured["http_options"].timeout == 12500
    assert captured["http_options"].retry_options.attempts == 1


# ---------------- Phase 5: complete_with_tools ----------------

class FakeToolCall:
    def __init__(self, name, args):
        self.name = name
        self.args = args


class FakeToolResponse:
    def __init__(self, *, text=None, function_calls=None, raw_content=None, usage_metadata=None, candidates=None):
        self.text = text
        self.function_calls = function_calls
        self.usage_metadata = usage_metadata
        self.candidates = candidates or []
        if raw_content is not None:
            # expose as candidates[0].content
            self.candidates = [SimpleNamespace(content=raw_content)]


def test_complete_with_tools_returns_function_calls_and_raw_content() -> None:
    raw_content = types.Content(role="model", parts=[types.Part.from_text(text="thinking")])
    response = FakeToolResponse(
        text="",
        function_calls=[FakeToolCall("calculator", {"expression": "2+2"})],
        raw_content=raw_content,
        usage_metadata=FakeUsage(prompt_token_count=10, candidates_token_count=2, thoughts_token_count=1, total_token_count=13),
    )
    provider = make_provider(FakeClient(response=response))

    decl = types.FunctionDeclaration(name="calculator", description="calc", parameters_json_schema={"type": "object"})
    result = provider.complete_with_tools(
        model="gemini-medium",
        contents=[types.Content(role="user", parts=[types.Part.from_text(text="2+2")])],
        tool_declarations=[decl],
        system_instruction="sys",
    )

    assert result.function_calls == [{"name": "calculator", "args": {"expression": "2+2"}}]
    assert result.raw_content is raw_content
    assert result.text == ""
    assert result.input_tokens == 10
    assert result.output_tokens == 3  # candidates + thoughts
    assert result.total_tokens == 13


def test_complete_with_tools_empty_text_with_function_calls_is_not_error() -> None:
    raw_content = types.Content(role="model", parts=[types.Part.from_text(text="x")])
    response = FakeToolResponse(
        text=None,
        function_calls=[FakeToolCall("knowledge_lookup", {"topic": "x"})],
        raw_content=raw_content,
        usage_metadata=FakeUsage(prompt_token_count=1, candidates_token_count=0, thoughts_token_count=0, total_token_count=1),
    )
    provider = make_provider(FakeClient(response=response))
    decl = types.FunctionDeclaration(name="knowledge_lookup", description="k", parameters_json_schema={"type": "object"})

    result = provider.complete_with_tools(
        model="gemini-medium",
        contents=[types.Content(role="user", parts=[types.Part.from_text(text="q")])],
        tool_declarations=[decl],
        system_instruction="sys",
    )
    assert result.function_calls[0]["name"] == "knowledge_lookup"


def test_complete_with_tools_empty_text_and_no_calls_raises() -> None:
    response = FakeToolResponse(
        text="",
        function_calls=[],
        raw_content=types.Content(role="model", parts=[]),
        usage_metadata=FakeUsage(prompt_token_count=1, candidates_token_count=0, thoughts_token_count=0, total_token_count=1),
        candidates=[FakeCandidate(finish_reason=SimpleNamespace(name="SAFETY"))],
    )
    provider = make_provider(FakeClient(response=response))
    decl = types.FunctionDeclaration(name="calculator", description="calc", parameters_json_schema={"type": "object"})

    with pytest.raises(EmptyResponseError):
        provider.complete_with_tools(
            model="gemini-medium",
            contents=[types.Content(role="user", parts=[types.Part.from_text(text="q")])],
            tool_declarations=[decl],
            system_instruction="sys",
        )


def test_complete_with_tools_maps_errors(monkeypatch) -> None:
    provider = make_provider(FakeClient(exc=_status_error(401)))
    decl = types.FunctionDeclaration(name="calculator", description="calc", parameters_json_schema={"type": "object"})
    with pytest.raises(AuthenticationError):
        provider.complete_with_tools(
            model="gemini-medium",
            contents=[types.Content(role="user", parts=[types.Part.from_text(text="q")])],
            tool_declarations=[decl],
            system_instruction="sys",
        )


def test_complete_with_tools_passes_tool_config_and_disables_auto_calling(monkeypatch) -> None:
    captured = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            raw_content = types.Content(role="model", parts=[types.Part.from_text(text="ok")])
            return FakeToolResponse(text="ok", function_calls=[], raw_content=raw_content, usage_metadata=FakeUsage(prompt_token_count=1,candidates_token_count=1,thoughts_token_count=0,total_token_count=2))

    provider = GeminiProvider(api_key="k", timeout_seconds=5, max_output_tokens=123, client=type("C", (), {"models": FakeModels()})())
    decl = types.FunctionDeclaration(name="calculator", description="calc", parameters_json_schema={"type": "object", "properties": {}})
    provider.complete_with_tools(
        model="gemini-medium",
        contents=[types.Content(role="user", parts=[types.Part.from_text(text="q")])],
        tool_declarations=[decl],
        system_instruction="sys-instr",
    )

    cfg = captured["config"]
    assert cfg.system_instruction == "sys-instr"
    assert cfg.max_output_tokens == 123
    assert cfg.automatic_function_calling.disable is True
    assert len(cfg.tools) == 1
    assert cfg.tools[0].function_declarations[0].name == "calculator"
