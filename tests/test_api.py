"""Tests for the API (Phase 1 + Phase 2 + Phase 3 + Phase 4).

These tests do not call the real Gemini API and do not read the real .env file.
"""

import logging

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.providers import (
    AuthenticationError,
    EmptyResponseError,
    ProviderResult,
    RateLimitError,
    TimeoutError,
    UnknownProviderError,
)
from app.main import create_app
from app.rate_limit import RateLimiter

TEST_KEY = "test-secret-key"


class FakeProvider:
    def __init__(self, *, result=None, exc=None, recorder=None, outcomes=None):
        self.result = result
        self.exc = exc
        self.recorder = recorder if recorder is not None else {}
        # outcomes: dict model -> list of ProviderResult/Exception
        self.outcomes = outcomes or {}

    def complete(self, model, messages):
        self.recorder.setdefault("calls", []).append({"model": model, "messages": messages})
        if model in self.outcomes:
            outcome = self.outcomes[model].pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        if self.exc is not None:
            raise self.exc
        if self.result is not None:
            # If the fake result model is a placeholder, echo the requested model.
            if self.result.model == "echo":
                return ProviderResult(
                    text=self.result.text,
                    model=model,
                    input_tokens=self.result.input_tokens,
                    output_tokens=self.result.output_tokens,
                    total_tokens=self.result.total_tokens,
                    latency_ms=self.result.latency_ms,
                )
            return self.result
        return ProviderResult(text="ok", model=model, input_tokens=1, output_tokens=1, total_tokens=2, latency_ms=1.0)


def make_settings(**overrides) -> Settings:
    """Create test settings without reading the real .env file."""
    base = {
        "_env_file": None,
        "gateway_api_key": TEST_KEY,
        "rate_limit_per_minute": 20,
        "gemini_api_key": "fake-gemini-key",
        "model_simple": "gemini-simple",
        "model_medium": "gemini-medium",
        "model_complex": "gemini-complex",
        "model_judge": "gemini-judge",
        "request_timeout": 30.0,
        "max_output_tokens": 2048,
        "max_retries": 2,
        "backoff_base_seconds": 0.01,
        "backoff_max_seconds": 0.02,
        "total_deadline_seconds": 60.0,
    }
    base.update(overrides)
    return Settings(**base)


def make_client(settings: Settings | None = None, rate_limiter: RateLimiter | None = None, provider=None) -> TestClient:
    settings = settings or make_settings()
    if provider is None:
        provider = FakeProvider(
            result=ProviderResult(
                text="hello",
                model="echo",
                input_tokens=1,
                output_tokens=2,
                total_tokens=3,
                latency_ms=1.0,
            )
        )
    return TestClient(create_app(settings=settings, rate_limiter=rate_limiter, provider=provider))


def auth_headers(key: str = TEST_KEY) -> dict[str, str]:
    return {"X-API-Key": key}


def valid_body(**overrides) -> dict:
    body = {"question": "What is 2+2?", "strategy": "auto", "use_agent": False}
    body.update(overrides)
    return body


def test_health_returns_ok() -> None:
    client = make_client()
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_valid_request_returns_provider_response() -> None:
    recorder = {}
    provider = FakeProvider(
        recorder=recorder,
        result=ProviderResult(
            text="Paris is the capital of France.",
            model="gemini-simple",
            input_tokens=11,
            output_tokens=7,
            total_tokens=18,
            latency_ms=12.5,
        ),
    )
    client = make_client(provider=provider)
    response = client.post("/chat", headers=auth_headers(), json=valid_body())

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Paris is the capital of France."
    assert data["model"] == "gemini-simple"
    assert data["category"] == "simple"
    assert "simple" in data["reason"]
    assert isinstance(data["request_id"], str)
    assert len(data["request_id"]) == 36
    assert data["request_id"].count("-") == 4
    assert isinstance(data["latency_ms"], float)
    assert data["latency_ms"] >= 0
    assert data["estimated_cost"] is None
    assert data["price_missing"] is True
    assert data["input_tokens"] == 11
    assert data["output_tokens"] == 7
    assert data["retry_count"] == 0
    assert data["fallback_used"] is False
    # provider received the expected message
    assert recorder["calls"][0]["messages"] == [{"role": "user", "content": "What is 2+2?"}]


def test_chat_returns_unique_request_ids() -> None:
    client = make_client()

    first = client.post("/chat", headers=auth_headers(), json=valid_body())
    second = client.post("/chat", headers=auth_headers(), json=valid_body())

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["request_id"] != second.json()["request_id"]


def test_chat_missing_key_returns_401() -> None:
    client = make_client()
    response = client.post("/chat", json=valid_body())

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key"


def test_chat_wrong_key_returns_401() -> None:
    client = make_client()
    response = client.post("/chat", headers=auth_headers("wrong-key"), json=valid_body())

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key"


def test_chat_wrong_key_with_invalid_body_returns_401_not_422() -> None:
    # Auth is checked before body validation, so a bad key should still get 401.
    client = make_client()
    response = client.post(
        "/chat",
        headers=auth_headers("wrong-key"),
        json={"question": "", "strategy": "bad", "extra": True},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key"


def test_chat_empty_question_returns_422() -> None:
    client = make_client()
    response = client.post("/chat", headers=auth_headers(), json=valid_body(question=""))

    assert response.status_code == 422


def test_chat_blank_question_returns_422() -> None:
    client = make_client()
    response = client.post("/chat", headers=auth_headers(), json=valid_body(question="   \n  "))

    assert response.status_code == 422


def test_chat_question_too_long_returns_422() -> None:
    client = make_client()
    response = client.post("/chat", headers=auth_headers(), json=valid_body(question="a" * 4001))

    assert response.status_code == 422


def test_chat_question_max_length_4000_is_accepted() -> None:
    client = make_client()
    response = client.post("/chat", headers=auth_headers(), json=valid_body(question="a" * 4000))

    assert response.status_code == 200


def test_chat_invalid_strategy_returns_422() -> None:
    client = make_client()
    response = client.post("/chat", headers=auth_headers(), json=valid_body(strategy="fast"))

    assert response.status_code == 422


def test_chat_unknown_field_returns_422() -> None:
    client = make_client()
    body = valid_body()
    body["unexpected"] = "value"
    response = client.post("/chat", headers=auth_headers(), json=body)

    assert response.status_code == 422


def test_chat_rate_limit_returns_429_after_limit() -> None:
    settings = make_settings(rate_limit_per_minute=2)
    client = make_client(settings=settings)

    first = client.post("/chat", headers=auth_headers(), json=valid_body(question="one"))
    second = client.post("/chat", headers=auth_headers(), json=valid_body(question="two"))
    third = client.post("/chat", headers=auth_headers(), json=valid_body(question="three"))

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.json()["detail"] == "Rate limit exceeded"


def test_rate_limiter_window_resets_with_fake_clock() -> None:
    current = {"now": 1000.0}

    def fake_clock() -> float:
        return current["now"]

    limiter = RateLimiter(limit=2, window_seconds=60.0, clock=fake_clock)

    assert limiter.allow("key-a") is True
    assert limiter.allow("key-a") is True
    assert limiter.allow("key-a") is False  # limit reached

    # Move time forward past the 60-second window.
    current["now"] += 61.0

    assert limiter.allow("key-a") is True  # window rolled forward


def test_only_valid_key_counts_toward_rate_limit() -> None:
    settings = make_settings(rate_limit_per_minute=2)
    client = make_client(settings=settings)

    # Wrong-key requests should be rejected with 401 and NOT consume the limit.
    for _ in range(5):
        wrong = client.post("/chat", headers=auth_headers("wrong-key"), json=valid_body())
        assert wrong.status_code == 401

    # The real key should still have its full quota.
    first = client.post("/chat", headers=auth_headers(), json=valid_body(question="one"))
    second = client.post("/chat", headers=auth_headers(), json=valid_body(question="two"))
    third = client.post("/chat", headers=auth_headers(), json=valid_body(question="three"))

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429


@pytest.mark.parametrize(
    "strategy,expected_model,expected_category",
    [
        ("cheap", "gemini-simple", None),
        ("auto", "gemini-simple", "simple"),
        ("strong", "gemini-complex", None),
    ],
)
def test_chat_strategy_selects_configured_model(strategy: str, expected_model: str, expected_category) -> None:
    recorder = {}
    provider = FakeProvider(
        recorder=recorder,
        result=ProviderResult(text="ok", model="echo", input_tokens=1, output_tokens=1, total_tokens=2, latency_ms=1.0),
    )
    client = make_client(provider=provider)

    response = client.post("/chat", headers=auth_headers(), json=valid_body(strategy=strategy))

    assert response.status_code == 200
    data = response.json()
    assert recorder["calls"][0]["model"] == expected_model
    assert data["model"] == expected_model
    assert data["category"] == expected_category


def test_chat_auto_routes_different_categories_to_different_models() -> None:
    recorder = {}
    provider = FakeProvider(
        recorder=recorder,
        result=ProviderResult(text="ok", model="echo", input_tokens=1, output_tokens=1, total_tokens=2, latency_ms=1.0),
    )
    client = make_client(provider=provider)

    simple_resp = client.post("/chat", headers=auth_headers(), json=valid_body(question="What is Python?", strategy="auto"))
    medium_resp = client.post("/chat", headers=auth_headers(), json=valid_body(question="Explain SQL joins with an example", strategy="auto"))
    complex_resp = client.post("/chat", headers=auth_headers(), json=valid_body(question="Debug this multi-file Python application", strategy="auto"))

    assert simple_resp.status_code == 200
    assert medium_resp.status_code == 200
    assert complex_resp.status_code == 200

    simple = simple_resp.json()
    medium = medium_resp.json()
    complex_ = complex_resp.json()

    assert simple["category"] == "simple"
    assert medium["category"] == "medium"
    assert complex_["category"] == "complex"
    assert simple["model"] == "gemini-simple"
    assert medium["model"] == "gemini-medium"
    assert complex_["model"] == "gemini-complex"
    assert "simple" in simple["reason"]
    assert "medium" in medium["reason"]
    assert "complex" in complex_["reason"]

    assert recorder["calls"][0]["model"] == "gemini-simple"
    assert recorder["calls"][1]["model"] == "gemini-medium"
    assert recorder["calls"][2]["model"] == "gemini-complex"


def test_chat_logs_routing_info_without_question_text(caplog) -> None:
    question = "Explain this secret-zebra topic"
    client = make_client()
    caplog.set_level(logging.INFO)

    response = client.post("/chat", headers=auth_headers(), json=valid_body(question=question, strategy="auto"))

    assert response.status_code == 200
    data = response.json()

    routing_records = [r for r in caplog.records if "chat_routing" in r.getMessage()]
    assert routing_records, "Expected a routing log record"
    message = routing_records[-1].getMessage()

    assert f"request_id={data['request_id']}" in message
    assert "category=medium" in message
    assert "model=gemini-medium" in message
    assert question not in message
    assert "secret-zebra" not in message


def test_startup_warns_for_empty_and_duplicate_model_ids(caplog) -> None:
    caplog.set_level(logging.WARNING)
    settings = make_settings(model_simple="", model_medium="same-model", model_complex="same-model")

    make_client(settings=settings)

    messages = [record.getMessage() for record in caplog.records]
    assert any("Model config is empty for: MODEL_SIMPLE" in msg for msg in messages)
    assert any("routing will have no effect" in msg for msg in messages)


def test_chat_returns_503_when_provider_not_configured_missing_key() -> None:
    settings = make_settings(gemini_api_key="")
    # No provider passed and no key => provider unavailable.
    client = TestClient(create_app(settings=settings, provider=None))

    response = client.post("/chat", headers=auth_headers(), json=valid_body())

    assert response.status_code == 503
    assert response.json()["detail"] == "Provider not configured"


def test_chat_returns_503_when_selected_model_not_configured() -> None:
    settings = make_settings(model_medium="")
    client = make_client(settings=settings)

    # This question is classified as medium in auto mode, so MODEL_MEDIUM is selected.
    response = client.post(
        "/chat",
        headers=auth_headers(),
        json=valid_body(question="Explain SQL joins with an example", strategy="auto"),
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Provider not configured"


@pytest.mark.parametrize(
    "exc,status_code,detail",
    [
        (AuthenticationError(status_code=400, original_error_type="ClientError"), 502, "Provider request failed"),
        (UnknownProviderError(status_code=500, original_error_type="APIError"), 502, "Provider request failed"),
        (EmptyResponseError(finish_reason="SAFETY"), 502, "Provider returned an empty response"),
        (TimeoutError(status_code=504, original_error_type="ServerError"), 504, "Provider request timed out"),
        (RateLimitError(status_code=429, original_error_type="ClientError"), 429, "Provider rate limit exceeded"),
    ],
)
def test_chat_maps_provider_errors_to_safe_http(exc: Exception, status_code: int, detail: str) -> None:
    client = make_client(provider=FakeProvider(exc=exc))

    response = client.post("/chat", headers=auth_headers(), json=valid_body())

    assert response.status_code == status_code
    assert response.json()["detail"] == detail


def test_provider_error_responses_do_not_leak_key_or_question() -> None:
    secret_key = "super-secret-gemini-key"
    secret_question = "my secret question"
    client = make_client(
        settings=make_settings(gemini_api_key=secret_key),
        provider=FakeProvider(exc=UnknownProviderError(status_code=500, original_error_type="APIError")),
    )

    response = client.post("/chat", headers=auth_headers(), json=valid_body(question=secret_question))

    body = response.text
    assert secret_key not in body
    assert secret_question not in body
    assert response.json() == {"detail": "Provider request failed"}


def test_auto_request_falls_back_to_second_model() -> None:
    # Simple question => auto picks gemini-simple, fallback is gemini-medium.
    provider = FakeProvider(
        outcomes={
            "gemini-simple": [TimeoutError(status_code=504, original_error_type="ServerError")] * 3,
            "gemini-medium": [ProviderResult(text="fallback ok", model="gemini-medium", input_tokens=2, output_tokens=3, total_tokens=5, latency_ms=1.0)],
        },
        recorder={},
    )
    client = make_client(settings=make_settings(max_retries=2), provider=provider)

    response = client.post("/chat", headers=auth_headers(), json=valid_body(question="What is Python?", strategy="auto"))

    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "gemini-medium"
    assert data["fallback_used"] is True
    # retry_count counts repeat attempts on the SAME model (fallback switch is not a retry)
    assert data["retry_count"] == 2
    assert data["category"] == "simple"


def test_cheap_request_does_not_fallback() -> None:
    provider = FakeProvider(exc=TimeoutError(status_code=504, original_error_type="ServerError"), recorder={})
    client = make_client(settings=make_settings(max_retries=2), provider=provider)

    response = client.post("/chat", headers=auth_headers(), json=valid_body(question="What is Python?", strategy="cheap"))

    assert response.status_code == 504
    assert response.json()["detail"] == "Provider request timed out"
    # cheap has no fallback: only primary model attempts (max_retries+1)
    assert len(provider.recorder["calls"]) == 3
    assert all(c["model"] == "gemini-simple" for c in provider.recorder["calls"])


def test_attempt_logs_do_not_contain_question_or_key(caplog) -> None:
    secret_question = "my-secret-question-text"
    provider = FakeProvider(exc=TimeoutError(status_code=504, original_error_type="ServerError"))
    client = make_client(settings=make_settings(max_retries=0), provider=provider)
    caplog.set_level(logging.INFO)

    response = client.post("/chat", headers=auth_headers(), json=valid_body(question=secret_question, strategy="cheap"))

    assert response.status_code == 504
    messages = [r.getMessage() for r in caplog.records]
    assert any("provider_attempt" in m for m in messages)
    for message in messages:
        assert secret_question not in message
        assert TEST_KEY not in message
        assert "fake-gemini-key" not in message


def test_startup_fails_when_api_key_missing() -> None:
    settings = make_settings(gateway_api_key="")

    with pytest.raises(RuntimeError) as exc_info:
        create_app(settings=settings)

    message = str(exc_info.value)
    assert "GATEWAY_API_KEY is missing or blank" in message
    assert "Copy .env.example to .env" in message


def test_startup_fails_when_api_key_blank() -> None:
    settings = make_settings(gateway_api_key="   ")

    with pytest.raises(RuntimeError) as exc_info:
        create_app(settings=settings)

    assert "GATEWAY_API_KEY is missing or blank" in str(exc_info.value)


# ---------------- Phase 5 agent (/chat use_agent=true) ----------------

class FakeAgentProvider:
    """Fake provider for agent endpoint tests."""

    def __init__(self, responses: list[ProviderResult] | None = None, exc: Exception | None = None):
        self._responses = list(responses or [])
        self.exc = exc
        self.calls: list[dict] = []

    def complete(self, model: str, messages: list[dict[str, str]]) -> ProviderResult:
        # not used in agent path
        self.calls.append({"model": model, "messages": messages, "kind": "complete"})
        if self.exc:
            raise self.exc
        return self._responses.pop(0)

    def complete_with_tools(self, *, model, contents, tool_declarations, system_instruction) -> ProviderResult:
        self.calls.append({
            "model": model,
            "contents": contents,
            "tool_declarations": [getattr(d, "name", None) for d in tool_declarations],
            "system_instruction": system_instruction,
            "kind": "tools",
        })
        if self.exc:
            raise self.exc
        if not self._responses:
            raise AssertionError("No more fake responses")
        return self._responses.pop(0)


def _agent_resp(*, text="", function_calls=None, raw_content=None, in_tok=1, out_tok=2, model="gemini-medium"):
    return ProviderResult(
        text=text,
        model=model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=in_tok + out_tok,
        latency_ms=1.0,
        function_calls=function_calls or [],
        raw_content=raw_content,
    )


def test_chat_use_agent_true_returns_tool_calls(tmp_path) -> None:
    # Agent path: model asks for calculator, then returns final answer.
    raw = object()
    provider = FakeAgentProvider([
        _agent_resp(function_calls=[{"name": "calculator", "args": {"expression": "19 * 7"}}], raw_content=raw),
        _agent_resp(text="19 * 7 = 133."),
    ])
    settings = make_settings(orders_db_path=str(tmp_path / "orders.db"))
    client = make_client(settings=settings, provider=provider)

    response = client.post(
        "/chat",
        headers=auth_headers(),
        json={**valid_body(question="What is 19 * 7?"), "use_agent": True},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "19 * 7 = 133."
    assert data["tool_calls"] == [{"name": "calculator", "arguments": {"expression": "19 * 7"}, "status": "ok"}]
    assert data["input_tokens"] == 2
    assert data["output_tokens"] == 4
    assert "request_id" in data
    # ensure tool declarations were passed
    assert provider.calls[0]["kind"] == "tools"
    assert set(provider.calls[0]["tool_declarations"]) == {"calculator", "knowledge_lookup", "order_lookup"}


def test_chat_use_agent_false_does_not_call_tools(tmp_path) -> None:
    provider = FakeAgentProvider()
    # For non-agent path, make_client expects .complete; give it via FakeProvider-like behavior.
    class PlainProvider:
        def __init__(self):
            self.calls = []
        def complete(self, model, messages):
            self.calls.append((model, messages))
            return ProviderResult(text="plain", model=model, input_tokens=1, output_tokens=1, total_tokens=2, latency_ms=1.0)

    plain = PlainProvider()
    client = make_client(settings=make_settings(orders_db_path=str(tmp_path / "orders.db")), provider=plain)
    response = client.post("/chat", headers=auth_headers(), json={**valid_body(question="What is 2+2?"), "use_agent": False})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "plain"
    assert data["tool_calls"] == []
    assert len(plain.calls) == 1


def test_chat_use_agent_missing_orders_db_returns_answer_not_500(tmp_path) -> None:
    # order_lookup on missing DB should become tool error; agent should still answer.
    raw = object()
    provider = FakeAgentProvider([
        _agent_resp(function_calls=[{"name": "order_lookup", "args": {"order_id": "ORD1001"}}], raw_content=raw),
        _agent_resp(text="I could not look up that order because the order data is unavailable."),
    ])
    settings = make_settings(orders_db_path=str(tmp_path / "missing.db"))
    client = make_client(settings=settings, provider=provider)

    response = client.post(
        "/chat",
        headers=auth_headers(),
        json={**valid_body(question="What is the status of order ORD1001?"), "use_agent": True},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["tool_calls"][0]["name"] == "order_lookup"
    assert data["tool_calls"][0]["status"] == "error"
    assert "could not" in data["answer"].lower() or "unavailable" in data["answer"].lower()


def test_chat_use_agent_auth_and_rate_limit_still_enforced(tmp_path) -> None:
    raw = object()
    provider = FakeAgentProvider([
        _agent_resp(function_calls=[{"name": "calculator", "args": {"expression": "1+1"}}], raw_content=raw),
        _agent_resp(text="2"),
    ])
    settings = make_settings(rate_limit_per_minute=1, orders_db_path=str(tmp_path / "orders.db"))
    client = make_client(settings=settings, provider=provider)

    bad = client.post("/chat", headers={"X-API-Key": "wrong"}, json={**valid_body(), "use_agent": True})
    assert bad.status_code == 401

    ok = client.post("/chat", headers=auth_headers(), json={**valid_body(question="1+1?"), "use_agent": True})
    assert ok.status_code == 200

    limited = client.post("/chat", headers=auth_headers(), json={**valid_body(question="2+2?"), "use_agent": True})
    assert limited.status_code == 429


def test_chat_use_agent_422_for_bad_body() -> None:
    client = make_client(provider=FakeAgentProvider([]))
    response = client.post("/chat", headers=auth_headers(), json={"question": "", "use_agent": True})
    assert response.status_code == 422


def test_eval_endpoints_require_auth_and_return_safe_summaries(tmp_path) -> None:
    from app.database.connection import create_db_engine
    from app.database.repository import Repository

    db_path = tmp_path / "eval.db"
    settings = make_settings(database_url=f"sqlite:///{db_path}")
    engine = create_db_engine(settings.database_url)
    repository = Repository(engine)
    repository.create_tables()
    repository.create_run(
        run_id="run-a",
        strategy="auto",
        dataset_name="eval/test.json",
        dataset_sha256="a" * 64,
        planned_cases=1,
        started_at="2026-12-20T00:00:00.000+00:00",
    )
    repository.save_result(
        run_id="run-a",
        test_case_id="T001",
        request_id="req-1",
        strategy="auto",
        category="agent",
        expected_category="complex",
        router_category="complex",
        rule_passed=False,
        required_fact_score=0.0,
        final_status="NEEDS_REVIEW",
        tool_correct=True,
        args_correct=True,
        reason="synthetic reason",
        answer_excerpt="synthetic excerpt",
    )
    repository.record_request(
        request={
            "request_id": "req-1",
            "created_at": "2026-12-20T00:01:00.000+00:00",
            "strategy": "auto",
            "question": "SECRET_QUESTION",
            "response": "SECRET_RESPONSE",
            "category": "agent",
            "route_reason": "test",
            "final_model": "m-complex",
            "status": 200,
            "latency_ms": 10.0,
            "fallback_used": False,
            "cache_hit": False,
            "eval_run_id": "run-a",
        },
        llm_calls=[
            {
                "request_id": "req-1",
                "created_at": "2026-12-20T00:01:00.000+00:00",
                "purpose": "answer",
                "model": "m-complex",
                "attempt": 1,
                "status": "ok",
                "error_type": None,
                "latency_ms": 10.0,
                "input_tokens": 10,
                "output_tokens": 5,
                "estimated_cost": 0.01,
                "price_missing": False,
                "eval_run_id": "run-a",
            }
        ],
        tool_executions=[],
    )
    engine.dispose()

    client = make_client(settings=settings)

    assert client.get("/eval/runs").status_code == 401
    assert client.get("/eval/runs/run-a").status_code == 401

    listing = client.get("/eval/runs", headers=auth_headers())
    assert listing.status_code == 200
    assert listing.json()["items"][0]["run_id"] == "run-a"
    assert "SECRET_QUESTION" not in str(listing.json())

    detail = client.get("/eval/runs/run-a", headers=auth_headers())
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["run_id"] == "run-a"
    assert payload["counts"]["counts"]["NEEDS_REVIEW"] == 1
    assert payload["by_category"]["agent"]["total"] == 1
    assert payload["agent_accuracy"]["tool"] == 1.0
    assert payload["failed_cases"][0]["case_id"] == "T001"
    assert "SECRET_QUESTION" not in str(payload)
    assert "SECRET_RESPONSE" not in str(payload)

    missing = client.get("/eval/runs/nope", headers=auth_headers())
    assert missing.status_code == 404


def test_chat_oversized_raw_body_returns_413_before_json_parse() -> None:
    client = make_client(provider=FakeProvider())
    # Invalid JSON larger than MAX_REQUEST_BODY_BYTES (32 KiB) must still return 413, not 400.
    oversized = b'{"question": "' + (b"x" * 40_000)
    response = client.post(
        "/chat",
        headers={**auth_headers(), "Content-Type": "application/json"},
        content=oversized,
    )
    assert response.status_code == 413
    assert response.json()["detail"] == "Request body too large"


def test_chat_normal_body_within_limit_succeeds() -> None:
    client = make_client(provider=FakeProvider())
    response = client.post("/chat", headers=auth_headers(), json=valid_body(question="x" * 4000))
    assert response.status_code == 200
