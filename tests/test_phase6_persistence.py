"""Offline tests for Phase 6: persistence, cost, cache and analytics.

Every test uses a fresh temp SQLite file from conftest.py. No real Gemini calls
and no real data/smartllm.db access.
"""

from __future__ import annotations

import json
import logging
import runpy
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.cache import ResponseCache
from app.core.fallback import AllAttemptsFailed, run as run_with_fallback
from app.core.providers import (
    ConnectionError,
    ProviderResult,
    RateLimitError,
    TimeoutError,
    UnknownProviderError,
)
from app.database.connection import create_db_engine, create_tables
from app.database.repository import Repository
from app.main import create_app
from app.monitoring.counters import persistence_write_failures

TEST_KEY = "test-secret-key"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_prices(path: Path, prices: dict) -> None:
    path.write_text(json.dumps(prices), encoding="utf-8")


def make_settings(tmp_path: Path, **overrides) -> Settings:
    """Build settings without reading the real .env file."""
    prices_path = tmp_path / "phase6_prices.json"
    if "prices_path" not in overrides:
        write_prices(prices_path, {})
    base = {
        "_env_file": None,
        "gateway_api_key": TEST_KEY,
        "rate_limit_per_minute": 100,
        "gemini_api_key": "fake-gemini-key",
        "model_simple": "gemini-simple",
        "model_medium": "gemini-medium",
        "model_complex": "gemini-complex",
        "model_judge": "gemini-judge",
        "request_timeout": 30.0,
        "max_output_tokens": 2048,
        "max_retries": 0,
        "backoff_base_seconds": 0.01,
        "backoff_max_seconds": 0.02,
        "total_deadline_seconds": 60.0,
        "orders_db_path": str(tmp_path / "orders.db"),
        "prices_path": str(prices_path),
        "store_text": False,
        "cache_enabled": False,
        "cache_ttl_seconds": 3600,
        "cache_max_entries": 500,
    }
    base.update(overrides)
    return Settings(**base)


class FakeProvider:
    def __init__(self, *, result=None, exc=None, outcomes=None):
        self.result = result
        self.exc = exc
        self.outcomes = outcomes or {}
        self.calls: list[dict] = []

    def complete(self, model, messages):
        self.calls.append({"model": model, "messages": messages})
        if model in self.outcomes:
            outcome = self.outcomes[model].pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        if self.exc is not None:
            raise self.exc
        if self.result is not None:
            if self.result.model == "echo":
                return ProviderResult(
                    text=self.result.text,
                    model=model,
                    input_tokens=self.result.input_tokens,
                    output_tokens=self.result.output_tokens,
                    total_tokens=self.result.total_tokens,
                    latency_ms=self.result.latency_ms,
                    function_calls=self.result.function_calls,
                    raw_content=self.result.raw_content,
                )
            return self.result
        return ProviderResult(text="ok", model=model, input_tokens=1, output_tokens=1, total_tokens=2, latency_ms=1.0)


class FakeAgentProvider(FakeProvider):
    def complete_with_tools(self, *, model, contents, tool_declarations, system_instruction):
        self.calls.append({"model": model, "contents": contents, "kind": "tools"})
        return self.complete(model, contents)


def success_result(*, text="hello", in_tok=100_000, out_tok=50_000, function_calls=None, raw_content=None) -> ProviderResult:
    return ProviderResult(
        text=text,
        model="echo",
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=in_tok + out_tok,
        latency_ms=1.0,
        function_calls=function_calls or [],
        raw_content=raw_content,
    )


def auth_headers(**extra) -> dict[str, str]:
    return {"X-API-Key": TEST_KEY, **extra}


def body(question="What is 2+2?", **overrides) -> dict:
    value = {"question": question, "strategy": "auto", "use_agent": False}
    value.update(overrides)
    return value


def make_client(settings: Settings, provider, *, repository=None, cache=None) -> TestClient:
    app = create_app(
        settings=settings,
        provider=provider,
        repository=repository,
        cache=cache,
    )
    return TestClient(app)


def repo_for(settings: Settings) -> Repository:
    return Repository(create_db_engine(settings.database_url))


# ---------------- real DB guard ----------------


def test_real_database_is_untouched_by_test_suite(real_db_baseline) -> None:
    from conftest import real_db_snapshot

    assert real_db_snapshot() == real_db_baseline


# ---------------- cost + recording ----------------


def test_success_records_request_and_known_price_cost(tmp_path: Path) -> None:
    prices_path = tmp_path / "prices.json"
    write_prices(
        prices_path,
        {"gemini-simple": {"input_per_1m": 1.0, "output_per_1m": 2.0}},
    )
    settings = make_settings(tmp_path, prices_path=str(prices_path))
    provider = FakeProvider(result=success_result())
    client = make_client(settings, provider)

    response = client.post("/chat", headers=auth_headers(), json=body())

    assert response.status_code == 200
    data = response.json()
    assert data["estimated_cost"] == pytest.approx(0.2)
    assert data["price_missing"] is False

    detail = repo_for(settings).get_request(data["request_id"])
    assert detail is not None
    assert detail["status"] == 200
    assert detail["question"] is None
    assert detail["response"] is None
    assert detail["eval_run_id"] is None
    assert detail["cache_hit"] is False
    assert len(detail["llm_calls"]) == 1
    call = detail["llm_calls"][0]
    assert call["purpose"] == "answer"
    assert call["status"] == "ok"
    assert call["model"] == "gemini-simple"
    assert call["input_tokens"] == 100_000
    assert call["output_tokens"] == 50_000
    assert call["estimated_cost"] == pytest.approx(0.2)
    assert call["price_missing"] is False
    assert detail["tool_executions"] == []


def test_missing_price_returns_none_and_is_labelled_everywhere(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    client = make_client(settings, FakeProvider(result=success_result()))

    response = client.post("/chat", headers=auth_headers(), json=body())

    assert response.status_code == 200
    assert response.json()["estimated_cost"] is None
    assert response.json()["price_missing"] is True

    overview = repo_for(settings).overview()
    assert overview["calls_with_missing_price"] == 1
    assert overview["total_cost_is_complete"] is False
    assert overview["estimated_cost_known_prices_only"] == 0.0

    by_model = repo_for(settings).by_model()
    assert by_model[0]["calls_with_missing_price"] == 1
    assert by_model[0]["total_cost_is_complete"] is False
    assert "estimated_cost_known_prices_only" in by_model[0]


@pytest.mark.parametrize(
    "exc,expected_status",
    [
        (TimeoutError(status_code=504, original_error_type="ServerError"), 504),
        (RateLimitError(status_code=429, original_error_type="ClientError"), 429),
        (ConnectionError(status_code=503, original_error_type="APIError"), 503),
    ],
)
def test_provider_failures_are_recorded_after_routing(tmp_path: Path, exc: Exception, expected_status: int) -> None:
    settings = make_settings(tmp_path)
    client = make_client(settings, FakeProvider(exc=exc))

    response = client.post("/chat", headers=auth_headers(), json=body(strategy="cheap"))

    assert response.status_code == expected_status
    repo = repo_for(settings)
    rows = repo.history()
    assert len(rows) == 1
    assert rows[0]["status"] == expected_status
    detail = repo.get_request(rows[0]["request_id"])
    assert detail is not None
    assert len(detail["llm_calls"]) == 1
    assert detail["llm_calls"][0]["status"] == "error"
    assert detail["llm_calls"][0]["estimated_cost"] is None
    assert detail["llm_calls"][0]["price_missing"] is False


def test_auth_validation_and_gateway_rate_limit_are_not_recorded(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, rate_limit_per_minute=1)
    client = make_client(settings, FakeProvider(result=success_result()))

    # These all happen before routing, so none of them create a request row.
    assert client.post("/chat", json=body()).status_code == 401
    assert client.post("/chat", headers=auth_headers(), json=body(question="")).status_code == 422
    assert client.post("/chat", headers=auth_headers(), json=body()).status_code == 429

    rows = repo_for(settings).history(include_eval=True)
    assert rows == []


def test_fallback_attempts_are_all_recorded(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    provider = FakeProvider(
        outcomes={
            "gemini-simple": [TimeoutError(status_code=504, original_error_type="ServerError")],
            "gemini-medium": [
                ProviderResult(text="fallback", model="gemini-medium", input_tokens=10, output_tokens=5, total_tokens=15, latency_ms=1.0)
            ],
        }
    )
    client = make_client(settings, provider)

    response = client.post("/chat", headers=auth_headers(), json=body(question="What is Python?"))

    assert response.status_code == 200
    assert response.json()["fallback_used"] is True
    detail = repo_for(settings).get_request(response.json()["request_id"])
    assert detail is not None
    assert [call["model"] for call in detail["llm_calls"]] == ["gemini-simple", "gemini-medium"]
    assert [call["status"] for call in detail["llm_calls"]] == ["error", "ok"]
    assert detail["fallback_used"] is True


# ---------------- text storage + agent ----------------


def _agent_result(text: str, function_calls: list[dict] | None = None, raw_content=None) -> ProviderResult:
    return success_result(text=text, function_calls=function_calls, raw_content=raw_content)


def test_agent_records_purpose_and_tool_execution_without_text(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, store_text=False)
    provider = FakeAgentProvider(
        outcomes={
            "gemini-simple": [
                _agent_result("", [{"name": "calculator", "args": {"expression": "19 * 7"}}], object()),
                _agent_result("19 * 7 = 133."),
            ]
        }
    )
    client = make_client(settings, provider)

    response = client.post(
        "/chat",
        headers=auth_headers(),
        json=body(question="secret-agent-question", use_agent=True),
    )

    assert response.status_code == 200
    detail = repo_for(settings).get_request(response.json()["request_id"])
    assert detail is not None
    assert detail["question"] is None
    assert detail["response"] is None
    assert {call["purpose"] for call in detail["llm_calls"]} == {"agent"}
    assert len(detail["tool_executions"]) == 1
    tool = detail["tool_executions"][0]
    assert tool["tool_name"] == "calculator"
    assert tool["arguments"] is None
    assert tool["status"] == "ok"
    stored = json.dumps(detail, ensure_ascii=False)
    assert "secret-agent-question" not in stored
    assert "fake-gemini-key" not in stored


def test_store_text_true_caps_question_answer_and_arguments(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, store_text=True)
    provider = FakeAgentProvider(
        outcomes={
            "gemini-simple": [
                _agent_result("", [{"name": "calculator", "args": {"expression": "2 * 3"}}], object()),
                _agent_result("answer:" + "x" * 2500),
            ]
        }
    )
    client = make_client(settings, provider)
    long_question = "q" * 2500

    response = client.post(
        "/chat",
        headers=auth_headers(),
        json=body(question=long_question, use_agent=True),
    )

    assert response.status_code == 200
    detail = repo_for(settings).get_request(response.json()["request_id"])
    assert detail is not None
    assert detail["question"] is not None and len(detail["question"]) < len(long_question)
    assert detail["response"] is not None and len(detail["response"]) <= 2013
    assert detail["question"].endswith("[truncated]")
    assert detail["tool_executions"][0]["arguments"] is not None
    assert "2 * 3" in detail["tool_executions"][0]["arguments"]


# ---------------- persistence failure isolation ----------------


class BrokenRepository:
    def record_request(self, **kwargs):
        raise RuntimeError("SECRET-PERSISTENCE-DETAIL")


def test_persistence_failure_returns_response_and_increments_counter(tmp_path: Path, caplog) -> None:
    persistence_write_failures.reset()
    settings = make_settings(tmp_path)
    client = make_client(settings, FakeProvider(result=success_result()), repository=BrokenRepository())
    caplog.set_level(logging.WARNING)

    response = client.post("/chat", headers=auth_headers(), json=body())

    assert response.status_code == 200
    assert response.json()["answer"] == "hello"
    assert persistence_write_failures.get() == 1
    warnings = [record.getMessage() for record in caplog.records if "persistence_write_failed" in record.getMessage()]
    assert warnings
    assert "RuntimeError" in warnings[-1]
    assert "SECRET-PERSISTENCE-DETAIL" not in warnings[-1]


def test_show_stats_includes_persistence_failure_counter(tmp_path: Path, capsys, monkeypatch) -> None:
    persistence_write_failures.reset()
    persistence_write_failures.increment()
    persistence_write_failures.increment()
    settings = make_settings(tmp_path)
    create_tables(create_db_engine(settings.database_url))

    script = PROJECT_ROOT / "scripts" / "show_stats.py"
    old_argv = sys.argv
    sys.argv = [str(script)]
    try:
        monkeypatch.setenv("DATABASE_URL", settings.database_url)
        monkeypatch.setenv("PRICES_PATH", settings.prices_path)
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = old_argv

    output = capsys.readouterr().out
    assert "overview:" in output
    assert "by_model:" in output
    assert "reliability:" in output
    assert "estimated_cost_known_prices_only" in output
    assert "persistence_write_failures: 2" in output
    persistence_write_failures.reset()


# ---------------- eval header + cache ----------------


def test_eval_header_validates_stores_and_bypasses_cache(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, cache_enabled=True)
    provider = FakeProvider(result=success_result())
    client = make_client(settings, provider)

    first = client.post("/chat", headers=auth_headers(), json=body())
    evaluated = client.post(
        "/chat",
        headers=auth_headers(**{"X-Eval-Run-Id": "run_123"}),
        json=body(),
    )

    assert first.status_code == 200
    assert evaluated.status_code == 200
    assert len(provider.calls) == 2

    bad = client.post(
        "/chat",
        headers=auth_headers(**{"X-Eval-Run-Id": "bad/id"}),
        json=body(),
    )
    assert bad.status_code == 422
    assert len(provider.calls) == 2

    repo = repo_for(settings)
    normal = repo.history()
    eval_rows = repo.history(eval_run_id="run_123")
    all_rows = repo.history(include_eval=True)
    assert len(normal) == 1
    assert len(eval_rows) == 1
    assert len(all_rows) == 2
    assert eval_rows[0]["eval_run_id"] == "run_123"


def test_cache_hit_returns_new_id_no_calls_and_zero_cost(tmp_path: Path) -> None:
    prices_path = tmp_path / "prices.json"
    write_prices(prices_path, {"gemini-simple": {"input_per_1m": 1.0, "output_per_1m": 2.0}})
    settings = make_settings(tmp_path, prices_path=str(prices_path), cache_enabled=True)
    provider = FakeProvider(result=success_result())
    client = make_client(settings, provider)

    first = client.post("/chat", headers=auth_headers(), json=body())
    second = client.post("/chat", headers=auth_headers(), json=body())

    assert first.status_code == second.status_code == 200
    first_data = first.json()
    second_data = second.json()
    assert second_data["request_id"] != first_data["request_id"]
    assert second_data["answer"] == first_data["answer"]
    assert second_data["cache_hit"] is True
    assert second_data["estimated_cost"] == 0.0
    assert second_data["price_missing"] is False
    assert second_data["input_tokens"] == 0
    assert second_data["output_tokens"] == 0
    assert len(provider.calls) == 1

    repo = repo_for(settings)
    detail = repo.get_request(second_data["request_id"])
    assert detail is not None
    assert detail["cache_hit"] is True
    assert detail["llm_calls"] == []
    assert detail["tool_executions"] == []
    assert repo.overview()["cache_hits"] == 1


def test_cache_disabled_by_default(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    provider = FakeProvider(result=success_result())
    client = make_client(settings, provider)

    client.post("/chat", headers=auth_headers(), json=body())
    second = client.post("/chat", headers=auth_headers(), json=body())

    assert second.json()["cache_hit"] is False
    assert len(provider.calls) == 2


def test_cache_ttl_eviction_and_normalization() -> None:
    now = [0.0]
    cache = ResponseCache(enabled=True, ttl_seconds=5, max_entries=2, clock=lambda: now[0])
    key_a = ResponseCache.make_key(
        strategy="auto", question="  Hello   WORLD ", primary_model="m1", fallback_model="m2"
    )
    key_same = ResponseCache.make_key(
        strategy="auto", question="hello world", primary_model="m1", fallback_model="m2"
    )
    key_b = ResponseCache.make_key(strategy="auto", question="other", primary_model="m1", fallback_model="m2")
    key_c = ResponseCache.make_key(strategy="auto", question="third", primary_model="m1", fallback_model="m2")

    assert key_a == key_same
    cache.set(key_a, {"answer": "a"})
    cache.set(key_b, {"answer": "b"})
    assert cache.get(key_a) == {"answer": "a"}
    cache.set(key_c, {"answer": "c"})

    assert cache.get(key_b) is None  # oldest was evicted
    assert cache.get(key_c) == {"answer": "c"}
    now[0] = 6.0
    assert cache.get(key_a) is None  # expired


# ---------------- analytics + endpoints ----------------


def _stored_request(*, latency_ms: float, status: int = 200, eval_run_id: str | None = None) -> dict:
    return {
        "request_id": str(uuid.uuid4()),
        "created_at": "2026-01-01T00:00:00.000+00:00",
        "strategy": "auto",
        "question": None,
        "response": None,
        "category": "simple",
        "route_reason": "test",
        "final_model": "gemini-simple",
        "status": status,
        "latency_ms": latency_ms,
        "fallback_used": 0,
        "cache_hit": 0,
        "eval_run_id": eval_run_id,
    }


def test_analytics_use_nearest_rank_p95_and_exclude_eval_by_default(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    repo = repo_for(settings)
    create_tables(create_db_engine(settings.database_url))
    for latency in [10.0, 20.0, 30.0, 40.0, 50.0]:
        repo.record_request(request=_stored_request(latency_ms=latency), llm_calls=[], tool_executions=[])
    repo.record_request(
        request=_stored_request(latency_ms=999.0, eval_run_id="eval-1"),
        llm_calls=[],
        tool_executions=[],
    )

    overview = repo.overview()
    assert overview["p50_latency_ms"] == 30.0
    assert overview["p95_latency_ms"] == 50.0
    assert overview["requests"] == 5
    assert "nearest-rank" in overview["latency_basis"]
    assert repo.overview(include_eval=True)["requests"] == 6
    assert repo.overview(eval_run_id="eval-1")["requests"] == 1


def test_requests_endpoints_auth_limit_and_detail(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    provider = FakeProvider(result=success_result())
    client = make_client(settings, provider)

    first = client.post("/chat", headers=auth_headers(), json=body(question="one"))
    second = client.post("/chat", headers=auth_headers(), json=body(question="two"))
    request_id = first.json()["request_id"]

    assert client.get("/requests").status_code == 401
    listing = client.get("/requests", headers=auth_headers())
    assert listing.status_code == 200
    assert len(listing.json()["items"]) == 2
    assert "persistence_write_failures" in listing.json()
    assert client.get("/requests?limit=101", headers=auth_headers()).status_code == 422
    assert len(client.get("/requests?limit=1", headers=auth_headers()).json()["items"]) == 1

    assert client.get("/requests/unknown-id", headers=auth_headers()).status_code == 404
    detail = client.get(f"/requests/{request_id}", headers=auth_headers())
    assert detail.status_code == 200
    assert "llm_calls" in detail.json()
    assert "tool_executions" in detail.json()
    assert detail.json()["request_id"] == request_id
    assert second.status_code == 200


def test_concurrent_writes_from_several_threads(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    engine = create_db_engine(settings.database_url)
    create_tables(engine)
    repo = Repository(engine)
    barrier = threading.Barrier(8)

    def worker(worker_index: int) -> None:
        barrier.wait(timeout=10)
        for row_index in range(5):
            repo.record_request(
                request=_stored_request(latency_ms=float(worker_index * 10 + row_index)),
                llm_calls=[],
                tool_executions=[],
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))

    assert len(repo.history(limit=100)) == 40


# ---------------- attempts metadata ----------------


def test_re_raised_provider_error_carries_attempts(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    def bad_call(model, payload):
        raise UnknownProviderError(status_code=400, original_error_type="ClientError")

    with pytest.raises(UnknownProviderError) as exc_info:
        run_with_fallback(
            call=bad_call,
            models=["gemini-simple"],
            messages=[],
            settings=settings,
            request_id="attempt-test",
        )

    exc = exc_info.value
    assert hasattr(exc, "attempts")
    assert len(exc.attempts) == 1
    assert exc.attempts[0].status == "error"


def test_all_attempts_failed_has_attempts(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    def bad_call(model, payload):
        raise TimeoutError(status_code=504, original_error_type="ServerError")

    with pytest.raises(AllAttemptsFailed) as exc_info:
        run_with_fallback(
            call=bad_call,
            models=["gemini-simple"],
            messages=[],
            settings=settings,
            request_id="attempt-test",
        )

    assert len(exc_info.value.attempts) == 1


# ---------------- additional approval-coverage cases ----------------


def test_provider_error_is_never_cached(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, cache_enabled=True)
    provider = FakeProvider(exc=TimeoutError(status_code=504, original_error_type="ServerError"))
    client = make_client(settings, provider)

    first = client.post("/chat", headers=auth_headers(), json=body(strategy="cheap"))
    second = client.post("/chat", headers=auth_headers(), json=body(strategy="cheap"))

    assert first.status_code == second.status_code == 504
    assert len(provider.calls) == 2
    rows = repo_for(settings).history()
    assert len(rows) == 2
    assert {row["status"] for row in rows} == {504}
    assert all(row["cache_hit"] is False for row in rows)


def test_use_agent_requests_are_never_cached(tmp_path: Path) -> None:
    class ToolOnlyProvider:
        def __init__(self, responses: list[ProviderResult]) -> None:
            self._responses = list(responses)
            self.calls: list[dict] = []

        def complete_with_tools(self, *, model, contents, tool_declarations, system_instruction) -> ProviderResult:
            self.calls.append({"model": model, "contents": contents})
            return self._responses.pop(0)

    provider = ToolOnlyProvider(
        [
            _agent_result("", [{"name": "calculator", "args": {"expression": "1+1"}}], object()),
            _agent_result("agent answer one"),
            _agent_result("", [{"name": "calculator", "args": {"expression": "1+1"}}], object()),
            _agent_result("agent answer two"),
        ]
    )
    settings = make_settings(tmp_path, cache_enabled=True)
    client = make_client(settings, provider)

    first = client.post(
        "/chat",
        headers=auth_headers(),
        json=body(question="same agent question", strategy="cheap", use_agent=True),
    )
    second = client.post(
        "/chat",
        headers=auth_headers(),
        json=body(question="same agent question", strategy="cheap", use_agent=True),
    )

    assert first.status_code == second.status_code == 200
    assert first.json()["answer"] == "agent answer one"
    assert second.json()["answer"] == "agent answer two"
    assert len(provider.calls) == 4  # two rounds for each of two requests
    rows = repo_for(settings).history()
    assert len(rows) == 2
    assert all(row["cache_hit"] is False for row in rows)


def test_cache_key_changes_with_strategy_and_models_no_stale_answer(tmp_path: Path) -> None:
    question = "same question for cache keys"
    base_key = ResponseCache.make_key(
        strategy="auto", question=question, primary_model="m1", fallback_model="m2"
    )
    assert base_key != ResponseCache.make_key(
        strategy="cheap", question=question, primary_model="m1", fallback_model="m2"
    )
    assert base_key != ResponseCache.make_key(
        strategy="auto", question=question, primary_model="m1-v2", fallback_model="m2"
    )
    assert base_key != ResponseCache.make_key(
        strategy="auto", question=question, primary_model="m1", fallback_model="m2-v2"
    )

    shared_cache = ResponseCache(enabled=True, ttl_seconds=3600, max_entries=500)
    settings_one = make_settings(tmp_path, cache_enabled=True)
    settings_two = make_settings(tmp_path, cache_enabled=True, model_simple="gemini-simple-v2")
    provider_one = FakeProvider(result=success_result(text="answer from old model"))
    provider_two = FakeProvider(result=success_result(text="answer from new model"))

    first_app = create_app(settings=settings_one, provider=provider_one, cache=shared_cache)
    second_app = create_app(settings=settings_two, provider=provider_two, cache=shared_cache)

    with TestClient(first_app) as first_client:
        first = first_client.post("/chat", headers=auth_headers(), json=body(question=question, strategy="cheap"))
    with TestClient(second_app) as second_client:
        second = second_client.post("/chat", headers=auth_headers(), json=body(question=question, strategy="cheap"))

    assert first.status_code == second.status_code == 200
    assert first.json()["answer"] == "answer from old model"
    assert second.json()["answer"] == "answer from new model"
    assert len(provider_one.calls) == 1
    assert len(provider_two.calls) == 1


def test_persistence_failure_warning_has_only_exception_class_name(tmp_path: Path, caplog) -> None:
    persistence_write_failures.reset()
    secret_question = "secret-question-zebra"
    secret_answer = "secret-answer-unicorn"
    secret_gemini_key = "secret-gemini-key-axolotl"

    class SecretBrokenRepository:
        def record_request(self, **kwargs):
            raise RuntimeError(
                f"question={secret_question} answer={secret_answer} key={secret_gemini_key}"
            )

    settings = make_settings(tmp_path, gemini_api_key=secret_gemini_key)
    provider = FakeProvider(result=success_result(text=secret_answer))
    client = make_client(settings, provider, repository=SecretBrokenRepository())
    caplog.set_level(logging.WARNING)

    response = client.post("/chat", headers=auth_headers(), json=body(question=secret_question))

    assert response.status_code == 200
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "persistence_write_failed" in record.getMessage()
    ]
    assert warnings == ["persistence_write_failed exception=RuntimeError"]
    for secret in (secret_question, secret_answer, secret_gemini_key, TEST_KEY):
        assert secret not in warnings[0]
    persistence_write_failures.reset()


def test_failed_attempt_has_no_tokens_or_cost_and_request_cost_ignores_it(tmp_path: Path) -> None:
    prices_path = tmp_path / "prices.json"
    write_prices(prices_path, {"gemini-simple": {"input_per_1m": 1.0, "output_per_1m": 2.0}})
    settings = make_settings(
        tmp_path,
        prices_path=str(prices_path),
        max_retries=1,
    )
    provider = FakeProvider(
        outcomes={
            "gemini-simple": [
                TimeoutError(status_code=504, original_error_type="ServerError"),
                ProviderResult(
                    text="ok after timeout",
                    model="gemini-simple",
                    input_tokens=1_000_000,
                    output_tokens=1_000_000,
                    total_tokens=2_000_000,
                    latency_ms=1.0,
                ),
            ]
        }
    )
    client = make_client(settings, provider)

    response = client.post("/chat", headers=auth_headers(), json=body(strategy="cheap"))

    assert response.status_code == 200
    assert response.json()["estimated_cost"] == pytest.approx(3.0)
    assert response.json()["retry_count"] == 1

    detail = repo_for(settings).get_request(response.json()["request_id"])
    assert detail is not None
    assert len(detail["llm_calls"]) == 2
    failed = detail["llm_calls"][0]
    successful = detail["llm_calls"][1]
    assert failed["status"] == "error"
    assert failed["input_tokens"] is None
    assert failed["output_tokens"] is None
    assert failed["estimated_cost"] is None
    assert failed["price_missing"] is False
    assert successful["status"] == "ok"
    assert successful["estimated_cost"] == pytest.approx(3.0)

    overview = repo_for(settings).overview()
    assert overview["estimated_cost_known_prices_only"] == pytest.approx(3.0)
    assert overview["calls_with_missing_price"] == 0


def test_store_text_true_stores_question_truncated_to_2000_characters(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, store_text=True)
    provider = FakeProvider(result=success_result(text="ok", in_tok=1, out_tok=1))
    client = make_client(settings, provider)
    long_question = "Q" * 2500 + "TAIL"

    response = client.post("/chat", headers=auth_headers(), json=body(question=long_question))

    assert response.status_code == 200
    detail = repo_for(settings).get_request(response.json()["request_id"])
    assert detail is not None
    assert detail["question"] is not None
    assert len(detail["question"]) == 2000
    assert detail["question"].endswith("…[truncated]")
    assert "TAIL" not in detail["question"]
