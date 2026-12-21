"""Tests for Phase 5 agent loop (no real Gemini calls)."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from app.agent.agent import run_agent
from app.agent.tool_registry import build_tool_declarations
from app.config import Settings
from app.core.providers import ProviderResult


def _settings(tmp_path) -> Settings:
    # Point orders DB to a temp path (tests create it when needed).
    return Settings(
        gateway_api_key="test-key",
        gemini_api_key="fake",
        model_simple="models/simple",
        model_medium="models/medium",
        model_complex="models/complex",
        orders_db_path=str(tmp_path / "orders.db"),
        agent_max_rounds=3,
        max_retries=0,
        total_deadline_seconds=60,
    )


class FakeProvider:
    """Fake provider that returns scripted complete_with_tools results."""

    def __init__(self, responses: list[ProviderResult]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete_with_tools(self, *, model, contents, tool_declarations, system_instruction):
        self.calls.append({
            "model": model,
            "contents": contents,
            "tool_declarations": tool_declarations,
            "system_instruction": system_instruction,
        })
        if not self._responses:
            raise AssertionError("No more fake responses")
        return self._responses.pop(0)


def _resp(*, text="", function_calls=None, raw_content=None, in_tok=1, out_tok=1, model="models/medium"):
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


def test_tool_call_then_final_answer(tmp_path) -> None:
    raw_model_content = object()  # sentinel: must be appended unchanged
    provider = FakeProvider([
        _resp(function_calls=[{"name": "calculator", "args": {"expression": "19 * 7"}}], raw_content=raw_model_content),
        _resp(text="19 * 7 = 133."),
    ])
    result = run_agent(
        question="What is 19 * 7?",
        model="models/medium",
        fallback_model="models/medium",
        settings=_settings(tmp_path),
        provider=provider,
        request_id="req-1",
    )
    assert result.complete is True
    assert "133" in result.answer
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "calculator"
    assert result.tool_calls[0].status == "ok"
    assert result.rounds == 2
    # Raw content was appended unchanged as the model turn.
    second_call_contents = provider.calls[1]["contents"]
    assert second_call_contents[1] is raw_model_content


def test_unknown_tool_rejected(tmp_path) -> None:
    provider = FakeProvider([
        _resp(function_calls=[{"name": "delete_files", "args": {"path": "/"}}], raw_content=object()),
        _resp(text="I cannot do that."),
    ])
    result = run_agent(
        question="delete stuff",
        model="models/medium",
        fallback_model="models/medium",
        settings=_settings(tmp_path),
        provider=provider,
        request_id="req-2",
    )
    assert result.tool_calls[0].status == "rejected"
    assert result.tool_calls[0].name == "delete_files"
    sent_parts = provider.calls[1]["contents"][2].parts
    fr = sent_parts[0].function_response
    assert fr.response["error"] == "unknown_tool"


def test_invalid_args_rejected(tmp_path) -> None:
    provider = FakeProvider([
        _resp(function_calls=[{"name": "calculator", "args": {"expression": 123}}], raw_content=object()),
        _resp(text="Bad args."),
    ])
    result = run_agent(
        question="calc",
        model="models/medium",
        fallback_model="models/medium",
        settings=_settings(tmp_path),
        provider=provider,
        request_id="req-3",
    )
    assert result.tool_calls[0].status == "invalid_arguments"


def test_tool_exception_becomes_error_result(tmp_path) -> None:
    # Missing orders DB -> FileNotFoundError inside tool; agent should return error result, no crash.
    provider = FakeProvider([
        _resp(function_calls=[{"name": "order_lookup", "args": {"order_id": "ORD1001"}}], raw_content=object()),
        _resp(text="I could not look up that order."),
    ])
    result = run_agent(
        question="status of ORD1001",
        model="models/medium",
        fallback_model="models/medium",
        settings=_settings(tmp_path),
        provider=provider,
        request_id="req-4",
    )
    assert result.complete is True
    assert result.tool_calls[0].status == "error"
    assert result.tool_calls[0].error_type == "FileNotFoundError"
    fr = provider.calls[1]["contents"][2].parts[0].function_response
    assert fr.response["error"] == "tool_error"
    assert fr.response["error_type"] == "FileNotFoundError"


def test_round_cap_stops(tmp_path) -> None:
    provider = FakeProvider([
        _resp(function_calls=[{"name": "calculator", "args": {"expression": "1+1"}}], raw_content=object()),
        _resp(function_calls=[{"name": "calculator", "args": {"expression": "2+2"}}], raw_content=object()),
        _resp(function_calls=[{"name": "calculator", "args": {"expression": "3+3"}}], raw_content=object()),
        _resp(text="should not be reached"),
    ])
    settings = _settings(tmp_path)
    settings.agent_max_rounds = 3
    result = run_agent(
        question="loop",
        model="models/medium",
        fallback_model="models/medium",
        settings=settings,
        provider=provider,
        request_id="req-5",
    )
    assert result.complete is False
    assert result.rounds == 3
    assert result.answer == "I could not complete this request."
    assert len(result.tool_calls) == 3


def test_per_round_tool_call_cap(tmp_path) -> None:
    calls = [{"name": "calculator", "args": {"expression": f"{i}+{i}"}} for i in range(5)]
    provider = FakeProvider([
        _resp(function_calls=calls, raw_content=object()),
        _resp(text="done"),
    ])
    result = run_agent(
        question="many",
        model="models/medium",
        fallback_model="models/medium",
        settings=_settings(tmp_path),
        provider=provider,
        request_id="req-6",
    )
    assert len(result.tool_calls) == 3
    assert all(tc.name == "calculator" for tc in result.tool_calls)
    sent_parts = provider.calls[1]["contents"][2].parts
    assert len(sent_parts) == 4
    assert sent_parts[-1].function_response.response["error"] == "too_many_tool_calls"


def test_only_registered_tools_declared(tmp_path) -> None:
    settings = _settings(tmp_path)
    decls = build_tool_declarations(settings.orders_db_path)
    names = {d.name for d in decls}
    assert names == {"calculator", "knowledge_lookup", "order_lookup"}


def test_agent_logs_no_question_args_results(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    secret_question = "SECRET_QUESTION_123"
    secret_arg = "SECRET_EXPR_999"
    provider = FakeProvider([
        _resp(function_calls=[{"name": "calculator", "args": {"expression": secret_arg}}], raw_content=object()),
        _resp(text="SECRET_ANSWER_456"),
    ])
    with caplog.at_level(logging.INFO):
        run_agent(
            question=secret_question,
            model="models/medium",
            fallback_model="models/medium",
            settings=_settings(tmp_path),
            provider=provider,
            request_id="req-log",
        )
    all_logs = "\n".join(r.message for r in caplog.records)
    assert secret_question not in all_logs
    assert secret_arg not in all_logs
    assert "SECRET_ANSWER_456" not in all_logs
    assert "agent_tool_call" in all_logs
    assert "tool=calculator" in all_logs


def test_agent_uses_fallback_run(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # Ensure run_agent routes model calls through fallback.run (not direct provider call).
    called = {"count": 0, "models": []}

    def fake_run(*, call, models, messages, settings, sleep=None, clock=None, request_id=None):
        called["count"] += 1
        called["models"] = list(models)
        res = call(models[0], messages)
        from app.core.fallback import AttemptRecord, FallbackResult
        attempt = AttemptRecord(model=models[0], attempt_number=1, status="ok", error_class=None, http_status=None, retryable=None, latency_ms=1.0, input_tokens=res.input_tokens, output_tokens=res.output_tokens)
        return FallbackResult(result=res, final_model=models[0], attempts=[attempt], retry_count=0, fallback_used=False)

    monkeypatch.setattr("app.agent.agent.run_with_fallback", fake_run)

    provider = FakeProvider([_resp(text="hello")])
    result = run_agent(
        question="hi",
        model="models/medium",
        fallback_model="models/complex",
        settings=_settings(tmp_path),
        provider=provider,
        request_id="req-fb",
    )
    assert called["count"] == 1
    assert called["models"] == ["models/medium", "models/complex"]
    assert result.answer == "hello"


def test_tool_result_capped_before_sent_back(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # Make knowledge_lookup return a huge string and ensure the function response is capped.
    from app.agent import tools as tool_mod

    def huge_lookup(topic: str):
        return {"found": True, "topic": topic, "fact": "Z" * 5000}

    # Patch the tool handler used by the registry/agent.
    monkeypatch.setattr(tool_mod, "knowledge_lookup", huge_lookup)
    # Also patch the registry's imported reference so specs use the patched function.
    monkeypatch.setattr("app.agent.tool_registry.knowledge_lookup", huge_lookup)

    provider = FakeProvider([
        _resp(function_calls=[{"name": "knowledge_lookup", "args": {"topic": "big"}}], raw_content=object()),
        _resp(text="ok"),
    ])
    result = run_agent(
        question="big?",
        model="models/medium",
        fallback_model="models/medium",
        settings=_settings(tmp_path),
        provider=provider,
        request_id="req-cap",
    )
    assert result.tool_calls[0].status == "ok"
    fr = provider.calls[1]["contents"][2].parts[0].function_response
    # capped result should be truncated marker dict
    assert fr.response.get("truncated") is True
    assert len(fr.response.get("preview", "")) <= 2105

def test_scripted_order_question_calls_order_lookup_and_returns_answer(tmp_path) -> None:
    # Real temp DB with ORD1001.
    import sqlite3
    db = tmp_path / "orders.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE orders (order_id TEXT PRIMARY KEY, status TEXT, item TEXT, expected_delivery TEXT)")
    conn.execute("INSERT INTO orders VALUES ('ORD1001','shipped','Wireless Mouse','2026-04-20')")
    conn.commit()
    conn.close()

    raw_model_content = object()
    provider = FakeProvider([
        _resp(function_calls=[{"name": "order_lookup", "args": {"order_id": "ORD1001"}}], raw_content=raw_model_content),
        _resp(text="Order ORD1001 (Wireless Mouse) is shipped. Expected delivery: 2026-04-20."),
    ])
    result = run_agent(
        question="What is the status of order ORD1001?",
        model="models/medium",
        fallback_model="models/medium",
        settings=_settings(tmp_path),
        provider=provider,
        request_id="req-order",
    )
    assert result.complete is True
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "order_lookup"
    assert result.tool_calls[0].arguments == {"order_id": "ORD1001"}
    assert result.tool_calls[0].status == "ok"
    assert "ORD1001" in result.answer
    assert "shipped" in result.answer.lower()
    # raw content preserved
    assert provider.calls[1]["contents"][1] is raw_model_content
