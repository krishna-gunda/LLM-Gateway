"""Offline tests for Chat Playground client, Streamlit page, and gateway integration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.config import Settings
from app.core.providers import ProviderResult
from app.main import create_app
from dashboard import chat_client, data as dash_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAYGROUND_PATH = PROJECT_ROOT / "dashboard" / "pages" / "0_Chat_Playground.py"


def test_send_chat_request_constructs_payload_and_auth_header():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "request_id": "req-123",
                "answer": "Paris.",
                "model": "gemini-3.5-flash-lite",
                "category": "simple",
                "reason": "factual",
                "latency_ms": 12.5,
                "estimated_cost": 0.0,
                "price_missing": False,
                "input_tokens": 5,
                "output_tokens": 2,
                "retry_count": 0,
                "fallback_used": False,
                "cache_hit": False,
                "tool_calls": [],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    outcome = chat_client.send_chat_request(
        question="  What is the capital of France?  ",
        strategy="auto",
        use_agent=False,
        base_url="http://127.0.0.1:8000/",
        api_key="secret-gateway-key",
        client=client,
    )

    assert outcome.ok is True
    assert outcome.data is not None
    assert outcome.data["answer"] == "Paris."
    assert captured["method"] == "POST"
    assert captured["url"] == "http://127.0.0.1:8000/chat"
    headers = captured["headers"]
    assert headers["x-api-key"] == "secret-gateway-key"
    assert "x-eval-run-id" not in headers
    assert captured["body"] == {
        "question": "What is the capital of France?",
        "strategy": "auto",
        "use_agent": False,
    }


def test_send_chat_request_rejects_empty_and_missing_key():
    empty = chat_client.send_chat_request(
        question="   ",
        base_url="http://127.0.0.1:8000",
        api_key="secret-gateway-key",
    )
    assert empty.ok is False
    assert "enter a question" in (empty.error or "").lower()

    missing_key = chat_client.send_chat_request(
        question="Hello?",
        base_url="http://127.0.0.1:8000",
        api_key="",
    )
    assert missing_key.ok is False
    assert "GATEWAY_API_KEY" in (missing_key.error or "")


@pytest.mark.parametrize(
    ("status_code", "detail", "expected_snippet"),
    [
        (401, "Invalid or missing API key", "401"),
        (422, "Validation error", "422"),
        (429, "Rate limit exceeded", "Gateway rate limit exceeded"),
        (429, "Provider rate limit exceeded", "Gemini provider rate limit or Free Tier quota exceeded"),
        (504, "Provider request timed out", "Provider error or timeout (Provider request timed out)"),
        (429, "Upstream busy", "Rate limit exceeded (Upstream busy)"),
        (500, "Internal error", "500"),
        (503, "Provider not configured", "Provider not configured"),
    ],
)
def test_send_chat_request_handles_http_errors(status_code, detail, expected_snippet):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"detail": detail})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    outcome = chat_client.send_chat_request(
        question="Hello?",
        base_url="http://127.0.0.1:8000",
        api_key="secret-gateway-key",
        client=client,
    )
    assert outcome.ok is False
    assert outcome.status_code == status_code
    assert expected_snippet in (outcome.error or "")
    assert "secret-gateway-key" not in (outcome.error or "")


@pytest.mark.parametrize(
    ("exc_factory", "expected_snippet"),
    [
        (lambda req: httpx.ConnectError("refused", request=req), "Could not connect"),
        (lambda req: httpx.ReadTimeout("timed out", request=req), "timed out"),
    ],
)
def test_send_chat_request_handles_network_and_timeout_errors_without_retries(exc_factory, expected_snippet):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise exc_factory(request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    outcome = chat_client.send_chat_request(
        question="Hello?",
        base_url="http://127.0.0.1:8000",
        api_key="secret-gateway-key",
        client=client,
    )
    assert calls == 1
    assert outcome.ok is False
    assert expected_snippet in (outcome.error or "")


def test_default_client_timeout_exceeds_backend_total_deadline():
    settings = Settings(_env_file=None)
    assert chat_client.DEFAULT_REQUEST_TIMEOUT_SECONDS > settings.total_deadline_seconds


def test_playground_renders_sends_displays_metadata_history_and_clears(monkeypatch):
    monkeypatch.setenv("GATEWAY_BASE_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("GATEWAY_API_KEY", "test-gateway-key")
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)

    responses = [
        chat_client.ChatCallOutcome(
            ok=True,
            status_code=200,
            data={
                "request_id": "req-1",
                "answer": "First answer from gateway.",
                "model": "gemini-3.5-flash-lite",
                "category": "simple",
                "reason": "factual",
                "latency_ms": 15.2,
                "estimated_cost": None,
                "price_missing": True,
                "input_tokens": 6,
                "output_tokens": 4,
                "retry_count": 0,
                "fallback_used": False,
                "cache_hit": False,
                "tool_calls": [],
            },
        ),
        chat_client.ChatCallOutcome(
            ok=True,
            status_code=200,
            data={
                "request_id": "req-2",
                "answer": "Order ORD1001 is shipped.",
                "model": "gemini-3.8-flash",
                "category": None,
                "reason": "strategy=cheap override",
                "latency_ms": 24.7,
                "estimated_cost": 0.0,
                "price_missing": False,
                "input_tokens": 10,
                "output_tokens": 8,
                "retry_count": 0,
                "fallback_used": False,
                "cache_hit": False,
                "tool_calls": [
                    {"name": "order_lookup", "arguments": {"order_id": "ORD1001"}, "status": "ok"}
                ],
            },
        ),
    ]
    calls: list[dict[str, object]] = []

    def fake_send(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(chat_client, "send_chat_request", fake_send)

    at = AppTest.from_file(str(PLAYGROUND_PATH), default_timeout=30).run()
    assert not at.exception
    assert any("Enter any question" in info.value for info in at.info)

    # Empty submission is rejected client-side without calling backend.
    next(b for b in at.button if b.label == "Send").click().run()
    assert len(calls) == 0
    assert any("enter a question" in err.value.lower() for err in at.error)

    # First question (default auto, no agent)
    at.text_area[0].input("What is 2 + 2?").run()
    next(b for b in at.button if b.label == "Send").click().run()
    assert not at.exception
    assert len(calls) == 1
    assert calls[0]["strategy"] == "auto"
    assert calls[0]["use_agent"] is False

    # Second question (cheap + agent enabled)
    at.sidebar.selectbox[0].select("cheap").run()
    at.sidebar.checkbox[0].check().run()
    at.text_area[0].input("Where is order ORD1001?").run()
    next(b for b in at.button if b.label == "Send").click().run()
    assert not at.exception
    assert len(calls) == 2
    assert calls[1]["strategy"] == "cheap"
    assert calls[1]["use_agent"] is True

    # Verify history & metadata rendered
    assert len(at.session_state["chat_messages"]) == 4
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Selected model"] == "gemini-3.8-flash"
    assert metric_values["Routing category"] == "Not available"
    assert metric_values["Request ID"] == "req-2"
    assert metric_values["Estimated cost"] == "$0.000000"
    assert any("order_lookup" in t.value for t in at.text)

    # Clear conversation
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.session_state["chat_messages"] == []


def test_resolve_gateway_config_skips_missing_secrets_file_and_prefers_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GATEWAY_BASE_URL", "http://127.0.0.1:9001/")
    monkeypatch.setenv("GATEWAY_API_KEY", "env-key")

    class _ExplodingSecrets:
        def __contains__(self, _key: str) -> bool:
            raise AssertionError("st.secrets should not be touched when env vars are set or secrets.toml is missing")

    base_url, api_key = chat_client.resolve_gateway_config(secrets=_ExplodingSecrets(), allow_dotenv=False)
    assert base_url == "http://127.0.0.1:9001"
    assert api_key == "env-key"

    monkeypatch.delenv("GATEWAY_BASE_URL")
    monkeypatch.delenv("GATEWAY_API_KEY")
    monkeypatch.setattr(chat_client, "_has_streamlit_secrets_file", lambda: False)
    base_url2, api_key2 = chat_client.resolve_gateway_config(
        secrets=_ExplodingSecrets(),
        allow_dotenv=True,
        dotenv_path=tmp_path / "missing.env",
    )
    assert base_url2 == chat_client.DEFAULT_GATEWAY_URL
    assert api_key2 == ""


def test_playground_preserves_question_and_shows_error_on_429_and_network_failure(monkeypatch):
    monkeypatch.setenv("GATEWAY_BASE_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("GATEWAY_API_KEY", "test-gateway-key")
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    monkeypatch.setattr(chat_client, "_has_streamlit_secrets_file", lambda: False)

    outcomes = [
        chat_client.ChatCallOutcome(
            ok=False,
            status_code=429,
            error="Gateway rate limit exceeded (HTTP 429). Too many requests per minute; wait before retrying.",
        ),
        chat_client.ChatCallOutcome(
            ok=False,
            error="Could not connect to the gateway at http://127.0.0.1:8000. Ensure FastAPI is running.",
        ),
    ]
    monkeypatch.setattr(chat_client, "send_chat_request", lambda **_kwargs: outcomes.pop(0))

    at = AppTest.from_file(str(PLAYGROUND_PATH), default_timeout=30).run()
    at.text_area[0].input("First failing question?").run()
    next(b for b in at.button if b.label == "Send").click().run()
    assert not at.exception
    assert at.session_state["chat_messages"] == [
        {"role": "user", "content": "First failing question?"},
        {
            "role": "error",
            "content": "Gateway rate limit exceeded (HTTP 429). Too many requests per minute; wait before retrying.",
        },
    ]
    assert any("Gateway rate limit exceeded" in err.value for err in at.error)

    # Second error (network failure) preserves both questions and both errors.
    at.text_area[0].input("Second failing question?").run()
    next(b for b in at.button if b.label == "Send").click().run()
    assert not at.exception
    assert len(at.session_state["chat_messages"]) == 4
    assert at.session_state["chat_messages"][2] == {"role": "user", "content": "Second failing question?"}
    assert any("Could not connect" in err.value for err in at.error)

    # Clear conversation removes questions, answers, and errors.
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.session_state["chat_messages"] == []
    assert len(at.error) == 0


def test_playground_client_logs_to_gateway_db_and_updates_dashboard_without_eval(tmp_path):
    class _FakeProvider:
        def complete(self, model: str, messages: list[dict[str, str]]) -> ProviderResult:
            return ProviderResult(
                text="Gateway response.",
                model=model,
                input_tokens=12,
                output_tokens=5,
                total_tokens=17,
                latency_ms=10.0,
            )

    db_url = f"sqlite:///{(tmp_path / 'gateway.db').as_posix()}"
    settings = Settings(
        _env_file=None,
        gateway_api_key="integration-key",
        gemini_api_key="",
        model_simple="gemini-3.5-flash-lite",
        model_medium="gemini-3.8-flash",
        model_complex="gemini-helium",
        model_judge="gemini-4-hydrogen",
        database_url=db_url,
        prices_path=str(PROJECT_ROOT / "prices.json"),
    )
    app = create_app(settings=settings, provider=_FakeProvider())
    with TestClient(app) as api_client:
        outcome = chat_client.send_chat_request(
            question="Explain caching briefly.",
            strategy="auto",
            use_agent=False,
            base_url="http://testserver",
            api_key="integration-key",
            client=api_client,
        )
        assert outcome.ok is True
        assert outcome.data is not None

    overview = dash_data.overview(db_url, include_eval=False)
    assert overview["error"] is None
    assert overview["total"] == 1
    assert overview["ok"] == 1

    evals = dash_data.evaluations(db_url, str(PROJECT_ROOT / "prices.json"))
    assert evals["error"] is None
    assert evals["runs"] == []
