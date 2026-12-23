"""Offline tests for dashboard data calculations and read-only access."""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError

from app.database.connection import create_db_engine
from app.database.repository import Repository
from app.evaluation.stats import wilson_interval
from dashboard import chat_client, data


PRICES = {
    "model-a": {"input_per_1m": 1.0, "output_per_1m": 2.0},
    "model-b": {"input_per_1m": 1.0, "output_per_1m": 2.0},
}


def _request(
    repository: Repository,
    request_id: str,
    created_at: str,
    *,
    status: int = 200,
    latency_ms: float = 10.0,
    model: str = "model-a",
    cache_hit: bool = False,
    fallback_used: bool = False,
    attempts: list[dict] | None = None,
    eval_run_id: str | None = None,
) -> None:
    calls = []
    for attempt in attempts or []:
        calls.append(
            {
                "request_id": request_id,
                "created_at": created_at,
                "purpose": "answer",
                "model": attempt.get("model", model),
                "attempt": attempt.get("attempt", 1),
                "status": attempt.get("status", "ok"),
                "error_type": attempt.get("error_type"),
                "latency_ms": attempt.get("latency_ms", 5.0),
                "input_tokens": attempt.get("input_tokens"),
                "output_tokens": attempt.get("output_tokens"),
                "estimated_cost": attempt.get("estimated_cost"),
                "price_missing": attempt.get("price_missing", False),
                "eval_run_id": eval_run_id,
            }
        )
    repository.record_request(
        request={
            "request_id": request_id,
            "created_at": created_at,
            "strategy": "auto",
            "question": "PRIVATE_QUESTION_MUST_NOT_LEAK",
            "response": "PRIVATE_RESPONSE_MUST_NOT_LEAK",
            "category": "simple",
            "route_reason": "test fixture",
            "final_model": model,
            "status": status,
            "latency_ms": latency_ms,
            "fallback_used": fallback_used,
            "cache_hit": cache_hit,
            "eval_run_id": eval_run_id,
        },
        llm_calls=calls,
        tool_executions=[],
    )


@pytest.fixture
def dashboard_db(tmp_path: Path):
    database = tmp_path / "dashboard db with spaces" / "gateway.sqlite3"
    database.parent.mkdir()
    url = f"sqlite:///{database}"
    engine = create_db_engine(url)
    repository = Repository(engine)
    repository.create_tables()
    prices_path = tmp_path / "prices.json"
    prices_path.write_text(json.dumps(PRICES), encoding="utf-8")
    yield database, url, repository, prices_path
    engine.dispose()


def _seed_requests(repository: Repository) -> None:
    _request(
        repository,
        "req-1",
        "2026-12-20T10:00:00.000+00:00",
        latency_ms=10.0,
        attempts=[
            {
                "status": "ok",
                "input_tokens": 100_000,
                "output_tokens": 50_000,
                "estimated_cost": 1.25,
                "latency_ms": 10.0,
            }
        ],
    )
    _request(
        repository,
        "req-2",
        "2026-12-21T10:00:00.000+00:00",
        status=503,
        latency_ms=20.0,
        attempts=[
            {"status": "error", "error_type": "ServerError", "attempt": 1, "latency_ms": 4.0},
            {"status": "error", "error_type": "ServerError", "attempt": 2, "latency_ms": 6.0},
        ],
    )
    _request(
        repository,
        "req-3",
        "2026-12-22T10:00:00.000+00:00",
        latency_ms=30.0,
        model="model-b",
        attempts=[
            {
                "status": "ok",
                "input_tokens": 200_000,
                "output_tokens": 100_000,
                "estimated_cost": None,
                "price_missing": True,
            }
        ],
    )
    _request(
        repository,
        "req-4",
        "2026-12-22T11:00:00.000+00:00",
        latency_ms=900.0,
        cache_hit=True,
    )
    _request(
        repository,
        "req-eval",
        "2026-12-22T12:00:00.000+00:00",
        eval_run_id="run-a",
        attempts=[
            {
                "status": "ok",
                "input_tokens": 10_000,
                "output_tokens": 5_000,
                "estimated_cost": 0.02,
            }
        ],
    )


def test_read_only_database_uri_handles_windows_path_with_spaces(dashboard_db):
    path, url, _, _ = dashboard_db
    assert data.database_path(url) == path.resolve()
    readonly = data.create_readonly_engine(url)
    try:
        with readonly.connect() as connection:
            with pytest.raises(OperationalError):
                connection.exec_driver_sql("CREATE TABLE must_not_exist (id INTEGER)")
            assert "must_not_exist" not in inspect(connection).get_table_names()
    finally:
        readonly.dispose()


def test_overview_hand_computed_values_and_no_partial_cost(dashboard_db):
    path, url, repository, _ = dashboard_db
    _seed_requests(repository)

    result = data.overview(url)

    assert result["error"] is None
    assert result["total"] == 4
    assert result["ok"] == 3
    assert result["failed"] == 1
    assert result["cache_hits"] == 1
    assert result["avg_latency_ms"] == pytest.approx(20.0)
    assert result["p50_latency_ms"] == 20.0
    assert result["p95_latency_ms"] == 30.0
    assert result["calls_with_missing_price"] == 1
    assert result["estimated_cost"] is None
    assert result["requests_per_day"].to_dict("records") == [
        {"date": "2026-12-20", "requests": 1},
        {"date": "2026-12-21", "requests": 1},
        {"date": "2026-12-22", "requests": 2},
    ]


def test_model_summary_counts_calls_failures_tokens_and_missing_prices(dashboard_db):
    _, url, repository, _ = dashboard_db
    _seed_requests(repository)

    result = data.models(url)
    models = result["models"].set_index("model")

    assert result["error"] is None
    assert models.loc["model-a", "calls"] == 3
    assert models.loc["model-a", "failed_calls"] == 2
    assert models.loc["model-a", "input_tokens"] == 100_000
    assert models.loc["model-a", "output_tokens"] == 50_000
    assert models.loc["model-a", "estimated_cost"] == pytest.approx(1.25)
    assert models.loc["model-b", "calls"] == 1
    assert pd.isna(models.loc["model-b", "estimated_cost"])
    assert models.loc["model-b", "calls_with_missing_price"] == 1


def test_include_eval_and_date_range_filters(dashboard_db):
    _, url, repository, _ = dashboard_db
    _seed_requests(repository)

    hidden = data.overview(url)
    included = data.overview(url, include_eval=True)
    selected_day = data.overview(
        url,
        include_eval=True,
        start_date=date(2026, 12, 21),
        end_date=date(2026, 12, 21),
    )

    assert hidden["total"] == 4
    assert included["total"] == 5
    assert selected_day["total"] == 1
    assert selected_day["failed"] == 1
    assert selected_day["p50_latency_ms"] == 20.0


def test_reliability_reports_errors_retries_fallbacks_and_safe_history(dashboard_db):
    _, url, repository, _ = dashboard_db
    _seed_requests(repository)
    repository.record_request(
        request={
            "request_id": "req-fallback",
            "created_at": "2026-12-22T13:00:00.000+00:00",
            "strategy": "auto",
            "question": "PRIVATE_QUESTION_MUST_NOT_LEAK",
            "response": "PRIVATE_RESPONSE_MUST_NOT_LEAK",
            "category": "medium",
            "route_reason": "test fixture",
            "final_model": "model-a",
            "status": 200,
            "latency_ms": 12.0,
            "fallback_used": True,
            "cache_hit": False,
            "eval_run_id": None,
        },
        llm_calls=[
            {
                "request_id": "req-fallback",
                "created_at": "2026-12-22T13:00:00.000+00:00",
                "purpose": "answer",
                "model": "model-a",
                "attempt": 2,
                "status": "ok",
                "error_type": None,
                "latency_ms": 12.0,
                "input_tokens": 10,
                "output_tokens": 10,
                "estimated_cost": 0.001,
                "price_missing": False,
                "eval_run_id": None,
            }
        ],
        tool_executions=[],
    )

    result = data.reliability(url)

    assert result["error"] is None
    assert result["retries"] == 2
    assert result["fallback_count"] == 1
    assert result["final_failures"] == 1
    assert result["error_types"].to_dict("records") == [{"error_type": "ServerError", "count": 2}]
    assert "PRIVATE_QUESTION_MUST_NOT_LEAK" not in result["history"].to_string()
    assert "PRIVATE_RESPONSE_MUST_NOT_LEAK" not in result["history"].to_string()


def test_history_filters_and_paginates_without_request_text(dashboard_db):
    _, url, repository, _ = dashboard_db
    _seed_requests(repository)

    first_page = data.request_history(url, page=0, page_size=2)
    second_page = data.request_history(url, page=1, page_size=2)
    selected = data.request_history(
        url,
        page_size=10,
        models_filter=["model-b"],
        statuses=[200],
    )

    assert first_page["total"] == 4
    assert first_page["history"]["request_id"].tolist() == ["req-4", "req-3"]
    assert second_page["history"]["request_id"].tolist() == ["req-2", "req-1"]
    assert selected["history"]["request_id"].tolist() == ["req-3"]
    assert list(first_page["history"].columns) == list(data.HISTORY_COLUMNS)
    assert "question" not in first_page["history"].columns
    assert "response" not in first_page["history"].columns


def test_request_detail_only_returns_call_and_tool_metadata(dashboard_db):
    _, url, repository, _ = dashboard_db
    _seed_requests(repository)

    result = data.request_detail(url, "req-1")

    assert result["error"] is None
    assert result["detail"]["request_id"] == "req-1"
    assert "question" not in result["detail"]
    assert "response" not in result["detail"]
    assert result["detail"]["llm_calls"][0]["model"] == "model-a"
    assert result["detail"]["tool_executions"] == []


def test_missing_empty_and_locked_databases_return_clear_states(tmp_path, monkeypatch):
    missing = data.overview(f"sqlite:///{tmp_path / 'missing.sqlite3'}")
    assert missing["error"] == "Database file is missing."

    empty_path = tmp_path / "empty.sqlite3"
    engine = create_db_engine(f"sqlite:///{empty_path}")
    Repository(engine).create_tables()
    engine.dispose()
    empty = data.overview(f"sqlite:///{empty_path}")
    assert empty["error"] is None
    assert empty["total"] == 0
    assert empty["p50_latency_ms"] is None

    def locked_engine(_database_url):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(data, "create_readonly_engine", locked_engine)
    locked = data.overview(f"sqlite:///{empty_path}")
    assert locked["error"] == "Database unavailable (OperationalError)."


def test_price_caption_reports_notional_and_zero_tier(tmp_path):
    prices_path = tmp_path / "prices.json"
    prices_path.write_text(
        json.dumps(
            {
                "notional": True,
                "free-model": {"input_per_1m": 0.0, "output_per_1m": 0.0},
            }
        ),
        encoding="utf-8",
    )

    caption = data.price_caption(str(prices_path))

    assert caption == (
        "Costs are estimates from per-token prices in prices.json, not provider billing. "
        "(prices are notional list prices for comparison) (Free Tier: costs are 0)"
    )


def test_eval_summary_wilson_error_exclusion_and_unlinked_attempts(dashboard_db, tmp_path):
    _, url, repository, prices_path = dashboard_db
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    repository.create_run(
        run_id="run-a",
        strategy="auto",
        dataset_name="test.json",
        dataset_sha256="a" * 64,
        planned_cases=4,
        started_at="2026-12-20T00:00:00.000+00:00",
    )
    repository.complete_run("run-a", completed_at="2026-12-22T00:00:00.000+00:00")
    statuses = [
        ("E1", "agent", "complex", "complex", "PASS", True, True),
        ("E2", "simple", "simple", "simple", "FAIL", None, None),
        ("E3", "medium", "medium", "complex", "NEEDS_REVIEW", None, None),
        ("E4", "complex", "complex", "complex", "ERROR", None, None),
    ]
    for index, (case_id, category, expected, router, status, tool_ok, args_ok) in enumerate(statuses):
        request_id = "eval-linked" if index == 0 else None
        repository.save_result(
            run_id="run-a",
            test_case_id=case_id,
            strategy="auto",
            category=category,
            expected_category=expected,
            router_category=router,
            rule_passed=status == "PASS",
            required_fact_score=1.0 if status == "PASS" else 0.0,
            final_status=status,
            request_id=request_id,
            tool_correct=tool_ok,
            args_correct=args_ok,
            reason="synthetic test reason",
            answer_excerpt="synthetic test excerpt",
        )
    _request(
        repository,
        "eval-linked",
        "2026-12-20T10:00:00.000+00:00",
        eval_run_id="run-a",
        attempts=[
            {
                "status": "ok",
                "input_tokens": 100_000,
                "output_tokens": 50_000,
                "estimated_cost": 0.2,
            }
        ],
    )
    _request(
        repository,
        "eval-unlinked",
        "2026-12-21T10:00:00.000+00:00",
        eval_run_id="run-a",
        attempts=[
            {
                "status": "ok",
                "input_tokens": 100_000,
                "output_tokens": 50_000,
                "estimated_cost": 0.2,
            }
        ],
    )

    result = data.evaluations(url, str(prices_path), results_dir=results_dir)
    run = result["runs"][0]
    denominator = 3

    assert result["error"] is None
    assert run["counts"]["counts"] == {"PASS": 1, "FAIL": 1, "NEEDS_REVIEW": 1, "ERROR": 1}
    assert run["counts"]["denominator"] == denominator
    assert run["counts"]["rate"] == pytest.approx(1 / denominator)
    assert run["counts"]["interval"] == pytest.approx(wilson_interval(1, denominator))
    assert run["complete"] is False
    assert run["agent_accuracy"]["tool"] == 1.0
    assert run["agent_accuracy"]["args"] == 1.0
    assert run["router_accuracy"] == pytest.approx(3 / 4)
    assert len(run["failed_cases"]) == 2
    assert run["unlinked_requests"] == 1
    assert run["unlinked_cost"] == "0.200000"


def test_eval_hash_mismatch_is_reported(dashboard_db, tmp_path):
    _, url, repository, prices_path = dashboard_db
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    for run_id, digest in (("run-a", "a" * 64), ("run-b", "b" * 64)):
        repository.create_run(
            run_id=run_id,
            strategy="auto",
            dataset_name="test.json",
            dataset_sha256=digest,
            planned_cases=0,
            started_at="2026-12-20T00:00:00.000+00:00",
        )
        (results_dir / f"{run_id}.meta.json").write_text(
            json.dumps(
                {
                    "classifier_sha256": "c" * 64,
                    "prices_sha256": "d" * 64,
                    "scoring_sha256": "e" * 64,
                }
            ),
            encoding="utf-8",
        )
    result = data.evaluations(
        url,
        str(prices_path),
        selected_run_ids=["run-a", "run-b"],
        results_dir=results_dir,
    )
    assert result["hash_mismatches"] == ["dataset_sha256"]


def test_empty_eval_run_selection_is_empty(dashboard_db, tmp_path):
    _, url, repository, prices_path = dashboard_db
    repository.create_run(
        run_id="run-a",
        strategy="auto",
        dataset_name="test.json",
        dataset_sha256="a" * 64,
        planned_cases=0,
        started_at="2026-12-20T00:00:00.000+00:00",
    )

    result = data.evaluations(
        url,
        str(prices_path),
        selected_run_ids=[],
        results_dir=tmp_path,
    )

    assert result["available_runs"][0]["run_id"] == "run-a"
    assert result["runs"] == []


def test_empty_evaluation_history_remote(tmp_path, monkeypatch):
    missing_url = f"sqlite:///{tmp_path / 'missing.sqlite3'}"
    monkeypatch.setenv("GATEWAY_BASE_URL", "https://gateway.example.com")
    monkeypatch.setenv("GATEWAY_API_KEY", "secret-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-api-key") == "secret-key"
        if request.url.path == "/eval/runs":
            return httpx.Response(200, json={"items": []})
        return httpx.Response(404)

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: real_client(transport=httpx.MockTransport(handler)),
    )

    result = data.evaluations(missing_url, str(tmp_path / "prices.json"))
    assert result["error"] is None
    assert result["available_runs"] == []
    assert result["runs"] == []


def test_evaluation_date_range_filters_runs(dashboard_db, tmp_path):
    _, url, repository, prices_path = dashboard_db
    for run_id, started_at in (
        ("run-old", "2026-12-20T00:00:00.000+00:00"),
        ("run-new", "2026-12-22T00:00:00.000+00:00"),
    ):
        repository.create_run(
            run_id=run_id,
            strategy="auto",
            dataset_name="test.json",
            dataset_sha256="a" * 64,
            planned_cases=0,
            started_at=started_at,
        )

    result = data.evaluations(
        url,
        str(prices_path),
        results_dir=tmp_path,
        start_date=date(2026, 12, 21),
        end_date=date(2026, 12, 22),
    )

    assert [run["run_id"] for run in result["runs"]] == ["run-new"]


def test_remote_analytics_pagination_filtering_and_metrics(tmp_path, monkeypatch):
    missing_db = tmp_path / "missing.sqlite3"
    missing_url = f"sqlite:///{missing_db}"
    secret_key = "super-secret-gateway-key"

    monkeypatch.setenv("GATEWAY_BASE_URL", "https://gateway.example.com/")
    monkeypatch.setenv("GATEWAY_API_KEY", secret_key)
    monkeypatch.setattr(chat_client, "ANALYTICS_PAGE_LIMIT", 2)

    all_items = [
        {
            "request_id": "req-1",
            "created_at": "2026-12-20T10:00:00.000+00:00",
            "strategy": "auto",
            "question": "PRIVATE_QUESTION_MUST_NOT_LEAK",
            "response": "PRIVATE_RESPONSE_MUST_NOT_LEAK",
            "category": "simple",
            "final_model": "model-a",
            "status": 200,
            "latency_ms": 10.0,
            "fallback_used": False,
            "cache_hit": False,
            "eval_run_id": None,
        },
        {
            "request_id": "req-2",
            "created_at": "2026-12-21T10:00:00.000+00:00",
            "strategy": "auto",
            "question": "PRIVATE_QUESTION_MUST_NOT_LEAK",
            "response": "PRIVATE_RESPONSE_MUST_NOT_LEAK",
            "category": "complex",
            "final_model": "model-b",
            "status": 503,
            "latency_ms": 20.0,
            "fallback_used": True,
            "cache_hit": False,
            "eval_run_id": None,
        },
        {
            "request_id": "req-3",
            "created_at": "2026-12-21T12:00:00.000+00:00",
            "strategy": "auto",
            "category": "simple",
            "final_model": "model-a",
            "status": 200,
            "latency_ms": 1.0,
            "fallback_used": False,
            "cache_hit": True,
            "eval_run_id": None,
        },
    ]
    details = {
        "req-1": {
            **all_items[0],
            "llm_calls": [
                {
                    "request_id": "req-1",
                    "model": "model-a",
                    "attempt": 1,
                    "status": "ok",
                    "error_type": None,
                    "latency_ms": 10.0,
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "estimated_cost": 0.25,
                    "price_missing": False,
                }
            ],
            "tool_executions": [],
        },
        "req-2": {
            **all_items[1],
            "llm_calls": [
                {
                    "request_id": "req-2",
                    "model": "model-a",
                    "attempt": 1,
                    "status": "error",
                    "error_type": "ServerError",
                    "latency_ms": 5.0,
                },
                {
                    "request_id": "req-2",
                    "model": "model-b",
                    "attempt": 2,
                    "status": "error",
                    "error_type": "ServerError",
                    "latency_ms": 7.0,
                },
            ],
            "tool_executions": [{"tool_name": "calculator", "status": "ok"}],
        },
    }
    seen_paths: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-api-key") == secret_key
        seen_paths.append((request.url.path, request.url.query.decode("utf-8") if request.url.query else None))
        if request.url.path == "/requests":
            limit = int(request.url.params["limit"])
            offset = int(request.url.params["offset"])
            return httpx.Response(200, json={"items": all_items[offset : offset + limit]})
        if request.url.path.startswith("/requests/"):
            rid = request.url.path.rsplit("/", 1)[-1]
            if rid in details:
                return httpx.Response(200, json=details[rid])
            return httpx.Response(404, json={"detail": "Request not found"})
        return httpx.Response(404)

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: real_client(transport=httpx.MockTransport(handler)),
    )

    ov = data.overview(missing_url)
    assert ov["error"] is None
    assert ov["total"] == 3
    assert ov["ok"] == 2
    assert ov["failed"] == 1
    assert ov["cache_hits"] == 1
    assert ov["avg_latency_ms"] == pytest.approx(15.0)
    assert ov["p50_latency_ms"] == pytest.approx(10.0)
    assert ov["p95_latency_ms"] == pytest.approx(20.0)
    assert ov["estimated_cost"] == pytest.approx(0.25)
    # Cache hit req-3 must not trigger a /requests/req-3 detail fetch.
    assert not any(path == "/requests/req-3" for path, _ in seen_paths)

    seen_paths.clear()
    mod = data.models(
        missing_url,
        start_date=date(2026, 12, 21),
        end_date=date(2026, 12, 21),
    )
    assert mod["error"] is None
    # Date filter excludes req-1, cache_hit excludes req-3 -> only req-2 detail fetched.
    assert [path for path, _ in seen_paths if path.startswith("/requests/")] == ["/requests/req-2"]
    assert mod["models"]["model"].tolist() == ["model-a", "model-b"]

    rel = data.reliability(missing_url)
    assert rel["error"] is None
    assert rel["retries"] == 1
    assert rel["fallback_count"] == 1
    assert rel["final_failures"] == 1
    assert rel["error_types"].to_dict("records") == [{"error_type": "ServerError", "count": 2}]
    history_text = rel["history"].to_string()
    assert "PRIVATE_QUESTION_MUST_NOT_LEAK" not in history_text
    assert "PRIVATE_RESPONSE_MUST_NOT_LEAK" not in history_text

    det = data.request_detail(missing_url, "req-2")
    assert det["error"] is None
    assert det["detail"] is not None
    assert "question" not in det["detail"]
    assert "response" not in det["detail"]
    assert det["detail"]["tool_executions"] == [{"tool_name": "calculator", "status": "ok"}]

    missing_det = data.request_detail(missing_url, "req-404")
    assert missing_det == {"error": None, "detail": None}
    assert not missing_db.exists()


@pytest.mark.parametrize(
    ("handler_factory", "expected_snippet"),
    [
        (
            lambda: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")),
            "timed out",
        ),
        (
            lambda: (_ for _ in ()).throw(httpx.ConnectError("refused")),
            "Could not connect",
        ),
        (
            lambda: httpx.Response(401, json={"detail": "Invalid or missing API key"}),
            "401",
        ),
        (
            lambda: httpx.Response(503, json={"detail": "Unavailable"}),
            "503",
        ),
    ],
)
def test_remote_analytics_handles_errors_without_exposing_api_key(
    tmp_path,
    monkeypatch,
    handler_factory,
    expected_snippet,
):
    missing_url = f"sqlite:///{tmp_path / 'missing.sqlite3'}"
    secret_key = "super-secret-gateway-key-must-never-leak"
    monkeypatch.setenv("GATEWAY_BASE_URL", "https://gateway.example.com")
    monkeypatch.setenv("GATEWAY_API_KEY", secret_key)

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: real_client(
            transport=httpx.MockTransport(lambda _req: handler_factory())
        ),
    )

    for result in (
        data.overview(missing_url),
        data.models(missing_url),
        data.reliability(missing_url),
        data.request_detail(missing_url, "req-1"),
        data.evaluations(missing_url, str(tmp_path / "prices.json")),
    ):
        assert result["error"] is not None
        assert expected_snippet in result["error"]
        assert secret_key not in result["error"]


def test_remote_analytics_reads_streamlit_secrets_without_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    monkeypatch.setattr(chat_client, "_has_streamlit_secrets_file", lambda: True)
    monkeypatch.setattr(
        data,
        "_streamlit_secrets",
        lambda: {"GATEWAY_BASE_URL": "https://render.example.com/", "GATEWAY_API_KEY": "st-secret"},
    )

    assert data._remote_config() == ("https://render.example.com", "st-secret")

    monkeypatch.setattr(data, "_streamlit_secrets", lambda: {})
    assert data._remote_config() is None
