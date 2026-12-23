"""Read-only, UI-independent data access and dashboard calculations."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Sequence
from urllib.parse import unquote

import httpx
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.database.repository import Repository, nearest_rank
from app.evaluation.stats import pass_rate
from app.monitoring.cost import load_prices, resolve_prices_path
from dashboard import chat_client
from eval._common import RESULTS_DIR, load_meta
from eval.report import (
    _agent_accuracy,
    _by_category,
    _collect_run,
    _effective_status,
    _summary,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQLITE_BUSY_TIMEOUT_SECONDS = 30
MAX_DASHBOARD_REQUESTS = 100_000
HISTORY_COLUMNS = (
    "request_id",
    "created_at",
    "strategy",
    "category",
    "model",
    "status",
    "latency_ms",
    "estimated_cost",
    "fallback_used",
    "retries",
)


def database_path(database_url: str) -> Path:
    """Resolve the gateway's SQLite URL without creating directories or files."""
    prefixes = ("sqlite:///", "sqlite+pysqlite:///")
    prefix = next((item for item in prefixes if database_url.startswith(item)), None)
    if prefix is None:
        raise ValueError("Dashboard supports SQLite DATABASE_URL values only")

    raw_path = unquote(database_url[len(prefix) :])
    if raw_path.startswith("file:"):
        raw_path = raw_path[5:]
        if raw_path.startswith("///"):
            raw_path = raw_path[2:]
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def create_readonly_engine(database_url: str) -> Engine:
    """Open an existing SQLite file read-only with a 30-second busy timeout."""
    path = database_path(database_url)
    if not path.is_file():
        raise FileNotFoundError("Database file does not exist")

    sqlite_uri = f"{path.as_uri()}?mode=ro"

    def connect_readonly() -> sqlite3.Connection:
        connection = sqlite3.connect(
            sqlite_uri,
            uri=True,
            timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
        )
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    return create_engine("sqlite://", creator=connect_readonly, future=True)


@contextmanager
def _repository(database_url: str) -> Iterator[Repository]:
    engine = create_readonly_engine(database_url)
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1")
        yield Repository(engine)
    finally:
        engine.dispose()


def _database_error(exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        return "Database file is missing."
    return f"Database unavailable ({type(exc).__name__})."


def _streamlit_secrets() -> Any | None:
    try:
        import streamlit as st

        return getattr(st, "secrets", None)
    except Exception:
        return None


def _remote_config() -> tuple[str, str] | None:
    return chat_client.resolve_analytics_config(
        secrets=_streamlit_secrets(),
        allow_dotenv=False,
    )


def _remote_snapshot(
    base_url: str,
    api_key: str,
    *,
    include_eval: bool,
    start_date: date | None,
    end_date: date | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with httpx.Client(timeout=chat_client.DEFAULT_ANALYTICS_TIMEOUT_SECONDS) as client:
        all_requests = chat_client.fetch_requests_history(
            base_url=base_url,
            api_key=api_key,
            include_eval=include_eval,
            max_requests=MAX_DASHBOARD_REQUESTS,
            client=client,
        )
        filtered = [
            req for req in all_requests if _in_date_range(req, start_date, end_date)
        ]
        calls: list[dict[str, Any]] = []
        for req in filtered:
            if req.get("cache_hit"):
                continue
            detail = chat_client.fetch_request_detail(
                request_id=str(req["request_id"]),
                base_url=base_url,
                api_key=api_key,
                client=client,
            )
            if detail is not None:
                calls.extend(detail.get("llm_calls") or [])
    return filtered, calls


def _in_date_range(request: dict[str, Any], start_date: date | None, end_date: date | None) -> bool:
    created = str(request.get("created_at") or request.get("started_at") or "")
    try:
        request_date = date.fromisoformat(created[:10])
    except ValueError:
        return False
    return not (
        (start_date is not None and request_date < start_date)
        or (end_date is not None and request_date > end_date)
    )


def _request_details(
    repository: Repository,
    requests: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    safe_requests: list[dict[str, Any]] = []
    for request in requests:
        safe_requests.append(
            {
                key: request.get(key)
                for key in (
                    "request_id",
                    "created_at",
                    "strategy",
                    "category",
                    "final_model",
                    "status",
                    "latency_ms",
                    "fallback_used",
                    "cache_hit",
                    "eval_run_id",
                )
            }
        )
        detail = repository.get_request(str(request["request_id"]))
        if detail is not None:
            calls.extend(detail["llm_calls"])
    return safe_requests, calls


def _filtered_requests(
    repository: Repository,
    *,
    include_eval: bool,
    start_date: date | None,
    end_date: date | None,
) -> list[dict[str, Any]]:
    requests = repository.history(
        limit=MAX_DASHBOARD_REQUESTS,
        include_eval=include_eval,
    )
    selected = [
        request
        for request in requests
        if _in_date_range(request, start_date, end_date)
    ]
    return [
        {
            key: request.get(key)
            for key in (
                "request_id",
                "created_at",
                "strategy",
                "category",
                "final_model",
                "status",
                "latency_ms",
                "fallback_used",
                "cache_hit",
                "eval_run_id",
            )
        }
        for request in selected
    ]


def _filtered_snapshot(
    repository: Repository,
    *,
    include_eval: bool,
    start_date: date | None,
    end_date: date | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    requests = _filtered_requests(
        repository,
        include_eval=include_eval,
        start_date=start_date,
        end_date=end_date,
    )
    return _request_details(repository, requests)


def _missing_price_count(calls: list[dict[str, Any]]) -> int:
    return sum(
        1
        for call in calls
        if call.get("status") == "ok"
        and (call.get("price_missing") or call.get("estimated_cost") is None)
    )


def _cost_total(calls: list[dict[str, Any]], missing_count: int) -> float | None:
    if missing_count:
        return None
    return sum(
        float(call["estimated_cost"])
        for call in calls
        if call.get("estimated_cost") is not None
    )


def _overview_from_snapshot(
    requests: list[dict[str, Any]],
    calls: list[dict[str, Any]],
) -> dict[str, Any]:
    latencies = [
        float(request["latency_ms"])
        for request in requests
        if not request.get("cache_hit") and request.get("latency_ms") is not None
    ]
    missing = _missing_price_count(calls)
    by_day: dict[str, int] = {}
    for request in requests:
        day = str(request.get("created_at") or "")[:10]
        if day:
            by_day[day] = by_day.get(day, 0) + 1
    return {
        "total": len(requests),
        "ok": sum(1 for request in requests if int(request["status"]) == 200),
        "failed": sum(1 for request in requests if int(request["status"]) != 200),
        "cache_hits": sum(1 for request in requests if request.get("cache_hit")),
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "p50_latency_ms": nearest_rank(latencies, 0.50),
        "p95_latency_ms": nearest_rank(latencies, 0.95),
        "estimated_cost": _cost_total(calls, missing),
        "calls_with_missing_price": missing,
        "requests_per_day": pd.DataFrame(
            [{"date": key, "requests": by_day[key]} for key in sorted(by_day)]
        ),
    }


def _models_from_snapshot(calls: list[dict[str, Any]]) -> pd.DataFrame:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for call in calls:
        grouped.setdefault(str(call.get("model") or "unknown"), []).append(call)

    rows = []
    for model, model_calls in sorted(grouped.items()):
        successful = [call for call in model_calls if call.get("status") == "ok"]
        missing = _missing_price_count(model_calls)
        latencies = [
            float(call["latency_ms"])
            for call in model_calls
            if call.get("latency_ms") is not None
        ]
        rows.append(
            {
                "model": model,
                "calls": len(model_calls),
                "failed_calls": len(model_calls) - len(successful),
                "input_tokens": sum(int(call.get("input_tokens") or 0) for call in successful),
                "output_tokens": sum(int(call.get("output_tokens") or 0) for call in successful),
                "estimated_cost": _cost_total(model_calls, missing),
                "calls_with_missing_price": missing,
                "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            }
        )
    return pd.DataFrame(rows, columns=[
        "model",
        "calls",
        "failed_calls",
        "input_tokens",
        "output_tokens",
        "estimated_cost",
        "calls_with_missing_price",
        "avg_latency_ms",
    ])


def _safe_history(requests: list[dict[str, Any]], calls: list[dict[str, Any]]) -> pd.DataFrame:
    calls_by_request: dict[str, list[dict[str, Any]]] = {}
    for call in calls:
        calls_by_request.setdefault(str(call["request_id"]), []).append(call)
    rows = []
    for request in requests:
        request_calls = calls_by_request.get(str(request["request_id"]), [])
        rows.append(
            {
                "request_id": request["request_id"],
                "created_at": request["created_at"],
                "strategy": request["strategy"],
                "category": request["category"],
                "model": request["final_model"],
                "status": request["status"],
                "latency_ms": request["latency_ms"],
                "estimated_cost": _cost_total(request_calls, _missing_price_count(request_calls)),
                "fallback_used": bool(request["fallback_used"]),
                "retries": sum(1 for call in request_calls if int(call.get("attempt") or 1) > 1),
            }
        )
    return pd.DataFrame(rows, columns=list(HISTORY_COLUMNS))


def overview(
    database_url: str,
    *,
    include_eval: bool = False,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    try:
        analytics = None
        try:
            with _repository(database_url) as repository:
                analytics = (
                    repository.overview(include_eval=include_eval)
                    if start_date is None and end_date is None
                    else None
                )
                if analytics is not None:
                    requests = _filtered_requests(
                        repository,
                        include_eval=include_eval,
                        start_date=start_date,
                        end_date=end_date,
                    )
                    calls = []
                else:
                    requests, calls = _filtered_snapshot(
                        repository,
                        include_eval=include_eval,
                        start_date=start_date,
                        end_date=end_date,
                    )
        except FileNotFoundError:
            remote = _remote_config()
            if remote is None:
                raise
            requests, calls = _remote_snapshot(
                remote[0],
                remote[1],
                include_eval=include_eval,
                start_date=start_date,
                end_date=end_date,
            )
        result = _overview_from_snapshot(requests, calls)
        if analytics is not None:
            successful = int(analytics["status_counts"].get("200", 0))
            missing = max(
                int(analytics["calls_with_missing_price"]),
                _missing_price_count(calls),
            )
            result.update(
                total=analytics["requests"],
                ok=successful,
                failed=analytics["requests"] - successful,
                cache_hits=analytics["cache_hits"],
                avg_latency_ms=analytics["avg_latency_ms"],
                p50_latency_ms=analytics["p50_latency_ms"],
                p95_latency_ms=analytics["p95_latency_ms"],
                calls_with_missing_price=missing,
                estimated_cost=(
                    None
                    if missing
                    else analytics["estimated_cost_known_prices_only"]
                ),
            )
        return {"error": None, **result}
    except chat_client.GatewayBackendError as exc:
        return {"error": str(exc)}
    except (OSError, sqlite3.Error, SQLAlchemyError, ValueError) as exc:
        return {"error": _database_error(exc)}


def models(
    database_url: str,
    *,
    include_eval: bool = False,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    empty_columns = [
        "model",
        "calls",
        "failed_calls",
        "input_tokens",
        "output_tokens",
        "estimated_cost",
        "calls_with_missing_price",
        "avg_latency_ms",
    ]
    try:
        try:
            with _repository(database_url) as repository:
                if start_date is None and end_date is None:
                    model_rows = repository.by_model(include_eval=include_eval)
                    model_frame = pd.DataFrame(
                        [
                            {
                                "model": row["model"],
                                "calls": row["calls"],
                                "failed_calls": row["failed_calls"],
                                "input_tokens": row["input_tokens"],
                                "output_tokens": row["output_tokens"],
                                "estimated_cost": (
                                    None
                                    if not row["total_cost_is_complete"]
                                    else row["estimated_cost_known_prices_only"]
                                ),
                                "calls_with_missing_price": row["calls_with_missing_price"],
                                "avg_latency_ms": row["avg_latency_ms"],
                            }
                            for row in model_rows
                        ],
                        columns=empty_columns,
                    )
                else:
                    _, calls = _filtered_snapshot(
                        repository,
                        include_eval=include_eval,
                        start_date=start_date,
                        end_date=end_date,
                    )
                    model_frame = _models_from_snapshot(calls)
        except FileNotFoundError:
            remote = _remote_config()
            if remote is None:
                raise
            _, calls = _remote_snapshot(
                remote[0],
                remote[1],
                include_eval=include_eval,
                start_date=start_date,
                end_date=end_date,
            )
            model_frame = _models_from_snapshot(calls)
        return {"error": None, "models": model_frame}
    except chat_client.GatewayBackendError as exc:
        return {"error": str(exc), "models": pd.DataFrame(columns=empty_columns)}
    except (OSError, sqlite3.Error, SQLAlchemyError, ValueError) as exc:
        return {"error": _database_error(exc), "models": pd.DataFrame(columns=empty_columns)}


def _reliability_from_snapshot(
    requests: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    analytics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    statuses: dict[str, int] = {}
    error_types: dict[str, int] = {}
    for request in requests:
        status = str(request["status"])
        statuses[status] = statuses.get(status, 0) + 1
    for call in calls:
        error_type = call.get("error_type")
        if error_type:
            key = str(error_type)
            error_types[key] = error_types.get(key, 0) + 1
    return {
        "error": None,
        "error_types": pd.DataFrame(
            [{"error_type": key, "count": value} for key, value in sorted(error_types.items())]
        ),
        "http_statuses": pd.DataFrame(
            [{"status": key, "count": value} for key, value in sorted(statuses.items())]
        ),
        "retries": sum(1 for call in calls if int(call.get("attempt") or 1) > 1),
        "fallback_count": (
            analytics["fallback_requests"]
            if analytics is not None
            else sum(1 for request in requests if request.get("fallback_used"))
        ),
        "final_failures": (
            analytics["requests"] - analytics["successful_requests"]
            if analytics is not None
            else sum(1 for request in requests if int(request["status"]) != 200)
        ),
        "history": _safe_history(requests, calls),
        "filter_options": {
            "strategies": sorted({str(request["strategy"]) for request in requests}),
            "categories": sorted({str(request["category"]) for request in requests if request["category"]}),
            "models": sorted({str(request["final_model"]) for request in requests if request["final_model"]}),
            "statuses": sorted({int(request["status"]) for request in requests}),
        },
    }


def reliability(
    database_url: str,
    *,
    include_eval: bool = False,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    try:
        analytics = None
        try:
            with _repository(database_url) as repository:
                analytics = (
                    repository.reliability(include_eval=include_eval)
                    if start_date is None and end_date is None
                    else None
                )
                requests, calls = _filtered_snapshot(
                    repository,
                    include_eval=include_eval,
                    start_date=start_date,
                    end_date=end_date,
                )
        except FileNotFoundError:
            remote = _remote_config()
            if remote is None:
                raise
            requests, calls = _remote_snapshot(
                remote[0],
                remote[1],
                include_eval=include_eval,
                start_date=start_date,
                end_date=end_date,
            )
        return _reliability_from_snapshot(requests, calls, analytics=analytics)
    except chat_client.GatewayBackendError as exc:
        return {
            "error": str(exc),
            "error_types": pd.DataFrame(columns=["error_type", "count"]),
            "http_statuses": pd.DataFrame(columns=["status", "count"]),
            "retries": 0,
            "fallback_count": 0,
            "final_failures": 0,
            "history": pd.DataFrame(columns=list(HISTORY_COLUMNS)),
            "filter_options": {"strategies": [], "categories": [], "models": [], "statuses": []},
        }
    except (OSError, sqlite3.Error, SQLAlchemyError, ValueError) as exc:
        return {
            "error": _database_error(exc),
            "error_types": pd.DataFrame(columns=["error_type", "count"]),
            "http_statuses": pd.DataFrame(columns=["status", "count"]),
            "retries": 0,
            "fallback_count": 0,
            "final_failures": 0,
            "history": pd.DataFrame(columns=list(HISTORY_COLUMNS)),
            "filter_options": {"strategies": [], "categories": [], "models": [], "statuses": []},
        }


def request_history(
    database_url: str,
    *,
    include_eval: bool = False,
    start_date: date | None = None,
    end_date: date | None = None,
    page: int = 0,
    page_size: int = 25,
    strategies: Sequence[str] = (),
    categories: Sequence[str] = (),
    models_filter: Sequence[str] = (),
    statuses: Sequence[int] = (),
) -> dict[str, Any]:
    result = reliability(
        database_url,
        include_eval=include_eval,
        start_date=start_date,
        end_date=end_date,
    )
    return paginate_history(
        result["history"],
        page=page,
        page_size=page_size,
        strategies=strategies,
        categories=categories,
        models_filter=models_filter,
        statuses=statuses,
        error=result["error"],
    )


def paginate_history(
    history: pd.DataFrame,
    *,
    page: int = 0,
    page_size: int = 25,
    strategies: Sequence[str] = (),
    categories: Sequence[str] = (),
    models_filter: Sequence[str] = (),
    statuses: Sequence[int] = (),
    error: str | None = None,
) -> dict[str, Any]:
    """Apply UI filters before slicing a safe request-history DataFrame."""
    if error is not None:
        return {"error": error, "total": 0, "history": history}
    for column, selected in (
        ("strategy", strategies),
        ("category", categories),
        ("model", models_filter),
        ("status", statuses),
    ):
        if selected:
            history = history[history[column].isin(selected)]
    total = len(history)
    start = max(0, page) * max(1, page_size)
    return {
        "error": None,
        "total": total,
        "history": history.iloc[start : start + max(1, page_size)].reset_index(drop=True),
    }


def request_detail(database_url: str, request_id: str) -> dict[str, Any]:
    try:
        try:
            with _repository(database_url) as repository:
                detail = repository.get_request(request_id)
        except FileNotFoundError:
            remote = _remote_config()
            if remote is None:
                raise
            detail = chat_client.fetch_request_detail(
                request_id=request_id,
                base_url=remote[0],
                api_key=remote[1],
            )
        if detail is None:
            return {"error": None, "detail": None}
        return {
            "error": None,
            "detail": {
                "request_id": detail["request_id"],
                "created_at": detail["created_at"],
                "strategy": detail["strategy"],
                "category": detail["category"],
                "final_model": detail["final_model"],
                "status": detail["status"],
                "latency_ms": detail["latency_ms"],
                "llm_calls": detail["llm_calls"],
                "tool_executions": detail["tool_executions"],
            },
        }
    except chat_client.GatewayBackendError as exc:
        return {"error": str(exc), "detail": None}
    except (OSError, sqlite3.Error, SQLAlchemyError, ValueError) as exc:
        return {"error": _database_error(exc), "detail": None}


def _router_accuracy(results: list[dict[str, Any]]) -> float | None:
    selected = [
        row
        for row in results
        if row.get("expected_category") in {"simple", "medium", "complex"}
    ]
    if not selected:
        return None
    correct = sum(
        1 for row in selected
        if row.get("expected_category") == row.get("router_category")
    )
    return pass_rate(correct, len(selected))


def _run_complete(run: dict[str, Any], results: list[dict[str, Any]]) -> bool:
    db_run = run.get("db_run")
    return bool(
        db_run
        and db_run.get("completed_at")
        and len(results) >= int(db_run.get("planned_cases") or 0)
        and not any(row.get("final_status") == "ERROR" for row in results)
    )


def _run_hashes(run: dict[str, Any], meta: dict[str, Any] | None) -> dict[str, str | None]:
    db_run = run.get("db_run") or {}
    metadata = meta or {}
    return {
        "dataset_sha256": db_run.get("dataset_sha256"),
        "classifier_sha256": metadata.get("classifier_sha256"),
        "prices_sha256": metadata.get("prices_sha256"),
        "scoring_sha256": metadata.get("scoring_sha256"),
    }


def _hash_mismatches(runs: list[dict[str, Any]]) -> list[str]:
    fields = ("dataset_sha256", "classifier_sha256", "prices_sha256", "scoring_sha256")
    return [
        field
        for field in fields
        if len(
            {
                run["hashes"][field]
                for run in runs
                if run["hashes"].get(field)
            }
        ) > 1
    ]


def _eval_run_from_remote(payload: dict[str, Any]) -> dict[str, Any]:
    failed_cases = payload.get("failed_cases") or []
    if not isinstance(failed_cases, list):
        failed_cases = []
    return {
        "run_id": str(payload.get("run_id")),
        "strategy": str(payload.get("strategy") or "unknown"),
        "complete": bool(payload.get("complete")),
        "counts": payload.get("counts") or {"counts": {}, "rate": None, "interval": None},
        "by_category": payload.get("by_category") or {},
        "agent_accuracy": payload.get("agent_accuracy") or {"tool": None, "tool_n": 0, "args": None, "args_n": 0},
        "router_accuracy": payload.get("router_accuracy"),
        "router_n": int(payload.get("router_n") or 0),
        "failed_cases": pd.DataFrame([row for row in failed_cases if isinstance(row, dict)]),
        "unlinked_requests": int(payload.get("unlinked_requests") or 0),
        "unlinked_cost": str(payload.get("unlinked_cost") or "N/A"),
        "hashes": payload.get("hashes") or {},
    }


def _evaluations_remote(
    *,
    selected_run_ids: Sequence[str] | None,
    start_date: date | None,
    end_date: date | None,
) -> dict[str, Any]:
    remote = _remote_config()
    if remote is None:
        raise FileNotFoundError("Database file does not exist")
    base_url, api_key = remote
    with httpx.Client(timeout=chat_client.DEFAULT_ANALYTICS_TIMEOUT_SECONDS) as client:
        all_runs = chat_client.fetch_eval_runs(base_url=base_url, api_key=api_key, client=client)
        run_ids = set(selected_run_ids or ())
        selected = [
            run
            for run in all_runs
            if (selected_run_ids is None or str(run.get("run_id")) in run_ids)
            and _in_date_range(run, start_date, end_date)
        ]
        run_data = []
        for run in selected:
            detail = chat_client.fetch_eval_run_detail(
                run_id=str(run["run_id"]),
                base_url=base_url,
                api_key=api_key,
                client=client,
            )
            if detail is not None:
                run_data.append(_eval_run_from_remote(detail))
    return {
        "error": None,
        "available_runs": all_runs,
        "runs": run_data,
        "hash_mismatches": _hash_mismatches(run_data),
    }


def evaluations(
    database_url: str,
    prices_path: str,
    *,
    selected_run_ids: Sequence[str] | None = None,
    results_dir: str | Path = RESULTS_DIR,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    try:
        prices = load_prices(prices_path)
        try:
            with _repository(database_url) as repository:
                all_runs = repository.list_eval_runs()
                run_ids = set(selected_run_ids or ())
                selected = [
                    run for run in all_runs
                    if (selected_run_ids is None or run["run_id"] in run_ids)
                    and _in_date_range(run, start_date, end_date)
                ]
                run_data = []
                for db_run in selected:
                    run_id = str(db_run["run_id"])
                    meta = load_meta(run_id, results_dir)
                    collected = _collect_run(
                        run_id=run_id,
                        repository=repository,
                        meta=meta,
                        prices=prices,
                    )
                    results = collected["results"]
                    failed_cases = [
                        {
                            "case_id": row["test_case_id"],
                            "status": _effective_status(row),
                            "reason": row.get("reason"),
                            "answer_excerpt": row.get("answer_excerpt"),
                        }
                        for row in results
                        if _effective_status(row) in {"FAIL", "NEEDS_REVIEW"}
                    ]
                    run_data.append(
                        {
                            "run_id": run_id,
                            "strategy": collected["strategy"],
                            "complete": _run_complete(collected, results),
                            "counts": _summary(results),
                            "by_category": _by_category(results),
                            "agent_accuracy": _agent_accuracy(results),
                            "router_accuracy": _router_accuracy(results),
                            "router_n": sum(
                                1 for row in results
                                if row.get("expected_category") in {"simple", "medium", "complex"}
                            ),
                            "failed_cases": pd.DataFrame(failed_cases),
                            "unlinked_requests": len(collected["unlinked_requests"]),
                            "unlinked_cost": collected["unlinked_cost"].text,
                            "hashes": _run_hashes(collected, meta),
                        }
                    )
            return {
                "error": None,
                "available_runs": all_runs,
                "runs": run_data,
                "hash_mismatches": _hash_mismatches(run_data),
            }
        except FileNotFoundError:
            return _evaluations_remote(
                selected_run_ids=selected_run_ids,
                start_date=start_date,
                end_date=end_date,
            )
    except chat_client.GatewayBackendError as exc:
        return {"error": str(exc), "available_runs": [], "runs": [], "hash_mismatches": []}
    except (OSError, sqlite3.Error, SQLAlchemyError, ValueError) as exc:
        return {"error": _database_error(exc), "available_runs": [], "runs": [], "hash_mismatches": []}


def price_caption(prices_path: str) -> str:
    caption = "Costs are estimates from per-token prices in prices.json, not provider billing."
    try:
        raw = json.loads(resolve_prices_path(prices_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    if isinstance(raw, dict) and raw.get("notional") is True:
        caption += " (prices are notional list prices for comparison)"
    prices = load_prices(prices_path)
    configured = list(prices.values())
    if configured and all(
        item["input_per_1m"] == 0 and item["output_per_1m"] == 0
        for item in configured
    ):
        caption += " (Free Tier: costs are 0)"
    return caption


def runtime_config() -> tuple[str, str]:
    """Read only the two dashboard data-path environment variables."""
    return (
        os.getenv("DATABASE_URL", "sqlite:///data/smartllm.db"),
        os.getenv("PRICES_PATH", "prices.json"),
    )
