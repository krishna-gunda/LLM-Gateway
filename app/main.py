"""FastAPI app for SmartLLM Gateway (Phase 6: persistence + analytics).

This file creates the web app and defines the endpoints.
Important design choice: we use a factory function (create_app) so importing
this module does not create the app or read .env at import time.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import config
from app.agent.agent import run_agent
from app.config import Settings
from app.core.cache import ResponseCache
from app.core.fallback import AllAttemptsFailed, run as run_with_fallback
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
from app.core.router import route
from app.database.connection import create_db_engine, create_tables
from app.database.repository import Repository
from app.monitoring.cost import estimate_call_cost, load_prices, response_cost
from app.monitoring.counters import persistence_write_failures
from app.rate_limit import RateLimiter
from app.schemas import ChatRequest, ChatResponse, ToolCallInfo
from eval._common import RESULTS_DIR, load_meta
from eval.report import _agent_accuracy, _by_category, _collect_run, _effective_status, _summary

logger = logging.getLogger("app.main")

EVAL_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TEXT_STORE_LIMIT = 2000
TRUNCATION_MARKER = "…[truncated]"
MAX_REQUEST_BODY_BYTES = 32_768


async def _read_bounded_json(request: Request, max_bytes: int = MAX_REQUEST_BODY_BYTES) -> Any:
    """Read and parse a JSON body up to max_bytes, returning 413 if oversized."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(status_code=413, detail="Request body too large")
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="Request body too large")
        chunks.append(chunk)

    try:
        return json.loads(b"".join(chunks).decode("utf-8"))
    except Exception as exc:  # malformed JSON or invalid UTF-8
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc


def _require_api_key(settings: Settings) -> str:
    """Return the configured gateway API key or fail with a clear message."""
    api_key = settings.gateway_api_key.strip()
    if not api_key:
        raise RuntimeError(
            "GATEWAY_API_KEY is missing or blank. "
            "Copy .env.example to .env and set GATEWAY_API_KEY to a long random string."
        )
    return api_key


def _unauthorized() -> HTTPException:
    return HTTPException(status_code=401, detail="Invalid or missing API key")


def _provider_not_configured() -> HTTPException:
    return HTTPException(status_code=503, detail="Provider not configured")


def _validate_eval_run_id(value: str | None) -> str | None:
    if value is None:
        return None
    if not EVAL_RUN_ID_PATTERN.fullmatch(value):
        raise HTTPException(status_code=422, detail="Invalid X-Eval-Run-Id header")
    return value


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _cap_text(value: str | None, limit: int = TEXT_STORE_LIMIT) -> str | None:
    if value is None:
        return None
    if len(value) <= limit:
        return value
    if limit <= len(TRUNCATION_MARKER):
        return TRUNCATION_MARKER[:limit]
    return value[: limit - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER


def _eval_router_accuracy(results: list[dict[str, Any]]) -> float | None:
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
    return (correct / len(selected)) if selected else None


def _eval_run_complete(run: dict[str, Any], results: list[dict[str, Any]]) -> bool:
    db_run = run.get("db_run")
    return bool(
        db_run
        and db_run.get("completed_at")
        and len(results) >= int(db_run.get("planned_cases") or 0)
        and not any(row.get("final_status") == "ERROR" for row in results)
    )


def _eval_run_hashes(run: dict[str, Any], meta: dict[str, Any] | None) -> dict[str, str | None]:
    db_run = run.get("db_run") or {}
    metadata = meta or {}
    return {
        "dataset_sha256": db_run.get("dataset_sha256"),
        "classifier_sha256": metadata.get("classifier_sha256"),
        "prices_sha256": metadata.get("prices_sha256"),
        "scoring_sha256": metadata.get("scoring_sha256"),
    }


def _attempts_from(exc: Exception) -> list[Any]:
    if isinstance(exc, AllAttemptsFailed):
        return list(exc.attempts)
    return list(getattr(exc, "attempts", []) or [])


def _map_provider_error_to_http(exc: ProviderError | None) -> HTTPException:
    """Convert a safe provider error to a safe HTTP error.

    Never include the provider key, the question, or raw upstream messages.
    """
    if exc is None:
        return HTTPException(status_code=502, detail="Provider request failed")
    if isinstance(exc, (AuthenticationError, BadRequestError, ModelNotFoundError, UnknownProviderError, ConnectionError, ServerError)):
        # 503 for unavailable/transport-ish failures, 502 for bad provider response/config.
        if isinstance(exc, (AuthenticationError, BadRequestError, ModelNotFoundError, UnknownProviderError)):
            return HTTPException(status_code=502, detail="Provider request failed")
        return HTTPException(status_code=503, detail="Provider unavailable")
    if isinstance(exc, EmptyResponseError):
        return HTTPException(status_code=502, detail="Provider returned an empty response")
    if isinstance(exc, TimeoutError):
        return HTTPException(status_code=504, detail="Provider request timed out")
    if isinstance(exc, RateLimitError):
        return HTTPException(status_code=429, detail="Provider rate limit exceeded")
    return HTTPException(status_code=502, detail="Provider request failed")


def _warn_about_model_config(settings: Settings) -> None:
    """Log startup warnings for model config issues (do not crash)."""
    models = {
        "MODEL_SIMPLE": settings.model_simple.strip(),
        "MODEL_MEDIUM": settings.model_medium.strip(),
        "MODEL_COMPLEX": settings.model_complex.strip(),
    }

    empty = [name for name, value in models.items() if not value]
    if empty:
        logger.warning("Model config is empty for: %s", ", ".join(empty))

    configured_values = [value for value in models.values() if value]
    if len(configured_values) >= 2 and len(set(configured_values)) < len(configured_values):
        logger.warning(
            "Two or more of MODEL_SIMPLE, MODEL_MEDIUM, MODEL_COMPLEX have the same value; routing will have no effect"
        )


def create_app(
    settings: Settings | None = None,
    rate_limiter: RateLimiter | None = None,
    provider: Any | None = None,
    repository: Any | None = None,
    cache: Any | None = None,
) -> FastAPI:
    """Create and configure the FastAPI app.

    Passing settings/provider/repository is handy for tests. When settings is
    None, we load from environment variables / .env using the Settings class.
    """
    settings = settings or Settings()
    # A caller-supplied Settings object cannot bypass Free Tier enforcement.
    config.enforce_free_tier_models(settings)
    expected_key = _require_api_key(settings)
    limiter = rate_limiter or RateLimiter(limit=settings.rate_limit_per_minute)

    gemini_key = settings.gemini_api_key.strip()
    provider_instance = provider
    if provider_instance is None and gemini_key:
        provider_instance = GeminiProvider(
            api_key=gemini_key,
            timeout_seconds=settings.request_timeout,
            max_output_tokens=settings.max_output_tokens,
        )

    if repository is None:
        engine = create_db_engine(settings.database_url)
        create_tables(engine)
        repository_instance: Any = Repository(engine)
    else:
        repository_instance = repository

    response_cache = cache or ResponseCache(
        enabled=settings.cache_enabled,
        ttl_seconds=settings.cache_ttl_seconds,
        max_entries=settings.cache_max_entries,
    )
    prices = load_prices(settings.prices_path)

    app = FastAPI(title="SmartLLM Gateway", version="0.6.0")
    # Store these on the app so tests can inspect or replace them when needed.
    app.state.settings = settings
    app.state.rate_limiter = limiter
    app.state.provider = provider_instance
    app.state.repository = repository_instance
    app.state.cache = response_cache
    app.state.prices = prices
    app.state.persistence_write_failures = persistence_write_failures

    _warn_about_model_config(settings)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Keep validation errors clear and JSON-safe.
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})

    def _safe_record(
        *,
        request_id: str,
        started_at: float,
        strategy: str,
        question: str | None,
        answer: str | None,
        category: str | None,
        reason: str | None,
        final_model: str | None,
        status: int,
        latency_ms: float,
        fallback_used: bool,
        cache_hit: bool,
        eval_run_id: str | None,
        llm_calls: list[dict[str, Any]],
        tool_executions: list[dict[str, Any]],
    ) -> None:
        """Persist one completed request. Write failures never break /chat."""
        try:
            repository_instance.record_request(
                request={
                    "request_id": request_id,
                    "created_at": _now_iso(),
                    "strategy": strategy,
                    "question": question,
                    "response": answer,
                    "category": category,
                    "route_reason": reason,
                    "final_model": final_model,
                    "status": status,
                    "latency_ms": latency_ms,
                    "fallback_used": int(fallback_used),
                    "cache_hit": int(cache_hit),
                    "eval_run_id": eval_run_id,
                },
                llm_calls=llm_calls,
                tool_executions=tool_executions,
            )
        except Exception as exc:  # persistence must never fail the user's request
            persistence_write_failures.increment()
            # Log only the exception class name, never its message/data.
            logger.warning("persistence_write_failed exception=%s", type(exc).__name__)
        _ = started_at

    def _call_rows(
        attempts: list[Any],
        *,
        request_id: str,
        purpose: str,
        eval_run_id: str | None,
    ) -> list[dict[str, Any]]:
        created_at = _now_iso()
        rows: list[dict[str, Any]] = []
        for attempt in attempts:
            is_success = attempt.status == "ok"
            cost: float | None = None
            price_missing = False
            if is_success:
                cost, price_missing = estimate_call_cost(
                    model=attempt.model,
                    input_tokens=attempt.input_tokens,
                    output_tokens=attempt.output_tokens,
                    prices=prices,
                )
            rows.append(
                {
                    "request_id": request_id,
                    "created_at": created_at,
                    "purpose": purpose,
                    "model": attempt.model,
                    "attempt": int(attempt.attempt_number),
                    "status": attempt.status,
                    "error_type": attempt.error_class if not is_success else None,
                    "latency_ms": float(attempt.latency_ms),
                    "input_tokens": attempt.input_tokens if is_success else None,
                    "output_tokens": attempt.output_tokens if is_success else None,
                    "estimated_cost": cost,
                    "price_missing": int(price_missing),
                    "eval_run_id": eval_run_id,
                }
            )
        return rows

    def _response_cost(call_rows: list[dict[str, Any]], *, cache_hit: bool) -> tuple[float | None, bool]:
        successful = [row for row in call_rows if row["status"] == "ok"]
        return response_cost(
            [row["estimated_cost"] for row in successful],
            [bool(row["price_missing"]) for row in successful],
            cache_hit=cache_hit,
        )

    def _record_failure(
        *,
        request_id: str,
        started_at: float,
        strategy: str,
        question: str,
        decision: Any,
        attempts: list[Any],
        purpose: str,
        eval_run_id: str | None,
        http_exc: HTTPException,
    ) -> None:
        call_rows = _call_rows(
            attempts,
            request_id=request_id,
            purpose=purpose,
            eval_run_id=eval_run_id,
        )
        _safe_record(
            request_id=request_id,
            started_at=started_at,
            strategy=strategy,
            question=_cap_text(question) if settings.store_text else None,
            answer=None,
            category=decision.category if decision else None,
            reason=decision.reason if decision else None,
            final_model=decision.model if decision else None,
            status=http_exc.status_code,
            latency_ms=(time.perf_counter() - started_at) * 1000,
            fallback_used=any(a.status == "ok" and a.model != (decision.model if decision else "") for a in attempts),
            cache_hit=False,
            eval_run_id=eval_run_id,
            llm_calls=call_rows,
            tool_executions=[],
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        """Simple health check. No API key needed."""
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(request: Request) -> ChatResponse:
        """Return a Gemini answer using Phase 3 routing + Phase 4 fallback.

        Security/order rules:
        1) Check API key first.
        2) Validate the optional eval-run header.
        3) Apply rate limiting (only for valid keys).
        4) Read and validate the JSON body.
        5) Generate request_id, route, then call provider through fallback manager.

        This endpoint is async only because we read the request JSON manually.
        """
        start = time.perf_counter()

        # 1) Check the API key before reading/validating the body.
        provided_key = request.headers.get("X-API-Key")
        if not provided_key or not secrets.compare_digest(provided_key, expected_key):
            raise _unauthorized()

        # 2) Optional eval-run header. Invalid values are rejected before routing.
        eval_run_id = _validate_eval_run_id(request.headers.get("X-Eval-Run-Id"))

        # 3) Only valid keys count toward the rate limit.
        limiter: RateLimiter = request.app.state.rate_limiter
        if not limiter.allow(provided_key):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        # 4) Parse and validate the body after auth + rate limit checks.
        body = await _read_bounded_json(request)

        try:
            payload = ChatRequest.model_validate(body)
        except Exception as exc:
            # Convert Pydantic validation errors into FastAPI's normal 422 shape.
            if hasattr(exc, "errors"):
                raise RequestValidationError(exc.errors()) from exc
            raise

        # 5) Generate request_id first, then route, then call the provider.
        current_request_id = str(uuid.uuid4())
        decision = route(payload.question, payload.strategy, settings)

        if not decision.model:
            http_exc = _provider_not_configured()
            _safe_record(
                request_id=current_request_id,
                started_at=start,
                strategy=payload.strategy,
                question=_cap_text(payload.question) if settings.store_text else None,
                answer=None,
                category=decision.category,
                reason=decision.reason,
                final_model=None,
                status=http_exc.status_code,
                latency_ms=(time.perf_counter() - start) * 1000,
                fallback_used=False,
                cache_hit=False,
                eval_run_id=eval_run_id,
                llm_calls=[],
                tool_executions=[],
            )
            raise http_exc

        # Log routing decision (never log question/answer/key).
        logger.info(
            "chat_routing request_id=%s strategy=%s category=%s profile=%s model=%s reason=%s",
            current_request_id,
            payload.strategy,
            decision.category,
            decision.profile,
            decision.model,
            decision.reason,
        )

        # cheap/strong have no fallback so they stay clean baselines for experiments.
        if payload.strategy == "auto":
            models = [decision.model, decision.fallback_model]
        else:
            models = [decision.model]

        # ---------------- cache hit ----------------
        cache_key = ResponseCache.make_key(
            strategy=payload.strategy,
            question=payload.question,
            primary_model=decision.model,
            fallback_model=decision.fallback_model if payload.strategy == "auto" else "",
        )
        cached = None if eval_run_id or payload.use_agent else response_cache.get(cache_key)
        if cached is not None:
            logger.info("cache_hit request_id=%s", current_request_id)
            latency_ms = (time.perf_counter() - start) * 1000
            cached_answer = str(cached.get("answer", ""))
            _safe_record(
                request_id=current_request_id,
                started_at=start,
                strategy=payload.strategy,
                question=_cap_text(payload.question) if settings.store_text else None,
                answer=_cap_text(cached_answer) if settings.store_text else None,
                category=cached.get("category"),
                reason=cached.get("reason", ""),
                final_model=cached.get("model"),
                status=200,
                latency_ms=latency_ms,
                fallback_used=False,
                cache_hit=True,
                eval_run_id=None,
                llm_calls=[],
                tool_executions=[],
            )
            return ChatResponse(
                request_id=current_request_id,
                answer=cached_answer,
                model=str(cached.get("model", "")),
                category=cached.get("category"),
                reason=str(cached.get("reason", "")),
                latency_ms=latency_ms,
                estimated_cost=0.0,
                price_missing=False,
                input_tokens=0,
                output_tokens=0,
                retry_count=0,
                fallback_used=False,
                cache_hit=True,
                tool_calls=[],
            )

        active_provider = request.app.state.provider
        if active_provider is None:
            http_exc = _provider_not_configured()
            _safe_record(
                request_id=current_request_id,
                started_at=start,
                strategy=payload.strategy,
                question=_cap_text(payload.question) if settings.store_text else None,
                answer=None,
                category=decision.category,
                reason=decision.reason,
                final_model=decision.model,
                status=http_exc.status_code,
                latency_ms=(time.perf_counter() - start) * 1000,
                fallback_used=False,
                cache_hit=False,
                eval_run_id=eval_run_id,
                llm_calls=[],
                tool_executions=[],
            )
            raise http_exc

        # Router chose the MODEL above. If use_agent is true, the agent decides TOOLS.
        try:
            if payload.use_agent:
                agent_result = run_agent(
                    question=payload.question,
                    model=models[0],
                    fallback_model=models[1] if len(models) > 1 else "",
                    settings=settings,
                    provider=active_provider,
                    request_id=current_request_id,
                )
                attempts = list(agent_result.attempts)
                call_rows = _call_rows(
                    attempts,
                    request_id=current_request_id,
                    purpose="agent",
                    eval_run_id=eval_run_id,
                )
                estimated_cost, price_missing = _response_cost(call_rows, cache_hit=False)
                latency_ms = (time.perf_counter() - start) * 1000
                tool_rows = []
                for tool in agent_result.tool_calls:
                    arguments = json.dumps(tool.arguments, ensure_ascii=False) if settings.store_text else None
                    tool_rows.append(
                        {
                            "request_id": current_request_id,
                            "created_at": _now_iso(),
                            "tool_name": tool.name,
                            "arguments": _cap_text(arguments) if arguments is not None else None,
                            "status": tool.status,
                            "error_type": tool.error_type,
                            "latency_ms": float(tool.duration_ms),
                            "eval_run_id": eval_run_id,
                        }
                    )
                _safe_record(
                    request_id=current_request_id,
                    started_at=start,
                    strategy=payload.strategy,
                    question=_cap_text(payload.question) if settings.store_text else None,
                    answer=_cap_text(agent_result.answer) if settings.store_text else None,
                    category=decision.category,
                    reason=decision.reason,
                    final_model=agent_result.final_model,
                    status=200,
                    latency_ms=latency_ms,
                    fallback_used=agent_result.fallback_used,
                    cache_hit=False,
                    eval_run_id=eval_run_id,
                    llm_calls=call_rows,
                    tool_executions=tool_rows,
                )
                return ChatResponse(
                    request_id=current_request_id,
                    answer=agent_result.answer,
                    model=agent_result.final_model,
                    category=decision.category,
                    reason=decision.reason,
                    latency_ms=latency_ms,
                    estimated_cost=estimated_cost,
                    price_missing=price_missing,
                    input_tokens=agent_result.input_tokens,
                    output_tokens=agent_result.output_tokens,
                    retry_count=agent_result.retry_count,
                    fallback_used=agent_result.fallback_used,
                    cache_hit=False,
                    tool_calls=[
                        ToolCallInfo(name=tc.name, arguments=tc.arguments, status=tc.status)
                        for tc in agent_result.tool_calls
                    ],
                )

            def _call(model: str, messages: list[dict[str, str]]):
                return active_provider.complete(model=model, messages=messages)

            fallback_result = run_with_fallback(
                call=_call,
                models=models,
                messages=[{"role": "user", "content": payload.question}],
                settings=settings,
                request_id=current_request_id,
            )

            result = fallback_result.result
            attempts = list(fallback_result.attempts)
            call_rows = _call_rows(
                attempts,
                request_id=current_request_id,
                purpose="answer",
                eval_run_id=eval_run_id,
            )
            estimated_cost, price_missing = _response_cost(call_rows, cache_hit=False)
            latency_ms = (time.perf_counter() - start) * 1000

            if not eval_run_id:
                response_cache.set(
                    cache_key,
                    {
                        "answer": result.text,
                        "model": result.model,
                        "category": decision.category,
                        "reason": decision.reason,
                    },
                )

            _safe_record(
                request_id=current_request_id,
                started_at=start,
                strategy=payload.strategy,
                question=_cap_text(payload.question) if settings.store_text else None,
                answer=_cap_text(result.text) if settings.store_text else None,
                category=decision.category,
                reason=decision.reason,
                final_model=result.model,
                status=200,
                latency_ms=latency_ms,
                fallback_used=fallback_result.fallback_used,
                cache_hit=False,
                eval_run_id=eval_run_id,
                llm_calls=call_rows,
                tool_executions=[],
            )

            # The question is validated but intentionally not logged.
            _ = payload.question
            return ChatResponse(
                request_id=current_request_id,
                answer=result.text,
                model=result.model,
                category=decision.category,
                reason=decision.reason,
                latency_ms=latency_ms,
                estimated_cost=estimated_cost,
                price_missing=price_missing,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                retry_count=fallback_result.retry_count,
                fallback_used=fallback_result.fallback_used,
                cache_hit=False,
                tool_calls=[],
            )
        except AllAttemptsFailed as exc:
            http_exc = _map_provider_error_to_http(exc.last_error)
            _record_failure(
                request_id=current_request_id,
                started_at=start,
                strategy=payload.strategy,
                question=payload.question,
                decision=decision,
                attempts=_attempts_from(exc),
                purpose="agent" if payload.use_agent else "answer",
                eval_run_id=eval_run_id,
                http_exc=http_exc,
            )
            raise http_exc from None
        except ProviderError as exc:
            http_exc = _map_provider_error_to_http(exc)
            _record_failure(
                request_id=current_request_id,
                started_at=start,
                strategy=payload.strategy,
                question=payload.question,
                decision=decision,
                attempts=_attempts_from(exc),
                purpose="agent" if payload.use_agent else "answer",
                eval_run_id=eval_run_id,
                http_exc=http_exc,
            )
            raise http_exc from None

    # ---------------- request history / analytics ----------------

    def _require_request_key(request: Request) -> None:
        provided_key = request.headers.get("X-API-Key")
        if not provided_key or not secrets.compare_digest(provided_key, expected_key):
            raise _unauthorized()

    @app.get("/requests")
    def list_requests(request: Request) -> dict[str, Any]:
        _require_request_key(request)
        try:
            limit = int(request.query_params.get("limit", "20"))
            offset = int(request.query_params.get("offset", "0"))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="limit and offset must be integers") from exc
        if limit < 1 or limit > 100:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
        if offset < 0:
            raise HTTPException(status_code=422, detail="offset must be >= 0")

        eval_run_id = _validate_eval_run_id(request.query_params.get("eval_run_id"))
        include_eval = request.query_params.get("include_eval", "false").lower() in {"1", "true", "yes"}

        items = repository_instance.history(
            limit=limit,
            offset=offset,
            eval_run_id=eval_run_id,
            include_eval=include_eval,
        )
        return {
            "items": items,
            "limit": limit,
            "offset": offset,
            "eval_run_id": eval_run_id,
            "include_eval": include_eval,
            "persistence_write_failures": persistence_write_failures.get(),
        }

    @app.get("/requests/{request_id}")
    def get_request(request_id: str, request: Request) -> dict[str, Any]:
        _require_request_key(request)
        detail = repository_instance.get_request(request_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Request not found")
        return detail

    @app.get("/eval/runs")
    def list_eval_runs(request: Request) -> dict[str, Any]:
        _require_request_key(request)
        runs = repository_instance.list_eval_runs()
        items = [
            {
                "run_id": run["run_id"],
                "strategy": run.get("strategy"),
                "dataset_name": run.get("dataset_name"),
                "started_at": run.get("started_at"),
                "completed_at": run.get("completed_at"),
                "planned_cases": run.get("planned_cases"),
            }
            for run in runs
        ]
        return {"items": items}

    @app.get("/eval/runs/{run_id}")
    def get_eval_run_detail(run_id: str, request: Request) -> dict[str, Any]:
        _require_request_key(request)
        run_id = _validate_eval_run_id(run_id)
        assert run_id is not None
        db_run = next((row for row in repository_instance.list_eval_runs() if str(row["run_id"]) == run_id), None)
        if db_run is None:
            raise HTTPException(status_code=404, detail="Evaluation run not found")

        meta = load_meta(run_id, RESULTS_DIR)
        collected = _collect_run(
            run_id=run_id,
            repository=repository_instance,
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
        return {
            "run_id": run_id,
            "strategy": collected["strategy"],
            "dataset_name": db_run.get("dataset_name"),
            "started_at": db_run.get("started_at"),
            "completed_at": db_run.get("completed_at"),
            "planned_cases": db_run.get("planned_cases"),
            "complete": _eval_run_complete(collected, results),
            "counts": _summary(results),
            "by_category": _by_category(results),
            "agent_accuracy": _agent_accuracy(results),
            "router_accuracy": _eval_router_accuracy(results),
            "router_n": sum(
                1
                for row in results
                if row.get("expected_category") in {"simple", "medium", "complex"}
            ),
            "failed_cases": failed_cases,
            "unlinked_requests": len(collected["unlinked_requests"]),
            "unlinked_cost": collected["unlinked_cost"].text,
            "hashes": _eval_run_hashes(collected, meta),
        }

    return app
