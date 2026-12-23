"""Retry and fallback manager (Phase 4).

This module wraps a provider call with:
- limited retries (same model)
- exponential backoff waits
- fallback to another model (when allowed)

Free-only safety:
- model lists come from validated Settings; this module never invents a model
  and never selects a paid tier or paid fallback
- a 429 Free Tier quota/rate-limit is terminal: no retry and no fallback
- authentication and model-access errors stop immediately

It is independent of FastAPI and does not call the Gemini SDK directly.
It only understands our provider error classes.

Plain-language example (timeout):
- We try the primary model.
- It times out (a retryable error). We wait a short time (backoff), then try again.
- If it keeps timing out until retries are used up, we switch to the fallback model
  and start a fresh retry budget for that model.
- Some errors (like bad API key / bad request) are not retried because trying again
  would not fix them.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from app.config import Settings
from app.core.providers import (
    AuthenticationError,
    BadRequestError,
    EmptyResponseError,
    ModelNotFoundError,
    ProviderError,
    ProviderResult,
    RateLimitError,
    UnknownProviderError,
)

logger = logging.getLogger("app.core.fallback")

# A timed-out attempt can finish a little after the configured timeout once
# request/logging overhead is counted. Allow a small margin when checking that
# one full fallback attempt still fits in the remaining deadline.
FALLBACK_RESERVE_GRACE_SECONDS = 1.0


@dataclass
class AttemptRecord:
    """Record of one provider attempt (safe to log/store later)."""

    model: str
    attempt_number: int
    status: str  # "ok" or "error"
    error_class: str | None
    http_status: int | None
    retryable: bool | None
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None


@dataclass
class FallbackResult:
    """Successful result plus metadata about retries/fallback."""

    result: ProviderResult
    final_model: str
    attempts: list[AttemptRecord]
    retry_count: int
    fallback_used: bool


class AllAttemptsFailed(Exception):
    """Raised when all allowed attempts fail."""

    def __init__(self, attempts: list[AttemptRecord], last_error: ProviderError | None):
        self.attempts = attempts
        self.last_error = last_error
        name = type(last_error).__name__ if last_error else "UnknownProviderError"
        super().__init__(f"All attempts failed ({name})")


def _attach_attempts(exc: Exception, attempts: list[AttemptRecord]) -> None:
    """Expose attempt metadata on any error re-raised to the API layer."""
    if not hasattr(exc, "attempts"):
        exc.attempts = list(attempts)


def _normalize_models(models: list[str]) -> list[str]:
    """Keep order, remove empty values and duplicates."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for model in models:
        name = (model or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        cleaned.append(name)
    return cleaned


def _is_stop_immediately(exc: ProviderError) -> bool:
    # No retry and no fallback. RateLimitError is included so an exhausted Free
    # Tier quota stops safely instead of looking for a paid alternative.
    return isinstance(
        exc,
        (
            AuthenticationError,
            BadRequestError,
            ModelNotFoundError,
            RateLimitError,
            UnknownProviderError,
        ),
    )


def _should_try_fallback(exc: ProviderError) -> bool:
    # Fallback is only ever another model from the validated settings list.
    # Quota exhaustion and access/config errors stop immediately.
    return not _is_stop_immediately(exc)


def _log_attempt(request_id: str | None, record: AttemptRecord) -> None:
    logger.info(
        "provider_attempt request_id=%s model=%s attempt=%s status=%s error_class=%s http_status=%s latency_ms=%.2f",
        request_id,
        record.model,
        record.attempt_number,
        record.status,
        record.error_class,
        record.http_status,
        record.latency_ms,
    )


def run(
    call: Callable[[str, Any], Any],
    models: list[str],
    messages: Any,
    settings: Settings,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    request_id: str | None = None,
) -> FallbackResult:
    """Run a provider call with retries/backoff/fallback.

    `call` must accept (model, payload) and return a ProviderResult-like object
    (with input_tokens/output_tokens) or raise ProviderError.
    The payload is passed through unchanged (messages for normal chat, or
    Gemini contents for tool-calling agent rounds).
    """
    model_list = _normalize_models(models)
    if not model_list:
        raise AllAttemptsFailed([], None)

    max_retries = int(settings.max_retries)
    max_total_attempts = 2 * (max_retries + 1)
    deadline_seconds = float(settings.total_deadline_seconds)
    base = float(settings.backoff_base_seconds)
    max_wait = float(settings.backoff_max_seconds)

    attempts: list[AttemptRecord] = []
    last_error: ProviderError | None = None
    start = clock()
    fallback_used = False

    for model_index, model in enumerate(model_list):
        if model_index > 0:
            fallback_used = True
            logger.warning(
                "provider_fallback request_id=%s fallback_model=%s",
                request_id,
                model,
            )

        # Fresh retry budget per model.
        for attempt_number in range(1, max_retries + 2):
            # Hard total-attempt cap (safety limit).
            if len(attempts) >= max_total_attempts:
                if last_error is not None and _is_stop_immediately(last_error):
                    _attach_attempts(last_error, attempts)
                    raise last_error
                raise AllAttemptsFailed(attempts, last_error)

            # Deadline check before starting a new attempt.
            elapsed = clock() - start
            if elapsed >= deadline_seconds:
                if last_error is not None and _is_stop_immediately(last_error):
                    _attach_attempts(last_error, attempts)
                    raise last_error
                raise AllAttemptsFailed(attempts, last_error)

            attempt_start = clock()
            try:
                result = call(model, messages)
                latency_ms = (clock() - attempt_start) * 1000
                record = AttemptRecord(
                    model=model,
                    attempt_number=attempt_number,
                    status="ok",
                    error_class=None,
                    http_status=None,
                    retryable=None,
                    latency_ms=latency_ms,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                )
                attempts.append(record)
                _log_attempt(request_id, record)
                # Retry count = repeat attempts on the SAME model, summed.
                # Switching to a fallback model is not a retry (fallback_used tracks that).
                counts_by_model: dict[str, int] = {}
                for attempt in attempts:
                    counts_by_model[attempt.model] = counts_by_model.get(attempt.model, 0) + 1
                retry_count = sum(count - 1 for count in counts_by_model.values())
                return FallbackResult(
                    result=result,
                    final_model=model,
                    attempts=attempts,
                    retry_count=retry_count,
                    fallback_used=fallback_used,
                )
            except ProviderError as exc:
                latency_ms = (clock() - attempt_start) * 1000
                record = AttemptRecord(
                    model=model,
                    attempt_number=attempt_number,
                    status="error",
                    error_class=type(exc).__name__,
                    http_status=exc.status_code,
                    retryable=exc.retryable,
                    latency_ms=latency_ms,
                    input_tokens=None,
                    output_tokens=None,
                )
                attempts.append(record)
                _log_attempt(request_id, record)
                last_error = exc

                if isinstance(exc, RateLimitError):
                    logger.warning(
                        "free_tier_quota_stop request_id=%s model=%s http_status=%s",
                        request_id,
                        model,
                        exc.status_code,
                    )

                # Stop-immediately errors: no retry, no fallback.
                if _is_stop_immediately(exc):
                    _attach_attempts(exc, attempts)
                    raise

                # Empty response is never retried on the same model; move to fallback.
                # (Fallback model gets normal treatment if it fails later.)
                if isinstance(exc, EmptyResponseError):
                    break

                # Model-not-found is handled above as a stop-immediately error so a
                # bad model ID is reported instead of being masked by fallback.

                # Retryable errors: retry same model only when the remaining
                # deadline can fit both the retry and a reserved fallback attempt.
                retries_used = attempt_number - 1
                if exc.retryable and retries_used < max_retries:
                    # retry_index is 0-based: 1s, 2s, 4s... with default base=1.
                    wait_seconds = min(base * (2 ** retries_used), max_wait)
                    remaining = deadline_seconds - (clock() - start)

                    has_fallback_model = model_index + 1 < len(model_list)
                    # Estimate the next attempt from this one, and reserve one
                    # full configured attempt for the fallback model.
                    estimated_attempt_seconds = max(latency_ms / 1000.0, 0.0)
                    fallback_reserve_seconds = (
                        float(settings.request_timeout) if has_fallback_model else 0.0
                    )
                    required_seconds = (
                        wait_seconds + estimated_attempt_seconds + fallback_reserve_seconds
                    )
                    if remaining >= required_seconds:
                        sleep(wait_seconds)
                        continue

                    # Do not spend the remaining deadline on another same-model
                    # retry when a fallback model can still get a full attempt.
                    fallback_fits = (
                        has_fallback_model
                        and remaining + FALLBACK_RESERVE_GRACE_SECONDS
                        >= fallback_reserve_seconds
                    )
                    if fallback_fits:
                        break

                    raise AllAttemptsFailed(attempts, last_error)

                # No more retries for this model (either not retryable or retries exhausted).
                break

        # If this model failed and fallback is not allowed, stop.
        if last_error is not None and not _should_try_fallback(last_error):
            _attach_attempts(last_error, attempts)
            raise last_error

        # Otherwise try next model (if any).

    if last_error is not None and _is_stop_immediately(last_error):
        _attach_attempts(last_error, attempts)
        raise last_error
    raise AllAttemptsFailed(attempts, last_error)
