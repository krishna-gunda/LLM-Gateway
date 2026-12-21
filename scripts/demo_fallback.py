"""Manual demo for Phase 4 retry/fallback (no real API calls).

It uses a fake provider and fake sleep so it runs instantly.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings
from app.core.fallback import AllAttemptsFailed, run
from app.core.providers import ProviderResult, ServerError, TimeoutError


def make_settings() -> Settings:
    return Settings(
        _env_file=None,
        gateway_api_key="demo-key",
        gemini_api_key="demo-gemini",
        model_simple="simple-model",
        model_medium="medium-model",
        model_complex="complex-model",
        max_retries=2,
        backoff_base_seconds=1.0,
        backoff_max_seconds=8.0,
        total_deadline_seconds=60.0,
    )


def print_attempts(title: str, attempts: list, sleeps: list[float], summary: str) -> None:
    print()
    print(f"=== {title} ===")
    print(f"{'model':<15} {'attempt':<8} {'status':<8} {'error_class':<20} {'wait_s':<8}")
    print("-" * 65)
    sleep_index = 0
    for record in attempts:
        wait = ""
        # A sleep happens after a retryable error when we will retry same model.
        if record.status == "error" and record.retryable and sleep_index < len(sleeps):
            # Only show waits that occurred before the next attempt on same model.
            # We print the next recorded wait when this attempt was retried.
            wait = str(sleeps[sleep_index])
        print(
            f"{record.model:<15} {record.attempt_number:<8} {record.status:<8} {str(record.error_class):<20} {wait:<8}"
        )
        if wait != "":
            sleep_index += 1
    print(f"Summary: {summary}")
    if sleeps:
        print(f"Sleep calls: {sleeps}")


def scenario_timeout_then_success() -> None:
    settings = make_settings()
    sleeps: list[float] = []
    calls = {"count": 0}

    def fake_call(model: str, messages: list[dict[str, str]]) -> ProviderResult:
        calls["count"] += 1
        if calls["count"] < 3:
            raise TimeoutError(status_code=504, original_error_type="ServerError")
        return ProviderResult(
            text="Recovered after retries.",
            model=model,
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            latency_ms=5.0,
        )

    result = run(
        call=fake_call,
        models=["primary-model", "fallback-model"],
        messages=[{"role": "user", "content": "demo"}],
        settings=settings,
        sleep=lambda seconds: sleeps.append(seconds),
        clock=time_like([0.0, 0.1, 0.2, 0.3, 0.4, 1.5, 1.6]),
        request_id="demo-a",
    )
    print_attempts(
        "Scenario A: timeout twice, then success",
        result.attempts,
        sleeps,
        f"final_model={result.final_model}, retry_count={result.retry_count}, fallback_used={result.fallback_used}",
    )


def scenario_primary_fails_fallback_succeeds() -> None:
    settings = make_settings()
    sleeps: list[float] = []

    def fake_call(model: str, messages: list[dict[str, str]]) -> ProviderResult:
        if model == "primary-model":
            raise ServerError(status_code=500, original_error_type="ServerError")
        return ProviderResult(
            text="Fallback model answered.",
            model=model,
            input_tokens=8,
            output_tokens=4,
            total_tokens=12,
            latency_ms=4.0,
        )

    result = run(
        call=fake_call,
        models=["primary-model", "fallback-model"],
        messages=[{"role": "user", "content": "demo"}],
        settings=settings,
        sleep=lambda seconds: sleeps.append(seconds),
        clock=time_like([0.0, 0.1, 1.2, 1.3, 3.4, 3.5, 10.0, 10.1]),
        request_id="demo-b",
    )
    print_attempts(
        "Scenario B: primary always fails, fallback succeeds",
        result.attempts,
        sleeps,
        f"final_model={result.final_model}, retry_count={result.retry_count}, fallback_used={result.fallback_used}",
    )


def time_like(values: list[float]):
    """Return a fake clock that yields values in order (last value repeats)."""
    state = {"i": 0}

    def _clock() -> float:
        idx = min(state["i"], len(values) - 1)
        state["i"] += 1
        return values[idx]

    return _clock


def main() -> None:
    # Keep demo output clean (the app config controls logging in real runs).
    import logging

    logging.basicConfig(level=logging.CRITICAL)

    scenario_timeout_then_success()
    scenario_primary_fails_fallback_succeeds()


if __name__ == "__main__":
    main()
