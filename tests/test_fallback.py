"""Offline tests for retry/fallback manager (Phase 4)."""

import pytest

from app.config import Settings
from app.core.fallback import AllAttemptsFailed, run
from app.core.providers import (
    AuthenticationError,
    BadRequestError,
    EmptyResponseError,
    ModelNotFoundError,
    ProviderResult,
    RateLimitError,
    ServerError,
    TimeoutError,
    UnknownProviderError,
)


def make_settings(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "gateway_api_key": "test-key",
        "max_retries": 2,
        "backoff_base_seconds": 1.0,
        "backoff_max_seconds": 8.0,
        "total_deadline_seconds": 60.0,
    }
    base.update(overrides)
    return Settings(**base)


def fake_clock(values: list[float]):
    state = {"i": 0}

    def _clock() -> float:
        idx = min(state["i"], len(values) - 1)
        state["i"] += 1
        return values[idx]

    return _clock


def ok_result(model: str, text: str = "ok") -> ProviderResult:
    return ProviderResult(text=text, model=model, input_tokens=1, output_tokens=2, total_tokens=3, latency_ms=1.0)


def test_timeout_then_success_retries_same_model() -> None:
    settings = make_settings()
    sleeps: list[float] = []
    calls: list[str] = []
    outcomes = [TimeoutError(status_code=504, original_error_type="ServerError"), ok_result("primary")]

    def call(model, messages):
        calls.append(model)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    result = run(
        call=call,
        models=["primary", "fallback"],
        messages=[{"role": "user", "content": "hi"}],
        settings=settings,
        sleep=lambda s: sleeps.append(s),
        clock=fake_clock([0, 0, 0.1, 1.1, 1.2]),
        request_id="r1",
    )

    assert [a.status for a in result.attempts] == ["error", "ok"]
    assert result.retry_count == 1
    assert result.fallback_used is False
    assert result.final_model == "primary"
    assert calls == ["primary", "primary"]
    assert sleeps == [1.0]


def test_backoff_values_and_max_cap() -> None:
    settings = make_settings(max_retries=2, backoff_base_seconds=1.0, backoff_max_seconds=2.0)
    sleeps: list[float] = []

    def call(model, messages):
        raise ServerError(status_code=500, original_error_type="ServerError")

    with pytest.raises(AllAttemptsFailed):
        run(
            call=call,
            models=["primary"],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=lambda s: sleeps.append(s),
            clock=fake_clock([i * 0.1 for i in range(100)]),
            request_id="r2",
        )

    # 3 attempts on one model => 2 sleeps: 1.0, then capped at 2.0 (not 4.0)
    assert sleeps == [1.0, 2.0]


def test_primary_fails_then_fallback_succeeds() -> None:
    settings = make_settings(max_retries=2)
    sleeps: list[float] = []

    def call(model, messages):
        if model == "primary":
            raise TimeoutError(status_code=504, original_error_type="ServerError")
        return ok_result(model)

    result = run(
        call=call,
        models=["primary", "fallback"],
        messages=[{"role": "user", "content": "hi"}],
        settings=settings,
        sleep=lambda s: sleeps.append(s),
        clock=fake_clock([i * 0.1 for i in range(100)]),
        request_id="r3",
    )

    assert result.fallback_used is True
    assert result.final_model == "fallback"
    assert len([a for a in result.attempts if a.model == "primary"]) == 3
    assert len([a for a in result.attempts if a.model == "fallback"]) == 1
    # retry_count counts repeat attempts on the SAME model (fallback switch is not a retry)
    assert result.retry_count == 2
    assert sleeps == [1.0, 2.0]  # only primary retries slept


def test_both_models_fail_total_attempts_capped() -> None:
    settings = make_settings(max_retries=2)

    def call(model, messages):
        raise ServerError(status_code=500, original_error_type="ServerError")

    with pytest.raises(AllAttemptsFailed) as exc_info:
        run(
            call=call,
            models=["primary", "fallback"],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=lambda s: None,
            clock=fake_clock([i * 0.1 for i in range(200)]),
            request_id="r4",
        )

    assert len(exc_info.value.attempts) == 6
    assert sum(1 for a in exc_info.value.attempts if a.model == "primary") == 3
    assert sum(1 for a in exc_info.value.attempts if a.model == "fallback") == 3


def test_max_retries_zero_one_attempt_per_model() -> None:
    settings = make_settings(max_retries=0)

    def call(model, messages):
        raise TimeoutError(status_code=504, original_error_type="ServerError")

    with pytest.raises(AllAttemptsFailed) as exc_info:
        run(
            call=call,
            models=["primary", "fallback"],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=lambda s: None,
            clock=fake_clock([i for i in range(20)]),
            request_id="r5",
        )

    assert len(exc_info.value.attempts) == 2
    assert [a.model for a in exc_info.value.attempts] == ["primary", "fallback"]


@pytest.mark.parametrize(
    "exc_type",
    [AuthenticationError, BadRequestError, UnknownProviderError],
)
def test_stop_immediately_errors_no_retry_no_fallback(exc_type) -> None:
    settings = make_settings(max_retries=2)
    calls: list[str] = []

    def call(model, messages):
        calls.append(model)
        if exc_type is EmptyResponseError:
            raise exc_type(finish_reason="SAFETY")
        if exc_type is UnknownProviderError:
            raise exc_type(status_code=500, original_error_type="APIError")
        raise exc_type(status_code=400, original_error_type="ClientError")

    with pytest.raises(exc_type):
        run(
            call=call,
            models=["primary", "fallback"],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=lambda s: (_ for _ in ()).throw(AssertionError("should not sleep")),
            clock=fake_clock([0, 0.1, 0.2]),
            request_id="r6",
        )

    assert calls == ["primary"]


def test_model_not_found_stops_without_fallback() -> None:
    settings = make_settings(max_retries=3)
    calls: list[str] = []

    def call(model, messages):
        calls.append(model)
        raise ModelNotFoundError(status_code=404, original_error_type="ClientError")

    with pytest.raises(ModelNotFoundError):
        run(
            call=call,
            models=["primary", "fallback"],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=lambda s: (_ for _ in ()).throw(AssertionError("should not sleep")),
            clock=fake_clock([0, 0.1, 0.2, 0.3]),
            request_id="r7",
        )

    # A bad model ID is reported instead of being masked by a fallback model.
    assert calls == ["primary"]


def test_empty_response_moves_to_fallback_once() -> None:
    settings = make_settings(max_retries=3)
    calls: list[str] = []

    def call(model, messages):
        calls.append(model)
        if model == "primary":
            raise EmptyResponseError(finish_reason="SAFETY")
        return ok_result(model)

    result = run(
        call=call,
        models=["primary", "fallback"],
        messages=[{"role": "user", "content": "hi"}],
        settings=settings,
        sleep=lambda s: (_ for _ in ()).throw(AssertionError("should not sleep")),
        clock=fake_clock([0, 0.1, 0.2, 0.3]),
        request_id="r8",
    )

    assert calls == ["primary", "fallback"]
    assert result.fallback_used is True


def test_empty_response_then_fallback_timeout_then_success() -> None:
    # Special case requested: empty response is never retried on that model,
    # but fallback gets normal treatment (can retry on timeout).
    settings = make_settings(max_retries=2)
    calls: list[tuple[str, int]] = []
    fallback_attempt = {"n": 0}

    def call(model, messages):
        if model == "primary":
            calls.append((model, 1))
            raise EmptyResponseError(finish_reason="SAFETY")
        fallback_attempt["n"] += 1
        calls.append((model, fallback_attempt["n"]))
        if fallback_attempt["n"] == 1:
            raise TimeoutError(status_code=504, original_error_type="ServerError")
        return ok_result(model)

    sleeps: list[float] = []
    result = run(
        call=call,
        models=["primary", "fallback"],
        messages=[{"role": "user", "content": "hi"}],
        settings=settings,
        sleep=lambda s: sleeps.append(s),
        clock=fake_clock([i * 0.1 for i in range(20)]),
        request_id="r9",
    )

    assert calls == [("primary", 1), ("fallback", 1), ("fallback", 2)]
    assert len(result.attempts) == 3
    assert result.fallback_used is True
    # retry_count counts repeat attempts on the SAME model (fallback switch is not a retry)
    # primary: 1 attempt (0 repeats), fallback: 2 attempts (1 repeat) => total 1
    assert result.retry_count == 1
    assert sleeps == [1.0]


def test_deadline_prevents_new_attempt() -> None:
    settings = make_settings(total_deadline_seconds=5.0)
    calls: list[str] = []

    def call(model, messages):
        calls.append(model)
        raise TimeoutError(status_code=504, original_error_type="ServerError")

    # First attempt starts at 0.0. After failure, before retry sleep/next attempt clock returns 6.0.
    with pytest.raises(AllAttemptsFailed) as exc_info:
        run(
            call=call,
            models=["primary", "fallback"],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=lambda s: (_ for _ in ()).throw(AssertionError("should not sleep")),
            clock=fake_clock([0.0, 0.1, 6.0]),
            request_id="r10",
        )

    assert calls == ["primary"]
    assert len(exc_info.value.attempts) == 1


def test_backoff_sleep_skipped_when_remaining_time_too_small() -> None:
    settings = make_settings(max_retries=2, backoff_base_seconds=2.0, total_deadline_seconds=10.0)
    calls: list[str] = []
    sleeps: list[float] = []

    def call(model, messages):
        calls.append(model)
        raise TimeoutError(status_code=504, original_error_type="ServerError")

    # start=0.0, attempt ends at 0.1, next clock for deadline check is 9.0 => remaining 1.0 < wait 2.0
    with pytest.raises(AllAttemptsFailed) as exc_info:
        run(
            call=call,
            models=["primary", "fallback"],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=lambda s: sleeps.append(s),
            clock=fake_clock([0.0, 0.1, 9.0]),
            request_id="r11",
        )

    assert calls == ["primary"]
    assert sleeps == []
    assert len(exc_info.value.attempts) == 1
    assert isinstance(exc_info.value.last_error, TimeoutError)


def test_duplicate_or_empty_fallback_not_attempted() -> None:
    settings = make_settings(max_retries=0)

    def call(model, messages):
        raise ServerError(status_code=500, original_error_type="ServerError")

    with pytest.raises(AllAttemptsFailed) as exc_info:
        run(
            call=call,
            models=["primary", "", "primary", "  "],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=lambda s: None,
            clock=fake_clock([i for i in range(10)]),
            request_id="r12",
        )

    assert [a.model for a in exc_info.value.attempts] == ["primary"]


def test_timeout_on_primary_reserves_deadline_for_fallback() -> None:
    settings = make_settings(
        max_retries=2,
        backoff_base_seconds=1.0,
        total_deadline_seconds=60.0,
        request_timeout=30.0,
    )
    now = {"t": 0.0}
    calls: list[str] = []
    sleeps: list[float] = []

    def clock() -> float:
        return now["t"]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now["t"] += seconds

    def call(model, messages):
        calls.append(model)
        if model == "primary":
            # A realistic per-attempt provider timeout consumes the full 30s.
            now["t"] += 30.0
            raise TimeoutError(status_code=504, original_error_type="ServerError")
        now["t"] += 5.0
        return ok_result(model)

    result = run(
        call=call,
        models=["primary", "fallback"],
        messages=[{"role": "user", "content": "hi"}],
        settings=settings,
        sleep=sleep,
        clock=clock,
        request_id="r-fallback-budget",
    )

    assert calls == ["primary", "fallback"]
    assert sleeps == []  # skip same-model retry wait; use the remaining budget for fallback
    assert result.final_model == "fallback"
    assert result.fallback_used is True
    assert result.retry_count == 0
    assert now["t"] <= settings.total_deadline_seconds


def test_timeout_consuming_deadline_does_not_start_fallback_attempt() -> None:
    settings = make_settings(
        max_retries=2,
        backoff_base_seconds=1.0,
        total_deadline_seconds=60.0,
        request_timeout=30.0,
    )
    now = {"t": 0.0}
    calls: list[str] = []
    sleeps: list[float] = []

    def clock() -> float:
        return now["t"]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now["t"] += seconds

    def call(model, messages):
        calls.append(model)
        now["t"] += 59.0
        raise TimeoutError(status_code=504, original_error_type="ServerError")

    with pytest.raises(AllAttemptsFailed) as exc_info:
        run(
            call=call,
            models=["primary", "fallback"],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=sleep,
            clock=clock,
            request_id="r-deadline-no-fallback",
        )

    assert calls == ["primary"]
    assert sleeps == []
    assert len(exc_info.value.attempts) == 1
    assert isinstance(exc_info.value.last_error, TimeoutError)


def test_rate_limit_stops_without_retry_or_fallback() -> None:
    settings = make_settings(max_retries=1)
    sleeps: list[float] = []
    calls: list[str] = []

    def call(model, messages):
        calls.append(model)
        raise RateLimitError(status_code=429, original_error_type="ClientError")

    with pytest.raises(RateLimitError):
        run(
            call=call,
            models=["primary", "fallback"],
            messages=[{"role": "user", "content": "hi"}],
            settings=settings,
            sleep=lambda s: sleeps.append(s),
            clock=fake_clock([i * 0.1 for i in range(20)]),
            request_id="r13",
        )

    # Free Tier quota/rate-limit exhaustion must not retry or try a paid alternative.
    assert calls == ["primary"]
    assert sleeps == []
