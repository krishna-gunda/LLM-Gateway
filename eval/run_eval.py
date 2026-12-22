"""End-to-end evaluation runner. Calls a running gateway over HTTP."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
from pydantic import ValidationError

from app.config import Settings
from app.core.providers import AuthenticationError, GeminiProvider
from app.evaluation.dataset import load_dataset, verify_dataset_hash
from app.evaluation.judge import judge as run_judge
from app.evaluation.rules import RuleResult, score_rules
from app.evaluation.scoring import final_status, needs_judge
from app.monitoring.cost import load_prices
from app.schemas import ChatResponse

from eval._common import (
    CLASSIFIER_FILE,
    RESULTS_DIR,
    SCORING_FILES,
    TEST_DATASET,
    Emit,
    create_repository,
    env_float,
    get_eval_run,
    load_meta,
    make_meta,
    meta_path,
    models_for_strategy,
    now_iso,
    resolve_price_file,
    sha256_file,
    sha256_files,
    validate_run_id,
    warn_if_low_pace,
    warn_if_self_grading,
    write_json,
)

ABORT = "abort"
ERROR = "error"
OK = "ok"
RATE_LIMIT = "rate_limit"

CONNECT_ERROR_PREFIX = "connection error ("
MAX_CONSECUTIVE_CONNECT_ERRORS = 3
MAX_RATE_LIMIT_RETRIES = 3


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--strategy", required=True, choices=("auto", "cheap", "strong"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--pace-seconds", type=float, default=None)
    parser.add_argument("--cooldown-seconds", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-changed-dataset", action="store_true")
    parser.add_argument("--retry-errors", action="store_true", help="re-attempt cases currently saved as ERROR")
    return parser.parse_args(argv)


def _gemini_judge_call(settings: Any) -> Callable[[str, Any], Any]:
    """Build the provider call used only for real judge calls.

    Never used for gateway answer generation and never built when an injected
    fake judge_fn is supplied. Missing Gemini config is surfaced as a provider
    error so judge() can record a NEEDS_REVIEW result instead of crashing.
    """
    api_key = str(getattr(settings, "gemini_api_key", "") or "").strip()
    if not api_key:
        def _missing_key_call(model: str, payload: Any) -> Any:
            raise AuthenticationError(status_code=401, original_error_type="MissingGeminiKey")

        return _missing_key_call
    provider = GeminiProvider(
        api_key=api_key,
        timeout_seconds=float(getattr(settings, "request_timeout", 30.0)),
        max_output_tokens=int(getattr(settings, "max_output_tokens", 2048)),
    )
    return provider.complete


def _post_chat(
    *,
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    cooldown_seconds: float,
    sleep_fn: Callable[[float], None],
    emit: Emit,
    case_id: str,
) -> tuple[str, httpx.Response | None, str]:
    """One chat call with a single retry for transport/server errors (429 handled by caller)."""
    for attempt in range(2):
        reason = ""
        try:
            response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException:
            reason = "timeout"
        except httpx.RequestError as exc:
            reason = f"connection error ({type(exc).__name__})"
        else:
            status = response.status_code
            if status == 401:
                return ABORT, response, "HTTP 401"
            if status == 429:
                return RATE_LIMIT, response, "HTTP 429"
            if 200 <= status < 300:
                return OK, response, ""
            if status == 422:
                return ERROR, response, "HTTP 422"
            reason = f"HTTP {status}"
            if not (500 <= status < 600):
                return ERROR, response, reason

        if attempt == 0:
            emit(f"{case_id}: {reason}; cooling down {cooldown_seconds:g}s before one retry")
            sleep_fn(cooldown_seconds)
            continue
        return ERROR, None, reason
    return ERROR, None, "unreachable"


def _save_infra_error(
    repository: Any,
    *,
    run_id: str,
    case: Any,
    strategy: str,
    reason: str,
) -> None:
    repository.save_result(
        run_id=run_id,
        test_case_id=case.id,
        strategy=strategy,
        category=case.category,
        expected_category=case.expected_category,
        rule_passed=False,
        required_fact_score=0.0,
        final_status=final_status(case, RuleResult(0.0), infra_error=True),
        reason=reason[:500],
        answer_excerpt="",
    )


def _failure_reason(rule_result: RuleResult, judge_result: Any | None, route_reason: str) -> str:
    if judge_result is not None:
        return str(getattr(judge_result, "reason", "") or "")
    if not rule_result.passed:
        parts: list[str] = []
        if rule_result.required_fact_score < 1.0:
            parts.append("missing required facts")
        if rule_result.forbidden_found:
            parts.append("forbidden phrase found")
        if rule_result.tool_correct is False:
            parts.append("wrong tool")
        if rule_result.args_correct is False:
            parts.append("wrong tool arguments")
        return "; ".join(parts) or "rules failed"
    return str(route_reason or "")


def run(
    argv: Sequence[str] | None = None,
    *,
    settings: Any | None = None,
    repository: Any | None = None,
    client: httpx.Client | None = None,
    judge_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    now_fn: Callable[[], str] | None = None,
    input_fn: Callable[[str], str] | None = None,
    emit: Emit | None = None,
    results_dir: str | Path | None = None,
    classifier_file: str | Path | None = None,
    price_file: str | Path | None = None,
) -> int:
    args = _parse_args(argv)
    emit = emit or print
    sleep_fn = sleep_fn or time.sleep
    now_fn = now_fn or now_iso
    input_fn = input_fn or input
    judge_fn = judge_fn or run_judge
    settings = settings or Settings()
    out_dir = Path(results_dir or RESULTS_DIR)
    classifier_path = Path(classifier_file or CLASSIFIER_FILE)
    prices_path = Path(price_file) if price_file else resolve_price_file(settings)

    try:
        run_id = validate_run_id(f"{args.run_name}-{args.strategy}")
        pace = (
            env_float("EVAL_PACE_SECONDS", 4.0)
            if args.pace_seconds is None
            else float(args.pace_seconds)
        )
        cooldown = (
            env_float("EVAL_COOLDOWN_SECONDS", 30.0)
            if args.cooldown_seconds is None
            else float(args.cooldown_seconds)
        )
        rate_limit_pause = env_float("EVAL_RATE_LIMIT_PAUSE_SECONDS", 60.0)
        if args.limit is not None and args.limit < 0:
            raise ValueError("--limit must be >= 0")

        dataset_path = Path(args.dataset)
        cases = load_dataset(dataset_path)
        dataset_sha = sha256_file(dataset_path)
        if args.limit is not None:
            cases = cases[: args.limit]

        frozen_target = dataset_path.resolve() == TEST_DATASET.resolve()
        if frozen_target and not verify_dataset_hash(dataset_path) and not args.allow_changed_dataset:
            raise ValueError(
                f"{dataset_path} does not match its .sha256 file; "
                "use --allow-changed-dataset only when that is intentional"
            )

        api_key = str(getattr(settings, "gateway_api_key", "") or "").strip()
        if not api_key:
            raise ValueError("GATEWAY_API_KEY is required for evaluation runs")
        classifier_sha = sha256_file(classifier_path)
        prices_sha = sha256_file(prices_path)
        scoring_sha = sha256_files(SCORING_FILES)
        repository = repository or create_repository(settings)

        existing = get_eval_run(repository, run_id)
        if existing and existing["strategy"] != args.strategy:
            raise ValueError(
                f"run {run_id!r} already exists with strategy {existing['strategy']!r}"
            )
        if existing:
            if existing["dataset_sha256"] != dataset_sha:
                raise ValueError(
                    f"run {run_id!r} already exists with a different dataset_sha256; "
                    "choose a new --run-name"
                )
            if int(existing["planned_cases"]) != len(cases):
                raise ValueError(
                    f"run {run_id!r} already exists with a different planned case count; "
                    "resume with the same --limit or choose a new --run-name"
                )
            previous_meta = load_meta(run_id, out_dir)
            expected_hashes = {
                "classifier_sha256": classifier_sha,
                "prices_sha256": prices_sha,
                "scoring_sha256": scoring_sha,
            }
            mismatched = [
                name
                for name, digest in expected_hashes.items()
                if previous_meta is None or previous_meta.get(name) != digest
            ]
            if mismatched:
                raise ValueError(
                    f"run {run_id!r} has missing or mismatched metadata hashes "
                    f"({', '.join(mismatched)}); choose a new --run-name"
                )
        completed = set(repository.completed_case_ids(run_id))
        error_ids = (
            {row["test_case_id"] for row in repository.results_for_run(run_id) if row["final_status"] == "ERROR"}
            if args.retry_errors
            else set()
        )
        pending = [case for case in cases if case.id not in completed or case.id in error_ids]
        models = models_for_strategy(settings, args.strategy)

        emit(f"Plan for {run_id}:")
        emit(
            f"  cases after --limit and resume: {len(pending)} "
            f"(selected {len(cases)}, already completed {len(cases) - len(pending)})"
        )
        emit(f"  expected gateway chat calls: {len(pending)}")
        emit(f"  upper bound judge calls: {sum(1 for case in pending if case.judge)}")
        emit(f"  health check: GET {args.gateway_url.rstrip('/')}/health")
        emit(f"  pace: {pace:g}s between cases; cooldown: {cooldown:g}s")
        emit(f"  models in use: {', '.join(models) or '(none configured)'}")
        warn_if_self_grading(settings, emit)
        warn_if_low_pace(pace, getattr(settings, "rate_limit_per_minute", 20), emit)

        if args.dry_run:
            emit("Dry run: no calls made.")
            return 0
        if not args.yes:
            answer = input_fn("Proceed? [y/N] ")
            if str(answer).strip().casefold() not in {"y", "yes"}:
                emit("Aborted; no calls made.")
                return 1
    except ValueError as exc:
        emit(f"ERROR: {exc}")
        return 2

    own_client = client is None
    if own_client:
        timeout = float(getattr(settings, "request_timeout", 30.0))
        client = httpx.Client(base_url=args.gateway_url, timeout=timeout)
    assert client is not None

    base = args.gateway_url.rstrip("/")
    headers = {"X-API-Key": api_key, "X-Eval-Run-Id": run_id}
    interrupted = False
    # Lazily built only when a real judge call is required.
    judge_call: Callable[[str, Any], Any] | None = None
    buffered_connect_errors: list[tuple[Any, str]] = []
    consecutive_connect_errors = 0
    try:
        try:
            health = client.get(f"{base}/health", headers=headers)
        except httpx.RequestError as exc:
            emit(f"ERROR: gateway health check failed: {type(exc).__name__}; aborting.")
            return 2
        if health.status_code >= 400:
            emit(f"ERROR: gateway health check returned HTTP {health.status_code}; aborting.")
            return 2

        if existing is None:
            repository.create_run(
                run_id=run_id,
                strategy=args.strategy,
                dataset_name=str(dataset_path),
                dataset_sha256=dataset_sha,
                planned_cases=len(cases),
                started_at=now_fn(),
            )
        meta = make_meta(
            run_id=run_id,
            strategy=args.strategy,
            dataset_path=dataset_path,
            dataset_sha256=dataset_sha,
            settings=settings,
            pace_seconds=pace,
            cooldown_seconds=cooldown,
            allow_changed_dataset=bool(args.allow_changed_dataset),
            classifier_sha256=classifier_sha,
            prices_sha256=prices_sha,
            scoring_sha256=scoring_sha,
            started_at=existing["started_at"] if existing else now_fn(),
        )
        write_json(meta_path(run_id, out_dir), meta)
        prices = load_prices(str(prices_path))

        def _flush_connect_errors() -> None:
            for buffered_case, buffered_error in buffered_connect_errors:
                _save_infra_error(repository, run_id=run_id, case=buffered_case, strategy=args.strategy, reason=buffered_error)
                emit(f"{buffered_case.id}: ERROR ({buffered_error})")
            buffered_connect_errors.clear()

        try:
            for index, case in enumerate(pending):
                payload = {
                    "question": case.question,
                    "strategy": args.strategy,
                    "use_agent": case.use_agent,
                }

                # Gateway 429 pause/retry loop (Free Tier quota is terminal in the gateway).
                outcome, response, error = OK, None, ""
                for rate_attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
                    outcome, response, error = _post_chat(
                        client=client,
                        url=f"{base}/chat",
                        headers=headers,
                        payload=payload,
                        cooldown_seconds=cooldown,
                        sleep_fn=sleep_fn,
                        emit=emit,
                        case_id=case.id,
                    )
                    if outcome != RATE_LIMIT:
                        break
                    if rate_attempt >= MAX_RATE_LIMIT_RETRIES:
                        _flush_connect_errors()
                        emit(
                            f"ERROR: rate or daily quota exhausted; "
                            f"resume later with the same command ({case.id}: HTTP 429)."
                        )
                        return 2
                    emit(
                        f"{case.id}: HTTP 429; pausing "
                        f"{rate_limit_pause:g}s before retry "
                        f"{rate_attempt + 1}/{MAX_RATE_LIMIT_RETRIES}"
                    )
                    sleep_fn(rate_limit_pause)

                if outcome == ABORT:
                    _flush_connect_errors()
                    emit(f"ERROR: HTTP 401 from gateway; aborting run {run_id}. Check GATEWAY_API_KEY.")
                    return 2

                if outcome != OK or response is None:
                    is_connect_error = error.startswith(CONNECT_ERROR_PREFIX)
                    if is_connect_error:
                        consecutive_connect_errors += 1
                        buffered_connect_errors.append((case, error))
                        if consecutive_connect_errors >= MAX_CONSECUTIVE_CONNECT_ERRORS:
                            buffered_connect_errors.clear()
                            emit(
                                f"ERROR: gateway unreachable "
                                f"({MAX_CONSECUTIVE_CONNECT_ERRORS} consecutive connection errors); "
                                f"stopping run {run_id}. Fix the gateway and resume with the same command."
                            )
                            return 2
                    else:
                        _flush_connect_errors()
                        consecutive_connect_errors = 0
                        _save_infra_error(repository, run_id=run_id, case=case, strategy=args.strategy, reason=error)
                        emit(f"{case.id}: ERROR ({error})")
                else:
                    _flush_connect_errors()
                    consecutive_connect_errors = 0
                    try:
                        chat = ChatResponse.model_validate(response.json())
                    except (ValueError, ValidationError, TypeError):
                        _save_infra_error(repository, run_id=run_id, case=case, strategy=args.strategy, reason="invalid gateway response")
                        emit(f"{case.id}: ERROR (invalid gateway response)")
                    else:
                        rule_result = score_rules(case, chat.answer, chat.tool_calls)
                        judge_result = None
                        if needs_judge(case, rule_result):
                            judge_args = {
                                "request_id": chat.request_id,
                                "settings": settings,
                                "repository": repository,
                                "prices": prices,
                                "eval_run_id": run_id,
                            }
                            if judge_fn is run_judge:
                                if judge_call is None:
                                    judge_call = _gemini_judge_call(settings)
                                judge_result = judge_fn(
                                    case,
                                    chat.answer,
                                    judge_call,
                                    **judge_args,
                                )
                            else:
                                # Preserve injected fake judge_fn support for offline tests.
                                judge_result = judge_fn(case, chat.answer, **judge_args)
                        status = final_status(case, rule_result, judge_result)
                        reason = _failure_reason(rule_result, judge_result, chat.reason)
                        repository.save_result(
                            run_id=run_id,
                            test_case_id=case.id,
                            strategy=args.strategy,
                            category=case.category,
                            expected_category=case.expected_category,
                            rule_passed=rule_result.passed,
                            required_fact_score=rule_result.required_fact_score,
                            final_status=status,
                            request_id=chat.request_id,
                            router_category=chat.category,
                            tool_correct=rule_result.tool_correct,
                            args_correct=rule_result.args_correct,
                            judge_verdict=getattr(judge_result, "verdict", None),
                            judge_score=getattr(judge_result, "score", None),
                            reason=reason[:500],
                            answer_excerpt=chat.answer[:1000],
                        )
                        emit(f"{case.id}: {status}")

                if index < len(pending) - 1:
                    sleep_fn(pace)
        except KeyboardInterrupt:
            _flush_connect_errors()
            interrupted = True
            emit("interrupted, resume with the same command")
            return 130

        _flush_connect_errors()
        saved_ids = {row["test_case_id"] for row in repository.results_for_run(run_id)}
        selected_ids = {case.id for case in cases}
        remaining_errors = [
            row["test_case_id"]
            for row in repository.results_for_run(run_id)
            if row["final_status"] == "ERROR"
        ]
        if selected_ids <= saved_ids and not remaining_errors:
            finished = now_fn()
            repository.complete_run(run_id, completed_at=finished)
            meta["finished_at"] = finished
            write_json(meta_path(run_id, out_dir), meta)
            emit(f"Completed {run_id}: {len(saved_ids)} results saved.")
        else:
            emit(
                f"Run {run_id} is incomplete: {len(saved_ids)} results saved; "
                f"{len(remaining_errors)} ERROR cases remain "
                f"({', '.join(remaining_errors) or 'none'}); not completed."
            )
            retry_cmd = (
                f".\\.venv\\Scripts\\python -m eval.run_eval --dataset {dataset_path} "
                f"--strategy {args.strategy} --run-name {args.run_name} --yes --retry-errors"
            )
            emit(f"Retry ERROR cases with: {retry_cmd}")
        return 0
    finally:
        if own_client:
            client.close()
        # interrupted is intentionally unused: Ctrl+C returns before completion.
        _ = interrupted


if __name__ == "__main__":
    sys.exit(run())
