"""Offline end-to-end runner tests with a mocked HTTP gateway and judge."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app.core.providers import ProviderResult
from app.database.connection import create_db_engine, resolve_database_url
from app.database.models import LlmCallRow
from app.database.repository import Repository
from sqlalchemy import select
from sqlalchemy.orm import Session
from eval import run_eval
from eval._common import get_eval_run, make_meta, sha256_file, sha256_files, write_json

API_KEY = "UNIT_TEST_API_KEY"

CASES = [
    {
        "id": "C001",
        "question": "Q-C001",
        "category": "simple",
        "expected_category": "simple",
        "expected_answer": "alpha",
        "required_facts": [["alpha"]],
        "forbidden_phrases": [],
        "use_agent": False,
        "expected_tool": None,
        "expected_args": None,
        "judge": False,
        "criteria": "Must say alpha.",
    },
    {
        "id": "C002",
        "question": "Q-C002",
        "category": "medium",
        "expected_category": "medium",
        "expected_answer": "beta",
        "required_facts": [["beta"]],
        "forbidden_phrases": [],
        "use_agent": False,
        "expected_tool": None,
        "expected_args": None,
        "judge": True,
        "criteria": "Must say beta.",
    },
    {
        "id": "C003",
        "question": "Q-C003",
        "category": "agent",
        "expected_category": "complex",
        "expected_answer": "gamma",
        "required_facts": [["gamma"]],
        "forbidden_phrases": [],
        "use_agent": True,
        "expected_tool": "knowledge_lookup",
        "expected_args": {"topic": "sqlite"},
        "judge": False,
        "criteria": "Must say gamma.",
    },
]

ANSWERS = {"Q-C001": "alpha", "Q-C002": "beta", "Q-C003": "gamma"}


def _write_dataset(tmp_path: Path, cases: list[dict] | None = None) -> Path:
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(cases or CASES), encoding="utf-8")
    return path


def _settings(tmp_path: Path) -> SimpleNamespace:
    prices = tmp_path / "prices.json"
    prices.write_text("{}", encoding="utf-8")
    return SimpleNamespace(
        gateway_api_key=API_KEY,
        gemini_api_key="",
        database_url=os.environ["DATABASE_URL"],
        prices_path=str(prices),
        model_simple="m-simple",
        model_medium="m-medium",
        model_complex="m-complex",
        model_judge="m-judge",
        rate_limit_per_minute=20,
        request_timeout=5.0,
        max_output_tokens=2048,
    )


def _repository() -> Repository:
    repository = Repository(create_db_engine(resolve_database_url(os.environ["DATABASE_URL"])))
    repository.create_tables()
    return repository


def _chat_payload(question: str, *, answer: str | None = None, wrong_tool: bool = False) -> dict:
    answer = ANSWERS[question] if answer is None else answer
    tool_calls = []
    if question == "Q-C003":
        tool_calls = [
            {
                "name": "wrong_tool" if wrong_tool else "knowledge_lookup",
                "arguments": {"topic": "sqlite"},
                "status": "ok",
            }
        ]
    return {
        "request_id": f"req-{question}",
        "answer": answer,
        "model": "m-simple",
        "category": "simple" if question == "Q-C001" else "medium",
        "reason": "router reason",
        "latency_ms": 12.5,
        "estimated_cost": 0.0,
        "price_missing": False,
        "input_tokens": 4,
        "output_tokens": 3,
        "retry_count": 0,
        "fallback_used": False,
        "cache_hit": False,
        "tool_calls": tool_calls,
    }


def _handler(
    calls: list[dict],
    *,
    overrides: dict[str, list[int] | int] | None = None,
    health_status: int = 200,
    abort_at: int | None = None,
) -> Any:
    overrides = overrides or {}
    chat_counts: dict[str, int] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append({"method": request.method, "url": str(request.url), "headers": dict(request.headers)})
        if request.url.path == "/health":
            return httpx.Response(health_status, json={"ok": health_status < 400})
        if request.url.path != "/chat":
            return httpx.Response(404, json={"detail": "not found"})

        question = json.loads(request.content)["question"]
        chat_counts[question] = chat_counts.get(question, 0) + 1
        count = chat_counts[question]
        rule = overrides.get(question)
        if abort_at is not None and sum(chat_counts.values()) == abort_at:
            return httpx.Response(401, json={"detail": "unauthorized"})
        if isinstance(rule, int):
            return httpx.Response(rule, json={"detail": "forced"})
        if isinstance(rule, dict):
            return httpx.Response(200, json=rule)
        if isinstance(rule, list) and count <= len(rule):
            status = rule[count - 1]
            if status == "timeout":
                raise httpx.TimeoutException("forced timeout", request=request)
            if status == "connect_error":
                raise httpx.ConnectError("forced connect error", request=request)
            if int(status) == 200:
                return httpx.Response(200, json=_chat_payload(question))
            return httpx.Response(int(status), json={"detail": "forced"})
        return httpx.Response(200, json=_chat_payload(question))

    return handle


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _judge(recorder: list[dict]) -> Any:
    def judge_fn(case: Any, answer: str, **kwargs: Any) -> Any:
        recorder.append({"case": case, "answer": answer, **kwargs})
        return SimpleNamespace(
            score=1.0,
            verdict="PASS",
            reason="judge approved",
            missing_facts=[],
            unsupported_claims=[],
            valid=True,
        )

    return judge_fn


def _base_args(dataset: Path) -> list[str]:
    return [
        "--dataset",
        str(dataset),
        "--strategy",
        "auto",
        "--run-name",
        "phase7b",
        "--pace-seconds",
        "0",
        "--cooldown-seconds",
        "0",
        "--yes",
    ]


def test_judge_enabled_case_uses_real_judge_contract_without_typeerror(tmp_path, monkeypatch):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    settings.gemini_api_key = "fake-gemini-key"
    settings.max_retries = 0
    settings.backoff_base_seconds = 0.01
    settings.backoff_max_seconds = 0.02
    settings.total_deadline_seconds = 60.0
    # Real judge() expects pydantic-like model_copy(); provide a minimal shim.
    base = vars(settings).copy()
    settings.model_copy = lambda update=None: SimpleNamespace(**{**base, **(update or {})})
    repository = _repository()
    calls: list[dict] = []
    provider_inits: list[dict] = []
    judge_calls: list[dict] = []

    class FakeGeminiProvider:
        def __init__(self, *, api_key, timeout_seconds, max_output_tokens):
            provider_inits.append(
                {
                    "api_key": api_key,
                    "timeout_seconds": timeout_seconds,
                    "max_output_tokens": max_output_tokens,
                }
            )

        def complete(self, model, messages):
            judge_calls.append({"model": model, "messages": messages})
            return ProviderResult(
                text='{"score":1.0,"verdict":"PASS","reason":"ok","missing_facts":[],"unsupported_claims":[]}',
                model=model,
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                latency_ms=1.0,
            )

    monkeypatch.setattr(run_eval, "GeminiProvider", FakeGeminiProvider)

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler(calls)),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    assert len(provider_inits) == 1
    assert len(judge_calls) == 1
    assert judge_calls[0]["model"] == "m-judge"
    assert "C002" in str(judge_calls[0]["messages"])

    results = {row["test_case_id"]: row for row in repository.results_for_run("phase7b-auto")}
    assert results["C002"]["final_status"] == "PASS"
    assert results["C002"]["judge_verdict"] == "PASS"

    engine = create_db_engine(resolve_database_url(os.environ["DATABASE_URL"]))
    try:
        with Session(engine) as session:
            judge_rows = session.scalars(
                select(LlmCallRow).where(
                    LlmCallRow.eval_run_id == "phase7b-auto",
                    LlmCallRow.purpose == "judge",
                )
            ).all()
    finally:
        engine.dispose()
    assert len(judge_rows) == 1
    assert judge_rows[0].status == "ok"
    assert judge_rows[0].model == "m-judge"


def test_runner_scores_cases_and_judges_once(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    calls: list[dict] = []
    judges: list[dict] = []
    sleeps: list[float] = []
    emitted: list[str] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler(calls)),
        judge_fn=_judge(judges),
        sleep_fn=sleeps.append,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    results = {row["test_case_id"]: row for row in repository.results_for_run("phase7b-auto")}
    assert set(results) == {"C001", "C002", "C003"}
    assert all(row["final_status"] == "PASS" for row in results.values())
    assert results["C002"]["judge_verdict"] == "PASS"
    assert results["C002"]["request_id"] == "req-Q-C002"
    assert results["C003"]["tool_correct"] is True
    assert results["C003"]["args_correct"] is True
    assert len(judges) == 1
    assert judges[0]["case"].id == "C002"
    assert judges[0]["answer"] == "beta"
    assert judges[0]["request_id"] == "req-Q-C002"
    assert judges[0]["eval_run_id"] == "phase7b-auto"
    assert "call" not in judges[0]
    assert sleeps == [0.0, 0.0]

    chat_headers = [call["headers"] for call in calls if call["url"].endswith("/chat")]
    assert len(chat_headers) == 3
    for headers in chat_headers:
        assert headers["x-api-key"] == API_KEY
        assert headers["x-eval-run-id"] == "phase7b-auto"
    text = "\n".join(emitted)
    assert API_KEY not in text
    assert "m-judge" in text


def test_hard_rule_failure_never_calls_judge(tmp_path):
    # Phase 7c policy: missing required facts go to the judge for judge=true cases,
    # but hard rule failures (forbidden phrases, wrong tool/args) still bypass it.
    cases = json.loads(json.dumps(CASES))
    cases[1]["forbidden_phrases"] = ["wrong"]
    dataset = _write_dataset(tmp_path, cases)
    settings = _settings(tmp_path)
    repository = _repository()
    judges: list[dict] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([], overrides={"Q-C002": _chat_payload("Q-C002", answer="wrong")})),
        judge_fn=_judge(judges),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    assert judges == []
    result = next(row for row in repository.results_for_run("phase7b-auto") if row["test_case_id"] == "C002")
    assert result["final_status"] == "FAIL"
    assert result["rule_passed"] is False
    assert "forbidden phrase" in result["reason"]


def test_judge_decides_when_required_facts_are_missing(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    judges: list[dict] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([], overrides={"Q-C002": _chat_payload("Q-C002", answer="wrong")})),
        judge_fn=_judge(judges),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    assert len(judges) == 1
    assert judges[0]["case"].id == "C002"
    result = next(row for row in repository.results_for_run("phase7b-auto") if row["test_case_id"] == "C002")
    assert result["final_status"] == "PASS"
    assert result["required_fact_score"] == 0.0
    assert result["judge_verdict"] == "PASS"


def test_resume_skips_completed_cases(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    repository.save_result(
        run_id="phase7b-auto",
        test_case_id="C001",
        strategy="auto",
        category="simple",
        expected_category="simple",
        rule_passed=True,
        required_fact_score=1.0,
        final_status="PASS",
    )
    calls: list[dict] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler(calls)),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    chats = [call for call in calls if call["url"].endswith("/chat")]
    assert len(chats) == 2
    assert len(repository.results_for_run("phase7b-auto")) == 3


def test_existing_run_with_stale_scoring_metadata_is_rejected(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    dataset_sha = hashlib.sha256(dataset.read_bytes()).hexdigest()
    repository.create_run(
        run_id="phase7b-auto",
        strategy="auto",
        dataset_name=str(dataset),
        dataset_sha256=dataset_sha,
        planned_cases=len(CASES),
    )
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "phase7b-auto.meta.json").write_text(
        json.dumps({"dataset_sha256": dataset_sha}),
        encoding="utf-8",
    )
    calls: list[dict] = []
    emitted: list[str] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler(calls)),
        sleep_fn=lambda _: None,
        emit=emitted.append,
        results_dir=results_dir,
        price_file=settings.prices_path,
    )

    assert code == 2
    assert calls == []
    assert any("missing or mismatched metadata hashes" in line for line in emitted)


def test_existing_run_with_different_dataset_is_rejected(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    repository.create_run(
        run_id="phase7b-auto",
        strategy="auto",
        dataset_name=str(dataset),
        dataset_sha256="0" * 64,
        planned_cases=len(CASES),
    )
    calls: list[dict] = []
    emitted: list[str] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler(calls)),
        sleep_fn=lambda _: None,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 2
    assert calls == []
    assert any("different dataset_sha256" in line for line in emitted)


def test_429_then_success_after_cooldown(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_RATE_LIMIT_PAUSE_SECONDS", "12.5")
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    sleeps: list[float] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([], overrides={"Q-C001": [429, 200]})),
        judge_fn=_judge([]),
        sleep_fn=sleeps.append,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    # 12.5s quota pause before retrying the 429 case, then normal cooldown/pace.
    assert sleeps == [12.5, 0.0, 0.0]
    result = next(row for row in repository.results_for_run("phase7b-auto") if row["test_case_id"] == "C001")
    assert result["final_status"] == "PASS"


def test_429_exhaustion_stops_without_saving_error_row(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_RATE_LIMIT_PAUSE_SECONDS", "60")
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    sleeps: list[float] = []
    calls: list[dict] = []
    emitted: list[str] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler(calls, overrides={"Q-C001": 429})),
        judge_fn=_judge([]),
        sleep_fn=sleeps.append,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 2
    assert len([call for call in calls if call["url"].endswith("/chat")]) == 1 + run_eval.MAX_RATE_LIMIT_RETRIES
    assert sleeps == [60.0, 60.0, 60.0]
    assert any("rate or daily quota exhausted; resume later with the same command" in line for line in emitted)
    assert repository.results_for_run("phase7b-auto") == []
    assert get_eval_run(repository, "phase7b-auto")["completed_at"] is None


def test_timeout_retries_once_then_marks_error(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    sleeps: list[float] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([], overrides={"Q-C001": ["timeout", "timeout"]})),
        judge_fn=_judge([]),
        sleep_fn=sleeps.append,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    result = next(row for row in repository.results_for_run("phase7b-auto") if row["test_case_id"] == "C001")
    assert result["final_status"] == "ERROR"
    assert "timeout" in result["reason"]
    assert sleeps == [0.0, 0.0, 0.0]


def test_reason_and_excerpt_are_capped(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()

    def long_judge(*_: Any, **__: Any) -> Any:
        return SimpleNamespace(
            score=1.0,
            verdict="PASS",
            reason="r" * 900,
            missing_facts=[],
            unsupported_claims=[],
            valid=True,
        )

    long_answer = "beta " + "x" * 1800
    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([], overrides={"Q-C002": _chat_payload("Q-C002", answer=long_answer)})),
        judge_fn=long_judge,
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    result = next(row for row in repository.results_for_run("phase7b-auto") if row["test_case_id"] == "C002")
    assert len(result["reason"]) == 500
    assert len(result["answer_excerpt"]) == 1000


def test_plan_warns_about_self_grading_and_low_pace(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    settings.model_judge = settings.model_simple
    settings.rate_limit_per_minute = 60
    emitted: list[str] = []

    code = run_eval.run(
        _base_args(dataset) + ["--dry-run", "--pace-seconds", "0.1"],
        settings=settings,
        repository=_repository(),
        client=_client(_handler([])),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    text = "\n".join(emitted)
    assert "MODEL_JUDGE" in text and "may grade itself" in text
    assert "below 60/RATE_LIMIT_PER_MINUTE" in text


def test_repeated_failure_becomes_error_and_run_continues(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    sleeps: list[float] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([], overrides={"Q-C001": 503})),
        judge_fn=_judge([]),
        sleep_fn=sleeps.append,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    results = {row["test_case_id"]: row["final_status"] for row in repository.results_for_run("phase7b-auto")}
    assert results["C001"] == "ERROR"
    assert results["C002"] == "PASS"
    assert results["C003"] == "PASS"
    # Phase 7c: a run containing ERROR cases is not marked complete.
    assert get_eval_run(repository, "phase7b-auto")["completed_at"] is None


def test_three_consecutive_connect_errors_stop_without_saving_those_cases(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    calls: list[dict] = []
    emitted: list[str] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler(calls, overrides={q: ["connect_error", "connect_error"] for q in ANSWERS})),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 2
    assert any("3 consecutive connection errors" in line and "gateway unreachable" in line for line in emitted)
    assert repository.results_for_run("phase7b-auto") == []
    assert get_eval_run(repository, "phase7b-auto")["completed_at"] is None


def test_non_consecutive_connect_errors_save_error_and_continue(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    emitted: list[str] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([], overrides={"Q-C001": ["connect_error", "connect_error"]})),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    results = {row["test_case_id"]: row["final_status"] for row in repository.results_for_run("phase7b-auto")}
    assert results == {"C001": "ERROR", "C002": "PASS", "C003": "PASS"}
    assert get_eval_run(repository, "phase7b-auto")["completed_at"] is None
    summary = "\n".join(emitted)
    assert "1 ERROR cases remain" in summary
    assert "--retry-errors" in summary


def test_retry_errors_reattempts_only_error_cases_and_completes(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    repository.save_result(
        run_id="phase7b-auto",
        test_case_id="C001",
        strategy="auto",
        category="simple",
        expected_category="simple",
        rule_passed=False,
        required_fact_score=0.0,
        final_status="ERROR",
        reason="HTTP 503",
    )
    for case_id, category in (("C002", "medium"), ("C003", "agent")):
        repository.save_result(
            run_id="phase7b-auto",
            test_case_id=case_id,
            strategy="auto",
            category=category,
            expected_category=category,
            rule_passed=True,
            required_fact_score=1.0,
            final_status="PASS",
        )
    calls: list[dict] = []

    code = run_eval.run(
        _base_args(dataset) + ["--retry-errors"],
        settings=settings,
        repository=repository,
        client=_client(_handler(calls)),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    chats = [call for call in calls if call["url"].endswith("/chat")]
    assert len(chats) == 1
    results = {row["test_case_id"]: row for row in repository.results_for_run("phase7b-auto")}
    assert set(results) == {"C001", "C002", "C003"}
    assert results["C001"]["final_status"] == "PASS"
    assert results["C001"]["reason"] != "HTTP 503"
    assert get_eval_run(repository, "phase7b-auto")["completed_at"] is not None


def test_error_outside_limit_prevents_run_completion(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    repository.create_run(
        run_id="phase7b-auto",
        strategy="auto",
        dataset_name=str(dataset),
        dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        planned_cases=1,
        started_at="2026-12-22T00:00:00.000+00:00",
    )
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    write_meta = make_meta(
        run_id="phase7b-auto",
        strategy="auto",
        dataset_path=dataset,
        dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        settings=settings,
        pace_seconds=0.0,
        cooldown_seconds=0.0,
        allow_changed_dataset=False,
        classifier_sha256=sha256_file(run_eval.CLASSIFIER_FILE),
        prices_sha256=sha256_file(settings.prices_path),
        scoring_sha256=sha256_files(run_eval.SCORING_FILES),
        started_at="2026-12-22T00:00:00.000+00:00",
    )
    write_json(results_dir / "phase7b-auto.meta.json", write_meta)
    repository.save_result(
        run_id="phase7b-auto",
        test_case_id="C002",
        strategy="auto",
        category="medium",
        expected_category="medium",
        rule_passed=False,
        required_fact_score=0.0,
        final_status="ERROR",
        reason="previous ERROR outside current limit",
    )

    code = run_eval.run(
        _base_args(dataset) + ["--limit", "1"],
        settings=settings,
        repository=repository,
        client=_client(_handler([])),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=results_dir,
        price_file=settings.prices_path,
    )

    assert code == 0
    assert get_eval_run(repository, "phase7b-auto")["completed_at"] is None


def test_401_aborts_immediately(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    emitted: list[str] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([], abort_at=1)),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 2
    assert repository.results_for_run("phase7b-auto") == []
    assert get_eval_run(repository, "phase7b-auto")["completed_at"] is None
    assert any("HTTP 401" in message for message in emitted)


def test_422_marks_error_and_continues(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([], overrides={"Q-C001": 422})),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 0
    results = {row["test_case_id"]: row["final_status"] for row in repository.results_for_run("phase7b-auto")}
    assert results["C001"] == "ERROR"
    assert results["C002"] == "PASS"


def test_confirmation_required_and_dry_run_make_no_calls(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    calls: list[dict] = []
    emitted: list[str] = []
    args = _base_args(dataset)
    args.remove("--yes")

    code = run_eval.run(
        args,
        settings=settings,
        repository=repository,
        client=_client(_handler(calls)),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        input_fn=lambda _: "n",
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )
    assert code == 1
    assert calls == []

    emitted.clear()
    code = run_eval.run(
        args + ["--dry-run"],
        settings=settings,
        repository=repository,
        client=_client(_handler(calls)),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )
    assert code == 0
    assert calls == []
    assert "models in use: m-simple, m-medium, m-complex, m-judge" in "\n".join(emitted)


def test_frozen_hash_refusal_and_override(tmp_path, monkeypatch):
    dataset = _write_dataset(tmp_path)
    (tmp_path / "dataset.sha256").write_text("0" * 64, encoding="utf-8")
    monkeypatch.setattr(run_eval, "TEST_DATASET", dataset)
    settings = _settings(tmp_path)

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=_repository(),
        client=_client(_handler([])),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )
    assert code == 2

    meta_dir = tmp_path / "results"
    code = run_eval.run(
        _base_args(dataset) + ["--allow-changed-dataset"],
        settings=settings,
        repository=_repository(),
        client=_client(_handler([])),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=meta_dir,
        price_file=settings.prices_path,
    )
    assert code == 0
    meta = json.loads((meta_dir / "phase7b-auto.meta.json").read_text(encoding="utf-8"))
    assert meta["allow_changed_dataset"] is True


def test_invalid_run_id_is_rejected_before_calls(tmp_path):
    dataset = _write_dataset(tmp_path)
    calls: list[dict] = []
    args = _base_args(dataset)
    args[args.index("phase7b")] = "bad run name"

    code = run_eval.run(
        args,
        settings=_settings(tmp_path),
        repository=_repository(),
        client=_client(_handler(calls)),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=tmp_path / "results",
        price_file=_settings(tmp_path).prices_path,
    )

    assert code == 2
    assert calls == []


def test_interruption_leaves_run_incomplete(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    repository = _repository()
    emitted: list[str] = []

    def interrupt_after_first(_: float) -> None:
        raise KeyboardInterrupt

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=repository,
        client=_client(_handler([])),
        judge_fn=_judge([]),
        sleep_fn=interrupt_after_first,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=settings.prices_path,
    )

    assert code == 130
    assert "interrupted, resume with the same command" in emitted
    assert len(repository.results_for_run("phase7b-auto")) == 1
    assert get_eval_run(repository, "phase7b-auto")["completed_at"] is None


def test_health_check_failure_aborts_before_chat(tmp_path):
    dataset = _write_dataset(tmp_path)
    calls: list[dict] = []
    emitted: list[str] = []

    code = run_eval.run(
        _base_args(dataset),
        settings=_settings(tmp_path),
        repository=_repository(),
        client=_client(_handler(calls, health_status=503)),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=emitted.append,
        results_dir=tmp_path / "results",
        price_file=_settings(tmp_path).prices_path,
    )

    assert code == 2
    assert all(call["url"].endswith("/health") for call in calls)
    assert any("health check" in message for message in emitted)


def test_meta_has_traceability_without_secrets(tmp_path):
    dataset = _write_dataset(tmp_path)
    settings = _settings(tmp_path)
    meta_dir = tmp_path / "results"
    monkeypatch_value = "0" * 64

    code = run_eval.run(
        _base_args(dataset),
        settings=settings,
        repository=_repository(),
        client=_client(_handler([])),
        judge_fn=_judge([]),
        sleep_fn=lambda _: None,
        emit=lambda _: None,
        results_dir=meta_dir,
        classifier_file=Path(run_eval.CLASSIFIER_FILE),
        price_file=settings.prices_path,
    )
    assert code == 0
    meta = json.loads((meta_dir / "phase7b-auto.meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == "phase7b-auto"
    assert meta["strategy"] == "auto"
    assert meta["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert meta["classifier_sha256"] == hashlib.sha256(Path(run_eval.CLASSIFIER_FILE).read_bytes()).hexdigest()
    assert meta["prices_sha256"] == hashlib.sha256(Path(settings.prices_path).read_bytes()).hexdigest()
    assert meta["scoring_sha256"] == sha256_files(run_eval.SCORING_FILES)
    assert meta["MODEL_SIMPLE"] == "m-simple"
    assert meta["MODEL_JUDGE"] == "m-judge"
    assert meta["allow_changed_dataset"] is False
    assert meta["finished_at"] is not None
    assert meta["git_commit"] != monkeypatch_value or meta["git_commit"] is None
    text = json.dumps(meta)
    assert API_KEY not in text
    assert "gemini" not in text.casefold()
