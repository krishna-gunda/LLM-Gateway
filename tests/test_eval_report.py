"""Offline report tests with hand-computed SQLite fixtures."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.database.connection import create_db_engine, resolve_database_url
from app.database.repository import Repository
from app.evaluation.stats import wilson_interval
from eval import report
from eval._common import SCORING_FILES, sha256_files

DATA_SHA = "a" * 64
CLASSIFIER_SHA = "c" * 64
PRICES_SHA = "p" * 64
CAUTION = report.CAUTION
ROUTER_NOTE = report.ROUTER_NOTE


def _settings(tmp_path: Path) -> SimpleNamespace:
    prices = tmp_path / "prices.json"
    prices.write_text(
        json.dumps(
            {
                "m-simple": {"input_per_1m": 1.0, "output_per_1m": 2.0},
                "m-complex": {"input_per_1m": 4.0, "output_per_1m": 8.0},
                "m-judge": {"input_per_1m": 1.0, "output_per_1m": 1.0},
            }
        ),
        encoding="utf-8",
    )
    return SimpleNamespace(prices_path=str(prices), model_judge="m-judge")


def _repository() -> Repository:
    repository = Repository(create_db_engine(resolve_database_url(os.environ["DATABASE_URL"])))
    repository.create_tables()
    return repository


def _write_meta(
    results_dir: Path,
    run_id: str,
    strategy: str,
    *,
    dataset_sha: str = DATA_SHA,
    classifier_sha: str = CLASSIFIER_SHA,
    prices_sha: str = PRICES_SHA,
    scoring_sha: str | None = None,
    judge_model: str = "m-judge",
) -> None:
    payload = {
        "run_id": run_id,
        "strategy": strategy,
        "dataset_path": "eval/test.json",
        "dataset_sha256": dataset_sha,
        "started_at": "2026-12-20T00:00:00.000+00:00",
        "finished_at": "2026-12-20T00:01:00.000+00:00",
        "git_commit": "abc123",
        "MODEL_SIMPLE": "m-simple" if judge_model != "m-simple" else "m-simple",
        "MODEL_MEDIUM": "m-medium",
        "MODEL_COMPLEX": "m-complex",
        "MODEL_JUDGE": judge_model,
        "classifier_sha256": classifier_sha,
        "prices_sha256": prices_sha,
        "scoring_sha256": scoring_sha if scoring_sha is not None else sha256_files(SCORING_FILES),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{run_id}.meta.json").write_text(json.dumps(payload), encoding="utf-8")


def _specs() -> list[dict[str, Any]]:
    return [
        {
            "case_id": "A001",
            "category": "simple",
            "expected_category": "simple",
            "router_category": "simple",
            "status": "PASS",
            "latency": 10.0,
            "tool_correct": None,
            "args_correct": None,
        },
        {
            "case_id": "A002",
            "category": "medium",
            "expected_category": "medium",
            "router_category": "complex",
            "status": "FAIL",
            "human_status": "PASS",
            "latency": 20.0,
            "tool_correct": None,
            "args_correct": None,
        },
        {
            "case_id": "A003",
            "category": "complex",
            "expected_category": "complex",
            "router_category": "complex",
            "status": "NEEDS_REVIEW",
            "judge_verdict": "NEEDS_REVIEW",
            "latency": 30.0,
            "tool_correct": None,
            "args_correct": None,
        },
        {
            "case_id": "A004",
            "category": "agent",
            "expected_category": "complex",
            "router_category": "complex",
            "status": "PASS",
            "latency": 40.0,
            "tool_correct": True,
            "args_correct": False,
        },
        {
            "case_id": "A005",
            "category": "complex",
            "expected_category": "complex",
            "router_category": "complex",
            "status": "ERROR",
            "latency": 50.0,
            "tool_correct": None,
            "args_correct": None,
        },
    ]


def _create_run(
    repository: Repository,
    run_id: str,
    strategy: str,
    specs: list[dict[str, Any]],
    *,
    unpriced_model: str | None = None,
    complete: bool = True,
) -> None:
    repository.create_run(
        run_id=run_id,
        strategy=strategy,
        dataset_name="eval/test.json",
        dataset_sha256=DATA_SHA,
        planned_cases=len(specs),
    )
    model = "m-complex" if strategy == "strong" else "m-simple"
    for spec in specs:
        request_id = f"{run_id}-{spec['case_id']}"
        repository.save_result(
            run_id=run_id,
            test_case_id=spec["case_id"],
            strategy=strategy,
            category=spec["category"],
            expected_category=spec["expected_category"],
            rule_passed=spec["status"] != "FAIL",
            required_fact_score=1.0 if spec["status"] != "FAIL" else 0.5,
            final_status=spec["status"],
            request_id=request_id,
            router_category=spec["router_category"],
            tool_correct=spec["tool_correct"],
            args_correct=spec["args_correct"],
            judge_verdict=spec.get("judge_verdict") if strategy == "auto" else None,
            judge_score=0.5 if spec.get("judge_verdict") else None,
            reason="rule reason",
            answer_excerpt="answer excerpt",
        )
        if spec.get("human_status") and strategy == "auto":
            repository.set_human_status(run_id, spec["case_id"], spec["human_status"], "reviewed")
        calls: list[dict[str, Any]] = []
        if spec["status"] != "ERROR":
            missing = unpriced_model is not None
            calls.append(
                {
                    "request_id": request_id,
                    "created_at": "2026-12-20T00:00:00.000+00:00",
                    "purpose": "answer",
                    "model": unpriced_model or model,
                    "attempt": 1,
                    "status": "ok",
                    "error_type": None,
                    "latency_ms": spec["latency"],
                    "input_tokens": 1_000_000,
                    "output_tokens": 1_000_000,
                    "estimated_cost": None if missing else 0.0,
                    "price_missing": bool(missing),
                    "eval_run_id": run_id,
                }
            )
            if spec.get("judge_verdict") and strategy == "auto":
                calls.append(
                    {
                        "request_id": request_id,
                        "created_at": "2026-12-20T00:00:00.000+00:00",
                        "purpose": "judge",
                        "model": "m-judge",
                        "attempt": 1,
                        "status": "ok",
                        "error_type": None,
                        "latency_ms": 5.0,
                        "input_tokens": 1_000_000,
                        "output_tokens": 1_000_000,
                        "estimated_cost": 0.0,
                        "price_missing": False,
                        "eval_run_id": run_id,
                    }
                )
        repository.record_request(
            request={
                "request_id": request_id,
                "created_at": "2026-12-20T00:00:00.000+00:00",
                "strategy": strategy,
                "question": spec["case_id"],
                "response": "answer excerpt",
                "category": spec["category"],
                "route_reason": "router reason",
                "final_model": model,
                "status": 200 if spec["status"] != "ERROR" else 500,
                "latency_ms": spec["latency"],
                "fallback_used": 0,
                "cache_hit": 0,
                "eval_run_id": run_id,
            },
            llm_calls=calls,
            tool_executions=[],
        )
    if complete:
        repository.complete_run(run_id, completed_at="2026-12-20T00:01:00.000+00:00")


def _run_ids(strategy: str) -> str:
    return f"phase7b-{strategy}"


def test_report_hand_computed_metrics(tmp_path):
    repository = _repository()
    specs = _specs()
    for strategy in ("auto", "cheap", "strong"):
        _write_meta(tmp_path, _run_ids(strategy), strategy)
        _create_run(repository, _run_ids(strategy), strategy, specs)
    out = tmp_path / "comparison.md"

    # _specs() deliberately includes ERROR case A005; Phase 7c requires --allow-incomplete.
    code = report.main(
        ["--runs", ",".join(_run_ids(s) for s in ("auto", "cheap", "strong")), "--allow-incomplete", "--out", str(out)],
        repository=repository,
        settings=_settings(tmp_path),
        results_dir=tmp_path,
        emit=lambda _: None,
    )

    assert code == 0
    text = out.read_text(encoding="utf-8")
    bounds = wilson_interval(3, 4)
    interval = f"{bounds[0] * 100:.1f}%–{bounds[1] * 100:.1f}%"
    assert "Report status: INCOMPLETE" in text
    assert f"| phase7b-auto | auto | 5 | 3 | 0 | 1 | 1 | 75.0% | {interval} | 100.0% | 1 |" in text
    assert "| phase7b-auto | complex | 2 | 0 | 0 | 1 | 1 | 0.0% |" in text
    assert "100.0% (n=1)" in text
    assert "0.0% (n=1)" in text
    assert "| phase7b-auto | 5 | 30.0 | 10.0 | 50.0 | 30.0 | 50.0 |" in text
    assert "| phase7b-auto | ANSWER | 4 | 4000000 | 4000000 | 12.000000 |" in text
    assert "| phase7b-auto | JUDGE | 1 | 1000000 | 1000000 | 2.000000 |" in text
    assert "| phase7b-auto | TOTAL | 5 | 5000000 | 5000000 | 14.000000 |" in text
    assert "| phase7b-auto | 4.666667 |" in text
    assert "Router accuracy: 80.0% (n=5)" in text
    assert "Model distribution: m-simple=5" in text
    assert "- simple: 1 | 0 | 0" in text
    assert "- medium: 0 | 0 | 1" in text
    assert "- complex: 0 | 0 | 3" in text
    assert "both pass=2, only auto passes=1, only strong passes=0, both fail=1" in text
    assert "cost reduction=70.8%; pass-rate difference=25.0 percentage points" in text
    assert "cost reduction=75.0%; pass-rate difference=0.0 percentage points" in text
    assert (
        "Classifier rules were tuned on dev.json, so dev accuracy is not an estimate; "
        "the test.json figure is the held-out result." in text
    )
    assert ROUTER_NOTE in text
    assert CAUTION in text
    lowered = text.casefold()
    for phrase in ("saving", "significant", "no quality loss", "worth it"):
        assert phrase not in lowered

    csv_path = tmp_path / "per_case.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 15
    override = next(row for row in rows if row["run_id"] == "phase7b-auto" and row["case_id"] == "A002")
    assert override["status"] == "PASS"
    assert override["human_status"] == "PASS"


def test_report_refuses_different_dataset_hashes(tmp_path):
    repository = _repository()
    for strategy in ("auto", "strong"):
        _write_meta(
            tmp_path,
            _run_ids(strategy),
            strategy,
            dataset_sha=DATA_SHA if strategy == "auto" else "b" * 64,
        )
        _create_run(repository, _run_ids(strategy), strategy, _specs()[:1])

    with pytest.raises(ValueError, match="dataset_sha256"):
        report.build_report(
            [_run_ids("auto"), _run_ids("strong")],
            repository=repository,
            settings=_settings(tmp_path),
            results_dir=tmp_path,
        )


def test_report_refuses_and_labels_incomplete_runs(tmp_path):
    repository = _repository()
    for strategy in ("auto", "strong"):
        _write_meta(tmp_path, _run_ids(strategy), strategy)
        _create_run(repository, _run_ids(strategy), strategy, _specs()[:1], complete=False)

    with pytest.raises(ValueError, match="incomplete"):
        report.build_report(
            [_run_ids("auto"), _run_ids("strong")],
            repository=repository,
            settings=_settings(tmp_path),
            results_dir=tmp_path,
        )

    text = report.build_report(
        [_run_ids("auto"), _run_ids("strong")],
        repository=repository,
        settings=_settings(tmp_path),
        results_dir=tmp_path,
        allow_incomplete=True,
    )
    assert "Report status: INCOMPLETE" in text


def test_report_config_mismatch_requires_flag_and_labels_report(tmp_path):
    repository = _repository()
    _write_meta(tmp_path, _run_ids("auto"), "auto")
    _write_meta(tmp_path, _run_ids("strong"), "strong", classifier_sha="d" * 64)
    _create_run(repository, _run_ids("auto"), "auto", _specs()[:1])
    _create_run(repository, _run_ids("strong"), "strong", _specs()[:1])

    with pytest.raises(ValueError, match="allow-config-mismatch"):
        report.build_report(
            [_run_ids("auto"), _run_ids("strong")],
            repository=repository,
            settings=_settings(tmp_path),
            results_dir=tmp_path,
        )
    text = report.build_report(
        [_run_ids("auto"), _run_ids("strong")],
        repository=repository,
        settings=_settings(tmp_path),
        results_dir=tmp_path,
        allow_config_mismatch=True,
    )
    assert "Report status: MISMATCHED" in text


def test_report_warns_when_judge_is_tested_model(tmp_path):
    repository = _repository()
    _write_meta(tmp_path, _run_ids("auto"), "auto", judge_model="m-simple")
    _create_run(repository, _run_ids("auto"), "auto", _specs()[:1])

    text = report.build_report(
        [_run_ids("auto")],
        repository=repository,
        settings=_settings(tmp_path),
        results_dir=tmp_path,
    )
    assert "WARNING: MODEL_JUDGE is also a tested model in phase7b-auto" in text


def test_report_missing_price_propagates_to_derived_costs(tmp_path):
    repository = _repository()
    specs = _specs()[:1]
    _write_meta(tmp_path, _run_ids("auto"), "auto")
    _write_meta(tmp_path, _run_ids("strong"), "strong")
    _create_run(repository, _run_ids("auto"), "auto", specs, unpriced_model="m-unpriced")
    _create_run(repository, _run_ids("strong"), "strong", specs)

    text = report.build_report(
        [_run_ids("auto"), _run_ids("strong")],
        repository=repository,
        settings=_settings(tmp_path),
        results_dir=tmp_path,
    )
    assert "N/A (missing prices for: m-unpriced)" in text
    assert "cost reduction=N/A (missing prices)" in text
    assert "pass-rate difference=N/A (missing prices)" in text
    assert "Cost per passed case" in text
    assert "| phase7b-auto | N/A (missing prices) |" in text


def test_report_refuses_stale_scoring_hash(tmp_path):
    repository = _repository()
    _write_meta(tmp_path, _run_ids("auto"), "auto", scoring_sha="0" * 64)
    _create_run(repository, _run_ids("auto"), "auto", _specs()[:1])

    with pytest.raises(ValueError, match="allow-config-mismatch"):
        report.build_report(
            [_run_ids("auto")],
            repository=repository,
            settings=_settings(tmp_path),
            results_dir=tmp_path,
        )
    text = report.build_report(
        [_run_ids("auto")],
        repository=repository,
        settings=_settings(tmp_path),
        results_dir=tmp_path,
        allow_config_mismatch=True,
    )
    assert "Report status: MISMATCHED" in text


def test_report_refuses_legacy_meta_without_scoring_hash(tmp_path):
    repository = _repository()
    run_id = _run_ids("auto")
    _write_meta(tmp_path, run_id, "auto")
    meta_path = tmp_path / f"{run_id}.meta.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload.pop("scoring_sha256")
    meta_path.write_text(json.dumps(payload), encoding="utf-8")
    _create_run(repository, run_id, "auto", _specs()[:1])

    with pytest.raises(ValueError, match="allow-config-mismatch"):
        report.build_report(
            [run_id],
            repository=repository,
            settings=_settings(tmp_path),
            results_dir=tmp_path,
        )


def test_report_refuses_error_cases_by_default(tmp_path):
    repository = _repository()
    error_spec = _specs()[4]  # A005 has final_status=ERROR
    _write_meta(tmp_path, _run_ids("auto"), "auto")
    _create_run(repository, _run_ids("auto"), "auto", [error_spec])

    with pytest.raises(ValueError, match="incomplete"):
        report.build_report(
            [_run_ids("auto")],
            repository=repository,
            settings=_settings(tmp_path),
            results_dir=tmp_path,
        )
    text = report.build_report(
        [_run_ids("auto")],
        repository=repository,
        settings=_settings(tmp_path),
        results_dir=tmp_path,
        allow_incomplete=True,
    )
    assert "Report status: INCOMPLETE" in text


def test_report_excludes_unlinked_requests_and_lists_them_separately(tmp_path):
    repository = _repository()
    run_id = _run_ids("auto")
    _write_meta(tmp_path, run_id, "auto")
    _create_run(repository, run_id, "auto", _specs()[:1])
    repository.record_request(
        request={
            "request_id": "extra-retry-req",
            "created_at": "2026-12-20T00:00:00.000+00:00",
            "strategy": "auto",
            "question": "A001",
            "response": "retry failed",
            "category": "simple",
            "route_reason": "router reason",
            "final_model": "m-simple",
            "status": 503,
            "latency_ms": 999.0,
            "fallback_used": 0,
            "cache_hit": 0,
            "eval_run_id": run_id,
        },
        llm_calls=[
            {
                "request_id": "extra-retry-req",
                "created_at": "2026-12-20T00:00:00.000+00:00",
                "purpose": "answer",
                "model": "m-simple",
                "attempt": 1,
                "status": "ok",
                "error_type": None,
                "latency_ms": 999.0,
                "input_tokens": 5_000_000,
                "output_tokens": 0,
                "estimated_cost": 5.0,
                "price_missing": False,
                "eval_run_id": run_id,
            }
        ],
        tool_executions=[],
    )

    text = report.build_report(
        [run_id],
        repository=repository,
        settings=_settings(tmp_path),
        results_dir=tmp_path,
    )
    # Only the linked request contributes to main latency/cost totals.
    assert "| phase7b-auto | 1 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 |" in text
    assert "| phase7b-auto | ANSWER | 1 | 1000000 | 1000000 | 3.000000 |" in text
    assert "Retried or failed attempts (phase7b-auto): 1 requests, cost 5.000000" in text


def test_report_zero_baseline_cost_and_notional_flag_are_na(tmp_path):
    prices = tmp_path / "prices.json"
    zero_prices = {
        "notional": False,
        "m-simple": {"input_per_1m": 0.0, "output_per_1m": 0.0},
        "m-complex": {"input_per_1m": 0.0, "output_per_1m": 0.0},
        "m-judge": {"input_per_1m": 0.0, "output_per_1m": 0.0},
    }
    prices.write_text(json.dumps(zero_prices), encoding="utf-8")
    settings = SimpleNamespace(prices_path=str(prices), model_judge="m-judge")
    repository = _repository()
    specs = _specs()[:1]
    for strategy in ("auto", "cheap", "strong"):
        _write_meta(tmp_path, _run_ids(strategy), strategy)
        _create_run(repository, _run_ids(strategy), strategy, specs)

    text = report.build_report(
        [_run_ids(s) for s in ("auto", "cheap", "strong")],
        repository=repository,
        settings=settings,
        results_dir=tmp_path,
    )
    assert (
        "Prices in prices.json are NOTIONAL paid-tier list prices for comparison only "
        "if the file says so, otherwise zero" in text
    )
    assert "Prices notional: False" in text
    assert "cost reduction=N/A (zero baseline cost); pass-rate difference=N/A (cost comparison unavailable)" in text

    prices.write_text(json.dumps({**zero_prices, "notional": True}), encoding="utf-8")
    text = report.build_report(
        [_run_ids(s) for s in ("auto", "cheap", "strong")],
        repository=repository,
        settings=settings,
        results_dir=tmp_path,
    )
    assert "Prices notional: True" in text
