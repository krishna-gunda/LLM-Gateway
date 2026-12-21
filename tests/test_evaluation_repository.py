"""Offline repository tests for eval runs/results (Phase 7a)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from app.database.connection import create_db_engine
from app.database.repository import Repository

HASH = "a" * 64


@pytest.fixture
def repository():
    engine = create_db_engine(os.environ["DATABASE_URL"])
    repo = Repository(engine)
    repo.create_tables()
    yield repo
    engine.dispose()


def _run(repository, run_id: str = "run_1") -> dict:
    return repository.create_run(
        run_id=run_id,
        strategy="auto",
        dataset_name="test.json",
        dataset_sha256=HASH,
        planned_cases=2,
        started_at="2026-01-01T00:00:00.000+00:00",
    )


def _result(repository, case_id: str = "T001", **overrides) -> dict:
    data = {
        "run_id": "run_1",
        "test_case_id": case_id,
        "request_id": "REQ1",
        "strategy": "auto",
        "category": "simple",
        "expected_category": "simple",
        "router_category": "simple",
        "rule_passed": True,
        "required_fact_score": 1.0,
        "tool_correct": True,
        "args_correct": True,
        "judge_verdict": None,
        "judge_score": None,
        "final_status": "PASS",
        "reason": "ok",
        "answer_excerpt": "short answer",
    }
    data.update(overrides)
    return repository.save_result(**data)


def test_create_run_and_validation(repository):
    run = _run(repository)
    assert run["run_id"] == "run_1"
    assert run["planned_cases"] == 2
    assert run["completed_at"] is None

    with pytest.raises(ValueError, match="run_id must match"):
        repository.create_run(
            run_id="bad id",
            strategy="auto",
            dataset_name="test.json",
            dataset_sha256=HASH,
            planned_cases=1,
        )
    with pytest.raises(ValueError, match="64-character hex"):
        repository.create_run(
            run_id="run_bad_hash",
            strategy="auto",
            dataset_name="test.json",
            dataset_sha256="xyz",
            planned_cases=1,
        )


def test_save_result_is_an_upsert_and_caps_text(repository):
    _run(repository)
    first = _result(repository)
    assert first["final_status"] == "PASS"

    updated = _result(
        repository,
        final_status="FAIL",
        reason="x" * 600,
        answer_excerpt="y" * 1200,
    )
    assert updated["id"] == first["id"]
    assert updated["final_status"] == "FAIL"
    assert len(updated["reason"]) == 500
    assert len(updated["answer_excerpt"]) == 1000

    rows = repository.results_for_run("run_1")
    assert len(rows) == 1
    assert rows[0]["test_case_id"] == "T001"


def test_completed_case_ids(repository):
    _run(repository)
    assert repository.completed_case_ids("run_1") == []
    _result(repository, "T001")
    _result(repository, "T002", final_status="ERROR")
    assert repository.completed_case_ids("run_1") == ["T001", "T002"]


def test_human_status_and_complete_run(repository):
    _run(repository)
    _result(repository)
    updated = repository.set_human_status("run_1", "T001", "NEEDS_REVIEW", "look again")
    assert updated["human_status"] == "NEEDS_REVIEW"
    assert updated["human_note"] == "look again"

    with pytest.raises(ValueError, match="human_status must be one of"):
        repository.set_human_status("run_1", "T001", "MAYBE")
    with pytest.raises(ValueError, match="No eval result"):
        repository.set_human_status("run_1", "missing", "PASS")

    done = repository.complete_run("run_1", completed_at="2026-01-01T01:00:00.000+00:00")
    assert done["completed_at"] == "2026-01-01T01:00:00.000+00:00"
    with pytest.raises(ValueError, match="No eval run"):
        repository.complete_run("missing")


def test_unique_constraint_on_run_and_case(repository):
    _run(repository)
    _result(repository)
    db_path = Path(os.environ["DATABASE_URL"].removeprefix("sqlite:///"))
    connection = sqlite3.connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO eval_results
                    (run_id, test_case_id, strategy, category, expected_category,
                     rule_passed, required_fact_score, final_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("run_1", "T001", "auto", "simple", "simple", 1, 1.0, "PASS", "2026-01-01T00:00:00.000+00:00"),
            )
    finally:
        connection.close()


def test_record_llm_call_stores_safe_row(repository):
    call_id = repository.record_llm_call(
        {
            "request_id": "REQ1",
            "created_at": "2026-01-01T00:00:00.000+00:00",
            "purpose": "judge",
            "model": "judge-model",
            "attempt": 1,
            "status": "ok",
            "error_type": None,
            "latency_ms": 1.0,
            "input_tokens": 10,
            "output_tokens": 5,
            "estimated_cost": 0.00002,
            "price_missing": 0,
            "eval_run_id": None,
        }
    )
    assert call_id >= 1
    with pytest.raises(ValueError, match="Unknown llm_calls fields"):
        repository.record_llm_call({"unexpected": "value"})
