"""Offline tests for the human review CLI."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.database.connection import create_db_engine, resolve_database_url
from app.database.repository import Repository
from eval import review

RUN_ID = "review-auto"


def _repository() -> Repository:
    repository = Repository(create_db_engine(resolve_database_url(os.environ["DATABASE_URL"])))
    repository.create_tables()
    return repository


def _setup(repository: Repository) -> None:
    repository.create_run(
        run_id=RUN_ID,
        strategy="auto",
        dataset_name="eval/test.json",
        dataset_sha256="a" * 64,
        planned_cases=3,
    )
    for case_id, status in (("R001", "NEEDS_REVIEW"), ("R002", "FAIL"), ("R003", "NEEDS_REVIEW")):
        repository.save_result(
            run_id=RUN_ID,
            test_case_id=case_id,
            strategy="auto",
            category="medium",
            expected_category="medium",
            rule_passed=True,
            required_fact_score=1.0,
            final_status=status,
            reason=f"reason {case_id}",
            answer_excerpt=f"excerpt {case_id}",
        )
    repository.set_human_status(RUN_ID, "R003", "PASS", "already checked")
    repository.complete_run(RUN_ID)


def test_list_prints_only_effective_needs_review_cases():
    repository = _repository()
    _setup(repository)
    emitted: list[str] = []

    count = review.list_cases(RUN_ID, repository=repository, emit=emitted.append)

    assert count == 1
    assert emitted == ["R001 | reason R001 | excerpt R001"]


def test_set_status_updates_human_override():
    repository = _repository()
    _setup(repository)
    emitted: list[str] = []

    result = review.set_status(
        RUN_ID, "R001", "pass", "looks right", repository=repository, emit=emitted.append
    )

    assert result["human_status"] == "PASS"
    assert result["human_note"] == "looks right"
    assert emitted == [f"Set {RUN_ID}/R001 to PASS"]
    assert review.list_cases(RUN_ID, repository=repository, emit=lambda _: None) == 0


@pytest.mark.parametrize("status", ["MAYBE", "ERROR", ""])
def test_set_status_rejects_invalid_status(status):
    repository = _repository()
    _setup(repository)
    with pytest.raises(ValueError, match="status must be one of"):
        review.set_status(RUN_ID, "R001", status, "", repository=repository, emit=lambda _: None)


def test_set_status_rejects_unknown_case():
    repository = _repository()
    _setup(repository)
    with pytest.raises(ValueError, match="unknown case"):
        review.set_status(RUN_ID, "R999", "PASS", "", repository=repository, emit=lambda _: None)


def test_cli_reports_errors_without_raising():
    repository = _repository()
    _setup(repository)
    emitted: list[str] = []
    code = review.main(
        ["set", "--run", RUN_ID, "--case", "R001", "--status", "MAYBE"],
        repository=repository,
        emit=emitted.append,
    )
    assert code == 2
    assert any("status must be one of" in message for message in emitted)
