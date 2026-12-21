"""Offline calibration export/import tests."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

from app.database.connection import create_db_engine, resolve_database_url
from app.database.repository import Repository
from eval import calibrate

DATA_SHA = "a" * 64
RUN_IDS = ["cal-auto", "cal-cheap", "cal-strong"]
CATEGORIES = ["simple", "medium", "complex", "agent"]


def _verdict(case_id: str) -> str:
    return ("PASS", "FAIL", "NEEDS_REVIEW")[int(case_id[2:]) % 3]


def _case(case_id: str, category: str) -> dict:
    agent = category == "agent"
    return {
        "id": case_id,
        "question": f"Question {case_id}?",
        "category": category,
        "expected_category": "complex" if agent else category,
        "expected_answer": f"Answer {case_id}.",
        "required_facts": [[f"fact {case_id}"]],
        "forbidden_phrases": [],
        "use_agent": agent,
        "expected_tool": "knowledge_lookup" if agent else None,
        "expected_args": {"topic": "sqlite"} if agent else None,
        "judge": True,
        "criteria": f"Criteria {case_id}.",
    }


def _dataset(tmp_path: Path) -> Path:
    cases = []
    for cat_index, category in enumerate(CATEGORIES):
        for number in range(5):
            cases.append(_case(f"K{cat_index}{number:02d}", category))
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(cases), encoding="utf-8")
    return path


def _repository() -> Repository:
    repository = Repository(create_db_engine(resolve_database_url(os.environ["DATABASE_URL"])))
    repository.create_tables()
    return repository


def _setup(tmp_path: Path, repository: Repository) -> Path:
    dataset = _dataset(tmp_path)
    for run_id in RUN_IDS:
        (tmp_path / f"{run_id}.meta.json").write_text(
            json.dumps({"dataset_path": str(dataset), "dataset_sha256": DATA_SHA}),
            encoding="utf-8",
        )
        repository.create_run(
            run_id=run_id,
            strategy=run_id.split("-")[1],
            dataset_name="dev.json",
            dataset_sha256=DATA_SHA,
            planned_cases=20,
        )
        for cat_index, category in enumerate(CATEGORIES):
            for number in range(5):
                case_id = f"K{cat_index}{number:02d}"
                verdict = _verdict(case_id)
                repository.save_result(
                    run_id=run_id,
                    test_case_id=case_id,
                    strategy=run_id.split("-")[1],
                    category=category,
                    expected_category="complex" if category == "agent" else category,
                    rule_passed=True,
                    required_fact_score=1.0,
                    final_status="PASS",
                    request_id=f"{run_id}-{case_id}",
                    router_category="simple",
                    judge_verdict=verdict,
                    judge_score=0.8,
                    reason="reason",
                    answer_excerpt=f"excerpt {case_id}",
                )
        repository.complete_run(run_id, completed_at="2026-12-20T00:01:00.000+00:00")
    return dataset


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def test_export_is_deterministic_blind_and_spread(tmp_path):
    repository = _repository()
    _setup(tmp_path, repository)
    first = tmp_path / "labels-first.csv"
    second = tmp_path / "labels-second.csv"

    count = calibrate.export(
        RUN_IDS, n=30, seed=1, out=first, repository=repository, results_dir=tmp_path, emit=lambda _: None
    )
    calibrate.export(
        RUN_IDS, n=30, seed=1, out=second, repository=repository, results_dir=tmp_path, emit=lambda _: None
    )

    assert count == 30
    assert first.read_bytes() == second.read_bytes()
    header, rows = _read_csv(first)
    assert header == calibrate.EXPORT_COLUMNS
    assert not any("judge" in column.casefold() for column in header)
    assert len(rows) == 30
    assert all(row["human_label"] == "" for row in rows)
    assert {row["run_id"] for row in rows} == set(RUN_IDS)
    assert {row["case_id"][1] for row in rows} == {"0", "1", "2", "3"}
    assert all(row["question"] and row["expected_answer"] and row["criteria"] for row in rows)


def test_import_computes_agreement_and_excludes_needs_review(tmp_path):
    repository = _repository()
    _setup(tmp_path, repository)
    labels = tmp_path / "labels.csv"
    calibrate.export(
        RUN_IDS, n=30, seed=1, out=labels, repository=repository, results_dir=tmp_path, emit=lambda _: None
    )
    _, rows = _read_csv(labels)
    for row in rows:
        row["human_label"] = "PASS"
    with labels.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=calibrate.EXPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    verdicts = [_verdict(row["case_id"]) for row in rows]
    comparable = [verdict for verdict in verdicts if verdict in ("PASS", "FAIL")]
    agreements = comparable.count("PASS")
    reviews = verdicts.count("NEEDS_REVIEW")
    expected_pct = agreements / len(comparable) * 100
    output = tmp_path / "calibration.md"

    count = calibrate.import_labels(labels, out=output, repository=repository, emit=lambda _: None)

    assert count == 30
    text = output.read_text(encoding="utf-8")
    assert f"Agreement on PASS/FAIL: {expected_pct:.1f}% ({agreements}/{len(comparable)})" in text
    assert f"Judge NEEDS_REVIEW (excluded from percentage): {reviews}" in text
    assert f"- PASS: {comparable.count('PASS')} | {comparable.count('FAIL')} | {reviews}" in text
    assert "- FAIL: 0 | 0 | 0" in text
    assert calibrate.ROUGH_NOTE in text


def test_import_rejects_bad_labels(tmp_path):
    repository = _repository()
    _setup(tmp_path, repository)
    labels = tmp_path / "labels.csv"
    calibrate.export(
        RUN_IDS, n=5, seed=1, out=labels, repository=repository, results_dir=tmp_path, emit=lambda _: None
    )
    _, rows = _read_csv(labels)
    rows[0]["human_label"] = "MAYBE"
    with labels.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=calibrate.EXPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="human_label must be PASS or FAIL"):
        calibrate.import_labels(labels, repository=repository, emit=lambda _: None)
