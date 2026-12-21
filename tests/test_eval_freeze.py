"""Offline tests for the Phase 7b freeze script."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from eval import freeze_test_set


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
        "judge": False,
        "criteria": f"Criteria {case_id}.",
    }


def _write(path: Path, cases: list[dict] | dict) -> Path:
    path.write_text(json.dumps(cases), encoding="utf-8")
    return path


def _valid_cases() -> list[dict]:
    counts = [("simple", 15), ("medium", 15), ("complex", 10), ("agent", 10)]
    cases = []
    number = 1
    for category, total in counts:
        for _ in range(total):
            cases.append(_case(f"F{number:03d}", category))
            number += 1
    return cases


def test_freeze_writes_hash_and_prints_counts(tmp_path):
    dataset = _write(tmp_path / "test.json", _valid_cases())
    hash_path = tmp_path / "test.sha256"
    messages: list[str] = []

    code = freeze_test_set.freeze(dataset, hash_path, messages.append)

    assert code == 0
    assert hash_path.read_text(encoding="utf-8").strip() == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert not hash_path.read_bytes().startswith(b"\xef\xbb\xbf")
    joined = "\n".join(messages)
    assert "Validated 50 cases" in joined
    for text in ("simple: 15", "medium: 15", "complex: 10", "agent: 10"):
        assert text in joined


def test_freeze_rejects_invalid_dataset_without_writing(tmp_path):
    dataset = _write(tmp_path / "test.json", {"not": "a list"})
    hash_path = tmp_path / "test.sha256"
    messages: list[str] = []

    code = freeze_test_set.freeze(dataset, hash_path, messages.append)

    assert code != 0
    assert not hash_path.exists()
    assert any("ERROR" in message for message in messages)


@pytest.mark.parametrize("removed", ["simple", "agent"])
def test_freeze_rejects_wrong_counts_without_writing(tmp_path, removed):
    cases = [case for case in _valid_cases() if case["category"] != removed]
    dataset = _write(tmp_path / "test.json", cases)
    hash_path = tmp_path / "test.sha256"
    messages: list[str] = []

    code = freeze_test_set.freeze(dataset, hash_path, messages.append)

    assert code != 0
    assert not hash_path.exists()
    assert any("category counts" in message for message in messages)
