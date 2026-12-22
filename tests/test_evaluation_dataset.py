"""Offline dataset and freeze-hash tests (Phase 7a)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from app.agent.tool_registry import get_tool_specs
from app.evaluation.dataset import load_dataset, verify_dataset_hash
from scripts.seed_orders import ORDERS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DATASET = PROJECT_ROOT / "eval" / "test.json"
DEV_DATASET = PROJECT_ROOT / "eval" / "dev.json"


def _case(**overrides):
    case = {
        "id": "X001",
        "question": "What is 2 + 2?",
        "category": "simple",
        "expected_category": "simple",
        "expected_answer": "4.",
        "required_facts": [["4"]],
        "forbidden_phrases": [],
        "use_agent": False,
        "expected_tool": None,
        "expected_args": None,
        "judge": False,
        "criteria": "The answer must give the exact sum.",
    }
    case.update(overrides)
    return case


def _write(tmp_path: Path, cases, name: str = "cases.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(cases), encoding="utf-8")
    return path


def test_real_datasets_load_with_required_counts_and_unique_ids():
    dev = load_dataset(DEV_DATASET)
    test = load_dataset(TEST_DATASET)

    assert len(dev) == 20
    assert len(test) == 50
    assert len({case.id for case in dev}) == 20
    assert len({case.id for case in test}) == 50
    assert Counter(case.category for case in test) == {
        "simple": 15,
        "medium": 15,
        "complex": 10,
        "agent": 10,
    }
    assert all(case.expected_category in {"simple", "medium", "complex"} for case in test)
    # Phase 7c: T016/T017/T019 additionally opt into judge grading for phrasing.
    phase7c_extra_judge_cases = {"T016", "T017", "T019"}
    assert all(
        case.judge == (case.category == "complex" or case.id in phase7c_extra_judge_cases)
        for case in test
    )
    assert sum(case.judge for case in test) == 13


def test_real_datasets_use_only_registered_tools():
    allowed = set(get_tool_specs(""))
    for case in load_dataset(DEV_DATASET) + load_dataset(TEST_DATASET):
        if case.expected_tool is not None:
            assert case.expected_tool in allowed


def test_agent_order_ids_are_real_except_the_missing_case():
    known = {row[0] for row in ORDERS}
    checked = 0
    for case in load_dataset(TEST_DATASET):
        if case.category == "agent" and case.expected_tool == "order_lookup":
            order_id = case.expected_args["order_id"]
            if order_id == "ORD9999":
                assert "not found" in case.expected_answer.lower()
            else:
                assert order_id in known
            checked += 1
    assert checked == 6


def test_dataset_hash_verifies_until_a_copy_changes(tmp_path):
    assert verify_dataset_hash(TEST_DATASET)

    original = TEST_DATASET.read_bytes()
    expected_hash = hashlib.sha256(original).hexdigest()
    copy = tmp_path / "test.json"
    copy.write_bytes(original)
    (tmp_path / "test.sha256").write_text(expected_hash + "\n", encoding="utf-8")
    assert verify_dataset_hash(copy)

    data = json.loads(original.decode("utf-8"))
    data[0]["question"] = "A changed question."
    copy.write_text(json.dumps(data), encoding="utf-8")
    assert verify_dataset_hash(copy) is False


def test_dataset_hash_is_crlf_independent(tmp_path):
    original_lf = TEST_DATASET.read_bytes().replace(b"\r\n", b"\n")
    expected_hash = hashlib.sha256(original_lf).hexdigest()
    (tmp_path / "test.sha256").write_text(expected_hash + "\n", encoding="utf-8")

    lf_copy = tmp_path / "test.json"
    lf_copy.write_bytes(original_lf)
    assert verify_dataset_hash(lf_copy) is True

    crlf_copy = tmp_path / "test.json"
    crlf_copy.write_bytes(original_lf.replace(b"\n", b"\r\n"))
    assert verify_dataset_hash(crlf_copy) is True


def test_missing_hash_file_returns_false(tmp_path):
    path = tmp_path / "test.json"
    path.write_text("[]", encoding="utf-8")
    assert verify_dataset_hash(path) is False


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"id": "X001"}, "Duplicate id"),
        ({"question": "   "}, "question must not be empty"),
        ({"category": "unknown"}, "category"),
        (
            {"use_agent": True, "expected_tool": "unknown_tool", "expected_args": {"x": "1"}},
            "unknown tool",
        ),
        ({"required_facts": [], "judge": False}, "required_facts must not be empty"),
        ({"expected_args": {"order_id": "ORD1001"}, "expected_tool": None}, "expected_args"),
        ({"question": "x" * 4001}, "at most 4000"),
    ],
)
def test_invalid_cases_raise_clear_errors(tmp_path, change, message):
    first = _case()
    second = _case(id="X002")
    second.update(change)
    with pytest.raises(ValueError, match=message):
        load_dataset(_write(tmp_path, [first, second]))


def test_agent_case_missing_expected_tool_key_is_rejected(tmp_path):
    case = _case(category="agent", expected_category="simple", use_agent=True)
    case.pop("expected_tool")
    with pytest.raises(ValueError, match="expected_tool is required"):
        load_dataset(_write(tmp_path, [case]))


def test_agent_no_tool_case_is_allowed(tmp_path):
    case = _case(
        id="NO_TOOL",
        category="agent",
        expected_category="simple",
        question="Please reply with just the word ready.",
        expected_answer="ready.",
        required_facts=[["ready"]],
        use_agent=True,
        expected_tool=None,
        expected_args=None,
    )
    loaded = load_dataset(_write(tmp_path, [case]))
    assert loaded[0].expected_tool is None


def test_non_agent_case_cannot_declare_a_tool(tmp_path):
    case = _case(expected_tool="calculator", expected_args={"expression": "1+1"})
    with pytest.raises(ValueError, match="do not use the agent"):
        load_dataset(_write(tmp_path, [case]))


def test_empty_fact_wording_is_rejected(tmp_path):
    case = _case(required_facts=[[]])
    with pytest.raises(ValueError, match="at least one non-empty wording"):
        load_dataset(_write(tmp_path, [case]))


REVISED_CRITERIA = {
    "T031": (
        "The answer must recommend SQLite for ten users, state that SQLite needs "
        "no separate server or is a single file, and name at least one of "
        "concurrency, roles, or growth as a reason to prefer PostgreSQL."
    ),
    "T032": (
        "The answer must name request latency/logs, database queries, and CPU or "
        "memory, and say the goal is to find the bottleneck."
    ),
    "T035": (
        "The answer must say to cache only responses that are expensive/slow to "
        "produce and change rarely, and must mention both a TTL and a cache key."
    ),
    "T037": (
        "The answer must mention severity/impact, a rollout control such as a "
        "feature flag, and cutting or reducing scope."
    ),
    "T039": (
        "The answer must name a quality/pass-rate measure, a latency measure such "
        "as p95, cost, and state that the same frozen dataset is used for comparison."
    ),
}


@pytest.mark.parametrize(
    ("case_id", "terms"),
    [
        ("T031", ["sqlite", "no separate server", "single file", "postgresql", "concurrency", "roles", "growth"]),
        ("T032", ["latency", "logs", "database queries", "cpu", "memory", "bottleneck"]),
        ("T035", ["expensive", "slow", "change rarely", "ttl", "cache key"]),
        ("T037", ["severity", "impact", "rollout", "feature flag", "cutting", "reducing", "scope"]),
        ("T039", ["quality", "pass-rate", "p95", "cost", "same frozen dataset"]),
    ],
)
def test_revised_criteria_are_exact_and_match_required_facts(case_id, terms):
    case = next(item for item in load_dataset(TEST_DATASET) if item.id == case_id)
    assert case.criteria == REVISED_CRITERIA[case_id]
    lowered = case.criteria.casefold()
    for term in terms:
        assert term.casefold() in lowered, f"{case_id}: missing {term!r}"


SOURCE_BACKED_SNAPSHOT = {
    "T041": (
        "What's the status of order ORD1001?",
        "ORD1001 is shipped.",
        [["shipped", "dispatched"]],
        "order_lookup",
        {"order_id": "ORD1001"},
    ),
    "T042": (
        "Can you tell me where order ORD1002 is?",
        "ORD1002 is processing.",
        [["processing"]],
        "order_lookup",
        {"order_id": "ORD1002"},
    ),
    "T043": (
        "Has order ORD1003 arrived yet?",
        "ORD1003 is delivered.",
        [["delivered"]],
        "order_lookup",
        {"order_id": "ORD1003"},
    ),
    "T044": (
        "What happened to order ORD1004?",
        "ORD1004 is cancelled.",
        [["cancelled", "canceled"]],
        "order_lookup",
        {"order_id": "ORD1004"},
    ),
    "T045": (
        "Any update on order ORD1005?",
        "ORD1005 is delayed.",
        [["delayed"]],
        "order_lookup",
        {"order_id": "ORD1005"},
    ),
    "T046": (
        "Where is order ORD9999?",
        "ORD9999 was not found.",
        [["not found", "no such order", "could not find"]],
        "order_lookup",
        {"order_id": "ORD9999"},
    ),
    "T049": (
        "What is SQLite?",
        "SQLite is a small file-based SQL database that stores data in a single file.",
        [["file-based", "single file"], ["SQL database"]],
        "knowledge_lookup",
        {"topic": "sqlite"},
    ),
}


def test_source_backed_cases_remain_unchanged():
    cases = {item.id: item for item in load_dataset(TEST_DATASET)}
    for case_id, (question, answer, facts, tool, args) in SOURCE_BACKED_SNAPSHOT.items():
        case = cases[case_id]
        assert case.question == question
        assert case.expected_answer == answer
        assert case.required_facts == facts
        assert case.expected_tool == tool
        assert case.expected_args == args
