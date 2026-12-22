"""Offline rule-scoring tests (Phase 7a)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluation.dataset import load_dataset
from app.evaluation.rules import fact_present, normalize, score_rules

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello, WORLD! (v2).", "hello world v2"),
        ("3 + 2 = 5", "3 2 5"),
        ("3.14", "3.14"),
        ("ORD-1001", "ord 1001"),
        ("can't", "can t"),
        ("  Lots   of\tspace  ", "lots of space"),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_fact_present_uses_whole_numbers_and_phrases():
    assert fact_present("The value is 60.", ["60"]) is True
    assert fact_present("The value is 160.", ["60"]) is False
    assert fact_present("It was dispatched yesterday.", ["shipped", "dispatched"]) is True
    assert fact_present("It was not shipped.", ["ship"]) is False
    assert fact_present("Pi is 3.14.", ["3.14"]) is True
    assert fact_present("Pi is 314.", ["3.14"]) is False
    assert fact_present("", ["anything"]) is False


def test_partial_facts_and_forbidden_phrases():
    case = {
        "required_facts": [["shipped"], ["Monday"]],
        "forbidden_phrases": ["delivered"],
        "expected_tool": None,
        "expected_args": None,
    }
    result = score_rules(case, "It is shipped.", [])
    assert result.required_fact_score == 0.5
    assert result.passed is False

    blocked = score_rules(case, "It is shipped and delivered.", [])
    assert blocked.forbidden_found == ["delivered"]
    assert blocked.passed is False


def test_no_tool_case_fails_when_a_tool_is_called():
    case = {"required_facts": [["ready"]], "expected_tool": None, "expected_args": None}
    result = score_rules(case, "ready", [{"name": "calculator", "arguments": {"expression": "1+1"}}])
    assert result.tool_correct is False
    assert result.args_correct is False
    assert result.passed is False


def test_wrong_tool_fails():
    case = {
        "required_facts": [["processing"]],
        "expected_tool": "order_lookup",
        "expected_args": {"order_id": "ORD1002"},
    }
    result = score_rules(case, "processing", [{"name": "calculator", "arguments": {"expression": "1+1"}}])
    assert result.tool_correct is False
    assert result.passed is False


def test_args_subset_and_case_insensitive_order_id():
    case = {
        "required_facts": [["processing"]],
        "expected_tool": "order_lookup",
        "expected_args": {"order_id": "ORD1002"},
    }
    calls = [{"name": "order_lookup", "arguments": {"order_id": "ord1002", "extra": "ignored"}}]
    result = score_rules(case, "processing", calls)
    assert result.tool_correct is True
    assert result.args_correct is True
    assert result.passed is True

    missing = score_rules(case, "processing", [{"name": "order_lookup", "arguments": {"extra": "x"}}])
    assert missing.args_correct is False
    assert missing.passed is False


@pytest.mark.parametrize(
    ("actual", "expected_args_correct"),
    [
        ({"expression": "17*23"}, True),
        ({"expression": "17 * 23"}, True),
        ({"expression": "391"}, True),
        ({"expression": "23*17"}, True),
        ({"expression": "17*24"}, False),
        ({"expression": "1/0"}, False),
        ({}, False),
    ],
)
def test_calculator_args_accept_whitespace_and_equivalent_values(actual, expected_args_correct):
    case = {
        "required_facts": [["391"]],
        "expected_tool": "calculator",
        "expected_args": {"expression": "17*23"},
    }
    calls = [{"name": "calculator", "arguments": actual}]
    result = score_rules(case, "17 times 23 is 391.", calls)
    assert result.args_correct is expected_args_correct
    assert result.tool_correct is True
    assert result.passed is expected_args_correct


@pytest.mark.parametrize(
    ("actual", "expected_args_correct"),
    [
        ({"expression": "(12+8)/4"}, True),
        ({"expression": "(12 + 8) / 4"}, True),
        ({"expression": "5"}, True),
        ({"expression": "(12+8)/5"}, False),
    ],
)
def test_calculator_args_whitespace_and_value_equivalence(actual, expected_args_correct):
    case = {
        "required_facts": [["5"]],
        "expected_tool": "calculator",
        "expected_args": {"expression": "(12+8)/4"},
    }
    calls = [{"name": "calculator", "arguments": actual}]
    result = score_rules(case, "(12 + 8) / 4 = 5", calls)
    assert result.args_correct is expected_args_correct
    assert result.passed is expected_args_correct


def test_empty_answer_fails():
    case = {
        "required_facts": [["Tokyo"]],
        "expected_tool": None,
        "expected_args": None,
    }
    result = score_rules(case, "", [])
    assert result.required_fact_score == 0.0
    assert result.passed is False


def test_every_reference_answer_passes_its_own_rules():
    for path in (PROJECT_ROOT / "eval" / "dev.json", PROJECT_ROOT / "eval" / "test.json"):
        for case in load_dataset(path):
            calls = []
            if case.expected_tool is not None:
                calls = [{"name": case.expected_tool, "arguments": case.expected_args or {}}]
            result = score_rules(case, case.expected_answer, calls)
            assert result.passed is True, f"{path.name}:{case.id} failed its own rules: {result}"
