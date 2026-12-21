"""Development-only classifier tests for Phase 7a intent rules.

These read eval/dev.json only. The frozen eval/test.json is never classified.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.classifier import (
    COMPLEX_INTENT_PATTERNS,
    MEDIUM_INTENT_PATTERNS,
    SIMPLE_OVERRIDE_PATTERNS,
    classify,
)
from app.evaluation.dataset import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEV_DATASET = PROJECT_ROOT / "eval" / "dev.json"


def test_dev_cases_match_human_expected_categories() -> None:
    cases = load_dataset(DEV_DATASET)
    assert len(cases) == 20
    for case in cases:
        result = classify(case.question)
        assert result.category == case.expected_category, f"{case.id}: {result.reason}"


@pytest.mark.parametrize(
    ("question", "expected_category", "expected_rule"),
    [
        ("How many days are in a leap year?", "simple", "factual_count"),
        ("What should I check before trusting an API response?", "medium", "verify_check"),
        ("What is an index used for in a database?", "medium", "purpose"),
        (
            "Our checkout page is slow for a few users. What would you look at?",
            "complex",
            "decision_what_would_you",
        ),
        (
            "I need to pick a database for a small school project. What matters?",
            "complex",
            "decision_what_matters",
        ),
        (
            "We want to avoid duplicate charges when a client retries. What should we do?",
            "complex",
            "decision_should_we",
        ),
        (
            "Should we store full answers in the database for this project?",
            "complex",
            "decision_should_we",
        ),
    ],
)
def test_generic_intent_rules(question, expected_category, expected_rule) -> None:
    result = classify(question)
    assert result.category == expected_category
    assert expected_rule in result.reason


@pytest.mark.parametrize(
    "question",
    [
        "How many ways can I debug this app?",
        "How many days did the Traceback appear?",
    ],
)
def test_simple_override_does_not_hide_hard_complex_signals(question) -> None:
    assert classify(question).category == "complex"


def test_intent_reasons_do_not_echo_question_text() -> None:
    question = "Should we store secret-zebra answers in this project?"
    result = classify(question)
    assert result.category == "complex"
    assert "secret-zebra" not in result.reason
    assert "decision_should_we" in result.reason


def test_intent_patterns_are_defined_centrally() -> None:
    simple_names = {name for name, _ in SIMPLE_OVERRIDE_PATTERNS}
    medium_names = {name for name, _ in MEDIUM_INTENT_PATTERNS}
    complex_names = {name for name, _ in COMPLEX_INTENT_PATTERNS}
    assert {"factual_count", "factual_amount"} <= simple_names
    assert {"verify_check", "verify_before_trust", "purpose"} <= medium_names
    assert {
        "decision_should_we",
        "decision_what_would_you",
        "decision_what_matters",
        "decision_what_should_we_do",
    } <= complex_names
