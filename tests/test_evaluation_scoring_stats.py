"""Offline tests for final status, Wilson intervals and pass rate."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.database.repository import nearest_rank as repository_nearest_rank
from app.evaluation.scoring import apply_human_override, final_status, needs_judge
from app.evaluation.stats import nearest_rank, pass_rate, wilson_interval


def _rules(passed: bool = True, **hard_failures):
    return SimpleNamespace(passed=passed, **hard_failures)


def _case(judge: bool = False):
    return SimpleNamespace(judge=judge)


@pytest.mark.parametrize(
    ("judge", "rules_pass", "infra", "judge_result", "expected"),
    [
        (False, True, False, None, "PASS"),
        (True, True, False, SimpleNamespace(verdict="PASS"), "PASS"),
        (True, True, False, SimpleNamespace(verdict="FAIL"), "FAIL"),
        (True, True, False, SimpleNamespace(verdict="NEEDS_REVIEW"), "NEEDS_REVIEW"),
        (True, True, False, None, "NEEDS_REVIEW"),
        (True, True, False, SimpleNamespace(verdict="ERROR"), "NEEDS_REVIEW"),
        (False, False, False, SimpleNamespace(verdict="PASS"), "FAIL"),
        # Phase 7c policy: for judge=true cases, missing required facts go to the judge.
        (True, False, False, SimpleNamespace(verdict="PASS"), "PASS"),
        (True, False, False, SimpleNamespace(verdict="FAIL"), "FAIL"),
        (True, False, False, None, "NEEDS_REVIEW"),
        (True, True, True, SimpleNamespace(verdict="PASS"), "ERROR"),
        (False, False, True, None, "ERROR"),
    ],
)
def test_final_status_branch_table(judge, rules_pass, infra, judge_result, expected):
    assert final_status(_case(judge), _rules(rules_pass), judge_result, infra_error=infra) == expected


@pytest.mark.parametrize(
    "hard_failure",
    [
        {"forbidden_found": ["delivered"]},
        {"tool_correct": False},
        {"args_correct": False},
    ],
)
def test_hard_rule_failures_still_bypass_judge(hard_failure):
    case, rules = _case(judge=True), _rules(passed=False, **hard_failure)
    assert needs_judge(case, rules) is False
    assert final_status(case, rules, SimpleNamespace(verdict="PASS")) == "FAIL"


def test_judge_policy_allows_fact_miss_but_not_hard_failures():
    case = _case(judge=True)
    failed_rules = _rules(passed=False)
    called = []

    def maybe_judge():
        if needs_judge(case, failed_rules):
            called.append(True)

    maybe_judge()
    assert called == [True]
    assert needs_judge(case, failed_rules) is True
    assert needs_judge(case, _rules(passed=False, forbidden_found=["x"])) is False
    assert needs_judge(case, _rules(passed=False, tool_correct=False)) is False
    assert needs_judge(case, _rules(passed=False, args_correct=False)) is False
    assert needs_judge(case, _rules(True)) is True
    assert needs_judge(case, _rules(True), infra_error=True) is False
    assert needs_judge(_case(False), _rules(True)) is False
    assert needs_judge(_case(False), _rules(passed=False)) is False


@pytest.mark.parametrize(
    ("base", "human", "expected"),
    [
        ("FAIL", "PASS", "PASS"),
        ("ERROR", "NEEDS_REVIEW", "NEEDS_REVIEW"),
        ("PASS", "FAIL", "FAIL"),
    ],
)
def test_human_override_wins(base, human, expected):
    case, rules = _case(True), _rules(True)
    assert final_status(case, rules, SimpleNamespace(verdict="FAIL"), human_status=human) == expected
    assert apply_human_override(base, human) == expected


def test_human_override_without_value_keeps_status():
    assert apply_human_override("PASS", None) == "PASS"
    with pytest.raises(ValueError, match="human_status must be one of"):
        apply_human_override("PASS", "MAYBE")


@pytest.mark.parametrize(
    ("passed", "total", "low", "high"),
    [
        (40, 50, 0.6696262789551477, 0.8875637005402612),
        (0, 10, 0.0, 0.2775401687666166),
        (10, 10, 0.7224598312333834, 1.0),
    ],
)
def test_wilson_interval_hand_computed(passed, total, low, high):
    result_low, result_high = wilson_interval(passed, total)
    assert result_low == pytest.approx(low, abs=1e-12)
    assert result_high == pytest.approx(high, abs=1e-12)


def test_wilson_empty_and_invalid_inputs():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    with pytest.raises(ValueError, match="between 0 and total"):
        wilson_interval(11, 10)


def test_pass_rate_excludes_error_cases():
    statuses = ["PASS", "PASS", "FAIL", "ERROR", "PASS"]
    scored = [status for status in statuses if status != "ERROR"]
    assert pass_rate(sum(status == "PASS" for status in scored), len(scored)) == pytest.approx(0.75)
    assert pass_rate(0, 10) == 0.0
    assert pass_rate(0, 0) is None


def test_percentile_is_reused_not_duplicated():
    assert nearest_rank is repository_nearest_rank
    assert nearest_rank([10.0, 20.0, 30.0, 40.0], 0.95) == 40.0
