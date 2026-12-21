"""Combine rules and judge verdicts into one final status (Phase 7a)."""

from __future__ import annotations

from typing import Any

VALID_STATUSES = frozenset({"PASS", "FAIL", "NEEDS_REVIEW", "ERROR"})
VALID_VERDICTS = frozenset({"PASS", "FAIL", "NEEDS_REVIEW"})


def _value(case: Any, name: str, default: Any = None) -> Any:
    if isinstance(case, dict):
        return case.get(name, default)
    return getattr(case, name, default)


def apply_human_override(status: str, human_status: str | None) -> str:
    """A human label always wins over an automatic one."""
    if human_status is None:
        return status
    if human_status not in VALID_STATUSES:
        raise ValueError(f"human_status must be one of {sorted(VALID_STATUSES)}")
    return human_status


def needs_judge(case: Any, rule_result: Any, *, infra_error: bool = False) -> bool:
    """Only open cases that already passed the rules are worth judging."""
    if infra_error or not rule_result.passed:
        return False
    return bool(_value(case, "judge", False))


def final_status(
    case: Any,
    rule_result: Any,
    judge_result: Any | None = None,
    *,
    infra_error: bool = False,
    human_status: str | None = None,
) -> str:
    """Rules first, judge second. Infra errors are not quality failures."""
    if human_status is not None:
        return apply_human_override("", human_status)
    if infra_error:
        return "ERROR"
    if not rule_result.passed:
        return "FAIL"
    if not needs_judge(case, rule_result):
        return "PASS"
    if judge_result is None:
        return "NEEDS_REVIEW"

    verdict = getattr(judge_result, "verdict", None)
    return verdict if verdict in VALID_VERDICTS else "NEEDS_REVIEW"
