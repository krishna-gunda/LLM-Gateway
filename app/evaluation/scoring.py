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


def _hard_rule_failure(rule_result: Any) -> bool:
    """Tool/arg/forbidden failures are hard FAILs; facts may go to judge."""
    return bool(
        getattr(rule_result, "forbidden_found", [])
        or getattr(rule_result, "tool_correct", True) is False
        or getattr(rule_result, "args_correct", True) is False
    )


def needs_judge(case: Any, rule_result: Any, *, infra_error: bool = False) -> bool:
    """Open cases go to the judge unless a hard rule failure or infra error applies."""
    if infra_error or not bool(_value(case, "judge", False)):
        return False
    if _hard_rule_failure(rule_result):
        return False
    return True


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
    if _hard_rule_failure(rule_result):
        return "FAIL"
    if needs_judge(case, rule_result):
        if judge_result is None:
            return "NEEDS_REVIEW"
        verdict = getattr(judge_result, "verdict", None)
        return verdict if verdict in VALID_VERDICTS else "NEEDS_REVIEW"
    if not rule_result.passed:
        return "FAIL"
    return "PASS"
