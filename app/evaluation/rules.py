"""Pure rule scoring for synthetic eval cases (Phase 7a). No model calls."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Words and decimal numbers; underscores are removed by normalize().
_TOKEN_RE = re.compile(r"[^\W_]+(?:\.[0-9]+)?", re.UNICODE)


@dataclass(frozen=True)
class RuleResult:
    required_fact_score: float
    forbidden_found: list[str] = field(default_factory=list)
    tool_correct: bool | None = None
    args_correct: bool | None = None
    passed: bool = False


def normalize(text: str | None) -> str:
    """Lower-case, drop punctuation except decimal points, collapse spaces."""
    value = (text or "").casefold()
    output: list[str] = []
    for index, char in enumerate(value):
        if char.isalnum() or char.isspace():
            output.append(char)
        elif (
            char == "."
            and index > 0
            and index + 1 < len(value)
            and value[index - 1].isdigit()
            and value[index + 1].isdigit()
        ):
            output.append(".")
        else:
            # Replace punctuation with a space so "3+2" does not become "32".
            output.append(" ")
    return " ".join("".join(output).split())


def _tokens(text: str | None) -> list[str]:
    return _TOKEN_RE.findall(normalize(text))


def fact_present(answer: str | None, accepted_wordings: list[str] | tuple[str, ...] | str) -> bool:
    """True when an accepted wording appears as a whole phrase in the answer."""
    if isinstance(accepted_wordings, str):
        accepted_wordings = [accepted_wordings]
    answer_tokens = _tokens(answer)
    for wording in accepted_wordings:
        wanted = _tokens(wording)
        if not wanted or len(wanted) > len(answer_tokens):
            continue
        size = len(wanted)
        if any(answer_tokens[index : index + size] == wanted for index in range(len(answer_tokens) - size + 1)):
            return True
    return False


def _case_value(case: Any, name: str, default: Any = None) -> Any:
    if isinstance(case, dict):
        return case.get(name, default)
    return getattr(case, name, default)


def _tool_items(tool_calls: Any) -> list[tuple[str, dict[str, Any]]]:
    items: list[tuple[str, dict[str, Any]]] = []
    for call in tool_calls or []:
        if isinstance(call, dict):
            name = str(call.get("name", "") or "")
            args = call.get("arguments", call.get("args", {}))
        else:
            name = str(getattr(call, "name", "") or "")
            args = getattr(call, "arguments", None)
            if args is None:
                args = getattr(call, "args", {})
        items.append((name, dict(args) if isinstance(args, dict) else {}))
    return items


def _normalize_calc_expression(expression: str) -> str:
    return "".join(str(expression).split())


def _calc_values_equal(expected: str, actual: str) -> bool:
    # Safe numeric equivalence check using the existing safe calculator.
    from app.agent.tools import calculator

    try:
        expected_value = calculator(expected)["result"]
        actual_value = calculator(actual)["result"]
    except Exception:
        return False
    return expected_value == actual_value


def _args_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    for key, wanted in expected.items():
        if key not in actual:
            return False
        got = actual[key]
        if isinstance(wanted, str) and isinstance(got, str):
            is_order_id = key.casefold() == "order_id" or wanted.upper().startswith("ORD")
            is_calc_expression = key.casefold() == "expression"
            if is_order_id:
                if wanted.casefold() != got.casefold():
                    return False
            elif is_calc_expression:
                if _normalize_calc_expression(wanted) == _normalize_calc_expression(got):
                    continue
                if _calc_values_equal(wanted, got):
                    continue
                return False
            elif wanted != got:
                return False
        elif wanted != got:
            return False
    return True


def score_rules(case: Any, answer: str, tool_calls: Any) -> RuleResult:
    """Score one answer with facts first, then forbidden phrases and tools."""
    required = _case_value(case, "required_facts", []) or []
    found = [fact_present(answer, group) for group in required]
    fact_score = (sum(found) / len(required)) if required else 1.0

    forbidden = [
        phrase
        for phrase in (_case_value(case, "forbidden_phrases", []) or [])
        if fact_present(answer, [phrase])
    ]

    expected_tool = _case_value(case, "expected_tool")
    expected_args = _case_value(case, "expected_args")
    items = _tool_items(tool_calls)

    if expected_tool is None:
        tool_correct = not items
        args_correct = True if tool_correct else False
    else:
        matching = [args for name, args in items if name == expected_tool]
        tool_correct = bool(matching)
        if not tool_correct:
            args_correct = False
        elif not expected_args:
            args_correct = True
        else:
            args_correct = any(_args_match(expected_args, args) for args in matching)

    passed = (
        fact_score == 1.0
        and not forbidden
        and tool_correct is True
        and args_correct is not False
    )
    return RuleResult(
        required_fact_score=fact_score,
        forbidden_found=forbidden,
        tool_correct=tool_correct,
        args_correct=args_correct,
        passed=passed,
    )
