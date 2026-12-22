"""Offline dataset loading and freeze-hash checks (Phase 7a)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.agent.tool_registry import get_tool_specs

MAX_QUESTION_CHARS = 4000
ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class EvalCase(BaseModel):
    """One synthetic evaluation case. Never contains user data or secrets."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=ID_PATTERN)
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    category: Literal["simple", "medium", "complex", "agent"]
    expected_category: Literal["simple", "medium", "complex"]
    expected_answer: str = Field(min_length=1)
    required_facts: list[list[str]] = Field(default_factory=list)
    forbidden_phrases: list[str] = Field(default_factory=list)
    use_agent: bool
    expected_tool: str | None = None
    expected_args: dict[str, Any] | None = None
    judge: bool
    criteria: str = Field(min_length=1)

    @field_validator("id", "expected_answer", "criteria")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be empty or only whitespace")
        return stripped

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty or only whitespace")
        if len(stripped) > MAX_QUESTION_CHARS:
            raise ValueError(f"question must be at most {MAX_QUESTION_CHARS} characters")
        return stripped

    @field_validator("required_facts")
    @classmethod
    def _clean_facts(cls, value: list[list[str]]) -> list[list[str]]:
        cleaned: list[list[str]] = []
        for group in value:
            wordings = [item.strip() for item in group if isinstance(item, str) and item.strip()]
            if not wordings:
                raise ValueError("each required fact needs at least one non-empty wording")
            cleaned.append(wordings)
        return cleaned

    @field_validator("forbidden_phrases")
    @classmethod
    def _clean_forbidden(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        return cleaned

    @model_validator(mode="after")
    def _validate_relationships(self) -> "EvalCase":
        if not self.judge and not self.required_facts:
            raise ValueError("required_facts must not be empty when judge is false")
        if self.expected_args is not None and self.expected_tool is None:
            raise ValueError("expected_args must not be present without expected_tool")
        if not self.use_agent and self.expected_tool is not None:
            raise ValueError("expected_tool must be null for cases that do not use the agent")
        return self


def _allowed_tools() -> set[str]:
    # The registry is the single source of truth for tool names.
    return set(get_tool_specs(""))


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or "case"
        parts.append(f"{location}: {error.get('msg', 'invalid')}")
    return "; ".join(parts) or "invalid case"


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load and validate a JSON array of cases. Raises ValueError with case context."""
    file_path = Path(path)
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read dataset {file_path}: {type(exc).__name__}") from None

    if not isinstance(raw, list):
        raise ValueError(f"Dataset {file_path} must be a JSON array")

    allowed = _allowed_tools()
    seen: set[str] = set()
    cases: list[EvalCase] = []
    for index, item in enumerate(raw):
        label = f"index {index}"
        if not isinstance(item, dict):
            raise ValueError(f"Invalid case {label} in {file_path}: expected a JSON object")
        case_id = str(item.get("id", label))
        if "expected_tool" not in item:
            raise ValueError(
                f"Invalid case {case_id} in {file_path}: expected_tool is required "
                "(use null for an explicit no-tool case)"
            )
        if case_id in seen:
            raise ValueError(f"Duplicate id {case_id!r} in {file_path}")
        seen.add(case_id)

        try:
            case = EvalCase.model_validate(item)
        except ValidationError as exc:
            raise ValueError(f"Invalid case {case_id} in {file_path}: {_format_validation_error(exc)}") from None

        if case.expected_tool is not None and case.expected_tool not in allowed:
            raise ValueError(
                f"Invalid case {case_id} in {file_path}: unknown tool "
                f"{case.expected_tool!r}; allowed tools are {sorted(allowed)}"
            )
        cases.append(case)
    return cases


def verify_dataset_hash(path: str | Path) -> bool:
    """Return True only when the file still matches its sibling .sha256 file."""
    file_path = Path(path)
    hash_path = file_path.with_suffix(".sha256")
    try:
        expected = hash_path.read_text(encoding="utf-8").strip()
        normalized = file_path.read_bytes().replace(b"\r\n", b"\n")
        actual = hashlib.sha256(normalized).hexdigest()
    except (OSError, UnicodeError):
        return False
    return bool(expected) and expected == actual
