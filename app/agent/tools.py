"""Tool functions for the Phase 5 agent.

These are the ONLY tools the agent may execute.
They are small, safe, and return plain Python dicts.
"""

from __future__ import annotations

import ast
import json
import operator
import re
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# Project root = folder containing the "app" package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_PATH = PROJECT_ROOT / "data" / "knowledge.json"

MAX_TOOL_RESULT_CHARS = 2000
MAX_EXPRESSION_LENGTH = 100
MAX_NUMBER_ABS = 1_000_000_000_000  # 1e12


class CalculatorArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(..., min_length=1)


class KnowledgeLookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str = Field(..., min_length=1)


class OrderLookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(..., min_length=1)


def _cap_text(text: str, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    """Truncate long tool output so we don't send huge text back to the model."""
    if len(text) <= limit:
        return text
    return text[:limit] + "... [truncated]"


def cap_tool_result(value: Any, limit: int = MAX_TOOL_RESULT_CHARS) -> Any:
    """Cap a tool result (dict/string/etc.) to about limit characters."""
    try:
        text = json.dumps(value, ensure_ascii=False)
    except Exception:
        text = str(value)
    if len(text) <= limit:
        return value
    # Return a small dict that is clearly marked as truncated.
    return {"truncated": True, "preview": _cap_text(text, limit)}


def _resolve_db_path(db_path_setting: str) -> Path:
    path = Path(db_path_setting)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


# ---------------- Calculator ----------------

_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        number = node.value
        if abs(number) > MAX_NUMBER_ABS:
            raise ValueError("number too large")
        return number

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if abs(left) > MAX_NUMBER_ABS or abs(right) > MAX_NUMBER_ABS:
            raise ValueError("number too large")
        op_func = _ALLOWED_BIN_OPS[type(node.op)]
        result = op_func(left, right)
        if isinstance(result, float) and (result != result or result in (float("inf"), float("-inf"))):
            raise ValueError("invalid result")
        if abs(result) > MAX_NUMBER_ABS:
            raise ValueError("number too large")
        return result

    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        operand = _eval_ast_node(node.operand)
        op_func = _ALLOWED_UNARY_OPS[type(node.op)]
        result = op_func(operand)
        if abs(result) > MAX_NUMBER_ABS:
            raise ValueError("number too large")
        return result

    # Anything else (names, calls, attributes, power, etc.) is rejected.
    raise ValueError("unsupported expression")


def calculator(expression: str) -> dict[str, Any]:
    """Safely evaluate a simple math expression."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("expression too long")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc

    # Extra safety: reject any node types we don't allow.
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.UAdd,
        ast.USub,
        ast.Load,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError("unsupported expression")
        # Disallow booleans and non-number constants.
        if isinstance(node, ast.Constant) and not (isinstance(node.value, (int, float)) and not isinstance(node.value, bool)):
            raise ValueError("unsupported expression")

    try:
        result = _eval_ast_node(tree)
    except ZeroDivisionError as exc:
        raise ZeroDivisionError("division by zero") from exc

    # Normalize ints/floats for clean JSON.
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return {"expression": expression, "result": result}


# ---------------- Knowledge lookup ----------------

def _load_knowledge() -> dict[str, Any]:
    with KNOWLEDGE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def knowledge_lookup(topic: str) -> dict[str, Any]:
    """Look up a small fact from a local JSON file."""
    data = _load_knowledge()
    facts = data.get("facts", {})
    aliases = data.get("aliases", {})

    key = topic.strip().lower()
    if not key:
        return {"found": False, "topic": topic}

    # Exact key or alias (simple, safe). No file paths, no fuzzy file access.
    resolved = key if key in facts else aliases.get(key)
    if isinstance(resolved, str) and resolved in facts:
        return {"found": True, "topic": resolved, "fact": facts[resolved]}

    return {"found": False, "topic": topic}


# ---------------- Order lookup ----------------

_ORDER_ID_RE = re.compile(r"^ORD\d{4}$")


def _open_orders_db_read_only(db_path: Path) -> sqlite3.Connection:
    # Read-only URI connection. The file must exist.
    if not db_path.exists():
        raise FileNotFoundError("orders database not found")
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def order_lookup(order_id: str, *, db_path: str = "data/orders.db") -> dict[str, Any]:
    """Look up an order in a local SQLite database (read-only)."""
    if not _ORDER_ID_RE.fullmatch(order_id):
        raise ValueError("invalid order_id format")

    db_file = _resolve_db_path(db_path)
    conn = _open_orders_db_read_only(db_file)
    try:
        row = conn.execute(
            "SELECT order_id, status, item, expected_delivery FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        return {"found": False, "order_id": order_id}

    return {
        "found": True,
        "order_id": row["order_id"],
        "status": row["status"],
        "item": row["item"],
        "expected_delivery": row["expected_delivery"],
    }
