"""Tests for Phase 5 tools (no real Gemini calls)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.agent import tools as tool_mod


def test_calculator_valid() -> None:
    assert tool_mod.calculator("19 * 7")["result"] == 133
    assert tool_mod.calculator("(2 + 3) * 4")["result"] == 20
    assert tool_mod.calculator("-5 + 2")["result"] == -3
    assert tool_mod.calculator("10 / 4")["result"] == 2.5


def test_calculator_invalid_and_unsafe() -> None:
    with pytest.raises(ValueError):
        tool_mod.calculator("2 + two")
    with pytest.raises(ValueError):
        tool_mod.calculator("__import__('os').system('x')")
    with pytest.raises(ValueError):
        tool_mod.calculator("abs(-1)")
    with pytest.raises(ValueError):
        tool_mod.calculator("2 ** 8")


def test_calculator_division_by_zero() -> None:
    with pytest.raises(ZeroDivisionError):
        tool_mod.calculator("1 / 0")


def test_knowledge_lookup_found_and_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    # Uses the real local knowledge file (committed).
    found = tool_mod.knowledge_lookup("smartllm gateway")
    assert found["found"] is True
    assert "SmartLLM" in found["fact"] or "gateway" in found["fact"].lower()

    alias = tool_mod.knowledge_lookup("project")
    assert alias["found"] is True

    missing = tool_mod.knowledge_lookup("unknown-topic-xyz")
    assert missing["found"] is False


def test_order_lookup_valid_missing_invalid(tmp_path: Path) -> None:
    db = tmp_path / "orders.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE orders (order_id TEXT PRIMARY KEY, status TEXT, item TEXT, expected_delivery TEXT)")
    conn.execute("INSERT INTO orders VALUES ('ORD1001','shipped','Mouse','2026-04-20')")
    conn.commit()
    conn.close()

    found = tool_mod.order_lookup("ORD1001", db_path=str(db))
    assert found["found"] is True
    assert found["status"] == "shipped"
    assert found["item"] == "Mouse"
    assert set(found.keys()) == {"found", "order_id", "status", "item", "expected_delivery"}

    missing = tool_mod.order_lookup("ORD9999", db_path=str(db))
    assert missing == {"found": False, "order_id": "ORD9999"}

    with pytest.raises(ValueError):
        tool_mod.order_lookup("1001", db_path=str(db))
    with pytest.raises(ValueError):
        tool_mod.order_lookup("ORD1; DROP TABLE orders;", db_path=str(db))


def test_order_lookup_missing_db_returns_tool_error_not_crash(tmp_path: Path) -> None:
    # Missing DB should raise FileNotFoundError (tool layer); agent should catch it as tool error.
    missing_db = tmp_path / "nope.db"
    with pytest.raises(FileNotFoundError):
        tool_mod.order_lookup("ORD1001", db_path=str(missing_db))


def test_cap_tool_result_truncates_large_output() -> None:
    big = {"data": "x" * 5000}
    capped = tool_mod.cap_tool_result(big, limit=2000)
    assert isinstance(capped, dict)
    assert capped.get("truncated") is True
    assert "preview" in capped
    # Ensure capped representation is within limit (plus small marker slack is not needed; we cap preview)
    import json
    assert len(json.dumps(capped)) <= 2100  # small envelope allowed around preview
    # Small values pass through unchanged
    small = {"ok": True}
    assert tool_mod.cap_tool_result(small, limit=2000) == small

def test_calculator_rejects_and_accepts_phase5_cases() -> None:
    # Rejects (unsafe/invalid/too-large/malformed)
    for expr in [
        "__import__('os')",
        "2**999",
        "1/0",  # division by zero (ZeroDivisionError) - also rejected as unsafe/invalid outcome
        "abs(-1)",
        "a" * 101,
        "1e999",
        "(((",
    ]:
        with pytest.raises((ValueError, ZeroDivisionError)):
            tool_mod.calculator(expr)

    # Accepts
    assert tool_mod.calculator("(2+3)*4/5")["result"] == 4
    assert tool_mod.calculator("-5 + 2")["result"] == -3


def test_order_lookup_rejects_bad_ids_before_sql_and_db_unchanged(tmp_path: Path) -> None:
    # Temp DB with rows; bad IDs must be rejected before any SQL runs.
    db = tmp_path / "orders.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE orders (order_id TEXT PRIMARY KEY, status TEXT, item TEXT, expected_delivery TEXT)")
    conn.execute("INSERT INTO orders VALUES ('ORD1001','shipped','Mouse','2026-04-20')")
    conn.execute("INSERT INTO orders VALUES ('ORD1002','processing','Keyboard','2026-04-25')")
    conn.commit()
    conn.close()

    bad_ids = ["ORD1001'; DROP TABLE orders;--", "ord1001", "ORD12", ""]
    for bad_id in bad_ids:
        with pytest.raises(ValueError):
            tool_mod.order_lookup(bad_id, db_path=str(db))

    # DB still has all rows (no SQL executed / no mutation).
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT order_id FROM orders ORDER BY order_id").fetchall()
    conn.close()
    assert [r[0] for r in rows] == ["ORD1001", "ORD1002"]


def test_order_lookup_rejects_bad_id_even_when_db_missing(tmp_path: Path) -> None:
    # Proves validation happens before DB open/SQL.
    missing_db = tmp_path / "missing.db"
    with pytest.raises(ValueError):
        tool_mod.order_lookup("ORD1001'; DROP TABLE orders;--", db_path=str(missing_db))
    assert not missing_db.exists()


def test_order_lookup_read_only_connection_cannot_insert(tmp_path: Path) -> None:
    db = tmp_path / "orders.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE orders (order_id TEXT PRIMARY KEY, status TEXT, item TEXT, expected_delivery TEXT)")
    conn.execute("INSERT INTO orders VALUES ('ORD1001','shipped','Mouse','2026-04-20')")
    conn.commit()
    conn.close()

    ro_conn = tool_mod._open_orders_db_read_only(db)
    try:
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("INSERT INTO orders VALUES ('ORD9999','x','y','z')")
    finally:
        ro_conn.close()
