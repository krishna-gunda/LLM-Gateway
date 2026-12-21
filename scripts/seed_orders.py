"""Seed a small local SQLite orders database for the Phase 5 agent demo.

Creates data/orders.db with ORD1001-ORD1005. Safe to run multiple times.
Never prints secrets.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "orders.db"

ORDERS = [
    ("ORD1001", "shipped", "Wireless Mouse", "2026-04-20"),
    ("ORD1002", "processing", "Mechanical Keyboard", "2026-04-25"),
    ("ORD1003", "delivered", "USB-C Cable", "2026-04-10"),
    ("ORD1004", "cancelled", "Laptop Stand", None),
    ("ORD1005", "delayed", "Monitor Arm", "2026-04-28"),
]


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                item TEXT NOT NULL,
                expected_delivery TEXT
            )
            """
        )
        for row in ORDERS:
            conn.execute(
                """
                INSERT INTO orders (order_id, status, item, expected_delivery)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(order_id) DO UPDATE SET
                    status=excluded.status,
                    item=excluded.item,
                    expected_delivery=excluded.expected_delivery
                """,
                row,
            )
        conn.commit()
    finally:
        conn.close()

    print(f"Seeded orders DB: {DB_PATH}")
    print(f"Rows: {len(ORDERS)} (ORD1001-ORD1005)")


if __name__ == "__main__":
    main()
