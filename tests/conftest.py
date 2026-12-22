"""Global test isolation for Phase 6.

Every test gets its own temporary gateway SQLite database and prices file.
The real data/smartllm.db is snapshotted before tests and checked afterwards.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app import config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_DB_PATH = PROJECT_ROOT / "data" / "smartllm.db"


def real_db_snapshot() -> tuple[bool, int | None, int | None, str | None]:
    """Return (exists, size, mtime_ns, sha256) for the real gateway DB."""
    if not REAL_DB_PATH.exists():
        return (False, None, None, None)
    data = REAL_DB_PATH.read_bytes()
    return (True, len(data), REAL_DB_PATH.stat().st_mtime_ns, hashlib.sha256(data).hexdigest())


_REAL_DB_BASELINE = real_db_snapshot()


@pytest.fixture(scope="session")
def real_db_baseline():
    """Baseline snapshot taken before any test runs."""
    return _REAL_DB_BASELINE


@pytest.fixture(autouse=True)
def isolate_gateway_database(monkeypatch, tmp_path, real_db_baseline):
    """Point every test at a fresh temp DB and verify the real DB is untouched."""
    db_path = tmp_path / "smartllm.db"
    prices_path = tmp_path / "prices.json"
    prices_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("PRICES_PATH", str(prices_path))

    yield

    assert real_db_snapshot() == real_db_baseline, (
        "A test created or modified data/smartllm.db; tests must use temp databases only"
    )


@pytest.fixture(autouse=True)
def allow_legacy_test_model_ids(monkeypatch, request):
    """Isolate legacy placeholder model IDs to pytest only.

    Production validation is unconditional and has no env/setting bypass.
    Tests marked @pytest.mark.free_tier_enforcement opt out of this patch so
    they exercise the real validator. monkeypatch reverts the patch per test.
    """
    if request.node.get_closest_marker("free_tier_enforcement"):
        return
    monkeypatch.setattr(config, "enforce_free_tier_models", lambda settings: None)
