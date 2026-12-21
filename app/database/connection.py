"""Database engine creation and startup table setup (Phase 6).

Relative SQLite paths are resolved against the project root so the same config
works from the API and from scripts regardless of the current directory.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

from app.database.models import Base

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SQLITE_BUSY_TIMEOUT_MS = 30_000


def resolve_database_url(database_url: str) -> str:
    """Return an absolute SQLite URL, creating the parent folder if needed."""
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        return database_url

    raw_path = database_url[len(prefix) :]
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"{prefix}{path}"


def create_db_engine(database_url: str) -> Engine:
    """Create an engine with a 30s busy timeout for SQLite writes."""
    url = resolve_database_url(database_url)
    connect_args = {"timeout": SQLITE_BUSY_TIMEOUT_MS / 1000} if url.startswith("sqlite:") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)

    if url.startswith("sqlite:"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()

    return engine


def create_tables(engine: Engine) -> None:
    """Create tables at startup. No migrations are used in this phase."""
    Base.metadata.create_all(engine)
