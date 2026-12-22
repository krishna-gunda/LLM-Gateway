"""Shared Phase 7b helpers. No secrets are ever written to these files."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.connection import create_db_engine, resolve_database_url
from app.database.models import EvalRunRow
from app.database.repository import RUN_ID_PATTERN, Repository
from app.monitoring.cost import resolve_prices_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"
TEST_DATASET = EVAL_DIR / "test.json"
TEST_HASH_FILE = EVAL_DIR / "test.sha256"
CLASSIFIER_FILE = PROJECT_ROOT / "app" / "core" / "classifier.py"
SCORING_FILES = [
    PROJECT_ROOT / "app" / "evaluation" / "rules.py",
    PROJECT_ROOT / "app" / "evaluation" / "scoring.py",
    PROJECT_ROOT / "app" / "evaluation" / "judge.py",
]

VALID_STRATEGIES = ("auto", "cheap", "strong")
CATEGORY_ORDER = ("simple", "medium", "complex", "agent")
CATEGORY_COUNTS = {"simple": 15, "medium": 15, "complex": 10, "agent": 10}

Emit = Callable[[str], None]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_file(path: str | Path, *, required: bool = True) -> str:
    """Return a file's SHA-256. Missing files are an error unless optional."""
    file_path = Path(path)
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        if required:
            raise ValueError(f"Cannot read {file_path}: {type(exc).__name__}") from None
        return ""
    return hashlib.sha256(data).hexdigest()


def sha256_files(paths: list[str | Path]) -> str:
    """Hash files in order (bytes concatenated) for a stable combined fingerprint."""
    digest = hashlib.sha256()
    for path in paths:
        file_path = Path(path)
        try:
            data = file_path.read_bytes()
        except OSError as exc:
            raise ValueError(f"Cannot read {file_path}: {type(exc).__name__}") from None
        digest.update(data)
    return digest.hexdigest()


def display_path(path: str | Path) -> str:
    """Show project-relative paths in metadata; keep outside paths explicit."""
    candidate = Path(path)
    resolved = candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)
    try:
        return resolved.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(candidate)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    file_path.write_text(text, encoding="utf-8")


def read_json(path: str | Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def meta_path(run_id: str, results_dir: str | Path = RESULTS_DIR) -> Path:
    return Path(results_dir) / f"{run_id}.meta.json"


def load_meta(run_id: str, results_dir: str | Path = RESULTS_DIR) -> dict[str, Any] | None:
    return read_json(meta_path(run_id, results_dir))


def git_commit() -> str | None:
    """Best-effort commit hash; None is fine outside a git checkout."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {raw!r}")
    return value


def validate_run_id(run_id: str) -> str:
    if not RUN_ID_PATTERN.fullmatch(str(run_id)):
        raise ValueError(f"run id must match {RUN_ID_PATTERN.pattern}, got {run_id!r}")
    return str(run_id)


def create_repository(settings: Any) -> Repository:
    """Open the same database the running gateway uses; create tables if absent."""
    engine = create_db_engine(resolve_database_url(str(settings.database_url)))
    repository = Repository(engine)
    repository.create_tables()
    return repository


def get_eval_run(repository: Repository, run_id: str) -> dict[str, Any] | None:
    """Read-only run lookup; repository.py stays unchanged."""
    with Session(repository.engine) as session:
        row = session.scalar(select(EvalRunRow).where(EvalRunRow.run_id == str(run_id)))
        return repository._run_dict(row) if row is not None else None


def models_for_strategy(settings: Any, strategy: str) -> list[str]:
    if strategy == "cheap":
        tested = [settings.model_simple]
    elif strategy == "strong":
        tested = [settings.model_complex]
    else:
        tested = [settings.model_simple, settings.model_medium, settings.model_complex]
    models = [str(value).strip() for value in tested if str(value or "").strip()]
    judge = str(getattr(settings, "model_judge", "") or "").strip()
    if judge and judge not in models:
        models.append(judge)
    return models


def warn_if_self_grading(settings: Any, emit: Emit) -> None:
    judge = str(getattr(settings, "model_judge", "") or "").strip()
    if not judge:
        return
    labels = {
        "MODEL_SIMPLE": str(getattr(settings, "model_simple", "") or "").strip(),
        "MODEL_MEDIUM": str(getattr(settings, "model_medium", "") or "").strip(),
        "MODEL_COMPLEX": str(getattr(settings, "model_complex", "") or "").strip(),
    }
    for label, model in labels.items():
        if model and model.casefold() == judge.casefold():
            emit(
                f"WARNING: MODEL_JUDGE ({judge}) is also {label} ({model}); "
                "the judge may grade itself."
            )


def warn_if_low_pace(pace_seconds: float, rate_limit_per_minute: int, emit: Emit) -> None:
    try:
        limit = int(rate_limit_per_minute)
    except (TypeError, ValueError):
        return
    if limit <= 0:
        return
    threshold = 60.0 / limit
    if pace_seconds < threshold:
        emit(
            f"WARNING: pace {pace_seconds:g}s is below 60/RATE_LIMIT_PER_MINUTE "
            f"({threshold:g}s)."
        )


def make_meta(
    *,
    run_id: str,
    strategy: str,
    dataset_path: str | Path,
    dataset_sha256: str,
    settings: Any,
    pace_seconds: float,
    cooldown_seconds: float,
    allow_changed_dataset: bool,
    classifier_sha256: str,
    prices_sha256: str,
    scoring_sha256: str = "",
    started_at: str | None = None,
    commit: str | None = None,
) -> dict[str, Any]:
    return {
        "run_id": str(run_id),
        "strategy": str(strategy),
        "dataset_path": display_path(dataset_path),
        "dataset_sha256": str(dataset_sha256),
        "started_at": started_at or now_iso(),
        "finished_at": None,
        "git_commit": git_commit() if commit is None else commit,
        "MODEL_SIMPLE": str(getattr(settings, "model_simple", "") or ""),
        "MODEL_MEDIUM": str(getattr(settings, "model_medium", "") or ""),
        "MODEL_COMPLEX": str(getattr(settings, "model_complex", "") or ""),
        "MODEL_JUDGE": str(getattr(settings, "model_judge", "") or ""),
        "pace_seconds": float(pace_seconds),
        "cooldown_seconds": float(cooldown_seconds),
        "allow_changed_dataset": bool(allow_changed_dataset),
        "python_version": platform.python_version(),
        "classifier_sha256": str(classifier_sha256),
        "prices_sha256": str(prices_sha256),
        "scoring_sha256": str(scoring_sha256),
    }


def resolve_price_file(settings: Any) -> Path:
    return resolve_prices_path(str(getattr(settings, "prices_path", "prices.json")))
