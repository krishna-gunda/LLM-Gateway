"""Human review CLI for NEEDS_REVIEW eval results."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Sequence

from app.evaluation.scoring import apply_human_override

from eval._common import Emit, create_repository

REVIEW_STATUSES = ("PASS", "FAIL")


def list_cases(
    run_id: str,
    *,
    repository: Any | None = None,
    settings: Any | None = None,
    emit: Emit | None = None,
) -> int:
    emit = emit or print
    repository = repository or create_repository(settings)
    rows = [
        row
        for row in repository.results_for_run(run_id)
        if apply_human_override(str(row["final_status"]), row.get("human_status")) == "NEEDS_REVIEW"
    ]
    if not rows:
        emit(f"No NEEDS_REVIEW cases for {run_id}.")
        return 0
    for row in rows:
        emit(
            f"{row['test_case_id']} | {row.get('reason') or ''} | {row.get('answer_excerpt') or ''}"
        )
    return len(rows)


def set_status(
    run_id: str,
    case_id: str,
    status: str,
    note: str | None,
    *,
    repository: Any | None = None,
    settings: Any | None = None,
    emit: Emit | None = None,
) -> dict[str, Any]:
    emit = emit or print
    status = str(status).strip().upper()
    if status not in REVIEW_STATUSES:
        raise ValueError(f"status must be one of {', '.join(REVIEW_STATUSES)}, got {status!r}")
    repository = repository or create_repository(settings)
    known = {str(row["test_case_id"]) for row in repository.results_for_run(run_id)}
    if case_id not in known:
        raise ValueError(f"unknown case {case_id!r} for run {run_id!r}")
    result = repository.set_human_status(run_id, case_id, status, note)
    emit(f"Set {run_id}/{case_id} to {status}")
    return result


def main(
    argv: Sequence[str] | None = None,
    *,
    repository: Any | None = None,
    settings: Any | None = None,
    emit: Emit | None = None,
) -> int:
    from app.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list")
    list_parser.add_argument("--run", required=True)

    set_parser = subparsers.add_parser("set")
    set_parser.add_argument("--run", required=True)
    set_parser.add_argument("--case", required=True)
    set_parser.add_argument("--status", required=True)
    set_parser.add_argument("--note", default="")

    args = parser.parse_args(argv)
    emit = emit or print
    settings = settings or Settings()
    try:
        if args.command == "list":
            list_cases(args.run, repository=repository, settings=settings, emit=emit)
        else:
            set_status(
                args.run,
                args.case,
                args.status,
                args.note,
                repository=repository,
                settings=settings,
                emit=emit,
            )
    except ValueError as exc:
        emit(f"ERROR: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
