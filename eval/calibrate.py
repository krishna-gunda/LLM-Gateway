"""Blind judge-label export and agreement import (Phase 7b)."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from app.evaluation.dataset import load_dataset

from eval._common import (
    CATEGORY_ORDER,
    RESULTS_DIR,
    Emit,
    create_repository,
    load_meta,
)

EXPORT_COLUMNS = [
    "run_id",
    "case_id",
    "question",
    "expected_answer",
    "criteria",
    "answer_excerpt",
    "human_label",
]
VALID_LABELS = ("PASS", "FAIL")
ROUGH_NOTE = "30 labels is a rough check, not proof of accuracy."


def _sample(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
    n: int,
    seed: int,
) -> list[tuple[str, dict[str, Any]]]:
    """Round-robin over (category, run) buckets with seeded within-bucket order."""
    keys = sorted(
        grouped,
        key=lambda key: (CATEGORY_ORDER.index(key[0]) if key[0] in CATEGORY_ORDER else 99, key[1]),
    )
    buckets = {key: list(grouped[key]) for key in keys}
    rng = random.Random(seed)
    for values in buckets.values():
        rng.shuffle(values)
    selected: list[tuple[str, dict[str, Any]]] = []
    while len(selected) < n:
        added = False
        for key in keys:
            if buckets[key] and len(selected) < n:
                selected.append((key[1], buckets[key].pop(0)))
                added = True
        if not added:
            break
    return selected


def export(
    run_ids: Sequence[str],
    *,
    n: int = 30,
    seed: int = 1,
    out: str | Path = RESULTS_DIR / "judge_labeling.csv",
    repository: Any | None = None,
    settings: Any | None = None,
    results_dir: str | Path = RESULTS_DIR,
    emit: Emit | None = None,
) -> int:
    emit = emit or print
    if n <= 0:
        raise ValueError("--n must be > 0")
    repository = repository or create_repository(settings)
    all_results: dict[str, list[dict[str, Any]]] = {}
    cases_by_path: dict[str, dict[str, Any]] = {}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run_id in run_ids:
        results = [
            row for row in repository.results_for_run(run_id) if row.get("judge_verdict") is not None
        ]
        all_results[run_id] = results
        meta = load_meta(run_id, results_dir)
        if meta is None or not meta.get("dataset_path"):
            raise ValueError(f"missing dataset_path in meta file for {run_id}")
        dataset_path = str(meta["dataset_path"])
        if dataset_path not in cases_by_path:
            cases_by_path[dataset_path] = {case.id: case for case in load_dataset(dataset_path)}
        cases = cases_by_path[dataset_path]
        for result in results:
            case = cases.get(str(result["test_case_id"]))
            if case is None:
                raise ValueError(f"unknown case {result['test_case_id']!r} in dataset {dataset_path}")
            grouped.setdefault((str(result["category"]), run_id), []).append(result)

    selected = _sample(grouped, n, seed)
    destination = Path(out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPORT_COLUMNS)
        writer.writeheader()
        for run_id, result in selected:
            case = cases_by_path[str(load_meta(run_id, results_dir)["dataset_path"])][
                str(result["test_case_id"])
            ]
            writer.writerow(
                {
                    "run_id": run_id,
                    "case_id": result["test_case_id"],
                    "question": case.question,
                    "expected_answer": case.expected_answer,
                    "criteria": case.criteria,
                    "answer_excerpt": result.get("answer_excerpt") or "",
                    "human_label": "",
                }
            )
    emit(f"Wrote {len(selected)} blind labels to {destination}")
    return len(selected)


def import_labels(
    path: str | Path,
    *,
    out: str | Path = RESULTS_DIR / "judge_calibration.md",
    repository: Any | None = None,
    settings: Any | None = None,
    emit: Emit | None = None,
) -> int:
    emit = emit or print
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in EXPORT_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"calibration CSV is missing columns: {', '.join(missing)}")
        rows = list(reader)

    repository = repository or create_repository(settings)
    results_by_run: dict[str, dict[str, dict[str, Any]]] = {}
    judged: list[tuple[dict[str, Any], str, str]] = []
    for row in rows:
        label = str(row.get("human_label") or "").strip().upper()
        if label not in VALID_LABELS:
            raise ValueError(f"human_label must be PASS or FAIL, got {row.get('human_label')!r}")
        run_id = str(row["run_id"])
        case_id = str(row["case_id"])
        if run_id not in results_by_run:
            results_by_run[run_id] = {
                str(item["test_case_id"]): item for item in repository.results_for_run(run_id)
            }
        result = results_by_run[run_id].get(case_id)
        if result is None:
            raise ValueError(f"unknown eval result for run_id={run_id!r}, case_id={case_id!r}")
        verdict = str(result.get("judge_verdict") or "NEEDS_REVIEW")
        judged.append((result, label, verdict))

    comparable = [(label, verdict) for _, label, verdict in judged if verdict in VALID_LABELS]
    agreements = sum(1 for label, verdict in comparable if label == verdict)
    review_count = sum(1 for _, _, verdict in judged if verdict == "NEEDS_REVIEW")
    agreement = agreements / len(comparable) if comparable else None
    confusion: Counter = Counter((label, verdict) for _, label, verdict in judged)

    lines = [
        "# Judge calibration",
        "",
        f"Human labels: {len(judged)}",
        f"Agreement on PASS/FAIL: {_format_agreement(agreement, agreements, len(comparable))}",
        f"Judge NEEDS_REVIEW (excluded from percentage): {review_count}",
        "",
        "Confusion table (human rows, judge columns): PASS | FAIL | NEEDS_REVIEW",
    ]
    for label in VALID_LABELS:
        cells = [str(confusion[(label, verdict)]) for verdict in ("PASS", "FAIL", "NEEDS_REVIEW")]
        lines.append(f"- {label}: {' | '.join(cells)}")
    lines.extend(["", "Disagreeing cases:", "", "| Run | Case | Human | Judge |", "|---|---|---|---|"])
    for result, label, verdict in judged:
        if label != verdict:
            lines.append(
                f"| {result['run_id']} | {result['test_case_id']} | {label} | {verdict} |"
            )
    lines.extend(["", ROUGH_NOTE, ""])
    destination = Path(out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    emit(f"Wrote calibration report to {destination}")
    return len(judged)


def _format_agreement(value: float | None, agreements: int, total: int) -> str:
    if value is None:
        return "N/A (no PASS/FAIL verdicts)"
    return f"{value * 100:.1f}% ({agreements}/{total})"


def main(
    argv: Sequence[str] | None = None,
    *,
    repository: Any | None = None,
    settings: Any | None = None,
    results_dir: str | Path | None = None,
    emit: Emit | None = None,
) -> int:
    from app.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--runs", required=True)
    export_parser.add_argument("--n", type=int, default=30)
    export_parser.add_argument("--seed", type=int, default=1)
    export_parser.add_argument("--out", type=Path, default=RESULTS_DIR / "judge_labeling.csv")

    import_parser = subparsers.add_parser("import")
    import_parser.add_argument("file", type=Path)
    import_parser.add_argument("--out", type=Path, default=RESULTS_DIR / "judge_calibration.md")

    args = parser.parse_args(argv)
    emit = emit or print
    settings = settings or Settings()
    try:
        if args.command == "export":
            export(
                [value.strip() for value in args.runs.split(",") if value.strip()],
                n=args.n,
                seed=args.seed,
                out=args.out,
                repository=repository,
                settings=settings,
                results_dir=str(results_dir or RESULTS_DIR),
                emit=emit,
            )
        else:
            import_labels(
                args.file,
                out=args.out,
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
