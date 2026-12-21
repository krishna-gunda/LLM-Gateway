"""Freeze eval/test.json by validating it and writing its SHA-256 sidecar."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

from app.evaluation.dataset import load_dataset

from eval._common import CATEGORY_COUNTS, TEST_DATASET, TEST_HASH_FILE, sha256_file

Emit = Callable[[str], None]


def freeze(dataset_path: Path, hash_path: Path, emit: Emit) -> int:
    """Return 0 on success; never writes the hash file on failure."""
    try:
        cases = load_dataset(dataset_path)
    except ValueError as exc:
        emit(f"ERROR: {exc}")
        return 2

    counts = Counter(case.category for case in cases)
    problems = [
        f"{name}: expected {expected}, found {counts.get(name, 0)}"
        for name, expected in CATEGORY_COUNTS.items()
        if counts.get(name, 0) != expected
    ]
    if len(cases) != sum(CATEGORY_COUNTS.values()):
        problems.append(f"total: expected {sum(CATEGORY_COUNTS.values())}, found {len(cases)}")
    if problems:
        emit("ERROR: category counts do not match the frozen dataset:")
        for problem in problems:
            emit(f"  {problem}")
        return 3

    digest = sha256_file(dataset_path)
    try:
        hash_path.write_text(digest + "\n", encoding="utf-8")
    except OSError as exc:
        emit(f"ERROR: cannot write {hash_path}: {type(exc).__name__}")
        return 4

    emit(f"Validated {len(cases)} cases:")
    for name in ("simple", "medium", "complex", "agent"):
        emit(f"  {name}: {counts[name]}")
    emit(f"Wrote {hash_path} ({digest})")
    return 0


def main(argv: Sequence[str] | None = None, emit: Emit | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=TEST_DATASET)
    parser.add_argument("--hash-file", type=Path, default=None)
    args = parser.parse_args(argv)
    hash_path = args.hash_file or args.dataset.with_suffix(".sha256")
    return freeze(args.dataset, hash_path, emit or print)


if __name__ == "__main__":
    sys.exit(main())
