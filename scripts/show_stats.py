"""Print simple analytics from the gateway SQLite database (Phase 6).

No dashboard, no secrets, no question text. Costs are labelled as covering only
calls with a known price; calls with missing prices are shown separately.
"""

from __future__ import annotations

import argparse
import json

from app.config import Settings
from app.database.connection import create_db_engine
from app.database.repository import Repository
from app.monitoring.counters import get_persistence_write_failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Show SmartLLM Gateway stats")
    parser.add_argument(
        "--eval-run-id",
        default=None,
        help="Show rows for one eval run instead of normal traffic",
    )
    parser.add_argument(
        "--include-eval",
        action="store_true",
        help="Include eval rows in the aggregates",
    )
    args = parser.parse_args()

    settings = Settings()
    repository = Repository(create_db_engine(settings.database_url))
    filters = {"eval_run_id": args.eval_run_id, "include_eval": args.include_eval}

    print("SmartLLM Gateway stats")
    print(f"database: {settings.database_url}")
    print("")
    print("overview:")
    print(json.dumps(repository.overview(**filters), indent=2, sort_keys=True))
    print("")
    print("by_model:")
    print(json.dumps(repository.by_model(**filters), indent=2, sort_keys=True))
    print("")
    print("reliability:")
    print(json.dumps(repository.reliability(**filters), indent=2, sort_keys=True))
    print("")
    print(f"persistence_write_failures: {get_persistence_write_failures()}")


if __name__ == "__main__":
    main()
