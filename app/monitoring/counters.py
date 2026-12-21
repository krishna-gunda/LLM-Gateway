"""Small in-memory operational counters (Phase 6)."""

from __future__ import annotations

import threading


class Counter:
    """Thread-safe integer counter that lives only in this process."""

    def __init__(self) -> None:
        self._value = 0
        self._lock = threading.Lock()

    def increment(self, amount: int = 1) -> None:
        with self._lock:
            self._value += amount

    def get(self) -> int:
        with self._lock:
            return self._value

    def reset(self) -> None:
        with self._lock:
            self._value = 0


# Shared by create_app() and scripts in the same process.
persistence_write_failures = Counter()


def get_persistence_write_failures() -> int:
    return persistence_write_failures.get()
