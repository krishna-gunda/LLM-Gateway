"""Small thread-safe in-memory response cache (Phase 6).

Only successful, non-agent responses are cached. The cache key is a SHA-256 of
the strategy, normalized question and primary/fallback model IDs. Questions are
never logged.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("app.core.cache")


@dataclass
class CacheEntry:
    stored_at: float
    value: dict[str, Any]


class ResponseCache:
    """TTL + max-entry cache with oldest-first eviction."""

    def __init__(
        self,
        *,
        enabled: bool,
        ttl_seconds: int,
        max_entries: int,
        clock=lambda: time.monotonic(),
    ) -> None:
        self.enabled = bool(enabled)
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = int(max_entries)
        self._clock = clock
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def normalize_question(question: str) -> str:
        return " ".join((question or "").strip().lower().split())

    @classmethod
    def make_key(
        cls,
        *,
        strategy: str,
        question: str,
        primary_model: str,
        fallback_model: str,
    ) -> str:
        raw = "\x00".join(
            [
                strategy or "",
                cls.normalize_question(question),
                primary_model or "",
                fallback_model or "",
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if now - entry.stored_at > self.ttl_seconds:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return dict(entry.value)

    def set(self, key: str, value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        now = self._clock()
        with self._lock:
            self._entries[key] = CacheEntry(stored_at=now, value=dict(value))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
