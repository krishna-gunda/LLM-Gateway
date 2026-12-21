"""A small in-memory rate limiter.

It remembers request times per API key for the last minute (a "sliding window").
This is simple and good enough for one server process. It resets when the app
restarts, which is fine for Phase 1.
"""

from collections import deque
from threading import Lock
from time import monotonic


class RateLimiter:
    """Limit how many requests a key can make in a rolling time window."""

    def __init__(
        self,
        limit: int,
        window_seconds: float = 60.0,
        clock=monotonic,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0")
        self.limit = limit
        self.window_seconds = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def allow(self, key: str) -> bool:
        """Return True if this request is allowed, otherwise False.

        We only record the request when it is allowed. That means rejected
        requests do not "use up" the limit.
        """
        now = self._clock()
        cutoff = now - self.window_seconds

        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                hits = deque()
                self._hits[key] = hits

            # Drop timestamps older than the time window.
            while hits and hits[0] <= cutoff:
                hits.popleft()

            if len(hits) >= self.limit:
                return False

            hits.append(now)
            return True

    def reset(self) -> None:
        """Clear all stored timestamps (useful for tests)."""
        with self._lock:
            self._hits.clear()
