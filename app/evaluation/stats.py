"""Small pure statistics helpers (Phase 7a). No new dependencies."""

from __future__ import annotations

import math

from app.database.repository import nearest_rank

__all__ = ["wilson_interval", "pass_rate", "nearest_rank"]


def wilson_interval(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    if passed < 0 or passed > total:
        raise ValueError("passed must be between 0 and total")

    proportion = passed / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return (centre - margin, centre + margin)


def pass_rate(passed: int, total: int) -> float | None:
    """Passed / total. The caller must exclude ERROR cases from total."""
    if total <= 0:
        return None
    if passed < 0 or passed > total:
        raise ValueError("passed must be between 0 and total")
    return passed / total
