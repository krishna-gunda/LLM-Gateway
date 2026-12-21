"""Cost estimation from token usage and a small local price map (Phase 6).

No prices are invented. If a model has no configured price, its estimated cost
is None and callers must report price_missing=true.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.database.connection import PROJECT_ROOT

PriceMap = dict[str, dict[str, float]]


def resolve_prices_path(path: str) -> Path:
    """Resolve a relative prices file against the project root."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def load_prices(path: str) -> PriceMap:
    """Load prices.json. Missing/invalid files mean an empty price map."""
    file_path = resolve_prices_path(path)
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}

    if not isinstance(data, dict):
        return {}

    prices: PriceMap = {}
    for model, value in data.items():
        if not isinstance(model, str) or not isinstance(value, dict):
            continue
        entry: dict[str, float] = {}
        for key in ("input_per_1m", "output_per_1m"):
            raw = value.get(key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0:
                entry[key] = float(raw)
        if "input_per_1m" in entry and "output_per_1m" in entry:
            prices[model] = entry
    return prices


def estimate_call_cost(
    *,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    prices: PriceMap,
) -> tuple[float | None, bool]:
    """Return (estimated_cost, price_missing) for one successful call."""
    price = prices.get(model)
    if price is None:
        return None, True
    input_cost = (input_tokens or 0) * price["input_per_1m"] / 1_000_000
    # Gemini thinking tokens are already included in output_tokens.
    output_cost = (output_tokens or 0) * price["output_per_1m"] / 1_000_000
    return input_cost + output_cost, False


def response_cost(costs: list[float | None], price_missing: list[bool], *, cache_hit: bool) -> tuple[float | None, bool]:
    """Return the response-level estimate and missing-price flag.

    If any successful call had no price, the whole request's cost is None so a
    partial number is never presented as complete.
    """
    if cache_hit:
        return 0.0, False
    if any(price_missing) or None in costs:
        return None, True
    return sum(costs), False
