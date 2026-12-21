"""Routing policy (Phase 3).

This file is just a plain mapping (data/rules), not code that calls models.
It says which model profile to use for each category, and which profile would
be the fallback later. Fallback is DATA ONLY for now (not executed).
"""

from __future__ import annotations

from dataclasses import dataclass

from app.core.classifier import Category

# Profile names are simple labels we use in logs/decisions.
PROFILE_SIMPLE = "simple"
PROFILE_MEDIUM = "medium"
PROFILE_COMPLEX = "complex"


@dataclass(frozen=True)
class RouteProfile:
    """Which configured model setting to use for a profile."""

    profile: str
    settings_field: str


# Category -> primary profile.
CATEGORY_TO_PROFILE: dict[Category, RouteProfile] = {
    "simple": RouteProfile(profile=PROFILE_SIMPLE, settings_field="model_simple"),
    "medium": RouteProfile(profile=PROFILE_MEDIUM, settings_field="model_medium"),
    "complex": RouteProfile(profile=PROFILE_COMPLEX, settings_field="model_complex"),
}

# Category -> fallback profile (data only; not executed in Phase 3).
FALLBACK_PROFILE: dict[Category, RouteProfile] = {
    "simple": RouteProfile(profile=PROFILE_MEDIUM, settings_field="model_medium"),
    "medium": RouteProfile(profile=PROFILE_COMPLEX, settings_field="model_complex"),
    "complex": RouteProfile(profile=PROFILE_MEDIUM, settings_field="model_medium"),
}


def profile_for_category(category: Category) -> RouteProfile:
    return CATEGORY_TO_PROFILE[category]


def fallback_profile_for_category(category: Category) -> RouteProfile:
    return FALLBACK_PROFILE[category]
