"""Router (Phase 3).

The router combines:
- strategy (cheap/auto/strong) from the request
- classifier result (only for auto)
- routing policy (category -> model profile)

It returns a RoutingDecision. It does NOT call the provider/model.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.core.classifier import Category, classify
from app.core.routing_policy import (
    PROFILE_COMPLEX,
    PROFILE_SIMPLE,
    fallback_profile_for_category,
    profile_for_category,
)


@dataclass(frozen=True)
class RoutingDecision:
    """The router's final choice for one request."""

    category: Category | None
    profile: str
    model: str
    fallback_model: str
    reason: str


def _model_from_settings(settings: Settings, field_name: str) -> str:
    # Model IDs come from settings/env only.
    return str(getattr(settings, field_name, "") or "").strip()


def _decision_for_category(category: Category, reason: str) -> tuple[str, str, str, str]:
    profile = profile_for_category(category)
    fallback = fallback_profile_for_category(category)
    return profile.profile, profile.settings_field, fallback.settings_field, reason


def route(question: str, strategy: str, settings: Settings) -> RoutingDecision:
    """Choose a model/profile for this request.

    - auto: classify the question, then apply the policy.
    - cheap: always use the simple profile.
    - strong: always use the complex profile.
    """
    if strategy == "cheap":
        profile = PROFILE_SIMPLE
        model = _model_from_settings(settings, "model_simple")
        fallback_model = _model_from_settings(settings, "model_medium")
        return RoutingDecision(
            category=None,
            profile=profile,
            model=model,
            fallback_model=fallback_model,
            reason="strategy=cheap override",
        )

    if strategy == "strong":
        profile = PROFILE_COMPLEX
        model = _model_from_settings(settings, "model_complex")
        fallback_model = _model_from_settings(settings, "model_medium")
        return RoutingDecision(
            category=None,
            profile=profile,
            model=model,
            fallback_model=fallback_model,
            reason="strategy=strong override",
        )

    # auto
    classification = classify(question)
    profile_name, model_field, fallback_field, _ = _decision_for_category(
        classification.category, classification.reason
    )
    return RoutingDecision(
        category=classification.category,
        profile=profile_name,
        model=_model_from_settings(settings, model_field),
        fallback_model=_model_from_settings(settings, fallback_field),
        reason=classification.reason,
    )
