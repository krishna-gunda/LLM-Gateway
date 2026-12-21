"""Tests for routing policy and router (Phase 3)."""

import ast
from pathlib import Path

from app.config import Settings
from app.core.router import route
from app.core.routing_policy import fallback_profile_for_category, profile_for_category


def make_settings(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "gateway_api_key": "test-key",
        "gemini_api_key": "gemini-test",
        "model_simple": "m-simple",
        "model_medium": "m-medium",
        "model_complex": "m-complex",
        "model_judge": "m-judge",
    }
    base.update(overrides)
    return Settings(**base)


def test_routing_policy_primary_mapping() -> None:
    assert profile_for_category("simple").settings_field == "model_simple"
    assert profile_for_category("medium").settings_field == "model_medium"
    assert profile_for_category("complex").settings_field == "model_complex"


def test_routing_policy_fallback_mapping_data_only() -> None:
    assert fallback_profile_for_category("simple").settings_field == "model_medium"
    assert fallback_profile_for_category("medium").settings_field == "model_complex"
    assert fallback_profile_for_category("complex").settings_field == "model_medium"


def test_router_auto_uses_classification_and_policy() -> None:
    settings = make_settings(model_simple="s-model", model_medium="m-model", model_complex="c-model")

    decision = route("Debug this service", "auto", settings)

    assert decision.category == "complex"
    assert decision.profile == "complex"
    assert decision.model == "c-model"
    assert decision.fallback_model == "m-model"
    assert "debug" in decision.reason.lower()


def test_router_cheap_and_strong_override_classification() -> None:
    settings = make_settings(model_simple="s-model", model_medium="m-model", model_complex="c-model")
    question = "Debug this service"  # would be complex in auto mode

    cheap = route(question, "cheap", settings)
    strong = route(question, "strong", settings)

    assert cheap.category is None
    assert cheap.profile == "simple"
    assert cheap.model == "s-model"
    assert cheap.fallback_model == "m-model"
    assert cheap.reason == "strategy=cheap override"

    assert strong.category is None
    assert strong.profile == "complex"
    assert strong.model == "c-model"
    assert strong.fallback_model == "m-model"
    assert strong.reason == "strategy=strong override"


def test_router_uses_models_from_settings() -> None:
    settings = make_settings(model_simple="fake-simple-id", model_medium="fake-medium-id", model_complex="fake-complex-id")

    assert route("Hi", "auto", settings).model == "fake-simple-id"
    assert route("Explain this", "auto", settings).model == "fake-medium-id"
    assert route("Debug this", "auto", settings).model == "fake-complex-id"


def test_classifier_and_router_do_not_import_provider() -> None:
    # Simple import-independence check: classifier/router/policy must not import provider modules.
    project_root = Path(__file__).resolve().parents[1]
    files = [
        project_root / "app" / "core" / "classifier.py",
        project_root / "app" / "core" / "routing_policy.py",
        project_root / "app" / "core" / "router.py",
    ]

    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "providers" not in alias.name
                    assert alias.name != "google"
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "providers" not in mod
                assert not mod.startswith("google")
