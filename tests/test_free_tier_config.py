"""Free Tier-only configuration guardrails (offline, real enforcement)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import config
from app.config import FREE_TIER_MODEL_IDS, MODEL_SETTING_FIELDS, Settings
from app.core.router import route
from app.main import create_app
from app.monitoring.cost import load_prices
from eval._common import models_for_strategy

pytestmark = pytest.mark.free_tier_enforcement

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SELECTED_MODELS = {
    "MODEL_SIMPLE": "gemini-3.5-flash-lite",
    "MODEL_MEDIUM": "gemini-3.8-flash",
    "MODEL_COMPLEX": "gemini-helium",
    "MODEL_JUDGE": "gemini-4-hydrogen",
}
PAID_MODEL_IDS = ("gemini-4-carbon", "gemini-4-neon")


def make_settings(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "gateway_api_key": "test-key",
        "model_simple": SELECTED_MODELS["MODEL_SIMPLE"],
        "model_medium": SELECTED_MODELS["MODEL_MEDIUM"],
        "model_complex": SELECTED_MODELS["MODEL_COMPLEX"],
        "model_judge": SELECTED_MODELS["MODEL_JUDGE"],
    }
    base.update(overrides)
    return Settings(**base)


def test_selected_models_are_verified_free_tier_ids() -> None:
    settings = make_settings()

    assert set(SELECTED_MODELS.values()).issubset(FREE_TIER_MODEL_IDS)
    assert settings.model_simple == SELECTED_MODELS["MODEL_SIMPLE"]
    assert settings.model_medium == SELECTED_MODELS["MODEL_MEDIUM"]
    assert settings.model_complex == SELECTED_MODELS["MODEL_COMPLEX"]
    assert settings.model_judge == SELECTED_MODELS["MODEL_JUDGE"]


def test_judge_is_independent_from_generation_models() -> None:
    settings = make_settings()

    assert settings.model_judge not in {
        settings.model_simple,
        settings.model_medium,
        settings.model_complex,
    }


@pytest.mark.parametrize("field", MODEL_SETTING_FIELDS)
@pytest.mark.parametrize("paid_model", PAID_MODEL_IDS)
def test_paid_model_is_rejected_for_every_role(field: str, paid_model: str) -> None:
    with pytest.raises(ValidationError, match="Free Tier"):
        make_settings(**{field: paid_model})


@pytest.mark.parametrize("unknown_model", ("gemini-unverified", "gemini-3.8-flash-preview"))
def test_unknown_or_preview_model_is_rejected(unknown_model: str) -> None:
    with pytest.raises(ValidationError, match="Free Tier"):
        make_settings(model_complex=unknown_model)


@pytest.mark.parametrize("field", ("model_simple", "model_medium", "model_complex"))
def test_duplicate_judge_is_rejected(field: str) -> None:
    duplicate_model = getattr(make_settings(), field)
    with pytest.raises(ValidationError, match="self-grading"):
        make_settings(model_judge=duplicate_model)


def test_environment_variable_cannot_disable_enforcement(monkeypatch) -> None:
    assert "strict_free_tier_only" not in Settings.model_fields

    monkeypatch.setenv("STRICT_FREE_TIER_ONLY", "false")
    monkeypatch.setenv("MODEL_SIMPLE", "gemini-4-carbon")
    monkeypatch.setenv("MODEL_MEDIUM", "gemini-4-neon")
    monkeypatch.setenv("MODEL_COMPLEX", "gemini-4-carbon")
    monkeypatch.setenv("MODEL_JUDGE", "gemini-4-neon")

    with pytest.raises(ValidationError, match="Free Tier"):
        Settings(_env_file=None)


def test_supplied_settings_cannot_bypass_create_app() -> None:
    # model_construct bypasses Settings validators, simulating a caller that
    # hands create_app an unvalidated or mutated Settings object.
    paid_settings = Settings.model_construct(
        gateway_api_key="test-key",
        model_simple="gemini-4-carbon",
        model_medium=SELECTED_MODELS["MODEL_MEDIUM"],
        model_complex=SELECTED_MODELS["MODEL_COMPLEX"],
        model_judge=SELECTED_MODELS["MODEL_JUDGE"],
    )
    with pytest.raises(ValueError, match="Free Tier"):
        create_app(settings=paid_settings)

    duplicate_judge_settings = Settings.model_construct(
        gateway_api_key="test-key",
        model_simple=SELECTED_MODELS["MODEL_SIMPLE"],
        model_medium=SELECTED_MODELS["MODEL_MEDIUM"],
        model_complex=SELECTED_MODELS["MODEL_COMPLEX"],
        model_judge=SELECTED_MODELS["MODEL_SIMPLE"],
    )
    with pytest.raises(ValueError, match="self-grading"):
        create_app(settings=duplicate_judge_settings)


def test_routing_fallback_agent_and_evaluation_only_use_allowlisted_models() -> None:
    settings = make_settings()

    for question in ("Hi", "Explain this", "Debug this service"):
        decision = route(question, "auto", settings)
        assert decision.model in FREE_TIER_MODEL_IDS
        assert not decision.fallback_model or decision.fallback_model in FREE_TIER_MODEL_IDS

    for strategy in ("cheap", "strong"):
        decision = route("Debug this service", strategy, settings)
        assert decision.model in FREE_TIER_MODEL_IDS
        assert not decision.fallback_model or decision.fallback_model in FREE_TIER_MODEL_IDS

    for strategy in ("auto", "cheap", "strong"):
        assert set(models_for_strategy(settings, strategy)).issubset(FREE_TIER_MODEL_IDS)

    assert settings.model_judge in FREE_TIER_MODEL_IDS
    assert config.FREE_TIER_MODEL_IDS == FREE_TIER_MODEL_IDS


def test_prices_json_matches_selected_free_models() -> None:
    raw = json.loads((PROJECT_ROOT / "prices.json").read_text(encoding="utf-8"))

    assert "_note" in raw
    assert "Local estimates only" in raw["_note"]
    assert isinstance(raw["notional"], bool)

    for model in SELECTED_MODELS.values():
        assert raw[model] == {"input_per_1m": 0.0, "output_per_1m": 0.0}

    prices = load_prices("prices.json")
    assert set(prices) == set(SELECTED_MODELS.values())
    assert all(entry["input_per_1m"] == 0.0 and entry["output_per_1m"] == 0.0 for entry in prices.values())
