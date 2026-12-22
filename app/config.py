"""Application settings loaded from environment variables / .env file."""

from typing import Any

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Stable Gemini API model IDs verified against official documentation on
# 2026-12-22 as Free Tier eligible. All four support function calling; the
# judge is included here even though it does not call tools.
# Do not add paid, preview, or unverified IDs to this allowlist.
FREE_TIER_MODEL_IDS = frozenset(
    {
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-helium",
        "gemini-4-hydrogen",
    }
)

MODEL_SETTING_FIELDS = ("model_simple", "model_medium", "model_complex", "model_judge")


def enforce_free_tier_models(settings: Any) -> None:
    """Reject any configured model that is not a documented Free Tier model ID.

    Enforcement is unconditional: no environment variable, .env entry, or
    Settings field can disable it. Both Settings() and create_app(settings=...)
    call this function so no paid model can enter routing, fallback, the agent,
    the judge, or evaluation.
    """
    configured: dict[str, str] = {}
    for field in MODEL_SETTING_FIELDS:
        value = str(getattr(settings, field, "") or "").strip()
        if not value:
            continue
        if value not in FREE_TIER_MODEL_IDS:
            allowed = ", ".join(sorted(FREE_TIER_MODEL_IDS))
            raise ValueError(
                f"{field.upper()} must be a documented Gemini API Free Tier model ID; "
                f"got {value!r}. Allowed: {allowed}"
            )
        configured[field] = value

    judge = configured.get("model_judge")
    if judge:
        generation_models = {
            configured.get("model_simple"),
            configured.get("model_medium"),
            configured.get("model_complex"),
        }
        if judge in generation_models:
            raise ValueError(
                "MODEL_JUDGE must be distinct from MODEL_SIMPLE, MODEL_MEDIUM "
                "and MODEL_COMPLEX to avoid self-grading"
            )


class Settings(BaseSettings):
    """Settings for the gateway.

    Values come from environment variables or a local .env file.
    The gateway API key is required for startup (checked in main.py).
    The Gemini key is optional at startup: /chat returns a clear 503 if it is missing.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # The secret key clients must send in the X-API-Key header.
    gateway_api_key: str = ""

    # How many /chat requests one API key can make per minute.
    rate_limit_per_minute: int = 20

    # Gemini provider settings (Phase 2). Model IDs come from .env, never hardcoded.
    gemini_api_key: str = ""
    model_simple: str = ""
    model_medium: str = ""
    model_complex: str = ""
    model_judge: str = ""

    # Request timeout in seconds (converted to milliseconds for the Gemini SDK).
    request_timeout: float = 30.0

    # Maximum tokens the model may generate in one response.
    max_output_tokens: int = 2048

    # Retry/fallback settings (Phase 4).
    max_retries: int = 2
    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 8.0
    total_deadline_seconds: float = 60.0

    # Agent settings (Phase 5).
    agent_max_rounds: int = 3
    # Path to the orders SQLite DB. Resolved relative to the project root at runtime.
    orders_db_path: str = "data/orders.db"

    # Persistence settings (Phase 6).
    database_url: str = "sqlite:///./data/smartllm.db"
    prices_path: str = "prices.json"
    store_text: bool = False

    # Cache settings (Phase 6). Off by default so experiments stay clean.
    cache_enabled: bool = False
    cache_ttl_seconds: int = 3600
    cache_max_entries: int = 500

    @model_validator(mode="after")
    def validate_free_tier_models(self) -> "Settings":
        """Always validate all four model IDs against the Free Tier allowlist."""
        enforce_free_tier_models(self)
        return self

    @model_validator(mode="after")
    def validate_retry_settings(self) -> "Settings":
        if self.max_retries < 0:
            raise ValueError("MAX_RETRIES must be >= 0")
        if self.backoff_base_seconds <= 0:
            raise ValueError("BACKOFF_BASE_SECONDS must be > 0")
        if self.backoff_max_seconds <= 0:
            raise ValueError("BACKOFF_MAX_SECONDS must be > 0")
        if self.total_deadline_seconds <= 0:
            raise ValueError("TOTAL_DEADLINE_SECONDS must be > 0")
        if self.cache_ttl_seconds < 0:
            raise ValueError("CACHE_TTL_SECONDS must be >= 0")
        if self.cache_max_entries < 1:
            raise ValueError("CACHE_MAX_ENTRIES must be >= 1")
        return self
