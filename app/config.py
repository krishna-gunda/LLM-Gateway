"""Application settings loaded from environment variables / .env file."""

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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
