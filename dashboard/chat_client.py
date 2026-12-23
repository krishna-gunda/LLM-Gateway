"""HTTP client for the Streamlit Chat Playground (calls FastAPI POST /chat)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GATEWAY_URL = "http://127.0.0.1:8000"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 65.0
DEFAULT_ANALYTICS_TIMEOUT_SECONDS = 15.0
ANALYTICS_PAGE_LIMIT = 100
MAX_QUESTION_CHARS = 4000
VALID_STRATEGIES: tuple[Literal["auto", "cheap", "strong"], ...] = ("auto", "cheap", "strong")
SAFE_REQUEST_FIELDS = (
    "request_id",
    "created_at",
    "strategy",
    "category",
    "final_model",
    "status",
    "latency_ms",
    "fallback_used",
    "cache_hit",
    "eval_run_id",
)


class GatewayBackendError(Exception):
    """Safe, secret-free error raised when remote gateway analytics fail."""


@dataclass(frozen=True)
class ChatCallOutcome:
    """Normalized result of one POST /chat call."""

    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    status_code: int | None = None


def _read_dotenv_gateway_settings(dotenv_path: Path | None = None) -> dict[str, str]:
    """Read only gateway client settings from .env if present (never Gemini keys)."""
    path = dotenv_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return {}
    try:
        values = dotenv_values(path)
    except OSError:
        return {}
    result: dict[str, str] = {}
    for key in ("GATEWAY_BASE_URL", "GATEWAY_API_KEY"):
        raw = values.get(key)
        if isinstance(raw, str) and raw.strip():
            result[key] = raw.strip()
    return result


def _has_streamlit_secrets_file() -> bool:
    """Return True only when a Streamlit secrets.toml file exists on disk."""
    candidates = (
        Path.home() / ".streamlit" / "secrets.toml",
        PROJECT_ROOT / ".streamlit" / "secrets.toml",
    )
    return any(path.is_file() for path in candidates)


def resolve_gateway_config(
    *,
    secrets: Any | None = None,
    allow_dotenv: bool = True,
    dotenv_path: Path | None = None,
) -> tuple[str, str]:
    """Resolve (base_url, api_key) from env, Streamlit secrets, or .env."""
    base_url = os.getenv("GATEWAY_BASE_URL", "").strip()
    api_key = os.getenv("GATEWAY_API_KEY", "").strip()

    # Only touch Streamlit's Secrets proxy if a secrets.toml exists (or a plain dict was passed
    # in tests); accessing st.secrets without a file makes Streamlit render an st.error banner.
    if secrets is not None and (not base_url or not api_key):
        if isinstance(secrets, dict) or _has_streamlit_secrets_file():
            try:
                if not base_url and "GATEWAY_BASE_URL" in secrets:
                    base_url = str(secrets["GATEWAY_BASE_URL"]).strip()
                if not api_key and "GATEWAY_API_KEY" in secrets:
                    api_key = str(secrets["GATEWAY_API_KEY"]).strip()
            except Exception:
                pass

    if allow_dotenv and (not base_url or not api_key):
        dotenv_vals = _read_dotenv_gateway_settings(dotenv_path)
        if not base_url:
            base_url = dotenv_vals.get("GATEWAY_BASE_URL", "")
        if not api_key:
            api_key = dotenv_vals.get("GATEWAY_API_KEY", "")

    return (base_url or DEFAULT_GATEWAY_URL).rstrip("/"), api_key


def validate_question(question: str) -> tuple[str | None, str | None]:
    """Return (trimmed_question, error_message) matching backend ChatRequest rules."""
    trimmed = (question or "").strip()
    if not trimmed:
        return None, "Please enter a question before sending."
    if len(trimmed) > MAX_QUESTION_CHARS:
        return None, f"Question must be at most {MAX_QUESTION_CHARS} characters (got {len(trimmed)})."
    return trimmed, None


def _http_error_message(status_code: int, response: httpx.Response) -> str:
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
            detail = payload["detail"]
    except Exception:
        detail = ""

    if status_code == 401:
        return "Authentication failed (HTTP 401): check GATEWAY_API_KEY."
    if status_code == 413:
        return "Request body too large (HTTP 413)."
    if status_code == 422:
        return "Invalid request (HTTP 422): check your question and selected options."
    if status_code == 429:
        if detail == "Rate limit exceeded":
            return "Gateway rate limit exceeded (HTTP 429). Too many requests per minute; wait before retrying."
        if detail == "Provider rate limit exceeded":
            return "Gemini provider rate limit or Free Tier quota exceeded (HTTP 429). Wait before retrying."
        return f"Rate limit exceeded ({detail or 'HTTP 429'}). Wait a moment before retrying."
    if status_code == 500:
        return "Gateway internal error (HTTP 500)."
    if status_code == 503:
        return f"Gateway unavailable ({detail or 'HTTP 503'}). Check that the backend provider key and models are configured."
    if status_code in (502, 504):
        return f"Provider error or timeout ({detail or f'HTTP {status_code}'})."
    return f"Gateway returned HTTP {status_code}."


def send_chat_request(
    *,
    question: str,
    strategy: str = "auto",
    use_agent: bool = False,
    base_url: str,
    api_key: str,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> ChatCallOutcome:
    """Send a single POST /chat request with no automatic retries."""
    trimmed, validation_error = validate_question(question)
    if validation_error or trimmed is None:
        return ChatCallOutcome(ok=False, error=validation_error)

    if strategy not in VALID_STRATEGIES:
        return ChatCallOutcome(ok=False, error=f"Unsupported strategy: {strategy!r}")

    clean_key = (api_key or "").strip()
    if not clean_key:
        return ChatCallOutcome(
            ok=False,
            error="Gateway API key is not configured. Set GATEWAY_API_KEY in .env or environment variables.",
        )

    clean_url = (base_url or DEFAULT_GATEWAY_URL).strip().rstrip("/")
    payload = {
        "question": trimmed,
        "strategy": strategy,
        "use_agent": bool(use_agent),
    }
    headers = {
        "X-API-Key": clean_key,
        "Content-Type": "application/json",
    }

    own_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds)
    try:
        response = active_client.post(f"{clean_url}/chat", json=payload, headers=headers)
    except httpx.TimeoutException:
        return ChatCallOutcome(
            ok=False,
            error="Request timed out waiting for the gateway.",
        )
    except httpx.RequestError:
        return ChatCallOutcome(
            ok=False,
            error=f"Could not connect to the gateway at {clean_url}. Ensure FastAPI is running.",
        )
    finally:
        if own_client:
            active_client.close()

    if response.status_code >= 400:
        return ChatCallOutcome(
            ok=False,
            error=_http_error_message(response.status_code, response),
            status_code=response.status_code,
        )

    try:
        data = response.json()
    except Exception:
        return ChatCallOutcome(
            ok=False,
            error="Gateway returned an invalid JSON response.",
            status_code=response.status_code,
        )

    if not isinstance(data, dict) or "answer" not in data:
        return ChatCallOutcome(
            ok=False,
            error="Gateway response is missing expected fields.",
            status_code=response.status_code,
        )

    return ChatCallOutcome(ok=True, data=data, status_code=response.status_code)


def resolve_analytics_config(
    *,
    secrets: Any | None = None,
    allow_dotenv: bool = False,
) -> tuple[str, str] | None:
    """Return (base_url, api_key) for remote analytics, or None if no key is configured."""
    base_url, api_key = resolve_gateway_config(secrets=secrets, allow_dotenv=allow_dotenv)
    if not api_key:
        return None
    return base_url, api_key


def _safe_request_record(raw: dict[str, Any]) -> dict[str, Any]:
    return {key: raw.get(key) for key in SAFE_REQUEST_FIELDS}


def fetch_eval_runs(
    *,
    base_url: str,
    api_key: str,
    timeout_seconds: float = DEFAULT_ANALYTICS_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Fetch evaluation run metadata from GET /eval/runs."""
    clean_url = (base_url or DEFAULT_GATEWAY_URL).strip().rstrip("/")
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise GatewayBackendError("Gateway API key is not configured.")

    own_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds)
    try:
        payload = _analytics_get_json(
            f"{clean_url}/eval/runs",
            base_url=clean_url,
            api_key=clean_key,
            client=active_client,
        )
    finally:
        if own_client:
            active_client.close()

    items = payload.get("items") if payload is not None else None
    if not isinstance(items, list):
        raise GatewayBackendError("Gateway backend returned an invalid evaluation run list.")
    return [item for item in items if isinstance(item, dict)]


def fetch_eval_run_detail(
    *,
    run_id: str,
    base_url: str,
    api_key: str,
    timeout_seconds: float = DEFAULT_ANALYTICS_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    """Fetch a single evaluation run summary from GET /eval/runs/{run_id}."""
    clean_url = (base_url or DEFAULT_GATEWAY_URL).strip().rstrip("/")
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise GatewayBackendError("Gateway API key is not configured.")

    own_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds)
    try:
        payload = _analytics_get_json(
            f"{clean_url}/eval/runs/{run_id}",
            base_url=clean_url,
            api_key=clean_key,
            client=active_client,
            allow_not_found=True,
        )
    finally:
        if own_client:
            active_client.close()

    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise GatewayBackendError("Gateway backend returned an invalid evaluation run payload.")
    return payload


def _analytics_get_json(
    url: str,
    *,
    base_url: str,
    api_key: str,
    params: dict[str, Any] | None = None,
    client: httpx.Client,
    allow_not_found: bool = False,
) -> dict[str, Any] | None:
    headers = {"X-API-Key": api_key}
    try:
        response = client.get(url, params=params, headers=headers)
    except httpx.TimeoutException as exc:
        raise GatewayBackendError("Gateway request timed out while loading analytics.") from exc
    except httpx.RequestError as exc:
        raise GatewayBackendError(f"Could not connect to gateway backend at {base_url}.") from exc

    if allow_not_found and response.status_code == 404:
        return None
    if response.status_code == 401:
        raise GatewayBackendError("Authentication failed (HTTP 401): check gateway API key.")
    if response.status_code >= 400:
        raise GatewayBackendError(f"Gateway backend error (HTTP {response.status_code}).")

    try:
        payload = response.json()
    except Exception as exc:
        raise GatewayBackendError("Gateway backend returned an invalid JSON payload.") from exc

    if not isinstance(payload, dict):
        raise GatewayBackendError("Gateway backend returned an unexpected payload.")
    return payload


def fetch_requests_history(
    *,
    base_url: str,
    api_key: str,
    include_eval: bool = False,
    max_requests: int = 100_000,
    timeout_seconds: float = DEFAULT_ANALYTICS_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Fetch paginated request history from GET /requests without text fields."""
    clean_url = (base_url or DEFAULT_GATEWAY_URL).strip().rstrip("/")
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise GatewayBackendError("Gateway API key is not configured.")

    own_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds)
    collected: list[dict[str, Any]] = []
    offset = 0
    try:
        while len(collected) < max_requests:
            page_limit = min(ANALYTICS_PAGE_LIMIT, max_requests - len(collected))
            payload = _analytics_get_json(
                f"{clean_url}/requests",
                base_url=clean_url,
                api_key=clean_key,
                params={
                    "limit": page_limit,
                    "offset": offset,
                    "include_eval": "true" if include_eval else "false",
                },
                client=active_client,
            )
            items = payload.get("items") if payload is not None else None
            if not isinstance(items, list):
                raise GatewayBackendError("Gateway backend returned an invalid requests list.")
            for item in items:
                if isinstance(item, dict):
                    collected.append(_safe_request_record(item))
            if len(items) < page_limit:
                break
            offset += len(items)
    finally:
        if own_client:
            active_client.close()
    return collected


def fetch_request_detail(
    *,
    request_id: str,
    base_url: str,
    api_key: str,
    timeout_seconds: float = DEFAULT_ANALYTICS_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    """Fetch a single request detail from GET /requests/{request_id} without text fields."""
    clean_url = (base_url or DEFAULT_GATEWAY_URL).strip().rstrip("/")
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise GatewayBackendError("Gateway API key is not configured.")

    own_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds)
    try:
        payload = _analytics_get_json(
            f"{clean_url}/requests/{request_id}",
            base_url=clean_url,
            api_key=clean_key,
            client=active_client,
            allow_not_found=True,
        )
    finally:
        if own_client:
            active_client.close()

    if payload is None:
        return None

    detail = _safe_request_record(payload)
    detail["llm_calls"] = list(payload.get("llm_calls") or [])
    detail["tool_executions"] = list(payload.get("tool_executions") or [])
    return detail
