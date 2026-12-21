"""Gemini provider layer (Phase 2).

This file talks to Gemini. It is kept separate from FastAPI so it can be tested
by itself.

Important safety rules:
- Never hardcode model IDs.
- Never log/print the API key, the user's question, or raw upstream messages.
- Do not retry here (retries come later in Phase 4).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx
import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types


class ProviderError(Exception):
    """Base error for provider problems.

    Only safe fields are stored: class name, HTTP status code, retryable flag,
    and the original exception type name.
    """

    retryable: bool = False
    status_code: int | None = None

    def __init__(self, *, status_code: int | None = None, original_error_type: str | None = None):
        self.status_code = status_code
        self.original_error_type = original_error_type or self.__class__.__name__
        super().__init__(self.__class__.__name__)


class RateLimitError(ProviderError):
    retryable = True


class TimeoutError(ProviderError):
    retryable = True


class ServerError(ProviderError):
    retryable = True


class ConnectionError(ProviderError):
    retryable = True


class AuthenticationError(ProviderError):
    retryable = False


class ModelNotFoundError(ProviderError):
    retryable = False


class BadRequestError(ProviderError):
    retryable = False


class EmptyResponseError(ProviderError):
    """The model returned no usable text (e.g. blocked or hit token limit)."""

    retryable = False

    def __init__(self, *, finish_reason: str = "unknown", original_error_type: str | None = None):
        # Only the finish-reason name is kept (never the content).
        self.finish_reason = finish_reason
        super().__init__(status_code=None, original_error_type=original_error_type)


class UnknownProviderError(ProviderError):
    retryable = False


@dataclass
class ProviderResult:
    """The useful information we keep from a provider response."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    # Tool-calling fields (used by Phase 5 agent). For normal complete() they stay empty/None.
    function_calls: list[dict[str, Any]] | None = None
    raw_content: Any | None = None


def _safe_int(value: Any) -> int:
    """Convert token counts to int, treating None/missing as 0."""
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _extract_finish_reason(response: Any) -> str:
    """Get a safe finish-reason name from the response, if present."""
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = getattr(candidates[0], "finish_reason", None)
        if finish_reason is None:
            return "unknown"
        # Enum-like objects often have .name; fall back to str().
        name = getattr(finish_reason, "name", None)
        if name:
            return str(name)
        return str(finish_reason)
    return "unknown"


def _has_invalid_api_key_reason(err: genai_errors.APIError) -> bool:
    """Detect invalid-API-key 400s using status/details fields (not message text).

    Fields used:
    - err.status (top-level API error status string)
    - err.details (list/dict payload entries): look for a dict reason == "API_KEY_INVALID"
    - err.response_json["error"]["details"] / ["error"]["status"] as a fallback
      because some SDK shapes expose details there.

    If no such reason is found, the 400 is treated as a normal BadRequest.
    """
    status = getattr(err, "status", None)
    if isinstance(status, str) and status.upper() == "API_KEY_INVALID":
        return True

    def _scan_details(details: Any) -> bool:
        if details is None:
            return False
        if isinstance(details, dict):
            reason = details.get("reason")
            if isinstance(reason, str) and reason.upper() == "API_KEY_INVALID":
                return True
            # Some payloads nest details.
            for value in details.values():
                if _scan_details(value):
                    return True
            return False
        if isinstance(details, list):
            return any(_scan_details(item) for item in details)
        return False

    if _scan_details(getattr(err, "details", None)):
        return True

    response_json = getattr(err, "response_json", None)
    if isinstance(response_json, dict):
        error_obj = response_json.get("error", response_json)
        if isinstance(error_obj, dict):
            if str(error_obj.get("status", "")).upper() == "API_KEY_INVALID":
                return True
            if _scan_details(error_obj.get("details")):
                return True
    return False


def _map_genai_error(err: genai_errors.APIError) -> ProviderError:
    """Map a Gemini SDK API error to our own safe error class."""
    code = getattr(err, "code", None)
    original = type(err).__name__

    # Gemini uses 429 for both per-minute and daily quota; we cannot tell apart.
    if code == 429:
        return RateLimitError(status_code=code, original_error_type=original)
    if code in (408, 504):
        return TimeoutError(status_code=code, original_error_type=original)
    if code in (500, 502, 503):
        return ServerError(status_code=code, original_error_type=original)
    if code in (401, 403):
        return AuthenticationError(status_code=code, original_error_type=original)
    if code == 404:
        return ModelNotFoundError(status_code=code, original_error_type=original)
    if code == 400:
        # Gemini can return 400 for an invalid API key; detect via status/details only.
        if _has_invalid_api_key_reason(err):
            return AuthenticationError(status_code=code, original_error_type=original)
        return BadRequestError(status_code=code, original_error_type=original)
    return UnknownProviderError(status_code=code, original_error_type=original)


def _map_exception(err: Exception) -> ProviderError:
    """Map any SDK/HTTP exception to our own safe error class."""
    if isinstance(err, genai_errors.APIError):
        return _map_genai_error(err)

    original = type(err).__name__

    timeout_types = (httpx.TimeoutException, httpx2.TimeoutException)
    if isinstance(err, timeout_types):
        return TimeoutError(status_code=None, original_error_type=original)

    # Connection/transport problems (retryable). Includes httpx2 transport errors.
    connection_types = (
        httpx.ConnectError,
        httpx.RemoteProtocolError,
        httpx.TransportError,
        httpx2.ConnectError,
        httpx2.RemoteProtocolError,
        httpx2.TransportError,
    )
    if isinstance(err, connection_types):
        return ConnectionError(status_code=None, original_error_type=original)

    # Fallback for other request-level errors.
    if isinstance(err, (httpx.RequestError, httpx2.RequestError)):
        return ConnectionError(status_code=None, original_error_type=original)

    return UnknownProviderError(status_code=None, original_error_type=original)


def _to_gemini_contents(messages: list[dict[str, str]]) -> list[types.Content]:
    """Convert our simple message list to Gemini Content objects.

    Our format: {"role": "user"|"assistant", "content": "..."}
    Gemini expects role "user" or "model".
    """
    contents: list[types.Content] = []
    for message in messages:
        role = message["role"]
        gemini_role = "model" if role == "assistant" else "user"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=message["content"])],
            )
        )
    return contents


def _extract_function_calls(response: Any) -> list[dict[str, Any]]:
    """Return function calls as plain dicts: {"name": ..., "args": {...}}."""
    calls: list[dict[str, Any]] = []
    raw_calls = getattr(response, "function_calls", None) or []
    for call in raw_calls:
        name = getattr(call, "name", None)
        args = getattr(call, "args", None)
        if not isinstance(args, dict):
            # Some SDK objects expose args as mapping-like; convert safely.
            try:
                args = dict(args) if args is not None else {}
            except Exception:
                args = {}
        calls.append({"name": str(name) if name is not None else "", "args": args})
    return calls


def _extract_raw_content(response: Any) -> Any:
    """Return the model's original content object (must be passed back unchanged)."""
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        return getattr(candidates[0], "content", None)
    return None


class GeminiProvider:
    """Small wrapper around the Gemini SDK."""

    def __init__(
        self,
        *,
        api_key: str,
        timeout_seconds: float,
        max_output_tokens: int,
        client: Any | None = None,
    ) -> None:
        self.max_output_tokens = max_output_tokens
        timeout_ms = int(timeout_seconds * 1000)
        if client is not None:
            # Tests pass a fake client; no real network/client setup needed.
            self._client = client
        else:
            # The SDK timeout is in MILLISECONDS.
            # attempts=1 disables automatic retries (we build retries in Phase 4).
            http_options = types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=api_key, http_options=http_options)

    def complete(self, model: str, messages: list[dict[str, str]]) -> ProviderResult:
        """Send messages to Gemini and return a safe, normalized result."""
        start = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=_to_gemini_contents(messages),
                config=types.GenerateContentConfig(max_output_tokens=self.max_output_tokens),
            )
        except Exception as exc:
            raise _map_exception(exc) from None

        latency_ms = (time.perf_counter() - start) * 1000

        text = getattr(response, "text", None)
        if not text:
            # Empty/blocked response (e.g. safety block or token limit). Not retryable.
            # We only expose the finish reason name, never the content.
            raise EmptyResponseError(finish_reason=_extract_finish_reason(response))

        usage = getattr(response, "usage_metadata", None)
        input_tokens = _safe_int(getattr(usage, "prompt_token_count", None))
        # Gemini bills thinking tokens as output, so include them.
        output_tokens = _safe_int(getattr(usage, "candidates_token_count", None)) + _safe_int(
            getattr(usage, "thoughts_token_count", None)
        )
        total_tokens = _safe_int(getattr(usage, "total_token_count", None))
        if total_tokens == 0:
            total_tokens = input_tokens + output_tokens

        return ProviderResult(
            text=text,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            function_calls=[],
            raw_content=_extract_raw_content(response),
        )

    def complete_with_tools(
        self,
        model: str,
        contents: list[Any],
        tool_declarations: list[types.FunctionDeclaration],
        system_instruction: str,
    ) -> ProviderResult:
        """Send a tool-calling request to Gemini.

        - Uses function DECLARATIONS only (no Python callables passed to SDK).
        - Disables SDK automatic function calling so only our agent loop executes tools.
        - Returns function_calls and the raw model content object (must be appended
          unchanged when sending conversation back, to preserve thought signatures).
        - Text may be empty when the model returns only function calls; that is NOT
          an EmptyResponse error.
        """
        start = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    max_output_tokens=self.max_output_tokens,
                    system_instruction=system_instruction,
                    tools=[types.Tool(function_declarations=tool_declarations)],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
            )
        except Exception as exc:
            raise _map_exception(exc) from None

        latency_ms = (time.perf_counter() - start) * 1000

        usage = getattr(response, "usage_metadata", None)
        input_tokens = _safe_int(getattr(usage, "prompt_token_count", None))
        output_tokens = _safe_int(getattr(usage, "candidates_token_count", None)) + _safe_int(
            getattr(usage, "thoughts_token_count", None)
        )
        total_tokens = _safe_int(getattr(usage, "total_token_count", None))
        if total_tokens == 0:
            total_tokens = input_tokens + output_tokens

        function_calls = _extract_function_calls(response)
        text = getattr(response, "text", None) or ""
        raw_content = _extract_raw_content(response)

        # If there are no function calls and no text, treat as empty/blocked response.
        if not function_calls and not text:
            raise EmptyResponseError(finish_reason=_extract_finish_reason(response))

        return ProviderResult(
            text=text,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            function_calls=function_calls,
            raw_content=raw_content,
        )
