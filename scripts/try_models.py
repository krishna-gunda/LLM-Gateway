"""Manual live check for Gemini models.

Run this yourself (it makes real API calls). Do NOT run it in automated tests.

It sends one short question to each configured model, one at a time, with a
2-second pause between calls to be gentle on free-tier rate limits.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow running this file directly (python scripts/try_models.py) from the
# project root by making sure the project root is on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings
from app.core.providers import GeminiProvider, ProviderError


QUESTION = "Reply with one short sentence: what is Python?"


def main() -> None:
    settings = Settings()
    api_key = settings.gemini_api_key.strip()
    if not api_key:
        print("GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in.")
        return

    models = [
        ("MODEL_SIMPLE", settings.model_simple.strip()),
        ("MODEL_MEDIUM", settings.model_medium.strip()),
        ("MODEL_COMPLEX", settings.model_complex.strip()),
        ("MODEL_JUDGE", settings.model_judge.strip()),
    ]

    provider = GeminiProvider(
        api_key=api_key,
        timeout_seconds=settings.request_timeout,
        max_output_tokens=settings.max_output_tokens,
    )

    any_ran = False
    for index, (label, model_name) in enumerate(models):
        if not model_name:
            print(f"{label}: skipped (not set)")
            continue

        if any_ran:
            time.sleep(2)

        any_ran = True
        try:
            result = provider.complete(
                model=model_name,
                messages=[{"role": "user", "content": QUESTION}],
            )
            print(f"{label} ({model_name})")
            print(f"  answer: {result.text}")
            print(f"  input_tokens: {result.input_tokens}")
            print(f"  output_tokens: {result.output_tokens}")
            print(f"  total_tokens: {result.total_tokens}")
            print(f"  latency_ms: {result.latency_ms:.2f}")
        except ProviderError as exc:
            # Only print safe fields (no raw SDK message, no key, no question).
            print(f"{label} ({model_name})")
            print(f"  error_class: {exc.__class__.__name__}")
            print(f"  status_code: {exc.status_code}")
            print(f"  retryable: {exc.retryable}")

    if not any_ran:
        print("No models configured. Set MODEL_SIMPLE/MEDIUM/COMPLEX/JUDGE in .env.")


if __name__ == "__main__":
    main()
