r"""Manual live agent demo (Phase 5). NOT a pytest test.

Sends 3 real questions to the running gateway with use_agent=true.
Run the server first, then run this script.

PowerShell:
  .\.venv\Scripts\python scripts/try_agent.py

Requires in .env: GATEWAY_API_KEY and GEMINI_API_KEY (never printed).
"""

from __future__ import annotations

import json
import os
import sys
from urllib import error, request

from dotenv import load_dotenv

QUESTIONS = [
    "What is 19 * 7?",
    "What is the status of order ORD1001?",
    "What is the SmartLLM gateway project?",
]


def main() -> None:
    load_dotenv()
    base_url = os.getenv("GATEWAY_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    api_key = os.getenv("GATEWAY_API_KEY", "").strip()
    if not api_key:
        print("GATEWAY_API_KEY is missing. Set it in .env (do not print it).")
        sys.exit(1)

    url = f"{base_url}/chat"
    print(f"POST {url} (3 agent questions)\n")

    for i, question in enumerate(QUESTIONS, start=1):
        payload = {"question": question, "strategy": "auto", "use_agent": True}
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "X-API-Key": api_key},
        )
        print(f"=== Question {i} ===")
        print(f"question: {question}")
        try:
            with request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                print(f"model: {data.get('model')}")
                print(f"answer: {data.get('answer')}")
                print(f"tool_calls: {json.dumps(data.get('tool_calls', []), ensure_ascii=False)}")
                print(f"tokens: in={data.get('input_tokens')} out={data.get('output_tokens')} total={(data.get('input_tokens',0) or 0) + (data.get('output_tokens',0) or 0)}")
                print()
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            print(f"HTTP {exc.code}: {detail}\n")
        except Exception as exc:
            print(f"Request failed ({type(exc).__name__}). Is the server running?\n")


if __name__ == "__main__":
    main()
