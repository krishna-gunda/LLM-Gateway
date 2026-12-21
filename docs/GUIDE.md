# SmartLLM Gateway: Improved Spec and 3-Day Build Guide (v2.0)

An AI gateway that routes each question to a suitable OpenAI model, retries and falls back on failure, logs cost and latency, and proves with evals whether routing is worth it.

This plan assumes about 8–10 focused hours a day.

## 0. What changed from v1.0

| Change | Reason |
|---|---|
| OpenAI SDK directly, **no LiteLLM** (design change, approve before coding) | One provider doesn't need it. Fewer dependencies, one retry layer. It can be added behind `providers.py` later. |
| New `llm_calls` table | One request can make several model calls. |
| Retries only in `fallback.py` | The SDK retries by default, which would multiply attempts. |
| API key and rate limit on `/chat` | A public endpoint can drain your credit. |
| Three strategies in experiments | `cheap`, `strong`, `auto`. Without `cheap` you can't justify routing. |
| Separate dev and test questions | Tuning on test questions inflates results. |
| Small in-memory cache | Shown in the reference image. Off during evals. |
| Dashboard reads SQLite directly | Saves building analytics endpoints. |

**Deferred:** analytics and evaluation API endpoints, PostgreSQL, Redis, human review screen (edit `NEEDS_REVIEW` rows by hand), cross-provider fallback.

## 1. Architecture

```mermaid
flowchart TD
    U[Client] --> A[FastAPI: auth, validation, rate limit]
    A --> C[Classifier] --> R[Routing policy]
    R --> F[Retry and fallback]
    A -->|agent request| G[Agent] --> T[Tools]
    G --> F
    F --> P[OpenAI adapter]
    F --> D[(SQLite)]
    T --> D
    E[Eval runner] --> A
    D --> S[Streamlit dashboard]
```

```
smartllm-gateway/
  app/
    main.py  config.py  schemas.py
    core/        classifier.py  router.py  providers.py  fallback.py  cache.py
    agent/       agent.py  tools.py
    database/    models.py  repository.py
    monitoring/  cost.py
    evaluation/  rules.py  judge.py
  eval/          dev.json  test.json  run_eval.py  results/
  dashboard/     app.py
  tests/
  prices.json  .env.example  .gitignore  .dockerignore
  Dockerfile  docker-compose.yml  requirements.txt  README.md
  .github/workflows/tests.yml
```

Add an empty `__init__.py` in every folder under `app/`.

## 2. Setup

```bash
mkdir smartllm-gateway && cd smartllm-gateway && git init
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install fastapi uvicorn openai pydantic-settings sqlalchemy streamlit pandas pytest httpx
pip freeze > requirements.txt
```

`.env.example` (copy to `.env` and fill in):

```
OPENAI_API_KEY=
GATEWAY_API_KEY=choose-a-long-random-string
MODEL_SIMPLE=
MODEL_MEDIUM=
MODEL_COMPLEX=
MODEL_JUDGE=
DATABASE_URL=sqlite:///./data/smartllm.db
MAX_RETRIES=2
REQUEST_TIMEOUT=30
```

- Pick model IDs that your account can actually use (check the models page or `client.models.list()`).
- Copy their current prices from OpenAI's pricing page into `prices.json`: `{"model-id": {"input_per_1m": 0.0, "output_per_1m": 0.0}}`. The zeros are placeholders.
- Put `.env`, `.venv/` and `data/` in `.gitignore` before the first commit.
- Use a small prepaid credit with auto-recharge off.

## 3. Data model

| Table | Columns |
|---|---|
| `requests` | request_id, created_at, strategy, question, response, category, route_reason, final_model, status, latency_ms, fallback_used, cache_hit, eval_run_id |
| `llm_calls` | id, request_id, purpose (answer, agent, judge), model, attempt, status, error_type, latency_ms, input_tokens, output_tokens, estimated_cost |
| `tool_executions` | id, request_id, tool_name, arguments, status, duration_ms, error_type |
| `eval_results` | id, run_id, strategy, test_case_id, request_id, category, rule_pass, judge_score, tool_correct, args_correct, final_status, reason |

Request cost, tokens and retry count are sums over `llm_calls`. A failed or timed-out call reports no usage but might still be billed, so label all costs as estimates.

## 4. Day 1: gateway, routing, reliability

**Goal:** `POST /chat` picks a model, survives failures and logs everything.

### Step 1: API (1.5 h)
- `GET /health`
- `POST /chat` with header `X-API-Key`, body `{"question": "...", "strategy": "auto|cheap|strong", "use_agent": false}`
- Limit question length (for example 4000 characters) and requests per minute.
- Return answer, request_id, model, category, reason, latency and cost.
- Start with a mock answer and test in Swagger at `/docs`.

### Step 2: Provider adapter (1 h)

```python
# app/core/providers.py
from openai import OpenAI

def make_call(api_key: str, timeout: float):
    client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
    def call(model, messages, **kwargs):
        return client.chat.completions.create(model=model, messages=messages, **kwargs)
    return call
```

Token counts are in `resp.usage.prompt_tokens` and `resp.usage.completion_tokens`.

### Step 3: Classifier and router (1.5 h)

```python
# app/core/classifier.py
import re

HARD = ["architecture", "debug", "design", "trade-off", "optimize", "analyze", "analyse"]
MEDIUM = ["explain", "compare", "difference", "example", "why", "how"]

def has(word, text):
    return re.search(rf"\b{re.escape(word)}\b", text) is not None

def classify(question: str) -> tuple[str, str]:
    text = question.lower()
    words = len(text.split())
    hits = [w for w in HARD if has(w, text)]
    if "```" in question or "traceback" in text:
        return "complex", "contains code or a traceback"
    if hits or words > 120:
        return "complex", f"keywords={hits}, words={words}"
    hits = [w for w in MEDIUM if has(w, text)]
    if hits or words > 30:
        return "medium", f"keywords={hits}, words={words}"
    return "simple", "short, no complexity signals"
```

`router.py` only maps category to model. `cheap` and `strong` strategies skip the mapping.

### Step 4: Retry and fallback (2 h)

```python
# app/core/fallback.py
import time
from openai import APIError, APIConnectionError, RateLimitError, InternalServerError

RETRYABLE = (APIConnectionError, RateLimitError, InternalServerError)  # includes timeouts

class AllModelsFailed(Exception):
    pass

def run(call, models, messages, log, max_retries=2, sleep=time.sleep, **kwargs):
    for model in dict.fromkeys(models):      # removes duplicates, keeps order
        for attempt in range(max_retries + 1):
            start = time.perf_counter()
            ms = lambda: (time.perf_counter() - start) * 1000
            try:
                resp = call(model, messages, **kwargs)
            except RETRYABLE as e:
                log(model, attempt, "error", type(e).__name__, ms(), None)
                if getattr(e, "code", None) == "insufficient_quota":
                    raise                    # waiting won't fix an empty balance
                if attempt < max_retries:
                    sleep(2 ** attempt)
                continue
            except APIError as e:            # auth, bad request: don't retry
                log(model, attempt, "error", type(e).__name__, ms(), None)
                raise
            log(model, attempt, "ok", None, ms(), resp.usage)
            return resp, model
    raise AllModelsFailed()
```

Fallback order: simple → [simple, medium], medium → [medium, complex], complex → [complex, medium]. For experiments, turn fallback off for `cheap` and `strong` (pass one model) so each baseline stays pure.

### Step 5: Database, cost, cache (2 h)
- SQLAlchemy models for the four tables.
- Cost = input_tokens × input_per_1m / 1,000,000 + output_tokens × output_per_1m / 1,000,000.
- Cache: a dictionary keyed by (model, question). Never cache agent or order answers. Add a `CACHE_ENABLED` switch.
- Failed requests must be saved too.

### Day 1 tests and exit check
Use a fake `call` function and a fake `sleep`. No live API calls.
- Each category routes to the right model.
- Timeout then success: 2 logged calls.
- Primary always fails: fallback used.
- Authentication error: 1 call, no retry.
- Cost calculation matches a hand-worked value.
- `/chat` without the key returns 401.

**Done when** tests pass, one real question works, and its rows appear in SQLite. Commit.

## 5. Day 2: agent and evals

### Step 1: Tools (1.5 h)
- **Calculator:** parse with Python's `ast` and allow only numbers, `+ - * /` and unary minus. Never use `eval`.
- **Knowledge lookup:** a small JSON file of facts.
- **Order lookup:** seed SQLite with sample orders (ORD1001 to ORD1005). Use parameterized queries.

### Step 2: Agent (2 h)
Use OpenAI tool calling:
1. Send the question and the three tool definitions.
2. If the model asks for a tool, check the name is registered and validate arguments with Pydantic.
3. Run it, log it, send the result back.
4. Stop after 3 rounds.

Every agent model call goes through `fallback.run`, so it gets logged and costed.

### Step 3: Datasets (2 h)
- `dev.json`: 20 questions for tuning router rules.
- `test.json`: 50 questions (15 simple, 15 medium, 10 complex, 10 agent, including an unknown order ID).
- Write expected answers yourself and check them.
- **Freeze `test.json` before running it.** Don't tune on it.

```json
{
  "id": "T001",
  "question": "What is the status of order ORD1001?",
  "category": "simple",
  "expected_answer": "ORD1001 is shipped.",
  "required_facts": [["shipped", "dispatched"]],
  "expected_tool": "order_lookup",
  "expected_args": {"order_id": "ORD1001"},
  "criteria": "Must match the database record and add no invented details."
}
```

Each inner list in `required_facts` holds accepted wordings of one fact.

### Step 4: Scoring (2 h)
- **Rules:** required facts present, correct tool and arguments.
- **Judge:** for open answers, send question, expected answer, actual answer and criteria to `MODEL_JUDGE`. Ask for structured output: `score` (0–1), `verdict` (PASS, FAIL, NEEDS_REVIEW), `reason`, `missing_facts`, `unsupported_claims`.
- A wrong tool is a FAIL. Malformed judge output is NEEDS_REVIEW.
- Keyword rules can pass "it is not shipped", so let the judge check rule passes too.

### Step 5: Runner (1 h)
`python -m eval.run_eval --dataset eval/test.json --strategy auto`

It calls the gateway with cache off, saves to `eval_results`, and writes a CSV to `eval/results/`.

Try `dev.json` first. Adjust router rules. Then run `test.json` once for each of `cheap`, `strong` and `auto`.

### Step 6: Check the judge (30 min)
Label 30 answers yourself and record how often the judge agrees.

**Done when** you have real results for all three strategies. Commit.

## 6. Day 3: dashboard, Docker, CI, docs

### Step 1: Streamlit dashboard (2.5 h)
Four tabs, all reading the database through `repository.py`:

| Tab | Shows |
|---|---|
| Overview | requests, success and failure counts, average, P50 and P95 latency, estimated cost, pass rate |
| Models | requests, tokens, cost and latency per model |
| Evals | three-strategy comparison, results by category, failed cases |
| Reliability | errors by type, retries, fallbacks, request history |

Filter by `eval_run_id` so test traffic and normal traffic don't mix.

### Step 2: Docker (1.5 h)

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p data
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
services:
  api:
    build: .
    env_file: .env
    ports: ["8000:8000"]
    volumes: ["./data:/app/data"]
  dashboard:
    build: .
    command: streamlit run dashboard/app.py --server.address 0.0.0.0
    environment:
      DATABASE_URL: sqlite:///./data/smartllm.db
      PYTHONPATH: /app
    ports: ["8501:8501"]
    volumes: ["./data:/app/data"]
```

Add `.env`, `.venv` and `data` to `.dockerignore`.

If you freeze `requirements.txt` on Windows, remove Windows-only packages such as `pywin32` before building.

### Step 3: CI (30 min)

```yaml
# .github/workflows/tests.yml
name: tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12"}
      - run: pip install -r requirements.txt
      - run: python -m pytest
```

Tests must pass with no real API key.

### Step 4: Deploy (2 h, optional)
Both services need the same database. The simplest way is one small server running `docker compose up`. Check that your host keeps files after a restart. Protect the dashboard, because it shows users' questions.

### Step 5: README and demo (2 h)
README: problem, architecture diagram, setup, design decisions, results, limitations.

| Strategy | Pass rate | Estimated cost | Avg latency | P95 latency |
|---|---|---|---|---|
| cheap | measured | measured | measured | measured |
| strong | measured | measured | measured | measured |
| auto | measured | measured | measured | measured |

Cost reduction % = (strong cost − auto cost) / strong cost × 100

Record a 3–5 minute video: routing, simulated fallback, agent order lookup, eval results, dashboard.

## 7. If you fall behind

Cut in this order: deployment, cache, CI, dashboard tabs beyond Overview and Evals. **Never cut** routing, fallback, logging, the three-strategy eval or the README.

## 8. Using an AI coding assistant

Give it this file, then one step at a time:

> Implement only Day 1, Step 1 of this guide. Inspect the existing files first. Explain each file in simple words, write tests, run them, report failures, and stop for my approval.

Write the classifier and scoring rules yourself, or at least be able to explain every line.

## 9. Interview questions to prepare

- How does your router decide? Where does it get it wrong? (Bring one real example.)
- Which errors do you retry, and why not the others?
- How do you calculate cost, and why is it only an estimate?
- How do you know your judge is reliable?
- Why is 50 questions a small sample? (One question is 2 points.)
- Why did you build this without LiteLLM?

## 10. Resume line

Fill in only from your own runs:

> Built an LLM gateway with auto-routing, fallback and cost tracking. Routing changed estimated cost by X% with a Y-point change in pass rate versus always using the strongest model, on a 50-question test set.

If routing doesn't save money or loses quality, report that and explain why.

## 11. Finish checklist

- [ ] Tests pass with no real API calls
- [ ] No keys in Git history
- [ ] Fallback works with a simulated failure
- [ ] All three strategies evaluated on the frozen test set
- [ ] Judge agreement recorded
- [ ] Dashboard shows real data
- [ ] `docker compose up` works
- [ ] README has results and limitations