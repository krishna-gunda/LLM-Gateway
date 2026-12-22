# SmartLLM Gateway

This is a small learning project. It is a FastAPI gateway that routes a question to a configured Gemini model, retries/falls back on provider failures, runs a small tool-using agent, and now saves safe request data to SQLite for cost and reliability queries.

- `GET /health` returns a simple status.
- `POST /chat` checks `X-API-Key`, applies a rate limit, validates the body, routes the question, calls Gemini, and returns the answer.
- `GET /requests` and `GET /requests/{request_id}` use the same `X-API-Key` and show saved request history and detail.
- A Phase 7 evaluation harness and a read-only Streamlit dashboard for request, model, evaluation, and reliability analytics.

## How one request flows through the database

1. **Auth and validation happen first.** A bad key (401), bad body (422), or gateway rate limit (429) is never saved, because routing was not reached.
2. **Request ID and route are created.** We save a routing decision only after the question reaches the router.
3. **Provider call(s) happen.** Every retry and fallback attempt is kept as an `llm_calls` row. Failed attempts have no usage or cost.
4. **Agent tools, if used, are saved** as `tool_executions` rows (status, tool name, duration, and error class only).
5. **One `requests` row is written** with status (for example 200, 502, 504, provider 429, 503), latency, strategy, category, final model, fallback flag, cache flag, and optional `eval_run_id`.
6. **Write failures never break `/chat`.** If the database write fails, the normal response still goes back. A warning logs only the exception class name, and an in-memory failed-write counter increases by one. `scripts/show_stats.py` prints this counter.

## Tables (SQLite)

- `requests`: one row per request that reached the router. Indexes: `created_at`, `request_id`, `strategy`, `eval_run_id`.
- `llm_calls`: one row per provider attempt, including failed attempts and retries. Indexes: `created_at`, `request_id`, `model`, `eval_run_id`.
- `tool_executions`: one row per agent tool call. Indexes: `created_at`, `request_id`, `eval_run_id`.

Tables are created automatically at startup. There are no migrations in this phase. SQLite connections use a 30-second busy timeout so concurrent writers wait instead of failing with `database is locked`.

Only `app/database/repository.py` contains database queries. Business logic passes dictionaries to it and gets plain dictionaries/lists back.

## Cost estimates and `prices.json`

`prices.json` starts empty: `{}`. The gateway does not invent prices or model names. Fill it yourself from the official Google Gemini pricing page using the exact model IDs configured in `.env`:

```json
{
  "models/gemini-2.5-flash": {
    "input_per_1m": 0.30,
    "output_per_1m": 2.50
  }
}
```

The formula is:

```text
estimated cost = (input_tokens * input_per_1m + output_tokens * output_per_1m) / 1,000,000
```

Gemini thinking tokens are already included in `output_tokens`; do not count them twice. If a model has no price, that call has `estimated_cost = null` and `price_missing = true`, and the whole request's `estimated_cost` is `null`. A partial total is never presented as complete.

In analytics, totals are explicitly named `estimated_cost_known_prices_only`, and `calls_with_missing_price` is shown separately. `total_cost_is_complete` is `false` whenever any successful call had no price.

`/chat` now returns `estimated_cost` (number or `null`) and `price_missing` (true/false) in addition to the earlier fields.

## p50 and p95

`overview()` computes nearest-rank percentiles on **non-cache requests** only:

1. Sort the latencies from smallest to largest.
2. For percentile `p`, take `ceil(p * n) - 1` as the zero-based index.
3. Example with 5 latencies `[10, 20, 30, 40, 50]`: p50 index is `ceil(0.5*5)-1 = 2` -> `30`; p95 index is `ceil(0.95*5)-1 = 4` -> `50`.

The result includes `latency_basis` so the calculation is documented in the data itself.

## `STORE_TEXT` and privacy

By default `STORE_TEXT=false`. Questions, answers, and tool arguments are **not** stored. The gateway never stores the API key, raw upstream messages, raw tool results, or exception messages.

If you set `STORE_TEXT=true`, question/answer/tool arguments are stored but capped at about 2000 characters with a truncation marker. This is useful for local debugging, but keep the database private.

## Cache

The cache is in memory, thread-safe, and **off by default** (`CACHE_ENABLED=false`). It only stores successful responses where `use_agent=false`. The key is a SHA-256 of the strategy, normalized question, primary model ID, and fallback model ID. Normalization trims, lowercases, and collapses whitespace; the question is never logged.

A cache hit makes no provider call and returns the cached answer with a **new** `request_id`, `cache_hit=true`, `estimated_cost=0.0`, `input_tokens=0`, `output_tokens=0`, and no `llm_calls` rows. Hits still create one `requests` row.

- `CACHE_TTL_SECONDS=3600`: entries expire after one hour.
- `CACHE_MAX_ENTRIES=500`: the oldest entry is removed when the cache is full.
- The optional `X-Eval-Run-Id` header always bypasses the cache so experiments stay clean.

## Eval run IDs

Send an optional header:

```text
X-Eval-Run-Id: run_123
```

It must match `^[A-Za-z0-9_-]{1,64}$`; otherwise `/chat` returns 422 before routing. The value is stored in `requests.eval_run_id` (and on its call/tool rows). By default analytics and `/requests` exclude eval rows. Pass `eval_run_id=run_123` to see one run, or `include_eval=true` to include eval rows in the aggregates.

## Analytics endpoints and stats script

- `GET /requests?limit=20&offset=0` lists newest requests (`limit` max 100).
- `GET /requests/{request_id}` includes that request's `llm_calls` and `tool_executions`.
- `scripts/show_stats.py` prints `overview`, `by_model`, `reliability`, and `persistence_write_failures`.

```powershell
.\.venv\Scripts\python .\scripts\show_stats.py
.\.venv\Scripts\python .\scripts\show_stats.py --eval-run-id run_123
```

## What each file does

- `app/main.py` - creates the FastAPI app (`create_app()`), defines endpoints, records requests, and handles safe persistence failures.
- `app/config.py` - reads settings from environment variables / `.env`.
- `app/schemas.py` - request/response shapes and validation rules.
- `app/rate_limit.py` - small in-memory per-key rate limiter.
- `app/core/classifier.py`, `app/core/routing_policy.py`, `app/core/router.py` - rule-based classification and model choice.
- `app/core/fallback.py` - retry/backoff/fallback manager; attaches attempt records to errors.
- `app/core/cache.py` - small in-memory response cache.
- `app/core/providers.py` - Gemini provider layer (calls Gemini, maps errors, counts tokens).
- `app/database/connection.py` - resolves relative SQLite paths and sets the busy timeout.
- `app/database/models.py` - SQLAlchemy 2.0 table definitions.
- `app/database/repository.py` - all gateway database reads/writes and analytics queries.
- `app/monitoring/cost.py` - price loading and cost math.
- `app/monitoring/counters.py` - in-memory persistence-failure counter.
- `app/agent/agent.py`, `app/agent/tools.py`, `app/agent/tool_registry.py` - agent loop and safe tools.
- `scripts/show_stats.py` - prints analytics and the failed-write counter.
- `tests/` - offline tests. Every test uses a fresh temp SQLite file; a guard fails the run if `data/smartllm.db` is created or modified.

## Windows PowerShell setup

### 1) Create a virtual environment

```powershell
python -m venv .venv
```

### 2) Activate it

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, run this once in the same terminal and try again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3) Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4) Create your local `.env`

```powershell
Copy-Item .env.example .env
```

Then open `.env` and set:
- `GATEWAY_API_KEY` (required, long random string)
- `GEMINI_API_KEY` (needed for real `/chat` calls)
- `MODEL_SIMPLE`, `MODEL_MEDIUM`, `MODEL_COMPLEX`, `MODEL_JUDGE` (real Gemini model IDs from your account)

Phase 6 settings are in `.env.example`: `DATABASE_URL`, `PRICES_PATH`, `STORE_TEXT`, `CACHE_ENABLED`, `CACHE_TTL_SECONDS`, and `CACHE_MAX_ENTRIES`. Relative SQLite and price paths are resolved from the project root. The default database is `data/smartllm.db`; its folder is created automatically.

## Run the server

```powershell
uvicorn app.main:create_app --factory
```

Open the docs page at: http://127.0.0.1:8000/docs

Start the server **without `--reload`** for evaluation runs: an auto-restart mid-run interrupts in-flight cases and breaks run continuity.

## Run tests (offline)

```powershell
python -m pytest -v
```

## Reliability (Phase 4)

- **Retried (same model, with backoff):** timeout, server errors (5xx), and connection/transport errors. Wait time grows exponentially (`BACKOFF_BASE_SECONDS * 2**retry_index`, capped by `BACKOFF_MAX_SECONDS`).
- **Not retried / special handling:**
  - Provider rate limit or quota (429): **stop immediately** (no same-model retry, no fallback). Gemini Free Tier uses 429 for both per-minute limits and daily quota exhaustion and does not reliably distinguish them, so retrying or falling back could turn quota exhaustion into paid usage. The gateway returns HTTP 429; the evaluation runner pauses `EVAL_RATE_LIMIT_PAUSE_SECONDS` (default `60`), retries the same case up to 3 times, and then stops the run without saving an `ERROR` row for that case, printing `rate or daily quota exhausted; resume later with the same command`.
  - Authentication or bad request: stop immediately (no retry, no fallback).
  - Model not found: stop immediately (no retry, no fallback), so a misconfigured model ID is reported instead of being masked.
  - Empty/blocked response: never retried on the same model; move to fallback.
  - Unknown provider error: stop (no retry, no fallback).
- **Limits:** max `MAX_RETRIES` per model, hard cap `2*(MAX_RETRIES+1)` total attempts, and `TOTAL_DEADLINE_SECONDS`.
- **retry_count meaning:** repeat attempts on the same model only. Switching to a fallback model is not a retry (`fallback_used` tracks that).
- **Fallback use:** only `auto` strategy uses fallback. `cheap`/`strong` use one model only.

## Agent (Phase 5)

- Send `POST /chat` with `{"question": "...", "strategy": "auto", "use_agent": true}`.
- Router selects the MODEL; the agent selects TOOLS. These are separate responsibilities.
- Registered tools: `calculator`, `knowledge_lookup`, and `order_lookup` (validated `ORD1234` format, read-only SQLite).
- Unknown tools are rejected, arguments are validated, max 3 rounds and 3 tool calls/round, and tool results are capped (~2000 chars).
- Logs include tool name/status/duration/request_id only.

Manual live agent demo (real Gemini calls, you run it):

```powershell
.\.venv\Scripts\python .\scripts\seed_orders.py
uvicorn app.main:create_app --factory
# in another terminal:
.\.venv\Scripts\python .\scripts\try_agent.py
```

## Evaluation (Phase 7a building blocks)

Phase 7a adds offline building blocks only: datasets, a loader, rule scoring, a judge, status combining, statistics and two eval tables. Phase 7b adds the runner, report, calibration and review commands below. Phase 8 adds the read-only dashboard documented below.

`eval/dev.json` has 20 cases. `eval/test.json` has 50 cases: 15 `simple`, 15 `medium`, 10 `complex` and 10 `agent`. Each case is a JSON object with:

- `id`, `question`, `category` (`simple`/`medium`/`complex`/`agent`), `expected_category` (`simple`/`medium`/`complex`: the difficulty a **human** would assign, not the classifier output).
- `expected_answer`, `required_facts` (list of accepted-wording groups for one fact each), optional `forbidden_phrases`.
- `use_agent`, `expected_tool` (`null` means an explicit no-tool case; tools must be in the registry), `expected_args`, `judge` and a one-sentence `criteria`.

Freeze rule: use `dev.json` to tune router rules; `test.json` is frozen. Its SHA-256 is in `eval/test.sha256`, and `verify_dataset_hash(path)` returns `False` after any change. Do not tune on the frozen set.

Scoring flow, in plain language: rules run first and decide required facts, forbidden phrases and tool/arguments. Wrong tool, wrong arguments and forbidden phrases are hard `FAIL`s and the judge is **not** called. For `judge=false` cases, missing required facts are also `FAIL`. For `judge=true` cases, missing required facts are passed to the judge as a checklist instead of auto-failing; the judge verdict decides. A failed gateway call is `ERROR`, not a quality failure. A human status, when set, always wins.

The judge is not trusted blindly: the answer is placed in `<answer>` tags marked as untrusted data, instructions inside it are ignored, only `MODEL_JUDGE` is used (no fallback model), retryable non-rate-limit provider errors are retried at most twice, output must be validated JSON, and inconsistent or provider-error results become `NEEDS_REVIEW`. All evaluation tests are offline with a fake provider; no live API calls or keys are needed.

## Running the evaluation (Phase 7b)

Phase 7b adds five commands under `eval/`. The runner calls a **running** gateway over HTTP; the judge runs inside the runner process using the same `.env` and SQLite database. `eval/test.json` and the classifier are not modified by this phase. Only `eval/results/*.meta.json` is tracked; generated CSV/Markdown files in `eval/results/` are ignored, with a `.gitkeep` holding the folder.

Required `.env` values: `GATEWAY_API_KEY`, `GEMINI_API_KEY`, `MODEL_SIMPLE`, `MODEL_MEDIUM`, `MODEL_COMPLEX`, `MODEL_JUDGE`, `DATABASE_URL` and `PRICES_PATH`. Optional: `EVAL_PACE_SECONDS` (default `4`), `EVAL_COOLDOWN_SECONDS` (default `30`) and `EVAL_RATE_LIMIT_PAUSE_SECONDS` (default `60`). The runner never prints keys.

Exact PowerShell sequence (run from the project root):

```powershell
# Terminal 1: start the gateway
.\.venv\Scripts\python -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000

# Terminal 2: freeze, smoke-test, dry-run, then run the three strategies
.\.venv\Scripts\python -m eval.freeze_test_set
.\.venv\Scripts\python -m eval.run_eval --dataset eval/dev.json --strategy auto --run-name dev-smoke --limit 5 --yes
.\.venv\Scripts\python -m eval.run_eval --dataset eval/test.json --strategy auto --run-name phase7b --dry-run
.\.venv\Scripts\python -m eval.run_eval --dataset eval/test.json --strategy auto --run-name phase7b --yes
.\.venv\Scripts\python -m eval.run_eval --dataset eval/test.json --strategy cheap --run-name phase7b --yes
.\.venv\Scripts\python -m eval.run_eval --dataset eval/test.json --strategy strong --run-name phase7b --yes

# Compare, label 30 judged cases, then review remaining NEEDS_REVIEW cases
.\.venv\Scripts\python -m eval.report --runs phase7b-auto,phase7b-cheap,phase7b-strong --out eval/results/comparison.md
.\.venv\Scripts\python -m eval.calibrate export --runs phase7b-auto,phase7b-cheap,phase7b-strong --n 30 --seed 1 --out eval/results/judge_labeling.csv
# Fill the empty human_label column with PASS or FAIL, then:
.\.venv\Scripts\python -m eval.calibrate import eval/results/judge_labeling.csv
.\.venv\Scripts\python -m eval.review list --run phase7b-auto
.\.venv\Scripts\python -m eval.review set --run phase7b-auto --case T014 --status PASS --note "reviewed by hand"
```

`freeze_test_set.py` validates `eval/test.json`, prints the 15/15/10/10 counts and rewrites `eval/test.sha256`; it refuses to write on failure. The runner refuses a changed `eval/test.json` unless `--allow-changed-dataset` is used. It resumes by skipping saved cases, calls `/health` before the first case, and aborts on 401. On HTTP 429 from the gateway it pauses `EVAL_RATE_LIMIT_PAUSE_SECONDS` and retries the same case up to 3 times, then stops without saving an `ERROR` row for that case. Other 5xx or transport errors retry once after a cooldown and then save `ERROR`; 3 consecutive connection errors stop the run without saving ERROR rows for those cases. `--retry-errors` re-attempts saved `ERROR` cases. A run is only marked complete when all selected cases have results and none is `ERROR`.

### What the report numbers mean, in plain language

- **PASS / FAIL / NEEDS_REVIEW / ERROR**: quality pass, quality fail, needs a human decision, or infrastructure problem. `ERROR` is excluded from the pass-rate denominator. A human status always overrides the automatic one; the report says how many cases were overridden.
- **Pass rate and Wilson 95% interval**: `PASS / (total - ERROR)` and an uncertainty range. The **optimistic bound** assumes every `NEEDS_REVIEW` would become `PASS`.
- **By-category and agent accuracy**: pass rate per difficulty category, and how often agent runs chose the expected tool and arguments.
- **Latency**: average, min, max, P50 and P95 of non-cache `/chat` requests linked via `eval_results.request_id`. P50/P95 use nearest-rank. Unlinked requests (retried or failed attempts with no saved case result) are reported separately and excluded from these totals.
- **Tokens and estimated cost**: answer calls and judge calls are listed separately, then totalled. Costs come from flat per-token prices in `prices.json`; if a model price is missing the report shows `N/A` for that cost and everything derived from it, never a partial total. `prices.json` has a `notional` boolean; the report header prints `Prices in prices.json are NOTIONAL paid-tier list prices for comparison only if the file says so, otherwise zero` and the flag value. When the `strong` baseline cost is `0` or any price is missing, cost reduction and all derived comparisons print `N/A` (never a division by zero).
- **Config and completeness guards**: the report refuses runs with mismatched dataset/classifier/prices/scoring hashes (`rules.py`, `scoring.py`, `judge.py`) unless `--allow-config-mismatch`, and refuses incomplete runs or runs containing `ERROR` cases unless `--allow-incomplete`.
- **Judge-call ceiling**: at most 13 `judge()` calls per 50-case run (three more than Phase 7b's 10-case ceiling); each may retry twice, for up to 39 provider attempts total (26 additional attempts).
- **Auto routing**: which model actually answered, fallback/retry counts, and router accuracy (human `expected_category` versus `router_category`) with a 3×3 confusion table. Classifier rules were tuned on `dev.json`, so that number is not an estimate; the `test.json` figure is the held-out result.
- **Paired counts and cost comparison**: on the same cases, how often two strategies both pass or one alone passes; cost reduction uses `strong` as the baseline. The report prints this fixed caution: `n is small, intervals overlap, costs are estimates from flat per-token prices, results come from one run.`

### What the report cannot prove

It cannot prove that routing is generally better, that differences are statistically significant, or that quality was preserved. It uses 50 synthetic cases, flat price estimates, one run per strategy and a small calibration sample. `30 labels is a rough check, not proof of accuracy.` The judge can be wrong, especially when `MODEL_JUDGE` is also a tested model; the report warns about that. Human review is the final authority for `NEEDS_REVIEW` cases.

## Phase 8 Streamlit dashboard

Install the pinned dependencies and run the dashboard from the repository root:

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run dashboard/app.py
```

With the virtual environment activated, the equivalent command is `streamlit run dashboard/app.py`.
From a different working directory, pass the absolute path to `dashboard/app.py`; each dashboard entry point adds the repository root to its import path.

The dashboard reads `DATABASE_URL` (default `sqlite:///data/smartllm.db`) and `PRICES_PATH` (default `prices.json`). It does not need `GATEWAY_API_KEY` or `GEMINI_API_KEY`. SQLite is opened with `mode=ro` and a 30-second busy timeout; missing, empty, or temporarily locked databases produce an empty state or warning rather than creating or modifying a database.

- **Overview**: request totals, successes, failures, cache hits, average/P50/P95 latency, estimated cost, and requests per day.
- **Models**: per-model calls, failed calls, tokens, estimated cost, and latency charts.
- **Evaluation**: run status counts and pass rate/Wilson interval, category results, agent/router accuracy, failed and review cases, and unlinked retry/failure request totals. Incomplete runs and hash mismatches are shown as warnings.
- **Reliability**: provider errors, HTTP statuses, retries, fallbacks, final failures, filtered/paginated request history, and per-request LLM/tool details. Request question and answer text are not displayed.

Every page has an evaluation-request toggle, date range, refresh button, and cost-estimate disclaimer. If `prices.json` marks prices as notional or every configured price is zero, the dashboard labels that accordingly. A missing call price makes the relevant cost total `N/A`, not a partial sum.

Set `DASHBOARD_PASSWORD` to enable the optional password gate. This is a basic gate, not real authentication; use appropriate network access controls when exposing the dashboard.

## Known limitations of the rule-based classifier

- Keywords can mislead.
- Long but simple questions can be classified as `medium`/`complex`.
- The classifier uses simple text rules only; it will miss some cases and over-trigger on others.

## Notes / limitations

- If `GEMINI_API_KEY` or the selected model is missing, `/chat` returns `503 Provider not configured`.
- Rate limiting and the persistence-failure counter are in-memory only (they reset on restart and are per process).
- PostgreSQL/Redis and cross-provider fallback are not built yet.
- Never commit `.env` (it contains secrets).
