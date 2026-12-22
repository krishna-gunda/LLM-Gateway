# SmartLLM Gateway — Phase A Audit Report

**Date:** 2026-12-22  
**Scope:** Read-only audit of `SmartLLM-gateway` (no files modified, no live Gemini API calls, no `.env` read).  
**Environment:** Windows, Python `3.13.14` (`.venv`), `pytest 9.2.0`

---

## 1. One-Screen Summary

- **Test Suite:** `349 passed, 1 warning` (run 1: `67.59s`; run 2: `51.78s`; `349 tests collected`). No flaky tests; 1 external `AltairDeprecationWarning` from `streamlit`.
- **Findings by Severity:** **0 Blocker**, **0 High**, **3 Medium**, **4 Low** (plus 1 deferred/unrun requirement: the two-experiment comparison report).
- **Verdict:** **PASS WITH MINOR FINDINGS.** The offline gateway, Free-Tier model enforcement, retry/fallback logic, 3-tool agent, SQLite persistence, evaluation tooling, and read-only Streamlit dashboard are well-structured, thoroughly tested offline, and free of secret leaks or `eval`/`exec` hazards. Before shipping/tagging, resolve the `packaging==26.4` pin mismatch in `requirements.txt`, make `verify_dataset_hash` CRLF-independent (especially with `core.autocrlf=true` on Windows), align `README.md` on `ModelNotFoundError` fallback behavior, and commit the untracked dashboard/test files.

---

## 2. Requirements Matrix

| Requirement | Status | Evidence (File & Line) | Test Coverage |
|---|---|---|---|
| `GET /health` and `POST /chat` endpoints | DONE | `app/main.py:332-338` | `tests/test_api.py::test_health_returns_ok`, `test_chat_valid_request_returns_provider_response` |
| Request validation and size limit | PARTIAL | `app/schemas.py:12-29` (`question` `min_length=1, max_length=4000`, `extra="forbid"`); `app/main.py:366-377` parses `await request.json()` without an HTTP byte-size limit | `tests/test_api.py::test_chat_question_too_long_returns_422`, `test_chat_question_max_length_4000_is_accepted` |
| `X-API-Key` auth | DONE | `app/main.py:353-355`, `661-664` (`secrets.compare_digest`) | `tests/test_api.py::test_chat_missing_key_returns_401`, `test_chat_wrong_key_returns_401` |
| Rate limit | DONE | `app/rate_limit.py:13-60`, `app/main.py:360-363` | `tests/test_api.py::test_chat_rate_limit_returns_429_after_limit`, `test_rate_limiter_window_resets_with_fake_clock` |
| Classifier, routing policy, and router kept separate | DONE | `app/core/classifier.py`, `app/core/routing_policy.py:1-48`, `app/core/router.py:1-89` | `tests/test_routing.py::test_classifier_and_router_do_not_import_provider` |
| Provider adapter with token and latency capture | DONE | `app/core/providers.py:267-331` (`prompt_token_count`, `candidates_token_count + thoughts_token_count`, `latency_ms`) | `tests/test_providers.py::test_provider_success_returns_text_tokens_and_latency`, `test_output_tokens_include_thinking_tokens_and_none_handled` |
| Retry with backoff, timeouts, fallback, error classification, no retry on permanent errors | DONE | `app/core/providers.py:169-221`, `app/core/fallback.py:103-292` (note: `ModelNotFoundError` stops immediately) | `tests/test_fallback.py`, `tests/test_providers.py` |
| Free-Tier-only enforcement and 429 stop policy | DONE | `app/config.py:12-56, 113-117`, `app/core/fallback.py:103-115, 242-253` | `tests/test_free_tier_config.py`, `tests/test_providers.py::test_no_hidden_retry_429_called_exactly_once` |
| Agent with exactly 3 registered tools, arg validation, allow-list | DONE | `app/agent/tool_registry.py:33-61` (`calculator`, `knowledge_lookup`, `order_lookup`), `app/agent/agent.py:85-140` | `tests/test_agent.py::test_only_registered_tools_declared`, `test_unknown_tool_rejected`, `test_invalid_args_rejected` |
| No `eval`/`exec` anywhere | DONE | `Select-String` across `*.py` returned 0 matches for `eval(` / `exec(`; `calculator` uses `ast.parse` + allow-listed AST nodes (`app/agent/tools.py:83-157`) | `tests/test_tools.py::test_calculator_invalid_and_unsafe` |
| SQL only through parameterized queries or repository | DONE | `app/database/repository.py:1-572` (SQLAlchemy ORM/Core), `app/agent/tools.py:208-211` (parameterized `?`) | `tests/test_phase6_persistence.py`, `tests/test_tools.py::test_order_lookup_rejects_bad_ids_before_sql_and_db_unchanged` |
| Persistence of `requests`, `llm_calls`, `tool_executions` | DONE | `app/database/models.py:17-87`, `app/database/repository.py:60-75`, `app/main.py:204-247` | `tests/test_phase6_persistence.py` |
| `retry_count` and `fallback_used` | DONE | `app/core/fallback.py:170-224` (`retry_count` = repeat attempts on same model; `fallback_used` = switched model) | `tests/test_fallback.py`, `tests/test_api.py::test_auto_request_falls_back_to_second_model` |
| Cost estimation and missing-price handling | DONE | `app/monitoring/cost.py:52-79` (`None` + `price_missing=True` when missing) | `tests/test_phase6_persistence.py` |
| Latency avg/min/max/P50/P95 | DONE | `app/database/repository.py:40-46, 203-250`, `eval/report.py` | `tests/test_phase6_persistence.py::test_analytics_use_nearest_rank_p95_and_exclude_eval_by_default` |
| Cache | DONE | `app/core/cache.py:27-94`, `app/main.py:422-465` (off by default, SHA-256 key, `use_agent`/`X-Eval-Run-Id` bypass) | `tests/test_phase6_persistence.py::test_cache_hit_returns_new_id_no_calls_and_zero_cost`, `test_cache_disabled_by_default` |
| `GET /requests` and `GET /requests/{request_id}` | DONE | `app/main.py:666-703` | `tests/test_phase6_persistence.py::test_requests_endpoints_auth_limit_and_detail` |
| Golden dataset counts (`test` 15/15/10/10, `dev` 20) | DONE | `eval/test.json` (50: 15 simple, 15 medium, 10 complex, 10 agent), `eval/dev.json` (20) | `tests/test_evaluation_dataset.py` |
| Dataset freeze hash and CRLF independence | PARTIAL | `eval/test.sha256` matches `eval/test.json`, **but** `app/evaluation/dataset.py:137-146` hashes raw bytes (`read_bytes()`) so CRLF copy fails (`False`) | `tests/test_evaluation_dataset.py`, `tests/test_eval_freeze.py` |
| Rule scoring | DONE | `app/evaluation/rules.py:1-164` | `tests/test_evaluation_rules.py` |
| Judge with untrusted-answer handling | DONE | `app/evaluation/judge.py:22-27, 171-254` (`<answer>` tags, JSON validation, `MODEL_JUDGE` only) | `tests/test_evaluation_judge.py` |
| `PASS`/`FAIL`/`NEEDS_REVIEW`/`ERROR` semantics | DONE | `app/evaluation/scoring.py:7-66` | `tests/test_evaluation_scoring_stats.py` |
| Wilson intervals | DONE | `app/evaluation/stats.py:12-25` | `tests/test_evaluation_scoring_stats.py` |
| Report refusing mismatched hashes | DONE | `eval/report.py` (`--allow-config-mismatch` required on mismatch) | `tests/test_eval_report.py` |
| Calibration export and import | DONE | `eval/calibrate.py` | `tests/test_eval_calibrate.py` |
| Review CLI | DONE | `eval/review.py` (`list`, `set`) | `tests/test_eval_review.py` |
| Dashboard pages (Overview, Models, Evaluation, Reliability) | DEVIATION | Entry script is `dashboard/app.py` (not `dashboard/Overview.py`), plus `dashboard/pages/1_Models.py`, `2_Evaluation.py`, `3_Reliability.py` | `tests/test_dashboard_app.py`, `tests/test_dashboard_data.py` |
| `README.md` | PARTIAL | `README.md:1-304` (minor drift: title says Phase 6; line 183 says `ModelNotFoundError` tries fallback) | N/A |
| `.env.example` completeness | DONE | `.env.example:1-48` matches all 21 `Settings` fields in `app/config.py:74-111` (0 missing, 0 extra) | Checked via Python script |
| Two experiments (single strong vs routed) | MISSING | `eval/results/` has `dev-smoke-auto.meta.json` and `phase7b-auto.meta.json` only; no `strong`/`cheap` runs or `comparison.md` | N/A (not run yet) |

---

## 3. Findings Table

| ID | Severity | File & Line | Evidence (Command + Excerpt) | Proposed Fix | Risk of Fix | Covering Test |
|---|---|---|---|---|---|---|
| **F-01** | **Medium** | `app/evaluation/dataset.py:143` | `.\.venv\Scripts\python.exe ...\check8_eval.py` -> `verify_dataset_hash(test.json): True`, `verify_dataset_hash(CRLF copy): False`. `git config --get core.autocrlf` -> `true` (no `.gitattributes`). | Normalize `\r\n` to `\n` before hashing in `verify_dataset_hash` (and `freeze_test_set.py`), or add `.gitattributes` enforcing `eol=lf` on `eval/*.json` and `eval/*.sha256`. | Low; must re-verify `eval/test.sha256` matches LF bytes (it already does). | Add CRLF copy test in `tests/test_evaluation_dataset.py`. |
| **F-02** | **Medium** | `requirements.txt:20` | `.\.venv\Scripts\python.exe -c "..."` comparing `requirements.txt` to `pip list` -> `Mismatches: [('packaging', '26.4', '24.2')]` (`streamlit==1.41.1` requires `packaging<25`). Also `git status` shows uncommitted edits in `README.md`, `app/database/repository.py`, `requirements.txt` and untracked `dashboard/`, `tests/test_dashboard_*.py`. | Update `requirements.txt:20` to `packaging==24.2` (matching installed environment) and commit pending Phase 8 files. | Very low. | `pip check` after fresh install. |
| **F-03** | **Medium** | `README.md:183` vs `app/core/fallback.py:111` | `README.md:183` states `Model not found: no retry on that model; try fallback.` `app/core/fallback.py:111,260-261` puts `ModelNotFoundError` in `_is_stop_immediately` (no retry, no fallback). | Update `README.md:183` to document that `ModelNotFoundError` stops immediately so misconfigured model IDs are not masked. | None (docs only). | Covered by `tests/test_fallback.py`. |
| **F-04** | **Low** | `app/main.py:366-367` | `await request.json()` reads the full request body before `ChatRequest` validates `question` (`max_length=4000`). | Check `Content-Length` / read bounded bytes (e.g. 64 KB cap) before JSON parsing and return `413` if exceeded. | Low; ensure valid 4000-char UTF-8 JSON payloads remain well under the cap. | Add oversized raw body test in `tests/test_api.py`. |
| **F-05** | **Low** | `scripts/try_agent.py:7` | `.\.venv\Scripts\python.exe -m compileall -q ...` -> `scripts\try_agent.py:7: SyntaxWarning: invalid escape sequence '\.'` | Make the module docstring a raw string (`r"""..."""`). | None. | `python -m compileall -W error`. |
| **F-06** | **Low** | `app/agent/agent.py:20`, `app/core/fallback.py:30`, `app/evaluation/judge.py:15`, `app/monitoring/cost.py:11`, `eval/_common.py:17`, `eval/calibrate.py:11`, `eval/freeze_test_set.py:13`, `eval/report.py:13`, `scripts/demo_fallback.py:16` | `unused_check.py` found 10 unused imports; `static_audit.py` found 8 functions > 80 lines (largest: `app/main.py:create_app` 562 lines, `eval/run_eval.py:run` 336 lines). | Remove the 10 unused imports; optionally extract endpoint/runner helpers in `app/main.py` and `eval/run_eval.py` in a future refactor. | Very low for unused imports. | Existing `pytest` suite + `compileall`. |
| **F-07** | **Low** | `README.md:1` & `demo_out.txt` | `README.md:1` still has title `# SmartLLM Gateway (Phase 6)`; `demo_out.txt` is an untracked output artifact in root. | Update `README.md:1` title; remove or ignore `demo_out.txt`. | None. | N/A |

---

## 4. Security & Concurrency Summary

- **Secrets & Git History:** `.env` is in `.gitignore` and not tracked (`git ls-files .env` empty). `Select-String` across working tree and `git log -p` found only test/example placeholders (`"test-key"`, `"fake"`, `"secret-key"`, `api_key=api_key`).
- **Auth & Error Safety:** Only `GET /health` is unauthenticated; `POST /chat`, `GET /requests`, and `GET /requests/{request_id}` enforce `X-API-Key` via `secrets.compare_digest`. No CORS middleware is configured (same-origin default). Error responses and logs never include API keys, questions, or answers.
- **Tools & Dashboard Isolation:** `calculator` uses `ast.parse` with an explicit node allow-list; `order_lookup` validates `^ORD\d{4}$` and opens SQLite with `?mode=ro`; `knowledge_lookup` reads a fixed `KNOWLEDGE_PATH`. Dashboard uses `hmac.compare_digest` for `DASHBOARD_PASSWORD`, opens SQLite with `?mode=ro` + 30s `busy_timeout` (write attempt raised `OperationalError: attempt to write a readonly database`), does not import `app.main`, and does not display `question` or `response`.
- **Concurrency:** `RateLimiter`, `ResponseCache`, and `Counter` all guard shared state with `threading.Lock`. SQLite connections use `PRAGMA busy_timeout=30000` and `PRAGMA foreign_keys=ON`, with `UTC` ISO-8601 timestamps.

---

## 5. Commands Executed

| Command | Exit Code | Key Excerpt |
|---|---|---|
| `git status; git log -n 3 --oneline` | 0 | `e856a61 Phase 7c...`; 3 modified, 3 untracked |
| `.\.venv\Scripts\python.exe --version; .\.venv\Scripts\pip.exe check` | 0 | `Python 3.13.14`; `No broken requirements found.` |
| `.\.venv\Scripts\python.exe -m pytest -q` (run 1) | 0 | `349 passed, 1 warning in 67.59s` |
| `.\.venv\Scripts\python.exe -m pytest -q` (run 2) | 0 | `349 passed, 1 warning in 51.78s` |
| `.\.venv\Scripts\python.exe -m pytest --collect-only -q` | 0 | `349 tests collected in 4.01s` |
| `.\.venv\Scripts\python.exe -m compileall -q app eval dashboard scripts tests` | 0 | `scripts\try_agent.py:7: SyntaxWarning: invalid escape sequence '\.'` |
| `.\.venv\Scripts\python.exe ...\static_audit.py` | 0 | `UTF-8 BOM files: []`, `Bare excepts: []`, `Mutable defaults: []` |
| `.\.venv\Scripts\python.exe ...\unused_check.py` | 0 | 10 unused imports listed |
| `.\.venv\Scripts\python.exe -c "..."` (req pins vs installed) | 0 | `Mismatches: [('packaging', '26.4', '24.2')]` |
| `.\.venv\Scripts\python.exe ...\check6_backend.py` | 0 | `/health` 200, no/bad key 401, bad body 422, empty Gemini key 503, `/requests` 200, unknown 404; missing `GATEWAY_API_KEY` fails with `RuntimeError` |
| `.\.venv\Scripts\python.exe ...\check7_dashboard.py` | 0 | `RO_WRITE_CHECK: FAILED AS EXPECTED`, `APP_MAIN_IMPORTED: False`, `SECRET_TEXT_LEAKED_IN_DATA: False`, `STREAMLIT_HEALTH: 200` |
| `.\.venv\Scripts\python.exe ...\check8_eval.py` | 0 | `verify_dataset_hash(test.json): True`, `CRLF copy: False`; `test` 50 (`15/15/10/10`), `dev` 20 |
| `.\.venv\Scripts\python.exe -m eval.run_eval --dataset eval/test.json --strategy auto --run-name audit-dry --dry-run` | 0 | `Plan for audit-dry-auto: ... Dry run: no calls made.` |
| `.\.venv\Scripts\python.exe -m eval.run_eval/report/calibrate/review --help` | 0 | All 4 CLI help screens printed cleanly |
| `.\.venv\Scripts\python.exe -c "..."` (`Settings` vs `.env.example`) | 0 | `Missing from .env.example: []`, `Extra in .env.example: []` |

---

## 6. NOT VERIFIED and Why

1. **Live Gemini API behavior, real 429/daily quota exhaustion, latency, and token billing:** Prohibited by Phase A no-live-API rule.
2. **End-to-end `eval.run_eval` against a live gateway, `scripts/try_models.py`, `scripts/try_agent.py`:** Prohibited by Phase A no-live-API rule.
3. **Two-experiment comparison (`strong` vs `auto`/`cheap`):** Not yet run (`eval/results/` has no `comparison.md` or `strong`/`cheap` runs).
4. **Docker, CI (`.github/workflows/tests.yml`), PostgreSQL, Redis, architecture diagram:** Deferred / not built yet.
5. **Linux runtime behavior:** Audited on Windows 11 with Windows Store Python 3.13.14 (`.venv` uses WindowsApps AppX reparse points, which required running outside the terminal sandbox).
6. **`ruff` / `flake8` / `mypy`:** Not installed in `.venv`; replaced with `compileall` + AST static checks.
