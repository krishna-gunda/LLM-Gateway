# Frozen dataset changelog

## 2026-12-22 — Phase 7c approved dataset updates

- Old dataset SHA-256: `d8845bc8d8779a589b1f755140c11fff9b0ea6959d2ed9367fb2066c452e366a`
- New dataset SHA-256: `98924b4beeee75e20e5505faf78350f418c86a89391c2873805f0aa6b19cdf60`

| Case | Change | Reason |
|---|---|---|
| T041 | `forbidden_phrases`: `["processing", "delivered"]` -> `["processing"]` | The forbidden word `delivered` matched benign delivery-date wording ("expected to be delivered on 2026-04-20") in an answer that correctly reported status `shipped`. The phrase matcher worked as designed; the forbidden phrase was overbroad. |
| T016 | `judge`: `false` -> `true` | Phase 7b answer was semantically correct but missed exact required-fact wording; let the judge grade open-ended phrasing. |
| T017 | `judge`: `false` -> `true` | Phase 7b answer expressed the required facts with different wording; let the judge grade open-ended phrasing. |
| T019 | `judge`: `false` -> `true` | Phase 7b answer expressed the load-balancer fact with different wording and was misrouted; let the judge grade open-ended phrasing. |

No other dataset fields were changed; every `expected_category` is unchanged. Category counts remain 15 simple / 15 medium / 10 complex / 10 agent (50 total).

run phase7b-auto discarded: produced with the old dataset and old scoring. Its database records are left untouched for audit only and must not be used as evaluation results.

Phase 7c scoring/judge policy note: `judge=true` cases now receive missing required facts as a checklist instead of auto-failing on wording; wrong tool, wrong arguments, forbidden phrases and infra errors remain hard outcomes. Dataset-wide upper bound is 13 `judge()` calls per 50-case run, three more than the Phase 7b ceiling of 10. With up to 2 retries on retryable non-rate-limit judge errors, those calls can require up to 39 provider attempts total (26 additional attempts).
