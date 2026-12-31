# Pre-registration: schema linking on BIRD for Gemini 3.1 Flash-Lite

- **Date:** 2026-12-31, written and committed before the run.
- **Why this exists:** M2 found a +8-point "win" on BIRD `tune` that didn't replicate (see `docs/failure-log.md`, winner's curse). From now on, every comparison that drives a decision is written down here first.

## Question
Should BIRD's default `schema_mode` be `linked` instead of `full` when the model is Gemini 3.1 Flash-Lite?

## The single comparison
- **Treatment:** `schema_mode: linked`, `link_column_mode: all`, `link_top_k: 10`. These are the same settings as the Qwen reserve check, not re-tuned.
- **Control:** `schema_mode: full`, the existing run `bird-tune-gemini-3.1-flash-lite-zeroshot` (`905aecd`). Before relying on it, a cached re-run of `full` at HEAD must be served 100% from the response cache. That proves the prompts are identical.
- **Data:** BIRD `tune` (200 questions). Same model, `temperature 0`, `max_tokens 8192`, evidence on, 3 sample rows.
- **Metric:** `ex_bird`, paired by question. Test: exact McNemar, two-sided.
- **No other variants** are run on `tune` for this question.

## Decision rule
| Outcome | Decision |
|---|---|
| Gain ≥ 0 points with p < 0.05 | Candidate only. Adopt `linked` for BIRD only after a confirmation on `reserve` that is pre-registered separately. That costs ~1,900 requests, so it spans several days of quota. |
| Anything else | Keep `full` for BIRD. It is simpler and every question on a database shares the schema prefix, which helps prompt caching later. |

**Prior expectation:** no effect. BIRD databases are small (~75 columns), and Qwen showed +1.5 (p = 0.39) on `reserve`.

## Reported but not used for the decision
Input tokens and cost per question, accuracy by difficulty, and per-database net change.

## Budget
About 200 Flash-Lite requests for the treatment run. The control re-run should cost 0 because it is served from cache.
