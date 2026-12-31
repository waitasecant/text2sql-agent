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

## Result (added after the run, 2026-12-31; the plan above is unchanged)
- **Control check passed.** A re-run of `full` at HEAD was served 200/200 from the response cache, so its prompts are byte-identical to `905aecd`. Same score (64.0%). One case (`bird-dev-406`) is unscoreable under the truncated-gold rule, in both arms.
- **Comparison:** `full` 64.0% → `linked` 69.0%, **+5.0 points** (paired bootstrap 95% CI [1.0, 9.5]). 15 questions gained and 5 lost, McNemar exact **p = 0.041**.
- **Decision under the rule:** *candidate only.* `full` stays the BIRD default until the reserve confirmation ([2026-12-31-bird-flash-lite-linking-reserve.md](2026-12-31-bird-flash-lite-linking-reserve.md)) decides.
- **Descriptive only (not used to decide):**
  - The gains are spread out: 9 of 11 databases gained and none dominates. By difficulty: simple +7/−2, moderate +8/−1, challenging +0/−2.
  - Linked prompts were slightly *larger* than full (6,910 vs 6,435 characters on average; 4.3 tables kept per question), because linked mode adds column descriptions and BIRD's schemas are small. So any effect may come from the descriptions rather than from pruning. This run can't separate the two.