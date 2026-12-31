# Pre-registration: reserve confirmation of BIRD linking for Gemini 3.1 Flash-Lite

- **Date:** 2026-12-31, written and committed before any reserve run.
- **Trigger:** the tune comparison ([2026-12-31-bird-flash-lite-linking.md](2026-12-31-bird-flash-lite-linking.md)) gave +5.0 points, p = 0.041. Under that plan this makes `linked` a candidate that needs confirmation here.

## The single comparison
- **Arms:** exactly the two configurations from the tune run, unchanged.
  - **Control:** `schema_mode: full`.
  - **Treatment:** `schema_mode: linked`, `link_column_mode: all`, `link_top_k: 10`.
- **Shared settings:** Gemini 3.1 Flash-Lite, `temperature 0`, `max_tokens 8192`, evidence on, 3 sample rows.
- **Data:** BIRD `reserve`, all 934 questions. This split has never been run with Flash-Lite.
- **Metric:** `ex_bird`, paired by question, exact McNemar test (two-sided). Unscoreable cases (truncated gold) are excluded from both arms.

## Decision rule
| Outcome on reserve | Decision |
|---|---|
| Gain > 0 with p < 0.05 | Adopt `linked` (top-10 whole tables) as the BIRD default for Flash-Lite. Report the reserve effect size, not the tune one. |
| Anything else | Keep `full` for BIRD. Report the tune +5.0 as a non-replication, next to the Qwen one. |

No second look: the test is computed once, after both arms have all 934 questions.

## How the runs are executed (quota: 500 requests/day)
- **Cost:** about 1,870 uncached requests, so roughly 4–5 days.
- **Lockstep:** both arms advance together over the same questions each day, using `--resume RUN --limit N` with a growing N (`limit` isn't part of the config hash). A model update on Google's side would then hit both arms equally.
- **No peeking:** partial results are not compared while the runs are incomplete. Only the run logs (progress and error counts) are read.

## Expectation
The tune estimate is likely too high (regression to the mean), even though only one variant was tested. If the effect is real, expect it to be smaller than +5.

## Execution notes (added 2026-12-31, after day 1; no change to the comparison)
- **Day 1:** both arms ran the first 130 questions. The arms recorded commits `72a6e0a` and `3d8c80f`; nothing that builds prompts changed between them (only docs and an offline script).
- **From day 2:** chunks run from a git worktree frozen at tag `reserve-linking-frozen` (`f702172`), so M3 work on `main` can't change the prompts halfway through. Since `72a6e0a`, `src/` has changed only in the repair module, which is off for both arms. The runner refuses to start if the frozen worktree has moved or is dirty.
- **Not covered by the config hash:** the BIRD semantic overlays in `data/semantic/bird/` (used by the linked arm). They must not be regenerated until the check completes.
