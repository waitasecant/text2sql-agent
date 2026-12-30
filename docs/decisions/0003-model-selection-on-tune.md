# 0003 — Choose the agent's main model on `tune`, not `test`

- **Status:** accepted
- **Date:** 2026-12-26

## Context
On BIRD `test`, Gemini 3.1 Flash-Lite and 3.5 Flash-Lite tie (+2.8 points, p = 0.12). On the TPC-DS `test` set, 3.1 wins by 35 points (p = 0.04). It's tempting to pick 3.1 from these numbers, but choosing a configuration because it scored best on `test` turns `test` into a tuning set. Then the reported number is optimistically biased (the winner's curse), and the more alternatives compared, the larger the bias.

Constraints: Gemini free tier only. Helium has 20 requests/day (unusable for evals); each Flash-Lite model has 500/day.

## Decision
- Run both Flash-Lite models on BIRD `tune` (200) and TPC-DS `tune` (10), and choose the agent's main API model from those results plus cost and latency.
- Error analysis (~50 failures) uses the chosen model's `tune` run.
- `test` numbers for both models stay in the README as baselines, not as the selection criterion.

## Consequences
- Costs a day of free-tier quota (400 requests).
- The TPC-DS `tune` split has only 10 questions, too few to separate the models alone; growing the own set to ~150 questions (planned for M2–M4) fixes this for later decisions.

## Outcome (2026-12-30)
| BIRD `tune` (200) | 3.1 Flash-Lite | 3.5 Flash-Lite |
|---|---|---|
| EX (official) | 64.0% [57.5, 70.5] | 61.0% [54.0, 67.5] |
| Executes | 100% | 95.5% |
| Latency p50 / p95 | 1.02 s / 2.12 s | 1.57 s / 5.47 s |
| $ per 1k | $0.68 | $0.90 |

The paired difference is +3.0 points [−1.5, 7.5], McNemar p = 0.29: a tie in quality. TPC-DS `tune`: both 60% (1 vs 1 discordant). **Chosen: `gemini-3.1-flash-lite`**: equal quality, 25% cheaper, less than half the p95 latency, and every query executes. Gemini's frontier models aren't on the free tier, so Flash-Lite also serves as the "frontier" reference for P3.
