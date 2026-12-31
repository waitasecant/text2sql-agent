# Pre-registration: M4 self-correction on BIRD (Qwen2.5-Coder-1.5B)

- **Date:** 2026-12-31, written and committed before any online repair run.
- **Code:** `src/text2sql/repair.py` and `Text2SqlTask._repair` (commit 72a6e0a and later).

## Offline evidence that motivated this (tune only, zero model calls)
From `scripts/eval_repair_offline.py` on `bird-tune-qwen2.5-coder-1.5b-zeroshot`:
- **Checks** fire on 40.5% (error), 9.0% (empty) and 2.0% (all NULL) of questions. Every fired case was wrong (81/81, 18/18, 4/4), so repairing only when a check fires can't break a correct answer on tune.
- **"No such column" errors: 74.** The deterministic alias fix (2 rounds) applies to 26. 25 of those then execute and 13 become correct: **+6.5 points without a model call.**
- **Declined, left to the model:** 36 cases where the owning table isn't joined, 11 with an invented column, 1 ambiguous.

## The decision configuration (fixed now, not chosen from the ablation)
`repair_deterministic: true`, `repair_checks: [error, empty, null]`, `repair_hints: true`, `repair_max_rounds: 2`.

## Decision comparison
- **Tune:** decision configuration vs. the M1 baseline (`full` schema, no repair), on BIRD `tune`, 200 questions. Same model and settings as the baseline: Qwen2.5-Coder-1.5B via local vLLM, `temperature 0`, `max_tokens 512`, evidence on.
- **Metric:** `ex_bird`, paired, exact McNemar (two-sided).
- **Rule:** if gain > 0 with p < 0.05 on tune, run one confirmation of the same comparison on BIRD `reserve` (934). Adopt repair for Qwen only if the reserve gain is > 0 with p < 0.05. Otherwise report it as not confirmed.

## Ablation (descriptive only; reported, never used to choose)
All on `tune`, each adding one component:
1. deterministic fix only;
2. + model repair on errors, **without** hints (raw database error only; the classic "self-debug");
3. + hints (schema-grounded feedback);
4. + empty / NULL checks = the decision configuration.

Per row: EX, extra model calls per question, and added latency. Row 2 vs 3 isolates the value of grounded hints. The rows are nested and decided in advance; none is picked as "best".

## Expectations
- The deterministic row should reproduce the offline +6.5 exactly: same cached first answers, same fix.
- Model repair should add less than the 36 + 11 declined cases suggest, because a 1.5B model may not follow the join hint.
- If the reserve effect is real, expect it to be smaller than tune's.

## Flash-Lite
Not tested here. Offline it never errors on tune. Empty/NULL results fire on 4.5% of questions, all wrong, so repair could add at most +4.5 points. That's a later, separately pre-registered test, after the Flash-Lite reserve linking runs free up quota.

## Deviations (recorded as they happen)
- **2026-12-31:** the decision arm first crashed at startup because YAML parses the bare `null` in `[error, empty, null]` as `None`; validation rejected it before any case ran. The check was renamed `all_null` with identical behaviour, and the arm was re-run. Nothing else changed.

## Result (added after the runs, 2026-12-31; the plan above is unchanged)
- **Tune:** baseline (re-run from cache, identical to M1: 28.5%) ? decision configuration **39.0%, +10.5 points**, 21 fixed and 0 broken, p < 0.0001. The rule triggers the reserve confirmation.
- **Reserve (the decision):** baseline 28.5% (all 934 answers from cache, identical case by case to the 2026-12-30 reserve run) ? **37.9%, +9.4 points**, 88 fixed and 0 broken, p ? 6?10???. **Adopted for Qwen.**
- **Ablation (tune, descriptive):** deterministic +6.5 (exactly the offline estimate), + raw-error model repair +1.5, + grounded hints +2.0 with fewer calls, + empty / all-NULL checks +0.5. See ADR 0005.
- **Cost:** 1.62 model calls per question on reserve (50.5% of questions get at least one repair); mean latency 1.4 s ? 2.7 s.
