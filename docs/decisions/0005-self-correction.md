# 0005 — Self-correction: checks, a deterministic fix, and grounded repair

- **Status:** accepted for Qwen2.5-Coder-1.5B on BIRD; not yet tested for Flash-Lite.
- **Date:** 2026-12-31
- **Pre-registration:** [2026-12-31-m4-self-correction-qwen.md](../preregistrations/2026-12-31-m4-self-correction-qwen.md)

## Context
After M2, Qwen's dominant failure on BIRD was "no such column": 34% of all questions. 90% of those are a real column placed on the wrong table or alias, not an invented name. The database error names the column, and the schema knows where it lives. That's precise, *external* feedback, which is exactly the setting where self-correction is known to work. It is not the model judging its own output (Huang et al., 2023).

## Decisions
1. **Repair only when a check fires on a real execution signal:** an error, an empty result, or an all-NULL result. Never "review your answer". On `tune`, every fired case was wrong (81/81, 18/18, 4/4), so this policy can't break a correct answer there. On `reserve` it broke none (0 of 934).
2. **Deterministic fix first.** If the error is `no such column: T1.x` and exactly one table in the query has `x`, re-point the qualifier to that table's alias. It's a pure text substitution, it runs up to twice (queries often have two wrong qualifiers), and it needs no model call. The fix declines when it's ambiguous: the column's table isn't joined (36 of 74 tune cases), the column exists nowhere (11), or it's on two joined tables (1).
3. **Grounded hints for the model.** For the cases the fix declines, the feedback names which tables have the column, what they're aliased as, and the exact join condition from the foreign keys; for invented columns, the closest real names. It's sent as a follow-up turn after the model's own answer.
4. **Keep the best result seen**, ranked rows > empty/NULL > error, so a repair that makes things worse is discarded.
5. **At most 2 rounds.** Repair is off by default (`repair_*` task params), so earlier runs and caches are unaffected.
6. **The `null` check is named `all_null`,** because YAML parses a bare `null` in a config list as `None`.

## Results (Qwen2.5-Coder-1.5B, BIRD, `full` schema)
Ablation on `tune` (200). Nested rows, decided in advance, descriptive only:

| Configuration | EX | Step gain | Model calls / question | Mean latency |
|---|---|---|---|---|
| Baseline | 28.5% | | 1.00 | 1.56 s |
| + deterministic alias fix | 35.0% | +6.5 | 1.00 | 1.49 s |
| + model repair on errors, raw error text | 36.5% | +1.5 | 1.52 | 2.48 s |
| + grounded hints | 38.5% | +2.0 | 1.42 | 2.43 s |
| + empty / all-NULL checks (decision config) | 39.0% | +0.5 | 1.66 | 2.98 s |

**Pre-registered confirmation on `reserve` (934):** 28.5% → **37.9%, +9.4 points**. 88 questions fixed, 0 broken, exact McNemar p ≈ 6×10⁻²⁷. The tune estimate (+10.5) shrank slightly, as expected.

## Consequences
- **Most of the gain is free:** the deterministic fix gives +6.5 of the +10.5 on tune with no model call and no latency.
- **Grounded hints beat raw errors and cost less:** +2.0 points with *fewer* calls, because fixes land in the first round. This is the main argument for building hints from the semantic layer rather than forwarding raw database errors.
- **The empty-result check is weak for this model.** On reserve, 132 empty-result repairs produced rows only 4 times, while adding a model call each time. Worth revisiting with a value-aware hint (which stored values look like the filter), or dropping it for small models.
- **Cost:** with the decision config, latency roughly doubles on average (1.4 s → 2.7 s on reserve) because half the questions get at least one extra call. A latency-sensitive deployment could use the deterministic fix plus error repair and skip the empty check.
- **Flash-Lite never errors on BIRD tune,** so only the empty/all-NULL checks apply. They fire on 4.5% of questions, all wrong, which caps the possible gain at +4.5 points. That needs its own pre-registered test once the BIRD linking confirmation has freed the API quota.
