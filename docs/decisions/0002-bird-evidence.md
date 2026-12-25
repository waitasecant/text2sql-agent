# 0002 — Use BIRD's `evidence` hints in the primary setting

- **Status:** accepted
- **Date:** 2026-12-26

## Context
Each BIRD question comes with an `evidence` string written by annotators (e.g. "Eligible free rate = `Free Meal Count (K-12)` / `Enrollment (K-12)`"); 148 of 1,534 are empty. The BIRD leaderboard reports results *with* evidence. In a real deployment no one writes evidence per question; that knowledge has to come from a semantic layer (M2).

## Decision
- The primary reported setting uses evidence (`use_evidence: true`), so numbers are comparable with published BIRD results.
- A no-evidence run is reported alongside. That gap is the knowledge a semantic layer has to supply, and it motivates M2.
- The TPC-DS set has no evidence; business definitions live in `docs/tpcds-business-definitions.md` and are deliberately *not* given to the model until M2.

## Consequences
- Measured on BIRD `test` with Qwen2.5-Coder-1.5B: evidence is worth **+6.2 points** of EX ([2.2, 10.2], McNemar p = 0.004): 29.0% with vs 22.8% without.
