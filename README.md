# text2sql-agent — "Talk to your Lakehouse"

Ask a business question in plain English; the agent writes SQL, runs it safely, fixes its own errors and explains the answer. Evaluated by **execution accuracy (EX)**: does the predicted query return the same result as the gold query?

**Status: M4 complete (self-correction) for the local model; M2 complete (semantic layer + schema linking).** The M1 tables below are zero-shot baselines on the full schema (CREATE TABLEs + 3 example rows, BIRD evidence included, temperature 0); M4 and M2 results follow. Every decision since 2026-12-31 is [pre-registered](docs/preregistrations/) before it's run.

**M4 headline:** execution-grounded self-correction lifts Qwen2.5-Coder-1.5B on BIRD from **28.5% to 37.9%** on 934 held-out questions (pre-registered; 88 questions fixed, **0 broken**). Most of the gain comes from a deterministic fix that needs no model call.

**M2 headline:** on our TPC-DS business questions (24 tables, 425 columns), the semantic layer + schema linking lifts Gemini 3.1 Flash-Lite from **74.3% to 88.6%** on unseen `test` questions (glossary-dependent questions: 66.7% → 85.2%) while cutting prompt size **3.4×** and cost per question by 17%. On BIRD's small schemas (~75 columns), linking has no measurable effect (pre-registered check on 934 held-out questions: +1.5 points, p = 0.39).

**BIRD dev `test` (n=400)**

| Model | EX (BIRD-official) | EX (strict) | Executes | Latency p50 / p95 | $ per 1k questions* |
|---|---|---|---|---|---|
| Gemini 3.1 Flash-Lite | **64.5%** [59.8, 69.2] | 61.0% | 100% | 0.99 s / 1.47 s | $0.68 |
| Gemini 3.5 Flash-Lite | 61.8% [57.0, 66.5] | 59.0% | 97.2% | 1.38 s / 4.97 s | $0.91 |
| Qwen2.5-Coder-1.5B (local, vLLM) | 29.0% [24.8, 33.5] | 25.2% | 55.0% | 1.45 s / 2.49 s | GPU only (P5) |
| Qwen2.5-Coder-1.5B, *without* BIRD evidence | 22.8% [18.8, 26.8] | 20.5% | 60.8% | 1.48 s / 2.88 s | GPU only |

**Own TPC-DS business set `test` (n=20; 16 need a business definition the model isn't given)**

| Model | EX | EX on `needs:glossary` (n=16) | Executes | $ per 1k questions* |
|---|---|---|---|---|
| Gemini 3.1 Flash-Lite | **75%** [55, 90] | 69% | 100% | $1.33 |
| Gemini 3.5 Flash-Lite | 40% [20, 60] | 25% | 100% | $4.15 |
| Qwen2.5-Coder-1.5B | 10% [0, 25] | 0% | 15% | GPU only |

95% bootstrap CIs in brackets. \*Paid-tier list prices as of 2026-12-26 (runs used the free tier); includes thinking tokens. Local: RTX A1000 6 GB laptop GPU, vLLM 0.36, BF16. Gemini Flash-Lite serves as the frontier reference: Gemini's frontier models aren't available on the free tier.

**Paired comparisons** (`evalcore compare`, same questions):
- **Flash-Lite vs Qwen 1.5B on BIRD: +32.8 points** [27.3, 38.0], McNemar p < 0.0001. This is the gap P3 (RL post-training) has to close.
- **3.1 vs 3.5 Flash-Lite on BIRD: +2.8 points [−0.5, 6.0], p = 0.12, a statistical tie**, despite 3.1 being older, cheaper and faster.
- **3.1 vs 3.5 Flash-Lite on TPC-DS: +35 points, p = 0.04**, entirely on glossary-dependent questions. Both always execute; 3.5 picks a different but plausible business definition (e.g. a different revenue column). M2's semantic layer should close this gap.
- **BIRD evidence is worth +6.2 points** [2.2, 10.2] to Qwen (p = 0.004). That's the knowledge a semantic layer has to supply when nobody writes per-question hints.

**Main failure (small model):** 150 of 400 BIRD failures (38%) are *"no such column"*. Measured on 934 held-out questions in M2, **90% of these are real columns placed on the wrong table or alias** (e.g. `T1.WBC` when `WBC` is in `Laboratory AS T2`); only ~5% are invented names. The database error says exactly what's wrong, which makes this the target for M4's self-correction.

**Comparator gap:** BIRD-official EX is 2.7–3.8 points above strict EX on the same predictions, because it ignores duplicate rows and row order. Strict EX is the one later used as the RL reward.

**Main model: Gemini 3.1 Flash-Lite**, chosen on `tune`, not `test` ([ADR 0003](docs/decisions/0003-model-selection-on-tune.md)): it ties 3.5 Flash-Lite on quality (+3.0 points, p = 0.29) but is 25% cheaper with less than half the p95 latency.

## Self-correction (M4)
After running a query, check for an **error**, an **empty result** or an **all-NULL result**. Only then repair, using feedback from the database, never the model judging itself ([`repair.py`](src/text2sql/repair.py), [ADR 0005](docs/decisions/0005-self-correction.md)):
1. **Deterministic alias fix:** `no such column: T1.WBC`, where `WBC` exists on exactly one joined table, is re-pointed to that table's alias. No model call.
2. **Grounded model repair:** the model gets its query back with the database error *plus* a hint built from the schema: which tables have the column, what they're aliased as, and the join condition. For invented columns, the closest real names.
3. **Keep the best result** across at most 2 rounds (rows > empty > error), so a bad repair is discarded.

**Measured offline first** ([`scripts/eval_repair_offline.py`](scripts/eval_repair_offline.py), zero model calls): on Qwen's `tune` answers, every case a check fires on is wrong, and the deterministic fix alone predicts +6.5 points.

**Ablation on BIRD `tune` (200), Qwen 1.5B.** Nested rows, fixed in advance, descriptive only:

| Configuration | EX | Step gain | Model calls / question | Mean latency |
|---|---|---|---|---|
| Baseline (M1, full schema) | 28.5% | | 1.00 | 1.56 s |
| + deterministic alias fix | 35.0% | **+6.5** | 1.00 | 1.49 s |
| + model repair on errors, raw error text | 36.5% | +1.5 | 1.52 | 2.48 s |
| + grounded hints | 38.5% | **+2.0** | 1.42 | 2.43 s |
| + empty / all-NULL checks (pre-registered config) | 39.0% | +0.5 | 1.66 | 2.98 s |

**Pre-registered confirmation on BIRD `reserve` (934):** 28.5% ? **37.9%, +9.4 points**. 88 questions fixed, 0 broken, exact McNemar p ? 6?10???.

**What we learned:**
- **Cheap structure beats model calls.** The deterministic fix gives 62% of the gain at zero cost and with no added latency.
- **Grounded hints are better *and* cheaper than forwarding raw errors:** +2.0 points with fewer calls, because fixes land in the first round.
- **The empty-result check barely helps a small model.** On reserve, 132 empty-result repairs produced rows only 4 times. It needs a value-aware hint, or should be dropped for latency.
- **The main model (Flash-Lite) never errors on BIRD,** so only the empty/all-NULL checks apply. They fire on 4.5% of `tune` questions, which caps the gain at +4.5 points. That test is pending API quota.

## Semantic layer + schema linking (M2)
**What it does** ([ADR 0004](docs/decisions/0004-semantic-layer-and-linking.md)):
- **Semantic layer:** the live schema plus a YAML overlay with descriptions, value formats, join rules and a business glossary. For BIRD it's generated from BIRD's column-description files; for TPC-DS it's curated in [`semantic/tpcds.yaml`](semantic/tpcds.yaml).
- **Schema linking** ([`linking.py`](src/text2sql/linking.py)) picks the tables, columns, glossary terms and stored values each question needs, combining:
  - BM25 keyword search;
  - local embeddings (bge-small);
  - value matching;
  - foreign-key join closure.
- **Prompt rendering:** only that slice goes into the prompt, with descriptions as SQL comments.

**Linking recall, measured offline with no LLM calls** ([`scripts/eval_linking.py`](scripts/eval_linking.py)): does the pruned schema keep every table and column the gold query uses?

| | Kept | Questions fully covered |
|---|---|---|
| TPC-DS, top-20 selected columns | ~60 of 425 columns | 100% on the 10 questions the rules were developed on; **93% / 87%** on 30 unseen tune / test questions |
| BIRD, top-10 whole tables | ~57 of ~75 columns | 98.5% (`tune`) |

**End-to-end EX** (`linked` = semantic slice; `described` = every table + descriptions + glossary; `full` = M1):

| | full | described | linked | linked vs full (paired) |
|---|---|---|---|---|
| Flash-Lite, TPC-DS `tune` (25) | 72.0% | 96.0% | **100%** | +28.0 [12, 48], p = 0.016 |
| Flash-Lite, TPC-DS `test` (35) | 74.3% | – | **88.6%** | +14.3 [−5.7, 34.3], p = 0.27 |
| Qwen 1.5B, TPC-DS `test` (35) | 5.7% | – | 14.3% | +8.6 [0, 20], p = 0.25 |
| Qwen 1.5B, BIRD `tune` (200) | 28.5% | 24.0% | 36.5% | +8.0 [1.5, 14.5], p = 0.03 |
| Qwen 1.5B, BIRD `test` (400) | 29.0% | – | 28.5% | −0.5 [−5.2, 4.2], p = 0.92 |
| **Qwen 1.5B, BIRD `reserve` (934), pre-registered** | 28.5% | – | 30.0% | **+1.5 [−1.5, 4.6], p = 0.39** |

Prompt size and cost (Flash-Lite, TPC-DS test): ~13.0k → **~3.8k tokens per question**; $1.36 → $1.12 per 1k questions.

**What we learned:**
- **Linking pays off when schemas are large.** On TPC-DS the model sees ~60 relevant columns instead of 425, plus the business definitions, and the "plausible but wrong definition" failures from M1 mostly disappear.
- **On small schemas it doesn't matter.** BIRD databases already fit, and Qwen's main error (right column, wrong table) isn't caused by schema size.
- **Beware the best of many variants.** The +8 on BIRD `tune` came from picking the best of six variants on 200 questions. It didn't replicate on `test` or on the pre-registered `reserve` check: a textbook winner's curse, documented in the [failure log](docs/failure-log.md).
- **Agent configuration:** `linked` mode for large schemas (TPC-DS: selected columns, top-20, with descriptions). For BIRD and Flash-Lite, a pre-registered `tune` comparison gave linked +5.0 points (64.0% ? 69.0%, p = 0.041). That makes it a candidate only. The [pre-registered `reserve` confirmation](docs/preregistrations/2026-12-31-bird-flash-lite-linking-reserve.md) runs over several days of free quota; until it decides, BIRD stays on `full`.

## Error analysis (M1)
50 of the main model's 72 failures on BIRD `tune`, read and labelled by hand ([labels](evals/error_analysis/bird-tune-gemini-3.1-flash-lite-zeroshot.yaml)):

| Primary cause | Share | Typical case |
|---|---|---|
| **Gold answer wrong**; prediction correct or defensible | **44%** | gold counts lab-test rows for "how many patients"; sorts times stored as text; contradicts its own evidence hint |
| Output shape (right logic, different columns or rows) | 24% | name vs id; concatenated full name; missing `ROUND(…, 4)`; arbitrary `LIMIT 1` |
| Schema linking | 10% | "gas use" summed from transaction amounts instead of `Consumption` |
| Evidence misuse / filter logic / value mismatch | 16% | `= 'Education'` instead of `LIKE '%Education%'` |
| Aggregation, join, other | 6% | |

**What it changes:**
- **BIRD EX understates strong models.** About a third of Flash-Lite's measured failures are genuine errors, so its improvements can't be measured reliably on BIRD alone.
- **M2 still comes first:** it targets the failures that *are* real, Qwen's invented columns and TPC-DS business definitions.
- **The curated TPC-DS set becomes the main decision set**, grown to ~60 questions during M2.
- **For P3:** noisy gold means a noisy RL reward, so training pairs need filtering.

## How it works (M1)
```
question (+ BIRD evidence) ──► prompt: CREATE TABLEs + 3 example rows per table
                               ──► LLM (OpenAI-compatible: vLLM / Gemini / ...)
                               ──► extract SQL ──► validate (sqlglot: one read-only query)
                               ──► execute in sandbox (read-only, timeout, row cap)
                               ──► compare with gold result (two comparator modes)
```
- `src/text2sql/engines.py`: sandboxed SQLite and DuckDB execution. Generated SQL is untrusted input: one-statement query-only validation, read-only connections, DuckDB external access disabled with settings locked, wall-clock timeout, row cap.
- `src/text2sql/compare.py`: EX comparator. `bird_official` matches BIRD's evaluation script; `strict` counts duplicates, respects a top-level `ORDER BY`, tolerates float noise, and accepts permuted columns.
- `packages/evalcore/`: generic eval core (async runner, response cache, DuckDB results, bootstrap CIs, McNemar). It never imports project code; CI enforces this with import-linter.

## Evaluation
| Dataset | Source | Splits |
|---|---|---|
| BIRD dev | [bird-bench.github.io](https://bird-bench.github.io) (CC BY-SA 4.0), 11 SQLite DBs, 1,534 questions | Frozen and stratified by database × difficulty: `tune` 200 · `test` 400 · `reserve` 934. IDs in `evals/datasets/bird_dev_splits.json` |
| TPC-DS business set | 30 hand-written retail questions over TPC-DS sf=1 in DuckDB; gold SQL follows [business definitions](docs/tpcds-business-definitions.md) | `tune` 10 · `test` 20; grows to ~150 during M2–M4 |

`test` is used only for reported numbers: never for prompt tuning, few-shot pools or DSPy.

```bash
make data                       # download BIRD dev, build splits, generate TPC-DS (~1.7 GB)
MAX_MODEL_LEN=12288 serve.sh    # any OpenAI-compatible endpoint works
export LLM_BASE_URL=http://localhost:8000/v1 LLM_MODEL=Qwen/Qwen2.5-Coder-1.5B-Instruct
uv run evalcore run evals/configs/bird_dev.yaml --name my-run
uv run evalcore summary my-run --by difficulty:
uv run evalcore compare <baseline-run> my-run        # paired bootstrap CI + exact McNemar
```
Committed baselines (per-case SQL, results, scores) are in `evals/baselines/`.

## Failure analysis
See [docs/failure-log.md](docs/failure-log.md).

## Decisions
See [docs/decisions/](docs/decisions/).

## Limitations
- EX can mark a correct query wrong when the gold `ORDER BY ... LIMIT` cuts through a tie (BIRD lists 42 such questions in `dev_tied_append.json`), and it can mark a wrong query right when the database happens to produce the same result. The TPC-DS gold queries are checked for LIMIT ties when built.
- BIRD has known gold-label noise; error analysis tracks "gold wrong" as its own category.
