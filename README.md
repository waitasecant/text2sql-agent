# text2sql-agent — "Talk to your Lakehouse"

Ask a business question in plain English; the agent writes SQL, runs it safely, fixes its own errors and explains the answer. Evaluated by **execution accuracy (EX)**: does the predicted query return the same result as the gold query?

**Status: M1 complete (baseline + eval loop + error analysis).** Numbers below are the zero-shot baselines that later milestones must beat. Same prompt for every model: CREATE TABLEs + 3 example rows, BIRD evidence included, temperature 0.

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

**Main failure (small model):** 150 of 400 BIRD failures (38%) are *"no such column"*: Qwen invents column names, e.g. `FRPM_Count_Ages_5_17` for `` `FRPM Count (Ages 5-17)` ``. On TPC-DS's 24-table, 10.8k-token schema, it mixes up columns across tables. Schema linking (M2) is the next lever.

**Comparator gap:** BIRD-official EX is 2.7–3.8 points above strict EX on the same predictions, because it ignores duplicate rows and row order. Strict EX is the one later used as the RL reward.

**Main model: Gemini 3.1 Flash-Lite**, chosen on `tune`, not `test` ([ADR 0003](docs/decisions/0003-model-selection-on-tune.md)): it ties 3.5 Flash-Lite on quality (+3.0 points, p = 0.29) but is 25% cheaper with less than half the p95 latency.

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
