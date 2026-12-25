# text2sql-agent — "Talk to your Lakehouse"

Ask a business question in plain English; the agent writes SQL, runs it safely, fixes its own errors and explains the answer. Evaluated by **execution accuracy (EX)**: does the predicted query return the same result as the gold query?

**Status: M1 (baseline + eval loop).** Numbers below are the zero-shot baseline that later milestones must beat.

| Metric (zero-shot, local Qwen2.5-Coder-1.5B) | BIRD dev `test` (n=400) | TPC-DS own set `test` (n=20) |
|---|---|---|
| EX, BIRD-official (set equality) | **29.0%** [24.8, 33.5] | 10.0% [0, 25] |
| EX, strict (multiset, order-aware) | **25.2%** [21.0, 29.5] | 10.0% [0, 25] |
| Query executed without error | 55.0% [50.0, 59.8] | 15.0% [0, 30] |
| Latency p50 / p95 (generate + execute) | 1.45 s / 2.49 s | 2.36 s / 9.89 s |
| Prompt size (tokens per question) | ~2.25k | ~10.8k |
| Cost | $0 API (self-hosted; GPU cost comes from P5) | $0 API |

95% bootstrap CIs in brackets. Hardware: RTX A1000 6 GB laptop GPU, vLLM 0.36, BF16, greedy decoding. Frontier and cheap-API baselines: pending.

**Main finding:** 150 of 400 BIRD failures (38%) are *"no such column"*: the model invents column names, e.g. `FRPM_Count_Ages_5_17` for `` `FRPM Count (Ages 5-17)` ``. On TPC-DS, 14 of 20 queries reference non-existent columns in a 24-table, 10.8k-token schema. Schema linking (M2) is the next lever.

**Comparator gap:** BIRD-official EX is 3.8 points higher than strict EX on the same predictions, because it ignores duplicate rows and row order. The strict comparator is the one later used as the RL reward.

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
