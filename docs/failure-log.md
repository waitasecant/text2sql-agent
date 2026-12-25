# Failure log

One entry per real failure. This becomes the README's "Failure analysis" section, so record failures as they happen.

## 2026-12-26 — Baseline: 38% of BIRD failures are invented column names
- **Symptom:** only 55% of generated queries execute; 150 of 179 execution errors on BIRD `test` are `no such column`.
- **Detected by:** grouping per-case `pred_error` in the results DB after the first baseline.
- **Root cause:** the 1.5B model rewrites spaced or quoted column names into identifiers that look plausible (`FRPM_Count_Ages_5_17` for `` `FRPM Count (Ages 5-17)` ``) or attaches columns to the wrong table alias. On TPC-DS, the full 24-table schema (~10.8k tokens) leads it to mix columns across fact tables (`ws.store_sk`).
- **Fix:** planned for M2: schema linking (retrieve and prune tables and columns before generation) and value retrieval. M4's execution-error repair loop is the second line of defence.
- **Regression guard:** `executed` is tracked as its own metric in every run, so a drop shows up separately from EX.

## 2026-12-26 — Baseline run killed halfway
- **Symptom:** the BIRD `test` run stopped at 240/400 cases, and the vLLM server disappeared with it.
- **Detected by:** the run had no `finished_at` in the results DB; `evalcore runs` still listed it.
- **Root cause:** vLLM and the eval were started from separate tool shell sessions; when the session ended, both were killed.
- **Fix:** a self-contained script starts vLLM, runs the evals, then stops vLLM, all in one process tree, with output to a log file. Runs with `cache_mode=refresh`, so every latency number is a real measurement, not a cache hit.
- **Regression guard:** `ResultsDB.summary` excludes cached cases from latency percentiles and reports how many uncached cases the latency is based on.

## 2026-12-26 — TPC-DS prompts exceed the 4k context
- **Symptom:** the TPC-DS schema prompt (CREATE TABLEs + 3 example rows for 24 tables) is ~10.7k tokens, more than the 4,096-token context used for the vLLM smoke test.
- **Detected by:** counting schema prompt tokens per database with the model's tokenizer before the first run.
- **Fix:** serve with `MAX_MODEL_LEN=12288`. The 0.8 GiB KV cache holds ~30k tokens, so only ~2 such requests fit concurrently. This makes schema pruning (M2) a latency and throughput fix as well as an accuracy fix.

## 2026-12-26 — Wrong expectation in a comparator test
- **Symptom:** the test asserting BIRD-official EX treats `Decimal('2.50')` and `2.5` as different failed.
- **Root cause:** Python's `Decimal('2.5') == 2.5` is `True`, and their hashes match, so a set comparison treats them as equal. The test was wrong, not the comparator.
- **Fix:** corrected the expectation. Lesson: comparator tests should be checked against the actual Python semantics of the reference implementation, not assumed.
