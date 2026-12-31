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

## 2026-12-26 — Cost of Gemini thinking models under-reported
- **Symptom:** a Gemini Helium probe returned `completion_tokens: 0` but `total_tokens: 62` for an empty reply.
- **Detected by:** probing each model with a tiny request before running evals, and checking the usage fields.
- **Root cause:** Gemini's OpenAI-compatible API leaves thinking tokens out of `completion_tokens` (OpenAI includes them) but counts them in `total_tokens`, and bills them as output. The cost wrapper priced only `completion_tokens`, so it would have under-reported Helium's cost several-fold (~1,450 hidden thinking tokens per BIRD question). Thinking also counts against `max_tokens`, which is why a 20-token cap returned an empty reply.
- **Fix:** billed output = `max(completion_tokens, total_tokens − prompt_tokens)` (correct for both APIs); `reasoning_tokens` logged separately; `max_tokens: 8192` for Gemini runs.
- **Regression guard:** `test_hidden_thinking_tokens_are_billed_as_output`.

## 2026-12-26 — Free-tier quota: retries that couldn't succeed
- **Symptom:** the first Helium baseline produced 34 errors in a row; the second-ever attempt would have slept for 11 hours.
- **Detected by:** the run's errors in the call log; the 429 body said "requests per day limit exceeded… limit: 20… retry in 10h56m".
- **Root cause:**
  - Helium's free tier allows **20 requests/day**, and the 20-question pilot had used them.
  - The SDK couldn't parse Gemini's 429 body (a JSON *list*), so its error message was just "Error code: 429".
  - My retry loop did detect the daily quota per call, but the run carried on making one doomed call per case.
  - Server-suggested delays bypassed the back-off cap.
- **Fix:**
  - Own retry module (`text2sql/retry.py`) that reads Google's `RetryInfo`/`QuotaFailure` details and paces requests client-side.
  - A circuit breaker that stops calling the API for the rest of the run after a daily-quota error.
  - Delays above the cap fail fast.
  - The raw error body is logged.
  - `evalcore run --resume` re-runs only failed cases once quota resets.
- **Regression guard:** `test_daily_quota_fails_fast`, `test_long_server_delay_fails_instead_of_sleeping`, `test_generator_stops_calling_api_after_daily_quota`, `test_resume_reruns_only_failed_cases`.

## 2026-12-26 — Retry back-off inflated latency
- **Symptom:** the Helium pilot reported p50 latency of 28 s.
- **Root cause:** latency was wall time per case, including the SDK's hidden retry waits.
- **Fix:** latency = the successful attempt's generation time + execution time (tasks can report their own latency to evalcore); attempts and wait time are stored per case.

## 2026-12-26 — Corrupted line in the call log
- **Symptom:** `.llmlogs/calls.jsonl` contained one line of NUL bytes.
- **Root cause:** the process was killed mid-write when the earlier run was interrupted; the filesystem kept a zero-filled block.
- **Fix:** removed the line; `make costs` now skips malformed lines (`ignore_errors`).

## 2026-12-30 — 44% of the main model's "failures" are wrong gold answers
- **Symptom:** Gemini 3.1 Flash-Lite fails 72 of 200 BIRD `tune` questions, but many predictions looked correct on inspection.
- **Detected by:** manual error analysis of 50 sampled failures (`evals/error_analysis/bird-tune-gemini-3.1-flash-lite-zeroshot.yaml`).
- **Root cause:** 22 of 50 failures (44%) are BIRD label errors where the prediction is correct or defensible. Patterns:
  - gold counts rows instead of entities ("how many patients" → lab-test rows);
  - gold sorts numbers stored as text (`'1:07.411'`);
  - gold contradicts its own evidence hint;
  - gold adds columns the question doesn't ask for;
  - gold joins on meaningless keys.
  
  Another 12 (24%) are "output shape": right logic, different but often defensible column choice (name vs id, concatenated vs separate names).
- **Consequence:** BIRD EX understates strong models; Flash-Lite's genuine error rate is roughly a third of its measured failures. Improvements to the strong model can't be measured reliably on BIRD alone. Decisions from M2 on lean on the curated TPC-DS set and on Qwen (whose failures are real: invented columns). For P3, noisy gold means a noisy RL reward, so training pairs need filtering.
- **Regression guard:** labels are committed; later analyses reuse the same categories so the distribution can be compared.

## 2026-12-30 — Gold results truncated at the row cap were still compared
- **Symptom:** case `bird-dev-406`'s gold query fans out through an unnecessary join to >100,000 rows, and the scorer compared the truncated result.
- **Detected by:** error analysis (`gold_rows: 100000` exactly).
- **Fix:** a truncated gold result now makes the case an error ("unscoreable") instead of a miss. It affects 2 of 1,534 BIRD dev questions (found when executing all gold SQL). Committed baselines were scored before the fix; the effect is at most 1 question per run.
- **Regression guard:** `test_truncated_gold_result_makes_case_unscoreable`.

## 2026-12-30 — Winner's curse: a "significant" gain that didn't replicate
- **Symptom:** schema linking improved Qwen on BIRD `tune` by +8.0 points (p = 0.03), but by −0.5 on `test` and +1.5 (p = 0.39) on the untouched `reserve` split.
- **Detected by:** running the chosen configuration on `test`, then a pre-registered comparison on `reserve` (934 questions).
- **Root cause:** six schema-rendering variants were compared on the same 200 `tune` questions and the best was picked. With that many comparisons, one reaching p < 0.05 by chance is likely, and the picked winner's score is inflated. The per-database breakdown also showed the `tune` gain and the `test` loss came from different databases, which is what noise looks like.
- **Fix / protocol from now on:**
  - limit the number of variants compared on `tune`;
  - confirm any adopted change with one pre-registered comparison on a split not used for selection;
  - report non-replications alongside the wins.
- **Regression guard:** `reserve` stays a confirmation split; `test` numbers are reported but never used to choose.

## 2026-12-30 — The M1 diagnosis of Qwen's errors was wrong
- **Symptom:** M1 described Qwen's "no such column" errors as invented or mangled names, based on a few examples like `FRPM_Count_Ages_5_17`.
- **Detected by:** classifying all 351 such errors on `reserve` against the real schema.
- **Root cause:** generalising from memorable examples. In fact 90% are real columns placed on the wrong table alias; ~5% are invented, ~3–6% mangled.
- **Fix:** README corrected. M4 targets the real pattern (feed back "column X exists in table Y").
- **Lesson:** count, don't anecdote; the classification took one query.

## 2026-12-30 — A commit with a failing type check
- **Symptom:** a commit went in although pyright reported an error.
- **Root cause:** `make check | tail` in a shell without `pipefail`: the pipeline's status was `tail`'s (0), not `make`'s.
- **Fix:** `set -o pipefail` in every command chain that gates a commit; the commit was amended before pushing.

## 2026-12-30 — CI smoke eval failed because the daily quota ran out
- **Symptom:** the last two CI runs failed with 26 of 30 smoke cases errored, all within the same second.
- **Detected by:** CI job logs and the run artifact; local call log: 365 eval requests to the same model since the quota reset, plus five CI smoke runs × 30.
- **Root cause:** local evals and CI share the free tier's 500 requests/day for the model. Once it was used up, the circuit breaker failed the remaining cases instantly, and the CI check counted them as pipeline errors. Two pushes 12 s apart also ran two smoke evals in parallel.
- **Fix:**
  - CI restores the response cache from the previous run, so unchanged prompts cost no quota.
  - Docs-only pushes don't trigger CI.
  - A newer push cancels the older run.
  - `scripts/ci_smoke_check.py` reports quota exhaustion as a warning and fails only on other errors.
- **Regression guard:** `tests/test_ci_smoke_check.py`.

## 2026-12-31 ? Pushed a commit that failed lint, despite pipefail
- **Symptom:** commit `e0407c5` was pushed with a ruff error (line too long) and a pyright error.
- **Detected by:** the output of the same command; CI would have caught it next.
- **Root cause:** `set -o pipefail; make check | tail` correctly made the pipeline fail, but the commit was on the *next line* of a script without `set -e`, so it ran anyway. pipefail fixes a pipeline's exit status; it doesn't stop the script.
- **Fix:** gate the commit on the check explicitly: `if make check > log; then git commit ...; else show log; fi`. Fix-forward commit `e4df474`; pushed history was not rewritten.
- **Regression guard:** every commit command in this project's scripts now uses the `if make check` gate.

## 2026-12-31 ? A config value of `null` silently became None
- **Symptom:** the M4 decision arm failed at startup with `unknown repair_checks [None]`.
- **Detected by:** the validation in `Text2SqlTask.__init__`, which rejects unknown check names. Without it, the run would have gone ahead *without* the all-NULL check, and the decision arm would have quietly been a different configuration from the pre-registered one.
- **Root cause:** `--set 'task_params.repair_checks=[error, empty, null]'` is parsed as YAML, where a bare `null` is `None`.
- **Fix:** the check is named `all_null`. Recorded as a deviation in the pre-registration.
- **Lesson:** validate enumerated config values at load time, and don't choose names that YAML treats as special (`null`, `yes`, `no`, `on`, `off`).
