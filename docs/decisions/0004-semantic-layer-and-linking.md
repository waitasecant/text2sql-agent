# 0004 — Semantic layer and schema linking design

- **Status:** accepted
- **Date:** 2026-12-30

## Context
M1 showed two failure modes:
- the small model invents or misplaces columns (38% of Qwen's BIRD answers fail with "no such column");
- every model guesses business definitions on TPC-DS (e.g. which column is "revenue").

Prompts are also large: the full TPC-DS schema is ~10.8k tokens per question. We need (a) meaning attached to the schema and (b) a way to show only the relevant part.

## Decisions
1. **Semantic layer = live schema + YAML overlay.** Structure (tables, columns, types, declared foreign keys) is read from the database, so it can't drift from reality. Meaning (descriptions, value formats, join rules, glossary) is an overlay that is validated on load: an unknown table, column or glossary reference raises an error.
   - **BIRD:** overlays are generated from the column-description CSVs BIRD ships (`scripts/build_bird_semantic.py`; 636 of 798 columns described). They're gitignored because they're derived from CC BY-SA data.
   - **TPC-DS:** the overlay is written by hand (`semantic/tpcds.yaml`) from the business glossary and committed. Foreign keys come from naming rules (`_date_sk → date_dim.d_date_sk`), because TPC-DS declares none.
2. **Hybrid retrieval with reciprocal-rank fusion.** BM25 over split identifiers (`ss_net_paid` → ss net paid; `CDSCode` → cds code) catches exact names; embeddings catch meaning ("revenue" ≈ "net amount paid"). RRF combines the two rankings without tuning score scales.
3. **Local embeddings** (`BAAI/bge-small-en-v1.5` via fastembed/ONNX on CPU): no API quota, no torch dependency, ~2 s to embed a whole database. Larger embedding models are a possible later ablation.
4. **Value matching with precision rules.** Stored text values of low-cardinality columns are indexed. Single words only count when capitalised and not sentence-initial; multi-word phrases and quoted literals always count; fuzzy matches need ≥ 6 characters and ≥ 90% similarity. Without these rules, common words matched customer names ("Many", "Sales") and dragged in unrelated tables.
5. **Glossary trigger patterns.** A term can declare regexes that always activate it (a 4-digit year → "sale date"), because numbers carry no meaning for embeddings.
6. **Join closure.** The chosen tables are connected through the FK graph (shortest paths, plus every direct FK between chosen tables). A selected FK column also pulls in its target table's key and best-matching columns.
7. **Measure linking offline first** (`scripts/eval_linking.py`): coverage of the gold query's tables and columns vs schema size, with no LLM calls. This picks cut-offs before spending model quota.

## Consequences
- **Two pruning styles,** chosen per dataset by EX on `tune`: whole tables (`link_column_mode: all`) or selected columns only.
- **The TPC-DS linker rules were developed on 10 tune questions.** On 30 new, unseen questions, coverage at top-20 dropped from 100% to 93% (tune) and 87% (test). That's the honest estimate, and the gap is reported.
- **Prompts for `linked` mode differ per question,** so they get less benefit from prefix caching than `full` mode, where every question on a database shares the schema prefix. This is a trade-off to quantify in P5.

## Results (2026-12-30)
- **TPC-DS (large schema):** linking adopted.
  - Flash-Lite `tune` 72% → 100% (p = 0.016); `test` 74.3% → 88.6%.
  - Prompts ~3.4× smaller.
- **BIRD (small schemas):** no effect for Qwen in the pre-registered `reserve` comparison (+1.5, p = 0.39). The Flash-Lite `tune` comparison decides BIRD's default.
- **`described` mode** (all tables + descriptions) helps Flash-Lite on TPC-DS (72% → 96% on `tune`) but costs ~40% more tokens than `full`. `linked` gets the same or better accuracy with ~5× fewer tokens than `described` (91k vs 455k input tokens for 25 questions).
