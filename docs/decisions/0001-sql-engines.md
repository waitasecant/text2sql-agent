# 0001 — SQL engines behind one interface

- **Status:** accepted
- **Date:** 2026-12-26

## Context
BIRD ships SQLite databases and its gold SQL is SQLite-dialect. The own business set uses TPC-DS, which DuckDB generates in seconds (`CALL dsdgen`). M8 deploys against a Databricks SQL warehouse. Generated SQL is untrusted, so every engine must be read-only, time-bounded and row-capped.

## Decision
- One `Engine` protocol (`execute`, `tables`, `sample_rows`) with `SQLiteEngine` and `DuckDBEngine` now; a Databricks engine in M8.
- Each engine validates SQL with sqlglot in its own dialect before executing: exactly one statement, and it must be a query.
- Defence in depth below validation:
  - SQLite: `mode=ro` URI + `PRAGMA query_only` + a progress-handler timeout.
  - DuckDB: `read_only`, `enable_external_access=false`, `lock_configuration=true` + an interrupt timer.
- If sqlglot can't parse valid dialect SQL, fall back to a leading-keyword check plus the read-only connection, rather than rejecting a query the database would accept.

## Consequences
- The same agent code runs on BIRD, TPC-DS and later Databricks; only the dialect name changes in the prompt.
- No translation between dialects (`sqlglot.transpile`) yet; each dataset is queried in its native dialect.
- All 1,534 BIRD gold queries pass validation, so the validator causes no false rejections on known-good SQL.
