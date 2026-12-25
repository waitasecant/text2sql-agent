"""Validate the TPC-DS question set and build evals/datasets/tpcds.jsonl.

Usage: uv run python scripts/make_tpcds_cases.py

Every gold query must execute in the sandboxed engine, return at least one row, not be
truncated, and (for LIMIT queries) not cut through a tie, since a tie makes several answers
equally correct and EX would mark some of them wrong.
"""

from __future__ import annotations

import sys
from pathlib import Path

import sqlglot
import yaml
from evalcore.cases import Case, write_cases
from sqlglot import exp

from text2sql.engines import DuckDBEngine

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evals" / "datasets" / "tpcds_questions.yaml"
OUT = ROOT / "evals" / "datasets" / "tpcds.jsonl"
DB = ROOT / "data" / "tpcds" / "tpcds.duckdb"


def limit_cuts_tie(engine: DuckDBEngine, sql: str) -> bool:
    """Re-run without LIMIT, with the sort keys appended, and check that the last kept row's
    keys differ from the first dropped row's."""
    tree = sqlglot.parse_one(sql, read="duckdb")
    limit = tree.args.get("limit")
    order = tree.args.get("order")
    if not isinstance(limit, exp.Limit) or order is None or not isinstance(tree, exp.Select):
        return False
    n = int(limit.expression.name)
    order_cols = [o.this.copy() for o in order.expressions]
    probe = tree.copy()
    probe.set("limit", None)
    probe.set("expressions", [*probe.expressions, *order_cols])
    result = engine.execute(probe.sql(dialect="duckdb"), timeout_s=120, max_rows=n + 1)
    if not result.ok:
        raise RuntimeError(f"tie probe failed: {result.error}")
    if len(result.rows) <= n:
        return False
    k = len(order_cols)
    return result.rows[n - 1][-k:] == result.rows[n][-k:]


def main() -> int:
    questions = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    engine = DuckDBEngine(DB)
    cases, problems = [], []
    for q in questions:
        r = engine.execute(q["sql"], timeout_s=120, max_rows=10_000)
        status = "ok"
        if not r.ok:
            status = f"ERROR {r.error}"
        elif not r.rows:
            status = "EMPTY"
        elif r.truncated:
            status = "TRUNCATED"
        elif limit_cuts_tie(engine, q["sql"]):
            status = "LIMIT CUTS A TIE"
        if status != "ok":
            problems.append(f"{q['id']}: {status}")
        print(
            f"{q['id']} {status:<6} rows={len(r.rows):<4} {r.elapsed_ms:>7.0f} ms  "
            f"first={r.rows[0] if r.rows else None}"
        )
        cases.append(
            Case(
                id=f"tpcds-{q['id']}",
                input={
                    "question": " ".join(q["question"].split()),
                    "evidence": "",
                    "db_id": "tpcds",
                },
                expected={"sql": q["sql"].strip()},
                tags=(
                    f"difficulty:{q['difficulty']}",
                    *(f"topic:{t}" if ":" not in t else t for t in q["tags"]),
                ),
                split=q["split"],
            )
        )
    engine.close()
    if problems:
        print("\n".join(["", "problems:", *problems]))
        return 1
    write_cases(OUT, cases)
    print(f"\nwrote {len(cases)} cases to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
