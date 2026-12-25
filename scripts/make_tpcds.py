"""Generate the TPC-DS database used for our own business question set.

Usage: uv run python scripts/make_tpcds.py [--sf 1]

Uses DuckDB's tpcds extension (dsdgen). The output file is gitignored; it is deterministic for a
given scale factor, so anyone can regenerate identical data.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "tpcds" / "tpcds.duckdb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sf", type=float, default=1.0, help="scale factor (1 = ~1 GB raw)")
    args = parser.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.unlink(missing_ok=True)
    start = time.perf_counter()
    with duckdb.connect(str(OUT)) as con:
        con.execute("INSTALL tpcds; LOAD tpcds")
        con.execute(f"CALL dsdgen(sf = {args.sf})")
        con.execute("CHECKPOINT")
        tables = con.execute(
            "SELECT table_name, estimated_size FROM duckdb_tables() ORDER BY estimated_size DESC"
        ).fetchall()
    size_mb = OUT.stat().st_size / 1e6
    print(
        f"wrote {OUT.relative_to(ROOT)} ({size_mb:.0f} MB, {len(tables)} tables) "
        f"in {time.perf_counter() - start:.0f}s"
    )
    for name, rows in tables[:8]:
        print(f"  {name:<24} ~{rows:,} rows")


if __name__ == "__main__":
    main()
