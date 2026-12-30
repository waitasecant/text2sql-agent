"""Offline evaluation of schema linking: recall of the gold query's tables/columns vs schema size.

Usage: uv run python scripts/eval_linking.py {bird|tpcds} [--split tune] [--k 5 10 15 ...]

No LLM calls: this measures whether pruning keeps what the gold SQL needs ("coverage": every gold
table and column survived) and how much schema is left, so the cut-off can be chosen before
spending any model quota.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict
from pathlib import Path

from evalcore.cases import load_cases

from text2sql.engines import open_engine
from text2sql.linking import SchemaLinker
from text2sql.semantic import SemanticLayer
from text2sql.sqlrefs import sql_refs

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "bird": {
        "cases": ROOT / "data/evals/bird_dev.jsonl",
        "engine": "sqlite",
        "db": "data/bird/dev/dev_databases/{db_id}/{db_id}.sqlite",
        "semantic": "data/semantic/bird/{db_id}.yaml",
    },
    "tpcds": {
        "cases": ROOT / "evals/datasets/tpcds.jsonl",
        "engine": "duckdb",
        "db": "data/tpcds/tpcds.duckdb",
        "semantic": "semantic/tpcds.yaml",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10, 15, 20, 30, 40])
    parser.add_argument("--no-values", action="store_true")
    args = parser.parse_args()
    spec = DATASETS[args.dataset]
    cases = load_cases(spec["cases"], splits={args.split})
    linkers: dict[str, SchemaLinker] = {}
    layers: dict[str, SemanticLayer] = {}
    start = time.perf_counter()
    rows: dict[tuple[int, str], list[tuple[float, float, bool, int, int]]] = defaultdict(list)
    total_cols: list[int] = []
    for case in cases:
        db_id = case.input["db_id"]
        if db_id not in linkers:
            engine = open_engine(spec["engine"], ROOT / spec["db"].format(db_id=db_id))
            layers[db_id] = SemanticLayer.load(
                engine, db_id, ROOT / spec["semantic"].format(db_id=db_id)
            )
            linkers[db_id] = SchemaLinker(layers[db_id], engine, use_values=not args.no_values)
        layer, linker = layers[db_id], linkers[db_id]
        gold = sql_refs(case.expected["sql"], spec["engine"], layer)
        total_cols.append(len(layer.columns()))
        for k in args.k:
            for mode in ("selected", "all"):
                link = linker.link(
                    case.input["question"],
                    case.input.get("evidence", ""),
                    top_k=k,
                    column_mode=mode,
                )  # type: ignore[arg-type]
                linked_cols = link.column_refs()
                linked_tables = {t.lower() for t in link.tables}
                t_rec = len(gold.tables & linked_tables) / max(len(gold.tables), 1)
                c_rec = len(gold.columns & linked_cols) / max(len(gold.columns), 1)
                covered = gold.tables <= linked_tables and gold.columns <= linked_cols
                rows[(k, mode)].append((t_rec, c_rec, covered, link.n_columns, len(link.tables)))
    print(
        f"{args.dataset} {args.split}: {len(cases)} cases, full schema avg "
        f"{statistics.mean(total_cols):.0f} columns; {time.perf_counter() - start:.0f}s\n"
    )
    print(
        "| top-k | columns kept | table recall | column recall | fully covered"
        " | avg columns | avg tables |"
    )
    print("|---|---|---|---|---|---|---|")
    for (k, mode), r in sorted(rows.items()):
        print(
            f"| {k} | {mode} | {statistics.mean(x[0] for x in r):.1%} | "
            f"{statistics.mean(x[1] for x in r):.1%} | {statistics.mean(x[2] for x in r):.1%} | "
            f"{statistics.mean(x[3] for x in r):.1f} | {statistics.mean(x[4] for x in r):.1f} |"
        )


if __name__ == "__main__":
    main()
