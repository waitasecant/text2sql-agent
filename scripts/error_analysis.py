"""Manual error analysis of failed cases.

  uv run python scripts/error_analysis.py sample RUN [--n 50] [--seed 0]
      Writes evals/error_analysis/<run name>.yaml with failed cases (question, evidence, gold
      and predicted SQL, result previews) and an empty `labels` field for each.
  uv run python scripts/error_analysis.py summarize FILE
      Counts labels (a case can have several) and prints a table for the failure log.

Only sample from `tune` runs: labelling `test` failures and then fixing them leaks the test set.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from evalcore.cases import load_cases
from evalcore.results import ResultsDB

from text2sql.eval_task import ExecutionAccuracyScorer

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "evals" / "error_analysis"
CATEGORIES = {
    "schema_linking": "wrong or invented table/column",
    "value_mismatch": "literal doesn't match stored value (case, format, abbreviation)",
    "join": "missing, wrong or fan-out join",
    "aggregation": "wrong aggregate, GROUP BY, DISTINCT or HAVING",
    "filter_logic": "wrong WHERE condition, comparison or NULL handling",
    "evidence_misuse": "ignored or misapplied the evidence hint",
    "output_shape": "extra/missing/wrong columns or rows (e.g. LIMIT) though logic is right",
    "ordering": "wrong ORDER BY direction or tie handling",
    "dialect": "function or syntax the engine doesn't support",
    "gold_wrong": "the gold SQL itself is wrong or ambiguous; prediction is defensible",
    "other": "explain in notes",
}


class _Literal(str):
    """Multi-line string dumped as a YAML block. Trailing spaces would force a quoted style."""

    def __new__(cls, s: str) -> _Literal:
        return super().__new__(cls, "\n".join(line.rstrip() for line in s.splitlines()) + "\n")


yaml.add_representer(
    _Literal, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|")
)


def cmd_sample(args: argparse.Namespace) -> None:
    with ResultsDB(args.db) as db:
        run_id = db.resolve(args.run)
        run, rows = db.export(run_id)
    if run["config"].get("splits") != ["tune"]:
        raise SystemExit("refusing: sample error analysis only from runs on the `tune` split")
    failed = [r for r in rows if r["metrics"].get("ex_bird", 0.0) < 1.0 and not r["error"]]
    random.Random(args.seed).shuffle(failed)
    picked = sorted(failed[: args.n], key=lambda r: r["case_id"])

    cfg = run["config"]
    cases = {c.id: c for c in load_cases(cfg["dataset"])}
    scorer = ExecutionAccuracyScorer(cfg["scorer_params"])
    entries: list[dict[str, Any]] = []
    for r in picked:
        case = cases[r["case_id"]]
        db_path = str(Path(cfg["scorer_params"]["db_path"].format(db_id=case.input["db_id"])))
        gold = scorer._gold(str(Path(db_path).resolve()), case.expected["sql"])
        rec = r["record"]
        entries.append(
            {
                "case_id": case.id,
                "db_id": case.input["db_id"],
                "tags": list(case.tags),
                "question": case.input["question"],
                "evidence": case.input.get("evidence") or "",
                "gold_sql": _Literal(case.expected["sql"].strip()),
                "pred_sql": _Literal((rec.get("sql") or "").strip()),
                "comparator": (rec.get("score_details") or {}).get("reason"),
                "pred_error": rec.get("pred_error"),
                "gold_preview": [[str(v)[:60] for v in row] for row in gold.rows[:5]],
                "gold_rows": len(gold.rows),
                "pred_preview": rec.get("pred_preview"),
                "pred_rows": rec.get("pred_rows"),
                "labels": [],
                "notes": "",
            }
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{run['name']}.yaml"
    header = {
        "run_id": run_id,
        "run_name": run["name"],
        "model": cfg["task_params"].get("model"),
        "failed_in_run": len(failed),
        "sampled": len(entries),
        "seed": args.seed,
        "categories": CATEGORIES,
    }
    with out.open("w", encoding="utf-8") as f:
        yaml.dump(header, f, sort_keys=False, allow_unicode=True, width=100)
        f.write("\ncases:\n")
        yaml.dump(entries, f, sort_keys=False, allow_unicode=True, width=100)
    print(f"wrote {len(entries)} of {len(failed)} failed cases to {out.relative_to(ROOT)}")


def cmd_summarize(args: argparse.Namespace) -> None:
    data = yaml.safe_load(Path(args.file).read_text(encoding="utf-8"))
    cases = data["cases"]
    unlabelled = [c["case_id"] for c in cases if not c.get("labels")]
    unknown = {lab for c in cases for lab in c.get("labels") or [] if lab not in CATEGORIES}
    if unknown:
        raise SystemExit(f"unknown labels: {sorted(unknown)}")
    counts = Counter(lab for c in cases for lab in c.get("labels") or [])
    primary = Counter(c["labels"][0] for c in cases if c.get("labels"))
    n = len(cases) - len(unlabelled)
    print(
        f"{data['run_name']} ({data['model']}): {n} labelled of {data['sampled']} sampled; "
        f"{data['failed_in_run']} failures in the run"
    )
    print("| Category | Primary cause | Any mention |\n|---|---|---|")
    for cat, k in counts.most_common():
        print(f"| {cat} | {primary.get(cat, 0)} ({primary.get(cat, 0) / max(n, 1):.0%}) | {k} |")
    if unlabelled:
        print(f"\nunlabelled: {', '.join(unlabelled)}")
    print(json.dumps({"primary": dict(primary), "any": dict(counts)}))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--db", default="evals/results/evals.duckdb")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("run")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_sample)
    p = sub.add_parser("summarize")
    p.add_argument("file")
    p.set_defaults(func=cmd_summarize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
