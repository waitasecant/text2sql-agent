"""Measure M4 self-correction offline, from an exported run, with zero model calls.

For each case of a ``tune`` export (``evalcore export``):
- which checks (error / empty / null) would fire, and how often a fired case was actually wrong
  (a check that fires on correct answers can only hurt);
- how many errors are "no such column", and how many of those the deterministic alias fix
  turns into an executable query, and into a *correct* one (re-scored against gold).

Usage:
    uv run python scripts/eval_repair_offline.py evals/baselines/<run>.cases.jsonl \
        [--config evals/configs/bird_dev.yaml]
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from evalcore import load_cases

from text2sql.engines import ExecResult
from text2sql.eval_task import ExecutionAccuracyScorer, Text2SqlOutput, get_engine
from text2sql.repair import CHECKS, diagnose, fix_column_qualifier, missing_column, query_tables
from text2sql.semantic import SemanticLayer


def _field(row: dict[str, Any], key: str) -> Any:
    value = row[key]
    if isinstance(value, str) and value[:1] in "{[":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return ast.literal_eval(value)
    return value


def _pred(record: dict[str, Any]) -> ExecResult:
    """Enough of the original result for the checks: ok/error and whether rows were all NULL."""
    if not record["pred_ok"]:
        return ExecResult(error=record["pred_error"] or "error")
    rows = [tuple(None if v == "None" else v for v in r) for r in record["pred_preview"]]
    if record["pred_rows"] > len(rows):
        rows += [("x",)] * (record["pred_rows"] - len(rows))
    return ExecResult(columns=["c"], rows=rows)


def _decline_reason(sql: str, error: str, layer: SemanticLayer, dialect: str) -> str:
    """Why the deterministic fix didn't apply: these cases need the model."""
    missing = missing_column(error)
    aliases = query_tables(sql, dialect)
    if missing is None or aliases is None:
        return "unparsed"
    owners = {
        t.name.lower()
        for t in layer.tables.values()
        if any(c.lower() == missing.column.lower() for c in t.columns)
    }
    if not owners:
        return "column_nowhere"
    in_query = {t for t in aliases.values() if t in owners}
    if not in_query:
        return "owner_not_joined"
    if len(in_query) > 1:
        return "ambiguous"
    if missing.qualifier is None:
        return "unqualified"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure M4 self-correction offline (tune only).")
    parser.add_argument("export", type=Path)
    parser.add_argument("--config", default="evals/configs/bird_dev.yaml")
    parser.add_argument("--rounds", type=int, default=2, help="like repair_max_rounds")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    rows = [json.loads(line) for line in args.export.read_text().splitlines() if line.strip()]
    if any(r["split"] != "tune" for r in rows):
        raise SystemExit("offline repair analysis is for tune exports only (protocol)")
    cases = {c.id: c for c in load_cases(cfg["dataset"], splits=["tune"])}
    params = {**cfg["scorer_params"], "max_rows": cfg["task_params"].get("max_rows", 100_000)}
    scorer = ExecutionAccuracyScorer(params)
    layers: dict[str, SemanticLayer] = {}

    fired: Counter[str] = Counter()
    fired_wrong: Counter[str] = Counter()
    det = Counter[str]()
    n = 0
    for row in rows:
        if row["error"] not in (None, "None"):
            continue  # unscoreable (e.g. truncated gold)
        n += 1
        record = _field(row, "record")
        correct = _field(row, "metrics")["ex_bird"] == 1.0
        issue = diagnose(_pred(record), CHECKS)
        if issue:
            fired[issue.kind] += 1
            fired_wrong[issue.kind] += not correct
        if issue is None or issue.kind != "error" or not missing_column(issue.message):
            continue
        det["no_such_column"] += 1
        case = cases[row["case_id"]]
        db_id = case.input["db_id"]
        path = str(Path(params["db_path"].format(db_id=db_id)).resolve())
        engine = get_engine(params["engine"], path)
        if path not in layers:
            layers[path] = SemanticLayer.from_engine(engine, db_id)
        fixed = fix_column_qualifier(record["sql"], issue.message, layers[path], engine.dialect)
        if fixed is None:
            reason = _decline_reason(record["sql"], issue.message, layers[path], engine.dialect)
            det[f"declined_{reason}"] += 1
            continue
        det["fix_applied"] += 1
        pred = engine.execute(fixed, timeout_s=30, max_rows=params["max_rows"])
        for _ in range(args.rounds - 1):
            if pred.ok or not missing_column(pred.error or ""):
                break
            again = fix_column_qualifier(fixed, pred.error or "", layers[path], engine.dialect)
            if again is None:
                break
            fixed = again
            pred = engine.execute(fixed, timeout_s=30, max_rows=params["max_rows"])
        if not pred.ok:
            det["still_error"] += 1
            if missing_column(pred.error or ""):
                det["still_error_no_such_column"] += 1
            continue
        det["executes"] += 1
        score = asyncio.run(scorer(case, Text2SqlOutput(fixed, pred)))
        det["now_correct"] += int(score.metrics["ex_bird"] == 1.0)

    print(f"{args.export.name}: {n} scoreable cases")
    print("check   fires  (% of cases)  wrong when fired")
    for kind in CHECKS:
        f = fired[kind]
        print(f"{kind:6} {f:6}  ({100 * f / n:5.1f}%)       {fired_wrong[kind]}/{f}")
    print(f"deterministic alias fix ({args.rounds} rounds):")
    for key in (
        "no_such_column",
        "fix_applied",
        "executes",
        "still_error",
        "still_error_no_such_column",
        "now_correct",
    ):
        print(f"  {key:28} {det[key]}")
    for key in sorted(k for k in det if k.startswith("declined_")):
        print(f"  {key:28} {det[key]}")
    print(f"  => EX gain from the fix alone: +{100 * det['now_correct'] / n:.1f} points")


if __name__ == "__main__":
    main()
