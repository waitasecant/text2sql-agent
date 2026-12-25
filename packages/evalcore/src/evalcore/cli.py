"""evalcore CLI.

  evalcore run CONFIG [--limit N] [--name NAME] [--set key=value ...] [--resume RUN]
  evalcore runs
  evalcore summary RUN [--by TAG_PREFIX]
  evalcore compare RUN_A RUN_B [--metric NAME]
  evalcore export RUN --out DIR

RUN can be a run id, a unique id prefix, a run name (latest wins) or 'latest'.
The results database defaults to $EVALCORE_DB or evals/results/evals.duckdb.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from evalcore.cases import load_cases
from evalcore.config import RunConfig, git_state, import_string
from evalcore.results import (
    ResultsDB,
    format_comparison,
    format_estimate,
    format_summary,
)
from evalcore.runner import CaseResult, run_eval

DEFAULT_DB = "evals/results/evals.duckdb"


def _parse_set(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        out[key] = yaml.safe_load(raw)
    return out


def cmd_run(args: argparse.Namespace) -> int:
    overrides = _parse_set(args.set or [])
    if args.limit is not None:
        overrides["limit"] = args.limit
    if args.name:
        overrides["name"] = args.name
    cfg = RunConfig.load(args.config, overrides)
    cases = load_cases(cfg.dataset, splits=cfg.splits, limit=cfg.limit)
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 1
    task = import_string(cfg.task)(cfg.task_params)
    scorer = import_string(cfg.scorer)(cfg.scorer_params)
    sha, dirty = git_state()
    if dirty:
        print("warning: uncommitted changes; this run is not reproducible from git_sha")

    with ResultsDB(args.db) as db:
        if args.resume:
            run_id = db.resolve(args.resume)
            if db.run_config_hash(run_id) != cfg.config_hash():
                print(
                    f"config hash differs from run {run_id}; refusing to mix results",
                    file=sys.stderr,
                )
                return 1
            completed = db.completed_case_ids(run_id)
            cases = [c for c in cases if c.id not in completed]
            db.delete_cases(run_id, [c.id for c in cases])
            print(f"resuming run {run_id}: {len(completed)} done, {len(cases)} to (re)run")
        else:
            run_id = db.start_run(
                name=cfg.name,
                config=cfg.as_dict(),
                config_hash=cfg.config_hash(),
                git_sha=sha,
                git_dirty=dirty,
                n_cases=len(cases),
            )
            print(f"run {run_id}: {cfg.name}, {len(cases)} cases, concurrency {cfg.concurrency}")
        done = 0
        errors = 0
        start = time.perf_counter()
        report_every = max(1, len(cases) // 10)

        def on_result(r: CaseResult) -> None:
            nonlocal done, errors
            db.add_result(run_id, r)
            done += 1
            errors += r.error is not None
            if done % report_every == 0 or done == len(cases):
                elapsed = time.perf_counter() - start
                print(f"  {done}/{len(cases)}  errors={errors}  {elapsed:.0f}s", flush=True)

        asyncio.run(
            run_eval(
                cases,
                task,
                scorer,
                metric_names=cfg.metrics,
                concurrency=cfg.concurrency,
                on_result=on_result,
            )
        )
        close = getattr(task, "close", None)
        if callable(close):
            close()
        db.finish_run(run_id)
        print(format_summary(db.summary(run_id), cfg.metrics))
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    with ResultsDB(args.db) as db:
        for run_id, name, n, sha, dirty, started in db.list_runs(args.limit):
            sha_s = (sha or "-")[:8] + ("*" if dirty else "")
            print(f"{run_id}  {started:%Y-%m-%d %H:%M}  n={n:<5} {sha_s:<10} {name}")
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    with ResultsDB(args.db) as db:
        run_id = db.resolve(args.run)
        print(format_summary(db.summary(run_id)))
        if args.by:
            names = db.metric_names(run_id)
            print(f"\nby {args.by}*")
            for tag in db.tag_values(run_id, args.by):
                s = db.summary(run_id, tag=tag)
                cells = "  ".join(f"{m}={format_estimate(s.metrics[m])}" for m in names)
                print(f"  {tag:<40} n={s.n:<4} {cells}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    with ResultsDB(args.db) as db:
        a, b = db.resolve(args.run_a), db.resolve(args.run_b)
        metrics = [args.metric] if args.metric else db.metric_names(a)
        print(f"A = {a}\nB = {b}")
        for m in metrics:
            print(format_comparison(db.compare(a, b, m)))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    with ResultsDB(args.db) as db:
        run_id = db.resolve(args.run)
        run, rows = db.export(run_id)
        summary = db.summary(run_id)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.as_name or run["name"]
    meta = {
        "run": run,
        "summary": {
            "n": summary.n,
            "errors": summary.errors,
            "metrics": {
                k: {"mean": v.mean, "ci95": [v.lo, v.hi]} for k, v in summary.metrics.items()
            },
            "latency_p50_ms": summary.latency_p50_ms,
            "latency_p95_ms": summary.latency_p95_ms,
            "input_tokens": summary.input_tokens,
            "output_tokens": summary.output_tokens,
            "cost_usd": summary.cost_usd,
            "cost_per_1k_usd": summary.cost_per_1k_usd,
        },
    }
    (out / f"{name}.summary.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    with (out / f"{name}.cases.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
    print(f"wrote {out / name}.summary.json and .cases.jsonl ({len(rows)} cases)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalcore", description="evalcore CLI")
    parser.add_argument("--db", default=os.environ.get("EVALCORE_DB", DEFAULT_DB))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run an eval config")
    p.add_argument("config")
    p.add_argument("--limit", type=int)
    p.add_argument("--name")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override config keys")
    p.add_argument(
        "--resume", metavar="RUN", help="re-run only the failed or missing cases of an earlier run"
    )
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("runs", help="list recent runs")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("summary", help="summarise a run")
    p.add_argument("run")
    p.add_argument("--by", metavar="TAG_PREFIX", help="break down by tags, e.g. 'difficulty:'")
    p.set_defaults(func=cmd_summary)

    p = sub.add_parser("compare", help="paired comparison of two runs")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--metric")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("export", help="write a run's summary and per-case results to files")
    p.add_argument("run")
    p.add_argument("--out", default="evals/baselines")
    p.add_argument("--as-name", help="file name stem (default: run name)")
    p.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
