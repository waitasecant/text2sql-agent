"""DuckDB results store.

Tables: ``runs`` (one row per run), ``results`` (per run and case), ``metrics`` (per run,
case and metric).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from evalcore.runner import CaseResult
from evalcore.stats import Estimate, McNemar, bootstrap_ci, mcnemar_exact, paired_bootstrap_diff

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY,
    name VARCHAR,
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    git_sha VARCHAR,
    git_dirty BOOLEAN,
    config_hash VARCHAR,
    config VARCHAR,
    n_cases INTEGER
);
CREATE TABLE IF NOT EXISTS results (
    run_id VARCHAR,
    case_id VARCHAR,
    split VARCHAR,
    tags VARCHAR[],
    record VARCHAR,
    error VARCHAR,
    latency_ms DOUBLE,
    input_tokens BIGINT,
    output_tokens BIGINT,
    cost_usd DOUBLE,
    cached BOOLEAN,
    ts TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS metrics (
    run_id VARCHAR,
    case_id VARCHAR,
    name VARCHAR,
    value DOUBLE
);
"""


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    name: str
    n: int
    errors: int
    metrics: dict[str, Estimate]
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    measured_latency_n: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    cost_per_1k_usd: float | None


@dataclass(frozen=True)
class Comparison:
    metric: str
    n_paired: int
    a: Estimate
    b: Estimate
    diff: Estimate
    mcnemar: McNemar | None


class ResultsDB:
    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        self.con.execute(_SCHEMA)

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> ResultsDB:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start_run(
        self,
        *,
        name: str,
        config: Mapping[str, Any],
        config_hash: str,
        git_sha: str | None,
        git_dirty: bool | None,
        n_cases: int,
    ) -> str:
        run_id = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.con.execute(
            "INSERT INTO runs VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?)",
            [
                run_id,
                name,
                datetime.now(UTC),
                git_sha,
                git_dirty,
                config_hash,
                json.dumps(config, sort_keys=True, default=str),
                n_cases,
            ],
        )
        return run_id

    def add_result(self, run_id: str, r: CaseResult) -> None:
        self.con.execute(
            "INSERT INTO results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                run_id,
                r.case.id,
                r.case.split,
                list(r.case.tags),
                json.dumps(r.record, default=str),
                r.error,
                r.latency_ms,
                r.usage.input_tokens,
                r.usage.output_tokens,
                r.usage.cost_usd,
                r.cached,
                r.ts,
            ],
        )
        if r.metrics:
            self.con.executemany(
                "INSERT INTO metrics VALUES (?, ?, ?, ?)",
                [[run_id, r.case.id, k, v] for k, v in r.metrics.items()],
            )

    def finish_run(self, run_id: str) -> None:
        self.con.execute(
            "UPDATE runs SET finished_at = ? WHERE run_id = ?", [datetime.now(UTC), run_id]
        )

    def run_config_hash(self, run_id: str) -> str:
        row = self.con.execute("SELECT config_hash FROM runs WHERE run_id = ?", [run_id]).fetchone()
        if row is None:
            raise KeyError(run_id)
        return str(row[0])

    def completed_case_ids(self, run_id: str) -> set[str]:
        rows = self.con.execute(
            "SELECT case_id FROM results WHERE run_id = ? AND error IS NULL", [run_id]
        ).fetchall()
        return {r[0] for r in rows}

    def delete_cases(self, run_id: str, case_ids: Sequence[str]) -> None:
        for table in ("results", "metrics"):
            self.con.execute(
                f"DELETE FROM {table} WHERE run_id = ? AND list_contains(?, case_id)",
                [run_id, list(case_ids)],
            )

    def resolve(self, ref: str) -> str:
        """Accept a run id, a unique id prefix, a run name (latest wins), or 'latest'."""
        if ref == "latest":
            row = self.con.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        else:
            row = self.con.execute(
                "SELECT run_id FROM runs WHERE run_id = ? OR name = ? "
                "ORDER BY started_at DESC LIMIT 1",
                [ref, ref],
            ).fetchone()
            if row is None:
                rows = self.con.execute(
                    "SELECT run_id FROM runs WHERE starts_with(run_id, ?)", [ref]
                ).fetchall()
                row = rows[0] if len(rows) == 1 else None
        if row is None:
            raise KeyError(f"no unique run matches {ref!r}")
        return str(row[0])

    def list_runs(self, limit: int = 20) -> list[tuple[Any, ...]]:
        return self.con.execute(
            "SELECT run_id, name, n_cases, git_sha, git_dirty, started_at FROM runs "
            "ORDER BY started_at DESC LIMIT ?",
            [limit],
        ).fetchall()

    def metric_names(self, run_id: str) -> list[str]:
        rows = self.con.execute(
            "SELECT DISTINCT name FROM metrics WHERE run_id = ? ORDER BY name", [run_id]
        ).fetchall()
        return [r[0] for r in rows]

    def _metric_values(self, run_id: str, metric: str, tag: str | None = None) -> dict[str, float]:
        sql = (
            "SELECT m.case_id, m.value FROM metrics m JOIN results r USING (run_id, case_id) "
            "WHERE m.run_id = ? AND m.name = ?"
        )
        params: list[Any] = [run_id, metric]
        if tag is not None:
            sql += " AND list_contains(r.tags, ?)"
            params.append(tag)
        return dict(self.con.execute(sql, params).fetchall())

    def summary(self, run_id: str, *, tag: str | None = None) -> RunSummary:
        tag_filter = " AND list_contains(tags, ?)" if tag else ""
        params: list[Any] = [run_id, tag] if tag else [run_id]
        n, errors, in_tok, out_tok, cost, cost_n = self.con.execute(
            "SELECT count(*), count(error), coalesce(sum(input_tokens), 0),"
            " coalesce(sum(output_tokens), 0), sum(cost_usd),"
            " count(*) FILTER (WHERE error IS NULL AND cost_usd IS NULL)"
            f" FROM results WHERE run_id = ?{tag_filter}",
            params,
        ).fetchone() or (0, 0, 0, 0, None, 0)
        p50, p95, measured = self.con.execute(
            "SELECT quantile_cont(latency_ms, 0.5), quantile_cont(latency_ms, 0.95), count(*)"
            f" FROM results WHERE run_id = ? AND NOT cached AND error IS NULL{tag_filter}",
            params,
        ).fetchone() or (None, None, 0)
        (name,) = self.con.execute(
            "SELECT name FROM runs WHERE run_id = ?", [run_id]
        ).fetchone() or ("",)
        metrics = {
            m: bootstrap_ci(list(self._metric_values(run_id, m, tag).values()))
            for m in self.metric_names(run_id)
        }
        cost_total = float(cost) if cost_n == 0 and cost is not None and n > 0 else None
        return RunSummary(
            run_id=run_id,
            name=name,
            n=n,
            errors=errors,
            metrics=metrics,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            measured_latency_n=measured,
            input_tokens=int(in_tok),
            output_tokens=int(out_tok),
            cost_usd=cost_total,
            cost_per_1k_usd=cost_total / n * 1000 if cost_total is not None else None,
        )

    def tag_values(self, run_id: str, prefix: str) -> list[str]:
        rows = self.con.execute(
            "SELECT DISTINCT t FROM (SELECT unnest(tags) AS t FROM results WHERE run_id = ?)"
            " WHERE starts_with(t, ?) ORDER BY t",
            [run_id, prefix],
        ).fetchall()
        return [r[0] for r in rows]

    def compare(self, run_a: str, run_b: str, metric: str) -> Comparison:
        va = self._metric_values(run_a, metric)
        vb = self._metric_values(run_b, metric)
        ids = sorted(va.keys() & vb.keys())
        a = [va[i] for i in ids]
        b = [vb[i] for i in ids]
        binary = all(v in (0.0, 1.0) for v in a + b)
        return Comparison(
            metric=metric,
            n_paired=len(ids),
            a=bootstrap_ci(a),
            b=bootstrap_ci(b),
            diff=paired_bootstrap_diff(a, b),
            mcnemar=mcnemar_exact([x == 1.0 for x in a], [x == 1.0 for x in b]) if binary else None,
        )

    def export(self, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Run metadata and per-case rows, for committing a baseline to the repo."""
        cur = self.con.execute("SELECT * FROM runs WHERE run_id = ?", [run_id])
        cols = [d[0] for d in cur.description or []]
        run = dict(zip(cols, cur.fetchone() or (), strict=True))
        run["config"] = json.loads(run["config"])
        cur = self.con.execute(
            "SELECT r.case_id, r.split, r.tags, r.record, r.error, r.latency_ms,"
            " r.input_tokens, r.output_tokens, r.cost_usd, r.cached,"
            " (SELECT map_from_entries(list(struct_pack(k := m.name, v := m.value)))"
            "    FROM metrics m WHERE m.run_id = r.run_id AND m.case_id = r.case_id) AS metrics"
            " FROM results r WHERE r.run_id = ? ORDER BY r.case_id",
            [run_id],
        )
        cols = [d[0] for d in cur.description or []]
        rows = []
        for values in cur.fetchall():
            row = dict(zip(cols, values, strict=True))
            row["record"] = json.loads(row["record"])
            row["metrics"] = dict(row["metrics"] or {})
            rows.append(row)
        return run, rows


def format_estimate(e: Estimate, pct: bool = True) -> str:
    if e.n == 0:
        return "n/a"
    k = 100 if pct else 1
    return f"{e.mean * k:.1f} [{e.lo * k:.1f}, {e.hi * k:.1f}]"


def format_summary(s: RunSummary, metric_order: Sequence[str] | None = None) -> str:
    names = list(metric_order or s.metrics.keys())
    lines = [f"run {s.run_id}  {s.name}", f"  n={s.n}  errors={s.errors}"]
    for m in names:
        if m in s.metrics:
            lines.append(f"  {m:<14} {format_estimate(s.metrics[m])}  (% with 95% bootstrap CI)")
    if s.latency_p50_ms is not None:
        lines.append(
            f"  latency p50={s.latency_p50_ms:.0f} ms  p95={s.latency_p95_ms:.0f} ms"
            f"  (uncached n={s.measured_latency_n})"
        )
    lines.append(f"  tokens in={s.input_tokens:,} out={s.output_tokens:,}")
    if s.cost_usd is not None and s.cost_per_1k_usd is not None:
        lines.append(f"  cost ${s.cost_usd:.4f}  (${s.cost_per_1k_usd:.3f} per 1k cases)")
    else:
        lines.append("  cost unknown for some cases (model missing from price table)")
    return "\n".join(lines)


def format_comparison(c: Comparison) -> str:
    lines = [
        f"{c.metric}: paired on n={c.n_paired} cases",
        f"  A {format_estimate(c.a)}",
        f"  B {format_estimate(c.b)}",
        f"  B - A {format_estimate(c.diff)} points (paired bootstrap 95% CI)",
    ]
    if c.mcnemar is not None:
        m = c.mcnemar
        lines.append(
            f"  McNemar exact: only A passed={m.only_a}, only B passed={m.only_b},"
            f" p={m.p_value:.4f}"
        )
    return "\n".join(lines)
