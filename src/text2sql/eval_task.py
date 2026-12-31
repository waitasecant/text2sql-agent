"""evalcore task and scorer for execution accuracy (EX).

Config params (shared by task and scorer):
    engine: sqlite | duckdb
    db_path: path template, e.g. data/bird/dev/dev_databases/{db_id}/{db_id}.sqlite
    max_rows: row cap for both predicted and gold results (default 100000)
Task-only params:
    model, base_url, api_key_env (default LLM_API_KEY), use_evidence (default true),
    sample_rows (default 3), sampling (dict, default {temperature: 0, max_tokens: 512};
    thinking models need a larger max_tokens because thinking counts against it),
    pred_timeout_s (default 30), cache_path, cache_mode (use|refresh|off), prices_path,
    rpm (client-side request pacing, default none), max_attempts (default 8),
    request_timeout_s (default 180),
    schema_mode: full (M1: all CREATE TABLEs + rows) | described (semantic layer, all tables)
        | linked (semantic layer, only linked tables/columns + matched terms and values),
    semantic_path (overlay template, e.g. data/semantic/bird/{db_id}.yaml),
    link_top_k (default 20), link_column_mode (selected|all), link_values (default true),
    describe (default true: include semantic-layer descriptions as column comments),
    repair_checks (M4; list of error|empty|all_null; default [] = no model repair),
    repair_deterministic (default false: fix wrong-alias "no such column" without a model call),
    repair_hints (default true: add schema-grounded hints to "no such column" feedback),
    repair_max_rounds (default 2)
Scorer-only params:
    gold_timeout_s (default 300), gold_cache_path
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import pickle
import sqlite3
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from evalcore import Case, ResponseCache, Score, TaskResult, Usage
from openai import AsyncOpenAI

from text2sql.compare import bird_official_match, is_ordered, strict_match
from text2sql.engines import DuckDBEngine, ExecResult, SQLiteEngine, open_engine
from text2sql.generate import SqlGenerator, build_messages
from text2sql.linking import SchemaLinker
from text2sql.llm import AsyncLoggedClient, PriceTable
from text2sql.repair import (
    CHECKS,
    column_hint,
    diagnose,
    fix_column_qualifier,
    rank,
    repair_feedback,
)
from text2sql.retry import Pacer
from text2sql.schema import render_schema, render_semantic
from text2sql.semantic import SemanticLayer

DEFAULT_SAMPLING = {"temperature": 0, "max_tokens": 512}


@lru_cache(maxsize=64)
def get_engine(kind: str, path: str) -> SQLiteEngine | DuckDBEngine:
    return open_engine(kind, path)


def _db_path(params: dict[str, Any], case: Case) -> str:
    return str(Path(params["db_path"].format(db_id=case.input["db_id"])).resolve())


@dataclass
class Text2SqlOutput:
    sql: str
    pred: ExecResult


def _preview(rows: list[tuple[Any, ...]], n: int = 5) -> list[list[str]]:
    return [[str(v)[:80] for v in r] for r in rows[:n]]


def _add_usage(a: Usage, b: Usage) -> Usage:
    def add(x: float | None, y: float | None) -> Any:
        return None if x is None or y is None else x + y

    return Usage(
        input_tokens=add(a.input_tokens, b.input_tokens),
        output_tokens=add(a.output_tokens, b.output_tokens),
        cost_usd=add(a.cost_usd, b.cost_usd),
    )


class Text2SqlTask:
    def __init__(self, params: dict[str, Any], client: AsyncLoggedClient | None = None) -> None:
        self.params = params
        self.kind: str = params["engine"]
        self.use_evidence: bool = params.get("use_evidence", True)
        self.sample_rows: int = params.get("sample_rows", 3)
        self.timeout_s: float = params.get("pred_timeout_s", 30)
        self.max_rows: int = params.get("max_rows", 100_000)
        if client is None:
            api_key = os.environ.get(params.get("api_key_env", "LLM_API_KEY"), "EMPTY")
            client = AsyncLoggedClient(
                AsyncOpenAI(
                    base_url=params["base_url"],
                    api_key=api_key,
                    timeout=params.get("request_timeout_s", 180),
                    max_retries=0,  # text2sql.retry handles retries, pacing and quota errors
                ),
                PriceTable.load(params.get("prices_path", "config/prices.yaml")),
                tags={"project": "text2sql", "component": "eval"},
            )
        self.cache = ResponseCache(
            params.get("cache_path", ".cache/llm-responses.sqlite"),
            params.get("cache_mode", "use"),
        )
        self.generator = SqlGenerator(
            client,
            params["model"],
            self.cache,
            params.get("sampling", DEFAULT_SAMPLING),
            pacer=Pacer(params.get("rpm")),
            max_attempts=params.get("max_attempts", 8),
        )
        self._schemas: dict[str, str] = {}
        self.schema_mode: str = params.get("schema_mode", "full")
        if self.schema_mode not in ("full", "described", "linked"):
            raise ValueError(f"unknown schema_mode {self.schema_mode!r}")
        self.link_top_k: int = params.get("link_top_k", 20)
        self.link_column_mode = params.get("link_column_mode", "selected")
        self.link_values: bool = params.get("link_values", True)
        self.describe: bool = params.get("describe", True)
        self.repair_checks = tuple(params.get("repair_checks", ()))
        unknown = set(self.repair_checks) - set(CHECKS)
        if unknown:
            raise ValueError(f"unknown repair_checks {sorted(unknown)}")
        self.repair_deterministic: bool = params.get("repair_deterministic", False)
        self.repair_hints: bool = params.get("repair_hints", True)
        self.repair_max_rounds: int = params.get("repair_max_rounds", 2)
        self._layers: dict[str, SemanticLayer] = {}
        self._linkers: dict[str, SchemaLinker] = {}
        self._build_lock = threading.Lock()

    def _layer(self, path: str, db_id: str) -> SemanticLayer:
        with self._build_lock:
            if path not in self._layers:
                overlay = self.params.get("semantic_path")
                self._layers[path] = SemanticLayer.load(
                    get_engine(self.kind, path),
                    db_id,
                    overlay.format(db_id=db_id) if overlay else None,
                )
            return self._layers[path]

    def _linker(self, path: str, db_id: str) -> SchemaLinker:
        layer = self._layer(path, db_id)
        with self._build_lock:
            if path not in self._linkers:
                self._linkers[path] = SchemaLinker(
                    layer, get_engine(self.kind, path), use_values=self.link_values
                )
            return self._linkers[path]

    def _schema(self, path: str) -> str:
        if path not in self._schemas:
            self._schemas[path] = render_schema(
                get_engine(self.kind, path), sample_rows=self.sample_rows
            )
        return self._schemas[path]

    def _prompt_schema(self, path: str, case: Case) -> tuple[str, dict[str, Any]]:
        """Schema text for the prompt, plus linking details for the case record."""
        db_id = case.input["db_id"]
        if self.schema_mode == "full":
            return self._schema(path), {}
        engine = get_engine(self.kind, path)
        layer = self._layer(path, db_id)
        if self.schema_mode == "described":
            with self._build_lock:
                key = f"described:{path}"
                if key not in self._schemas:
                    self._schemas[key] = render_semantic(
                        layer, engine, sample_rows=self.sample_rows, describe=self.describe
                    )
            return self._schemas[key], {}
        link = self._linker(path, db_id).link(
            case.input["question"],
            case.input.get("evidence") or "",
            top_k=self.link_top_k,
            column_mode=self.link_column_mode,
        )
        text = render_semantic(
            layer,
            engine,
            tables=link.tables,
            foreign_keys=link.foreign_keys,
            terms=link.terms,
            values=link.values,
            sample_rows=self.sample_rows,
            describe=self.describe,
        )
        details = {
            "tables": {t: len(c) for t, c in link.tables.items()},
            "columns": link.n_columns,
            "terms": [g.term for g in link.terms],
            "values": [f"{v.table}.{v.column}={v.value}" for v in link.values],
        }
        return text, details

    async def __call__(self, case: Case) -> TaskResult:
        path = _db_path(self.params, case)
        engine = get_engine(self.kind, path)
        schema, link_details = await asyncio.to_thread(self._prompt_schema, path, case)
        evidence = case.input.get("evidence") if self.use_evidence else None
        messages = build_messages(
            question=case.input["question"],
            schema=schema,
            dialect=engine.dialect,
            evidence=evidence,
        )
        gen = await self.generator.generate(messages, tags={"case": case.id})
        pred = await asyncio.to_thread(
            engine.execute, gen.sql, timeout_s=self.timeout_s, max_rows=self.max_rows
        )
        sql, usage = gen.sql, gen.usage
        latency_ms = gen.llm_latency_ms + pred.elapsed_ms
        initial = {"sql": gen.sql, "ok": pred.ok, "rows": len(pred.rows)}
        trace: list[dict[str, Any]] = []
        if self.repair_checks or self.repair_deterministic:
            sql, pred, usage, latency_ms, trace = await self._repair(
                case, path, messages, gen.text, sql, pred, usage, latency_ms
            )
        record = {
            "sql": sql,
            "raw_text": gen.text[:4000],
            "llm_latency_ms": gen.llm_latency_ms,
            "finish_reason": gen.finish_reason,
            "reasoning_tokens": gen.reasoning_tokens,
            "llm_attempts": gen.attempts,
            "retry_wait_s": gen.retry_wait_s,
            "pred_ok": pred.ok,
            "pred_error_kind": pred.error_kind,
            "pred_error": pred.error,
            "pred_rows": len(pred.rows),
            "pred_truncated": pred.truncated,
            "pred_exec_ms": pred.elapsed_ms,
            "pred_preview": _preview(pred.rows),
            "validation": pred.validation,
            "schema_chars": len(schema),
            "link": link_details,
        }
        if trace:
            record["initial"] = initial
            record["repair"] = trace
        return TaskResult(
            output=Text2SqlOutput(sql, pred),
            record=record,
            usage=usage,
            cached=gen.cached,
            # Generation (last attempt only, no back-off waits) + execution, incl. repair rounds.
            latency_ms=latency_ms,
        )

    async def _repair(
        self,
        case: Case,
        path: str,
        messages: list[dict[str, str]],
        text: str,
        sql: str,
        pred: ExecResult,
        usage: Usage,
        latency_ms: float,
    ) -> tuple[str, ExecResult, Usage, float, list[dict[str, Any]]]:
        """Up to ``repair_max_rounds`` fixes while a check fires. Keeps the best result seen."""
        engine = get_engine(self.kind, path)
        layer = await asyncio.to_thread(self._layer, path, case.input["db_id"])
        active = set(self.repair_checks) | ({"error"} if self.repair_deterministic else set())
        conversation = list(messages)
        best_sql, best_pred = sql, pred
        trace: list[dict[str, Any]] = []
        for round_no in range(1, self.repair_max_rounds + 1):
            issue = diagnose(pred, tuple(active))  # type: ignore[arg-type]
            if issue is None:
                break
            step: dict[str, Any] = {"round": round_no, "issue": issue.kind}
            fixed = None
            if self.repair_deterministic and issue.kind == "error":
                fixed = fix_column_qualifier(sql, issue.message, layer, engine.dialect)
            if fixed is not None:
                step["method"] = "deterministic"
                sql, text = fixed, f"```sql\n{fixed}\n```"
            elif issue.kind in self.repair_checks:
                hint = None
                if self.repair_hints and issue.kind == "error":
                    hint = column_hint(sql, issue.message, layer, engine.dialect)
                conversation += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": repair_feedback(issue, hint)},
                ]
                gen = await self.generator.generate(
                    conversation, tags={"case": case.id, "repair_round": str(round_no)}
                )
                usage = _add_usage(usage, gen.usage)
                latency_ms += gen.llm_latency_ms
                step.update(method="model", hint=hint, cached=gen.cached)
                sql, text = gen.sql, gen.text
            else:
                break
            pred = await asyncio.to_thread(
                engine.execute, sql, timeout_s=self.timeout_s, max_rows=self.max_rows
            )
            latency_ms += pred.elapsed_ms
            step.update(sql=sql, ok=pred.ok, rows=len(pred.rows), error=(pred.error or "")[:300])
            trace.append(step)
            if rank(pred) >= rank(best_pred):
                best_sql, best_pred = sql, pred
        return best_sql, best_pred, usage, latency_ms, trace

    def close(self) -> None:
        self.cache.close()


class GoldCache:
    """Disk cache of gold results: some BIRD gold queries take minutes to run."""

    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(path), check_same_thread=False)
        self._con.execute("CREATE TABLE IF NOT EXISTS gold (key TEXT PRIMARY KEY, value BLOB)")
        self._lock = threading.Lock()

    @staticmethod
    def key(kind: str, path: str, sql: str, max_rows: int) -> str:
        return hashlib.sha256(f"{kind}\0{path}\0{max_rows}\0{sql}".encode()).hexdigest()

    def get(self, key: str) -> ExecResult | None:
        with self._lock:
            row = self._con.execute("SELECT value FROM gold WHERE key = ?", (key,)).fetchone()
        return pickle.loads(row[0]) if row else None

    def put(self, key: str, result: ExecResult) -> None:
        with self._lock:
            self._con.execute(
                "INSERT OR REPLACE INTO gold VALUES (?, ?)", (key, pickle.dumps(result))
            )
            self._con.commit()


class GoldError(Exception):
    pass


class ExecutionAccuracyScorer:
    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.kind: str = params["engine"]
        self.timeout_s: float = params.get("gold_timeout_s", 300)
        self.max_rows: int = params.get("max_rows", 100_000)
        self.gold_cache = GoldCache(params.get("gold_cache_path", ".cache/gold-results.sqlite"))

    def _gold(self, path: str, sql: str) -> ExecResult:
        key = GoldCache.key(self.kind, path, sql, self.max_rows)
        cached = self.gold_cache.get(key)
        if cached is not None:
            return cached
        result = get_engine(self.kind, path).execute(
            sql, timeout_s=self.timeout_s, max_rows=self.max_rows
        )
        if result.ok:
            self.gold_cache.put(key, result)
        return result

    async def __call__(self, case: Case, output: Text2SqlOutput) -> Score:
        path = _db_path(self.params, case)
        gold_sql = case.expected["sql"]
        gold = await asyncio.to_thread(self._gold, path, gold_sql)
        if not gold.ok:
            raise GoldError(f"gold SQL failed ({gold.error_kind}): {gold.error}")
        if gold.truncated:
            # A truncated gold result can't be compared fairly: the case is unscoreable.
            raise GoldError(f"gold result exceeds max_rows={self.max_rows}; case is unscoreable")
        pred = output.pred
        details: dict[str, Any] = {"gold_rows": len(gold.rows), "gold_truncated": gold.truncated}
        if not pred.ok:
            details["reason"] = f"pred_{pred.error_kind}"
            return Score({"ex_bird": 0.0, "ex_strict": 0.0, "executed": 0.0}, details)
        ordered = is_ordered(gold_sql, get_engine(self.kind, path).dialect)
        strict = strict_match(pred.rows, gold.rows, ordered=ordered)
        details |= {"reason": strict.reason, "ordered": ordered}
        return Score(
            {
                "ex_bird": float(bird_official_match(pred.rows, gold.rows)),
                "ex_strict": float(strict.match),
                "executed": 1.0,
            },
            details,
        )


def build_task(params: dict[str, Any]) -> Text2SqlTask:
    return Text2SqlTask(params)


def build_scorer(params: dict[str, Any]) -> ExecutionAccuracyScorer:
    return ExecutionAccuracyScorer(params)
