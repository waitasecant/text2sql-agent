"""Async eval runner: run a task over cases with bounded concurrency, then score each output."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from evalcore.cases import Case


@dataclass
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


@dataclass
class TaskResult:
    """What a task returns. ``output`` goes to the scorer; ``record`` (JSON-serialisable) is stored.

    ``cached`` marks results served from a response cache: their latency is not a real
    measurement, so summaries exclude them from latency percentiles. ``latency_ms`` lets a task
    report its own latency (e.g. excluding rate-limit back-off); otherwise wall time is used.
    """

    output: Any
    record: dict[str, Any] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
    cached: bool = False
    latency_ms: float | None = None


@dataclass
class CaseResult:
    case: Case
    record: dict[str, Any]
    metrics: dict[str, float]
    error: str | None
    latency_ms: float
    usage: Usage
    cached: bool
    ts: datetime


class Task(Protocol):
    def __call__(self, case: Case) -> Awaitable[TaskResult]: ...


@dataclass
class Score:
    """Scorer output: numeric metrics plus optional JSON details stored with the case record."""

    metrics: Mapping[str, float]
    details: dict[str, Any] = field(default_factory=dict)


ScorerOutput = Mapping[str, float] | Score
Scorer = Callable[[Case, Any], ScorerOutput | Awaitable[ScorerOutput]]


def _check_json(record: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(record, default=str))


async def run_eval(
    cases: Sequence[Case],
    task: Task,
    scorer: Scorer,
    *,
    metric_names: Sequence[str],
    concurrency: int = 8,
    on_result: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    """Run ``task`` then ``scorer`` on every case. Never raises for a single case.

    A case whose task or scorer raises gets ``error`` set and every metric in ``metric_names``
    set to 0.0, so failures count against the score instead of silently shrinking ``n``.
    Results are returned in input order; ``on_result`` is called as each one completes.
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def one(case: Case) -> CaseResult:
        async with semaphore:
            start = time.perf_counter()
            record: dict[str, Any] = {}
            usage = Usage()
            cached = False
            error: str | None = None
            metrics: dict[str, float] = {}
            try:
                result = await task(case)
                latency_ms = (
                    result.latency_ms
                    if result.latency_ms is not None
                    else (time.perf_counter() - start) * 1000
                )
                record, usage, cached = _check_json(result.record), result.usage, result.cached
                scored = scorer(case, result.output)
                if inspect.isawaitable(scored):
                    scored = await scored
                if isinstance(scored, Score):
                    record["score_details"] = _check_json(scored.details)
                    scored = scored.metrics
                metrics = {k: float(v) for k, v in scored.items()}
                missing = set(metric_names) - metrics.keys()
                if missing:
                    raise KeyError(f"scorer did not return metrics {sorted(missing)}")
            except Exception as e:
                latency_ms = (time.perf_counter() - start) * 1000
                tb = traceback.format_exception_only(type(e), e)[-1].strip()
                error = tb[:2000]
                metrics = dict.fromkeys(metric_names, 0.0)
            case_result = CaseResult(
                case=case,
                record=record,
                metrics=metrics,
                error=error,
                latency_ms=round(latency_ms, 2),
                usage=usage,
                cached=cached,
                ts=datetime.now(UTC),
            )
            if on_result is not None:
                on_result(case_result)
            return case_result

    return list(await asyncio.gather(*(one(c) for c in cases)))
