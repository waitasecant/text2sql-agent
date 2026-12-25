"""Retries and client-side pacing for LLM calls.

Why not the SDK's built-in retries: they can't read Gemini's 429 body (a JSON list), so they
miss the server's suggested delay; they can't tell "slow down" (per-minute) from "come back
tomorrow" (per-day); and their back-off time ends up inside our latency measurements.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import openai

RETRYABLE = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


class QuotaExhausted(Exception):
    """A daily quota is used up: retrying today won't help."""


@dataclass
class RetryInfo:
    delay_s: float | None
    daily: bool


def _error_details(body: Any) -> list[dict[str, Any]]:
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and isinstance(err.get("details"), list):
            return [d for d in err["details"] if isinstance(d, dict)]
    return []


def parse_retry_info(error: openai.APIStatusError) -> RetryInfo:
    """Server-suggested delay (Retry-After header or Google RetryInfo) and daily-quota flag."""
    delay: float | None = None
    header = error.response.headers.get("retry-after")
    if header:
        try:
            delay = float(header)
        except ValueError:
            delay = None
    try:
        body = json.loads(error.response.text)
    except (ValueError, UnicodeDecodeError):
        body = None
    daily = False
    for d in _error_details(body):
        if delay is None and isinstance(d.get("retryDelay"), str):
            m = re.fullmatch(r"([\d.]+)s", d["retryDelay"])
            delay = float(m.group(1)) if m else None
        for v in d.get("violations") or []:
            if "perday" in str(v.get("quotaId", "")).lower():
                daily = True
    return RetryInfo(delay, daily)


class Pacer:
    """Spaces request *starts* at least ``60 / rpm`` seconds apart across all tasks."""

    def __init__(self, rpm: float | None) -> None:
        self.interval = 60.0 / rpm if rpm else 0.0
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            await asyncio.sleep(start - now)


@dataclass
class Attempted[T]:
    value: T
    attempts: int
    waited_s: float
    latency_ms: float


async def call_with_retries[T](
    fn: Callable[[], Awaitable[T]],
    *,
    pacer: Pacer | None = None,
    max_attempts: int = 8,
    base_delay_s: float = 2.0,
    max_delay_s: float = 120.0,
) -> Attempted[T]:
    waited = 0.0
    for attempt in range(1, max_attempts + 1):
        if pacer is not None:
            await pacer.wait()
        start = time.perf_counter()
        try:
            value = await fn()
            return Attempted(value, attempt, round(waited, 2), (time.perf_counter() - start) * 1000)
        except RETRYABLE as e:
            info = (
                parse_retry_info(e)
                if isinstance(e, openai.APIStatusError)
                else RetryInfo(None, False)
            )
            if info.daily:
                raise QuotaExhausted(f"daily quota exhausted: {e}") from e
            if attempt == max_attempts:
                raise
            if info.delay_s is not None and info.delay_s > max_delay_s:
                raise QuotaExhausted(
                    f"server asks to wait {info.delay_s:.0f}s (> {max_delay_s:.0f}s cap): {e}"
                ) from e
            backoff = min(max_delay_s, base_delay_s * 2 ** (attempt - 1))
            delay = max(info.delay_s or 0.0, backoff) * random.uniform(1.0, 1.25)
            waited += delay
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")
