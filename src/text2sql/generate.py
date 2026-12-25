"""Zero-shot SQL generation: prompt, LLM call through the response cache, SQL extraction."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from evalcore import ResponseCache, Usage

from text2sql.llm import AsyncLoggedClient, billed_output_tokens
from text2sql.retry import Pacer, QuotaExhausted, call_with_retries

DIALECT_NAMES = {"sqlite": "SQLite", "duckdb": "DuckDB"}

SYSTEM_PROMPT = (
    "You are an expert data analyst. Write exactly one {dialect} SQL query that answers the"
    " user's question. Use only tables and columns that exist in the schema. Return only the"
    " SQL query inside a ```sql code block, with no explanation."
)

_FENCED = re.compile(r"```(?:sql|SQL)?\s*\n?(.*?)```", re.S)
_QUERY_START = re.compile(r"\b(SELECT|WITH)\b", re.I)


def build_messages(
    *, question: str, schema: str, dialect: str, evidence: str | None = None
) -> list[dict[str, str]]:
    user = f"Database schema:\n{schema}\n\n"
    if evidence:
        user += f"External knowledge: {evidence}\n\n"
    user += f"Question: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(dialect=DIALECT_NAMES[dialect])},
        {"role": "user", "content": user},
    ]


def extract_sql(text: str) -> str:
    """Take the last fenced code block; otherwise everything from the first SELECT/WITH."""
    blocks = [b.strip() for b in _FENCED.findall(text) if b.strip()]
    if blocks:
        return blocks[-1]
    m = _QUERY_START.search(text)
    return text[m.start() :].strip() if m else text.strip()


@dataclass
class Generation:
    text: str
    sql: str
    usage: Usage
    cached: bool
    llm_latency_ms: float
    finish_reason: str | None = None
    reasoning_tokens: int = 0
    attempts: int = 0
    retry_wait_s: float = 0.0


class SqlGenerator:
    def __init__(
        self,
        client: AsyncLoggedClient,
        model: str,
        cache: ResponseCache,
        sampling: Mapping[str, Any] | None = None,
        *,
        pacer: Pacer | None = None,
        max_attempts: int = 8,
    ) -> None:
        self.client = client
        self.model = model
        self.cache = cache
        self.sampling = dict(sampling or {})
        self.pacer = pacer
        self.max_attempts = max_attempts
        # Once a quota is exhausted, fail every later call without hitting the API.
        self._quota_error: QuotaExhausted | None = None

    def _usage(self, value: Mapping[str, Any]) -> Usage:
        in_tok = value.get("input_tokens")
        out_tok = value.get("output_tokens")
        cost = None
        if in_tok is not None and out_tok is not None:
            cost = self.client.prices.cost(
                self.model, in_tok, out_tok, value.get("cached_input_tokens") or 0
            )
        return Usage(input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost)

    async def generate(
        self, messages: list[dict[str, str]], *, tags: Mapping[str, str] | None = None
    ) -> Generation:
        request = {"model": self.model, "messages": messages, **self.sampling}
        hit = self.cache.get(request)
        if hit is not None:
            return Generation(
                text=hit["text"],
                sql=extract_sql(hit["text"]),
                usage=self._usage(hit),
                cached=True,
                llm_latency_ms=hit.get("latency_ms", 0.0),
                finish_reason=hit.get("finish_reason"),
                reasoning_tokens=hit.get("reasoning_tokens", 0),
            )
        if self._quota_error is not None:
            raise QuotaExhausted(f"skipped: {self._quota_error}")
        try:
            attempted = await call_with_retries(
                lambda: self.client.chat(**request, tags=tags),
                pacer=self.pacer,
                max_attempts=self.max_attempts,
            )
        except QuotaExhausted as e:
            self._quota_error = e
            raise
        response = attempted.value
        latency_ms = round(attempted.latency_ms, 2)
        text = response.choices[0].message.content or ""
        usage = response.usage
        billed = (
            billed_output_tokens(usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)
            if usage
            else None
        )
        value = {
            "text": text,
            "input_tokens": usage.prompt_tokens if usage else None,
            "output_tokens": billed,
            "reasoning_tokens": billed - usage.completion_tokens if usage and billed else 0,
            "cached_input_tokens": (
                usage.prompt_tokens_details.cached_tokens
                if usage and usage.prompt_tokens_details
                else 0
            ),
            "finish_reason": response.choices[0].finish_reason,
            "latency_ms": latency_ms,
        }
        self.cache.put(request, value)
        return Generation(
            text=text,
            sql=extract_sql(text),
            usage=self._usage(value),
            cached=False,
            llm_latency_ms=latency_ms,
            finish_reason=value["finish_reason"],
            reasoning_tokens=value["reasoning_tokens"],
            attempts=attempted.attempts,
            retry_wait_s=attempted.waited_s,
        )
