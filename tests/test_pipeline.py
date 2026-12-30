import asyncio
import json
import sqlite3
from pathlib import Path

import httpx2
import pytest
from evalcore import Case, ResponseCache
from openai import AsyncOpenAI

from text2sql.engines import ExecResult
from text2sql.eval_task import ExecutionAccuracyScorer, GoldError, Text2SqlOutput, Text2SqlTask
from text2sql.generate import SqlGenerator, extract_sql
from text2sql.llm import AsyncLoggedClient, Price, PriceTable
from text2sql.retry import QuotaExhausted


@pytest.mark.parametrize(
    ("text", "sql"),
    [
        ("```sql\nSELECT 1\n```", "SELECT 1"),
        ("Here you go:\n```\nSELECT a FROM t\n```\nDone.", "SELECT a FROM t"),
        ("```sql\nSELECT 1\n```\nFixed:\n```sql\nSELECT 2\n```", "SELECT 2"),
        ("The answer is SELECT x FROM y", "SELECT x FROM y"),
        ("WITH c AS (SELECT 1) SELECT * FROM c", "WITH c AS (SELECT 1) SELECT * FROM c"),
    ],
)
def test_extract_sql(text: str, sql: str) -> None:
    assert extract_sql(text) == sql


def _client(reply: str, calls: list[dict]) -> AsyncLoggedClient:
    def handler(req: httpx2.Request) -> httpx2.Response:
        calls.append(json.loads(req.content))
        return httpx2.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            },
        )

    client = AsyncOpenAI(
        api_key="x",
        base_url="http://llm.test/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    return AsyncLoggedClient(client, PriceTable({"m": Price(1.0, 2.0)}), "/dev/null")


def test_generator_caches_and_prices_cached_hits(tmp_path: Path) -> None:
    calls: list[dict] = []
    gen = SqlGenerator(
        _client("```sql\nSELECT 1\n```", calls), "m", ResponseCache(tmp_path / "c.sqlite")
    )
    messages = [{"role": "user", "content": "q"}]
    first = asyncio.run(gen.generate(messages))
    second = asyncio.run(gen.generate(messages))
    assert len(calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert first.sql == second.sql == "SELECT 1"
    assert second.usage.cost_usd == first.usage.cost_usd == pytest.approx((100 + 20) / 1e6)


def test_generator_stops_calling_api_after_daily_quota(tmp_path: Path) -> None:
    calls = 0
    body = [{"error": {"details": [{"violations": [{"quotaId": "RequestsPerDay-FreeTier"}]}]}}]

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(429, json=body)

    client = AsyncOpenAI(
        api_key="x",
        base_url="http://llm.test/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    gen = SqlGenerator(
        AsyncLoggedClient(client, PriceTable({}), "/dev/null"),
        "m",
        ResponseCache(tmp_path / "c.sqlite"),
    )
    for q in ("q1", "q2", "q3"):
        with pytest.raises(QuotaExhausted):
            asyncio.run(gen.generate([{"role": "user", "content": q}]))
    assert calls == 1


@pytest.fixture
def shop_db(tmp_path: Path) -> Path:
    path = tmp_path / "shop" / "shop.sqlite"
    path.parent.mkdir()
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, amount REAL)")
    con.executemany(
        "INSERT INTO orders VALUES (?, ?, ?)", [(1, "ann", 10.0), (2, "bob", 5.0), (3, "ann", 2.5)]
    )
    con.commit()
    con.close()
    return path


def test_truncated_gold_result_makes_case_unscoreable(tmp_path: Path, shop_db: Path) -> None:
    params = {
        "engine": "sqlite",
        "db_path": str(shop_db.parent.parent / "{db_id}" / "{db_id}.sqlite"),
        "gold_cache_path": str(tmp_path / "gold.sqlite"),
        "max_rows": 2,
    }
    case = Case(
        id="q",
        input={"question": "all orders", "db_id": "shop"},
        expected={"sql": "SELECT id FROM orders"},
    )
    pred = ExecResult(columns=["id"], rows=[(1,), (2,)], truncated=True)
    with pytest.raises(GoldError, match="unscoreable"):
        asyncio.run(ExecutionAccuracyScorer(params)(case, Text2SqlOutput("SELECT id", pred)))


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            "```sql\nSELECT customer, SUM(amount) FROM orders GROUP BY customer\n```",
            {"ex_bird": 1.0, "ex_strict": 1.0, "executed": 1.0},
        ),
        (
            "```sql\nSELECT customer, SUM(amount) FROM orders GROUP BY customer ORDER BY 2\n```",
            {"ex_bird": 1.0, "ex_strict": 0.0, "executed": 1.0},
        ),
        (
            "```sql\nSELECT customer FROM orders\n```",
            {"ex_bird": 0.0, "ex_strict": 0.0, "executed": 1.0},
        ),
        ("```sql\nDELETE FROM orders\n```", {"ex_bird": 0.0, "ex_strict": 0.0, "executed": 0.0}),
    ],
)
def test_task_and_scorer_end_to_end(
    tmp_path: Path, shop_db: Path, reply: str, expected: dict[str, float]
) -> None:
    params = {
        "engine": "sqlite",
        "db_path": str(shop_db.parent.parent / "{db_id}" / "{db_id}.sqlite"),
        "model": "m",
        "cache_path": str(tmp_path / "llm.sqlite"),
        "gold_cache_path": str(tmp_path / "gold.sqlite"),
    }
    task = Text2SqlTask(params, client=_client(reply, []))
    scorer = ExecutionAccuracyScorer(params)
    case = Case(
        id="q1",
        input={"question": "Revenue per customer, highest first?", "evidence": "", "db_id": "shop"},
        expected={
            "sql": "SELECT customer, SUM(amount) FROM orders GROUP BY customer ORDER BY 2 DESC"
        },
    )
    result = asyncio.run(task(case))
    score = asyncio.run(scorer(case, result.output))
    assert dict(score.metrics) == expected
    assert result.record["sql"] == extract_sql(reply)
    task.close()
