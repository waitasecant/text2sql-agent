import asyncio
import json

import httpx2
import openai
import pytest

from text2sql import retry
from text2sql.retry import Pacer, QuotaExhausted, call_with_retries, parse_retry_info


def _rate_limit(body: object, headers: dict[str, str] | None = None) -> openai.RateLimitError:
    response = httpx2.Response(
        429,
        request=httpx2.Request("POST", "http://llm.test/v1/chat/completions"),
        text=json.dumps(body),
        headers=headers or {},
    )
    return openai.RateLimitError("Error code: 429", response=response, body=None)


# Gemini's OpenAI-compatible endpoint wraps the Google error in a list.
PER_MINUTE = [
    {
        "error": {
            "code": 429,
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel"}],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7s"},
            ],
        }
    }
]
PER_DAY = [
    {
        "error": {
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                    ],
                }
            ]
        }
    }
]


def test_parse_retry_info_reads_google_details_and_headers() -> None:
    assert parse_retry_info(_rate_limit(PER_MINUTE)) == retry.RetryInfo(7.0, False)
    assert parse_retry_info(_rate_limit(PER_DAY)).daily
    assert parse_retry_info(_rate_limit({}, {"retry-after": "3"})).delay_s == 3.0


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    calls: list[float] = []

    async def fake_sleep(s: float) -> None:
        calls.append(s)

    monkeypatch.setattr(retry.asyncio, "sleep", fake_sleep)
    return calls


def test_retries_honour_server_delay_and_exclude_waits_from_latency(sleeps: list[float]) -> None:
    attempts = 0

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _rate_limit(PER_MINUTE)
        return "ok"

    result = asyncio.run(call_with_retries(flaky, base_delay_s=1.0))
    assert (result.value, result.attempts) == ("ok", 2)
    assert sleeps and 7.0 <= sleeps[0] <= 7.0 * 1.25
    assert result.waited_s == pytest.approx(sleeps[0], abs=0.01)
    assert result.latency_ms < 1_000


def test_daily_quota_fails_fast(sleeps: list[float]) -> None:
    calls = 0

    async def exhausted() -> str:
        nonlocal calls
        calls += 1
        raise _rate_limit(PER_DAY)

    with pytest.raises(QuotaExhausted):
        asyncio.run(call_with_retries(exhausted))
    assert calls == 1 and not sleeps


def test_long_server_delay_fails_instead_of_sleeping(sleeps: list[float]) -> None:
    async def wait_hours() -> str:
        raise _rate_limit({}, {"retry-after": "39204"})

    with pytest.raises(QuotaExhausted):
        asyncio.run(call_with_retries(wait_hours, max_delay_s=120))
    assert not sleeps


def test_gives_up_after_max_attempts(sleeps: list[float]) -> None:
    async def always() -> str:
        raise _rate_limit({})

    with pytest.raises(openai.RateLimitError):
        asyncio.run(call_with_retries(always, max_attempts=3))
    assert len(sleeps) == 2


def test_pacer_spaces_request_starts(sleeps: list[float]) -> None:
    pacer = Pacer(rpm=60)

    async def three() -> None:
        for _ in range(3):
            await pacer.wait()

    asyncio.run(three())
    assert len(sleeps) == 2 and all(0.9 < s <= 2.1 for s in sleeps)
