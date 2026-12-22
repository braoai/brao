from __future__ import annotations

import asyncio
import json

import httpx2
import pytest

from brao.config.calibration import SearchEngine
from brao.errors import ConfigError
from brao.web.search import SearchClient


def run_search(monkeypatch: pytest.MonkeyPatch, engine: str, payload: object, *, status: int = 200):
    monkeypatch.setenv("TEST_SEARCH_KEY", "test-search-secret-123")
    seen = []

    def respond(request):
        seen.append(request)
        if isinstance(payload, Exception):
            raise payload
        return httpx2.Response(status, json=payload)

    async def run():
        config = SearchEngine(
            api_key_env="TEST_SEARCH_KEY", provider="serper" if engine == "google_serp" else None
        )
        client = SearchClient(engine, config, transport=httpx2.MockTransport(respond))
        try:
            request = client.request("Analytics site:example.com", country="DE", count=2)
            return await client.search(request)
        finally:
            await client.close()

    return asyncio.run(run()), seen


@pytest.mark.parametrize("engine", ["brave", "google_serp"])
def test_request_and_order(monkeypatch, engine):
    rows = [
        {
            "title": "Z",
            "url": "https://z.example/",
            "link": "https://z.example/",
            "snippet": "first",
            "description": "first",
            "position": 7,
        },
        {"title": "A", "url": "https://a.example/", "link": "https://a.example/", "position": 3},
    ]
    result, seen = run_search(
        monkeypatch, engine, {"web": {"results": rows}, "organic": rows, "credits": 1}
    )
    assert result.status == "ok"
    assert [h.url for h in result.hits] == ["https://z.example/", "https://a.example/"]
    assert [h.rank for h in result.hits] == [1, 2]
    assert result.units == 1
    assert len(seen) == 1
    request = seen[0]
    if engine == "brave":
        assert request.method == "GET"
        assert request.url.params["q"] == "Analytics site:example.com"
        assert request.url.params["spellcheck"] == "false"
        assert request.url.params["country"] == "DE"
        assert request.headers["x-subscription-token"] == "test-search-secret-123"
    else:
        assert request.method == "POST"
        assert json.loads(request.content) == {
            "q": "Analytics site:example.com",
            "gl": "de",
            "hl": "en",
            "num": 2,
            "autocorrect": False,
        }
    assert "test-search-secret-123" not in json.dumps(result.receipt())
    assert "snippet" not in json.dumps(result.report())


@pytest.mark.parametrize(
    ("engine", "payload", "status"),
    [
        ("brave", {"web": {"results": []}}, "empty"),
        ("brave", {"type": "search", "query": {"original": "nothing"}}, "empty"),
        ("google_serp", {"organic": [], "credits": 1}, "empty"),
        ("brave", {}, "error"),
        ("google_serp", {}, "error"),
        ("google_serp", {"organic": [{"link": "https://example.com"}]}, "error"),
    ],
)
def test_empty_is_not_error(monkeypatch, engine, payload, status):
    result, _ = run_search(monkeypatch, engine, payload)
    assert result.status == status
    if status == "error":
        assert result.units is None


@pytest.mark.parametrize("status", [401, 402, 403, 429, 500, 302])
def test_error_never_retries_or_assumes_zero_cost(monkeypatch, status):
    result, seen = run_search(
        monkeypatch, "google_serp", {"error": "test-search-secret-123"}, status=status
    )
    assert result.status == "error"
    assert result.unavailable == (status in (401, 402, 403))
    assert result.units is None
    assert len(seen) == 1
    assert b"test-search-secret-123" not in result.raw


def test_timeout_and_missing_credits(monkeypatch):
    result, seen = run_search(monkeypatch, "brave", httpx2.ReadTimeout("test-search-secret-123"))
    assert result.units is None
    assert len(seen) == 1
    assert "test-search-secret-123" not in result.error
    result, _ = run_search(monkeypatch, "google_serp", {"organic": []})
    assert result.status == "empty"
    assert result.units is None


def test_unsupported_adapter_is_explicit():
    with pytest.raises(ConfigError, match="unsupported"):
        SearchClient("google_serp", SearchEngine(api_key_env="TEST_SEARCH_KEY", provider="other"))


def test_long_query_is_not_silently_rewritten():
    async def run():
        client = SearchClient("brave", SearchEngine(api_key_env="TEST_SEARCH_KEY"))
        try:
            with pytest.raises(ConfigError, match="not truncated"):
                client.request("x" * 601)
        finally:
            await client.close()

    asyncio.run(run())
