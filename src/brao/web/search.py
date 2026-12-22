"""Organic search only; one HTTP attempt, no provider fallback or automatic retries.

Request/response sources, checked 2026-11-12:
https://api-dashboard.search.brave.com/api-reference/web/search/get
https://serper.dev/ and https://serper.dev/playground
The version binds effective parameters and parsing; secrets never enter the receipt.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx2

from brao.config.calibration import SearchEngine
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import ConfigError
from brao.redact import redact_bytes, register_secret_env
from brao.storage.db import utc_now
from brao.storage.ledger import clean, short_error

VERSION = "organic-search-v1"
MAX_RESPONSE_BYTES = 2_000_000


@dataclass(frozen=True)
class SearchRequest:
    engine: str
    adapter: str
    query: str
    country: str
    language: str
    count: int
    timeout_s: float
    parameters: dict[str, Any]
    version: str = VERSION

    @property
    def key(self) -> str:
        return sha256_hex(canonical_json(asdict(self)))


@dataclass(frozen=True)
class Hit:
    url: str
    title: str
    snippet: str
    rank: int  # order actually returned, never re-ranked
    provider_position: int | None = None


@dataclass
class SearchResult:
    request: SearchRequest
    started_at: str = field(default_factory=utc_now)
    finished_at: str | None = None
    status: str = "error"
    hits: list[Hit] = field(default_factory=list)
    http_status: int | None = None
    error: str | None = None
    unavailable: bool = False
    units: int | None = None
    usage_source: str = "unknown"
    request_id: str | None = None
    raw: bytes = b""

    def receipt(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("raw")
        data["response_sha256"] = sha256_hex(self.raw)
        data["request_hash"] = self.request.key
        return dict(clean(data))

    def report(self) -> dict[str, Any]:
        data = self.receipt()
        # CLI exports derived metadata, never full search snippets.
        data["hits"] = [{"url": h.url, "rank": h.rank} for h in self.hits]
        return dict(clean(data))


class SearchClient:
    def __init__(
        self,
        engine: str,
        config: SearchEngine,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        if engine == "brave" and config.provider in (None, "brave"):
            self.adapter = "brave"
        elif engine == "google_serp" and config.provider == "serper":
            self.adapter = "serper"
        else:
            raise ConfigError(f"unsupported search adapter: {engine}/{config.provider}")
        self.engine, self.config = engine, config
        register_secret_env(config.api_key_env)
        self.client = httpx2.AsyncClient(
            timeout=config.timeout_s,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    async def close(self) -> None:
        await self.client.aclose()

    def request(self, query: str, *, country: str = "US", count: int = 10) -> SearchRequest:
        if not query.strip() or not 1 <= count <= 10:
            raise ConfigError("search needs a nonempty query and count in 1..10")
        if len(country) != 2 or not country.isalpha() or not country.isascii():
            raise ConfigError("country must be a two-letter country code")
        if self.adapter == "brave" and (len(query) > 600 or len(query.split()) > 75):
            raise ConfigError("Brave query exceeds 600 characters or 75 words; not truncated")
        country = country.upper()
        params: dict[str, Any]
        if self.adapter == "brave":
            params = {
                "q": query,
                "country": country,
                "search_lang": self.config.language,
                "count": count,
                "offset": 0,
                "spellcheck": False,
                "text_decorations": False,
                "result_filter": "web",
                "safesearch": "moderate",
            }
        else:
            params = {
                "q": query,
                "gl": country.lower(),
                "hl": self.config.language,
                "num": count,
                "autocorrect": False,
            }
        return SearchRequest(
            self.engine,
            self.adapter,
            query,
            country,
            self.config.language,
            count,
            self.config.timeout_s,
            params,
        )

    def require_key(self) -> str:
        key = os.environ.get(self.config.api_key_env, "").strip()
        if not key:
            raise ConfigError(f"missing search key in {self.config.api_key_env}")
        return key

    async def search(self, request: SearchRequest) -> SearchResult:
        # Refuse tampered/mismatched requests before sending any credentials.
        if request != self.request(request.query, country=request.country, count=request.count):
            raise ConfigError("search request does not match this adapter configuration")
        key = self.require_key()
        result = SearchResult(request)
        raw = bytearray()
        try:
            kwargs: dict[str, Any]
            if self.adapter == "brave":
                url = "https://api.search.brave.com/res/v1/web/search"
                kwargs = {"headers": {"X-Subscription-Token": key}, "params": request.parameters}
                method = "GET"
            else:
                url = "https://google.serper.dev/search"
                kwargs = {"headers": {"X-API-KEY": key}, "json": request.parameters}
                method = "POST"
            async with asyncio.timeout(self.config.timeout_s):
                async with self.client.stream(method, url, **kwargs) as response:
                    result.http_status = response.status_code
                    result.request_id = response.headers.get("x-request-id")
                    async for chunk in response.aiter_bytes():
                        remaining = MAX_RESPONSE_BYTES - len(raw)
                        raw.extend(chunk[:remaining])
                        if len(chunk) > remaining:
                            raise ValueError("search_response_too_large")
            result.raw = redact_bytes(bytes(raw))
            if result.http_status != 200:
                result.error = f"search_http_status:{result.http_status}"
                result.unavailable = result.http_status in (401, 402, 403)
                return result
            payload = json.loads(result.raw)
            result.hits = self._parse(payload, request.count)
            result.status = "ok" if result.hits else "empty"
            if self.adapter == "brave":
                result.units, result.usage_source = 1, "successful_request"
            else:
                credits = payload.get("credits")
                if type(credits) is int and credits >= 0:
                    result.units, result.usage_source = credits, "response_credits"
                # No credits means unknown billing, even if the search itself succeeded.
            return result
        except (ValueError, httpx2.HTTPError, TimeoutError) as exc:
            result.raw = redact_bytes(bytes(raw))
            result.error = short_error(f"{type(exc).__name__}: {exc}")
            return result
        finally:
            result.finished_at = utc_now()

    def _parse(self, payload: Any, count: int) -> list[Hit]:
        if not isinstance(payload, dict) or payload.get("error"):
            raise ValueError("invalid search response")
        rows: Any
        if self.adapter == "brave":
            web = payload.get("web")
            if (
                web is None
                and isinstance(payload.get("query"), dict)
                and payload.get("type") == "search"
            ):
                rows = []
            elif isinstance(web, dict):
                rows = web.get("results")
            else:
                raise ValueError("missing Brave web results")
            url_key, snippet_key = "url", "description"
        else:
            rows = payload.get("organic")
            url_key, snippet_key = "link", "snippet"
        if not isinstance(rows, list):
            raise ValueError("missing organic result list")
        hits = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError("invalid organic result")
            url, title, snippet = row.get(url_key), row.get("title"), row.get(snippet_key, "")
            if (
                not isinstance(url, str)
                or not isinstance(title, str)
                or not isinstance(snippet, str)
            ):
                raise ValueError("invalid result URL/title/snippet")
            if urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).netloc:
                raise ValueError("invalid result URL")
            position = row.get("position")
            hits.append(
                Hit(url, title, snippet, i + 1, position if type(position) is int else None)
            )
        return hits[:count]
