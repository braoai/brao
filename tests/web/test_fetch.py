from __future__ import annotations

import asyncio
from pathlib import Path

import httpx2
import pytest

from brao.config.calibration import Fetcher as FetchConfig
from brao.storage.blobs import BlobStore
from brao.web.fetch import ROBOTS_FAILURE_TTL, Fetcher, shared_robots_cache
from brao.web.http import PublicHTTP


def config(**kw):
    return FetchConfig(
        user_agent="brao/0.1 (+https://github.com/braoai/brao)",
        respect_robots=True,
        per_domain_rps=2,
        timeout_s=1,
        **kw,
    )


async def resolve(host, port):
    return ["8.8.8.8"]


@pytest.mark.asyncio
async def test_markdown_is_read_only_on_request_in_new_graybox_protocol(tmp_path):
    seen = []
    markdown = "# Pricing\n\n| Plan | Price |\n| --- | --- |\n| Pro | $20 |"

    def respond(request):
        seen.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx2.Response(404)
        if request.url.path == "/pricing.md":
            return httpx2.Response(200, text=markdown, headers={"content-type": "text/markdown"})
        return httpx2.Response(
            200,
            text='<html><body><p>Read <a href="/pricing.md">all prices</a></p></body></html>',
            headers={"content-type": "text/html"},
        )

    http = PublicHTTP(
        user_agent=config().user_agent,
        transport=httpx2.MockTransport(respond),
        resolver=resolve,
        per_domain_rps=10000,
    )
    blobs = BlobStore.local(tmp_path)
    reader = Fetcher(config(), blobs, http=http, retain_document=True, source_documents=True)
    try:
        page = await reader.fetch("https://example.com/pricing")
        assert "pricing.md" in page.text
        assert seen == ["/robots.txt", "/pricing"]
        details = await reader.fetch("https://example.com/pricing.md", page_chars=9)
        assert details.text == markdown[:9]
        assert blobs.available_text(details.document["extracted_blob"]) == markdown
        legacy = Fetcher(config(), blobs, http=http, retain_document=True)
        assert (
            await legacy.fetch("https://example.com/pricing.md")
        ).status == "unsupported_content"
    finally:
        await reader.close()


@pytest.mark.asyncio
async def test_retained_document_keeps_http_body_and_full_extraction(tmp_path):
    tail = "Late evidence nf22e1."
    raw = (
        "<html><body><article><h1>Technical specifications</h1><p>"
        + "Product information. " * 1200
        + tail
        + "</p></article></body></html>"
    ).encode()

    def respond(request):
        if request.url.path == "/robots.txt":
            return httpx2.Response(404)
        if request.url.path == "/binary":
            return httpx2.Response(200, content=b"pdf", headers={"content-type": "application/pdf"})
        if request.url.path == "/partial":
            return httpx2.Response(206, text="part of a document")
        return httpx2.Response(200, content=raw, headers={"content-type": "text/html"})

    http = PublicHTTP(
        user_agent=config().user_agent,
        transport=httpx2.MockTransport(respond),
        resolver=resolve,
        per_domain_rps=10000,
    )
    blobs = BlobStore.local(tmp_path)
    fetcher = Fetcher(config(), blobs, http=http, retain_document=True)
    try:
        page = await fetcher.fetch("https://example.com/doc", page_chars=20)
        doc = page.document
        assert page.status == "ok"
        assert page.truncated
        assert doc["raw_complete"]
        assert doc["raw_bytes"] == len(raw)
        assert blobs.get(doc["raw_blob"]) == raw
        assert doc["media_type"] == "text/html"
        full = blobs.available_text(doc["extracted_blob"])
        assert tail in full
        assert "<article>" not in full
        assert doc["extracted_chars"] == len(full)
        assert page.text == full[:20] == blobs.available_text(page.text_blob)
        unsupported = await fetcher.fetch("https://example.com/binary")
        assert unsupported.status == "unsupported_content"
        assert unsupported.document["extracted_blob"] is None
        assert blobs.get(unsupported.document["raw_blob"]) == b"pdf"
        partial = await fetcher.fetch("https://example.com/partial")
        assert partial.error == "partial_response"
        assert not partial.document["raw_complete"]
        limited = Fetcher(config(max_bytes=12), blobs, http=http, retain_document=True)
        clipped = await limited.fetch("https://example.com/doc")
        assert clipped.error == "response_too_large"
        assert clipped.text_blob is None
        assert not clipped.document["raw_complete"]
        assert clipped.document["extracted_blob"] is None
        assert blobs.get(clipped.document["raw_blob"]) == raw[:12]
    finally:
        await fetcher.close()


def test_agreement_shares_rules_per_origin_across_workers_and_refreshes_failures(tmp_path):
    seen = []

    def respond(request):
        host = request.headers["host"]
        seen.append(host)
        if host == "example.com" and seen.count(host) == 1:
            return httpx2.Response(403)
        return httpx2.Response(200, text="User-agent: *\nDisallow: /private")

    async def run():
        http = PublicHTTP(
            user_agent=config().user_agent,
            transport=httpx2.MockTransport(respond),
            resolver=resolve,
            per_domain_rps=10000,
        )
        try:
            blobs = BlobStore.local(tmp_path)
            with shared_robots_cache():
                workers = [Fetcher(config(), blobs, http=http) for _ in range(3)]
                root = "https://example.com"
                docs = await asyncio.gather(*(w.robots(root + "/public") for w in workers))
                assert seen.count("example.com") == 1
                assert sorted(d.cache_hit for d in docs) == [False, True, True]
                assert all(d.ttl == ROBOTS_FAILURE_TTL for d in docs)
                workers[0].robots_cache.documents[root].monotonic_at -= ROBOTS_FAILURE_TTL
                doc = await workers[1].robots(root + "/public")
                assert doc.audit(root + "/public")["policies"][0]["allowed"] is True
                blocked = await workers[2].fetch(root + "/private")
                assert blocked.status == "robots_disallowed"
                assert blocked.robots[0]["cache_hit"] is True
                await workers[0].robots("https://another.com/public")
            with shared_robots_cache():
                fresh = await Fetcher(config(), blobs, http=http).robots(root + "/private")
                assert not fresh.cache_hit
            assert seen == ["example.com", "example.com", "another.com", "example.com"]
        finally:
            await http.close()

    asyncio.run(run())


def test_audit_tokens_pinned_http_extraction_and_cache(tmp_path: Path):
    seen = []

    def respond(request):
        seen.append(request)
        assert request.url.host == "8.8.8.8"
        assert request.headers["host"] == "example.com"
        assert request.extensions["sni_hostname"] == "example.com"
        assert request.headers["user-agent"].startswith("brao/")
        if request.url.path == "/robots.txt":
            return httpx2.Response(
                200, text="User-agent: Claude-SearchBot\nDisallow: /\nUser-agent: *\nAllow: /"
            )
        return httpx2.Response(
            200,
            text="<html><body><article><h1>Analytics platform</h1><p>"
            + "Product facts and documentation. " * 30
            + "</p></article></body></html>",
            headers={"content-type": "text/html"},
        )

    async def run():
        http = PublicHTTP(
            user_agent=config().user_agent,
            transport=httpx2.MockTransport(respond),
            resolver=resolve,
            per_domain_rps=10000,
        )
        fetch = Fetcher(config(), BlobStore.local(tmp_path), http=http)
        try:
            result = await fetch.fetch("https://example.com/page", page_chars=80)
            second = await fetch.fetch("https://example.com/other", page_chars=80)
            assert result.status == second.status == "ok"
            assert result.truncated
            assert len(result.text) == 80
            assert fetch.blobs.get(result.text_blob).decode() == result.text
            report = result.report()
            assert "text" not in report
            policies = {p["token"]: p for p in report["robots"][0]["policies"]}
            assert policies["Claude-SearchBot"]["allowed"] is False
            assert policies["brao"]["allowed"] is True
            assert "not_http_ua" in policies["Google-Extended"]["role"]
        finally:
            await fetch.close()

    asyncio.run(run())
    assert [r.url.path for r in seen] == ["/robots.txt", "/page", "/other"]


@pytest.mark.parametrize(
    ("status", "body", "expected", "page_called"),
    [
        (200, "User-agent: *\nDisallow: /", "robots_disallowed", False),
        (200, "<html>Challenge</html>", "robots_unknown", False),
        (200, "User-agent: *\nCrawl-delay: 300", "deferred", False),
        (401, "", "robots_unknown", False),
        (403, "", "robots_unknown", False),
        (429, "", "robots_unknown", False),
        (503, "", "robots_unknown", False),
        (404, "", "ok", True),
        (410, "", "ok", True),
    ],
)
def test_robots_status_policy(tmp_path, status, body, expected, page_called):
    seen = []

    def respond(request):
        seen.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx2.Response(status, text=body)
        return httpx2.Response(200, text="public content")

    async def run():
        http = PublicHTTP(
            user_agent=config().user_agent,
            resolver=resolve,
            transport=httpx2.MockTransport(respond),
            per_domain_rps=10000,
        )
        fetch = Fetcher(config(), BlobStore.local(tmp_path), http=http)
        try:
            return await fetch.fetch("https://example.com/page")
        finally:
            await fetch.close()

    result = asyncio.run(run())
    assert result.status == expected
    assert ("/page" in seen) is page_called


@pytest.mark.parametrize("restrict_domain", [False, True])
def test_cross_origin_redirect_checks_new_robots_before_page(tmp_path, restrict_domain):
    seen = []

    def respond(request):
        key = request.headers["host"], request.url.path
        seen.append(key)
        if key == ("first.example", "/robots.txt"):
            return httpx2.Response(404)
        if key == ("first.example", "/page"):
            return httpx2.Response(302, headers={"location": "https://second.example/private"})
        if key == ("second.example", "/robots.txt"):
            return httpx2.Response(200, text="User-agent: *\nDisallow: /private")
        pytest.fail(f"unexpected fetch {key}")

    async def run():
        http = PublicHTTP(
            user_agent=config().user_agent,
            resolver=resolve,
            transport=httpx2.MockTransport(respond),
            per_domain_rps=10000,
        )
        fetch = Fetcher(config(), BlobStore.local(tmp_path), http=http)
        try:
            result = await fetch.fetch(
                "https://first.example/page",
                allow_url=(lambda url: url.startswith("https://first.example/"))
                if restrict_domain
                else None,
            )
            assert result.status == ("domain_blocked" if restrict_domain else "robots_disallowed")
            assert len(result.robots) == (1 if restrict_domain else 2)
            assert result.final_url == "https://second.example/private"
        finally:
            await fetch.close()

    asyncio.run(run())
    assert seen[-1] == (
        ("first.example", "/page") if restrict_domain else ("second.example", "/robots.txt")
    )


@pytest.mark.parametrize("addresses", [["127.0.0.1"], ["8.8.8.8", "192.168.1.1"], ["::1"], []])
def test_private_dns_is_blocked(addresses):
    async def resolver(host, port):
        return addresses

    def unexpected(request):
        pytest.fail("private IP was fetched")

    async def run():
        http = PublicHTTP(
            user_agent=config().user_agent,
            resolver=resolver,
            transport=httpx2.MockTransport(unexpected),
        )
        try:
            result = await http.get("https://example.com", limit=10)
            assert "nonpublic" in result.error
        finally:
            await http.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://localhost/",
        "http://u:p@example.com/",
        "https://example.com:22/",
        "https://[bad]/",
    ],
)
def test_bad_url_is_result_not_crash(tmp_path, url):
    async def run():
        fetch = Fetcher(config(), BlobStore.local(tmp_path))
        try:
            assert (await fetch.fetch(url)).status == "error"
        finally:
            await fetch.close()

    asyncio.run(run())


def test_response_limit_and_timeout():
    async def slow(request):
        await asyncio.sleep(1)
        return httpx2.Response(200)

    async def run():
        for handler, expected in [
            (lambda r: httpx2.Response(200, content=b"abcdef"), "response_too_large"),
            (slow, "TimeoutError"),
        ]:
            http = PublicHTTP(
                user_agent=config().user_agent,
                resolver=resolve,
                transport=httpx2.MockTransport(handler),
                timeout=0.01,
            )
            try:
                result = await http.get("https://example.com", limit=3)
                assert expected in result.error
                assert len(result.body) <= 3
            finally:
                await http.close()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["robots_redirect", "page_redirect", "extraction"])
def test_bad_server_or_extractor_returns_auditable_error(tmp_path, monkeypatch, failure):
    def respond(request):
        if request.url.path == "/robots.txt":
            if failure == "robots_redirect":
                return httpx2.Response(302, headers={"location": "https://[bad]/"})
            return httpx2.Response(404)
        if failure == "page_redirect":
            return httpx2.Response(302, headers={"location": "https://[bad]/"})
        return httpx2.Response(
            200, text="<html>article</html>", headers={"content-type": "text/html"}
        )

    def broken(*args, **kw):
        raise ValueError("broken extraction")

    monkeypatch.setattr("brao.web.fetch.extract", broken)

    async def run():
        http = PublicHTTP(
            user_agent=config().user_agent,
            resolver=resolve,
            transport=httpx2.MockTransport(respond),
            per_domain_rps=10000,
        )
        fetch = Fetcher(config(), BlobStore.local(tmp_path), http=http)
        try:
            result = await fetch.fetch("https://example.com/page")
            if failure == "robots_redirect":
                assert result.status == "robots_unknown"
                assert "Invalid URL in location header" in result.robots[0]["robots_error"]
            elif failure == "page_redirect":
                assert "Invalid URL in location header" in result.error
            else:
                assert "text_extraction_failed" in result.error
                assert result.raw_blob is not None
                assert result.text_blob is None
        finally:
            await fetch.close()

    asyncio.run(run())


def test_document_reader_uses_same_public_fetch_and_robots_policy(tmp_path):
    from brao.calibration.fact_documents import document_text

    visited = []
    csv = b"product,plan\nexample,Enterprise"

    def respond(request):
        visited.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx2.Response(200, text="User-agent: *\nDisallow: /private")
        return httpx2.Response(200, content=csv, headers={"content-type": "text/csv"})

    async def run():
        http = PublicHTTP(
            user_agent=config().user_agent,
            transport=httpx2.MockTransport(respond),
            resolver=resolve,
            per_domain_rps=10000,
        )
        fetch = Fetcher(config(), BlobStore.local(tmp_path), http=http)
        try:
            default = await fetch.fetch("https://example.com/plans.csv")
            assert default.status == "unsupported_content"
            evidence = await fetch.fetch(
                "https://example.com/plans.csv", document_reader=document_text
            )
            assert evidence.status == "ok"
            assert evidence.text == csv.decode()
            blocked = await fetch.fetch(
                "https://example.com/private.csv", document_reader=document_text
            )
            assert blocked.status == "robots_disallowed"
            assert "/private.csv" not in visited
        finally:
            await fetch.close()

    asyncio.run(run())


@pytest.mark.asyncio
async def test_claude_text_prefix_is_frozen_before_page_limit_and_never_fetches_metadata(tmp_path):
    from brao.calibration.graybox_documents import prepare_documents
    from brao.web.fetch import CLAUDE_EXTRACTOR_VERSION, extract_document

    url = "https://example.com/doc"
    raw = """<html><head><title>Page &amp; Plan</title>
<link rel="alternate" href="/other.md">
<link rel="canonical" href="/root">
<meta name="description" content="First
   line &amp; second">
<meta name="description" content="ignore duplicate">
<meta property="og:title" content="Short title">
<meta property="og:description" content="Social">
<meta property="og:site_name" content="Our site">
<meta property="og:image" content="https://example.com/private.png">
<meta name="verification" content="private code">
<meta name="viewport" content="width=device-width">
<script>private()</script>
</head><body><main><p>Real page body with detailed product limits and examples.</p>
<meta name="og:type" content="injected"></main></body></html>"""
    prefix = """---
canonical: https://example.com/root
meta-description: First line & second
meta-og:description: Social
meta-og:site_name: Our site
meta-og:title: Short title
title: Page & Plan
---

"""
    seen = []

    def respond(request):
        seen.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx2.Response(404)
        return httpx2.Response(200, content=raw.encode(), headers={"content-type": "text/html"})

    http = PublicHTTP(
        user_agent=config().user_agent,
        transport=httpx2.MockTransport(respond),
        resolver=resolve,
        per_domain_rps=10000,
    )
    blobs = BlobStore.local(tmp_path)
    reader = Fetcher(
        config(),
        blobs,
        http=http,
        retain_document=True,
        source_documents=True,
        claude_metadata=True,
    )
    try:
        page = await reader.fetch(url, page_chars=len(prefix) + 9)
    finally:
        await reader.close()
    assert seen == ["/robots.txt", "/doc"]
    assert blobs.get(page.document["raw_blob"]) == raw.encode()
    old = extract_document(raw.encode(), "text/html", url)
    assert old.startswith("Real page")
    full = blobs.available_text(page.document["extracted_blob"])
    assert full == prefix + old
    assert page.truncated
    assert page.text == prefix + "Real page"
    assert page.extractor_version == CLAUDE_EXTRACTOR_VERSION
    prepared = prepare_documents(
        {url: raw},
        {url: raw.replace("Real page", "New page")},
        {url: "text/html"},
        10000,
        claude_metadata=True,
    )[url]
    assert prepared["original"].extracted == full
    assert prepared["variant"].extracted == full.replace("Real page", "New page")
    assert prepared["variant"].metadata()["extractor"] == CLAUDE_EXTRACTOR_VERSION


def test_claude_prefix_omits_unsafe_links_and_empty_documents():
    from brao.web.fetch import extract_document

    home = "https://example.com/"
    html = (
        b'<html><head><link rel="canonical" href="javascript:alert(1)"><title>Test</title></head>'
    )
    assert not extract_document(
        html + b"<body></body></html>", "text/html", home, claude_metadata=True
    )
    visible = html + b"<body><p>Full document body with meaningful content.</p></body></html>"
    assert extract_document(visible, "text/html", home, claude_metadata=True).startswith(
        "---\ntitle: Test\n---\n\nFull document"
    )
    assert (
        extract_document(visible, "text/markdown", home, claude_metadata=True) == visible.decode()
    )
