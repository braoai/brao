from __future__ import annotations

import asyncio
import copy

import httpx2
import pytest
from tests.web.test_fetch import config

from brao.storage.blobs import BlobStore
from brao.web.dns import MAX_BYTES, CloudflareDNS, DNSResolutionError, addresses
from brao.web.fetch import Fetcher
from brao.web.http import PublicHTTP


def answer(host="example.com", kind=1, ips=None):
    return {
        "Status": 0,
        "TC": False,
        "Question": [{"name": host + ".", "type": kind}],
        "Answer": [
            {"name": host + ".", "type": kind, "TTL": 60, "data": ip}
            for ip in (ips if ips is not None else ["8.8.8.8"] if kind == 1 else [])
        ],
    }


def test_cloudflare_fetch_uses_public_ips_and_keeps_host_tls_and_robots(tmp_path, monkeypatch):
    dns_calls, page_calls = [], []

    def dns_reply(request):
        dns_calls.append(request)
        assert request.url.host == "cloudflare-dns.com"
        assert request.url.path == "/dns-query"
        assert request.headers["accept"] == "application/dns-json"
        assert "authorization" not in request.headers
        assert request.url.params["cd"] == "false"
        host, kind = request.url.params["name"], int(request.url.params["type"])
        return httpx2.Response(200, json=answer(host, kind))

    def page_reply(request):
        page_calls.append(request)
        assert request.url.host == "8.8.8.8"
        assert request.headers["host"] == "example.com"
        assert request.extensions["sni_hostname"] == "example.com"
        if request.url.path == "/robots.txt":
            return httpx2.Response(200, text="User-agent: *\nAllow: /")
        return httpx2.Response(200, text="Useful product facts.")

    async def no_system_dns(host, port):
        pytest.fail("page hostname was sent to system DNS")

    monkeypatch.setattr("brao.web.http.resolve_public", no_system_dns)

    async def run():
        resolver = CloudflareDNS(
            timeout=1, user_agent=config().user_agent, transport=httpx2.MockTransport(dns_reply)
        )
        monkeypatch.setattr("brao.web.http.CloudflareDNS", lambda **kw: resolver)
        http = PublicHTTP(
            user_agent=config().user_agent,
            dns="cloudflare",
            transport=httpx2.MockTransport(page_reply),
            per_domain_rps=10000,
        )
        fetcher = Fetcher(config(dns="cloudflare"), BlobStore.local(tmp_path), http=http)
        try:
            result = await fetcher.fetch("https://example.com/product")
            assert result.status == "ok"
            assert result.text == "Useful product facts."
            report = result.report()
            assert report["dns"] == report["robots"][0]["dns"] == "cloudflare"
            assert report["resolved_ips"] == report["robots"][0]["resolved_ips"] == ["8.8.8.8"]
        finally:
            await fetcher.close()
        assert resolver.client.is_closed

    asyncio.run(run())
    assert len(dns_calls) == 4  # A and AAAA for robots and page; no hidden retries.
    assert len(page_calls) == 2


@pytest.mark.parametrize(
    "bad_ip",
    ["127.0.0.1", "192.168.1.1", "169.254.169.254", "240.0.0.1", "224.0.0.1", "::1", "ff02::1"],
)
def test_cloudflare_does_not_bypass_private_or_reserved_ip_guard(bad_ip):
    def dns_reply(request):
        kind = int(request.url.params["type"])
        bad_kind = 28 if ":" in bad_ip else 1
        ips = [bad_ip] if kind == bad_kind else ["8.8.8.8"] if kind == 1 else []
        return httpx2.Response(200, json=answer(kind=kind, ips=ips))

    def no_page(request):
        pytest.fail("nonpublic/mixed/multicast DNS answer reached HTTP")

    async def run():
        resolver = CloudflareDNS(
            timeout=1, user_agent=config().user_agent, transport=httpx2.MockTransport(dns_reply)
        )
        http = PublicHTTP(
            user_agent=config().user_agent,
            dns="cloudflare",
            resolver=resolver,
            transport=httpx2.MockTransport(no_page),
        )
        try:
            result = await http.get("https://example.com", limit=10)
            assert "nonpublic" in result.error
            assert bad_ip in result.resolved_ips
        finally:
            await http.close()
            await resolver.close()

    asyncio.run(run())


def test_cname_and_empty_aaaa():
    data = answer("example.com")
    data["Answer"][0]["name"] = "cdn.example."
    data["Answer"].insert(0, {"name": "example.com.", "type": 5, "data": "cdn.example.", "TTL": 20})
    assert addresses(data, "example.com", 1) == ["8.8.8.8"]
    assert addresses(answer(kind=28), "example.com", 28) == []
    assert addresses(answer(kind=28, ips=["2606:4700:4700::1111"]), "example.com", 28) == [
        "2606:4700:4700::1111"
    ]


def test_aaaa_failure_does_not_admit_valid_ipv4():
    def reply(request):
        kind = int(request.url.params["type"])
        if kind == 28:
            return httpx2.Response(503)
        return httpx2.Response(200, json=answer())

    async def run():
        resolver = CloudflareDNS(
            timeout=1, user_agent=config().user_agent, transport=httpx2.MockTransport(reply)
        )
        try:
            with pytest.raises(DNSResolutionError, match="HTTP 503"):
                await resolver("example.com", 443)
        finally:
            await resolver.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"Status": True},
        {"Status": 3, "TC": False},
        {"Status": 2, "TC": False},
        answer() | {"TC": True},
        answer() | {"Question": [{"name": "different.example.", "type": 1}]},
        answer() | {"Question": [{"name": "example.com.", "type": 28}]},
        answer() | {"Answer": [{"name": "unrelated.example.", "type": 1, "data": "8.8.8.8"}]},
        answer(ips=["not-an-ip"]),
        answer(ips=["::1"]),
        answer() | {"Answer": [{"name": "example.com.", "type": 5, "data": "example.com."}]},
    ],
)
def test_invalid_dns_answers_fail_closed(bad):
    with pytest.raises(DNSResolutionError):
        addresses(copy.deepcopy(bad), "example.com", 1)


@pytest.mark.parametrize(
    "failure", ["http", "redirect", "html", "json", "oversize", "timeout", "nodata"]
)
def test_doh_failure_has_no_system_fallback_or_page_request(failure, monkeypatch):
    calls = []

    async def reply(request):
        calls.append(request)
        if failure == "http":
            return httpx2.Response(429)
        if failure == "redirect":
            return httpx2.Response(302, headers={"location": "https://other.example/dns"})
        if failure == "html":
            return httpx2.Response(200, text="<html>challenge</html>")
        if failure == "json":
            return httpx2.Response(
                200, content=b"invalid", headers={"content-type": "application/json"}
            )
        if failure == "oversize":
            return httpx2.Response(
                200, content=b" " * (MAX_BYTES + 1), headers={"content-type": "application/json"}
            )
        if failure == "timeout":
            await asyncio.sleep(1)
        return httpx2.Response(200, json=answer(kind=int(request.url.params["type"]), ips=[]))

    async def no_system(*args):
        pytest.fail("system DNS fallback")

    def no_page(request):
        pytest.fail("page request after failed DNS")

    monkeypatch.setattr("brao.web.http.resolve_public", no_system)

    async def run():
        resolver = CloudflareDNS(
            timeout=0.02, user_agent=config().user_agent, transport=httpx2.MockTransport(reply)
        )
        monkeypatch.setattr("brao.web.http.CloudflareDNS", lambda **kw: resolver)
        http = PublicHTTP(
            user_agent=config().user_agent,
            dns="cloudflare",
            transport=httpx2.MockTransport(no_page),
        )
        try:
            result = await http.get("https://example.com", limit=10)
            assert "Cloudflare DNS" in result.error
            assert result.status is None
        finally:
            await http.close()

    asyncio.run(run())
    assert len(calls) == 2


@pytest.mark.parametrize("host", ["127.0.0.1", "[::1]", "169.254.169.254"])
def test_literal_private_ip_is_rejected_without_dns(host):
    async def no_dns(*args):
        pytest.fail("literal IP must not be resolved")

    def no_page(request):
        pytest.fail("private literal was fetched")

    async def run():
        http = PublicHTTP(
            user_agent=config().user_agent,
            dns="cloudflare",
            resolver=no_dns,
            transport=httpx2.MockTransport(no_page),
        )
        try:
            result = await http.get(f"http://{host}/", limit=10)
            assert "nonpublic" in result.error
        finally:
            await http.close()

    asyncio.run(run())


def test_redirect_cannot_reach_private_dns_target(tmp_path, monkeypatch):
    pages = []

    def dns_reply(request):
        host, kind = request.url.params["name"], int(request.url.params["type"])
        ip = "127.0.0.1" if host == "internal.example" else "8.8.8.8"
        return httpx2.Response(200, json=answer(host, kind, [ip] if kind == 1 else []))

    def page_reply(request):
        pages.append(request)
        assert request.url.host == "8.8.8.8"
        if request.url.path == "/robots.txt":
            return httpx2.Response(404)
        return httpx2.Response(302, headers={"location": "http://internal.example/"})

    async def run():
        resolver = CloudflareDNS(
            timeout=1, user_agent=config().user_agent, transport=httpx2.MockTransport(dns_reply)
        )
        monkeypatch.setattr("brao.web.http.CloudflareDNS", lambda **kw: resolver)
        http = PublicHTTP(
            user_agent=config().user_agent,
            dns="cloudflare",
            transport=httpx2.MockTransport(page_reply),
            per_domain_rps=10000,
        )
        fetch = Fetcher(config(dns="cloudflare"), BlobStore.local(tmp_path), http=http)
        try:
            result = await fetch.fetch("https://example.com/product")
            assert result.status == "robots_unknown"
            assert "nonpublic" in result.robots[-1]["robots_error"]
            assert result.robots[-1]["resolved_ips"] == ["127.0.0.1"]
        finally:
            await fetch.close()

    asyncio.run(run())
    assert len(pages) == 2
