"""Bounded public-page HTTP, with DNS pinning and an honest client identity.

HTTPX2's transport passes `sni_hostname` to TLS while the URL connects to the validated IP:
https://github.com/pydantic/httpcore2 (connection.py). Do not enable environment proxies or
connection reuse across hostnames sharing an IP. Search APIs use a separate authenticated client.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx2

from brao.config.calibration import DNSMode
from brao.redact import redact
from brao.web.dns import CloudflareDNS


def public_url(value: str) -> httpx2.URL:
    if any(ord(c) < 32 or c == "\\" for c in value):
        raise ValueError("URL contains control characters or a backslash")
    try:
        url = httpx2.URL(value)
    except httpx2.InvalidURL as exc:
        raise ValueError(str(exc)) from exc
    if url.scheme not in ("http", "https") or not url.host or url.userinfo:
        raise ValueError("only HTTP(S) URLs without credentials are supported")
    if url.port not in (None, 80, 443):
        raise ValueError("only public HTTP(S) ports are supported")
    host = url.host.rstrip(".").lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("local hosts are not allowed")
    return url.copy_with(host=host, fragment=None)


async def resolve_public(host: str, port: int) -> list[str]:
    rows = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(row[4][0]) for row in rows))


@dataclass
class Response:
    url: str
    status: int | None
    headers: dict[str, str]
    body: bytes
    error: str | None = None
    truncated: bool = False
    dns: DNSMode = "system"
    resolved_ips: list[str] = field(default_factory=list)


class PublicHTTP:
    def __init__(
        self,
        *,
        user_agent: str,
        timeout: float = 20,
        per_domain_rps: float = 1,
        transport: httpx2.AsyncBaseTransport | None = None,
        resolver: Callable[[str, int], Awaitable[list[str]]] | None = None,
        dns: DNSMode = "system",
    ) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self.interval = 1 / per_domain_rps
        self.dns = dns
        self.doh = (
            CloudflareDNS(timeout=timeout, user_agent=user_agent)
            if dns == "cloudflare" and resolver is None
            else None
        )
        self.resolver = resolver or self.doh or resolve_public
        self.client = httpx2.AsyncClient(
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            timeout=timeout,
            limits=httpx2.Limits(max_keepalive_connections=0),
        )
        self.locks: dict[str, asyncio.Lock] = {}
        self.last: dict[str, float] = {}

    async def close(self) -> None:
        try:
            await self.client.aclose()
        finally:
            if self.doh is not None:
                await self.doh.close()

    async def get(self, value: str, *, limit: int, crawl_delay: float = 0) -> Response:
        status = None
        headers: dict[str, str] = {}
        body = bytearray()
        ips: list[str] = []
        try:
            url = public_url(value)
            async with self.locks.setdefault(url.host, asyncio.Lock()):
                delay = max(self.interval, crawl_delay)
                await asyncio.sleep(max(0, self.last.get(url.host, 0) + delay - time.monotonic()))
                async with asyncio.timeout(self.timeout):
                    try:
                        literal = ipaddress.ip_address(url.host)
                    except ValueError:
                        ips = await self.resolver(
                            url.host, url.port or (443 if url.scheme == "https" else 80)
                        )
                    else:
                        ips = [str(literal)]
                    if not ips or any(
                        not ipaddress.ip_address(ip).is_global
                        or ipaddress.ip_address(ip).is_multicast
                        for ip in ips
                    ):
                        raise ValueError("host resolves to a nonpublic address")
                    self.last[url.host] = time.monotonic()
                    pinned = url.copy_with(host=ips[0])
                    # Host includes the original port, if present; TLS validates the real domain.
                    host = urlsplit(str(url)).netloc
                    async with self.client.stream(
                        "GET",
                        pinned,
                        headers={"User-Agent": self.user_agent, "Host": host},
                        extensions={"sni_hostname": url.host},
                    ) as response:
                        status = response.status_code
                        headers = {
                            k: response.headers[k]
                            for k in ("content-type", "location")
                            if k in response.headers
                        }
                        async for chunk in response.aiter_bytes():
                            remaining = limit - len(body)
                            body.extend(chunk[:remaining])
                            if len(chunk) > remaining:
                                return Response(
                                    str(url),
                                    status,
                                    headers,
                                    bytes(body),
                                    "response_too_large",
                                    True,
                                    self.dns,
                                    ips,
                                )
            return Response(str(url), status, headers, bytes(body), dns=self.dns, resolved_ips=ips)
        except (ValueError, OSError, httpx2.HTTPError, TimeoutError) as exc:
            return Response(
                redact(value),
                status,
                headers,
                bytes(body),
                redact(f"{type(exc).__name__}: {exc}"),
                dns=self.dns,
                resolved_ips=ips,
            )
