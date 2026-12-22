"""Explicit Cloudflare DoH adapter; no credentials, retries or system-DNS fallback.

The fixed service is trusted configuration, never a model-provided fetch URL. Ordinary verified
HTTPS reaches it through the host's network/VPN; the returned page IPs still pass PublicHTTP's
destination checks and pinning. Checked 2026-11-14:
https://developers.cloudflare.com/1.1.1.1/encryption/dns-over-https/make-api-requests/dns-json/
Cloudflare's JSON format is provider-specific; this adapter does not claim generic RFC 8484 support.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
from typing import Any

import httpx2

ENDPOINT = "https://cloudflare-dns.com/dns-query"
MAX_BYTES = 128_000


class DNSResolutionError(OSError):
    """The selected resolver failed; do not silently change network policy."""


def _name(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise DNSResolutionError("Cloudflare DNS: invalid record name")
    return value.rstrip(".").lower()


def addresses(payload: Any, host: str, record_type: int) -> list[str]:
    """Accept matching answers through a checked CNAME chain, never unrelated address records."""
    if not isinstance(payload, dict) or type(payload.get("Status")) is not int:
        raise DNSResolutionError("Cloudflare DNS: invalid response")
    if payload["Status"] != 0:
        raise DNSResolutionError(f"Cloudflare DNS: response code {payload['Status']}")
    if payload.get("TC") is not False:
        raise DNSResolutionError("Cloudflare DNS: truncated or invalid response")
    questions = payload.get("Question")
    if (
        not isinstance(questions, list)
        or len(questions) != 1
        or not isinstance(questions[0], dict)
        or _name(questions[0].get("name")) != host
        or type(questions[0].get("type")) is not int
        or questions[0]["type"] != record_type
    ):
        raise DNSResolutionError("Cloudflare DNS: response question mismatch")
    answers = payload.get("Answer", [])
    if not isinstance(answers, list):
        raise DNSResolutionError("Cloudflare DNS: invalid answers")
    aliases: dict[str, str] = {}
    ips: dict[str, list[str]] = {}
    for answer in answers:
        if not isinstance(answer, dict) or type(answer.get("type")) is not int:
            raise DNSResolutionError("Cloudflare DNS: invalid answer")
        kind = answer["type"]
        owner = _name(answer.get("name"))
        data = answer.get("data")
        if kind == 5:
            target = _name(data)
            if owner in aliases and aliases[owner] != target:
                raise DNSResolutionError("Cloudflare DNS: conflicting aliases")
            aliases[owner] = target
        elif kind in (1, 28):
            if kind != record_type or not isinstance(data, str) or "%" in data:
                raise DNSResolutionError("Cloudflare DNS: invalid address record")
            try:
                address = ipaddress.ip_address(data)
            except ValueError as exc:
                raise DNSResolutionError("Cloudflare DNS: invalid address") from exc
            if address.version != (4 if kind == 1 else 6):
                raise DNSResolutionError("Cloudflare DNS: address family mismatch")
            ips.setdefault(owner, []).append(str(address))
    seen: set[str] = set()
    current = host
    while current in aliases:
        if current in seen or len(seen) >= 32 or current in ips:
            raise DNSResolutionError("Cloudflare DNS: invalid alias chain")
        seen.add(current)
        current = aliases[current]
    if set(ips) - {current}:
        raise DNSResolutionError("Cloudflare DNS: unrelated address records")
    return ips.get(current, [])


class CloudflareDNS:
    def __init__(
        self,
        *,
        timeout: float,
        user_agent: str,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self.timeout = timeout
        self.client = httpx2.AsyncClient(
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
            headers={"Accept": "application/dns-json", "User-Agent": user_agent},
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def _query(self, host: str, record_type: int) -> list[str]:
        body = bytearray()
        async with self.client.stream(
            "GET", ENDPOINT, params={"name": host, "type": str(record_type), "cd": "false"}
        ) as response:
            if response.status_code != 200:
                raise DNSResolutionError(f"Cloudflare DNS: HTTP {response.status_code}")
            media = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if media not in ("application/dns-json", "application/json"):
                raise DNSResolutionError("Cloudflare DNS: unexpected content type")
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > MAX_BYTES:
                    raise DNSResolutionError("Cloudflare DNS: response too large")
                body.extend(chunk)
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError) as exc:
            raise DNSResolutionError("Cloudflare DNS: invalid JSON") from exc
        return addresses(payload, host, record_type)

    async def __call__(self, host: str, port: int) -> list[str]:
        # Check both families before admitting any connection. An error in one family is not
        # permission to proceed with the other; NODATA (NOERROR without addresses) is valid.
        host = _name(host)
        try:
            async with asyncio.timeout(self.timeout):
                results = await asyncio.gather(
                    self._query(host, 1), self._query(host, 28), return_exceptions=True
                )
            ips = []
            for result in results:
                if isinstance(result, BaseException):
                    raise result
                ips.extend(result)
            if not ips:
                raise DNSResolutionError("Cloudflare DNS: no A or AAAA addresses")
            return list(dict.fromkeys(ips))
        except (httpx2.HTTPError, TimeoutError) as exc:
            raise DNSResolutionError(f"Cloudflare DNS: {type(exc).__name__}") from exc
