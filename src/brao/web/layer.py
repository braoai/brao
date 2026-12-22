"""The agent's web interface: live requests or exact recorded tool payloads."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Literal

from brao.config.calibration import CLOUDFLARE_DNS_VERSION, CalibrationConfig, Provider
from brao.config.hashing import canonical_json
from brao.llm.base import ProviderUnavailable
from brao.web.fetch import FETCH_VERSION, Fetcher
from brao.web.recording import RecordingStore, ReplayError
from brao.web.robots import VERSION as ROBOTS_VERSION
from brao.web.search import VERSION as SEARCH_VERSION
from brao.web.search import SearchResult

if TYPE_CHECKING:
    from brao.runners.whitebox.checkpoints import StepJournal


def web_contract(cal: CalibrationConfig, provider: Provider) -> dict[str, Any]:
    wb = provider.whitebox
    if wb is None:
        raise ValueError("provider has no white box")
    engine = cal.search_engines[wb.search]
    return {
        "search": {
            "engine": wb.search,
            "adapter": engine.provider or wb.search,
            "language": engine.language,
            "timeout_s": engine.timeout_s,
            "count": wb.results_k,
            "version": SEARCH_VERSION,
        },
        "fetch": cal.web.fetcher.model_dump(mode="json", exclude={"per_domain_rps", "dns"})
        | ({"dns": CLOUDFLARE_DNS_VERSION} if cal.web.fetcher.dns == "cloudflare" else {})
        | {
            "page_chars": wb.page_chars,
            "version": FETCH_VERSION,
            "robots_version": ROBOTS_VERSION,
            "extractor_version": version("trafilatura"),
        },
    }


class WebLayer:
    def __init__(
        self,
        *,
        mode: Literal["live", "record", "replay"],
        store: RecordingStore,
        recording: str,
        contract: dict[str, Any],
        source: dict[str, Any],
        search: Callable[[str], Awaitable[SearchResult]] | None = None,
        fetcher: Fetcher | None = None,
        expected_digest: str | None = None,
        checkpoints: StepJournal | None = None,
    ) -> None:
        self.mode, self.store, self.recording = mode, store, recording
        self.contract, self.search_live, self.fetcher = contract, search, fetcher
        self.checkpoints = checkpoints
        self.position = 0
        self.events: list[dict[str, Any]] = []
        if mode == "replay":
            if search is not None or fetcher is not None:
                raise ReplayError("replay must not have live web clients")
            self.info = store.inspect(recording, contract)
            if expected_digest is not None and self.info["digest"] != expected_digest:
                raise ReplayError("recording digest differs from replay mapping")
        elif mode == "record":
            store.start(recording, contract, source=source)

    async def call(self, tool: str, value: str, *, country: str) -> dict[str, Any]:
        request = {"tool": tool, "value": value, "country": country if tool == "search" else None}
        if tool not in ("search", "fetch"):
            raise ValueError("unsupported web tool")
        journal = self.checkpoints
        key = journal.key("web", canonical_json(request)) if journal else ""
        cached = journal.read(key) if journal else None
        if cached is not None:
            payload, evidence = cached["payload"], cached["evidence"]
        elif self.mode == "replay":
            saved = await asyncio.to_thread(
                self.store.read,
                self.recording,
                self.position,
                request,
                contract=self.contract,
                digest=self.info["digest"],
            )
            payload, evidence = saved["payload"], saved["evidence"]
        elif tool == "search":
            if self.search_live is None:
                raise ValueError("live search client is missing")
            result = await self.search_live(value)
            payload = {
                "status": result.status,
                "results": [asdict(h) for h in result.hits],
                "error": result.error,
            }
            raw = await asyncio.to_thread(self.store.blobs.put, result.raw, "application/json")
            evidence = result.receipt() | {"raw_blob": raw.sha256}
        else:
            if self.fetcher is None:
                raise ValueError("live fetcher is missing")
            page = await self.fetcher.fetch(value, page_chars=self.contract["fetch"]["page_chars"])
            payload = {
                "url": page.final_url,
                "status": page.status,
                "text": page.text,
                "truncated": page.truncated,
                "error": page.error,
            }
            evidence = page.report()
        if journal and cached is None and not evidence.get("unavailable"):
            await journal.write(key, {"payload": payload, "evidence": evidence})
        blob: str | None = None
        if self.mode == "replay":
            blob = self.info["entries"][self.position]["payload_blob"]
        if self.mode == "record":
            blob = await asyncio.to_thread(
                self.store.append, self.recording, self.position, request, payload, evidence
            )
        self.events.append(
            {
                "position": self.position,
                "tool": tool,
                "value": value,
                "status": payload["status"],
                "replayed": self.mode == "replay" or cached is not None,
                "payload_blob": blob,
                "evidence": evidence,
            }
        )
        self.position += 1
        if tool == "search" and evidence.get("unavailable"):
            # Persist the charged attempt and its response before stopping dependent queues.
            raise ProviderUnavailable(
                str(payload.get("error") or "search unavailable"),
                provider=evidence["request"]["engine"],
            )
        return dict(payload)

    def finish(self) -> None:
        if self.mode == "record":
            self.store.seal(self.recording, self.position)
        elif self.mode == "replay" and self.position != self.info["count"]:
            raise ReplayError("agent finished before consuming the complete recorded web sequence")
