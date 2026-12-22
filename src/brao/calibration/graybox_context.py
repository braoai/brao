"""Freeze reported pages and select passages under the same rules in both arms."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy import Engine, select
from sqlalchemy.dialects.sqlite import insert

from brao.calibration.graybox_actions import ActionPlan, action_plan
from brao.calibration.graybox_documents import Documents, source_url
from brao.calibration.graybox_sources import NativeTurn
from brao.config.calibration import Blackbox
from brao.config.hashing import sha256_hex
from brao.errors import ConfigError
from brao.errors import SnapshotUnavailable as SnapshotUnavailable
from brao.redact import redact
from brao.runners.graybox import passage
from brao.runners.whitebox.agent import PageEdits
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.web.fetch import Fetcher, FetchResult, document_title

Json = dict[str, Any]


def retryable_fetch(result: FetchResult) -> bool:
    status = result.http_status
    error = result.error
    if result.status == "robots_unknown" and result.robots:
        status = result.robots[-1].get("robots_status")
        error = result.robots[-1].get("robots_error")
    elif result.status != "error":
        return False
    if status in {408, 429} or (
        status is not None and 500 <= status < 600 and status not in {501, 505}
    ):
        return True
    cause = (error or "").partition(":")[0]
    return cause in {
        "TimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
        "ReadError",
        "ConnectError",
        "RemoteProtocolError",
        "ConnectionError",
        "OSError",
        "ConnectionResetError",
        "gaierror",
    }


@dataclass(frozen=True)
class TurnContext:
    a: Json | None
    b: Json | None
    sources: list[Json]
    changed: list[str]
    actions: list[Json] | None = None


def allowed_page(url: str, policy: Blackbox | None) -> bool:
    host = (urlsplit(url).hostname or "").lower().rstrip(".")

    def matches(domains: list[str]) -> bool:
        return any(host == d or host.endswith("." + d) for d in domains)

    return not policy or (
        (not policy.allowed_domains or matches(policy.allowed_domains))
        and not matches(policy.blocked_domains or [])
    )


class PageSnapshots:
    def __init__(
        self,
        engine: Engine,
        blobs: BlobStore,
        fetcher: Fetcher,
        experiment: str,
        stage: str,
        documents: Documents,
        domain_policy: Blackbox | None = None,
        *,
        page_chars: int | None = None,
        turn_chars: int | None = None,
        action_policy: Json | None = None,
    ) -> None:
        self.engine, self.blobs, self.fetcher = engine, blobs, fetcher
        self.experiment, self.stage = experiment, stage
        # Documents have been sanitized and extracted from the two reviewed sources.
        # Save both snapshots, but create a delivery receipt only after an actual read.
        self.originals = {url: doc["original"].extracted for url, doc in documents.items()}
        self.edits = {
            url: doc["variant"].extracted for url, doc in documents.items() if "variant" in doc
        }
        self.supplied = {
            (url, side): doc.save(blobs)
            for url, versions in documents.items()
            for side, doc in versions.items()
        }
        self.domain_policy = domain_policy
        self.titles: dict[str, str | None] = {}
        self.page_chars = page_chars
        self.turn_chars = turn_chars
        self.action_policy = action_policy
        self.cache: dict[str, tuple[Json, str]] = {}
        self._snapshot_locks: dict[str, asyncio.Lock] = {}
        self._snapshot_fetches = asyncio.Semaphore(4)

    async def get(self, url: str) -> tuple[Json, str]:
        # Concurrent dialogues can discover the same URL before either has
        # committed it. Freeze one document while unrelated URLs keep loading.
        async with self._snapshot_locks.setdefault(url, asyncio.Lock()):
            return await self._load(url)

    async def _load(self, url: str) -> tuple[Json, str]:
        if url in self.cache:
            return self.cache[url]
        key = self.stage + "-source-" + sha256_hex(url)
        with self.engine.connect() as conn:
            record = conn.scalar(
                select(t.check_plans.c.plan).where(
                    t.check_plans.c.experiment == self.experiment, t.check_plans.c.stage == key
                )
            )
        if record is None:
            if url in self.originals and self.action_policy is None:
                text = self.originals[url]
                record = {
                    "url": url,
                    "origin": "reviewed original",
                    "status": "ok",
                    "text_blob": self.blobs.put(text, "text/plain").sha256,
                }
                record["documents"] = {"original": self.supplied[url, "original"]}
            else:

                async def fetch() -> FetchResult:
                    if self.domain_policy:
                        return await self.fetcher.fetch(
                            url, page_chars=self.page_chars, allow_url=self.allowed
                        )
                    return await self.fetcher.fetch(url, page_chars=self.page_chars)

                fetched = await fetch()
                if (
                    retryable_fetch(fetched)
                    and fetched.http_status != 429
                    and fetched.status != "robots_unknown"
                ):
                    await asyncio.sleep(0.5)
                    fetched = await fetch()
                if retryable_fetch(fetched):
                    # Return from the task group before raising a resumable collection pause.
                    return {
                        "url": url,
                        "status": "retry_pending",
                        "error": fetched.error or fetched.status,
                    }, ""
                record = {
                    "url": url,
                    "origin": "web snapshot",
                    "status": fetched.status,
                    "final_url": fetched.final_url,
                    "fetched_at": fetched.fetched_at,
                    "http_status": fetched.http_status,
                    "truncated": fetched.truncated,
                    "text_blob": fetched.text_blob,
                    "error": fetched.error,
                }
                if fetched.document is not None:
                    record["documents"] = {"original": fetched.document}
                if fetched.status == "robots_unknown" and fetched.robots:
                    audit = fetched.robots[-1]
                    record.update(
                        robots_status=audit.get("robots_status"),
                        robots_error=audit.get("robots_error"),
                    )
            with self.engine.begin() as conn:
                conn.execute(
                    insert(t.check_plans).values(experiment=self.experiment, stage=key, plan=record)
                )
        digest = record.get("text_blob")
        value = self.blobs.available_text(digest) if digest else ""
        if value is None:
            raise ConfigError(f"missing frozen graybox snapshot for {url}; restore its blob")
        self.cache[url] = record, value
        return record, value

    def allowed(self, url: str) -> bool:
        return allowed_page(url, self.domain_policy)

    async def read_page(self, url: str, arm: str) -> tuple[str, Json]:
        """Record the document returned by Claude's web_fetch."""
        url = source_url(url) or ""
        if not url:
            return "Invalid public page URL.", {"status": "invalid_url"}
        if not self.allowed(url):
            return "Page unavailable under the domain policy.", {"status": "domain_blocked"}
        record, original = await self.get(url)
        if record["status"] == "retry_pending":
            raise SnapshotUnavailable(f"Source fetch pending for {url}; resume to retry")
        # A redirect from an unrelated URL is not a request for the target.
        target = url
        limit = self.page_chars
        original = self.originals.get(target, original)
        edited = arm == "b" and target in self.edits
        document = self.edits[target] if edited else original
        receipt = {**record, "arm": arm, "target": target in self.edits or target in self.originals}
        if record["status"] != "ok":
            return f"Page unavailable ({record['status']}).", receipt
        if target in self.originals:
            side = "variant" if edited else "original"
            supplied = self.supplied[target, side]
            receipt.update(
                documents={side: supplied},
                text_blob=supplied["extracted_blob"],
            )
        # Derive metadata from the same frozen document as the delivered text.
        # Supplied HTML has no HTTP retrieval timestamp.
        doc = receipt.get("documents", {}).get("variant" if edited else "original", {})
        raw = doc.get("raw_blob")
        if raw and doc.get("media_type") in {"text/html", "application/xhtml+xml"}:
            if raw not in self.titles:
                title = await asyncio.to_thread(lambda: document_title(self.blobs.get(raw)))
                self.titles[raw] = redact(title) if title else None
            receipt["title"] = self.titles[raw]
        text = document[:limit]
        receipt.update(
            page_limit_chars=limit,
            returned_chars=len(text),
            truncated=(limit is not None and len(document) > limit)
            or bool(not edited and target not in self.originals and record.get("truncated")),
        )
        field = "variant_fragment_blob" if edited else "original_fragment_blob"
        receipt[field] = self.blobs.put(text, "text/plain").sha256
        receipt["changed"] = edited and text != original[:limit]
        return text, receipt

    def replay_actions(self, turn: NativeTurn, plan: ActionPlan) -> TurnContext:
        """Only an observed read with a text result can show a supplied page."""
        before = plan.calls
        after = deepcopy(before)
        sources = []
        changed: dict[str, None] = {}
        for result in plan.results:
            url = result.url
            i, j = result.action_index - 1, result.result_index - 1
            original = before[i]["results"][j]
            variant = after[i]["results"][j]
            source: Json = {
                "action_index": i + 1,
                "result_index": j + 1,
                "action": result.kind,
                "url": url,
                "result": {k: v for k, v in original.items() if k != "snippet"},
                "eligible": result.editable,
                "origin": "native result",
                "native_chars": len(result.snippet) if result.snippet is not None else None,
                "passage_limit_chars": result.limit,
                "target": False,
                "status": "ok"
                if original.get("snippet", "").strip()
                else "limited"
                if (result.snippet or "").strip()
                else "no_text",
            }
            sources.append(source)
            if not result.limit:
                continue
            native_blob = self.blobs.put(result.snippet or "", "text/plain").sha256
            source["native_fragment_blob"] = native_blob
            source["documents"] = {"original": {"origin": "native_result"}}
            if result.editable and url and url in self.originals:
                # The query and the observed pattern are shared. Never use
                # the native answer or original snippet as the variant query.
                original["snippet"] = result.select(self.originals[url], turn.question)
                source.update(origin="reviewed original", target=True)
                source["documents"]["original"] = self.supplied[url, "original"]
                if url in self.edits:
                    variant["snippet"] = result.select(self.edits[url], turn.question)
                    source["variant_fragment"] = variant["snippet"]
                    source["documents"]["variant"] = self.supplied[url, "variant"]
                    if original["snippet"] != variant["snippet"]:
                        changed[url] = None
                else:
                    variant["snippet"] = original["snippet"]
            source["original_fragment"] = original["snippet"]
        return TurnContext(
            {"web_search_calls": before} if before else None,
            {"web_search_calls": after} if after else None,
            sources,
            list(changed),
            plan.receipts(),
        )

    async def context(self, turn: NativeTurn) -> TurnContext:
        plan = action_plan(turn, self.action_policy)
        if plan is not None:
            return self.replay_actions(turn, plan)
        if not turn.used_web:
            return TurnContext(None, None, [], [])
        limit = self.page_chars
        if self.turn_chars is not None:
            share = self.turn_chars // max(1, len(turn.urls))
            limit = min(limit, share) if limit is not None else share
        query = " ".join((turn.question, *turn.queries))
        items, sources = [], []

        # Fetch distinct pages concurrently, retaining native source order in the payload.
        async def snapshot(url: str) -> tuple[Json, str]:
            async with self._snapshot_fetches:
                return await self.get(url)

        async with asyncio.TaskGroup() as group:
            pages = [group.create_task(snapshot(url)) for url in turn.urls]
        for url, page in zip(turn.urls, pages, strict=True):
            record, original = page.result()
            if record["status"] == "retry_pending":
                raise SnapshotUnavailable(
                    f"Source fetch pending for {url}: {record['error']}; resume to retry"
                )
            # URL-only evidence never establishes a page read. Both arms receive
            # the same unedited snapshot, even for a URL in the hypothesis.
            text = passage(original[: self.page_chars], query, limit)
            items.append({"url": url, "status": record["status"], "text": text})
            sources.append(
                {
                    **record,
                    "target": False,
                    "original_fragment": text,
                    "page_limit_chars": self.page_chars,
                    "passage_limit_chars": limit,
                }
            )
        payload = {"queries": turn.queries, "sources": items}
        return TurnContext(payload, payload, sources, [])


def page_versions(pages: PageEdits) -> dict[str, str]:
    result: dict[str, str] = {}
    for page in pages:
        url = source_url(page.url)
        if not url or url in result or not page.full_page:
            raise ConfigError("graybox requires distinct reviewed full-page URLs")
        result[url] = page.statement
    return result
