"""Per-reply, URL-specific events from the evidence saved with a buyer report."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from brao.answer.markdown import reply_links, trim_url_token
from brao.calibration.graybox_format import replies
from brao.config.hashing import sha256_hex
from brao.web.urls import page_url

Record = dict[str, Any]
EVENTS = ("query", "source", "requested", "returned", "external_link", "linked")
_EMPTY_FRAGMENT = sha256_hex("")
_REQUESTS = {"open_page", "find_in_page", "fetch"}
# Separate host-only queries (including site:domain) from explicit page URLs.
# A query about /pricing must not become a query about every page on the site.
_QUERY_TARGET = re.compile(
    r"(?<![\w.@-])(?:https?://)?(?:[\w-]+\.)+(?:[^\W\d_]{2,63}|xn--[a-z0-9-]{1,59})(?::\d+)?"
    r"""(?:[/?#][^\s<>"'\[\]{}]*)?(?![\w-]|\.\w)""",
    re.IGNORECASE,
)


@dataclass
class Events:
    hits: dict[str, set[str]] = field(default_factory=lambda: {k: set() for k in EVENTS})
    complete: set[str] = field(default_factory=set)
    domains: set[tuple[str, int | None]] = field(default_factory=set)
    # Older replays saved a union of search and open URLs, without their origins.
    unattributed: set[str] = field(default_factory=set)

    def urls(self) -> set[str]:
        return self.unattributed.union(*self.hits.values())

    def record(self, name: str, values: Iterable[str | None], complete: bool) -> None:
        for value in values:
            if url := page_url(value or ""):
                self.hits[name].add(url)
            else:
                complete = False
        if complete:
            self.complete.add(name)

    def search(self, queries: Iterable[str], complete: bool) -> None:
        for query in queries:
            if not query:
                complete = False
                continue
            for match in _QUERY_TARGET.finditer(query):
                token = trim_url_token(match.group())
                if any(ch in token for ch in "/?#"):
                    url = page_url(token if "://" in token else "https://" + token)
                    if url:
                        self.hits["query"].add(url)
                else:
                    # Keep an explicit www subdomain and port. A site:www.example.org
                    # query is narrower than a search across all of example.org.
                    address = urlsplit("https://" + token)
                    try:
                        if address.hostname:
                            self.domains.add((address.hostname, address.port))
                    except ValueError:
                        complete = False
        if complete:
            self.complete.add("query")


def _links(events: Events, web: Record, text: str | None) -> None:
    entries = web.get("answer_links", [])
    complete = web.get("complete", {}).get("answer_links", False)
    events.record("linked", (link.get("url") for link in entries), complete)
    if not complete and text:
        # Even without a complete provider annotation list, a literal link is evidence.
        events.record("linked", reply_links(text), False)


def trace_complete(web: Record, key: str) -> bool:
    # Old reports recorded a seller-level positive even on a partial trace.
    # Only a measured negative proves other URLs could also have been ruled out.
    return web.get("complete", {}).get(key, web.get("signals", {}).get(key) is False) is True


def native_events(web: Record, text: str | None = None) -> Events:
    events = Events()
    # Keep result-only URLs visible in the URL inventory. A snippet alone
    # does not establish a page read or membership in action.sources.
    events.unattributed.update(
        url
        for call in web.get("web_search_calls") or ()
        for row in call.get("results") or ()
        if (url := page_url(row.get("url") or ""))
    )
    complete = web.get("complete", {})
    actions = web.get("actions", [])
    queries = [q for call in web.get("search_calls", []) for q in call.get("queries", [])]
    queries.extend(a.get("query") for a in actions if a.get("kind") == "search")
    events.search(queries, trace_complete(web, "query"))
    events.record(
        "source", (r.get("url") for r in web.get("sources", [])), complete.get("sources", False)
    )
    events.record(
        "requested",
        (a.get("url") for a in actions if a.get("kind") in _REQUESTS),
        trace_complete(web, "requested"),
    )
    events.record(
        "returned",
        (r.get("url") for r in web.get("returned_pages", [])),
        trace_complete(web, "returned"),
    )
    events.record(
        "external_link",
        (
            r.get("url") if page_url(r.get("from_url") or "") else None
            for r in web.get("external_links", [])
            if not r.get("url") or page_url(r["url"]) != page_url(r.get("from_url") or "")
        ),
        complete.get("external_links", False),
    )
    _links(events, web, text)
    return events


def _passages(
    events: Events,
    pages: list[Record],
    side: str,
    texts: Record,
    link_cache: dict[str, list[str]],
    *,
    complete: bool,
) -> None:
    received = set()
    links = set()
    for page in pages:
        original = page_url(page.get("url") or "")
        url = page_url(page.get("final_url") or "") or original
        if not url or not page.get("status"):
            complete = False
            continue
        if page["status"] != "ok":
            continue
        # An unedited page is shared. Never inspect A's copy when B has an edit.
        blob = page.get("variant_fragment_blob") if side == "b" else None
        if not blob and not (
            side == "b" and (page.get("changed") or (page.get("target") and "arm" not in page))
        ):
            blob = page.get("original_fragment_blob")
        # Older exporters used "" for a missing blob. A legitimately empty
        # saved passage has the SHA-256 digest of the empty string.
        if not blob or texts.get(blob) is None or (texts[blob] == "" and blob != _EMPTY_FRAGMENT):
            complete = False
            continue
        if text := texts[blob]:
            received.add(url)
            if blob not in link_cache:
                link_cache[blob] = reply_links(text)
            for raw in link_cache[blob]:
                if (link := page_url(raw)) and link not in (original, url):
                    links.add(link)
    events.record("returned", received, complete)
    events.record("external_link", links, complete)


def paired_events(
    data: Record, turn: Record, side: str, *, replayed: bool, link_cache: dict[str, list[str]]
) -> Events:
    entries = replies(turn)
    receipt = entries.get(side, {})
    web = data["web"].get(receipt.get("run_key"), {})
    text = data["texts"].get(receipt.get("answer_blob"))
    if side == "blackbox":
        events = native_events(web, text)
    elif not receipt.get("answer_blob"):
        return Events()
    else:
        events = Events()
        _links(events, web, text)
        pages = []
        pages_known = "sources" in turn
        for page in turn.get("sources", []):
            owner = page.get("box", page.get("arm"))
            if not replayed and side in ("a", "b") and owner not in ("a", "b"):
                # Only OpenAI shares one page list for both variants. A
                # Claude read without its arm cannot be attributed safely.
                pages_known = False
            elif owner in (None, side):
                pages.append(page)
        events.unattributed.update(
            url for page in pages if (url := page_url(page.get("url") or ""))
        )
        if replayed:
            if turn.get("replay_mode") == "native_results":
                # A recorded search snippet is not an opened page. An absent
                # result also gives no evidence of what a read returned.
                pages = [p for p in pages if p.get("action") in ("open_page", "find_in_page")]
                for entry in turn.get("replayed_actions", ()):
                    if entry["action"].get("type") in ("open_page", "find_in_page") and (
                        entry.get("results_state") != "present"
                        or entry.get("status") != "completed"
                    ):
                        pages_known = False
                if any(p.get("status") in ("limited", "no_text") for p in pages):
                    pages_known = False
            # OpenAI receives a fixed set of passages, without a model page-request tool.
            search = turn.get("replayed_search")
            if search is not None:
                events.search(search["queries"], search["query_complete"])
                events.record("source", search["source_urls"], search["sources_complete"])
            else:
                original = data["web"].get(entries.get("blackbox", {}).get("run_key"), {})
                if original:
                    original_events = native_events(original)
                    events.domains = original_events.domains
                    for key in ("source", "query"):
                        events.record(
                            key, original_events.hits[key], key in original_events.complete
                        )
        else:
            # Claude searches separately in each replay. brao supplies only
            # web_fetch. The provider search trace and the read receipts are distinct.
            complete = web.get("complete", {})
            events.search(
                receipt.get("search_queries", []),
                complete.get("query", "search_queries" in receipt),
            )
            events.record(
                "source",
                receipt.get("search_sources", []),
                complete.get("sources", "search_sources" in receipt),
            )
            events.record("requested", (p.get("url") for p in pages), pages_known)
        if pages_known or pages:
            _passages(events, pages, side, data["texts"], link_cache, complete=pages_known)
    if side == "blackbox" or replayed:
        events.unattributed.update(
            url for value in turn.get("native_urls", []) if (url := page_url(value))
        )
    return events


def document_url(url: str) -> str:
    """The paired v2 reports canonicalize path encoding, even for search events."""
    from brao.calibration.graybox_documents import source_url

    return source_url(url) or url


def source_grade(
    events: Events, event: str, pages: list[str], *, documents: bool = False
) -> Record:
    """A positive can be known even when other web events are missing."""

    def key(url: str) -> str | None:
        normalized = page_url(url)
        return document_url(normalized) if normalized and documents else normalized

    expected = {key(page) for page in pages} - {None}
    matches = sorted(url for url in events.hits[event] if key(url) in expected)
    if matches:
        return {"status": "match", "matched_urls": matches}
    if event not in events.complete:
        return {"status": "technical_unknown", "reason": f"incomplete_{event}"}
    return {"status": "mismatch", "reason": f"no_matching_{event}"}
