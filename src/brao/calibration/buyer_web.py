"""Observed web evidence for a buyer reply. All reads use already saved attempts."""

from __future__ import annotations

import fnmatch
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from sqlalchemy import Connection, select

from brao.answer.markdown import page_prose, reply_links
from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.graybox_documents import source_url
from brao.calibration.levels import error_probability
from brao.calibration.page_reads import READS, claude_documents
from brao.domains import host, registrable_domain
from brao.redact import redact
from brao.runners.blackbox.activity import parse_activity
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.vendors.match import VendorMatcher
from brao.web.urls import page_url

Json = dict[str, Any]

SIGNALS = {
    "searched": "Search attempted",
    "query": "Company named in a search query",
    "source": "Company URL among search sources",
    "requested": "Company page requested",
    "returned": "Company page returned",
    "linked": "Company URL in the answer",
    "external_mention": "Company mentioned on third-party pages",
    "external_link": "Company URL on third-party pages",
}


def web_signal_labels(provider: str | None, box: str | None) -> dict[str, str]:
    """Events observable with the selected recording adapter, even when a reply lacks a trace."""
    labels = dict(SIGNALS)
    if box == "wb":
        labels["source"] = "Company site in returned search results"
        labels["returned"] = "Readable company page returned"
    elif box == "bb" and provider in ("openai", "anthropic", "google"):
        labels["source"] = "Company site among reported search sources"
        labels["returned"] = "Company page retrieval reported by provider"
        labels["linked"] = "Company URL cited in the answer"
        if provider == "openai":
            del labels["returned"]  # open_page records a request, without a delivery receipt.
        elif provider == "google":
            del labels["source"]  # Search calls expose queries. Answer citations are separate.
    else:
        return {}
    if box != "bb" or provider not in ("openai", "anthropic"):
        del labels["external_mention"], labels["external_link"]
    return labels


def visible_web_summary(rows: list[Json], groups: list[Json]) -> list[Json]:
    """Keep summary counts aligned with the actual recording adapter for each arm."""
    metrics = {(g.get("provider"), g.get("arm")): g["web_metrics"] for g in groups}
    summary = []
    for row in rows:
        allowed = metrics.get((row.get("provider"), row.get("arm")))
        if allowed is not None:
            counts = {key: value for key, value in row["counts"].items() if key in allowed}
            summary.append({**row, "counts": counts})
    return summary


def _json_blob(blobs: BlobStore, key: str | None) -> Any:
    if (
        not isinstance(key, str)
        or len(key) != 64
        or any(ch not in "0123456789abcdef" for ch in key)
    ):
        return None
    content = blobs.available_text(key)
    if content is None:
        return None
    try:
        return json.loads(content)
    except ValueError:
        return None


def _observed(hit: bool, complete: bool) -> bool | None:
    if hit:
        return True
    return False if complete else None


def _web_result(result: Any) -> Json:
    # Keep one slot per result, even if only an image or an untitled URL was
    # reported. Opaque provider data and media payloads stay in the private blob.
    if not isinstance(result, dict):
        return {}
    row: Json = {
        key: redact(value) for key in ("type", "title") if isinstance(value := result.get(key), str)
    }
    url, snippet = result.get("url"), result.get("snippet")
    if isinstance(url, str) and page_url(url):
        row["url"] = redact(url)  # Keep the original URL, including its query and fragment.
    if result.get("type") in (None, "text_result") and isinstance(snippet, str):
        row["snippet"] = redact(snippet)
        row["snippet_chars"] = len(row["snippet"])
    return row


def _openai_web_calls(raw: Any, run: Json) -> list[Json] | None:
    """Keep ordered action results separate from URL counts, even for repeated URLs."""
    if not isinstance(raw, list) or not raw:
        return None
    items = []
    for response in raw:
        if not isinstance(response, dict) or not isinstance(response.get("output"), list):
            return None
        for item in response["output"]:
            if not isinstance(item, dict):
                return None
            if item.get("type") == "web_search_call":
                items.append(item)
    if "web_search_call.results" not in (run.get("response_include") or ()) and not any(
        "results" in item for item in items
    ):
        return None  # The archive predates capture. Do not invent an empty trace.
    return [openai_web_call(item) for item in items]


def openai_web_call(item: Json) -> Json:
    """Whitelist the same fields for native capture and replay of portable reports."""
    # A failed call can have no classified action. Keep the other results
    # even when activity counts cannot be reconstructed for the reply.
    action = item["action"] if isinstance(item.get("action"), dict) else {}
    public: Json = {
        key: redact(value)
        for key in ("type", "query", "pattern")
        if isinstance(value := action.get(key), str)
    }
    if isinstance(url := action.get("url"), str) and page_url(url):
        public["url"] = redact(url)
    if isinstance(action.get("queries"), list):
        public["queries"] = [redact(q) for q in action["queries"] if isinstance(q, str)]
    if isinstance(action.get("sources"), list):
        public["sources"] = [_web_result(row) for row in action["sources"]]
    status = item.get("status")
    call: Json = {
        "action": public,
        "status": redact(status) if isinstance(status, str) else None,
    }
    # A source can lack a snippet. Never zip the two lists or join them by
    # position. In particular open_page and find_in_page need no sources.
    if "results" in item:
        results = item["results"]
        call["results"] = (
            [_web_result(row) for row in results] if isinstance(results, list) else None
        )
    return call


def _search_batches(provider: str, raw: list[Json]) -> list[Json]:
    """Keep URLs at the call level when a provider batches several queries."""
    batches: list[Json] = []
    if provider == "openai":
        for resp in raw:
            for item in resp["output"]:
                action = item.get("action") or {}
                if action.get("type") != "search":
                    continue
                queries = [action.get("query"), *(action.get("queries") or [])]
                batches.append(
                    {
                        "queries": list(
                            dict.fromkeys(q for q in queries if isinstance(q, str) and q)
                        ),
                        "urls": action.get("sources"),
                        "status": item.get("status"),
                    }
                )
    elif provider == "anthropic":
        blocks = [block for resp in raw for block in resp["content"]]
        results = {
            b.get("tool_use_id"): b.get("content")
            for b in blocks
            if b.get("type") == "web_search_tool_result" and b.get("tool_use_id")
        }
        for block in blocks:
            if block.get("type") == "server_tool_use" and block.get("name") == "web_search":
                content = results.get(block.get("id"))
                query = (block.get("input") or {}).get("query")
                batches.append(
                    {
                        "queries": [query] if isinstance(query, str) and query else [],
                        "urls": content if isinstance(content, list) else None,
                        "status": "completed" if isinstance(content, list) else "unavailable",
                    }
                )
    elif provider == "google":
        for resp in raw:
            for step in resp["steps"]:
                if step.get("type") == "google_search_call":
                    batches.append(
                        {
                            "queries": (step.get("arguments") or {}).get("queries") or [],
                            "urls": None,
                            "status": "query_reported",
                        }
                    )
    return batches


def _native_returns_complete(provider: str, raw: list[Json], fetches: int) -> bool:
    if provider == "google":
        retrievals = [
            item
            for resp in raw
            for step in resp["steps"]
            if step.get("type") == "url_context_result"
            for item in step.get("result") or []
        ]
        return len(retrievals) == fetches and all(
            r.get("status") and r.get("url") for r in retrievals
        )
    if provider == "anthropic":
        blocks = [b for resp in raw for b in resp["content"]]
        calls = {
            b.get("id")
            for b in blocks
            if b.get("type") == "server_tool_use" and b.get("name") == "web_fetch"
        }
        results = {
            b.get("tool_use_id")
            for b in blocks
            if b.get("type") == "web_fetch_tool_result"
            and isinstance(b.get("content"), dict)
            and (b["content"].get("url") or b["content"].get("error_code"))
        }
        return None not in calls and calls <= results
    # OpenAI result snippets do not certify retrieval of the complete document.
    return False


def _client_pages(raw: list[Json], reads: list[Json]) -> tuple[list[Json], list[Json], bool]:
    """Client web_fetch has a local receipt, never a server web_fetch_tool_result."""
    requests = [
        b
        for response in raw
        for b in response["content"]
        if b.get("type") == "tool_use" and b.get("name") in {"web_fetch", "read_page"}
    ]
    pages = []
    actions = []
    receipts = {r.get("tool_use_id"): r for r in reads}
    complete = len(receipts) == len(reads) and None not in receipts
    for request in requests:
        args = request.get("input")
        url = args.get("url") if isinstance(args, dict) else None
        url = redact(url) if isinstance(url, str) else ""
        actions.append({"kind": "fetch", "url": url})
        receipt = receipts.pop(request.get("id"), None)
        requested = source_url(url)
        if (
            not receipt
            or not receipt.get("status")
            or not requested
            or source_url(receipt.get("url") or "") != requested
        ):
            complete = False
            continue
        if (
            receipt["status"] == "ok"
            and receipt.get("returned", True)
            and receipt.get("returned_chars", 1)
        ):
            destination = source_url(receipt.get("final_url") or receipt["url"])
            if not destination:
                complete = False
                continue
            pages.append({"url": destination})
    return actions, pages, complete and not receipts


def _page_evidence(
    raw: list[Json],
    provider: str,
    returned: list[Json],
    calls: list[Json] | None,
    actions: list[Json],
    complete: bool,
    reads: list[Json],
    blobs: BlobStore,
    matcher: VendorMatcher,
    company: str,
) -> Json:
    """Inspect only attributed page text. Search results and the reply are separate events."""
    pages: list[tuple[str, str | None]] = []
    if provider == "openai":
        # Offline attribution uses page identity, independent of fetcher URL policy.
        if calls is None:
            pages.extend((a.get("url") or "", None) for a in actions if a.get("kind") in READS)
        for call in calls or ():
            action = call["action"]
            if action.get("type") not in READS:
                continue
            url = page_url(action.get("url") or "")
            matching = [
                r for r in call.get("results") or () if url and page_url(r.get("url") or "") == url
            ]
            if not matching or call.get("status") != "completed":
                pages.append((url or "", None))
            else:
                pages.extend((url or "", r.get("snippet")) for r in matching)
    elif provider == "anthropic":
        for resp in raw:
            if not isinstance(resp, dict) or not isinstance(resp.get("content"), list):
                complete = False
                continue
            for block in resp["content"]:
                if not isinstance(block, dict) or block.get("type") != "web_fetch_tool_result":
                    continue
                result = block.get("content")
                if not isinstance(result, dict):
                    complete = False
                    continue
                if result.get("error_code"):
                    continue
                content = result.get("content")
                source = content.get("source") if isinstance(content, dict) else None
                text = (
                    source.get("data")
                    if isinstance(source, dict) and source.get("type") == "text"
                    else None
                )
                url = result.get("url")
                pages.append(
                    (
                        redact(url) if isinstance(url, str) else "",
                        text if isinstance(text, str) else None,
                    )
                )
        seen = {page_url(url) for url, _ in pages}
        complete &= all(page_url(r["url"]) in seen for r in returned)
        for receipt in reads:
            if receipt.get("status") != "ok":
                continue
            key = receipt.get("variant_fragment_blob") or receipt.get("original_fragment_blob")
            pages.append(
                (
                    receipt.get("final_url") or receipt.get("url") or "",
                    blobs.available_text(key) if key else None,
                )
            )
    else:
        return {}

    vendor = next(v for v in matcher.registry.vendors if v.id == company)
    # A different product page on the seller's domain is still first party.
    hosts = [
        *vendor.domains,
        *(pattern.split("/", 1)[0].removeprefix("*.") for pattern in vendor.url_patterns),
    ]
    roots: set[str] = set()
    for domain in hosts:
        if "*" not in domain and (root := registrable_domain("https://" + domain)):
            roots.add(root)
    links: list[Json] = []
    evidence: list[Json] = []
    inspected = complete
    third_party_known = complete and bool(hosts)
    for src, text in pages:
        url = page_url(src)
        if not url:
            inspected = third_party_known = False
            continue
        third_party = (
            bool(hosts)
            and registrable_domain(url) not in roots
            and not any(
                fnmatch.fnmatchcase(name or "", pattern)
                for name in (host(url), registrable_domain(url))
                for pattern in hosts
            )
            and matcher.match_url(url) != company
        )
        if not text or not text.strip():
            inspected = False
            if third_party:
                third_party_known = False
            continue
        destinations = []
        for target in reply_links(text):
            if (destination := page_url(redact(target))) and destination != url:
                links.append({"from_url": url, "url": destination})
                if third_party and matcher.match_url(destination) == company:
                    destinations.append(destination)
        if third_party:
            # Keep visible link labels, never infer a mention from a URL slug.
            mention = matcher.mentions_company(page_prose(text), company)
            if mention or destinations:
                evidence.append({"url": url, "mention": mention, "links": destinations})
    return {
        "external_links": links,
        "external_complete": inspected,
        "third_party_pages": evidence,
        "external_mention": _observed(any(r["mention"] for r in evidence), third_party_known),
        "external_link": _observed(any(r["links"] for r in evidence), third_party_known),
    }


def _native(
    provider: str,
    events: dict[str, list[Json]],
    urls: dict[str, list[Json]],
    blobs: BlobStore,
    matcher: VendorMatcher,
    company: str,
) -> Json:
    run = next(iter(events["bb.run"] or events["graybox.run"]), {})
    raw = _json_blob(blobs, run.get("raw_blob"))
    reads: list[Json] = []
    # Claude graybox appends local reader receipts after the API responses.
    # It is not a provider response and would invalidate the entire search trace.
    if (
        provider == "anthropic"
        and isinstance(raw, list)
        and raw
        and isinstance(raw[-1], dict)
        and "brao_page_reads" in raw[-1]
    ):
        reads = raw[-1]["brao_page_reads"]
        raw = raw[:-1]
    activity = parse_activity(provider, raw)
    actions = events["bb.action"] or events["graybox.action"]
    actions_complete = bool(activity is not None and run.get("actions") == len(actions))
    links_complete = activity is not None and run.get("citations") == sum(map(len, urls.values()))
    if activity and activity.answer_urls:
        stored = {row["url"] for row in urls["answer"]}
        urls["answer"] = [
            *urls["answer"],
            *(
                {"url": url, "basis": "provider_annotation"}
                for url in activity.answer_urls
                if url not in stored
            ),
        ]
    searched = any(a.get("kind") == "search" for a in actions) or bool(
        activity and activity.searched
    )
    batches = _search_batches(provider, raw) if activity else []
    source_complete = bool(
        activity
        and links_complete
        and (
            not searched
            or (
                batches
                and all(b["status"] == "completed" and isinstance(b["urls"], list) for b in batches)
            )
        )
    )
    returns_complete = bool(
        activity
        and links_complete
        and _native_returns_complete(provider, raw, activity.fetch_calls)
    )
    returned = urls["fetched"] if provider in ("google", "anthropic") else []
    if provider == "anthropic" and activity:
        attempts, local_pages, matched = _client_pages(raw, reads)
        actions = [*actions, *attempts]
        returned = [*returned, *local_pages]
        returns_complete &= matched
    calls = _openai_web_calls(raw, run) if provider == "openai" else None
    external = (
        _page_evidence(
            raw,
            provider,
            urls["fetched"],
            calls,
            actions,
            returns_complete if provider == "anthropic" else actions_complete,
            reads,
            blobs,
            matcher,
            company,
        )
        if isinstance(raw, list)
        else {}
    )
    queries = [a for a in actions if a.get("kind") == "search"]
    page_actions = [a for a in actions if a.get("kind") in ("open_page", "find_in_page", "fetch")]
    return {
        "actions": actions,
        "batches": batches,
        "native_documents": claude_documents(raw, run["raw_blob"])
        if provider == "anthropic" and activity
        else None,
        "web_search_calls": calls,
        "searched": _observed(searched, actions_complete),
        "query_complete": actions_complete
        and (not searched or (bool(queries) and all(a.get("query") for a in queries))),
        "source_complete": source_complete,
        "requested_complete": actions_complete
        and all(host(a.get("url") or "") for a in page_actions),
        "returned_complete": returns_complete,
        **external,
        "linked_complete": links_complete,
        "returned_urls": returned,
        "errors": activity.tool_errors if activity else {},
        "return_basis": "readable_text"
        if reads
        else "provider_retrieval"
        if provider in ("google", "anthropic")
        else "unavailable",
    }


def _web_error(receipt: Json, blobs: BlobStore) -> str | None:
    message = receipt.get("error")
    if receipt.get("http_status") and message:
        body = _json_blob(blobs, receipt.get("raw_blob"))
        if isinstance(body, dict) and isinstance(body.get("message"), str):
            return f"{message} · {body['message'][:240]}"
    return str(message) if message else None


def web_failure(event: Json, blobs: BlobStore, receipt: Json | None = None) -> Json:
    """Explain a failed WB tool call even if no final answer was recorded."""
    if receipt is None:
        saved = _json_blob(blobs, event.get("evidence_blob"))
        receipt = saved if isinstance(saved, dict) else {}
    status = event.get("status")
    audits = receipt.get("robots") or []
    if status in ("robots_disallowed", "robots_unknown") and audits:
        audit = audits[-1]
        code = audit.get("robots_status")
        return {
            "error_stage": "robots",
            "http_status": code,
            "error_url": audit.get("robots_url"),
            "error": audit.get("robots_error")
            or (f"robots.txt HTTP {code}" if status == "robots_unknown" and code else status),
        }
    return {
        "error": _web_error(receipt, blobs) or status or "unknown",
        "error_stage": event.get("tool"),
        "http_status": receipt.get("http_status"),
        "error_url": event.get("value") if event.get("tool") == "fetch" else None,
    }


def _whitebox(events: dict[str, list[Json]], blobs: BlobStore) -> Json:
    result = next(iter(events["wb.result"]), {})
    transcript = _json_blob(blobs, result.get("transcript_blob"))
    actions: list[Json] = []
    batches: list[Json] = []
    errors: Counter[str] = Counter()
    complete_sources = complete_returns = True
    expected = (
        Counter(
            (call.get("function") or {}).get("name")
            for msg in transcript or []
            if isinstance(msg, dict) and msg.get("role") == "assistant"
            for call in msg.get("tool_calls") or []
            if isinstance(call, dict)
        )
        if isinstance(transcript, list)
        else Counter()
    )
    for event in sorted(events["wb.web"], key=lambda e: e.get("position", 0)):
        tool, status = event.get("tool"), event.get("status")
        receipt = _json_blob(blobs, event.get("evidence_blob"))
        receipt = receipt if isinstance(receipt, dict) else {}
        action = {"kind": tool, "status": status, "replayed": event.get("replayed", False)}
        if tool == "search":
            action["query"] = event.get("value")
            batches.append(
                {
                    "queries": [action["query"]] if action["query"] else [],
                    "urls": receipt.get("hits") if status in ("ok", "empty") else None,
                    "status": status,
                }
            )
            complete_sources &= status in ("ok", "empty") and isinstance(receipt.get("hits"), list)
        elif tool == "fetch":
            action["url"] = event.get("value")
            action["final_url"] = receipt.get("final_url")
            action["robots"] = [
                {
                    k: audit[k]
                    for k in (
                        "robots_url",
                        "robots_status",
                        "robots_error",
                        "fetched_at",
                        "cache_hit",
                        "cache_ttl_s",
                    )
                    if k in audit
                }
                for audit in receipt.get("robots") or []
            ]
            # Missing delivery evidence leaves the returned-page signal unknown.
            if status == "ok" and not (receipt.get("received_chars") and receipt.get("final_url")):
                complete_returns = False
            if status == "ok" and receipt.get("received_chars") and receipt.get("final_url"):
                action["returned_url"] = receipt["final_url"]
        if status not in ("ok", "empty"):
            action.update(web_failure(event, blobs, receipt))
            errors[str(action["error"])] += 1
        actions.append(action)
    seen = Counter(a["kind"] for a in actions)
    search_complete = isinstance(transcript, list) and expected["search"] == seen["search"]
    fetch_complete = isinstance(transcript, list) and expected["fetch"] == seen["fetch"]
    return {
        "actions": actions,
        "batches": batches,
        "searched": _observed(bool(seen["search"]), search_complete),
        "query_complete": search_complete,
        "source_complete": search_complete and complete_sources,
        "requested_complete": fetch_complete,
        "returned_complete": fetch_complete and complete_returns,
        "linked_complete": bool(result),
        "returned_urls": [{"url": a["returned_url"]} for a in actions if a.get("returned_url")],
        "return_basis": "readable_text",
        "errors": dict(errors),
    }


def reply_evidence(
    provider: str,
    box: str,
    events: dict[str, list[Json]],
    urls: dict[str, list[Json]],
    blobs: BlobStore,
    matcher: VendorMatcher,
    company: str,
    text: str | None = None,
) -> Json:
    events, urls = defaultdict(list, events), defaultdict(list, urls)
    data = (
        _whitebox(events, blobs)
        if box == "wb"
        else _native(provider, events, urls, blobs, matcher, company)
    )
    vendor = next(v for v in matcher.registry.vendors if v.id == company)
    has_domains = bool(vendor.domains or vendor.url_patterns)

    def own(url: Any) -> bool:
        return isinstance(url, str) and matcher.match_url(url) == company

    def mark(rows: list[Json]) -> list[Json]:
        return [dict(r, company=own(r["url"])) for r in rows]

    actions = data["actions"]
    queries = [a["query"] for a in actions if a.get("kind") == "search" and a.get("query")]
    for a in actions:
        if a.get("url"):
            a["company"] = own(a["url"])
    sources, returned, linked = (
        mark(urls["search_result"]),
        mark(data["returned_urls"]),
        mark(urls["answer"]),
    )
    source_index = {s["url"]: i for i, s in enumerate(sources)}
    searches = []
    for batch in data["batches"]:
        indices: list[int] | None = None
        if isinstance(batch["urls"], list):
            indices = []
            for source in batch["urls"]:
                url = source.get("url") if isinstance(source, dict) else None
                if not isinstance(url, str) or not url:
                    continue
                if url not in source_index:
                    source_index[url] = len(sources)
                    sources.append({"url": url, "title": source.get("title"), "company": own(url)})
                indices.append(source_index[url])
        searches.append(
            {"queries": batch["queries"], "source_indices": indices, "status": batch["status"]}
        )
    signals = {
        "searched": data["searched"],
        "query": _observed(
            any(company in matcher.mentions(q) for q in queries), data["query_complete"]
        ),
        "source": _observed(
            any(r["company"] for r in sources), has_domains and data["source_complete"]
        ),
        "requested": _observed(
            any(
                a.get("company")
                for a in actions
                if a.get("kind") in ("open_page", "find_in_page", "fetch")
            ),
            has_domains and data["requested_complete"],
        ),
        "returned": _observed(
            any(r["company"] for r in returned), has_domains and data["returned_complete"]
        ),
        "linked": _observed(
            any(r["company"] for r in linked), has_domains and data["linked_complete"]
        ),
    }
    if provider in ("anthropic", "openai") and box != "wb":
        signals.update(
            external_mention=data.get("external_mention"), external_link=data.get("external_link")
        )
    if text is not None:
        recorded = {r["url"] for r in linked}
        linked.extend(
            mark(
                [
                    {"url": url, "basis": "reply_text"}
                    for url in reply_links(text)
                    if url not in recorded
                ]
            )
        )
    return {
        "signals": signals,
        "complete": {
            "answer_links": data["linked_complete"],
            "sources": data["source_complete"]
            and ("source" in web_signal_labels(provider, box) or box == "graybox"),
            "query": data["query_complete"],
            "requested": data["requested_complete"],
            "returned": data["returned_complete"],
            "external_links": data.get("external_complete", False),
        },
        "search_calls": searches,
        **(
            {"web_search_calls": data["web_search_calls"]}
            if data.get("web_search_calls") is not None
            else {}
        ),
        "actions": actions,
        "sources": sources,
        "returned_pages": returned,
        **({"native_documents": data["native_documents"]} if data.get("native_documents") else {}),
        "external_links": data.get("external_links", []),
        **(
            {"third_party_pages": data["third_party_pages"]}
            if data.get("third_party_pages")
            else {}
        ),
        "answer_links": linked,
        "return_basis": data["return_basis"],
        "errors": data["errors"],
    }


def read_web_evidence(
    conn: Connection,
    blobs: BlobStore,
    matcher: VendorMatcher,
    company: str,
    answers: dict[str, str],
) -> dict[str, Json]:
    keys = sorted(answers)
    evidence = {}
    for start in range(0, len(keys), 400):
        batch = keys[start : start + 400]
        events: dict[str, dict[str, list[Json]]] = defaultdict(lambda: defaultdict(list))
        urls: dict[str, dict[str, list[Json]]] = defaultdict(lambda: defaultdict(list))
        for key, name, attrs in conn.execute(
            select(t.events.c.run_key, t.events.c.name, t.events.c.attributes)
            .join(
                t.runs,
                (t.events.c.run_key == t.runs.c.run_key) & (t.events.c.attempt == t.runs.c.attempt),
            )
            .where(
                t.events.c.run_key.in_(batch),
                t.events.c.name.in_(
                    ("bb.run", "bb.action", "graybox.run", "graybox.action", "wb.result", "wb.web")
                ),
            )
            .order_by(t.events.c.start, t.events.c.span_id)
        ):
            events[key][name].append(attrs)
        for key, kind, url, title in conn.execute(
            select(
                t.citations.c.run_key, t.citations.c.kind, t.citations.c.url, t.citations.c.title
            )
            .where(t.citations.c.run_key.in_(batch))
            .order_by(t.citations.c.run_key, t.citations.c.idx)
        ):
            urls[key][kind].append({"url": url, "title": title})
        for key, provider, box, blob in conn.execute(
            select(
                t.runs.c.run_key, t.runs.c.provider, t.runs.c.harness, t.runs.c.answer_blob
            ).where(t.runs.c.run_key.in_(batch), t.runs.c.status == "done")
        ):
            if blob != answers[key]:
                continue
            evidence[key] = reply_evidence(
                provider,
                box,
                events[key],
                urls[key],
                blobs,
                matcher,
                company,
                blobs.available_text(blob),
            )
    return evidence


def web_counts(
    keys: Iterable[str], evidence: dict[str, Json], confidence: float | None = None
) -> Json:
    """Count each answer once. Missing traces can take either value in row intervals."""
    unique = set(keys)
    result = {}
    for signal in SIGNALS:
        states = [evidence.get(k, {}).get("signals", {}).get(signal) for k in unique]
        yes, unknown = states.count(True), states.count(None)
        known = len(states) - unknown
        row: Json = {"yes": yes, "known": known, "unknown": unknown}
        if known and confidence is not None:
            alpha = error_probability(confidence)
            lo = binary_interval_pct(yes, len(states), alpha)
            hi = binary_interval_pct(yes + unknown, len(states), alpha)
            assert lo is not None
            assert hi is not None
            row["interval_pct"] = [lo[0], hi[1]]
        result[signal] = row
    return result


def count_label(row: Json) -> str:
    measured = f"{row['yes']}/{row['known']}" if row["known"] else "No data"
    return measured + (f" ({row['unknown']} unknown)" if row["unknown"] else "")
