"""One page read per native result slot or Claude fetch, scoped to a single turn."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from brao.calibration.graybox_documents import source_url
from brao.calibration.graybox_format import replies
from brao.config.hashing import sha256_hex
from brao.redact import redact
from brao.storage.blobs import BlobStore

Record = dict[str, Any]
READS = ("open_page", "find_in_page")


def _url(value: str) -> str | None:
    return source_url(redact(value)) if isinstance(value, str) else None


def claude_documents(raw: list[Record], response_blob: str) -> list[Record]:
    """Keep the text private. An encrypted search snippet or a PDF has no text reference."""
    docs = []
    for i, response in enumerate(raw):
        for j, block in enumerate(response.get("content", [])):
            if block.get("type") != "web_fetch_tool_result":
                continue
            result = block.get("content")
            if not isinstance(result, dict) or result.get("error_code"):
                continue
            url = _url(result.get("url") or "")
            if not url:
                continue
            content = result.get("content")
            src = content.get("source") if isinstance(content, dict) else None
            doc: Record = {"url": url}
            if isinstance(src, dict) and src.get("type") == "text":
                text = src.get("data")
                if isinstance(text, str) and text.strip():
                    doc.update(
                        native_blob=sha256_hex(text), response_blob=response_blob, block=[i, j]
                    )
            docs.append(doc)
    return docs


def native_pages(web: Record) -> list[Record]:
    pages = []
    if "web_search_calls" in web:
        for i, call in enumerate(web.get("web_search_calls") or (), 1):
            action = call.get("action", {})
            url = _url(action.get("url") or "")
            if action.get("type") not in READS or not url:
                continue
            found = False
            for j, entry in enumerate(call.get("results") or (), 1):
                if _url(entry.get("url") or "") != url:
                    continue
                text = entry.get("snippet") if call.get("status") == "completed" else None
                pages.append({"url": url, "read_id": f"{i}.{j}", "native": text})
                found = True
            if not found:
                pages.append({"url": url, "read_id": f"{i}.0", "reason": "unconfirmed_read"})
    elif any(a.get("kind") in READS for a in web.get("actions", [])):
        for i, action in enumerate(web["actions"], 1):
            if action.get("kind") in READS and (url := _url(action.get("url") or "")):
                pages.append({"url": url, "read_id": f"{i}.0", "reason": "missing_native_text"})
    else:
        occurrences: Counter[str] = Counter()
        for doc in web.get("native_documents") or web.get("returned_pages") or ():
            if url := _url(doc.get("url") or ""):
                occurrences[url] += 1
                pages.append(
                    {
                        "url": url,
                        "read_id": str(occurrences[url]),
                        "native_blob": doc.get("native_blob"),
                        "response_blob": doc.get("response_blob"),
                        "block": doc.get("block"),
                    }
                )
    return pages


def local_pages(
    turn: Record, side: str, *, replayed: bool, include_fallback: bool = False
) -> list[Record]:
    pages = []
    occurrences: Counter[str] = Counter()
    actions = {a["action_index"]: a.get("action", {}) for a in turn.get("replayed_actions", ())}
    for attempt, entry in enumerate(turn.get("sources", []), 1):
        owner = entry.get("box", entry.get("arm"))
        if owner not in (side, None) or (not replayed and side in ("a", "b") and owner is None):
            continue
        fallback = (
            replayed and not entry.get("action") and turn.get("replay_mode") == "url_fallback"
        )
        if replayed and entry.get("action") not in READS and not (include_fallback and fallback):
            # URL-only passages can be graded but have no comparable native slot.
            continue
        url = _url(entry.get("url") or "")
        if not url:
            continue
        if fallback:
            read = f"url.{attempt}"
        elif replayed:
            action = actions.get(entry.get("action_index"))
            if action and _url(action.get("url") or "") != url:
                continue
            read = f"{entry.get('action_index')}.{entry.get('result_index')}"
        elif entry.get("status") != "ok":
            # A blocked direct call may be retried successfully through Python.
            read = f"failed.{attempt}"
        else:
            occurrences[url] += 1
            read = str(occurrences[url])
        versions = entry.get("documents", {})
        # A partial archive of B cannot inherit a changed page from A.
        variant = side == "b" and (
            "variant" in versions
            or entry.get("variant_fragment_blob")
            or entry.get("changed")
            or (entry.get("target") and owner is None)
        )
        version = "variant" if variant else "original"
        doc = dict(versions.get(version, {}))
        if not replies(turn).get(side, {}).get("answer_blob"):
            doc = {"reason": "missing_reply"}
        elif entry.get("status") != "ok":
            # A complete HTTP document can survive a failed/empty text extraction.
            # Only that raw stage remains inspectable in this case.
            http = entry.get("http_status")
            if isinstance(http, int) and 200 <= http < 300 and doc.get("raw_complete") is True:
                doc["reason"] = "extraction_failed"
            else:
                doc = {"reason": "read_failed"}
        elif replayed and (
            entry.get("origin") == "native result" or doc.get("origin") == "native_result"
        ):
            doc["reason"] = "replayed_native"
        elif replayed and not fallback and not entry.get("eligible"):
            doc = {"reason": "unconfirmed_read"}
        else:
            doc.setdefault("delivered_blob", entry.get(f"{version}_fragment_blob"))
            # A program can span multiple API responses. Bind its private
            # output to this specific read, never to its position in the list.
            if not replayed:
                for key in ("tool_use_id", "program_id", "processing_error"):
                    if key in entry:
                        doc[key] = entry[key]
            doc.setdefault(
                "delivered_to",
                "python" if str(entry.get("caller", "")).startswith("code_execution") else "model",
            )
        pages.append({**doc, "url": url, "read_id": read, "final_url": entry.get("final_url")})
    return pages


def page_text(page: Record, stage: str, texts: Record, blobs: BlobStore | None) -> str | None:
    if stage == "native" and isinstance(page.get(stage), str):
        return str(page[stage])
    digest = page.get(f"{stage}_blob")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        return None
    content = texts.get(digest)
    if content is None and blobs:
        if stage == "native" and page.get("response_blob"):
            # This is an offset in the already archived response, never a new write.
            raw_key = page["response_blob"]
            if not isinstance(raw_key, str) or not re.fullmatch("[a-f0-9]{64}", raw_key):
                return None
            try:
                raw = json.loads(blobs.available_text(raw_key) or "")
                i, j = page["block"]
                block = raw[i]["content"][j]
                if (
                    block["type"] != "web_fetch_tool_result"
                    or _url(block["content"]["url"]) != page["url"]
                ):
                    return None
                content = block["content"]["content"]["source"]["data"]
            except (ValueError, KeyError, TypeError, IndexError, RecursionError):
                return None
        else:
            content = blobs.available_text(digest)
    if not isinstance(content, str) or sha256_hex(content) != digest:
        return None
    return content
