"""Observable web activity, independent of answer extraction and run completion.

Parse only provider metadata, never claims in answer text. Sources (checked 2026-11-10):
https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool
https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-fetch-tool
https://developers.openai.com/api/reference/resources/responses/methods/retrieve
https://ai.google.dev/api/interactions-api

Keep the Google parser for archived responses only. Diagnostics do not change harness/run hashes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from brao.redact import redact


@dataclass
class WebActivity:
    search_calls: int = 0  # attempted tool calls, including ones that returned errors
    search_queries: int = 0  # exposed query strings; one call can contain several
    provider_search_units: int | None = None  # reported usage, not inferred from query count
    fetch_calls: int = 0  # explicit page-tool actions; repeated actions on one URL count separately
    answer_urls: tuple[str, ...] = ()  # structured citations in the buyer-facing reply
    source_urls: int = 0  # distinct URLs exposed as search results/sources
    tool_errors: dict[str, int] = field(default_factory=dict)

    @property
    def answer_citations(self) -> int:
        return len(self.answer_urls)

    @property
    def searched(self) -> bool:
        return self.search_calls > 0 or (self.provider_search_units or 0) > 0


def parse_activity(provider: str, raw: Any) -> WebActivity | None:
    """None means unavailable/unrecognised metadata, NOT no search or no errors.

    Error counts include recovered failures. Provider units and visible tool calls may differ,
    especially when a provider rejects attempts beyond a tool limit. No field proves that the
    model read or used a returned source successfully.
    """
    field_name = {"anthropic": "content", "openai": "output", "google": "steps"}.get(provider)
    if not field_name or not isinstance(raw, list) or not raw:
        return None
    if any(not isinstance(r, dict) or not isinstance(r.get(field_name), list) for r in raw):
        return None
    activity = WebActivity()
    citations: set[str] = set()
    sources: set[str] = set()
    errors: Counter[str] = Counter()
    units: list[int] = []
    try:
        for response in raw:
            if provider == "anthropic":
                _anthropic(response, activity, citations, sources, errors)
                count = (response.get("usage", {}).get("server_tool_use") or {}).get(
                    "web_search_requests"
                )
            elif provider == "openai":
                _openai(response, activity, citations, sources, errors)
                count = ((response.get("tool_usage") or {}).get("web_search") or {}).get(
                    "num_requests"
                )
            else:
                _google(response, activity, citations, errors)
                reported = [
                    item["count"]
                    for item in (response.get("usage") or {}).get("grounding_tool_count") or []
                    if item.get("type") == "google_search" and isinstance(item.get("count"), int)
                ]
                count = sum(reported) if reported else None
            if isinstance(count, int) and count >= 0:
                units.append(count)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None  # malformed metadata must not become a false zero
    activity.provider_search_units = sum(units) if len(units) == len(raw) else None
    activity.answer_urls = tuple(sorted(citations))
    activity.source_urls = len(sources)
    activity.tool_errors = {redact(code): n for code, n in sorted(errors.items())}
    return activity


def _urls(items: Any, target: set[str]) -> None:
    for item in items or []:
        if isinstance(item.get("url"), str) and item["url"]:
            target.add(item["url"])


def _anthropic(
    response: dict[str, Any],
    a: WebActivity,
    citations: set[str],
    sources: set[str],
    errors: Counter[str],
) -> None:
    for block in response["content"]:
        kind = block["type"]
        if kind == "server_tool_use":
            if block["name"] == "web_search":
                a.search_calls += 1
                a.search_queries += int(bool((block.get("input") or {}).get("query")))
            elif block["name"] == "web_fetch":
                a.fetch_calls += 1
        elif kind == "text":
            _urls(block.get("citations"), citations)
        elif kind.endswith("tool_result"):
            content = block.get("content")
            if isinstance(content, list) and kind == "web_search_tool_result":
                _urls(content, sources)
            elif isinstance(content, dict):
                tool = kind.removesuffix("_tool_result")
                if content.get("error_code"):
                    errors[f"{tool}:{content['error_code']}"] += 1
                elif content.get("return_code") not in (None, 0):
                    errors[f"{tool}:nonzero_exit"] += 1


def _openai(
    response: dict[str, Any],
    a: WebActivity,
    citations: set[str],
    sources: set[str],
    errors: Counter[str],
) -> None:
    for item in response["output"]:
        if item["type"] == "message":
            for part in item.get("content") or []:
                _urls(
                    [x for x in part.get("annotations") or [] if x.get("type") == "url_citation"],
                    citations,
                )
        elif item["type"] == "web_search_call":
            action = item.get("action") or {}
            if not action.get("type"):
                raise ValueError("web action missing; search activity cannot be classified")
            kind = action.get("type", "unknown")
            if kind == "search":
                a.search_calls += 1
                queries = set(action.get("queries") or [])
                if action.get("query"):
                    queries.add(action["query"])
                a.search_queries += len(queries)
                _urls(action.get("sources"), sources)
            elif kind in ("open_page", "find_in_page"):
                a.fetch_calls += 1
            status = item.get("status")
            if status in ("failed", "incomplete"):
                errors[f"web_{kind}:{status}"] += 1


def _google(
    response: dict[str, Any],
    a: WebActivity,
    citations: set[str],
    errors: Counter[str],
) -> None:
    for step in response["steps"]:
        kind = step["type"]
        if kind == "google_search_call":
            a.search_calls += 1
            a.search_queries += len((step.get("arguments") or {}).get("queries") or [])
        elif kind == "url_context_call":
            a.fetch_calls += len((step.get("arguments") or {}).get("urls") or [])
        elif kind == "url_context_result":
            for item in step.get("result") or []:
                status = item.get("status")
                if status and status != "success":
                    errors[f"url_context:{status}"] += 1
        elif kind == "model_output":
            for block in step.get("content") or []:
                if block.get("type") == "text":
                    _urls(
                        [
                            x
                            for x in block.get("annotations") or []
                            if x.get("type") == "url_citation"
                        ],
                        citations,
                    )
