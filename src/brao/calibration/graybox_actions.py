"""Replay observed OpenAI actions without turning a search hit into a page read."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from brao.calibration.graybox_documents import source_url
from brao.calibration.graybox_sources import NativeTurn
from brao.config.hashing import canonical_json
from brao.runners.graybox import passage

Json = dict[str, Any]
READS = ("open_page", "find_in_page")


@dataclass(frozen=True)
class Result:
    action_index: int
    result_index: int
    kind: str
    url: str | None
    snippet: str | None
    limit: int
    pattern: str
    requested: bool

    @property
    def editable(self) -> bool:
        return bool(self.requested and self.snippet and self.snippet[: self.limit].strip())

    def select(self, text: str, question: str) -> str:
        """Preview and replay share the native find pattern and the same slot budget."""
        return passage(text, self.pattern or question, self.limit)


@dataclass(frozen=True)
class ActionPlan:
    # Each call maps to its own tool result. Results and action.sources are
    # independent lists, even when both contain the same URL.
    calls: list[Json]
    results: list[Result]

    def targets(self, urls: set[str]) -> set[str]:
        return {r.url for r in self.results if r.editable and r.url and r.url in urls}

    def receipts(self) -> list[Json]:
        receipts = []
        for i, call in enumerate(self.calls, 1):
            results = call.get("results")
            returned = {source_url(r.get("url") or "") for r in results or ()}
            sources = call["action"].get("sources", [])
            state = "present" if results else "empty"
            if results is None:
                state = "null" if "results" in call else "missing"
            receipts.append(
                {
                    "action_index": i,
                    "action": call["action"],
                    "status": call["status"],
                    "results_state": state,
                    "result_count": len(results or ()),
                    "source_only_urls": [
                        s["url"]
                        for s in sources
                        if s.get("url") and source_url(s["url"]) not in returned
                    ],
                }
            )
        return receipts

    def forecast_chars(self) -> int:
        # Count the actual envelope (titles, queries, URL lists, etc.) as well
        # as the snippets. A local replacement cannot exceed its slot.
        return sum(len(canonical_json(call)) for call in self.calls)


def _limits(sizes: list[int], cap: int | None) -> list[int]:
    """When a turn cap was explicitly set, apportion by native length, not URL count."""
    total = sum(sizes)
    if cap is None or total <= cap:
        return sizes
    pairs = [divmod(n * cap, total) for n in sizes]
    limits = [whole for whole, _ in pairs]
    # Largest remainders preserve the total and chronological order breaks ties.
    indices = sorted(range(len(pairs)), key=lambda i: -pairs[i][1])
    for i in indices[: cap - sum(limits)]:
        limits[i] += 1
    return limits


def action_plan(turn: NativeTurn, policy: Json | None) -> ActionPlan | None:
    if policy is None or turn.web_search_calls is None:
        return None
    calls: list[Json] = []
    sizes: list[int] = []
    page_cap = policy["page_chars"]
    for native in turn.web_search_calls:
        action = dict(native["action"])
        if "sources" in action:
            # A second path for page text here would bypass the slot budget
            # and leak the original into a variant. Only results carry text.
            action["sources"] = [
                {k: v for k, v in src.items() if k in ("url", "type", "title")}
                for src in action["sources"]
            ]
        call: Json = {"action": action, "status": native["status"]}
        if "results" in native:
            results = native["results"]
            call["results"] = [] if results is not None else None
            for result in results or ():
                n = len(result.get("snippet", ""))
                sizes.append(min(n, page_cap) if page_cap else n)
        calls.append(call)
    limits = iter(_limits(sizes, policy["turn_chars"]))
    slots = []
    for i, (native, call) in enumerate(zip(turn.web_search_calls, calls, strict=True), 1):
        action = call["action"]
        kind = action.get("type", "unknown")
        requested = source_url(action.get("url") or "") if kind in READS else None
        items = native.get("results") or []
        for j, item in enumerate(items, 1):
            url = source_url(item.get("url") or "")
            snippet = item.get("snippet")
            limit = next(limits)
            # A redirect or a cross-reference cannot authorize an edit to
            # another URL, even when both pages are targets of the hypothesis.
            confirmed = bool(requested and url == requested and native["status"] == "completed")
            slots.append(
                Result(i, j, kind, url, snippet, limit, action.get("pattern", ""), confirmed)
            )
            output = {k: v for k, v in item.items() if k not in ("snippet", "snippet_chars")}
            if snippet is not None:
                output["snippet"] = snippet[:limit]
            call["results"].append(output)
    return ActionPlan(calls, slots)
