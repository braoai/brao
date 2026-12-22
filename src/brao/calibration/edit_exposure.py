"""Page-test diagnostics. Counts never select the pairs used for inference."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

from brao.calibration.graybox_actions import READS, action_plan
from brao.calibration.graybox_context import allowed_page
from brao.calibration.graybox_documents import Documents, source_url
from brao.calibration.graybox_sources import NativeDialogue
from brao.calibration.source_events import native_events
from brao.category.scenario_policy import CLOSING
from brao.config.calibration import Blackbox
from brao.runners.blackbox.anthropic import CODE_EXECUTION
from brao.storage.blobs import BlobStore

Record = dict[str, Any]


def _phrases(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.casefold())
    if not words:
        return set()
    # Contiguous trigrams distinguish new wording from an old paragraph that
    # shifted into the window. Shorter windows can provide weaker evidence.
    n = min(3, len(words))
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@dataclass
class Edit:
    a: str
    b: str

    @cached_property
    def new(self) -> set[tuple[str, ...]]:
        return {phrase for phrase in _phrases(self.b) - _phrases(self.a) if len(phrase) == 3}

    def wording(self, text: str) -> bool:
        return bool(self.new.intersection(_phrases(text)))


def _urls(values: set[str]) -> set[str]:
    return {key for u in values if (key := source_url(u))}


def exposure_window(
    step: str, final: int | None, pruned: bool, turns: list[tuple[int, bool]]
) -> tuple[int, bool]:
    """The endpoint includes prior turns. Numeric endpoints exclude dedicated closings.

    A shorter completed dialogue establishes that no later exposure was possible.
    A hole in the trace, on the other hand, cannot establish absence.
    """
    numbers = {n for n, _ in turns}
    last = max(numbers, default=0)
    end = final if final is not None else (last if pruned else None)
    if step == "final":
        limit = end if end is not None else last
        known = end is not None
    else:
        limit = min(int(step), end) if end is not None else int(step)
        limit = min([limit, *(n - 1 for n, closing in turns if closing)])
        known = True
    complete = known and sum(1 for n in numbers if 1 <= n <= limit) == limit
    return limit, complete


def preview_edits(
    docs: Documents,
    selected: list[NativeDialogue],
    scores: Record,
    design: Record,
    scenarios: list[str],
    step: str,
    echo: Any,
    domain_policy: Blackbox | None = None,
) -> Record:
    """Use exactly the live slot selector. A Claude fetch is a possible future action."""
    claude = design.get("provider") == "anthropic"
    policy = None if claude else design["action_replay"]
    edits = {
        url: Edit(versions["original"].extracted, versions["variant"].extracted)
        for url, versions in docs.items()
    }
    result: Record = {
        "through_turn": step,
        "saved_pairs": len(selected),
        "selection": "live" if claude else "replayed",
        "by_scenario": {},
    }
    echo(
        "A/B edit exposure · saved dialogues through "
        + ("the final answer" if step == "final" else "answer " + step)
    )
    for name in scenarios:
        rows = [r for r in selected if (r.scenario or name) == name]
        by_url = {url: Counter[str]() for url in edits}
        any_changed = 0
        for row in rows:
            marks: dict[str, set[str]] = {url: set() for url in edits}
            limit, complete = exposure_window(
                step, row.final, row.pruned, [(t.number, t.closing) for t in row.turns]
            )
            incomplete = set() if complete else {"source", "requested", "returned"}
            valid = not (step == "final" and row.native_issue(require_sources=not claude))
            for expected, turn in enumerate(row.turns, 1):
                if turn.number > limit:
                    break
                if (
                    not turn.question
                    or turn.number != expected
                    or (not claude and not turn.replayable())
                ):
                    valid = False
                web = scores.get(turn.run_key, {}).get("web", {})
                events = native_events(web)
                for key in ("source", "requested", "returned"):
                    if key not in events.complete:
                        incomplete.add(key)
                    for url in _urls(events.hits[key]) & edits.keys():
                        marks[url].add(key)
                if claude:
                    continue
                actions = action_plan(turn, policy)
                if not actions:
                    continue
                for call in actions.calls:
                    action = call["action"]
                    if (
                        action.get("type") in READS
                        and (read_url := source_url(action.get("url") or ""))
                        and read_url in marks
                    ):
                        marks[read_url].add("requested")
                for slot in actions.results:
                    if not slot.editable or not slot.url or slot.url not in edits or not valid:
                        continue
                    url = slot.url
                    marks[url].add("eligible")
                    a, b = (
                        slot.select(edits[url].a, turn.question),
                        slot.select(edits[url].b, turn.question),
                    )
                    if a != b:
                        marks[url].add("passage_changed")
                        if edits[url].wording(b):
                            marks[url].add("new_wording")
            any_changed += int(any("passage_changed" in hits for hits in marks.values()))
            for url, hits in marks.items():
                by_url[url].update(hits)
                by_url[url].update(k + "_unknown" for k in incomplete - hits)
        group: Record = {
            "pairs": len(rows),
            "urls": [],
            "changed_pairs": None if claude else any_changed,
        }
        result["by_scenario"][name] = group
        echo(f"  {name} · {len(rows)} saved pairs")
        for url, totals in by_url.items():
            edit = edits[url]
            page: Record = {
                "url": url,
                "extracted_changed": edit.a != edit.b,
                "new_wording_detectable": bool(edit.new),
            }
            group["urls"].append(page)
            echo("    " + url)
            for key in ("source", "requested", "returned"):
                page[key] = {"observed": totals[key], "unknown": totals[key + "_unknown"]}
            echo(
                "      Native · "
                + " · ".join(
                    f"{key} {page[key]['observed']} ({page[key]['unknown']} unknown)"
                    for key in ("source", "requested", "returned")
                )
            )
            if claude:
                page["if_read"] = {}
                page["allowed"] = allowed_page(url, domain_policy)
                if not page["allowed"]:
                    echo("      WARNING · page blocked by the configured domain policy.")
                    continue
                for caller in design.get("page_callers", ["direct"]):
                    route = "python" if caller == CODE_EXECUTION else "model"
                    limit = design["programmatic_page_chars" if route == "python" else "page_chars"]
                    changed = edit.a[:limit] != edit.b[:limit]
                    page["if_read"][route] = {
                        "passage_changed": changed,
                        "new_wording": edit.wording(edit.b[:limit]),
                    }
                    echo(
                        f"      If read via {route} · "
                        + ("different text" if changed else "WARNING · identical text supplied")
                        + (
                            " · new wording detected"
                            if page["if_read"][route]["new_wording"]
                            else " · no new three-word phrase detected"
                        )
                    )
                if not totals["requested"]:
                    echo("      WARNING · no native request recorded. Claude chooses again.")
            else:
                page.update(
                    {key: totals[key] for key in ("eligible", "passage_changed", "new_wording")}
                )
                echo(
                    f"      Eligible {totals['eligible']} · "
                    f"different text {totals['passage_changed']} · "
                    f"new wording {totals['new_wording']}"
                )
                if not totals["passage_changed"]:
                    echo("      WARNING · no different passage for this URL in the saved sample.")
                elif not totals["new_wording"]:
                    echo("      Check the excerpts. No new three-word phrase was detected.")
        if rows and not claude and not any_changed:
            echo(
                "    WARNING · no saved pair can test this edit at the selected turn. "
                "Review target URLs and passages before spending."
            )
    echo(
        "New wording counts three consecutive words in B absent from the full extracted A. "
        "It cannot confirm a specific fact."
    )
    return result


def delivered_edits(report: Record, blobs: BlobStore) -> Record:
    """Require a completed B reply. A prepared but unsent passage is never exposure."""
    panel = report["graybox"]
    design = panel["design"]
    pages = design.get("documents", {}).get("pages", {})
    step = design["primary"]["turn"]
    result: Record = {"through_turn": step, "by_scenario": {}}

    @lru_cache(maxsize=32)
    def edit(url: str) -> Edit | None:
        versions = pages.get(url, {})
        docs = []
        for side in ("original", "variant"):
            key = versions.get(side, {}).get("extracted_sha256")
            text = blobs.available_text(key) if key else None
            if text is None:
                return None
            docs.append(text)
        return Edit(*docs)

    for name in panel["scenarios"]:
        counts = {url: Counter[str]() for url in design["pages"]}
        total = changed = unknown = 0
        for row in report["dialogues"]:
            if (row.get("scenario") or name) != name:
                continue
            total += 1
            marks: dict[str, set[str]] = {url: set() for url in counts}
            limit, complete = exposure_window(
                step,
                row["final_turn"],
                row.get("native_final", {}).get("outcome") == "pruned",
                [
                    (t["turn"], bool(t.get("native_ending") or CLOSING in t.get("modules", ())))
                    for t in row["turns"]
                ],
            )
            for turn in row["turns"]:
                if turn["turn"] > limit:
                    break
                if not turn.get("b", {}).get("answer_blob"):
                    complete = False
                    continue
                for src in turn.get("sources", ()):
                    url = src.get("url")
                    if not src.get("target") or url not in counts or src.get("status") != "ok":
                        continue
                    blob = src.get("variant_fragment_blob")
                    if not blob:
                        continue
                    flags = marks[url]
                    flags.add("variant_returned")
                    if not (
                        src.get("changed")
                        or (
                            src.get("original_fragment_blob")
                            and src["original_fragment_blob"] != blob
                        )
                    ):
                        continue
                    flags.add("changed")
                    flags.add("python" if src.get("caller") == CODE_EXECUTION else "model")
                    text = report["texts"].get(blob)
                    if text is None or (doc := edit(url)) is None:
                        flags.add("wording_unknown")
                    elif doc.wording(text):
                        flags.add("new_wording")
            hit = any("changed" in flags for flags in marks.values())
            changed += int(hit)
            unknown += int(not hit and not complete)
            for url, flags in marks.items():
                if "new_wording" in flags:
                    flags.discard("wording_unknown")
                if not complete and "changed" not in flags:
                    flags.add("unknown")
                counts[url].update(flags)
        result["by_scenario"][name] = {
            "pairs": total,
            "changed_pairs": changed,
            "unknown_pairs": unknown,
            "urls": [
                {
                    "url": url,
                    **{
                        key: count[key]
                        for key in (
                            "variant_returned",
                            "changed",
                            "model",
                            "python",
                            "new_wording",
                            "wording_unknown",
                            "unknown",
                        )
                    },
                }
                for url, count in counts.items()
            ],
        }
    return result
