"""Descriptive web-activity report for exactly the current plan, including resumed runs.

`done` is a ledger state, not evidence of successful research. Missing raw responses stay unknown.
This report does not exclude answers or alter any pre-registered calibration metric.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy import Engine, select

from brao.runners.blackbox.activity import WebActivity, parse_activity
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.storage.ledger import RunSpec, clean


@dataclass
class RunActivity:
    run_key: str
    provider: str
    intent_id: str
    status: str
    extraction: str | None
    activity: WebActivity | None
    unavailable_reason: str | None = None


@dataclass
class ActivityGroup:
    provider: str
    planned: int
    statuses: dict[str, int]
    observed: int
    observed_intents: int
    unknown: int
    searched: int
    search_fraction: float | None  # descriptive run share, conditional on observable responses
    search_calls: int
    search_queries: int
    provider_search_units: int | None
    fetch_calls: int
    with_answer_citations: int
    with_source_urls: int
    with_tool_errors: int
    searched_without_answer_citations: int
    tool_errors: dict[str, int]


@dataclass
class ActivityReport:
    runs: list[RunActivity]
    groups: list[ActivityGroup]
    notes: list[str] = field(
        default_factory=lambda: [
            "Search fraction describes observable runs, not all users. "
            "Missing metadata is unknown, never a zero. Repeats are not independent.",
            "Tool errors include recovered errors. Absence of errors does not prove success; "
            "providers differ in which failures they expose.",
            "Source URLs are search results, not answer citations. "
            "Counts are distinct URLs per run. "
            "Search calls, query strings and reported usage units are separate quantities.",
            "Explicit page-tool actions (fetch_calls) include Claude web_fetch calls "
            "and OpenAI open_page/find_in_page actions. "
            "Repeated actions on one URL count separately. These are attempts; they do not "
            "establish successful reading. Content supplied by search is outside this count.",
            "No search is an outcome, not an exclusion. Frozen intent texts are used as written; "
            "they are not automatically classified as requesting search or sources.",
            "Only the latest attempt of each planned run is analysed; earlier failures remain "
            "in the ledger.",
        ]
    )

    def to_json(self) -> str:
        return json.dumps(clean(asdict(self)), ensure_ascii=False, indent=2) + "\n"


def analyze_activity(
    engine: Engine,
    blobs: BlobStore,
    planned: Sequence[RunSpec],
) -> ActivityReport:
    """Read the native response for the last attempt of each planned run."""
    specs = {s.run_key: s for s in planned}
    rows: dict[str, Any] = {}
    spans: dict[str, Any] = {}
    keys = list(specs)
    with engine.connect() as conn:
        for start in range(0, len(keys), 500):
            chunk = keys[start : start + 500]
            for db_row in conn.execute(select(t.runs).where(t.runs.c.run_key.in_(chunk))):
                rows[db_row.run_key] = db_row
            query = (
                select(t.events)
                .join(
                    t.runs,
                    (t.events.c.run_key == t.runs.c.run_key)
                    & (t.events.c.attempt == t.runs.c.attempt),
                )
                .where(t.events.c.run_key.in_(chunk), t.events.c.name == "bb.run")
            )
            for db_event in conn.execute(query.order_by(t.events.c.end)):
                spans[db_event.run_key] = db_event
    runs = []
    for key, spec in specs.items():
        row = rows.get(key)
        event = spans.get(key)
        status = row.status if row is not None else "not_started"
        activity = None
        reason = "no_raw_response"
        if status in ("pending", "running", "not_started"):
            reason = "not_finished"
        elif event is not None and (sha := event.attributes.get("raw_blob")):
            try:
                activity = parse_activity(spec.provider, json.loads(blobs.get(sha)))
                reason = "unrecognised_metadata" if activity is None else ""
            except (OSError, ValueError, EOFError):
                reason = "unreadable_raw_response"
        runs.append(
            RunActivity(
                key,
                spec.provider,
                spec.intent_id,
                status,
                row.extraction if row is not None else None,
                activity,
                reason or None,
            )
        )
    return ActivityReport(runs, summarize_activity(runs))


def summarize_activity(runs: Sequence[RunActivity]) -> list[ActivityGroup]:
    grouped: dict[str, list[RunActivity]] = defaultdict(list)
    for run in runs:
        grouped[run.provider].append(run)
    result = []
    for provider, members in sorted(grouped.items()):
        observed = [r.activity for r in members if r.activity is not None]
        searched = sum(a.searched for a in observed)
        errors: Counter[str] = Counter()
        for a in observed:
            errors.update(a.tool_errors)
        units = [a.provider_search_units for a in observed if a.provider_search_units is not None]
        result.append(
            ActivityGroup(
                provider=provider,
                planned=len(members),
                statuses=dict(sorted(Counter(r.status for r in members).items())),
                observed=len(observed),
                observed_intents=len({r.intent_id for r in members if r.activity is not None}),
                unknown=len(members) - len(observed),
                searched=searched,
                search_fraction=searched / len(observed) if observed else None,
                search_calls=sum(a.search_calls for a in observed),
                search_queries=sum(a.search_queries for a in observed),
                provider_search_units=sum(units)
                if observed and len(units) == len(observed)
                else None,
                fetch_calls=sum(a.fetch_calls for a in observed),
                with_answer_citations=sum(a.answer_citations > 0 for a in observed),
                with_source_urls=sum(a.source_urls > 0 for a in observed),
                with_tool_errors=sum(bool(a.tool_errors) for a in observed),
                searched_without_answer_citations=sum(
                    a.searched and not a.answer_citations for a in observed
                ),
                tool_errors=dict(sorted(errors.items())),
            )
        )
    return result


def format_activity(report: ActivityReport) -> list[str]:
    lines = ["web activity (current plan; done does not mean successful web research):"]
    for g in report.groups:
        fraction = f" ({g.search_fraction:.0%})" if g.search_fraction is not None else " (NA)"
        lines.append(
            f"  {g.provider}: searched {g.searched}/{g.observed}{fraction}; "
            f"{g.observed_intents} observed intents; "
            f"{g.search_calls} search calls, {g.search_queries} queries; "
            f"{g.fetch_calls} explicit page-tool actions; "
            f"answer citations in {g.with_answer_citations} runs; "
            f"tool errors in {g.with_tool_errors} runs; unknown {g.unknown}/{g.planned}"
        )
        if g.tool_errors:
            lines.append("    errors: " + ", ".join(f"{k}={n}" for k, n in g.tool_errors.items()))
    return lines
