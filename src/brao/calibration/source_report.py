"""Sparse URL counts for assigned scenarios and paired studies, from saved data only."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from brao.calibration.funnel_reader import QuestionGraph
from brao.calibration.order_funnel_query import OrderFunnel
from brao.calibration.scenario_funnel import UNKNOWN, ScenarioFunnel
from brao.calibration.source_events import (
    EVENTS,
    Events,
    document_url,
    native_events,
    paired_events,
)
from brao.domains import registrable_domain
from brao.errors import ConfigError
from brao.web.urls import page_url

Report = ScenarioFunnel | OrderFunnel | QuestionGraph
Record = dict[str, Any]


@dataclass
class _Observation:
    number: int | None
    final: bool
    sides: dict[str, Events]


def _selected(
    report: Report, names: list[str], scenarios: list[str], path: str
) -> dict[str, list[Record]]:
    selected = set()
    for selector in scenarios:
        key = selector.removeprefix("scenario:").removeprefix("order:")
        matches = [n for n in names if key in (n, n.split("/", 1)[-1])]
        if len(matches) != 1:
            raise ConfigError(f"unknown or ambiguous --scenario {selector!r}, choose from {names}")
        selected.add(matches[0])
    rows: dict[str, list[Record]] = {
        name: [] for name in names if not scenarios or name in selected
    }
    if isinstance(report, OrderFunnel):
        ids = report.ids(path)
        rows = {names[i]: report.selected_rows([i]) for i in ids if names[i] in rows}
        if not rows:
            raise ConfigError("no selected orders match --path")
        return rows
    filtering_path = path != "*"
    if isinstance(report, QuestionGraph):
        data = report.data["dialogues"]
        if path != "*" and report.data["graybox"].get("source_collection") == "enumerate":
            prefix = path.removeprefix("order:").split(",")
            rows = {n: [] for n in rows if n.split(",")[: len(prefix)] == prefix}
            if not rows:
                raise ConfigError("no selected orders match --path")
            path = "*"
    elif path != "*" and ":" in path:
        data, path = report.select(path), "*"
    else:
        data = report.rows
    prefix = path.split(",")
    for row in data:
        name = row.get("scenario", names[0])
        if name not in rows:
            continue
        if path != "*":
            groups = [
                t.get("modules") or str(t.get("topic") or "").split("+") for t in row["turns"]
            ]
            flat = [module for group in groups for module in group]
            if flat[: len(prefix)] != prefix and not (
                len(groups) >= len(prefix)
                and all(
                    part in group or part == "+".join(group)
                    for part, group in zip(prefix, groups, strict=False)
                )
            ):
                continue
        rows[name].append(row)
    if filtering_path and not any(rows.values()):
        raise ConfigError("no selected dialogues match --path")
    return rows


def _observations(
    report: Report,
    row: Record,
    sides: list[str],
    replayed: bool,
    link_cache: dict[str, list[str]],
) -> Iterator[_Observation]:
    data = report.data
    if isinstance(report, QuestionGraph):
        final = row["final_turn"]
        for turn in row["turns"]:
            yield _Observation(
                turn["turn"],
                turn["turn"] == final,
                {
                    side: paired_events(data, turn, side, replayed=replayed, link_cache=link_cache)
                    for side in sides
                },
            )
        if final is None and row.get("native_final", {}).get("outcome") != "pruned":
            yield _Observation(None, True, {side: Events() for side in sides})
        return
    if isinstance(report, OrderFunnel):
        last = row["turns"][-1]
        for number, item in enumerate(row["turns"], 1):
            # A redundant closing can point to an earlier reply. Its source owns
            # both the numbered and final projections, and contributes once.
            if item.get("status") == "skipped" or item.get("sourceTurn") not in (None, number):
                continue
            key = item.get("key")
            web = data["web"].get(key, {})
            blob = data["answers"].get(key, {}).get("blob")
            final = number == last.get("sourceTurn") or item is last
            yield _Observation(
                number, final, {"native": native_events(web, data["texts"].get(blob))}
            )
        return
    final_turn = report.answer_at(row, "final")
    for number, item in enumerate(row["turns"], 1):
        trace = data["web"].get(item.get("run_key"), {})
        text = data["texts"].get(item.get("answer_blob"))
        yield _Observation(number, item is final_turn, {"native": native_events(trace, text)})
    if row["end_reason"] in UNKNOWN:
        yield _Observation(None, True, {"native": Events()})


@dataclass
class _Counts:
    # Each incomplete trace is unknown for every URL except those actually observed.
    # This avoids visiting every URL in the whole study once per reply.
    samples: int = 0
    hits: Counter[tuple[str, str]] = field(default_factory=Counter)
    incomplete: Counter[str] = field(default_factory=Counter)
    confirmed: Counter[tuple[str, str]] = field(default_factory=Counter)

    def add(self, events: Events) -> None:
        self.samples += 1
        for key, urls in events.hits.items():
            complete = key in events.complete
            if not complete:
                self.incomplete[key] += 1
            for url in urls:
                self.hits[key, url] += 1
                if not complete:
                    self.confirmed[key, url] += 1

    def summary(self, url: str) -> Record:
        result: Record = {}
        unknown = {}
        for key in EVENTS:
            missing = self.incomplete[key] - self.confirmed[key, url]
            result[key] = self.hits[key, url] if missing < self.samples else None
            if 0 < missing < self.samples:
                unknown[key] = missing
        if unknown:
            result["unknown"] = unknown
        return result


def _resolve_domains(items: list[_Observation], urls: set[str]) -> None:
    """Map bare domains to known pages once, before partitioning the results."""
    queries = [event for item in items for event in item.sides.values() if event.domains]
    if not queries:
        return
    domains = {key for event in queries for key in event.domains}
    index: dict[tuple[str, int | None], set[str]] = defaultdict(set)
    for url in urls:
        parts = urlsplit(url)
        name = (parts.hostname or "").rstrip(".")
        base = registrable_domain(url)
        port = parts.port if parts.port is not None else (443 if parts.scheme == "https" else 80)
        while name:
            for key in ((name, None), (name, port)):
                if key in domains:
                    index[key].add(url)
            if not base or name == base:
                break
            name = name.partition(".")[2]
    for event in queries:
        for domain in event.domains:
            event.hits["query"].update(index.get(domain, set()))


def _summarize(
    items: list[_Observation],
    sides: list[str],
    paired: bool,
    turn: str | None,
    exact: str | None,
    search: str | None,
) -> list[Record]:
    urls = {url for item in items for events in item.sides.values() for url in events.urls()}
    if exact:
        urls.intersection_update({exact})
    if search:
        urls = {url for url in urls if search.casefold() in url.casefold()}
    numbers = sorted({item.number for item in items if item.number is not None})
    steps = [turn] if turn else [*map(str, numbers), "final"]
    counts = {side: {key: _Counts() for key in ("total", *steps)} for side in sides}
    for item in items:
        for side, evidence in item.sides.items():
            series = counts[side]
            if item.number is not None or turn == "final":
                series["total"].add(evidence)
            if item.number is not None and turn != "final":
                series[str(item.number)].add(evidence)
            if item.final and turn in (None, "final"):
                series["final"].add(evidence)

    def side_counts(url: str, side: str) -> Record:
        series = counts[side]
        return {
            "total": series["total"].summary(url),
            "turns": {step: series[step].summary(url) for step in steps},
        }

    return [
        {
            "url": url,
            **(
                {
                    ("native" if side == "blackbox" else side): side_counts(url, side)
                    for side in sides
                }
                if paired
                else side_counts(url, "native")
            ),
        }
        for url in sorted(urls)
    ]


def source_report(
    report: Report,
    *,
    scenarios: list[str],
    path: str,
    url: str | None,
    search: str | None,
    turn: str | None,
    by_scenario: bool,
) -> Record:
    exact = page_url(url) if url else None
    source_documents = False
    if url is not None and not exact:
        raise ConfigError("--url requires an absolute HTTP or HTTPS URL")
    if turn is not None and turn != "final" and not (turn.isdecimal() and not turn.startswith("0")):
        raise ConfigError("--turn requires a positive answer number or final")
    if isinstance(report, QuestionGraph):
        if "graybox" not in report.data:
            raise ConfigError("use a Scenarios, Enumerate, graybox Agreement or A/B report")
        panel = report.data["graybox"]
        design = panel["design"]
        source_documents = design.get("documents", {}).get("version") == 2
        if exact and source_documents:
            exact = document_url(exact)
        kind = design["comparison_kind"]
        names = panel.get("scenarios") or design.get("scenarios") or [design["scenario"]]
        sides = ["blackbox", "graybox"] if kind == "agreement" else ["a", "b"]
        selection = "independent" if design.get("provider") == "anthropic" else "replayed"
        collection = panel.get("source_collection")
    else:
        kind, sides, selection = "scenarios", ["native"], "native"
        if isinstance(report, OrderFunnel):
            names = [",".join(order) for order in report.orders]
            collection = "enumerate"
        else:
            names = report.design["scenario_ids"]
            collection = "scenarios"
    selected = _selected(report, names, scenarios, path)
    paired = kind != "scenarios"
    count = "pairs" if paired else "dialogues"
    # A and B often receive the very same passage. Parse it once per query
    # without keeping any customer content in a process-wide cache.
    link_cache: dict[str, list[str]] = {}
    url_cache: dict[str, str] = {}

    def identity(value: str) -> str:
        if value not in url_cache:
            url_cache[value] = document_url(value)
        return url_cache[value]

    def observations(row: Record) -> Iterator[_Observation]:
        for item in _observations(report, row, sides, selection == "replayed", link_cache):
            if source_documents:
                # Native traces can spell the same page in Unicode and percent
                # encoding. Count each URL only once per event and answer.
                for event in item.sides.values():
                    event.unattributed = {identity(u) for u in event.unattributed}
                    event.hits = {k: {identity(u) for u in v} for k, v in event.hits.items()}
            yield item

    # A query can name a domain whose concrete URLs first appear in other
    # questions or assignments. Only index their URLs, never their counts.
    candidates = {exact} if exact else set()
    groups: dict[str, list[_Observation]] = {name: [] for name in selected}
    for name, rows in selected.items():
        for row in rows:
            for item in observations(row):
                if not exact:
                    for event in item.sides.values():
                        candidates.update(event.urls())
                if turn is None or (item.final if turn == "final" else str(item.number) == turn):
                    groups[name].append(item)
    all_items = [item for group in groups.values() for item in group]
    if (
        not exact
        and (scenarios or path != "*")
        and any(event.domains for item in all_items for event in item.sides.values())
    ):
        included = {id(row) for rows in selected.values() for row in rows}
        records = report.data["dialogues"] if isinstance(report, QuestionGraph) else report.rows
        for row in records:
            if id(row) not in included:
                for item in observations(row):
                    for event in item.sides.values():
                        candidates.update(event.urls())
    _resolve_domains(all_items, candidates)
    if turn and turn != "final" and not all_items:
        raise ConfigError("no selected answers at that --turn")
    result = {
        "type": kind,
        "collection": collection,
        "source_selection": selection,
        "scenarios": list(selected),
        count: sum(map(len, selected.values())),
        "urls": _summarize(all_items, sides, paired, turn, exact, search),
    }
    if by_scenario:
        result["by_scenario"] = {
            name: {
                count: len(selected[name]),
                "urls": _summarize(items, sides, paired, turn, exact, search),
            }
            for name, items in groups.items()
        }
    return result
