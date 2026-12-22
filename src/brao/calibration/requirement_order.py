"""Balanced assignment of reviewed requirement orders and uncertainty for their differences."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.levels import error_probability
from brao.category.dialogues import BuyerTurn
from brao.config.base import DEFAULT_CONFIDENCE
from brao.config.briefs import BriefStudy

if TYPE_CHECKING:
    from brao.calibration.buyer_tree import Tree


def order_rotation(design: dict[str, Any]) -> dict[str, Any]:
    """Read the per-brief rotation recorded for a sampled order or list-item test."""
    return dict(design.get("order_rotation", {}))


def order_design(cfg: BriefStudy, ends: list[BuyerTurn]) -> tuple[list[BuyerTurn], dict[str, Any]]:
    """One flat clause order per generated brief, shared across its depths and endings."""
    rotation = {}
    omit: set[str] = set()
    for brief in cfg.panels:
        if brief.schedules:
            continue
        candidates = [t for t in ends if t.brief == brief.id and t.requirement_groups]
        orders: dict[tuple[str, ...], int] = {}
        paths = {}
        for turn in candidates:
            if (turn.base_scenario or turn.scenario) == "together":
                continue
            order = tuple(k for group in turn.requirement_groups for k in group)
            index = orders.setdefault(order, len(orders))
            paths[turn.id] = {
                "order": index,
                "layout": [len(group) for group in turn.requirement_groups],
                "ending": turn.competitor,
            }
        if len(orders) < 2:
            continue
        rotation[brief.id] = {"orders": list(map(list, orders)), "paths": paths}
        # The extra all-in-one path belongs to the grouping comparison.
        omit.update(t.id for t in candidates if t.id not in paths)
    return [t for t in ends if t.id not in omit], rotation


@lru_cache(maxsize=128)
def balanced_order_block(seed: int, brief: str, cycle: int, count: int) -> tuple[int, ...]:
    return tuple(
        sorted(
            range(count),
            key=lambda i: hashlib.sha256(
                f"balanced-orders-v1/{seed}/{brief}/{cycle}/{i}".encode()
            ).digest(),
        )
    )


def assigned_ends(design: dict[str, Any], repeat: int) -> list[str]:
    excluded: set[str] = set()
    for brief, entry in order_rotation(design).items():
        count = len(entry["orders"])
        cycle, position = divmod(repeat, count)
        chosen = balanced_order_block(
            design["seed"], entry.get("assignment_key", brief), cycle, count
        )[position]
        excluded.update(key for key, p in entry["paths"].items() if p["order"] != chosen)
    return [key for key in design["case_ids"] if key not in excluded]


def dialogue_counts(tree: Tree, rotation: dict[str, Any]) -> tuple[int, int]:
    """Maximum per brief, summed across briefs; no Cartesian product of schedules."""
    remaining = set(tree.paths)
    turns = selectors = 0
    for brief, entry in rotation.items():
        choices = entry["paths"]
        other = {key for key in remaining if key.split("/")[0] == brief} - choices.keys()
        remaining.difference_update(other | choices.keys())
        counts = []
        for i in range(len(entry["orders"])):
            ends = other | {key for key, p in choices.items() if p["order"] == i}
            nodes = {node for key in ends for node in tree.paths[key]}
            counts.append((len(nodes), sum(tree.needs_selector(node) for node in nodes)))
        turns += max(t for t, _ in counts)
        selectors += max(s for _, s in counts)
    nodes = {node for key in remaining for node in tree.paths[key]}
    return turns + len(nodes), selectors + sum(tree.needs_selector(node) for node in nodes)


def _prefix_means(rows: list[dict[str, Any]], length: int) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row["order"][:length])].append(row)
    result = []
    for clauses, members in groups.items():
        observed = [
            100 * r["recommended"] / r["assigned"]
            for r in members
            if r["assigned"] and not r["unknown"]
        ]
        result.append(
            {
                "clauses": list(clauses),
                "assigned": sum(r["assigned"] for r in members),
                "mean_pct": sum(observed) / len(members) if len(observed) == len(members) else None,
                "interval_pct": [
                    sum(r["interval_pct"][i] for r in members) / len(members) for i in (0, 1)
                ],
            }
        )
    return result


def order_results(
    rotation: dict[str, Any],
    outcomes: list[dict[str, Any]],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> list[dict[str, Any]]:
    """Simultaneous time-uniform bounds across orders within one layout, ending and arm."""
    strata: dict[tuple[str, str, tuple[int, ...], str | None], list[dict[str, Any]]] = defaultdict(
        list
    )
    paths = {key.rsplit("/", 1)[0]: p for f in rotation.values() for key, p in f["paths"].items()}
    for row in outcomes:
        turn = paths.get(f"{row['brief']}/{row['scenario']}")
        if turn:
            strata[row["brief"], row["harness"], tuple(turn["layout"]), turn["ending"]].append(
                {
                    "order": rotation[row["brief"]]["orders"][turn["order"]],
                    "scenario": row["scenario"],
                    "assigned": row["planned"],
                    "started": row["started"],
                    "recommended": row["recommended"],
                    "pruned": row["pruned"],
                    "unknown": row["unknown"] + row["planned"] - row["started"],
                }
            )
    results = []
    for (brief, arm, layout, ending), rows in strata.items():
        lows, highs, rates = [], [], []
        for r in rows:
            n, hits = r["assigned"], r["recommended"]
            alpha = error_probability(confidence) / len(rows)
            lo = binary_interval_pct(hits, n, alpha) if n else None
            hi = binary_interval_pct(hits + r["unknown"], n, alpha) if n else None
            lower, upper = (lo[0], hi[1]) if lo and hi else (0.0, 100.0)
            r["interval_pct"] = [lower, upper]
            lows.append(lower)
            highs.append(upper)
            if n and not r["unknown"]:
                rates.append(100 * hits / n)
        all_seen = len(rates) == len(rows)
        if clause := rotation[brief].get("clause"):
            first = {"clause": clause, "first_item": _prefix_means(rows, 1)}
        else:
            first_message = _prefix_means(rows, layout[0])
            first = {
                "first_message_clauses": first_message,
                "first_requirement": [
                    {"clause": r["clauses"][0], **{k: v for k, v in r.items() if k != "clauses"}}
                    for r in (first_message if layout[0] == 1 else _prefix_means(rows, 1))
                ],
            }
        results.append(
            {
                "brief": brief,
                "arm": arm,
                "layout": list(layout),
                "ending": ending,
                "orders": rows,
                **first,
                "assigned": sum(r["assigned"] for r in rows),
                "recommended": sum(r["recommended"] for r in rows),
                "unknown": sum(r["unknown"] for r in rows),
                "mean_pct": sum(rates) / len(rows) if all_seen else None,
                "mean_interval_pct": [sum(lows) / len(rows), sum(highs) / len(rows)],
                "range_pp": max(rates) - min(rates) if all_seen else None,
                "range_interval_pp": [
                    max(0.0, max(lows) - min(highs)),
                    max(
                        (
                            hi - lo
                            for i, hi in enumerate(highs)
                            for j, lo in enumerate(lows)
                            if j != i
                        ),
                        default=0.0,
                    ),
                ],
            }
        )
    return results
