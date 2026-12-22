"""Matched separate and grouped questions in the reviewed requirement orders."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, pairwise
from typing import Any, Literal

from brao.calibration.buyer_tree import Tree
from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.order_catalog import OrderCatalog
from brao.category.intents import Intent
from brao.config.hashing import canonical_json, harness_hash, sha256_hex
from brao.errors import ConfigError

Pair = tuple[str, str]
OrderMode = Literal["fixed", "all"]
Json = dict[str, Any]


def bundle_stage(base: str, pair: Pair | None, mode: OrderMode, scenario: str | None = None) -> str:
    base = base + "-fixed" if mode == "fixed" else base
    if scenario is not None:
        base += "-scenario-" + sha256_hex(scenario)[:16]
    return base + ("-pair-" + sha256_hex(canonical_json(pair))[:16] if pair else "-pairs")


def named_pair(value: str) -> Pair:
    parts = [key.strip() for key in value.split(",")]
    if len(parts) != 2 or not all(parts) or parts[0] == parts[1]:
        raise ConfigError("--bundle-pair needs two distinct comma-separated requirement IDs")
    return min(parts), max(parts)


@dataclass
class BundlePanel:
    catalog: OrderCatalog
    grouped: dict[tuple[int, Pair], int]
    labels: dict[str, str]
    fingerprint: str


def bundle_panel(c: OrderCatalog, pair: Pair | None, labels: dict[str, str]) -> BundlePanel:
    if set(c.design["layout"].split(",")) != {"1"} or len(c.orders[0]) < 2:
        raise ConfigError(
            "bundling needs a reviewed order with each of at least two clauses in its own message"
        )
    study = c.tree.study
    turns = dict(study.buyer_turns)
    intents = list(study.intents)
    endpoints = list(c.endpoints)
    orders = list(c.orders)
    endpoint_index = {end: i for i, end in enumerate(c.endpoints)}
    reviewed_orders = set(c.orders)
    grouped: dict[tuple[int, Pair], int] = {}
    template_ends = list(c.tree.paths)
    variants: dict[str, list[str]] = {}
    # Include the reviewed ordinary and named endings in the same selector menu for both arms.
    for key in c.tree.paths:
        end = turns[key]
        groups = end.requirement_groups
        if not groups or any(len(g) != 1 for g in groups):
            continue
        order = tuple(g[0] for g in groups)
        if order not in reviewed_orders:
            continue
        separate = [turns[end.at(i)].text for i in range(end.index + 1)]
        # The last topic can itself be the final question.
        offset = next(i for i in range(end.index + 1) if not turns[end.at(i)].shared_step)
        for i, (a, b) in enumerate(pairwise(order)):
            ids = min(a, b), max(a, b)
            boundary = offset + i
            merged = [
                *separate[:boundary],
                " ".join(separate[boundary : boundary + 2]),
                *separate[boundary + 2 :],
            ]
            layout = (*groups[:i], (a, b), *groups[i + 2 :])
            scenario = "bundle-" + sha256_hex(canonical_json([key, i]))[:20]
            for j, message in enumerate(merged):
                final = j == len(merged) - 1
                turn = replace(
                    end,
                    scenario=scenario,
                    index=j,
                    text=message,
                    final=final,
                    competitor=end.competitor if final else None,
                    general_closing=final and end.general_closing,
                    shared_step=turns[end.at(j if j <= boundary else j + 1)].shared_step,
                    requirement_groups=layout,
                )
                if turn.id in turns:
                    raise ConfigError(f"duplicate generated bundling path {turn.id}")
                turns[turn.id] = turn
                intents.append(
                    Intent(
                        turn.id,
                        "curated",
                        {},
                        [],
                        [message],
                        split="customer",
                        requested_counts=[None],
                    )
                )
            template_ends.append(turn.id)
            variants[turn.id] = merged
            # A focused question changes which paths are funded. The selector must see
            # the same alternatives as in automatic collection, including named endings.
            if key in endpoint_index and (pair is None or ids == pair):
                grouped[endpoint_index[key], ids] = len(endpoints)
                endpoints.append(turn.id)
                orders.append(order)
    if not grouped:
        raise ConfigError(
            "the selected requirements are not adjacent in any reviewed order for this ending"
        )
    fingerprint = sha256_hex(canonical_json([study.intents_hash, variants]))
    extended = replace(study, buyer_turns=turns, intents=intents, intents_hash=fingerprint)
    tree = Tree.compile(extended, template_ends, shared=True)
    design = {
        **c.design,
        "harness_hash": harness_hash(
            extended.calibration,
            extended.category,
            provider=c.provider,
            harness=c.box,
            intents_hash=fingerprint,
        ),
    }
    return BundlePanel(
        replace(
            c,
            tree=tree,
            endpoints=endpoints,
            orders=orders,
            stage=c.stage + "-bundling",
            design=design,
        ),
        grouped,
        labels,
        fingerprint,
    )


def representative_order(
    orders: Iterable[Sequence[str]], original: Sequence[str]
) -> tuple[str, ...]:
    """Closest reviewed order to the buyer's text, with ties broken by original positions."""
    rank = {key: i for i, key in enumerate(original)}

    def distance(order: Iterable[str]) -> tuple[int, tuple[int, ...]]:
        positions = tuple(rank[k] for k in order)
        return sum(a > b for a, b in combinations(positions, 2)), positions

    return tuple(min(orders, key=distance))


def fixed_order(
    orders: list[tuple[str, ...]], original: tuple[str, ...], pair: Pair | None
) -> Json:
    """Choose one reviewed order before observing any paired outcomes."""
    order = representative_order(orders, original)
    adjacent = {tuple(sorted(edge)) for edge in pairwise(order)}
    candidates = {pair} if pair else {tuple(sorted(edge)) for o in orders for edge in pairwise(o)}
    return {
        "order": list(order),
        "reviewed_orders": len(orders),
        "nonadjacent_pairs": [list(p) for p in sorted(candidates - adjacent)],
    }


def comparisons(panel: BundlePanel, selected: list[tuple[str, ...]]) -> list[Json]:
    """Estimate each adjacent pair over the selected orders where it can be grouped."""
    orders = panel.catalog.design["orders"]
    chosen = set(selected)
    pairs: dict[Pair, list[int]] = {}
    for i, pair in panel.grouped:
        if tuple(orders[i]) in chosen:
            pairs.setdefault(pair, []).append(i)
    rows = []
    for pair, indices in pairs.items():
        indices = sorted(indices)
        positions = [
            len(panel.catalog.tree.paths[panel.catalog.endpoints[i]])
            - len(orders[i])
            + min(orders[i].index(k) for k in pair)
            for i in indices
        ]
        rows.append({"pair": list(pair), "orders": indices, "positions": positions})
    return sorted(rows, key=lambda row: (min(row["positions"]), row["pair"]))


def pair_quote(panel: BundlePanel, order: int, pair: Pair, prices: Json) -> float:
    c = panel.catalog
    paths = [c.tree.paths[c.endpoints[i]] for i in (order, panel.grouped[order, pair])]
    nodes = set(paths[0]) | set(paths[1])
    selectors = len(nodes.intersection(c.tree.children)) if c.mode == "adaptive" else 0
    return float(len(nodes) * prices["answer_usd"] + selectors * prices["selector_usd"])


def verdict(lo: float, hi: float, margin: float) -> str:
    if -margin <= lo and hi <= margin:
        return "within tolerance"
    if lo > margin:
        return "material increase"
    if hi < -margin:
        return "material decrease"
    return "unresolved"


@lru_cache(maxsize=256)
def feasibility(alpha: float, margin: float) -> Json:
    """Best-case balanced checkpoints using the actual paired confidence sequence.

    An all-concordant sample constructs a small-effect verdict. An all-gain sample
    maximizes the lower bound on the signed change. To certify impossibility of a
    small effect, bound the width for *every* possible event count at earlier looks.
    """
    directional = earliest = concordant = None
    for power in range(32):
        n = 1 << power
        limits = binary_interval_pct(0, n, alpha)
        assert limits is not None
        upper = limits[1]
        if directional is None and 100 - 2 * upper > margin:
            directional = n
        if concordant is None and upper <= margin:
            concordant = n
        if earliest is None:
            # The event interval contains the MLE moved towards either endpoint by
            # 1-alpha**(1/n): its likelihood stays >= alpha times the mixture there.
            universal_width = -100 * math.expm1(math.log(alpha) / n)
            if universal_width <= margin:
                if concordant is not None or n > 8192:
                    earliest = n  # A lower bound when enumeration would be expensive.
                else:
                    for hits in range(n // 2 + 1):
                        bounds = binary_interval_pct(hits, n, alpha)
                        assert bounds is not None
                        if bounds[1] - bounds[0] <= margin:
                            earliest = n
                            break
        if directional and concordant:
            break
    return {
        "small_min_repeats": earliest,
        "small_attainable_repeats": concordant,
        "directional_min_repeats": directional,
    }
