"""Comparable fresh-start prices for two different scopes of a bundling question."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from sqlalchemy import Connection, func, select

from brao.calibration.bundle_design import (
    BundlePanel,
    OrderMode,
    Pair,
    comparisons,
    feasibility,
    fixed_order,
    pair_quote,
)
from brao.storage import schema as t

Json = dict[str, Any]


def matched_prices(conn: Connection, experiment: str, base: str, panel: BundlePanel) -> list[Json]:
    """Read costs from complete pairs with matching templates and harness, across selections."""
    plans, starts = t.check_plans, t.dialogue_starts
    primary = plans.alias("primary_plan")
    design = panel.catalog.design
    source_design = primary.c.plan["design"]
    eligible = {
        stage: plan["catalog"]
        for stage, plan in conn.execute(
            select(plans.c.stage, plans.c.plan)
            .join(
                primary,
                (plans.c.experiment == primary.c.experiment)
                & (plans.c.stage == primary.c.stage + "-bundling"),
            )
            .where(
                plans.c.experiment == experiment,
                primary.c.stage.startswith(base, autoescape=True),
                plans.c.plan["templates"].as_string() == panel.fingerprint,
                source_design["harness_hash"].as_string() == design["harness_hash"],
                source_design["buyer_mode"].as_string() == design["buyer_mode"],
                source_design["selector"].as_string() == design.get("selector"),
                source_design["selector_max_tokens"].as_integer()
                == design.get("selector_max_tokens"),
                source_design["recommendation_endpoint"].as_string()
                == design.get("recommendation_endpoint"),
            )
        )
    }
    if not eligible:
        return []
    data = starts.c.observation
    contrast = data["contrast"].as_integer()
    order = data["order"].as_integer()
    cost = func.sum(data["cost_usd"].as_float())
    query = (
        select(starts.c.stage, contrast, order, cost)
        .where(starts.c.experiment == experiment, starts.c.stage.in_(eligible))
        .group_by(starts.c.stage, contrast, order, data["pair_id"].as_integer())
        .having(func.count() == 2, cost > 0)
    )
    costs: dict[tuple[int, Pair], list[float]] = defaultdict(list)
    for stage, index, i, usd in conn.execute(query):
        a, b = eligible[stage][index]["pair"]
        costs[i, (a, b)].append(usd)
    return [
        {
            "order": i,
            "pair": list(pair),
            "pairs": len(values),
            "mean_usd": sum(values) / len(values),
        }
        for (i, pair), values in sorted(costs.items())
    ]


def price_index(history: list[Json]) -> dict[tuple[int, Pair], Json]:
    return {(r["order"], (r["pair"][0], r["pair"][1])): r for r in history}


def _fresh_quotes(
    mode: OrderMode,
    questions: list[Json],
    panel: BundlePanel,
    prices: Json,
    history: list[Json],
    alpha: float,
    margin: float,
    allowance: float,
) -> list[Json]:
    """Each row assumes the question alone can spend the available fresh allocation."""
    if not questions:
        return []
    limits = feasibility(alpha / (2 * sum(len(q["orders"]) for q in questions)), margin)
    target = limits["small_attainable_repeats"]
    directional = limits["directional_min_repeats"]
    costs = price_index(history)
    rows = []
    for q in questions:
        pair = q["pair"][0], q["pair"][1]
        orders = q["orders"]
        block_price = 0.0
        measured = 0
        measured_orders = 0
        for i in orders:
            record = costs.get((i, pair))
            if record:
                block_price += record["mean_usd"]
                measured += record["pairs"]
                measured_orders += 1
            else:
                block_price += pair_quote(panel, i, pair, prices)
        affordable = (
            int((allowance + 1e-10) / block_price)
            if block_price > 0 and allowance / block_price < 2**32
            else None
        )
        funded_n = 1 << (affordable.bit_length() - 1) if affordable else affordable
        rows.append(
            {
                "mode": mode,
                "pair": list(pair),
                "orders": orders,
                "first_block_usd": block_price,
                "measured_pairs": measured,
                "measured_orders": measured_orders,
                "affordable_pairs": (funded_n * len(orders) if funded_n is not None else None),
                "concordant_pairs": target * len(orders) if target is not None else None,
                "concordant_usd": target * block_price if target is not None else None,
                "directional_pairs": directional * len(orders) if directional is not None else None,
                "directional_usd": directional * block_price if directional is not None else None,
            }
        )
    return rows


def mode_comparison(
    panel: BundlePanel,
    orders: list[tuple[str, ...]],
    original_order: tuple[str, ...],
    pair: Pair | None,
    prices: Json,
    history: list[Json],
    alpha: float,
    margin: float,
    allowance: float,
    *,
    exact_order: bool = False,
) -> Json:
    chosen = fixed_order(orders, original_order, pair)
    selections: dict[OrderMode, list[Json]] = {
        "fixed": comparisons(panel, [tuple(chosen["order"])])
    }
    if not exact_order:
        selections["all"] = comparisons(panel, orders)
    quotes = []
    for mode, questions in selections.items():
        quotes.extend(
            _fresh_quotes(mode, questions, panel, prices, history, alpha, margin, allowance)
        )
    return {
        "fresh_allowance_usd": allowance,
        "representative": chosen,
        "quotes": quotes,
    }


def describe_mode_quotes(preview: Json, echo: Callable[[str], None]) -> None:
    title = (
        "Selected order"
        if {r["mode"] for r in preview["quotes"]} == {"fixed"}
        else "Order modes at the same thresholds"
    )
    echo(
        f"{title} | fresh start | up to "
        f"${preview['fresh_allowance_usd']:.2f} per question if funded alone, "
        "before the invocation cap."
    )
    fixed = preview["representative"]
    echo(f"  Fixed order | {' → '.join(fixed['order'])}")
    if fixed["nonadjacent_pairs"]:
        echo("    Nonadjacent here | " + ", ".join("+".join(p) for p in fixed["nonadjacent_pairs"]))
    for r in preview["quotes"]:
        n = len(r["orders"])
        target = (
            f"{r['concordant_pairs']:,} pairs ~${r['concordant_usd']:.2f}"
            if r["concordant_pairs"] is not None
            else "beyond sizing range"
        )
        capacity = f"{r['affordable_pairs']:,}" if r["affordable_pairs"] is not None else "unknown"
        change = (
            f"{r['directional_pairs']:,} pairs ~${r['directional_usd']:.2f}"
            if r["directional_pairs"] is not None
            else "beyond sizing range"
        )
        unit = "pair" if n == 1 else "pairs"
        echo(
            f"  {r['mode']} | {'+'.join(r['pair'])} | first block {n} {unit} "
            f"~${r['first_block_usd']:.2f} | {capacity} pairs affordable at checkpoints"
        )
        echo(f"    If every pair agrees, {target} | if all pairs gain or all lose, {change}")
        echo(f"    {r['measured_pairs']} priced pairs cover {r['measured_orders']}/{n} orders.")
    echo(
        "Missing cost measurements use the per-call forecast. Discordant outcomes can require "
        "more pairs. Each mode has its own confidence statement."
    )
