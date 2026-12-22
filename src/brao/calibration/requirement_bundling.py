"""Matched comparisons of reviewed message boundaries for the seller's final recommendation."""

from collections import defaultdict
from itertools import combinations
from typing import Any

from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.levels import error_probability
from brao.category.dialogues import BuyerTurn

Order = tuple[str, ...]
Layout = tuple[int, ...]
Outcomes = dict[int, str]


def _paired_order(
    order: Order, repeats: list[int], baseline: Outcomes, comparison: Outcomes, alpha: float
) -> dict[str, Any]:
    # The signed difference equals P(gain) - P(loss). Use the mixture sequences
    # of Howard et al. (2021), doi:10.1214/20-AOS1991, for both paired events.
    gains = losses = possible_gains = possible_losses = unknown = 0
    binary = {"recommended": 1, "not_recommended": 0, "pruned": 0}
    for repeat in repeats:
        a = binary.get(baseline.get(repeat, "unknown"))
        b = binary.get(comparison.get(repeat, "unknown"))
        gains += a == 0 and b == 1
        losses += a == 1 and b == 0
        possible_gains += a != 1 and b != 0
        possible_losses += a != 0 and b != 1
        unknown += a is None or b is None
    n = len(repeats)
    bounds = [-100.0, 100.0]
    if n:
        # Monotonicity in the hit count covers every completion of missing pairs.
        def limits(hits: int) -> tuple[float, float]:
            interval = binary_interval_pct(hits, n, alpha)
            assert interval is not None
            return interval

        bounds = [
            limits(gains)[0] - limits(possible_losses)[1],
            limits(possible_gains)[1] - limits(losses)[0],
        ]
    return {
        "order": list(order),
        "assigned_pairs": n,
        "gains": gains,
        "losses": losses,
        "unknown_pairs": unknown,
        "difference_pp": 100 * (gains - losses) / n if n and not unknown else None,
        "interval_pp": bounds,
    }


def bundling_results(
    turns: dict[str, BuyerTurn], design: dict[str, Any], point: dict[str, Any]
) -> list[dict[str, Any]]:
    """Within each ending and arm, compare layouts only on their common clause orders."""
    if not point.get("final_outcomes"):
        return []
    paths: dict[tuple[str, str | None], dict[Layout, dict[Order, BuyerTurn]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for key in design.get("dialogues", {}):
        turn = turns.get(key)
        if not turn or not turn.requirement_groups:
            continue
        brief = design["briefs"][turn.brief]
        if not (brief.get("dialogue_lengths") or brief.get("schedules")):
            continue
        groups = turn.requirement_groups
        order = tuple(clause for group in groups for clause in group)
        paths[turn.brief, turn.competitor][tuple(map(len, groups))][order] = turn

    if not any(len(layouts) >= 2 for layouts in paths.values()):
        return []
    samples = {
        (row["brief"], row["scenario"], row["harness"]): {
            d["repeat"]: d["final_outcome"] for d in row["dialogues"]
        }
        for row in point.get("final_outcomes", [])
    }
    assignments = [set(ids) for ids in point.get("assignments", [])]
    rounds = point["rounds"]
    results = []
    for (brief_id, rival), layouts in paths.items():
        pairs = [
            (a, b, sorted(layouts[a].keys() & layouts[b].keys()))
            for a, b in combinations(sorted(layouts, key=lambda layout: (len(layout), layout)), 2)
        ]
        # Simultaneous over all declared contrasts and their common orders in this
        # brief / arm / ending. No independence between sibling paths is required.
        tests = sum(len(orders) for _, _, orders in pairs)
        arms = sorted({arm for brief, _, arm in samples if brief == brief_id})
        for arm in arms:
            for a, b, orders in pairs:
                rows = []
                used: set[int] = set()
                for order in orders:
                    first, second = layouts[a][order], layouts[b][order]
                    repeats = [
                        i
                        for i in range(rounds)
                        if not assignments or {first.id, second.id} <= assignments[i]
                    ]
                    used.update(repeats)
                    rows.append(
                        _paired_order(
                            order,
                            repeats,
                            samples.get((brief_id, first.scenario, arm), {}),
                            samples.get((brief_id, second.scenario, arm), {}),
                            error_probability(design["confidence"]) / (2 * tests),
                        )
                    )
                estimates = [r["difference_pp"] for r in rows if r["difference_pp"] is not None]
                results.append(
                    {
                        "brief": brief_id,
                        "arm": arm,
                        "ending": rival,
                        "baseline_layout": list(a),
                        "comparison_layout": list(b),
                        "orders": rows,
                        "independent_rounds": len(used),
                        "assigned_pairs": sum(r["assigned_pairs"] for r in rows),
                        "unknown_pairs": sum(r["unknown_pairs"] for r in rows),
                        "difference_pp": sum(estimates) / len(rows)
                        if rows and len(estimates) == len(rows)
                        else None,
                        "interval_pp": [
                            sum(r["interval_pp"][i] for r in rows) / len(rows) for i in (0, 1)
                        ]
                        if rows
                        else None,
                    }
                )
    return results
