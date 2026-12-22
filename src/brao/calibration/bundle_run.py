"""Budgeted, resumable collection of fresh paired requirement layouts."""

from __future__ import annotations

import random
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy import Engine

from brao.calibration.branch_collection import collect_starts
from brao.calibration.bundle_design import (
    BundlePanel,
    comparisons,
    feasibility,
    pair_quote,
    verdict,
)
from brao.calibration.bundle_preview import price_index
from brao.calibration.company_check import bind_check_plan
from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.requirement_bundling import _paired_order
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError, ProvidersUnavailable
from brao.storage import schema as t

Json = dict[str, Any]
Journal = tuple[dict[int, Json], set[int], dict[int, Json]]


async def collect_matched_block(
    panel: BundlePanel,
    question: Json,
    contrast_index: int,
    receipts: dict[int, Json],
    missing: list[tuple[int, int]],
    jobs: int,
    engine: Engine,
    experiment: str,
    remaining: Callable[[], float],
    observe: Callable[[int, int, bool], Awaitable[Json | None]],
) -> None:
    async def collect_pair(p: int, i: int, funded: bool) -> Json | None:
        ids = question["pair"]
        paths = (i, panel.grouped[i, (ids[0], ids[1])])
        # Alternate which layout goes first. Both arms share only this pair's fresh repeat.
        for side in (0, 1) if p % 2 == 0 else (1, 0):
            key = 2 * p + side
            if key in receipts:
                continue
            obs = await observe(p, paths[side], funded and remaining() > 0)
            if obs is None:
                return None
            prior_cost = receipts.get(2 * p + 1 - side, {}).get("cost_usd", 0.0)
            row = {
                **obs,
                "order": i,
                "endpoint": panel.catalog.endpoints[paths[side]],
                "layout": "grouped" if side else "separate",
                "pair_id": p,
                "contrast": contrast_index,
                "cost_usd": max(0.0, obs["cost_usd"] - prior_cost),
            }
            with engine.begin() as conn:
                conn.execute(
                    t.dialogue_starts.insert().values(
                        experiment=experiment, stage=panel.catalog.stage, start=key, observation=row
                    )
                )
            receipts[key] = row
        return {}

    await collect_starts(
        missing, jobs, panel.catalog.mode == "adaptive", remaining, collect_pair, lambda *_: None
    )


def paired_block_quote(
    allocation: Json, pairs: list[tuple[int, int]], missing: list[tuple[int, int]], admitted: bool
) -> Json:
    units = dict(zip(allocation["orders"], allocation["unit_usd"], strict=True))
    return {
        "contrast": allocation["contrast"],
        "paired_repeats": len(pairs),
        "remaining_pairs": len(missing),
        "estimated_usd": sum(units[i] for _, i in missing),
        "admitted": admitted,
    }


def score_checkpoint(
    state: Json,
    orders: list[tuple[str, ...]],
    samples: dict[int, list[tuple[Json, Json]]],
    n: int,
    event_alpha: float,
    margin: float,
) -> None:
    by_order = []
    for i, position in zip(state["orders"], state["positions"], strict=True):
        results = samples[i]
        a_out = {r: a["outcome"] for r, (a, _) in enumerate(results)}
        b_out = {r: b["outcome"] for r, (_, b) in enumerate(results)}
        row = _paired_order(orders[i], list(range(n)), a_out, b_out, event_alpha)
        row.update(
            first_changed_buyer_turn=position,
            separate_recommended=sum(x == "recommended" for x in a_out.values()),
            grouped_recommended=sum(x == "recommended" for x in b_out.values()),
            separate_unknown=sum(x == "unknown" for x in a_out.values()),
            grouped_unknown=sum(x == "unknown" for x in b_out.values()),
        )
        by_order.append(row)
        measured = sum(a["cost_usd"] + b["cost_usd"] for a, b in results)
        if measured > 0:
            state["prices"][i] = measured / n
    count = len(by_order)
    interval = [sum(r["interval_pp"][side] for r in by_order) / count for side in (0, 1)]
    state.update(
        complete_per_order=n,
        by_order=by_order,
        interval_pp=interval,
        difference_pp=sum(r["difference_pp"] for r in by_order) / count
        if all(r["difference_pp"] is not None for r in by_order)
        else None,
        decision=verdict(interval[0], interval[1], margin),
    )


async def run_bundles(
    panel: BundlePanel,
    selected_orders: list[tuple[str, ...]],
    frozen: Json | None,
    journal: Journal,
    *,
    engine: Engine,
    experiment: str,
    prices: Json,
    alpha: float,
    margin: float,
    available: Callable[[], float],
    remaining: Callable[[], float],
    observe: Callable[[int, int, bool], Awaitable[Json | None]],
    bind_primary: Callable[[], None],
    read_only: bool,
    one_block: bool,
    jobs: int,
    echo: Callable[[str], None],
) -> tuple[Json, BudgetCapReached | CheckpointRequired | ProvidersUnavailable | None]:
    c = panel.catalog
    orders = [tuple(o) for o in panel.catalog.design["orders"]]
    catalog = comparisons(panel, selected_orders)
    design = {
        "catalog": catalog,
        "templates": panel.fingerprint,
        "alpha": alpha,
        "margin_pp": margin,
    }
    if frozen is not None and frozen != design:
        raise ConfigError(
            "the frozen bundling comparisons differ from the selected reviewed orders"
        )
    receipts, admitted, allocations = journal
    if set(allocations) != admitted or admitted != set(range(len(admitted))):
        raise ConfigError("incomplete bundling block journal")
    if frozen is None and (receipts or admitted):
        raise ConfigError("bundling observations have no frozen comparison catalog")
    no_adjacent = "selected pair is nonadjacent in every fixed order"
    adjacent_hint = "Use --orders all to test it in eligible reviewed orders."
    if not catalog and not read_only:
        raise ConfigError(f"The {no_adjacent}. {adjacent_hint}")
    if catalog and not read_only and frozen is None:
        bind_primary()
        bind_check_plan(c.tree.study, c.stage, design, save=True)
        frozen = design
    event_alpha = alpha / (2 * sum(len(q["orders"]) for q in catalog)) if catalog else None
    limits = feasibility(event_alpha, margin) if event_alpha is not None else {}
    history = price_index(prices.get("matched_pair_history", []))
    states: list[Json] = []
    for q in catalog:
        pair = q["pair"][0], q["pair"][1]
        states.append(
            {
                **q,
                "complete_per_order": 0,
                "decision": "unresolved",
                "difference_pp": None,
                "interval_pp": [-100.0, 100.0],
                "by_order": [],
                "prices": {
                    i: history[i, pair]["mean_usd"]
                    if (i, pair) in history
                    else pair_quote(panel, i, pair, prices)
                    for i in q["orders"]
                },
            }
        )
    samples: list[dict[int, list[tuple[Json, Json]]]] = [
        {i: [] for i in q["orders"]} for q in catalog
    ]
    cursor = wave = 0
    completed_new = False
    pending: Json | None = None
    error: BudgetCapReached | CheckpointRequired | ProvidersUnavailable | None = None
    status = "ready"
    while True:
        if wave in admitted:
            alloc = allocations[wave]
            index = alloc["contrast"]
        else:
            if any(k >= 2 * cursor for k in receipts):
                raise ConfigError("bundling receipt has no admitted pair")
            open_ids = [i for i, state in enumerate(states) if state["decision"] == "unresolved"]
            open_ids.sort(key=lambda i: states[i]["complete_per_order"])
            if not open_ids:
                status = "resolved" if catalog else no_adjacent
                break
            balance = available()

            def cost(i: int) -> float:
                return float(
                    max(1, states[i]["complete_per_order"]) * sum(states[i]["prices"].values())
                )

            affordable = [i for i in open_ids if cost(i) <= balance + 1e-10]
            index = (affordable or open_ids)[0]
            state = states[index]
            alloc = {
                "contrast": index,
                "before": state["complete_per_order"],
                "repeats": max(1, state["complete_per_order"]),
                "orders": state["orders"],
                "unit_usd": [state["prices"][i] for i in state["orders"]],
            }
        state = states[index]
        if (
            state["decision"] != "unresolved"
            or alloc["orders"] != state["orders"]
            or alloc["before"] != state["complete_per_order"]
            or alloc["repeats"] != max(1, alloc["before"])
        ):
            raise ConfigError("bundling block disagrees with its frozen checkpoint")
        schedule = []
        for r in range(alloc["repeats"]):
            members = list(alloc["orders"])
            random.Random(f"bundle-v1/{c.design['seed']}/{wave}/{r}").shuffle(members)
            schedule.extend(members)
        pairs = list(enumerate(schedule, cursor))
        missing = [(p, i) for p, i in pairs if 2 * p not in receipts or 2 * p + 1 not in receipts]

        newly_collected = bool(missing)
        if missing:
            pending = paired_block_quote(alloc, pairs, missing, wave in admitted)
            if one_block and completed_new:
                status = "one block complete"
                break
            if wave not in admitted and pending["estimated_usd"] > available() + 1e-10:
                status = "budget cannot fund the next complete paired block"
                break
            if read_only:
                status = "partial paired block" if wave in admitted else "ready"
                break
            if wave not in admitted and remaining() <= 0:
                status = "invocation budget reached"
                break
            if wave not in admitted:
                with engine.begin() as conn:
                    keys = {"experiment": experiment, "stage": c.stage, "wave": wave}
                    conn.execute(t.dialogue_waves.insert().values(**keys))
                    conn.execute(t.dialogue_allocations.insert().values(**keys, allocation=alloc))
                admitted.add(wave)
                allocations[wave] = alloc
            echo(
                f"Bundling block {wave + 1} | {' + '.join(state['pair'])} | "
                f"{len(missing)} matched pairs"
            )

            try:
                await collect_matched_block(
                    panel,
                    state,
                    index,
                    receipts,
                    missing,
                    jobs,
                    engine,
                    experiment,
                    remaining,
                    observe,
                )
            except (BudgetCapReached, ProvidersUnavailable, CheckpointRequired) as exc:
                error = exc
            missing = [
                (p, i) for p, i in missing if 2 * p not in receipts or 2 * p + 1 not in receipts
            ]
            if missing:
                status = "interrupted" if error else "partial paired block"
                pending = paired_block_quote(alloc, pairs, missing, wave in admitted)
                break
            completed_new = True
        for p, i in pairs:
            a, b = receipts[2 * p], receipts[2 * p + 1]
            if any(
                row["order"] != i
                or row["contrast"] != index
                or row["pair_id"] != p
                or row["layout"] != layout
                for row, layout in ((a, "separate"), (b, "grouped"))
            ):
                raise ConfigError("bundling receipt disagrees with its frozen assignment")
            samples[index][i].append((a, b))
        n = alloc["before"] + alloc["repeats"]
        assert event_alpha is not None
        score_checkpoint(state, orders, samples[index], n, event_alpha, margin)
        cursor += len(pairs)
        wave += 1
        pending = None
        if newly_collected and all(
            receipts[2 * p + s]["outcome"] == "unknown" and receipts[2 * p + s]["cost_usd"] == 0
            for p, _ in pairs
            for s in (0, 1)
        ):
            status = "no priced or observable outcomes in the last paired block"
            break

    balance = available()
    for i, state in enumerate(states):
        price = sum(state["prices"].values())
        n = state["complete_per_order"]
        state["pair_labels"] = [panel.labels.get(key, key) for key in state["pair"]]
        state["next_block_usd"] = (
            (
                pending["estimated_usd"]
                if pending and pending["contrast"] == i
                else max(1, n) * price
            )
            if state["decision"] == "unresolved"
            else None
        )
        state["feasibility"] = {
            **limits,
            "usd_per_balanced_repeat": price,
            "small_floor_usd": None
            if limits["small_min_repeats"] is None
            else price * limits["small_min_repeats"],
            "directional_floor_usd": None
            if limits["directional_min_repeats"] is None
            else price * limits["directional_min_repeats"],
        }
        partial = bool(pending and pending["contrast"] == i and pending["admitted"])
        prerequisite = (
            pending["estimated_usd"]
            if pending and pending["admitted"] and pending["contrast"] != i
            else 0.0
        )
        funds = max(0.0, balance - prerequisite)
        state["feasibility"]["prerequisite_usd"] = prerequisite
        if (
            not partial
            and price > 0
            and funds / price < 2**32
            and state["decision"] == "unresolved"
        ):
            assert event_alpha is not None
            funded_count = n + int((funds + 1e-10) / price)
            max_repeats = 1 << (funded_count.bit_length() - 1) if funded_count else 0
            bounds = binary_interval_pct(0, max_repeats, event_alpha) if max_repeats else None
            state["feasibility"]["affordable_per_order_if_funded_alone"] = max_repeats
            if all(
                not (r["gains"] or r["losses"] or r["unknown_pairs"]) for r in state["by_order"]
            ):
                state["feasibility"]["all_concordant_half_width_pp"] = bounds[1] if bounds else None
                target = limits["small_attainable_repeats"]
                if target is not None:
                    count = max(0, target - n)
                    state["feasibility"]["additional_concordant_pairs"] = count * len(
                        state["orders"]
                    )
                    state["feasibility"]["additional_concordant_usd"] = count * price
        for name, target in (
            ("small", limits["small_min_repeats"]),
            ("directional", limits["directional_min_repeats"]),
        ):
            state["feasibility"][name + "_checkpoint_fits"] = (
                max(0, target - n) * price <= funds + 1e-10
                if target is not None and not partial
                else None
            )
    return {
        "status": status,
        "detail": str(error) if error else adjacent_hint if not catalog else "",
        "frozen": frozen is not None,
        "event_alpha": event_alpha,
        "alpha": alpha,
        "available_usd": balance,
        "complete_blocks": wave,
        "complete_pairs": cursor,
        "next_block": pending,
        "comparisons": states,
        "receipts": [receipts[i] for i in sorted(receipts)],
    }, error


def describe_bundling(report: Json, echo: Callable[[str], None]) -> None:
    d, result = report["design"], report["bundling"]
    setup = d["bundling"]
    mode = setup["order_mode"]
    if mode == "fixed":
        echo("Order mode: fixed (representative) | each estimate applies to its selected order.")
        chosen = setup["representative"]
        echo(
            f"  {' → '.join(chosen['order'])} | one of {chosen['reviewed_orders']} reviewed orders"
        )
        if chosen["nonadjacent_pairs"]:
            echo(
                "    Nonadjacent in this order: "
                + ", ".join("+".join(p) for p in chosen["nonadjacent_pairs"])
            )
    else:
        echo("Order mode: all | equal weight for every eligible reviewed order in each estimate.")
    echo(
        f"Bundling budget ${d['budget_usd']:.2f} | {d['confidence']:g}% simultaneous confidence "
        "across these paired comparisons."
    )
    if setup.get("scenario"):
        echo(f"Local comparison on {setup['scenario']}. Each pair uses that exact order.")
    if setup["pair"]:
        echo(f"Focused pair | {' + '.join(setup['pair'])}.")
    echo(
        f"Bundling | {result['complete_pairs']} complete matched pairs "
        f"in statistical checkpoints | "
        f"{result['complete_blocks']} complete blocks"
    )
    for row in result["comparisons"]:
        positions = ", ".join(str(i) for i in sorted(set(row["positions"])))
        echo(
            f"  {' + '.join(row['pair_labels'])} ({','.join(row['pair'])}) | "
            f"{len(row['orders'])} eligible orders | "
            f"changed message positions {positions} | {row['decision']}"
        )
        if row["by_order"]:
            records = row["by_order"]
            total = sum(r["assigned_pairs"] for r in records)
            sep = sum(r["separate_recommended"] for r in records)
            grp = sum(r["grouped_recommended"] for r in records)
            unknown = sum(r["unknown_pairs"] for r in records)
            point = "unknown" if row["difference_pp"] is None else f"{row['difference_pp']:+.1f} pp"
            lo, hi = row["interval_pp"]
            echo(
                f"    Separate {sep}/{total}, grouped {grp}/{total} confirmed recommendations | "
                f"{unknown} unknown pairs | change {point} [{lo:+.1f}, {hi:+.1f}] pp"
            )
        f = row["feasibility"]
        if row["next_block_usd"] is not None:
            echo(f"    Next balanced block ~${row['next_block_usd']:,.2f}.")
        if f["prerequisite_usd"]:
            echo(
                f"    Another pair has an unfinished block (~${f['prerequisite_usd']:.2f}) "
                "to complete first."
            )
        if (affordable_n := f.get("affordable_per_order_if_funded_alone")) is not None:
            if affordable_n:
                echo(
                    f"    If funded alone: up to {affordable_n:,} pairs/order at scheduled checks."
                )
                if (width := f.get("all_concordant_half_width_pp")) is not None:
                    echo(f"    If every pair agrees: ±{width:.1f} pp.")
            else:
                echo("    The available balance cannot fund the first balanced checkpoint.")
        for kind, title in (
            ("small", f"Within ±{d['tolerance_pp']:g} pp"),
            ("directional", f"Increase/decrease beyond {d['tolerance_pp']:g} pp"),
        ):
            n, usd = f[kind + "_min_repeats"], f[kind + "_floor_usd"]
            if n is None or usd is None:
                echo(f"    {title} | checkpoint exceeds the sizing range.")
                continue
            fits = f[kind + "_checkpoint_fits"]
            funding = (
                "best-case checkpoint already reached"
                if row["complete_per_order"] >= n
                else "partial block in progress"
                if fits is None
                else "checkpoint fits if funded alone"
                if fits
                else "over available budget at this price"
            )
            echo(
                f"    {title} | at least {n:,} pairs/order | "
                f"~${usd:,.2f} from a fresh start | {funding}"
            )
        sufficient = f["small_attainable_repeats"]
        if row["complete_per_order"] and "additional_concordant_usd" in f:
            echo(
                f"    If every subsequent pair also agrees: "
                f"{f['additional_concordant_pairs']:,} more pairs "
                f"~${f['additional_concordant_usd']:.2f} "
                "from the completed checkpoint to the tolerance."
            )
        if sufficient and sufficient != f["small_min_repeats"]:
            cost = sufficient * f["usd_per_balanced_repeat"]
            echo(
                "    The small-effect size above is a lower bound. If every pair agrees, "
                f"{sufficient:,} pairs/order suffice (~${cost:,.2f})."
            )
    if (pending := result["next_block"]) and pending["admitted"]:
        done = pending["paired_repeats"] - pending["remaining_pairs"]
        echo(
            f"Current block | {done}/{pending['paired_repeats']} matched pairs complete. "
            "The remaining quote allows the full price of each unfinished pair. "
            "Resume reuses its saved replies and charges only new calls."
        )
    echo(
        "Prices use completed matched pairs where available and per-call forecasts elsewhere. "
        "Actual outcomes can require more repeats. The preview gives no probability of a decision."
    )
    echo(f"Bundling status: {result['status']}.")
