"""Prespecified decisions for paired binary events at a fixed horizon or sequentially."""

from __future__ import annotations

import math
from typing import Any

from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.paired_score import METHOD, sufficient_pairs
from brao.calibration.rank_metrics import rank_hit, shortlist_recommended
from brao.category.scenario_policy import CLOSING
from brao.errors import ConfigError


def primary_plan(
    kind: str,
    goal: str,
    method: str,
    metric: str,
    turn: str,
    margin: float | None,
    width: float | None,
    hits_at: list[int],
) -> dict[str, Any]:
    goals = {"precision", "equivalence" if kind == "agreement" else "improvement"}
    if goal not in goals or method not in {"fixed", "sequential"}:
        raise ConfigError(f"choose a goal from {sorted(goals)} and method fixed or sequential")
    if not metric.startswith("verification:") and metric not in {
        "recommended",
        "mentioned",
        *(f"hits@{k}" for k in hits_at),
    }:
        raise ConfigError("choose recommended, mentioned or a configured hits@K")
    if turn != "final" and (not turn.isdecimal() or int(turn) < 1 or str(int(turn)) != turn):
        raise ConfigError("--turn must be final or a positive answer number")
    for value, applicable, flag in (
        (margin, goal == "equivalence", "--margin-pp"),
        (width, goal == "precision", "--half-width-pp"),
    ):
        if flag == "--half-width-pp" and value is None:
            continue
        if applicable and (value is None or not math.isfinite(value) or not 0 < value <= 100):
            raise ConfigError(f"this goal requires {flag} between 0 and 100 pp (exclusive of 0)")
        if not applicable and value is not None:
            raise ConfigError(f"{flag} does not apply to this goal")
    return {
        "goal": goal,
        "method": method,
        "metric": metric,
        "turn": turn,
        "margin_pp": margin,
        "half_width_pp": width,
    }


def checks_after_each_pair(plan: dict[str, Any]) -> bool:
    return plan["method"] == "sequential" and (
        plan["goal"] != "precision" or plan["half_width_pp"] is not None
    )


def verdict(plan: dict[str, Any], change: dict[str, Any]) -> str:
    if plan["goal"] == "precision" and plan["half_width_pp"] is None:
        return "Interval estimate"
    interval = change["difference_interval_pp"]
    if not interval:
        return "Inconclusive"
    low, high = interval
    if plan["goal"] == "improvement":
        if low > 0:
            return "Improvement"
        if high < 0:
            return "Decline"
    elif plan["goal"] == "equivalence":
        margin = plan["margin_pp"]
        if -margin <= low and high <= margin:
            return "Equivalent within margin"
        if low > margin or high < -margin:
            return "Outside agreement margin"
    else:
        left, right = change["observed_difference_bounds_pp"]
        if max(right - low, high - left) <= plan["half_width_pp"]:
            return "Requested precision reached"
    return "Inconclusive"


def ordinary_reach(receipt: dict[str, Any], step: str) -> bool | None:
    for item in receipt.get("turns", []):
        if str(item["turn"]) == step:
            return not (item.get("closing") or item.get("topic") == CLOSING)
    if receipt.get("outcome_run_key") or receipt.get("outcome") in {
        "pruned",
        "recommended",
        "not_recommended",
    }:
        return False
    return None


def receipt_event(receipt: dict[str, Any], plan: dict[str, Any]) -> bool | None:
    metric, step = plan["metric"], plan["turn"]
    final = step == "final"
    if not final and ordinary_reach(receipt, step) is False:
        return False
    outcome = receipt.get("outcome")
    for item in receipt.get("turns", []):
        if not item.get("answered"):
            continue
        if final:
            if item.get("run_key") != receipt.get("outcome_run_key"):
                continue
        elif str(item["turn"]) != step or item.get("closing") or item.get("topic") == CLOSING:
            continue
        if metric == "mentioned":
            value = item.get("mention", item.get("mentioned"))
            return value if isinstance(value, bool) else None
        recommended = shortlist_recommended(item)
        if final and outcome in ("pruned", "recommended", "not_recommended"):
            recommended = outcome == "recommended"
        return (
            recommended
            if metric == "recommended"
            else rank_hit(recommended, item.get("rank"), int(metric[5:]), item.get("rank_bounds"))
        )
    if final and outcome in ("pruned", "not_recommended") and metric != "mentioned":
        return False
    if final and metric == "recommended" and outcome == "recommended":
        return True
    return None


def plan_forecast(
    plan: dict[str, Any], alpha: float, pair_price: float, budget: float, capacity: int | None
) -> dict[str, Any]:
    """Full-length quote. Precision gives a sufficient bound for fully observed pairs."""
    affordable = max(0, int(budget / pair_price)) if pair_price > 0 else capacity
    n = min(capacity, affordable) if capacity is not None and affordable is not None else affordable
    result: dict[str, Any] = {
        "estimated_pairs_within_budget": n,
        "estimated_usd_per_pair": pair_price,
    }
    if plan.get("interval_method") == METHOD:
        # A gain count alone no longer determines significance. Concordant
        # positives and negatives also affect the paired score interval.
        if plan["goal"] == "precision" and plan["half_width_pp"] is not None:
            count = sufficient_pairs(alpha, plan["half_width_pp"])
            result.update(
                sufficient_complete_pairs=count, sufficient_estimated_usd=count * pair_price
            )
        return result
    if plan["goal"] == "precision" and plan["half_width_pp"] is not None:
        # The Jeffreys density dominates 2/pi times a uniform density. The latter
        # mixes at least max(likelihood)/(n+1). Pinsker then bounds each
        # Bernoulli endpoint's distance from its sample proportion. Sum both
        # distances for the gain-minus-loss interval at alpha/2 per component.
        def sufficient(count: int) -> bool:
            return 100 * math.sqrt(2 * math.log(math.pi * (count + 1) / alpha) / count) <= float(
                plan["half_width_pp"]
            )

        low, high = 0, 1
        while high < 2**40 and not sufficient(high):
            high *= 2
        if sufficient(high):
            while high - low > 1:
                mid = (low + high) // 2
                if sufficient(mid):
                    high = mid
                else:
                    low = mid
            result.update(
                sufficient_complete_pairs=high, sufficient_estimated_usd=high * pair_price
            )
    elif n and plan["goal"] == "improvement":
        # With zero losses, invert the same interval used at collection time.
        loss = binary_interval_pct(0, n, alpha / 2)
        assert loss is not None
        low, high = 0, n + 1
        while high - low > 1:
            mid = (low + high) // 2
            gain = binary_interval_pct(mid, n, alpha / 2)
            assert gain is not None
            if gain[0] > loss[1]:
                high = mid
            else:
                low = mid
        result["minimum_gains_if_zero_losses"] = high if high <= n else None
    return result


def price_fixed_sample(
    forecast: dict[str, Any],
    target: int,
    saved: list[float],
    fresh: list[float],
    allowance: float,
    *,
    resumed: bool,
) -> None:
    """Price the saved prefix once, then the round-robin native + replay schedule."""
    from itertools import accumulate

    prefix = list(accumulate(saved, initial=0.0))

    def cost(n: int) -> float:
        if n <= len(saved):
            return prefix[n]
        rounds, tail = divmod(n - len(saved), len(fresh))
        return prefix[-1] + rounds * sum(fresh) + sum(fresh[:tail])

    forecast.update(planned_pairs=target, planned_usd=cost(target))
    if sufficient := forecast.get("sufficient_complete_pairs"):
        # A replay-only report or a shorter preview has no price for the
        # remaining assignments. Avoid extrapolating a replay-only price.
        if sufficient <= len(saved) or fresh:
            forecast["sufficient_estimated_usd"] = cost(sufficient)
        else:
            forecast.pop("sufficient_estimated_usd", None)
    if resumed:
        # The allowance is a remaining balance, while the schedule starts at
        # pair one. Repricing a partially paid pair requires the ledger.
        forecast.pop("estimated_pairs_within_budget", None)
        return
    low, high = 0, target + 1
    while high - low > 1:
        mid = (low + high) // 2
        if cost(mid) <= allowance:
            low = mid
        else:
            high = mid
    forecast["estimated_pairs_within_budget"] = low


def describe_plan(plan: dict[str, Any], forecast: dict[str, Any]) -> str:
    target = ""
    if plan["margin_pp"] is not None:
        target = f" within ±{plan['margin_pp']:g} pp"
    if plan["half_width_pp"] is not None:
        target = f" to ±{plan['half_width_pp']:g} pp"
    if plan["goal"] == "precision" and plan["half_width_pp"] is None:
        target = " with no width target"
    text = f"{plan['method']} · {plan['metric']} at {plan['turn']} · {plan['goal']}{target}."
    if "planned_usd" in forecast:
        text += (
            f" Estimated full sample cost for {forecast['planned_pairs']} pairs "
            f"from the start of collection: ${forecast['planned_usd']:.2f}."
        )
    else:
        text += f" Full-length estimate ${forecast['estimated_usd_per_pair']:.2f} per pair."
    if "estimated_pairs_within_budget" in forecast:
        affordable = forecast["estimated_pairs_within_budget"]
        text += f" Approximately {affordable} pairs within the allowance."
    if plan.get("interval_method") == METHOD:
        text += " Paired Newcombe score interval at the fixed target."
    if "sufficient_complete_pairs" in forecast:
        count = forecast["sufficient_complete_pairs"]
        text += f" Conservative sufficient count: {count} fully observed pairs"
        if "sufficient_estimated_usd" in forecast:
            text += f" (approximately ${forecast['sufficient_estimated_usd']:.2f})"
        text += "."
    elif forecast.get("minimum_gains_if_zero_losses"):
        gains = forecast["minimum_gains_if_zero_losses"]
        text += f" At that sample, {gains} gains with zero losses would establish improvement."
    return text
