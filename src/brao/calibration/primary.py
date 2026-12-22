"""Plan a finite family of contrasts before outcomes are available.

Each named scenario and each order starts a fresh dialogue in every balanced block.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from functools import lru_cache
from itertools import combinations
from statistics import NormalDist
from typing import Any

from brao.calibration.buyer_web import web_signal_labels
from brao.calibration.levels import confidence_fields, error_probability
from brao.calibration.paired_score import wilson
from brao.calibration.rank_metrics import hit_metrics
from brao.config.analysis import AnalysisPlan
from brao.errors import ConfigError

Record = dict[str, Any]


@dataclass(frozen=True)
class Path:
    name: str
    opening: str
    turns: int


def _radius(n: int, alpha: float, variance: float, sequential: bool) -> float:
    # For independent [0,1] strata, use the sum of squared weights / 4. Howard et al.
    # (2021), normal mixture boundary, doi:10.1214/20-AOS1991. rho fixed ex ante.
    if sequential:
        rho = 10.0
        return math.sqrt(variance * (n + rho) * (math.log1p(n / rho) - 2 * math.log(alpha))) / n
    return math.sqrt(2 * variance * math.log(2 / alpha) / n)


def _half_width(method: str, n: int, alpha: float, variance: float) -> float:
    """Outcome-free upper bound on half the interval width, in proportions."""
    if method == "newcombe":
        # A Wilson endpoint w satisfies |w - p| <= z / (2 sqrt(n)).
        # Newcombe combines two such distances in quadrature.
        return -NormalDist().inv_cdf(alpha / 2) / math.sqrt(2 * n)
    return _radius(n, alpha, variance, method == "normal_mixture")


def precision_pp(plan: Record, n: int) -> float | None:
    """Bound the widest planned interval. An A minus B difference lies in [-1, 1]."""
    if n <= 0:
        return None
    alpha = plan["alpha_per_comparison"]
    widest = max(
        _half_width(p["interval_method"], n, alpha, p["variance"]) for p in plan["comparisons"]
    )
    return 100 * min(1.0, widest)


@lru_cache(maxsize=128)
def _size(method: str, width: float, alpha: float, variance: float) -> int:
    if width < 1e-6:
        raise ConfigError("half_width_pp is too small to plan this study")
    h = width / 100
    low, high = 0, 1
    while _half_width(method, high, alpha, variance) > h:
        high *= 2
        if high > 2**53:
            raise ConfigError("half_width_pp is too small to plan this study")
    while high - low > 1:
        mid = (low + high) // 2
        if _half_width(method, mid, alpha, variance) > h:
            low = mid
        else:
            high = mid
    return high


def plan(
    spec: AnalysisPlan,
    paths: Sequence[Path],
    *,
    collection: str,
    provider: str,
    box: str,
    hits_at: Iterable[int],
    confidence: float | None = None,
    repeats: int | None = None,
    frozen: Record | None = None,
    budget_preview: bool = False,
    verification_metrics: Iterable[str] = (),
) -> Record:
    """Expand first, then allocate one Bonferroni error budget to each distinct contrast."""
    if spec.confidence is not None and confidence is not None and spec.confidence != confidence:
        raise ConfigError("--confidence conflicts with analysis.confidence")
    level = confidence_fields(spec.confidence or confidence, frozen)["confidence"]
    saved = (frozen or {}).get("analysis", {})
    if (
        not spec.half_width_pp
        and (spec.method == "sequential" or not spec.repeats)
        and saved.get("half_width_pp")
    ):
        spec = spec.model_copy(update={"half_width_pp": saved["half_width_pp"]})
    if spec.repeats and repeats and repeats != spec.repeats:
        raise ConfigError("--repeats conflicts with analysis.repeats")
    if collection not in {"scenarios", "enumerate"}:
        raise ConfigError("primary comparisons require Scenarios or Enumerate")
    metrics = {
        "recommended",
        "mentioned",
        *hit_metrics(hits_at),
        *verification_metrics,
        *web_signal_labels(provider, box),
    }
    if len({p.name for p in paths}) != len(paths):
        raise ConfigError("primary comparisons require unique path names")
    pairs: list[Record] = []
    seen = set()
    for item in spec.primary_comparisons:
        # In an Enumerate funnel the last numbered slot and "final" are identical.
        if collection == "enumerate" and paths and item.turn == paths[0].turns:
            item = item.model_copy(update={"turn": "final"})
        if item.metric not in metrics:
            raise ConfigError(
                f"unavailable primary metric {item.metric}. Choose from {sorted(metrics)}"
            )
        openings = item.scope == "openings"
        if openings and collection == "scenarios":
            raise ConfigError("scope openings requires --enumerate")
        groups: dict[str, list[str]] = {}
        for path in paths:
            name = path.opening if openings else path.name
            if item.turn != "final" and item.turn > path.turns:
                if name in (item.a, item.b):
                    raise ConfigError(f"turn {item.turn} unavailable for {name}")
                continue
            # A common opening groups orders but each assignment keeps its own observations.
            groups.setdefault(name, []).append(path.name)
        for side in (item.a, item.b):
            if side is not None and side not in groups:
                raise ConfigError(f"unknown primary selection {side}. Choose from {list(groups)}")
        if len(groups) < 2:
            raise ConfigError(
                f"primary comparison needs distinct observations at turn {item.turn}. "
                "Select at least two assignments with different observations."
            )
        choices: Iterable[tuple[str, str]]
        if item.a is None:
            choices = combinations(groups, 2)
        else:
            choices = ((item.a, b) for b in ([item.b] if item.b else groups) if b != item.a)
        for a, b in choices:
            left, right = sorted(groups[a]), sorted(groups[b])
            key_pair = (item.metric, item.turn, frozenset((tuple(left), tuple(right))))
            if key_pair in seen:
                continue
            seen.add(key_pair)
            # Equal-weight means of fresh independent dialogues on each side.
            variance = (1 / len(left) + 1 / len(right)) / 4
            method = (
                "normal_mixture"
                if spec.method == "sequential"
                else "newcombe"
                if len(left) == len(right) == 1
                else "hoeffding"
            )
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "scope": item.scope,
                    "left": left,
                    "right": right,
                    "metric": item.metric,
                    "turn": str(item.turn),
                    "sampling": "independent",
                    "variance": variance,
                    "interval_method": method,
                }
            )
    alpha = error_probability(level) / len(pairs)
    size = None
    if spec.half_width_pp:
        for p in pairs:
            p["planned_for_precision"] = _size(
                p["interval_method"], spec.half_width_pp, alpha, p["variance"]
            )
        size = max(p["planned_for_precision"] for p in pairs)
    target = None
    if spec.method == "fixed":
        target = size or spec.repeats or repeats or saved.get("target")
        if not target and not budget_preview:
            raise ConfigError("fixed analysis requires half_width_pp, repeats or --repeats")
        if repeats and target != repeats:
            raise ConfigError("--repeats conflicts with the fixed precision target")
    return {
        "collection": collection,
        "sampling": "independent",
        "method": spec.method,
        "confidence": level,
        "half_width_pp": spec.half_width_pp,
        "family_size": len(pairs),
        "alpha_per_comparison": alpha,
        "adjustment": "bonferroni",
        "target": target,
        "planned_for_precision": size,
        "comparisons": pairs,
    }


def describe(plan: Record, echo: Callable[[str], None]) -> None:
    echo(
        f"Primary comparisons: {plan['family_size']} | {plan['sampling']} | {plan['method']} | "
        f"{plan['confidence']:g}% family confidence | "
        f"Bonferroni alpha {plan['alpha_per_comparison']:.6g} each"
    )
    for p in plan["comparisons"]:
        count = p.get("planned_for_precision")
        echo(
            f"  {p['scope']} | {p['a']} vs {p['b']} | {p['metric']} | "
            f"turn {p['turn']} | {p['sampling']} | {p['interval_method']}"
            + (f" | {count} repeats for precision" if count else "")
        )
    if plan["planned_for_precision"]:
        echo(
            f"Planned for ±{plan['half_width_pp']:g} pp with no unknowns: "
            f"{plan['planned_for_precision']} complete repeats."
        )
    if plan["target"]:
        echo(f"Fixed target: {plan['target']} repeats. Primary interval pending until then.")
    elif plan["method"] == "fixed":
        echo("Fixed sample preview only. Set a repeat count or precision before collection.")
    else:
        echo("Sequential intervals at checkpoints. Stop for budget, cap or joint precision.")


def describe_funding(
    plan: Record,
    complete: int,
    cap: int | None,
    price: float,
    remaining: float,
    echo: Callable[[str], None],
    *,
    budget_usd: float | None = None,
) -> None:
    if price <= 0 or not math.isfinite(price):
        echo("Budget precision unavailable without an estimated repeat price.")
        return

    def fit(usd: float) -> int:
        repeats = Decimal(str(usd)) / Decimal(str(price))
        return max(0, int(repeats.to_integral_value(rounding=ROUND_FLOOR)))

    unit = {
        "scenarios": "per scenario",
        "enumerate": "per order",
        "per_order": "per order",  # Earlier frozen plans.
    }[plan["collection"]]

    def precision(n: int, label: str) -> None:
        width = precision_pp(plan, n)
        if width is None:
            echo(f"{label} unavailable. No complete repeat fits.")
            return
        # Round outwards so the displayed precision never promises a tighter bound.
        half = math.ceil(width * 10) / 10
        echo(
            f"{label} at {n} {unit}: ±{half:.1f} pp "
            f"({plan['confidence']:g}% family confidence, widest planned A minus B interval)."
        )

    if budget_usd is not None:
        remaining = min(remaining, budget_usd)
    affordable = fit(remaining)
    if cap is not None:
        affordable = min(affordable, max(0, cap - complete))
    if complete:
        echo(f"Completed repeats: {complete}.")
    if budget_usd is not None and (requested := fit(budget_usd)) > affordable:
        precision(
            complete + requested, f"Illustrative precision with ${budget_usd:g} before limits"
        )
        if remaining < budget_usd:
            echo(f"The remaining study or provider budget is ${remaining:.2f}.")
        if cap is not None and fit(remaining) > max(0, cap - complete):
            echo(f"The current plan allows up to {cap} total repeats.")
    total = complete + affordable
    echo(
        f"Estimated additional complete repeats: {affordable} within ${remaining:.2f} "
        f"and the collection limit ({total} total)."
    )
    precision(total, "Budget precision")
    if total or (budget_usd is not None and fit(budget_usd)):
        echo("Planning bound on half the interval width at estimated prices, assuming no unknowns.")
    goal = plan["planned_for_precision"] or plan["target"]
    if plan["method"] == "fixed":
        if plan["target"] and total < plan["target"]:
            echo("A smaller fixed sample requires a separate plan. The primary CI stays pending.")
        elif not plan["target"] and total:
            echo(f"To freeze this sample, use --repeats {total} before collecting.")
    elif goal and goal < total:
        echo(
            f"Sequential collection can stop earlier. The ±{plan['half_width_pp']:g} pp "
            f"target needs up to {goal} repeats without unknowns, checked at checkpoints."
        )
    if goal:
        cost = max(0, goal - complete) * price
        echo(f"Estimated cost to reach {goal} repeats from here: ${cost:.2f}.")
        if goal > complete + affordable:
            echo("The current estimate falls short of the planned sample.")


def _newcombe_lower(a: float, b: float, n: int, alpha: float) -> float:
    # Independent score difference (Newcombe 1998, method 10, PMID 9595617).
    z = -NormalDist().inv_cdf(alpha / 2)
    return a - b - math.hypot(a - wilson(a, n, z)[0], wilson(b, n, z)[1] - b)


def evaluate(
    plan: Record,
    n: int,
    values: Callable[[str, str, str], Sequence[bool | None]],
) -> Record:
    """Use complete blocks only. Unknown event labels admit both binary outcomes."""
    target = plan["target"]
    if target and n > target:
        raise ConfigError("observations exceed the frozen primary target")
    ready = bool(n and (not target or n == target))
    alpha = plan["alpha_per_comparison"]
    results = []
    cache: dict[tuple[str, str, str], tuple[int, int]] = {}

    def arm(keys: list[str], turn: str, metric: str) -> Record:
        yes = unknown = 0
        for key in keys:
            k = (key, turn, metric)
            if k not in cache:
                series = values(*k)
                if len(series) != n:
                    raise ConfigError("incomplete primary comparison block")
                cache[k] = (series.count(True), series.count(None))
            y, u = cache[k]
            yes += y
            unknown += u
        return {"yes": yes, "unknown": unknown, "scheduled": n * len(keys)}

    for p in plan["comparisons"]:
        a, b = [arm(p[k], p["turn"], p["metric"]) for k in ("left", "right")]
        item = {
            k: p[k]
            for k in ("a", "b", "left", "right", "scope", "turn", "metric", "interval_method")
        }
        item.update(
            sampling=p["sampling"],
            planned_for_precision=p.get("planned_for_precision"),
            arm_a=a,
            arm_b=b,
            observed_pp=None,
            interval_pp=None,
        )
        if n:
            al, bl = a["yes"] / a["scheduled"], b["yes"] / b["scheduled"]
            ah, bh = al + a["unknown"] / a["scheduled"], bl + b["unknown"] / b["scheduled"]
            low, high = al - bh, ah - bl
            item["observed_pp"] = [100 * low, 100 * high]
            if ready:
                if p["interval_method"] == "newcombe":
                    lo = _newcombe_lower(al, bh, n, alpha)
                    hi = -_newcombe_lower(bl, ah, n, alpha)
                else:
                    radius = _radius(n, alpha, p["variance"], plan["method"] == "sequential")
                    lo, hi = low - radius, high + radius
                item["interval_pp"] = [100 * max(-1, lo), 100 * min(1, hi)]
        results.append(item)
    width = plan["half_width_pp"]
    reached = (
        ready
        and width is not None
        and all(r["interval_pp"][1] - r["interval_pp"][0] <= 2 * width for r in results)
    )
    return {
        **plan,
        "comparisons": results,
        "complete_repeats": n,
        "status": "pending" if not ready else "complete" if target else "sequential",
        "precision_reached": reached,
    }


def stop(result: Record | None) -> bool:
    return bool(result and result["method"] == "sequential" and result["precision_reached"])


def selected(
    result: Record | None,
    a: Iterable[str],
    b: Iterable[str],
    turn: str,
    metric: str,
    level: float,
) -> Record:
    """Keep the ordinary exploratory comparison and attach only an exact planned match."""
    if not result:
        return {}
    left, right = sorted(a), sorted(b)
    extra: Record = {"difference_scope": "exploratory"}
    if result["confidence"] != level:
        return extra
    for row in result["comparisons"]:
        if row["metric"] != metric or row["turn"] != turn:
            continue
        planned = row["left"], row["right"]
        if planned == (left, right):
            match = row
        elif planned == (right, left):
            match = {
                **row,
                "a": row["b"],
                "b": row["a"],
                "left": left,
                "right": right,
                "arm_a": row["arm_b"],
                "arm_b": row["arm_a"],
            }
            for field in ("observed_pp", "interval_pp"):
                if bounds := row[field]:
                    match[field] = [-bounds[1], -bounds[0]]
        else:
            continue
        extra["primary"] = {**{k: v for k, v in result.items() if k != "comparisons"}, **match}
        break
    return extra
