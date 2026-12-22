"""Equal-weight scenario means with simultaneous, time-uniform Bernoulli bounds."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.paired_score import difference_interval_pp

Json = dict[str, Any]


def binary_bounds(ones: int, unknowns: int, n: int, alpha: float) -> tuple[float, float]:
    # Invert the Jeffreys mixture at both feasible counts. Missing outcomes can be arbitrary.
    # Howard et al. (2021), doi:10.1214/20-AOS1991. Across cells and arms use a union bound.
    if not n:
        return 0.0, 1.0
    lower = binary_interval_pct(ones, n, alpha)
    upper = binary_interval_pct(ones + unknowns, n, alpha)
    assert lower is not None
    assert upper is not None
    return lower[0] / 100, upper[1] / 100


def paired_binary_changes(
    pairs: list[tuple[bool | None, bool | None]],
    alpha: float,
    *,
    shared_unknown: int = 0,
    fixed_score: bool = False,
) -> Json:
    """Right minus left. An ungraded identical reply has zero within-pair effect."""
    n = len(pairs)
    gains, losses = pairs.count((False, True)), pairs.count((True, False))
    possible_gains = sum(a is not True and b is not False for a, b in pairs) - shared_unknown
    possible_losses = sum(a is not False and b is not True for a, b in pairs) - shared_unknown
    known = sum(a is not None and b is not None for a, b in pairs)
    result: Json = {
        "pairs": n,
        "known": known,
        "matched": known - gains - losses,
        "both_yes": pairs.count((True, True)),
        "both_no": pairs.count((False, False)),
        "unknown": n - known,
        "gains": gains,
        "losses": losses,
        "difference_pp": 100 * (gains - losses) / n if n and known + shared_unknown == n else None,
        "observed_difference_bounds_pp": (
            [100 * (gains - possible_losses) / n, 100 * (possible_gains - losses) / n]
            if n
            else None
        ),
    }
    if fixed_score:
        result["difference_interval_pp"] = difference_interval_pp(result, alpha)
    else:
        gl, gu = binary_bounds(gains, possible_gains - gains, n, alpha / 2)
        ll, lu = binary_bounds(losses, possible_losses - losses, n, alpha / 2)
        result["difference_interval_pp"] = [100 * (gl - lu), 100 * (gu - ll)] if n else None
    return result


def event(receipt: Json) -> int | None:
    return None if receipt["outcome"] == "unknown" else int(receipt["outcome"] == "recommended")


def scenario_report(
    members: dict[str, Json],
    schedule: list[Json],
    observations: dict[tuple[int, str], Json],
    arms: tuple[str, str],
    *,
    alpha: float,
    page: bool,
) -> Json:
    columns = list(members)
    cell_alpha = alpha / (2 * len(columns))
    samples: dict[str, list[tuple[Json, Json]]] = defaultdict(list)
    # A result-dependent interruption inside a pair leaves the last complete prefix intact.
    for draw in schedule:
        r = draw["repeat"]
        if any((r, a) not in observations for a in arms):
            break
        samples[draw["endpoint"]].append((observations[r, arms[0]], observations[r, arms[1]]))
    by_scenario = []
    weights: list[float] = []
    bounds_a: list[tuple[float, float]] = []
    bounds_b: list[tuple[float, float]] = []
    means_a: list[float | None] = []
    means_b: list[float | None] = []
    effect = effect_lo = effect_hi = 0.0
    complete_point = True
    exposed = valid_exposed = shared = unknown_exposure = 0
    for key in columns:
        pairs = samples[key]
        n = len(pairs)
        w = 1 / len(columns)
        weights.append(w)
        values = [(event(a), event(b)) for a, b in pairs]
        summaries = []
        for i, (bounds, means) in enumerate(((bounds_a, means_a), (bounds_b, means_b))):
            hits = sum(v[i] == 1 for v in values)
            unknown = sum(v[i] is None for v in values)
            means.append(hits / n if n and not unknown else None)
            if not page:
                bounds.append(binary_bounds(hits, unknown, n, cell_alpha))
            summaries.append(
                {
                    "recommended": hits,
                    "unknown": unknown,
                    "assigned": n,
                    "pruned": sum(pair[i]["outcome"] == "pruned" for pair in pairs),
                    "recommendation_rate_pct": 100 * hits / n if n and not unknown else None,
                }
            )
        detail = {**members[key], "assigned_pairs": n, arms[0]: summaries[0], arms[1]: summaries[1]}
        rate_a, rate_b = (s["recommendation_rate_pct"] for s in summaries)
        detail["difference_pp"] = (
            rate_b - rate_a if rate_a is not None and rate_b is not None else None
        )
        if page:
            # One event each for gain and loss. A completed unexposed control shared by
            # both versions has known zero change even if its extraction was unavailable.
            gain = loss = maybe_gain = maybe_loss = 0
            for (a, b), (_, variant) in zip(values, pairs, strict=True):
                exposed += int(variant.get("exposed") is True)
                valid_exposed += int(
                    variant.get("exposed") is True and a is not None and b is not None
                )
                unknown_exposure += int(variant.get("exposed") is None)
                if variant.get("shared_control"):
                    shared += 1
                    continue
                gain += int(a == 0 and b == 1)
                loss += int(a == 1 and b == 0)
                if a is None or b is None:
                    maybe_gain += int(a != 1 and b != 0)
                    maybe_loss += int(a != 0 and b != 1)
            gl, gu = binary_bounds(gain, maybe_gain, n, cell_alpha)
            ll, lu = binary_bounds(loss, maybe_loss, n, cell_alpha)
            effect_lo += w * (gl - lu)
            effect_hi += w * (gu - ll)
            change = (gain - loss) / n if n and not (maybe_gain or maybe_loss) else None
            if change is None:
                complete_point = False
            else:
                effect += w * change
            detail.update(
                gains=gain,
                losses=loss,
                possible_additional_gains=maybe_gain,
                possible_additional_losses=maybe_loss,
                change_pp=None if change is None else 100 * change,
            )
        by_scenario.append(detail)
    result: Json = {
        "complete_pairs": sum(len(v) for v in samples.values()),
        "scenarios": by_scenario,
        "confidence": 100 * (1 - alpha),
        "selected_scenarios": len(columns),
        "sampled_scenarios": sum(bool(samples[k]) for k in columns),
        "interval_method": "simultaneous Bernoulli mixture confidence sequences",
    }
    if page:
        return {
            **result,
            "change_pp": 100 * effect if complete_point else None,
            "change_interval_pp": [100 * max(-1, effect_lo), 100 * min(1, effect_hi)],
            "exposed_pairs": exposed,
            "valid_exposed_pairs": valid_exposed,
            "shared_pairs": shared,
            "unknown_exposure_pairs": unknown_exposure,
        }
    # Project the simultaneous rectangle directly onto squared scenario gaps.
    qlo = qhi = 0.0
    ma, mb, ra, rb = [], [], [], []
    for w, (al, au), (bl, bu) in zip(weights, bounds_a, bounds_b, strict=True):
        qlo += w * max(0, al - bu, bl - au) ** 2
        qhi += w * max(abs(al - bu), abs(au - bl)) ** 2
        ma.append((al + au) / 2)
        mb.append((bl + bu) / 2)
        ra.append((au - al) / 2)
        rb.append((bu - bl) / 2)

    def avg(items: list[float]) -> float:
        return sum(w * v for w, v in zip(weights, items, strict=True))

    def denominator(x: list[float], y: list[float]) -> float:
        mx, my = avg(x), avg(y)
        return avg([(a - mx) ** 2 + (b - my) ** 2 for a, b in zip(x, y, strict=True)]) + (
            mx - my
        ) * (mx - my)

    # sqrt(D) is the weighted L2 norm of x_i-y_j under independent target indices.
    # Triangle inequalities bound it without assuming independence between the two replies.
    radius = math.sqrt(avg([r * r for r in ra])) + math.sqrt(avg([r * r for r in rb]))
    center = math.sqrt(denominator(ma, mb))
    dlo, dhi = max(0, center - radius) ** 2, min(1, center + radius) ** 2
    ccc_interval = (
        [max(-1, 1 - qhi / dlo), min(1, 1 - qlo / dhi)] if dlo > 0 and dhi > 0 else [-1.0, 1.0]
    )
    flat_possible = all(
        max(lo for lo, _ in bounds) <= min(hi for _, hi in bounds)
        for bounds in (bounds_a, bounds_b)
    )
    flat_observed = False
    rmse = ccc = None
    reason = "Every selected scenario needs paired observations with known outcomes."
    if all(v is not None for v in means_a + means_b):
        x = [float(v) for v in means_a if v is not None]
        y = [float(v) for v in means_b if v is not None]
        q = avg([(a - b) ** 2 for a, b in zip(x, y, strict=True)])
        rmse = 100 * math.sqrt(q)
        den = denominator(x, y)
        if len(x) >= 2 and (len(set(x)) > 1 or len(set(y)) > 1) and den > 0:
            ccc = max(-1.0, min(1.0, 1 - q / den))
            reason = ""
        else:
            flat_observed = True
            reason = "Inter-CCC needs between-scenario variation across at least two scenarios."
    return {
        **result,
        "rmse_pp": rmse,
        "rmse_interval_pp": [100 * math.sqrt(min(1, qlo)), 100 * math.sqrt(min(1, qhi))],
        "inter_ccc": ccc,
        "inter_ccc_interval": ccc_interval if len(columns) > 1 and not flat_observed else None,
        "inter_ccc_reason": reason,
        "possibly_undefined": flat_possible or len(columns) < 2,
    }


def agreement_checkpoints(
    members: dict[str, Json],
    schedule: list[Json],
    observations: dict[tuple[int, str], Json],
    result: Json,
    *,
    alpha: float,
    pair_cap: int | None,
) -> list[Json]:
    """Reconstruct intervals using only the complete paired prefix available at each look."""
    complete = result["complete_pairs"]
    if not complete:
        return []
    looks = {complete}
    # Finite trials show halves of their scheduled cap. Precision-only runs use powers
    # of two. The latest complete prefix is included even when interrupted mid-checkpoint.
    look = pair_cap or (1 << (complete - 1).bit_length())
    while look > 1:
        if look <= complete:
            looks.add(look)
        look = (look + 1) // 2
    looks.add(1)
    history = []
    for n in sorted(looks):
        score = (
            result
            if n == complete
            else scenario_report(
                members, schedule[:n], observations, ("bb", "wb"), alpha=alpha, page=False
            )
        )
        lo, hi = score["rmse_interval_pp"]
        history.append(
            {
                "complete_pairs": n,
                "sampled_scenarios": score["sampled_scenarios"],
                "rmse_interval_pp": [lo, hi],
                "rmse_width_pp": hi - lo,
                "inter_ccc_interval": score["inter_ccc_interval"],
            }
        )
    return history
