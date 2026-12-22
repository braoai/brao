"""Fixed-sample precision for a difference between two *paired* binary rates."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

from brao.errors import ConfigError

METHOD = "paired_newcombe_10_v1"


def wilson(p: float, n: int, z: float) -> tuple[float, float]:
    center = p + z**2 / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (center - margin) / (1 + z**2 / n), (center + margin) / (1 + z**2 / n)


def score_interval(
    both_yes: float, gains: float, losses: float, both_no: float, n: int, alpha: float
) -> tuple[float, float]:
    """Newcombe (1998, PMID 9839354), method 10. Inputs are cell proportions.

    The continuity adjustment on positive correlation uses the proposed sample
    size, even when the proportions come from a smaller independent pilot.
    """
    a = min(1.0, both_yes + losses)
    b = min(1.0, both_yes + gains)
    variance = a * (1 - a) * b * (1 - b)
    determinant = both_yes * both_no - gains * losses
    adjusted = determinant if determinant < 0 else max(0.0, determinant - 0.5 / n)
    rho = max(-1.0, min(1.0, adjusted / math.sqrt(variance))) if variance else 0.0
    z = -NormalDist().inv_cdf(alpha / 2)
    la, ua = wilson(a, n, z)
    lb, ub = wilson(b, n, z)

    def distance(x: float, y: float) -> float:
        return math.sqrt(max(0.0, x * x + y * y - 2 * rho * x * y))

    delta = gains - losses
    return max(-1.0, delta - distance(b - lb, ua - a)), min(1.0, delta + distance(ub - b, a - la))


def sufficient_pairs(alpha: float, width_pp: float) -> int:
    """Each Wilson endpoint lies within z/(2 sqrt(n)) of the observed rate.

    Even at correlation -1, combining the two distances costs at most their sum.
    This bounds the width for complete pairs, not the coverage of the approximation.
    """
    if not 1e-6 <= width_pp <= 100:
        raise ConfigError("--half-width-pp must be between 0.000001 and 100 pp")
    z = -NormalDist().inv_cdf(alpha / 2)
    return max(1, math.ceil((100 * z / width_pp) ** 2))


def projected_pairs(change: dict[str, Any], alpha: float, width_pp: float) -> int | None:
    """Project the pilot mix onto fresh sample sizes, without reusing any observations."""
    low, high = 0, sufficient_pairs(alpha, width_pp)
    if not change["pairs"] or change["unknown"]:
        return None
    counts = [change[key] for key in ("both_yes", "gains", "losses", "both_no")]
    if any(type(x) is not int or x < 0 for x in counts) or sum(counts) != change["pairs"]:
        raise ConfigError("the saved paired outcomes do not add up to the assigned sample")
    yes, gain, loss, no = (x / change["pairs"] for x in counts)
    delta = gain - loss
    while high - low > 1:
        n = (high + low) // 2
        left, right = score_interval(yes, gain, loss, no, n, alpha)
        # Match the collection verdict, including asymmetric score limits.
        if 100 * max(delta - left, right - delta) <= width_pp:
            high = n
        else:
            low = n
    return high


def difference_interval_pp(change: dict[str, Any], alpha: float) -> list[float] | None:
    n = change["pairs"]
    if not n:
        return None
    if change["unknown"]:
        # A missing arm also leaves the correlation unknown. Enclose the score
        # limits of every completion, including forced ties on shared replies.
        lo, hi = change["observed_difference_bounds_pp"]
        radius = -100 * NormalDist().inv_cdf(alpha / 2) / math.sqrt(n)
        return [max(-100.0, lo - radius), min(100.0, hi + radius)]
    interval = score_interval(
        change["both_yes"] / n,
        change["gains"] / n,
        change["losses"] / n,
        change["both_no"] / n,
        n,
        alpha,
    )
    return [100 * value for value in interval]
