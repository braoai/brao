"""Fixed-horizon power and inference for a paired binary page experiment."""

from __future__ import annotations

from collections.abc import Callable
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.stats import binom  # type: ignore[import-untyped]

from brao.errors import ConfigError

Json = dict[str, Any]


def discordant_counts(pairs: int, discordance: float) -> np.ndarray:
    """Support of the number of flips, omitting at most 2e-15 tail probability."""
    if discordance == 1:
        return np.array([pairs])
    if pairs <= 1024:
        return np.arange(pairs + 1)
    lower = int(binom.ppf(1e-15, pairs, discordance))
    upper = int(binom.isf(1e-15, pairs, discordance))
    return np.arange(lower, upper + 1)


def rejection_power(pairs: int, discordance: float, gain_given_flip: float, alpha: float) -> float:
    """Unconditional power of the two-sided exact conditional McNemar test."""
    # Exact matched-pair power (Schork & Williams, doi:10.1080/03610918008812161),
    # evaluated by conditioning on the binomial discordant count.
    discordant = discordant_counts(pairs, discordance)
    # Start near the lower critical count, then enforce the inclusive exact tail
    # criterion. The normal quantile is only a starting point for the search.
    z = NormalDist().inv_cdf(alpha / 2)
    cutoff = np.maximum(-1, np.floor((discordant + z * np.sqrt(discordant) - 1) / 2))
    while np.any(over := binom.cdf(cutoff, discordant, 0.5) > alpha / 2):
        cutoff[over] -= 1
    while np.any(under := binom.cdf(cutoff + 1, discordant, 0.5) <= alpha / 2):
        cutoff[under] += 1
    lower_tail = binom.cdf(cutoff, discordant, gain_given_flip)
    upper_tail = binom.sf(discordant - cutoff - 1, discordant, gain_given_flip)
    weights = binom.pmf(discordant, pairs, discordance)
    return min(1.0, float(np.dot(weights, lower_tail + upper_tail)))


def fixed_page_plan(
    mde_pp: float, discordance_pct: float, power_pct: float, page_read_pct: float, alpha: float
) -> Json:
    if not 0 < mde_pp <= discordance_pct <= 100:
        raise ConfigError("provide 0 < --mde-pp <= --discordance-pct <= 100")
    if not discordance_pct <= page_read_pct <= 100:
        raise ConfigError("--page-read-pct must be at least --discordance-pct and at most 100")
    if not alpha < power_pct / 100 < 1:
        raise ConfigError("--power must exceed the per-contrast error rate and be below 100%")
    gain_given_flip = (1 + mde_pp / discordance_pct) / 2

    def power_at(n: int) -> float:
        return rejection_power(n, discordance_pct / 100, gain_given_flip, alpha)

    high, achieved = powered_size(power_at, power_pct / 100)
    return {
        "method": "two-sided exact conditional McNemar",
        "mde_pp": mde_pp,
        "discordance_pct": discordance_pct,
        "gain_pct": (discordance_pct + mde_pp) / 2,
        "loss_pct": (discordance_pct - mde_pp) / 2,
        "target_power_pct": power_pct,
        "achieved_power_pct": 100 * achieved,
        "alpha": alpha,
        "page_read_pct": page_read_pct,
        "pairs": high,
    }


def powered_size(power_at: Callable[[int], float], target: float) -> tuple[int, float]:
    # Discrete power can have local dips. Return an evaluated, passing horizon.
    low, high = 0, 1
    achieved = power_at(high)
    while achieved < target:
        if high == 1_000_000:
            raise ConfigError(
                "A/B planning did not reach the requested power within 1,000,000 pairs"
            )
        low, high = high, min(2 * high, 1_000_000)
        achieved = power_at(high)
    while high - low > 1:
        middle = (low + high) // 2
        power = power_at(middle)
        if power >= target:
            high, achieved = middle, power
        else:
            low = middle
    return high, achieved


def fixed_page_result(plan: Json, scenario: Json) -> Json:
    """Release the prespecified test once the scheduled paired changes are known."""
    gains, losses = scenario["gains"], scenario["losses"]
    result: Json = {"pairs": plan["pairs"], "gains": gains, "losses": losses, "p_value": None}
    if scenario["assigned_pairs"] < plan["pairs"]:
        return {**result, "status": "awaiting planned pairs"}
    if scenario["possible_additional_gains"] or scenario["possible_additional_losses"]:
        return {**result, "status": "unresolved paired outcomes"}
    discordant = gains + losses
    p = min(1.0, float(2 * binom.cdf(min(gains, losses), discordant, 0.5)))
    decision = "no detected difference"
    if p <= plan["alpha"]:
        decision = "favours variant" if gains > losses else "favours original"
    if p == 0:
        # A finite binomial tail is positive even when it underflows in double precision.
        return {**result, "status": "complete", "p_value_below": 1e-300, "decision": decision}
    return {**result, "status": "complete", "p_value": p, "decision": decision}
