"""Power to demonstrate a positive paired graybox effect with the reported interval."""

from typing import Any

import numpy as np
from scipy.stats import binom  # type: ignore[import-untyped]

from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.page_power import discordant_counts, powered_size
from brao.errors import ConfigError


def positive_interval_power(
    pairs: int, discordance: float, gain_given_flip: float, alpha: float
) -> float:
    """Probability that the lower endpoint at this horizon exceeds zero."""

    def positive(gain: int, loss: int) -> bool:
        gains = binary_interval_pct(gain, pairs, alpha / 2)
        losses = binary_interval_pct(loss, pairs, alpha / 2)
        assert gains is not None
        assert losses is not None
        return gains[0] > losses[1]

    flips = discordant_counts(pairs, discordance)
    first = int(flips[0])
    low, high = first // 2, first + 1
    while high - low > 1:
        middle = (low + high) // 2
        if positive(middle, first - middle):
            high = middle
        else:
            low = middle
    critical = [high]
    for d in flips[1:]:
        # With one more discordant pair the minimum gain count either stays put
        # (one more loss) or rises by one (one more gain at the old loss count).
        if not positive(high, int(d) - high):
            high += 1
        critical.append(high)
    conditional = binom.sf(np.asarray(critical) - 1, flips, gain_given_flip)
    return min(1.0, float(np.dot(binom.pmf(flips, pairs, discordance), conditional)))


def graybox_power_plan(
    mde_pp: float, discordance_pct: float, power_pct: float, alpha: float
) -> dict[str, Any]:
    if not 0 < mde_pp <= discordance_pct <= 100:
        raise ConfigError("provide 0 < --mde-pp <= --discordance-pct <= 100")
    if not 0 < alpha < power_pct / 100 < 1:
        raise ConfigError("--power must exceed the per-contrast error rate and be below 100%")
    gain_given_flip = (1 + mde_pp / discordance_pct) / 2
    pairs, achieved = powered_size(
        lambda n: positive_interval_power(n, discordance_pct / 100, gain_given_flip, alpha),
        power_pct / 100,
    )
    return {
        "method": "paired gain/loss Bernoulli mixture confidence sequences",
        "criterion": "lower B minus A interval endpoint above zero at the planned pair count",
        "metric": "recommended",
        "turn": "final",
        "mde_pp": mde_pp,
        "discordance_pct": discordance_pct,
        "gain_pct": (discordance_pct + mde_pp) / 2,
        "loss_pct": (discordance_pct - mde_pp) / 2,
        "target_power_pct": power_pct,
        "achieved_power_pct": 100 * achieved,
        "alpha": alpha,
        "pairs": pairs,
    }
