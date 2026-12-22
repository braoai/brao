"""How many repeats the main run needs: Spearman–Brown forecast from the pilot's reliability.

The split-half reliability Rel_n (METRICS §3) is the reliability of inclusion rates estimated from
n runs per intent. With m runs it becomes (Spearman–Brown prophecy formula)

    Rel_m = f·Rel_n / (1 + (f - 1)·Rel_n),   f = m / n,

so the fewest repeats reaching a target T are m = n · T(1 - Rel_n) / (Rel_n(1 - T)), rounded up to
a multiple of the paraphrase count P, which keeps paraphrases balanced (§0: repeat r uses
paraphrase r mod P). The forecast is as good as the pilot's estimate of Rel_n: with few pilot
intents it is rough, so the pilot reports the spread over splits too.
"""

from __future__ import annotations

import math


def spearman_brown(rel: float, factor: float) -> float:
    """Reliability after scaling the number of runs by `factor`."""
    return factor * rel / (1 + (factor - 1) * rel)


def repeats_needed(rel: float, runs: float, target: float, multiple_of: int = 1) -> int:
    """Fewest repeats (a multiple of `multiple_of`, at least 2) whose reliability reaches target."""
    if not 0 < rel < 1:
        raise ValueError(f"reliability must be in (0, 1) to forecast, got {rel}")
    if not 0 < target < 1:
        raise ValueError(f"target must be in (0, 1), got {target}")
    exact = runs * target * (1 - rel) / (rel * (1 - target))
    needed = max(2, math.ceil(exact - 1e-9))
    return math.ceil(needed / multiple_of) * multiple_of
