"""Time-uniform intervals for one binary event in independent buyer-dialogue repeats."""

import math
from functools import lru_cache
from typing import Any

from brao.config.base import DEFAULT_CONFIDENCE


@lru_cache(maxsize=4096)
def binary_interval_pct(
    hits: int, total: int, alpha: float = (100 - DEFAULT_CONFIDENCE) / 100
) -> tuple[float, float] | None:
    """Invert a Jeffreys beta–binomial mixture likelihood ratio at the specified level."""
    if not 0 <= hits <= total:
        raise ValueError("expected 0 <= hits <= total")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    if not total:
        return None
    misses = total - hits
    # Ville's inequality for the mixture martingale (Howard et al., 2021,
    # doi:10.1214/20-AOS1991). The prior integrates the alternative likelihood.
    log_mixture = (
        math.lgamma(hits + 0.5)
        + math.lgamma(misses + 0.5)
        - math.lgamma(total + 1)
        - 2 * math.lgamma(0.5)
    )
    threshold = log_mixture + math.log(alpha)
    estimate = hits / total

    def boundary(outside: float) -> float:
        inside = estimate
        for _ in range(52):
            p = (outside + inside) / 2
            if p in (inside, outside):
                break
            if hits * math.log(p) + misses * math.log1p(-p) >= threshold:
                inside = p
            else:
                outside = p
        return 100 * outside

    return (boundary(0.0) if hits else 0.0, boundary(1.0) if misses else 100.0)


def stratified_rate(
    strata: dict[str, list[bool | None]], level: float, series: int | None = None
) -> dict[str, Any]:
    """Weight each assigned scenario by its starts. By default protect both rates in one pair."""
    starts = sum(map(len, strata.values()))
    hits = unknown = 0
    lower = upper = 0.0
    if starts:
        risk = (1 - level / 100) / (series if series is not None else 2 * len(strata))
        for values in strata.values():
            yes, missing, n = values.count(True), values.count(None), len(values)
            lo = binary_interval_pct(yes, n, risk)
            hi = binary_interval_pct(yes + missing, n, risk)
            assert lo is not None
            assert hi is not None
            lower += n * lo[0]
            upper += n * hi[1]
            hits += yes
            unknown += missing
    return {
        "starts": starts,
        "hits": hits,
        "unknown": unknown,
        "observed": [100 * hits / starts, 100 * (hits + unknown) / starts] if starts else None,
        "interval": [lower / starts, upper / starts] if starts else None,
    }
