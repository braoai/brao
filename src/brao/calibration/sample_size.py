"""Plan a fixed number of observations for one binary event at a selected reply."""

from __future__ import annotations

import math
from collections.abc import Callable
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.levels import error_probability
from brao.calibration.paired_sample import PairedPilot
from brao.calibration.report_labels import search_mode_label
from brao.calibration.sample_evidence import sample_evidence
from brao.config.base import DEFAULT_CONFIDENCE
from brao.errors import ConfigError

Denominator = Literal["starts", "valid"]
_EXACT_SCAN_LIMIT = 2048


@lru_cache(maxsize=4)
def _log_choose(n: int) -> np.ndarray:
    factorials = np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, n + 1, dtype=float)))))
    return np.asarray(factorials[n] - factorials - factorials[::-1], dtype=np.float64)


def _upper(k: int, n: int, tail_probability: float) -> float:
    """Upper equal-tailed Clopper–Pearson limit by binomial tail inversion."""
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(tail_probability) / n)
    indices = np.arange(k + 1)
    log_weights = _log_choose(n)[: k + 1]
    low, high = k / n, 1.0
    for _ in range(48):
        mid = (low + high) / 2
        tail = np.exp(
            log_weights + indices * math.log(mid) + (n - indices) * math.log1p(-mid)
        ).sum()
        if tail > tail_probability:
            low = mid
        else:
            high = mid
    return high


def _width(k: int, n: int, tail_probability: float) -> float:
    return _upper(k, n, tail_probability) + _upper(n - k, n, tail_probability) - 1


@lru_cache(maxsize=64)
def fixed_design(half_width_pp: float, confidence: float = DEFAULT_CONFIDENCE) -> tuple[int, str]:
    """Find the first passing size, or a sufficient bound for more expensive inversions."""
    if not math.isfinite(half_width_pp) or not 0 < half_width_pp <= 50:
        raise ConfigError("--half-width-pp must be greater than zero and at most 50")
    tail_probability = error_probability(confidence) / 2
    width = half_width_pp / 50
    if _width(_EXACT_SCAN_LIMIT // 2, _EXACT_SCAN_LIMIT, tail_probability) <= width:
        for n in range(1, _EXACT_SCAN_LIMIT + 1):
            # A single failing count rules out n. Check every possible count by symmetry
            # before accepting n. No assumption about the location of the maximum.
            if _width(n // 2, n, tail_probability) <= width and all(
                _width(k, n, tail_probability) <= width for k in range(n // 2)
            ):
                return n, "minimum by exact binomial interval inversion"
    # Hoeffding (1963): each CP tail at p_hat ± h is <= exp(-2*n*h²).
    # This bounds the required count at any tighter tolerance without a large tail scan.
    h = Decimal(str(half_width_pp)) / 100
    with localcontext() as ctx:
        ctx.prec = max(36, 24 - 2 * h.adjusted())
        ctx.rounding = ROUND_CEILING
        sufficient = (Decimal(200) / (Decimal(100) - Decimal(str(confidence)))).ln().next_plus() / (
            2 * h**2
        )
        return _ceil(sufficient), "conservative sufficient count from Hoeffding's bound"


def _ceil(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def describe_sample_size(
    path: Path,
    provider: str | None,
    harness: str | None,
    scenario: str | list[str] | None,
    denominator: Denominator,
    half_width_pp: float,
    budget_usd: float | None,
    echo: Callable[[str], None],
    *,
    turn: str = "final",
    metric: str = "recommended",
    confidence: float = DEFAULT_CONFIDENCE,
) -> None:
    if budget_usd is not None and (not math.isfinite(budget_usd) or budget_usd < 0):
        raise ConfigError("--budget-usd must be finite and nonnegative")
    scenarios = [scenario] if isinstance(scenario, str) else scenario
    evidence = sample_evidence(path, provider, harness, scenarios, turn, metric)
    if isinstance(evidence, PairedPilot):
        if denominator != "starts":
            raise ConfigError("paired precision uses all assigned pairs. Omit --denominator valid")
        evidence.describe(metric, turn, confidence, half_width_pp, budget_usd, echo)
        return
    assert scenarios
    scenario = scenarios[-1]
    sample = evidence.counts
    n, method = fixed_design(half_width_pp, confidence)
    starts, valid = sample.starts, sample.valid
    unit = "Predeclared starts" if denominator == "starts" else "Required valid replies"
    answer = "Final answer" if turn == "final" else f"Answer {turn}"
    echo(
        f"{evidence.provider}/{search_mode_label(evidence.harness)} · {scenario} · "
        f"{answer} · {metric} "
        f"· {evidence.description}"
    )
    echo(
        f"Fresh fixed design for one preselected frequency: {confidence:g}% interval, full width "
        f"{2 * half_width_pp:g} pp. {unit}: {n} ({method})."
    )
    saved_denominator = starts if denominator == "starts" else valid
    selected_unit = "starts" if denominator == "starts" else "eligible replies"
    if saved_denominator:
        hits = str(sample.hits)
        if denominator == "starts" and sample.unknown:
            hits += f" to {sample.hits + sample.unknown}"
        echo(f"Observed {metric} · {hits}/{saved_denominator} {selected_unit}.")
    else:
        echo(f"No observed {selected_unit} for {metric}.")
    valid_label = (
        "valid decision replies"
        if (turn, metric) == ("final", "recommended")
        else "replies with a known event"
    )
    skipped_label = (
        "pruned" if (turn, metric) == ("final", "recommended") else "ended before this reply"
    )
    echo(
        f"{valid} {valid_label}, {starts - valid - sample.unknown} {skipped_label}, "
        f"{sample.unknown} unknown among {starts} starts."
    )
    expected: int | None = n
    if denominator == "starts":
        echo(
            "Count all starts, including unresolved outcomes. A dialogue that ended before "
            "this reply contributes zero. "
            "The width target assumes complete observation; unknowns can widen the interval."
        )
    else:
        expected = (n * starts + valid - 1) // valid if valid else None
        if expected is None:
            echo("No observed eligible replies; expected starts and target cost are unknown.")
        else:
            echo(
                f"At the observed eligibility rate {valid}/{starts}, expected starts: ~{expected}."
            )
        if starts:
            limits = binary_interval_pct(valid, starts, error_probability(confidence))
            assert limits is not None
            lower, upper = limits
            lo_starts = int(
                (Decimal(n) * 100 / Decimal(str(upper))).to_integral_value(rounding=ROUND_FLOOR)
            )
            hi_starts = str(_ceil(Decimal(n) * 100 / Decimal(str(lower)))) if lower else "unbounded"
            echo(
                f"Expected starts across the pointwise {confidence:g}% eligibility bounds: "
                f"{lo_starts} to {hi_starts}."
            )
            echo("Actual starts also vary around that expectation.")
    if evidence.usd is None or not evidence.rounds:
        echo("This report has no measured price for this sample. USD forecast unavailable.")
    else:
        cost = evidence.usd / evidence.rounds
        if evidence.repeat_unit:
            units = evidence.repeat_unit + "s"
            echo(f"Observed {evidence.repeat_unit} cost · ${cost:.4f} per repeat.")
        else:
            units = "full-arm rounds"
            echo(
                f"Recorded full-arm cost: ${cost:.4f} per independent round, "
                "including selector, extraction and any booked estimates."
            )
        if expected is not None and starts:
            rounds_needed = (
                expected * evidence.orders_per_block
                if evidence.orders_per_block > 1
                else (expected * evidence.rounds + starts - 1) // starts
            )
            echo(
                f"Illustrative total at that price: ${rounds_needed * cost:.2f} "
                f"for ~{rounds_needed} fresh {units}."
            )
        if budget_usd is not None and cost > 0:
            rounds = (Decimal(str(budget_usd)) / cost).to_integral_value(rounding=ROUND_FLOOR)
            echo(f"At ${budget_usd:g}, approximately {rounds} {units} fit at the observed price.")
    echo(
        "Predeclare the count or eligible-reply target and any cap on starts before collection. "
        "Interim looks and outcome-dependent USD stops need a sequential interval "
        "for the same denominator."
    )
