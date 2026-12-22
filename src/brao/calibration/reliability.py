"""Inclusion, supports and versioned reliability (METRICS §1–§3).

Reliability: Kahveci, Bathke & Blechert (2024 online / 2025 issue),
doi:10.3758/s13423-024-02597-y, eq.6 and Study 1 motivate correction AFTER
aggregation: https://link.springer.com/article/10.3758/s13423-024-02597-y
We use the arithmetic mean of raw r, then mirrored Spearman–Brown. We do NOT
apply their OP5 correction: assumptions are unverified for dependent binary
(intent,vendor) cells. This adaptation is not their full reaction-time estimator.

MC error: Waudby-Smith & Ramdas (2024), PrPl-EB Theorem 2 / eq.15, implemented
and cited in confidence.py. The confidence sequence controls computation on
fixed data, not uncertainty about new buyers or future model responses.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from brao.calibration.confidence import FloatArray, PrPlEB
from brao.calibration.data import Shortlist
from brao.calibration.forecast import repeats_needed
from brao.config.calibration import Reliability as ReliabilitySpec

METHOD = "mean-r-mirrored-sb-prpl-eb-v1"
ReliabilityStatus = Literal[
    "resolved",
    "precise",
    "nonpositive",
    "budget_exhausted",
    "undefined_splits",
    "insufficient_cells",
    "empty_interval",
]


def inclusion(runs: Sequence[Shortlist]) -> dict[str, float]:
    """π[v] = share of the runs whose shortlist contains v (§1); registry ids and other:* alike."""
    counts: dict[str, int] = {}
    for shortlist in runs:
        for vendor in set(shortlist):
            counts[vendor] = counts.get(vendor, 0) + 1
    return {v: c / len(runs) for v, c in counts.items()} if runs else {}


def supports(*harnesses: Mapping[str, Sequence[Shortlist]]) -> dict[str, set[str]]:
    """U[i] = registry vendors with π > 0 in any of the given harnesses (§2); other:* excluded."""
    result: dict[str, set[str]] = {}
    for runs_by_intent in harnesses:
        for intent, runs in runs_by_intent.items():
            seen = {v for v in inclusion(runs) if not v.startswith("other:")}
            result.setdefault(intent, set()).update(seen)
    return result


@dataclass(frozen=True)
class Reliability:
    rel: float | None
    raw: float | None  # signed mirrored-SB estimate, including <=0
    raw_correlation: float | None
    raw_correlation_sd: float | None  # spread across splits, NOT a standard error/CI
    interval: tuple[float, float] | None
    correlation_interval: tuple[float, float] | None
    intents: int
    cells: int
    mean_runs: float
    splits: int  # defined splits
    attempted_splits: int
    undefined_splits: int
    status: ReliabilityStatus
    recommendation: int | None
    family_size: int
    stream_alpha: float
    stream_seed: int
    stream: str
    purpose: Literal["pilot", "precision"]
    target: float | None
    paraphrases: int
    settings: dict[str, str | int | float]
    runs_per_intent: dict[str, int] = field(default_factory=dict)
    omitted_intents: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    method: str = METHOD


def mirrored_sb(r: float) -> float:
    """Kahveci et al. eq.6 with k=2; use once AFTER raw-r aggregation."""
    return 2 * r / (1 + abs(r))


def pearson_rows(a: FloatArray, b: FloatArray) -> FloatArray:
    """NaN for undefined correlations; -1 is a valid observation for this estimand."""
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    out: FloatArray = np.full(a.shape[0], np.nan)
    valid = (denominator > 0) & (a.shape[1] >= 3)
    out[valid] = np.sum(a[valid] * b[valid], axis=1) / denominator[valid]
    np.clip(out, -1, 1, out=out)
    return out


class HalfSplitSampler:
    """Independent uniform floor/ceil half-splits; no combinatorial enumeration.

    U is fixed before sampling, including zero cells when supplied by §2. Each
    iteration independently splits every intent. Odd and unequal counts are
    supported numerically; the standard equal-half SB interpretation remains
    approximate in those cases. Eligibility matches the declared §3 cell set.
    """

    def __init__(
        self, data: Mapping[str, Sequence[Shortlist]], support: Mapping[str, set[str]]
    ) -> None:
        self.intents = sorted(i for i in data if len(data[i]) >= 2 and support.get(i))
        self.omitted = sorted(set(data) - set(self.intents))
        self.matrices = [
            np.array([[int(v in run) for v in sorted(support[i])] for run in data[i]], dtype=float)
            for i in self.intents
        ]
        self.counts = [len(m) for m in self.matrices]
        self.cells = sum(m.shape[1] for m in self.matrices)

    def sample(self, rng: np.random.Generator, size: int) -> FloatArray:
        if self.cells < 3:
            return np.full(size, np.nan)
        a, b = [], []
        for matrix in self.matrices:
            n, half = len(matrix), len(matrix) // 2
            # Independent continuous priorities give a uniform subset of size half.
            selected = np.argpartition(rng.random((size, n)), half - 1, axis=1)[:, :half]
            count = matrix[selected].sum(axis=1)
            a.append(count / half)
            b.append((matrix.sum(axis=0) - count) / (n - half))
        return pearson_rows(np.concatenate(a, axis=1), np.concatenate(b, axis=1))


def _needed(rel: float, runs: float, target: float, paraphrases: int) -> int | None:
    if rel <= 0:
        return None
    if rel >= 1:
        return math.ceil(2 / paraphrases) * paraphrases
    continuous = runs * target * (1 - rel) / (rel * (1 - target))
    if not math.isfinite(continuous):
        return None
    return repeats_needed(rel, runs, target, paraphrases)


def split_half(
    runs_by_intent: Mapping[str, Sequence[Shortlist]],
    support: Mapping[str, set[str]],
    *,
    seed: int,
    family_size: int,
    stream: str = "standalone",
    settings: ReliabilitySpec | None = None,
    target: float | None = None,
    paraphrases: int = 1,
) -> Reliability:
    """PrPl-EB stopping: target supplied => pilot m; otherwise Rel interval precision.

    Declare family_size before selecting a provider subset. Never use holdout to
    choose settings or the stream. The returned recommendation comes from the
    ENTIRE interval, not from a favorable point estimate at the cap.
    """
    spec = settings or ReliabilitySpec()
    if family_size < 1 or paraphrases < 1 or (target is not None and not 0 < target < 1):
        raise ValueError("positive family_size/paraphrases and target in (0,1) required")
    sampler = HalfSplitSampler(runs_by_intent, support)
    stream_seed = int.from_bytes(hashlib.sha256(f"{METHOD}:{seed}:{stream}".encode()).digest()[:8])
    rng = np.random.default_rng(stream_seed)
    cs = PrPlEB(spec.alpha / family_size)
    attempted = undefined = 0
    mean = sd = signed = None
    interval = correlation_interval = None
    recommendation = None
    status: ReliabilityStatus = "insufficient_cells" if sampler.cells < 3 else "budget_exhausted"
    mean_runs = float(np.mean(sampler.counts)) if sampler.counts else 0.0
    m2 = running_mean = 0.0
    while sampler.cells >= 3 and attempted < spec.max_splits:
        values = sampler.sample(rng, min(spec.batch_size, spec.max_splits - attempted))
        attempted += len(values)
        undefined += int((~np.isfinite(values)).sum())
        valid = values[np.isfinite(values)]
        if len(valid):
            old_n = cs.n
            # Parallel variance update avoids retaining all Monte Carlo draws.
            block_mean = float(valid.mean())
            delta = block_mean - running_mean
            m2 += float(np.sum((valid - block_mean) ** 2)) + delta**2 * old_n * len(valid) / (
                old_n + len(valid)
            )
            running_mean += delta * len(valid) / (old_n + len(valid))
            lower, upper, means = cs.feed(valid[None, :])
            mean = float(means[0, -1])
            sd = math.sqrt(max(0, m2 / (cs.n - 1))) if cs.n > 1 else None
            lo, hi = float(lower[0, -1]), float(upper[0, -1])
            correlation_interval = (lo, hi)
            signed = mirrored_sb(mean)
            if lo <= hi:
                interval = (mirrored_sb(lo), mirrored_sb(hi))
            else:
                status = "empty_interval"
                interval = None
        if undefined:
            status = "undefined_splits"
            break
        if status == "empty_interval":
            break
        if cs.n < spec.min_splits or interval is None:
            continue
        if target is None:
            if interval[1] - interval[0] <= spec.interval_width:
                status = "precise"
                break
        elif interval[1] <= 0:
            status = "nonpositive"
            break
        elif interval[0] > 0:
            small = _needed(interval[1], mean_runs, target, paraphrases)
            large = _needed(interval[0], mean_runs, target, paraphrases)
            if small is not None and small == large:
                recommendation, status = small, "resolved"
                break
    notes = ["Monte Carlo interval conditional on fixed answers; not population uncertainty."]
    if any(n % 2 for n in sampler.counts) or len(set(sampler.counts)) > 1:
        notes.append(
            "Odd/unequal valid-run counts: equal-half Spearman–Brown interpretation is approximate."
        )
    if sampler.omitted:
        notes.append("Intents with fewer than two valid runs or empty support omitted and counted.")
    if undefined:
        notes.append(
            "Undefined splits observed: conditional estimate only; automatic allocation disabled."
        )
    return Reliability(
        rel=signed if signed is not None and signed > 0 else None,
        raw=signed,
        raw_correlation=mean,
        raw_correlation_sd=sd,
        interval=interval,
        correlation_interval=correlation_interval,
        intents=len(sampler.intents),
        cells=sampler.cells,
        mean_runs=mean_runs,
        splits=cs.n,
        attempted_splits=attempted,
        undefined_splits=undefined,
        status=status,
        recommendation=recommendation,
        family_size=family_size,
        stream_alpha=spec.alpha / family_size,
        stream_seed=stream_seed,
        stream=stream,
        purpose="pilot" if target is not None else "precision",
        target=target,
        paraphrases=paraphrases,
        settings=spec.model_dump(),
        runs_per_intent=dict(zip(sampler.intents, sampler.counts, strict=True)),
        omitted_intents=sampler.omitted,
        notes=notes,
    )
