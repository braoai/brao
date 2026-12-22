"""Split-half reliability (METRICS §3) and the repeats forecast on synthetic data with known truth."""

from __future__ import annotations

import random

import numpy as np
import pytest

from brao.calibration.forecast import repeats_needed, spearman_brown
from brao.calibration.reliability import HalfSplitSampler, inclusion, split_half, supports
from brao.config.calibration import Reliability as ReliabilitySpec

VENDORS = [f"v{j}" for j in range(6)]


def synthetic(
    n_intents: int, runs: int, seed: int
) -> tuple[dict[str, list[tuple[str, ...]]], dict[tuple[str, str], float]]:
    """Each run lists vendor v independently with a true per-cell probability."""
    rng = random.Random(seed)
    truth = {
        (f"i{i}", v): rng.choice([0.05, 0.2, 0.5, 0.8, 0.95])
        for i in range(n_intents)
        for v in VENDORS
    }
    data = {
        f"i{i}": [
            tuple(v for v in VENDORS if rng.random() < truth[(f"i{i}", v)]) for _ in range(runs)
        ]
        for i in range(n_intents)
    }
    return data, truth


def theoretical(truth: dict[tuple[str, str], float], runs: int) -> float:
    """Reliability of π estimated from `runs` Bernoulli runs: Var(π) / (Var(π) + E[π(1-π)]/n)."""
    p = np.array(list(truth.values()))
    return float(p.var() / (p.var() + (p * (1 - p)).mean() / runs))


def test_inclusion_and_supports() -> None:
    runs = [("a", "b"), ("a", "other:x"), ("a", "a")]
    assert inclusion(runs) == pytest.approx({"a": 1.0, "b": 1 / 3, "other:x": 1 / 3})
    assert inclusion([]) == {}
    bb = {"i1": runs, "i2": [()]}
    wb = {"i2": [("c",)]}
    assert supports(bb, wb) == {"i1": {"a", "b"}, "i2": {"c"}}  # other:* never in U


def full(data: dict[str, list[tuple[str, ...]]]) -> dict[str, set[str]]:
    """Every vendor in every intent: the estimator alone, without selecting cells on the data."""
    return {intent: set(VENDORS) for intent in data}


@pytest.mark.parametrize("runs", [6, 12])
def test_split_half_recovers_the_true_reliability(runs: int) -> None:
    data, truth = synthetic(n_intents=150, runs=runs, seed=7)
    rel = split_half(data, full(data), family_size=1, seed=1)
    assert rel.rel == pytest.approx(theoretical(truth, runs), abs=0.04)
    assert rel.mean_runs == runs
    assert rel.intents == 150
    assert rel.splits >= 64
    assert rel.status == "precise"
    assert rel.interval is not None
    assert rel.interval[1] - rel.interval[0] <= 0.01


def test_support_selection_changes_the_estimand() -> None:
    """In this fixed synthetic example observed-only support lowers Rel; not a general theorem."""
    data, _ = synthetic(n_intents=150, runs=6, seed=7)
    on_support = split_half(data, supports(data), family_size=1, seed=1).rel
    on_all = split_half(data, full(data), family_size=1, seed=1).rel
    assert on_support is not None
    assert on_all is not None
    assert on_support < on_all


def test_forecast_from_a_small_pilot_matches_a_bigger_run() -> None:
    small, _ = synthetic(n_intents=150, runs=6, seed=3)
    rel6 = split_half(small, full(small), family_size=1, seed=1)
    assert rel6.rel is not None
    forecast = spearman_brown(rel6.rel, 24 / 6)
    big, _ = synthetic(n_intents=150, runs=24, seed=3)
    rel24 = split_half(big, full(big), family_size=1, seed=1)
    assert rel24.rel is not None
    assert forecast == pytest.approx(rel24.rel, abs=0.03)


def test_not_estimable_cases_are_na() -> None:
    constant = {f"i{i}": [("a",)] * 4 for i in range(5)}  # no variance at all
    rel = split_half(constant, supports(constant), family_size=1, seed=1)
    assert rel.rel is None
    assert rel.splits == 0
    single_runs = {f"i{i}": [("a",)] for i in range(5)}  # one run per intent: cannot split
    assert split_half(single_runs, supports(single_runs), family_size=1, seed=1).intents == 0
    noise = {f"i{i}": [("a",), ()] for i in range(3)}  # 3 cells only
    assert split_half(noise, supports(noise), family_size=1, seed=1).rel is None


def test_spearman_brown_and_repeats_needed() -> None:
    assert spearman_brown(0.5, 1) == pytest.approx(0.5)
    assert spearman_brown(0.5, 2) == pytest.approx(2 / 3)
    assert spearman_brown(0.6, 0.5) == pytest.approx(0.6 * 0.5 / (1 - 0.5 * 0.6))
    # Rel 0.5 at 6 runs -> 0.8 needs 6 * 0.8 * 0.5 / (0.5 * 0.2) = 24 runs
    assert repeats_needed(0.5, 6, 0.8) == 24
    assert repeats_needed(0.5, 6, 0.8, multiple_of=5) == 25
    assert repeats_needed(0.9, 6, 0.8, multiple_of=3) == 3  # fewer than the pilot: still >= 2
    assert repeats_needed(0.99, 6, 0.5) == 2
    m = repeats_needed(0.37, 5.5, 0.8, multiple_of=3)
    assert m % 3 == 0
    assert spearman_brown(0.37, m / 5.5) >= 0.8 > spearman_brown(0.37, (m - 3) / 5.5)
    with pytest.raises(ValueError, match="reliability"):
        repeats_needed(0.0, 6, 0.8)
    with pytest.raises(ValueError, match="target"):
        repeats_needed(0.5, 6, 1.0)


def test_boundary_does_not_turn_point_estimate_into_recommendation(monkeypatch) -> None:
    data = {"i": [("a",), ("b",), ("c",)] * 2}
    monkeypatch.setattr(HalfSplitSampler, "sample", lambda self, rng, n: np.full(n, 4 / 7))
    rel = split_half(
        data,
        supports(data),
        seed=42,
        family_size=3,
        target=0.8,
        paraphrases=3,
        settings=ReliabilitySpec(max_splits=2048),
    )
    assert rel.rel == pytest.approx(8 / 11)
    assert rel.recommendation is None
    assert rel.status == "budget_exhausted"
    assert rel.attempted_splits == 2048
    assert rel.interval[0] < 8 / 11 < rel.interval[1]


def test_negative_one_is_included_and_undefined_stops_allocation(monkeypatch) -> None:
    data = {"i": [("a",), ("b",), ("c",)] * 2}
    monkeypatch.setattr(HalfSplitSampler, "sample", lambda self, rng, n: -np.ones(n))
    rel = split_half(data, supports(data), seed=1, family_size=1, target=0.8)
    assert rel.raw == -1
    assert rel.rel is None
    assert rel.status == "nonpositive"
    assert rel.undefined_splits == 0

    def one_undefined(self, rng, n):
        return np.concatenate(([np.nan], np.ones(n - 1)))

    monkeypatch.setattr(HalfSplitSampler, "sample", one_undefined)
    rel = split_half(data, supports(data), seed=1, family_size=1, target=0.8)
    assert rel.raw == 1
    assert rel.undefined_splits == 1
    assert rel.splits == rel.attempted_splits - 1
    assert rel.status == "undefined_splits"
    assert rel.recommendation is None


def test_production_sampler_with_odd_and_unequal_counts() -> None:
    data = {"a": [("v1",), ("v2",), ("v3",)], "b": [("v1", "v2"), ("v3",), (), ("v1",)]}

    # Enumerate 3 × 6 possible splits independently of the production sampler.
    # A row gives the selected vendors' frequencies, then the complement's.
    def splits(runs):
        from itertools import combinations

        for selected in combinations(range(len(runs)), len(runs) // 2):
            left = [r for i, r in enumerate(runs) if i in selected]
            right = [r for i, r in enumerate(runs) if i not in selected]
            yield tuple(
                [sum(v in r for r in half) / len(half) for v in ("v1", "v2", "v3")]
                for half in (left, right)
            )

    exact = [
        np.corrcoef(a1 + b1, a2 + b2)[0, 1]
        for a1, a2 in splits(data["a"])
        for b1, b2 in splits(data["b"])
    ]
    assert len(exact) == 18
    sampled = HalfSplitSampler(data, supports(data)).sample(np.random.default_rng(52), 50000)
    assert np.nanmean(sampled) == pytest.approx(np.nanmean(exact), abs=0.01)
    assert np.isnan(sampled).mean() == pytest.approx(np.isnan(exact).mean(), abs=0.01)
    rel = split_half(data, supports(data), seed=1, family_size=1)
    assert rel.runs_per_intent == {"a": 3, "b": 4}
    assert any("approximate" in note for note in rel.notes)


def test_stream_is_stable_and_scoped_and_minimum_cannot_be_bypassed() -> None:
    data, _ = synthetic(10, 6, 7)
    settings = ReliabilitySpec(min_splits=128, max_splits=128, batch_size=17)
    kwargs = {"seed": 2, "family_size": 3, "settings": settings, "target": 0.8}
    first = split_half(data, supports(data), stream="pilot:bb:train:openai", **kwargs)
    again = split_half(
        dict(reversed(list(data.items()))), supports(data), stream="pilot:bb:train:openai", **kwargs
    )
    assert first == again
    assert first.attempted_splits == 128
    assert first.stream_alpha == pytest.approx(0.05 / 3)
    second = split_half(data, supports(data), stream="pilot:bb:train:google", **kwargs)
    assert first.stream_seed != second.stream_seed


def test_invalid_accuracy_configs_are_rejected() -> None:
    from pydantic import ValidationError

    for invalid in (
        {"alpha": 0},
        {"target": 1},
        {"min_splits": 128, "max_splits": 64},
        {"interval_width": 0},
        {"batch_size": 0},
    ):
        with pytest.raises(ValidationError):
            ReliabilitySpec.model_validate(invalid)
