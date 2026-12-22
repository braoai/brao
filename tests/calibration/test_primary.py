"""Planning and inference for assigned comparisons. No provider or survey calls."""

import pytest
from pydantic import ValidationError

from brao.calibration.primary import (
    Path,
    describe_funding,
    evaluate,
    plan,
    precision_pp,
    stop,
)
from brao.config.analysis import AnalysisPlan
from brao.errors import ConfigError


def make_plan(rows, *, collection="scenarios", source="ab", **settings):
    paths = [Path(i, i, 2) for i in source]
    return plan(
        AnalysisPlan.model_validate({"primary_comparisons": rows, **settings}),
        paths,
        collection=collection,
        provider="openai",
        box="bb",
        hits_at=[1, 3],
    )


def test_deduplicate_reversed_pairs_and_charge_all_selected_turns():
    design = make_plan(
        [
            {"a": "a", "metric": "recommended"},
            {"a": "b", "b": "a", "metric": "recommended"},
            {"a": "a", "b": "b", "metric": "recommended", "turn": 1},
            {"metric": "mentioned"},
        ],
        source="abc",
        half_width_pp=10,
    )
    assert design["family_size"] == 6
    assert design["alpha_per_comparison"] == pytest.approx(0.1 / 6)
    assert design["target"] > 136
    early = evaluate(design, 1, lambda k, *_: [k == "a"])
    assert early["status"] == "pending"
    assert all(row["interval_pp"] is None for row in early["comparisons"])


@pytest.mark.parametrize(("method", "total"), [("fixed", 136), ("sequential", 430)])
def test_scenarios_match_independent_orders(method, total):
    rows = [{"metric": "recommended"}]
    scenarios = make_plan(rows, collection="scenarios", method=method, half_width_pp=10)
    orders = make_plan(rows, collection="enumerate", method=method, half_width_pp=10)
    assert scenarios["sampling"] == "independent"
    assert scenarios["planned_for_precision"] == orders["planned_for_precision"] == total
    assert precision_pp(scenarios, 109) == precision_pp(orders, 109)
    assert scenarios["comparisons"][0]["variance"] == 0.5

    def values(k, *_):
        return ([True, None] if k.startswith("a") else [False, True]) * (total // 2)

    for field in ("observed_pp", "interval_pp"):
        assert (
            evaluate(scenarios, total, values)["comparisons"][0][field]
            == evaluate(orders, total, values)["comparisons"][0][field]
        )


def test_balanced_fixed_precision_and_unknowns():
    design = make_plan([{"metric": "recommended"}], half_width_pp=10)
    assert design["target"] == 136
    result = evaluate(design, 136, lambda *_: [False, True] * 68)
    lo, hi = result["comparisons"][0]["interval_pp"]
    assert -10 <= lo <= -9.8
    assert hi == pytest.approx(-lo)
    assert result["precision_reached"]
    unknown = evaluate(design, 136, lambda k, *_: [None if k == "a" else True] * 136)
    row = unknown["comparisons"][0]
    assert row["observed_pp"] == [-100, 0]
    assert row["interval_pp"][0] == -100
    assert row["interval_pp"][1] > 0
    assert not unknown["precision_reached"]
    assert not stop(unknown)
    with pytest.raises(ConfigError, match="exceed"):
        evaluate(design, 137, lambda *_: [False] * 137)


def test_sequential_goal_requires_every_interval_and_complete_blocks():
    design = make_plan(
        [{"metric": "recommended"}, {"metric": "hits@3"}], method="sequential", half_width_pp=10
    )
    n = design["planned_for_precision"]
    assert not stop(evaluate(design, n - 1, lambda *_: [False] * (n - 1)))
    assert stop(evaluate(design, n, lambda *_: [False] * n))
    assert not stop(
        evaluate(design, n, lambda _, __, m: [False if m == "recommended" else None] * n)
    )
    with pytest.raises(ConfigError, match="incomplete"):
        evaluate(design, n, lambda *_: [True] * (n - 1))


@pytest.mark.parametrize("collection", ["scenarios", "enumerate"])
@pytest.mark.parametrize("method", ["fixed", "sequential"])
def test_reverse_precision_inverts_largest_target(collection, method):
    rows = [{"metric": "recommended"}, {"metric": "hits@3"}]
    if collection != "scenarios":
        rows.append({"metric": "mentioned", "scope": "openings"})
    design = make_plan(
        rows, collection=collection, method=method, source="abc", half_width_pp=10, confidence=95
    )
    n = design["planned_for_precision"]
    assert precision_pp(design, n) <= 10 < precision_pp(design, n - 1)
    assert precision_pp(design, 0) is None
    assert precision_pp(design, 1) == 100
    single = make_plan([rows[0]], collection=collection, method=method, half_width_pp=10)
    assert precision_pp(design, n) > precision_pp(single, n)


def test_budget_precision_counts_completed_blocks_and_caps_forecasts():
    design = make_plan([{"metric": "recommended"}], repeats=136)
    lines = []
    describe_funding(design, 6, 136, 0.1, 0.3, lines.append, budget_usd=13)
    text = "\n".join(lines)
    assert "Illustrative precision with $13 before limits at 136 per scenario: ±10.0 pp" in text
    assert "Estimated additional complete repeats: 3" in text
    assert "Budget precision at 9 per scenario: ±38.8 pp" in text
    assert "primary CI stays pending" in text
    assert "assuming no unknowns" in text
    assert "Estimated cost to reach 136 repeats from here: $13.00" in text
    lines.clear()
    describe_funding(design, 0, 136, 0, 10, lines.append, budget_usd=10)
    assert "precision unavailable" in lines[0]


@pytest.mark.parametrize(
    "spec",
    [
        {"a": "a", "b": "a"},
        {"b": "b"},
        {"a": "path:a"},
        {"turn": 0},
        {"turn": True},
        {"turn": 3},
        {"metric": "hits@2"},
        {"metric": "returned"},  # OpenAI reports the request without a retrieval receipt.
        {"scope": "openings"},
    ],
)
def test_invalid_plan(spec):
    with pytest.raises((ConfigError, ValidationError)):
        make_plan([{"metric": "recommended", **spec}], repeats=1)
