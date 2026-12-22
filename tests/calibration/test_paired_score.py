"""Paired Newcombe intervals, forecast and saved pilot input."""

import json
from itertools import product

import pytest

from brao.calibration.paired_goal import plan_forecast, price_fixed_sample, verdict
from brao.calibration.paired_score import METHOD, projected_pairs, score_interval, sufficient_pairs
from brao.calibration.scenario_metrics import paired_binary_changes
from brao.errors import ConfigError
from tests.runners.test_company import cli


def test_precision_projection_checks_both_endpoints_of_the_paired_interval():
    pilot = [(True, True)] * 3 + [(False, True)] * 5 + [(True, False), (False, False)]
    # The forecast also accepts a historical pilot measured with confidence sequences.
    change = paired_binary_changes(pilot, 0.1)
    assert projected_pairs(change, 0.1, 10) == 133
    assert sufficient_pairs(0.1, 10) == 271
    plan = {"interval_method": METHOD, "method": "fixed", "goal": "precision", "half_width_pp": 10}
    assert plan_forecast(plan, 0.1, 1, 300, None)["sufficient_complete_pairs"] == 271
    assert "minimum_gains_if_zero_losses" not in plan_forecast(
        {**plan, "goal": "improvement"}, 0.1, 1, 300, None
    )
    for repeats, result in [(12, "Inconclusive"), (14, "Requested precision reached")]:
        values = paired_binary_changes(pilot * repeats, 0.1, fixed_score=True)
        assert verdict(plan, values) == result
    assert values["difference_interval_pp"] == pytest.approx((30.30, 48.62), abs=0.01)
    assert values["difference_pp"] == 40


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        ((15, 5, 0, 20), (0.029686, 0.214993)),
        ((3, 5, 1, 1), (0.023154, 0.655226)),
        ((0, 0, 0, 10), (-0.212942, 0.212942)),
        ((5, 30, 30, 5), (-0.178595, 0.178595)),
    ],
)
def test_correlation_adjustment_and_sign(cells, expected):
    n = sum(cells)
    yes, gain, loss, no = (x / n for x in cells)
    lo, hi = score_interval(yes, gain, loss, no, n, 0.1)
    assert (lo, hi) == pytest.approx(expected, abs=1e-6)
    assert score_interval(yes, loss, gain, no, n, 0.1) == pytest.approx((-hi, -lo))


def test_unknown_envelope_contains_every_completion_including_forced_ties():
    base = [(False, False), (True, False), (True, True)] * 17
    incomplete = [*base, (True, None), (None, False), (None, None)]
    change = paired_binary_changes(incomplete, 0.1, fixed_score=True, shared_unknown=1)
    assert projected_pairs(change, 0.1, 10) is None
    assert change["observed_difference_bounds_pp"] == pytest.approx([-1900 / 54, -1700 / 54])
    lo, hi = change["difference_interval_pp"]
    for a, b, same in product((False, True), repeat=3):
        actual = [*base, (True, b), (a, False), (same, same)]
        low, high = paired_binary_changes(actual, 0.1, fixed_score=True)["difference_interval_pp"]
        assert lo <= low <= high <= hi
    assert paired_binary_changes([], 0.1, fixed_score=True)["difference_interval_pp"] is None


def test_plan_from_ab_pilot_is_read_only_and_respects_the_selected_metric(tmp_path):
    pilot = {"pairs": 10, "both_yes": 3, "gains": 5, "losses": 1, "both_no": 1, "unknown": 0}
    panel = {
        "design": {"comparison_kind": "ab", "scenario": "buyers", "provider": "anthropic"},
        "metric_turns": {"hits@1": {"final": {"variant_vs_original": pilot}}},
        "pairs": 10,
        "spent_usd": 20,
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"graybox": panel}))
    before = path.read_bytes()
    command = ["plan", "sample-size", tmp_path, "--metric", "hits@1", "--half-width-pp", 10]
    text = cli(*command, "--budget-usd", 500)
    assert "B minus A" in text
    assert "133 fresh pairs" in text
    assert "271 fully scored" in text
    assert "250 pairs" in text
    assert path.read_bytes() == before
    for flag, value in [
        ("--scenario", "other"),
        ("--turn", 2),
        ("--provider", "openai"),
        ("--denominator", "valid"),
        ("--half-width-pp", -1),
    ]:
        with pytest.raises(ConfigError):
            cli(*command, flag, value)
    pilot.update(both_yes=2, unknown=1)
    path.write_text(json.dumps({"graybox": panel}))
    assert "projection unavailable" in cli(*command)


def test_multiple_scenarios_are_planned_separately(tmp_path):
    pilot = {"pairs": 10, "both_yes": 3, "gains": 5, "losses": 1, "both_no": 1, "unknown": 0}
    part = {"turns": {"final": {"original_vs_native": pilot}}}
    panel = {"design": {"comparison_kind": "agreement"}, "by_scenario": {"x": part, "y": part}}
    (tmp_path / "report.json").write_text(json.dumps({"graybox": panel}))
    command = ["plan", "sample-size", tmp_path, "--half-width-pp", 10]
    text = cli(*command)
    assert "graybox minus native" in text
    assert "Bonferroni across 2" in text
    assert text.count("385 fully scored pairs") == 2
    assert "271 fully scored pairs" in cli(*command, "--scenario", "y")
    assert text == cli(*command, "--scenario", "x", "--scenario", "y")


def test_quote_bills_native_only_after_saved_replays_and_keeps_scenario_order():
    forecast = {"sufficient_complete_pairs": 7}
    price_fixed_sample(forecast, 5, [1, 2], [4, 6], 13, resumed=False)
    assert forecast["planned_usd"] == 1 + 2 + 4 + 6 + 4
    assert forecast["estimated_pairs_within_budget"] == 4
    assert forecast["sufficient_estimated_usd"] == 1 + 2 + 4 + 6 + 4 + 6 + 4
    price_fixed_sample(forecast, 2, [1, 2], [], 1, resumed=True)
    assert forecast["planned_usd"] == 3
    assert "sufficient_estimated_usd" not in forecast
    assert "estimated_pairs_within_budget" not in forecast
