import pytest

from brao.calibration.paired_goal import plan_forecast, primary_plan, verdict
from brao.calibration.scenario_metrics import paired_binary_changes


@pytest.mark.parametrize(
    ("goal", "pairs", "expected"),
    [
        ("improvement", [(False, True)] * 30, "Improvement"),
        ("improvement", [(True, False)] * 30, "Decline"),
        ("improvement", [(None, True)] * 30, "Inconclusive"),
        ("equivalence", [(False, False)] * 90, "Equivalent within margin"),
        ("equivalence", [(False, True)] * 90, "Outside agreement margin"),
        ("precision", [(False, False)] * 90, "Requested precision reached"),
        ("precision", [(False, None)] * 90, "Inconclusive"),
    ],
)
def test_paired_decision(goal, pairs, expected):
    plan = primary_plan(
        "agreement" if goal == "equivalence" else "ab",
        goal,
        "sequential",
        "recommended",
        "final",
        10 if goal == "equivalence" else None,
        10 if goal == "precision" else None,
        [1, 3],
    )
    assert verdict(plan, paired_binary_changes(pairs, 0.1)) == expected


def test_forecast_uses_report_interval_and_respects_budget():
    plan = primary_plan("ab", "improvement", "sequential", "hits@3", "2", None, None, [1, 3])
    forecast = plan_forecast(plan, 0.1, 2, 60, 90)
    gains = forecast["minimum_gains_if_zero_losses"]
    assert forecast["estimated_pairs_within_budget"] == 30
    for g, expected in [(gains - 1, "Inconclusive"), (gains, "Improvement")]:
        assert (
            verdict(
                plan, paired_binary_changes([(False, True)] * g + [(False, False)] * (30 - g), 0.1)
            )
            == expected
        )


def test_ordinary_event_distinguishes_early_end_from_lost_reply():
    from brao.calibration.paired_goal import ordinary_reach, receipt_event

    plan = {"metric": "recommended", "turn": "2"}
    closing = {"turn": 2, "run_key": "last", "closing": True, "answered": True}
    ended = {"turns": [closing], "outcome_run_key": "last", "outcome": "recommended"}
    assert ordinary_reach(ended, "2") is False
    assert receipt_event(ended, plan) is False
    assert receipt_event(ended, {**plan, "turn": "final"}) is True
    lost = {"turns": [{"turn": 2, "answered": False}], "outcome": "unknown"}
    assert ordinary_reach(lost, "2") is True
    assert receipt_event(lost, plan) is None


def test_budget_precision_estimates_without_stopping_or_sizing():
    from brao.calibration.paired_goal import checks_after_each_pair

    for kind in ("ab", "agreement"):
        plan = primary_plan(kind, "precision", "sequential", "recommended", "final", None, None, [])
        change = paired_binary_changes([(False, True)] * 100, 0.1)
        assert not checks_after_each_pair(plan)
        assert verdict(plan, change) == "Interval estimate"
        assert plan_forecast(plan, 0.1, 2, 20, None) == {
            "estimated_pairs_within_budget": 10,
            "estimated_usd_per_pair": 2,
        }
