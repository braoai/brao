from math import comb

import pytest

from brao.calibration.graybox_power import graybox_power_plan, positive_interval_power
from brao.calibration.page_power import fixed_page_plan, fixed_page_result, rejection_power
from brao.calibration.scenario_metrics import paired_binary_changes
from brao.errors import ConfigError


@pytest.mark.parametrize(
    ("gain_pp", "discordance_pct", "expected"), [(10, 20, 168), (10, 40, 329), (5, 20, 658)]
)
def test_fixed_size_for_paired_binary_outcomes(gain_pp, discordance_pct, expected):
    plan = fixed_page_plan(gain_pp, discordance_pct, 80, 100, 0.05)
    assert plan["pairs"] == expected
    assert plan["achieved_power_pct"] >= 80
    assert plan["gain_pct"] - plan["loss_pct"] == gain_pp
    assert plan["gain_pct"] + plan["loss_pct"] == discordance_pct


@pytest.mark.parametrize("q", [0.2, 1.0])
@pytest.mark.parametrize("alpha", [0.05, 0.125])
def test_exact_power_includes_both_discrete_rejection_tails(q, alpha):
    n, theta = 10, 0.75
    total = 0.0
    for d in range(n + 1):
        weight = comb(n, d) * q**d * (1 - q) ** (n - d)
        for gains in range(d + 1):
            small = min(gains, d - gains)
            p = min(1, 2 * sum(comb(d, j) for j in range(small + 1)) / 2**d)
            if p <= alpha:
                total += weight * comb(d, gains) * theta**gains * (1 - theta) ** (d - gains)
    assert rejection_power(n, q, theta, alpha) == pytest.approx(total)


@pytest.mark.parametrize(
    ("mde", "discordance", "power", "read"),
    [
        (0, 20, 80, 100),
        (21, 20, 80, 100),
        (10, 20, 80, 19),
        (10, 20, 100, 100),
        (10, 20, 0.8, 100),
        (float("nan"), 20, 80, 100),
    ],
)
def test_impossible_planning_assumptions(mde, discordance, power, read):
    with pytest.raises(ConfigError):
        fixed_page_plan(mde, discordance, power, read, 0.05)


@pytest.mark.parametrize(
    ("count", "gains", "losses", "unresolved", "status", "p"),
    [
        (5, 5, 0, 0, "awaiting planned pairs", None),
        (6, 5, 0, 1, "unresolved paired outcomes", None),
        (6, 6, 0, 0, "complete", 0.03125),
        (6, 0, 6, 0, "complete", 0.03125),
        (6, 0, 0, 0, "complete", 1.0),
    ],
)
def test_decision_requires_the_frozen_target_and_resolved_changes(
    count, gains, losses, unresolved, status, p
):
    result = fixed_page_result(
        {"pairs": 6, "alpha": 0.05},
        {
            "assigned_pairs": count,
            "gains": gains,
            "losses": losses,
            "possible_additional_gains": 0,
            "possible_additional_losses": unresolved,
        },
    )
    assert (result["status"], result["p_value"]) == (status, p)
    if p == 0.03125:
        assert result["decision"] == ("favours variant" if gains else "favours original")


def test_unanimous_large_sample_reports_a_positive_p_value_bound():
    result = fixed_page_result(
        {"pairs": 2000, "alpha": 0.05},
        {
            "assigned_pairs": 2000,
            "gains": 2000,
            "losses": 0,
            "possible_additional_gains": 0,
            "possible_additional_losses": 0,
        },
    )
    assert result["status"] == "complete"
    assert result["decision"] == "favours variant"
    assert result["p_value_below"] == 1e-300


@pytest.mark.parametrize(("q", "theta"), [(0.2, 0.75), (0.55, 1.0), (1.0, 0.8)])
def test_graybox_power_uses_the_same_positive_bound_as_report(q, theta):
    n, alpha = 18, 0.1
    expected = 0.0
    for d in range(n + 1):
        weight = comb(n, d) * q**d * (1 - q) ** (n - d)
        for g in range(d + 1):
            outcomes = [(False, True)] * g + [(True, False)] * (d - g) + [(False, False)] * (n - d)
            if paired_binary_changes(outcomes, alpha)["difference_interval_pp"][0] > 0:
                expected += weight * comb(d, g) * theta**g * (1 - theta) ** (d - g)
    assert positive_interval_power(n, q, theta, alpha) == pytest.approx(expected)


def test_graybox_plan_powers_the_displayed_sequence():
    assert positive_interval_power(168, 0.2, 0.75, 0.05) == pytest.approx(0.02776304)
    plan = graybox_power_plan(20, 55, 80, 0.1)
    assert plan["pairs"] == 342
    assert plan["achieved_power_pct"] == pytest.approx(80.03785)
    assert positive_interval_power(342, 0.55, 37.5 / 55, 0.1) >= 0.8
