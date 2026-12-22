"""Fixed-bias assumptions change the contrast, never the saved A/B or Agreement."""

from copy import deepcopy

import pytest

from brao.calibration.ab_sensitivity import effect_sensitivity
from brao.calibration.scenario_metrics import paired_binary_changes
from brao.calibration.scenario_pool import combine_changes
from brao.errors import ConfigError


def panel(change):
    row = {"variant_vs_original": change}
    return {
        "design": {"comparison_kind": "ab", "primary": {"method": "fixed"}},
        "fixed_score": True,
        "turns": {"final": row},
        "metric_turns": {"hits@1": {"2": deepcopy(row)}},
    }


def test_change_in_bias_moves_the_effect_and_both_limits_once():
    change = paired_binary_changes(
        [(False, True)] * 4 + [(True, False)] + [(False, False)] * 5, 0.1, fixed_score=True
    )
    saved = panel(change)
    original = deepcopy(saved)
    result = effect_sensitivity(saved, "hits@1", "2", bias_change_pp=10, target_pp=5)
    assert result["conditional_effect_pp"] == 20
    assert result["bias_change_at_target_pp"] == 25
    limits = change["difference_interval_pp"]
    assert result["conditional_interval_pp"] == pytest.approx([v - 10 for v in limits])
    assert result["bias_change_at_interval_limits_pp"] == pytest.approx([v - 5 for v in limits])
    assert (
        effect_sensitivity(saved, "recommended", bias_change_pp=-5)["conditional_effect_pp"] == 35
    )
    assert saved == original


def test_partial_identification_and_shared_unknowns():
    pairs = [(None, True), (False, False)]
    change = paired_binary_changes(pairs, 0.1, fixed_score=True)
    result = effect_sensitivity(panel(change), "recommended", bias_change_pp=10)
    assert result["conditional_effect_pp"] is None
    assert result["conditional_bounds_pp"] == [-10, 40]
    assert result["bias_change_at_target_pp"] is None
    assert result["bias_change_at_target_bounds_pp"] == [0, 50]
    shared = paired_binary_changes([(None, None)], 0.1, shared_unknown=1)
    assert effect_sensitivity(panel(shared), "recommended")["bias_change_at_target_pp"] == 0


def test_use_existing_scenario_weights_and_sequential_limits():
    strata = {"first": {"weight": 0.5}, "second": {"weight": 0.5}}
    pooled = combine_changes(
        strata,
        {
            "first": paired_binary_changes([(False, True)] * 9, 0.05),
            "second": paired_binary_changes([(True, False)], 0.05),
        },
    )
    saved = panel(pooled)
    saved.pop("fixed_score")
    assert effect_sensitivity(saved, "recommended") is None
    saved["design"]["primary"]["method"] = "sequential"
    result = effect_sensitivity(saved, "recommended", bias_change_pp=5)
    assert result["conditional_effect_pp"] == -5
    assert result["bias_change_at_interval_limits_pp"] == pooled["difference_interval_pp"]


def test_inapplicable_or_impossible_assumptions():
    assert effect_sensitivity(panel(paired_binary_changes([], 0.1)), "recommended") is None
    saved = panel(paired_binary_changes([(True, False)] * 30, 0.1, fixed_score=True))
    result = effect_sensitivity(saved, "recommended", bias_change_pp=50)
    assert result["conditional_effect_pp"] is None
    assert result["conditional_interval_pp"] is None
    assert result["bias_change_at_target_pp"] == -100
    with pytest.raises(ConfigError, match="metric"):
        effect_sensitivity(saved, "hits@5")
    with pytest.raises(ConfigError, match="bias"):
        effect_sensitivity(saved, "recommended", bias_change_pp=float("nan"))
    with pytest.raises(ConfigError, match="target"):
        effect_sensitivity(saved, "recommended", target_pp=101)
    saved["design"]["comparison_kind"] = "agreement"
    with pytest.raises(ConfigError, match="edited page"):
        effect_sensitivity(saved, "recommended")


def test_sensitivity_published_on_completed_final_only_and_refreshed_per_scenario():
    from brao.calibration.ab_sensitivity import attach_sensitivity

    def change(n):
        return paired_binary_changes(
            [(True, False)] * n + [(False, False)] * (10 - n), 0.1, fixed_score=True
        )

    saved = panel(change(5))
    saved["by_scenario"] = {"one": {"turns": panel(change(2))["turns"], "metric_turns": {}}}
    attach_sensitivity(saved)
    final = saved["turns"]["final"]
    assert final["sensitivity"]["bias_change_at_target_pp"] == -50
    assert final["sensitivity"]["example"]["conditional_effect_pp"] == -40
    assert "sensitivity" not in saved["metric_turns"]["hits@1"]["2"]
    selected = saved["by_scenario"]["one"]["turns"]["final"]
    assert selected["sensitivity"]["bias_change_at_target_pp"] == -20
    saved["fixed_score"] = False
    attach_sensitivity(saved)
    assert "sensitivity" not in final
    assert "sensitivity" not in selected


def test_sensitivity_does_not_invent_point_estimate_for_unresolved_labels():
    from brao.calibration.ab_sensitivity import attach_sensitivity

    saved = panel(paired_binary_changes([(False, True), (None, True)], 0.1, fixed_score=True))
    attach_sensitivity(saved)
    result = saved["turns"]["final"]["sensitivity"]
    assert result["bias_change_at_target_pp"] is None
    assert result["example"]["conditional_effect_pp"] is None
    assert result["example"]["conditional_bounds_pp"] == [40, 90]
