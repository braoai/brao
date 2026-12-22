"""Per-scenario Agreement, including stopping, scripts and portable observations."""

import pytest

from brao.calibration import agreement_summary as agreement
from brao.calibration.funnel_reader import read_funnel
from brao.calibration.graybox_report import comparison_view, make_report
from brao.calibration.graybox_sources import native_pool
from brao.calibration.scenario_metrics import paired_binary_changes
from brao.errors import ConfigError

PLAN = {"goal": "equivalence", "margin_pp": 10.0, "half_width_pp": None}


def _change(yes, no, same):
    return paired_binary_changes(
        [(False, True)] * yes + [(True, False)] * no + [(False, False)] * same, 0.05
    )


def test_opposite_differences_never_cancel_and_untested_assignments_stay_pending():
    changes = {"alpha": _change(300, 0, 700), "beta": _change(0, 300, 700)}
    summary = agreement.decision_summary(changes, PLAN)
    assert summary["mae_pp"] == 30
    assert summary["max_absolute_error_pp"] == 30
    assert summary["decision_counts"] == {agreement.OUTSIDE: 2}
    assert summary["worst_scenarios"] == ["alpha", "beta"]
    assert agreement.decision_summary(changes, PLAN, pending=True)["decision"] == agreement.PENDING
    changes["beta"] = _change(0, 0, 0)
    summary = agreement.decision_summary(changes, PLAN)
    assert summary["decision"] == agreement.OUTSIDE
    assert summary["unresolved_scenarios"] == ["beta"]
    assert summary["mae_pp"] is None
    changes["alpha"] = _change(0, 0, 1000)
    assert agreement.decision_summary(changes, PLAN)["decision"] == agreement.UNKNOWN
    changes["beta"] = _change(0, 0, 1000)
    assert agreement.decision_summary(changes, PLAN)["decision"] == agreement.EQUIVALENT


def test_missing_outcomes_have_absolute_error_bounds():
    summary = agreement.absolute_errors(
        {
            "a": paired_binary_changes([(False, False), (False, None)], 0.05),
            "b": paired_binary_changes([(True, False), (None, False)], 0.05),
        }
    )
    assert summary["mae_pp"] is None
    assert summary["mae_bounds_pp"] == [25, 75]
    assert summary["max_absolute_error_bounds_pp"] == [50, 100]
    assert summary["worst_scenarios"] == []
    summary = agreement.absolute_errors(
        {
            "a": _change(1, 0, 0),
            "b": paired_binary_changes([(False, False), (False, None)], 0.05),
        }
    )
    assert summary["mae_pp"] is None
    assert summary["max_absolute_error_pp"] == 100
    assert summary["worst_scenarios"] == ["a"]


def test_empty_scenario_has_no_interval_estimate():
    plan = {"goal": "precision", "half_width_pp": None}
    summary = agreement.decision_summary({"empty": _change(0, 0, 0)}, plan)
    assert summary["decision"] == agreement.UNKNOWN
    assert summary["unresolved_scenarios"] == ["empty"]


def test_decision_matching_is_within_identical_question_sequences():
    a, b = ("price", "choose"), ("features", "choose")
    summary = agreement.native_matches([(a, True), (a, False), (a, False), (b, True), (b, None)])
    assert summary["combinations"] == 3
    assert summary["unknown"] == 1
    assert summary["singletons"] == 1
    assert summary["matched"] == 1
    assert summary["agreement_pct"] == pytest.approx(100 / 3)
    assert agreement.native_matches([(a, True), (b, True)])["agreement_pct"] is None


def test_entire_frozen_source_and_limits_paid_replays(order_snapshot):
    source = order_snapshot
    names, rows, _, scores = native_pool(
        source,
        ["certification,kit_cost", "kit_cost,certification"],
        "vendor",
        "Vendor",
        read_funnel(source),
    )
    report = make_report(
        {
            "agreement_protocol": agreement.PROTOCOL,
            "comparison_kind": "agreement",
            "primary": {"metric": "recommended", "turn": "final"},
            "scenarios": names,
            "model": "Claude",
            "confidence": 89.99999,
            "company": "vendor",
            "mention_method": "model",
            "provider": "anthropic",
        },
        rows[:2],
        {},
        {},
        "Collecting",
        0,
        scores=scores,
        hits_at=[1, 3],
        native_reference=rows,
    )
    empty = make_report(
        report["graybox"]["design"],
        [],
        {},
        {},
        "Collecting",
        0,
        scores=scores,
        hits_at=[1, 3],
        native_reference=rows,
    )
    for name, numerator in zip(names, [4812, 5712], strict=True):
        middle = empty["graybox"]["by_scenario"][name]["turns"]["2"]
        assert middle["native_vs_native"]["dialogues"] == 136
        assert middle["native_vs_native"]["repeated_dialogues"] > 0
        assert middle["native_vs_graybox"]["pairs"] == 0
        final = report["graybox"]["by_scenario"][name]["turns"]["final"]
        assert set(final["intervals"]) == {"89.99999", "90", "95"}
        native = final["native_vs_native"]
        assert native["repeated_dialogues"] == 136
        assert native["combinations"] == 9180
        assert native["matched"] == numerator
        assert native["agreement_pct"] == pytest.approx(100 * numerator / 9180)
        assert final["native_vs_graybox"]["unknown"] == 1
        assert final["native_vs_graybox"]["agreement_pct"] is None
        assert final["boxes"]["blackbox"]["assigned"] == 1
    assert "boxes" not in report["graybox"]["turns"]["final"]
    with pytest.raises(ConfigError, match="saved confidence level"):
        comparison_view(report["graybox"], "recommended", "final", 90.00001)


def _repeat_report(seed_count, n, *, unknown=False):
    from brao.calibration.graybox_sources import NativeDialogue, NativeTurn

    rows = []
    for i in range(1, max(n, seed_count) + 1):
        chosen = None if unknown and i == 1 else i % 2 == 1
        question = "Which of B, A?" if i == 4 else "Which of A, B?"
        turn = NativeTurn(
            number=1,
            run_key=f"native-{i}",
            question=question,
            recommended=chosen,
            text=f"Original reply {i}",
            urls=(),
            queries=(),
            used_web=False,
            complete=True,
            ending={"kind": "mentioned"},
        )
        rows.append(NativeDialogue(i, (turn,), 1))
    design = {
        "agreement_protocol": agreement.PROTOCOL,
        "comparison_kind": "agreement",
        "primary": {"metric": "recommended", "turn": "final"},
        "provider": "anthropic",
        "company": "A",
        "scenario": "shortlist",
        "confidence": 90,
        "mention_method": "model",
    }
    return make_report(
        design,
        rows[:n],
        {},
        {},
        "Collecting",
        0.0,
        scores={},
        hits_at=[1],
        native_reference=rows[:seed_count],
    )


def test_native_matches_include_new_starts_and_distinguish_competitor_order():
    from brao.calibration.graybox_format import normalize_paired_report

    report = _repeat_report(2, 4)
    panel = report["graybox"]
    assert panel["native_reference"] == agreement.reference_scope(2, 4)
    assert "unreplayed_native" not in report
    final = panel["turns"]["final"]
    assert final["native_vs_native"]["repeated_dialogues"] == 3
    assert final["native_vs_native"]["singletons"] == 1
    assert final["native_vs_native"]["combinations"] == 3
    assert final["native_vs_native"]["matched"] == 1
    assert final["native_vs_graybox"]["pairs"] == 4
    assert not panel["turns"]["1"]["native_vs_native"]["dialogues"]

    # Older derived Agreement files contain all outcomes, but counted only seeds.
    old = {"source": "frozen_native_report", "dialogues": 2}
    panel.update(native_reference=old, seed_pairs=2, new_native_starts=2)
    final["native_vs_native"] = {"dialogues": 2}
    normalize_paired_report(report)
    assert panel["native_reference"]["additional_dialogues"] == 2
    assert final["native_vs_native"]["combinations"] == 3
    # Another projection of the same native reply must never be its own repeat.
    report["dialogues"][2]["turns"][0]["boxes"]["blackbox"]["run_key"] = "native-1"
    normalize_paired_report(report)
    assert final["native_vs_native"]["combinations"] == 1


@pytest.mark.parametrize(("seeds", "n"), [(2, 3), (3, 2)])
def test_review_updates_native_repeatability_including_unreplayed_seeds(seeds, n):
    import json

    from brao.calibration.graybox_format import normalize_paired_report
    from brao.calibration.review_reports import _paired

    report = json.loads(json.dumps(_repeat_report(seeds, n, unknown=True)))
    panel = report["graybox"]
    assert panel["turns"]["final"]["native_vs_native"]["unknown"] == 1
    if seeds > n:
        assert "Original reply 3" not in json.dumps(report)
        assert "Which of" not in json.dumps(report["unreplayed_native"])
    _paired(report, {"native-1": {"recommended": True, "hits@1": True}})
    normalize_paired_report(report)
    final = panel["turns"]["final"]
    assert final["native_vs_native"]["known"] == 3
    assert final["native_vs_native"]["matched"] == 1
    assert final["native_vs_native"]["combinations"] == 3
    assert final["native_vs_graybox"]["pairs"] == n
