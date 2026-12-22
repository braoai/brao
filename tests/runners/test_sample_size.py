"""The sample size planner reads the chosen seller checkpoint without collecting new answers."""

import json
import math

import pytest

from brao.calibration.sample_size import fixed_design
from brao.errors import ConfigError
from tests.calibration.test_scenario_funnel import sample
from tests.runners.test_company import cli


def test_exact_and_conservative_fixed_designs():
    assert fixed_design(5)[0] == 289
    assert fixed_design(5, 95)[0] == 402
    assert fixed_design(50)[0] == 1
    assert fixed_design(1)[0] == math.ceil(math.log(20) / (2 * 0.01**2))
    assert "sufficient" in fixed_design(1)[1]
    for invalid in (0, -1, 51, math.nan):
        with pytest.raises(ConfigError, match="half-width"):
            fixed_design(invalid)


@pytest.fixture
def forecast(tmp_path):
    path = tmp_path / "agreement_report.json"
    row = {
        "brief": "one",
        "scenario": "decision",
        "harness": "bb",
        "started": 10,
        "recommended": 1,
        "not_recommended": 1,
        "pruned": 7,
        "unknown": 1,
    }
    point = {
        "rounds": 10,
        "final_outcomes": [row],
        "costs_by_arm": {"bb": {"answers_usd": 7, "selector_usd": 1, "priced": True}},
    }
    path.write_text(
        json.dumps(
            {"providers": {"google": {"last_complete": point, "incomplete": {"rounds": 11}}}}
        )
    )
    return path


def test_sample_size_rejects_an_unsupported_collection_checkpoint(forecast):
    report = json.loads(forecast.read_text())
    report["plan"] = {"design": {"method": "scenario-tree-v1", "collection": "scenarios"}}
    forecast.write_text(json.dumps(report))
    with pytest.raises(ConfigError, match="assigned-scenario funnel"):
        cli("plan", "sample-size", forecast, "--scenario", "one/decision")


def test_sample_size_handles_reach_and_arm_cost_and_uses_complete_point(forecast):
    before = forecast.read_bytes()
    args = [
        "plan",
        "sample-size",
        forecast,
        "--provider",
        "google",
        "--harness",
        "bb",
        "--scenario",
        "one/decision",
    ]
    conditional = cli(*args, "--denominator", "valid", "--budget-usd", 8)
    assert "through round 10" in conditional
    assert "valid replies: 289" in conditional
    assert "expected starts: ~1445" in conditional
    assert "$1156.00" in conditional
    assert "10 full-arm rounds fit" in conditional
    joint = cli(*args, "--denominator", "starts")
    assert "$231.20" in joint
    assert "Predeclared starts: 289" in joint
    assert "90% interval" in joint
    assert "Predeclared starts: 402" in cli(*args, "--denominator", "starts", "--confidence", 95)
    assert "including unresolved outcomes" in joint
    assert "1 unknown" in joint
    with pytest.raises(ConfigError, match="final scenario"):
        cli(*args, "--scenario", "missing", "--denominator", "valid")
    assert forecast.read_bytes() == before


def test_sample_size_does_not_infer_a_retired_harness_from_the_archive(forecast):
    report = json.loads(forecast.read_text())
    report["providers"]["google"]["last_complete"]["final_outcomes"][0]["harness"] = "wb"
    forecast.write_text(json.dumps(report))
    with pytest.raises(ConfigError, match="native replies"):
        cli("plan", "sample-size", forecast, "--scenario", "one/decision")


def test_zero_observed_validity_does_not_imply_zero_probability(forecast):
    report = json.loads(forecast.read_text())
    point = report["providers"]["google"]["last_complete"]
    point["final_outcomes"][0].update(recommended=0, not_recommended=0, pruned=9)
    del point["costs_by_arm"]
    forecast.write_text(json.dumps(report))
    output = cli(
        "plan",
        "sample-size",
        forecast,
        "--provider",
        "google",
        "--harness",
        "bb",
        "--scenario",
        "one/decision",
        "--denominator",
        "valid",
    )
    assert "expected starts and target cost are unknown" in output
    assert "to unbounded" in output
    assert "USD forecast unavailable" in output


def test_native_control_prices_only_that_brief_and_reports_unknown_cost(tmp_path):
    path = tmp_path / "control_report.json"
    row = {
        "provider": "google",
        "brief": "one",
        "planned": 3,
        "started": 3,
        "recommended": 1,
        "not_recommended": 2,
        "unknown": 0,
        "answers": [{"status": "valid"}] * 3,
        "measured_usd": None,
    }
    data = {"groups": [row], "study_spent_usd": 800}
    args = (
        "plan",
        "sample-size",
        path,
        "--provider",
        "google",
        "--scenario",
        "one/control",
        "--denominator",
        "starts",
        "--harness",
    )
    path.write_text(json.dumps(data))
    assert "USD forecast unavailable" in cli(*args, "bb")
    assert "Invalid value" in cli(*args, "wb", code=2)
    row["measured_usd"] = 0.12
    path.write_text(json.dumps(data))
    answer = cli(*args, "bb")
    assert "$11.56" in answer
    assert "289 fresh one-turn native controls" in answer
    row["answers"][1] = {"status": "running"}
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match="unfinished repeats"):
        cli(*args, "bb")


def test_single_arm_can_be_used_without_any_complete_pair(forecast):
    data = json.loads(forecast.read_text())
    state = data["providers"]["google"]
    point = state["incomplete"] = state.pop("last_complete")
    row = point["final_outcomes"][0]
    row.update(planned=10, unknown=0, pruned=8)
    forecast.write_text(json.dumps(data))
    args = (
        "plan",
        "sample-size",
        forecast,
        "--provider",
        "google",
        "--harness",
        "bb",
        "--scenario",
        "one/decision",
        "--denominator",
        "valid",
    )
    result = cli(*args)
    assert "resolved path in a partial checkpoint" in result
    assert "~1445" in result
    assert "USD forecast unavailable" in result
    row.update(unknown=1, pruned=7)
    forecast.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match="unfinished or unknown"):
        cli(*args)


def test_partial_order_coverage_prices_balanced_assignments_only(forecast):
    data = json.loads(forecast.read_text())
    state = data["providers"]["google"]
    point = state["last_observed"] = state.pop("last_complete")
    row = point["final_outcomes"][0]
    row.update(started=1, planned=1, recommended=1, not_recommended=0, pruned=0, unknown=0)
    data["plan"] = {
        "design": {
            "order_rotation": {
                "one": {
                    "orders": [["a", "b"], ["b", "a"]],
                    "paths": {"one/decision/4": {"order": 0}, "one/other/4": {"order": 1}},
                }
            }
        }
    }
    forecast.write_text(json.dumps(data))
    args = (
        "plan",
        "sample-size",
        forecast,
        "--provider",
        "google",
        "--harness",
        "bb",
        "--scenario",
        "one/decision",
        "--denominator",
        "starts",
    )
    assert "578 fresh full-arm rounds" in cli(*args)
    del point["costs_by_arm"]["bb"]["priced"]
    forecast.write_text(json.dumps(data))
    assert "USD forecast unavailable" in cli(*args)


@pytest.fixture
def scenario_folder(tmp_path):
    data = sample()
    data["hits_at"] = [1, 2]
    for row in data["rows"]:
        row["cost_usd"] = 0.25 if row["scenario"] == "a" else 10
    data["rows"][0]["turns"][0]["mentioned"] = True
    data["rows"][0]["turns"][1]["rank"] = 2
    data["web"]["reply-0-1"]["signals"]["requested"] = True
    data["web"]["reply-2-1"]["signals"]["requested"] = False
    (tmp_path / "report.json").write_text(json.dumps(data))
    return tmp_path


@pytest.mark.parametrize(
    ("metric", "turn", "hits", "valid", "unknown"),
    [
        ("mentioned", "1", 1, 2, 1),
        ("recommended", "1", 0, 2, 1),
        ("hits@1", "2", 0, 1, 0),
        ("hits@2", "2", 1, 1, 0),
        ("requested", "1", 1, 2, 1),
        ("requested", "2", 0, 0, 1),
        ("recommended", "final", 1, 2, 1),
    ],
)
def test_scenario_plan_agrees_with_funnel_at_selected_event(
    scenario_folder, metric, turn, hits, valid, unknown
):
    selection = ["--turn", turn, "--metric", metric]
    comparison = json.loads(
        cli("report", "compare", scenario_folder, "--a", "scenario:a", *selection)
    )["turns"][0]["a"]
    assert (comparison["hits"], comparison["starts"], comparison["unknown"]) == (hits, 3, unknown)
    args = ["plan", "sample-size", scenario_folder, "--scenario", "a", *selection]
    result = cli(*args)
    assert f"{unknown} unknown among 3 starts" in result
    numerator = f"{hits} to {hits + unknown}" if unknown else str(hits)
    assert f"Observed {metric} · {numerator}/3 starts" in result
    assert "$72.25 for ~289 fresh full scenario dialogues" in result
    conditional = cli(*args, "--denominator", "valid")
    if valid:
        assert f"Observed {metric} · {hits}/{valid} eligible replies" in conditional
        assert f"expected starts: ~{math.ceil(289 * 3 / valid)}" in conditional
    else:
        assert "No observed eligible replies" in conditional


def test_json_and_folder_match_and_pending_cost_is_not_assumed_free(scenario_folder):
    path = scenario_folder / "report.json"
    args = ["--scenario", "scenario:b", "--metric", "mentioned", "--turn", "2"]
    result = cli("plan", "sample-size", scenario_folder, *args)
    assert result == cli("plan", "sample-size", path, *args)
    assert "2 unknown among 3 starts" in result
    assert "USD forecast unavailable" in result
    for flag, value, message in (
        ("--metric", "returned", "metric"),
        ("--metric", "hits@3", "metric"),
        ("--turn", "3", "turn"),
        ("--scenario", "actual:item", "assigned scenario"),
        ("--provider", "google", "--provider"),
    ):
        with pytest.raises(ConfigError, match=message):
            cli("plan", "sample-size", path, *args, flag, value)


def test_single_message_controls_count_metric_specific_evidence(tmp_path):
    row = {
        "provider": "openai",
        "brief": "one",
        "started": 3,
        "planned": 3,
        "recommended": 1,
        "not_recommended": 1,
        "unknown": 1,
        "measured_usd": 0.3,
        "mentioned": 2,
        "mention_known": 3,
        "web_counts": {"requested": {"yes": 1, "known": 2}},
        "answers": [
            {"status": "valid", "rank": 2},
            {"status": "valid", "rank": None},
            {"status": "failed_extraction", "rank": None},
        ],
    }
    path = tmp_path / "control_report.json"
    path.write_text(json.dumps({"groups": [row], "hits_at": [1, 2]}))
    args = [
        "plan",
        "sample-size",
        path,
        "--scenario",
        "one/control",
        "--turn",
        "1",
        "--denominator",
        "valid",
    ]
    for metric, observed in (
        ("recommended", "1/2"),
        ("hits@1", "0/2"),
        ("hits@2", "1/2"),
        ("mentioned", "2/3"),
        ("requested", "1/2"),
    ):
        assert f"Observed {metric} · {observed} eligible replies" in cli(*args, "--metric", metric)
    with pytest.raises(ConfigError, match="only Answer 1"):
        cli(*args, "--turn", "2")


def test_multiturn_control_uses_its_linked_scenario_report(scenario_folder):
    path = scenario_folder / "control_report.json"
    group = {
        "provider": "openai",
        "scenario": "a",
        "started": 3,
        "planned": 3,
        "complete": 3,
        "measured_usd": 0.9,
        "report": "report.json",
    }
    path.write_text(json.dumps({"groups": [group]}))
    args = ["plan", "sample-size", path, "--scenario", "a", "--metric", "hits@2", "--turn", "2"]
    result = cli(*args)
    assert "Observed hits@2 · 1/3 starts" in result
    assert "$0.3000 per repeat" in result
    group["report"] = "missing.json"
    path.write_text(json.dumps({"groups": [group]}))
    with pytest.raises(ConfigError, match="linked turn-by-turn"):
        cli(*args)


def test_checkpoint_counts_reused_final_replies_and_unobserved_turns(forecast):
    data = json.loads(forecast.read_text())
    point = data["providers"]["google"]["last_complete"]
    group = point["final_outcomes"][0]
    group.update(
        started=3,
        recommended=1,
        not_recommended=0,
        pruned=1,
        unknown=1,
        dialogues=[
            {
                "repeat": 0,
                "final_outcome": "recommended",
                "outcome_source": "previous_reply",
                "outcome_turn": 1,
            },
            {"repeat": 1, "final_outcome": "pruned"},
            {"repeat": 2, "final_outcome": "unknown"},
        ],
    )
    point["funnel"] = [
        {
            **{k: group[k] for k in ("brief", "scenario", "harness")},
            "turn": turn,
            "answers": replies,
        }
        for turn, replies in [
            (
                1,
                [
                    {
                        "repeat": 0,
                        "run_key": "first",
                        "mentioned": True,
                        "rank": 2,
                        "extracted": True,
                    },
                    {
                        "repeat": 1,
                        "run_key": "stop",
                        "mentioned": False,
                        "rank": None,
                        "extracted": True,
                    },
                    {
                        "repeat": 2,
                        "run_key": "unknown",
                        "mentioned": None,
                        "rank": None,
                        "extracted": False,
                    },
                ],
            ),
            (2, []),
        ]
    ]
    data["web_evidence"] = {"first": {"signals": {"returned": True}}}
    forecast.write_text(json.dumps(data))
    args = ["plan", "sample-size", forecast, "--scenario", "one/decision"]
    assert "Observed hits@3 · 1 to 2/3 starts" in cli(*args, "--metric", "hits@3")
    assert "Observed returned · 1 to 2/3 starts" in cli(*args, "--metric", "returned")
    assert "0 replies with a known event, 2 ended before this reply, 1 unknown" in cli(
        *args, "--turn", "2", "--metric", "mentioned"
    )
    assert "Observed mentioned · 1/2 eligible replies" in cli(
        *args, "--turn", "1", "--metric", "mentioned", "--denominator", "valid"
    )
