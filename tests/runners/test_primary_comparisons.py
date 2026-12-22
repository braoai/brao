# ruff: noqa: F811  (shared pytest fixture)
"""Public study commands with local priced provider doubles."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from brao.errors import CheckpointRequired, ConfigError
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli
from tests.runners.test_independent_orders import three_requirements


def setup_study(path, mode, **kwargs):
    yaml = YAML()
    doc = yaml.load(path)
    if mode == "scenarios":
        doc["scenarios"].update(
            region=[["opening", "r1"], "r2", "decision"],
            identity=[["opening", "r2"], "r1", "decision"],
        )
    doc["analysis"] = {
        "method": "fixed",
        "primary_comparisons": [{"metric": "recommended"}],
    } | kwargs
    with path.open("w") as stream:
        yaml.dump(doc, stream)
    if mode == "scenarios":
        return ("run", "scenarios", path, "--scenario", "region", "--scenario", "identity")
    return "enumerate", path


@pytest.mark.parametrize("mode", ["scenarios", "enumerate"])
def test_fixed_plan_frozen_and_reported(buyer, mode):
    path, out, calls = buyer
    args = setup_study(path, mode, repeats=2)
    assert "Primary comparisons: 1" in cli(*args, "--dry-run")
    assert not calls["bb"]
    cli(*args, "--approve-usd", "30")
    folder = next(out.glob("*/report.json")).parent
    data = json.loads((folder / "report.json").read_text())
    result = json.loads(cli("report", "overview", folder))["primary"]
    assert result == data["primary"]
    assert result["complete_repeats"] == 2
    assert result["status"] == "complete"
    assert result["comparisons"][0]["interval_pp"]
    assert result["sampling"] == "independent"
    assert result["comparisons"][0]["sampling"] == "independent"
    assert result["comparisons"][0]["interval_method"] == "newcombe"
    primary = json.loads(cli("report", "primary", folder))
    assert primary["comparisons"] == result["comparisons"]
    p = result["comparisons"][0]
    prefix = "scenario:" if mode == "scenarios" else ""
    compare = (
        "report",
        "compare",
        folder,
        "--a",
        prefix + p["b"],
        "--b",
        prefix + p["a"],
        "--turn",
        "final",
    )
    turn = json.loads(cli(*compare))["turns"][0]
    assert turn["primary"]["interval_pp"] == [-v for v in reversed(p["interval_pp"])]
    assert "primary" not in json.loads(cli(*compare, "--metric", "mentioned"))["turns"][0]
    assert "primary" not in json.loads(cli(*compare, "--confidence", "95"))["turns"][0]
    if node := shutil.which("node"):
        runner = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, runner, folder, "primary"], text=True))
        assert "Primary comparisons" in view["panel"]
        assert "2/2" in view["panel"]
        assert "Primary · 90%" in view["rows"]
        assert "repeats per assignment" in view["panel"]
    before = len(calls["bb"])
    cli(*args, "--report-only")
    cli(*args, "--approve-usd", "30")
    assert len(calls["bb"]) == before
    with pytest.raises(ConfigError, match="conflicts"):
        cli(*args, "--repeats", "3", "--dry-run")


def test_all_orders_versus_opening_groups(buyer):
    path, _, calls = buyer
    three_requirements(path)
    args = setup_study(
        path,
        "enumerate",
        half_width_pp=10,
        primary_comparisons=[
            {"metric": "recommended"},
            {"metric": "hits@1"},
            {"metric": "mentioned", "scope": "openings"},
        ],
    )
    text = cli(*args, "--dry-run")
    assert "Primary comparisons: 33 | independent" in text
    assert text.count("independent | newcombe") == 30
    assert text.count("independent | hoeffding") == 3
    assert "Fixed target" in text
    assert not calls["bb"]


@pytest.mark.parametrize("mode", ["scenarios", "enumerate"])
def test_size_from_yaml_and_sequential_extension(buyer, mode):
    path, out, calls = buyer
    args = setup_study(path, mode)
    flags = ["--" + mode] if mode != "scenarios" else []
    text = cli("plan", "sample-size", path, *flags, "--half-width-pp", 10)
    assert "Fixed target: 136 repeats" in text
    assert "independent | newcombe" in text
    limited = cli(
        "plan", "sample-size", path, *flags, "--half-width-pp", 10, "--budget-usd", 0.00001
    )
    assert "Estimated additional complete repeats: 0" in limited
    assert not out.exists()
    assert not calls["bb"]
    args = setup_study(path, mode, method="sequential")
    cli(*args, "--repeats", 1, "--approve-usd", 30)
    folder = next(out.glob("*/report.json")).parent
    result = json.loads(cli("report", "primary", folder))
    assert result["status"] == "sequential"
    assert result["comparisons"][0]["interval_pp"]
    cli(*args, "--repeats", 2, "--approve-usd", 30)
    assert json.loads(cli("report", "primary", folder))["complete_repeats"] == 2
    if mode == "enumerate":
        assert "Collect complete blocks within budget" in cli(*args, "--dry-run")
    before = len(calls["bb"])
    setup_study(path, mode, method="sequential", primary_comparisons=[{"metric": "mentioned"}])
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--repeats", 3, "--approve-usd", 30)
    assert before == len(calls["bb"])


def test_a_pilot_cannot_be_promoted_after_looking(buyer):
    path, _, calls = buyer
    cli("enumerate", path, "--repeats", 1, "--approve-usd", 30)
    before = len(calls["bb"])
    args = setup_study(path, "enumerate", repeats=1)
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--dry-run")
    assert before == len(calls["bb"])


@pytest.mark.parametrize("mode", ["scenarios", "enumerate"])
def test_budget_only_preview_never_sets_a_fixed_target(buyer, mode):
    path, out, calls = buyer
    args = setup_study(path, mode)
    flags = args[3:] if mode == "scenarios" else ["--" + mode]
    command = ("plan", "sample-size", path, *flags, "--budget-usd")
    before = path.read_bytes()
    text = cli(*command, 100)
    assert "Fixed sample preview only" in text
    assert "Budget precision at" in text
    assert "Illustrative precision with $100" in text
    assert "To freeze this sample, use --repeats" in text
    assert "Fixed target:" not in text
    assert "No complete repeat fits" in cli(*command, 0)
    assert path.read_bytes() == before
    assert not out.exists()
    with pytest.raises(ConfigError, match="fixed analysis requires"):
        cli(*args, "--dry-run")
    assert not calls["bb"]


def test_unplanned_study_gets_only_a_hypothetical_budget_preview(buyer):
    path, out, calls = buyer
    before = path.read_bytes()
    command = ("plan", "sample-size", path, "--enumerate")
    with pytest.raises(ConfigError, match="primary_comparisons"):
        cli(*command)
    text = cli(*command, "--budget-usd", 100)
    assert "No analysis configured" in text
    assert "final recommendations" in text
    assert "Budget precision at" in text
    assert path.read_bytes() == before
    assert not out.exists()
    assert not calls["bb"]


@pytest.mark.parametrize("mode", ["scenarios", "enumerate"])
def test_budget_precision_respects_provider_balance_without_changing_primary_goal(buyer, mode):
    path, out, calls = buyer
    args = setup_study(path, mode, half_width_pp=10)
    flags = args[3:] if mode == "scenarios" else ["--" + mode]
    yaml = YAML()
    doc = yaml.load(path)
    doc["budget"]["usd_per_provider"] = 0.00001
    with path.open("w") as stream:
        yaml.dump(doc, stream)
    text = cli("plan", "sample-size", path, *flags, "--budget-usd", 10)
    assert "Fixed target: 136 repeats" in text
    assert "Illustrative precision with $10 before limits" in text
    assert "Budget precision unavailable. No complete repeat fits" in text
    assert "primary CI stays pending" in text
    assert not calls["bb"]
    assert not out.exists()


@pytest.mark.parametrize("mode", ["scenarios", "enumerate"])
def test_sequential_budget_forecast_recognizes_saved_repeats(buyer, mode):
    path, _, calls = buyer
    args = setup_study(path, mode, method="sequential")
    cli(*args, "--repeats", 1, "--approve-usd", 30)
    before = len(calls["bb"])
    flags = args[3:] if mode == "scenarios" else ["--" + mode]
    command = ("plan", "sample-size", path, *flags, "--repeats", 2, "--budget-usd")
    text = cli(*command, 30)
    assert "normal_mixture" in text
    assert "Completed repeats: 1." in text
    assert "Estimated additional complete repeats: 1" in text
    unit = {"scenarios": "per scenario", "enumerate": "per order"}
    assert f"Budget precision at 2 {unit[mode]}" in text
    assert f"Budget precision at 1 {unit[mode]}" in cli(*command, 0)
    assert before == len(calls["bb"])


def test_per_order_topic_as_final_answer(buyer):
    path, out, _ = buyer
    from tests.runners.module_studies import set_topics

    yaml = YAML()
    doc = yaml.load(path)
    set_topics(
        doc,
        "Which analytics tool?",
        {"r1": "EU only.", "r2": "Need Okta."},
        "Recommend one?",
        max_buyer_turns=2,
    )
    doc["scenarios"]["one"] = [["opening", "r1"], "r2"]
    doc["enumerate"]["shared"].pop()
    with path.open("w") as stream:
        yaml.dump(doc, stream)
    args = setup_study(
        path,
        "enumerate",
        repeats=1,
        primary_comparisons=[
            {"metric": "recommended", "turn": 2},
            {"metric": "recommended", "turn": "final"},
        ],
    )
    assert "Primary comparisons: 1" in cli(*args, "--dry-run")
    cli(*args, "--approve-usd", 30)
    folder = next(out.glob("*/report.json")).parent
    overview = json.loads(cli("report", "overview", folder))
    assert overview["final_turn"] == 2
    assert overview["primary"]["comparisons"][0]["turn"] == "final"
    assert overview["decision"] is None
    if node := shutil.which("node"):
        runner = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, runner, folder, "primary"], text=True))
        assert "Primary · 90%" in view["rows"]


def test_per_order_keeps_two_assigned_arms_for_shared_wording(buyer):
    path, out, _ = buyer
    three_requirements(path)
    a, b = "region,logs,identity", "region,identity,logs"
    args = setup_study(
        path,
        "enumerate",
        repeats=1,
        primary_comparisons=[{"metric": "recommended", "turn": 1, "a": a, "b": b}],
    )
    cli(*args, "--approve-usd", 30)
    folder = next(out.glob("*/report.json")).parent
    row = json.loads(cli("report", "compare", folder, "--a", a, "--b", b, "--turn", 1))["turns"][0]
    assert row["primary"]["arm_a"]["scheduled"] == 1
    assert row["b"]["assigned"] == 1
    if node := shutil.which("node"):
        runner = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, runner, folder, "primary"], text=True))
        assert "Primary · 90%" in view["rows"]


@pytest.mark.parametrize("mode", ["scenarios", "enumerate"])
def test_resume_preserves_width_from_cli_with_sequential_cap(buyer, mode):
    path, out, calls = buyer
    args = setup_study(path, mode, method="sequential", repeats=2)
    cli(*args, "--half-width-pp", "10", "--approve-usd", "30")
    before = len(calls["bb"])
    cli(*args, "--report-only")
    folder = next(out.glob("*/report.json")).parent
    result = json.loads(cli("report", "primary", folder))
    assert result["half_width_pp"] == 10
    assert len(calls["bb"]) == before


@pytest.mark.parametrize("mode", ["scenarios", "enumerate"])
def test_fixed_interval_waits_for_last_assignment_in_block(buyer, mode, monkeypatch):
    from brao.calibration import independent_orders

    path, out, _ = buyer
    args = setup_study(path, mode, repeats=2)
    collect = independent_orders.collect_starts

    async def interrupt(assignments, *args):
        if assignments[0][0] == 2:
            await collect(assignments[:1], *args)
            raise CheckpointRequired("interrupted mid-block")
        await collect(assignments, *args)

    monkeypatch.setattr(independent_orders, "collect_starts", interrupt)
    with pytest.raises(CheckpointRequired, match="mid-block"):
        cli(*args, "--approve-usd", 30)
    folder = next(out.glob("*/report.json")).parent
    progress = json.loads(cli("report", "primary", folder))
    assert progress["complete_repeats"] == 1
    assert progress["status"] == "pending"
    assert progress["comparisons"][0]["interval_pp"] is None
    cli(*args, "--approve-usd", 30)
    result = json.loads(cli("report", "primary", folder))
    assert result["complete_repeats"] == 2
    assert result["comparisons"][0]["interval_pp"]


def test_sequential_precision_stops_before_cap_and_survives_resume(buyer):
    path, out, calls = buyer
    args = setup_study(path, "scenarios", method="sequential", half_width_pp=90, repeats=12)
    cli(*args, "--jobs", 1, "--approve-usd", 30)
    folder = next(out.glob("*/report.json")).parent
    result = json.loads(cli("report", "primary", folder))
    assert result["precision_reached"]
    assert 0 < result["complete_repeats"] < 12
    before = len(calls["bb"])
    cli(*args, "--jobs", 1, "--approve-usd", 30)
    assert len(calls["bb"]) == before
