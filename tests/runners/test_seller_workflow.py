"""Public seller workflow with priced offline agents."""

import json
from functools import partial

import pytest
from ruamel.yaml import YAML

from brao import cli as commands
from brao.budget.guard import spent
from brao.calibration.brief_study import load_briefs
from brao.errors import ConfigError
from brao.storage import storage_paths
from brao.storage.db import open_engine
from tests.runners.module_studies import role_config
from tests.runners.research_cases import bundle_study, captured, paired_tree, whitebox_pairs
from tests.runners.saved_dialogues import paired_protocol
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli


def test_one_box_smoke_and_scenarios_keep_separate_receipts(buyer):  # noqa: F811
    path, out, calls = buyer
    # A CLI override must survive resume even when the YAML has an explicit default.
    path.write_text(path.read_text() + "\nbuyer_mode: adaptive\n")
    cli("check", "smoke", path, "--buyer-mode", "scripted")
    smoke = json.loads((out / "smoke-openai-bb_report.json").read_text())
    assert smoke["plan"]["design"]["boxes"] == {"bb": "bb"}
    assert calls["bb"]
    assert not calls["selector"]
    assert not calls["wb"]
    assert "measured smoke" in bundle_study(path, budget_usd=4, dry_run=True)
    before = len(calls["bb"])
    args = ["run", "scenarios", path]
    cli(*args, "--repeats", 2)
    assert len(calls["bb"]) == before + 2
    paid = len(calls["bb"])
    cli(*args)
    cli("report", "funnel", path, "--stage", "scenarios")
    saved_smoke = next(out.glob("smoke-*/funnel.html"))
    assert "autodiscovery" not in json.loads(cli("report", "overview", saved_smoke))["groups"][0]
    assert len(calls["bb"]) == paid
    assert not calls["wb"]
    captured(
        commands.run_scenarios,
        path,
        box="wb",
        repeats=1,
    )
    assert len(calls["bb"]) == paid
    assert calls["wb"]


def test_selected_agreement_uses_fresh_pairs_and_one_scenario_has_no_ccc(buyer):  # noqa: F811
    path, out, calls = buyer
    run = partial(paired_tree, path, scenarios=["one/region"])
    run(pairs=2, buyer_mode="scripted")
    report = json.loads(next(out.glob("agreement-openai-both-*_report.json")).read_text())
    complete = report["providers"]["openai"]["last_complete"]
    assert len(calls["bb"]) == len(calls["wb"]) == 6
    assert complete["inter_ccc"] is None
    assert complete["rmse_pp"] == 0
    assert complete["company_cases"][0]["hits"] == {"bb": 2, "wb": 2}
    folder = next(out.glob("agreement-openai-both-*/report.json")).parent
    counts = json.loads(cli("report", "compare", folder, "--turn", "final", "--pair", "1"))[
        "turns"
    ][0]
    assert counts["paired_known"] == counts["matched"] == 2
    assert counts["bb"]["yes"] == counts["wb"]["yes"] == 2
    sources = json.loads(cli("report", "compare", folder, "--turn", "final", "--metric", "source"))
    assert sources["turns"][0]["reported_by"] == ["bb", "wb"]
    unavailable = json.loads(
        cli("report", "compare", folder, "--turn", "final", "--metric", "returned")
    )
    assert unavailable["turns"][0]["reported_by"] == ["wb"]
    assert unavailable["turns"][0]["difference_interval_pp"] is None
    run(report_only=True)
    assert len(calls["bb"]) == len(calls["wb"]) == 6
    with pytest.raises(ConfigError, match="unknown --scenario"):
        paired_tree(path, pairs=1, scenarios=["one/absent"], dry_run=True)


def test_bundle_starts_from_reviewed_orders_and_feeds_agreement(buyer):  # noqa: F811
    path, out, calls = buyer
    collect = partial(bundle_study, path, budget_usd=7, one_block=True)
    preview = collect(dry_run=True)
    assert "representative" in preview
    assert not any(calls.values())
    collect()
    result = json.loads(next(out.glob("*pairs_report.json")).read_text())
    assert result["bundling"]["complete_pairs"] > 0
    assert result["design"]["bundling"]["representative"]["order"] == ["r1", "r2"]
    assert "pairs" in whitebox_pairs(
        path, pairs=1, budget_usd=2, dry_run=True, scenarios=["one/region"]
    )


def test_native_only_study_and_provider_selection(buyer):  # noqa: F811
    path, _out, calls = buyer
    yaml = YAML()
    config = path.parent / yaml.load(path)["provider_config"]
    calibration = yaml.load(config)
    next(p for p in calibration["providers"] if p["name"] == "openai").pop("whitebox")
    with config.open("w") as f:
        yaml.dump(calibration, f)
    cli("check", "smoke", path, "--buyer-mode", "scripted")
    assert calls["bb"]
    assert not calls["wb"]
    for box in ("wb", "both"):
        assert "Invalid value" in cli("check", "smoke", path, "--box", box, "--dry-run", code=2)
    info = yaml.load(path)
    info["models"].append(role_config("anthropic"))
    with path.open("w") as f:
        yaml.dump(info, f)
    with pytest.raises(ConfigError, match="choose --provider"):
        cli("enumerate", path, "--dry-run")
    assert "Available for openai" in cli("enumerate", path, "--provider", "openai", "--dry-run")


def test_named_scenario_selects_its_own_ending_and_report(buyer):  # noqa: F811
    path, out, calls = buyer
    yaml = YAML()
    cfg = yaml.load(path)
    cfg["enumerate"]["competitor_branch"] = {"question": "Choose {company} or {competitor}?"}
    with path.open("w") as f:
        yaml.dump(cfg, f)
    selected = "one/vs__identity__1"
    assert "Microsoft Sentinel" in bundle_study(
        path, scenario=selected, bundle_pair="r1,r2", budget_usd=8, dry_run=True
    )
    paired_tree(path, pairs=1, buyer_mode="scripted", scenarios=[selected])
    report = next(out.glob("agreement-openai-both-*_report.md")).read_text()
    overview = report.split("### Where the company appeared", 1)[1].split("###", 1)[0]
    assert "Microsoft Sentinel 1/1" in overview
    assert calls["bb"][-1] != calls["bb"][0]


@pytest.mark.parametrize("both_boxes", [False, True])
def test_previous_smoke_remains_readable_after_funding_the_main_study(buyer, both_boxes):  # noqa: F811
    path, out, calls = buyer
    if both_boxes:
        captured(commands.check_smoke, path, box="both")
        paired_protocol(path)
    else:
        cli("check", "smoke", path, "--buyer-mode", "scripted")
    smoke = out / ("smoke_report.json" if both_boxes else "smoke-openai-bb_report.json")
    initial = json.loads(smoke.read_text())["plan"]
    yaml = YAML()
    config = yaml.load(path)
    config["budget"]["usd_total"] = initial["design"]["usd_total"] + 20
    with path.open("w") as stream:
        yaml.dump(config, stream)
    before = {name: len(records) for name, records in calls.items()}
    captured(commands.report_funnel, path, stage="smoke", box="both" if both_boxes else "bb")
    assert json.loads(smoke.read_text())["plan"] == initial
    _, study = load_briefs(path)
    engine = open_engine(storage_paths(study.calibration).db, read_only=True)
    try:
        paid = spent(engine, study.cal.experiment.name).total
    finally:
        engine.dispose()
    preview = cli("enumerate", path, "--dry-run")
    assert f"Available for openai: ${config['budget']['usd_total'] - paid:.2f}" in preview
    assert {name: len(records) for name, records in calls.items()} == before
