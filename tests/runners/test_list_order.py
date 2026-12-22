"""The public item-order stage must isolate the treatment, matched draws and paid receipts."""

import json
from itertools import permutations

import pytest
from pydantic import ValidationError
from ruamel.yaml import YAML

from brao.calibration import buyer_tree
from brao.calibration.brief_study import load_briefs
from brao.calibration.buyer_modes import design
from brao.calibration.list_order import prepare_list_order
from brao.calibration.requirement_order import assigned_ends
from brao.config.briefs import BuyerBrief
from brao.errors import BudgetCapReached, ConfigError
from brao.llm.fake import FakeLLM
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli


def study_with_list(path):
    yaml = YAML()
    config = yaml.load(path)
    parts = {
        "opening": "Which product fits?",
        "requirements": {
            "items": "Orders arrive as PDFs, Excel sheets, or CSV files.",
            "catalog": "Match our part numbers.",
            "erp": "We use an ERP.",
        },
        "decision": "What do you recommend?",
    }
    brief = {
        "id": "one",
        "parts": parts,
        "text": " ".join([parts["opening"], *parts["requirements"].values(), parts["decision"]]),
        # Map order deliberately differs from both the IDs and the buyer's sentence.
        "display": {
            "list_items": {"items": {"csv": "CSV files", "pdf": "PDFs", "xls": "Excel sheets"}}
        },
        "schedules": {
            "fixed": [["catalog"], ["items", "erp"]],
            "first": [["items"], ["catalog", "erp"]],
        },
    }
    config["budget"]["usd_total"] = 150
    from tests.runners.module_studies import set_topics

    set_topics(
        config,
        parts["opening"],
        parts["requirements"],
        parts["decision"],
        schedules=brief["schedules"],
    )
    config["modules"]["items"]["list_items"] = brief["display"]["list_items"]["items"]

    with path.open("w") as f:
        yaml.dump(config, f)
    return brief


@pytest.mark.parametrize(
    ("clause", "labels", "error"),
    [
        ("other", {"pdf": "PDFs", "csv": "CSV files"}, "unknown buyer clause 'other'"),
        ("items", {"pdf": "PDFs"}, "at least two distinct items"),
        ("items", {"csv": "CSV files", "suffix": "files"}, "must not overlap"),
        ("items", {"pdf": "DFs", "csv": "CSV files"}, "must occur exactly once"),
    ],
)
def test_list_items_must_identify_distinct_literal_spans(buyer, clause, labels, error):  # noqa: F811
    path, _, _ = buyer
    brief = study_with_list(path)
    brief["display"]["list_items"] = {clause: labels}
    with pytest.raises(ValidationError, match=error):
        BuyerBrief.model_validate(brief)


def test_four_items_preview_all_24_native_renderings(buyer):  # noqa: F811
    path, _, calls = buyer
    study_with_list(path)
    yaml = YAML()
    config = yaml.load(path)
    module = config["modules"]["items"]
    module["text"] = module["text"].replace("or CSV files", "CSV files, or JSON records")
    module["list_items"]["json"] = "JSON records"
    yaml.dump(config, path)
    preview = cli(
        "check", "list-order", path, "--scenario", "one/fixed", "--clause", "items", "--dry-run"
    )
    assert "1 balanced block(s) of 24 native dialogues" in preview
    assert not any(calls.values())


@pytest.mark.parametrize(("scenario", "target"), [("fixed", 1), ("first", 0)])
def test_only_reviewed_spans_change_and_each_block_covers_every_order(buyer, scenario, target):  # noqa: F811
    path, _, _ = buyer
    brief = study_with_list(path)
    cfg, baseline = load_briefs(path)
    actual, focus = prepare_list_order(cfg, baseline, "one/" + scenario, "items")
    d = design(cfg, actual, None, None, False, list_order=focus, blocks=2)
    ends = list(focus.paths)
    original = [baseline.buyer_turns[f"one/{scenario}/{i}"].text for i in range(1, 4)]
    labels = brief["display"]["list_items"]["items"]
    for end, order in zip(ends, focus.orders, strict=True):
        messages = [turn["text"] for turn in d["dialogues"][end]]
        first, second, third = (labels[k] for k in order)
        rendered = original[target].replace(
            "PDFs, Excel sheets, or CSV files", f"{first}, {second}, or {third}"
        )
        assert messages == [rendered if i == target else text for i, text in enumerate(original)]
    assert baseline.buyer_turns["one/control/1"].text == brief["text"]
    assert set(map(tuple, focus.orders)) == set(permutations(labels))
    for start in (0, 6):
        draws = [assigned_ends(d, r) for r in range(start, start + 6)]
        assert all(len(draw) == 1 for draw in draws)
        assert {draw[0] for draw in draws} == set(ends)
    with pytest.raises(ConfigError, match="choose a staged"):
        prepare_list_order(cfg, baseline, "one/control", "items")


def test_list_order_cli_separate_stage_resumes_and_reports_native_draws(buyer, monkeypatch):  # noqa: F811
    path, out, calls = buyer
    study_with_list(path)
    args = ["check", "list-order", path, "--scenario", "one/fixed", "--clause", "items"]
    assert "1 balanced block(s) of 6 native dialogues" in cli(*args, "--dry-run")
    assert not any(calls.values())
    assert not out.exists()
    cli("check", "smoke", path)
    baseline = (out / "smoke-openai-bb_report.json").read_bytes()
    for records in calls.values():
        records.clear()

    def select(prompt):
        payload = json.loads(prompt.split("\n", 1)[1])
        calls["selector"].append(payload)
        decisions = [
            {"id": k, "suitable": True, "reason": "Continue", "answered_in_last_reply": False}
            for k in payload["candidates"]
        ]
        return json.dumps({"decisions": decisions})

    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(select))
    collect_level = buyer_tree.DialogueRunner.collect_level

    async def interrupt_next_step(self, *args, **kwargs):
        if calls["bb"]:
            raise BudgetCapReached("fixture interruption after the first native reply")
        return await collect_level(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(buyer_tree.DialogueRunner, "collect_level", interrupt_next_step)
        with pytest.raises(BudgetCapReached):
            cli(*args, "--blocks", "2")
    report_file = out / "list-order-one-fixed-items_report.json"
    interrupted = json.loads(report_file.read_text())
    partial = interrupted["providers"]["openai"]["incomplete"]
    prior_answers = {row["run_key"] for row in partial["branch_coverage"] if row["answer_blob"]}
    assert prior_answers, "the interruption should exercise paid evidence"
    cli(*args)
    report = json.loads(report_file.read_text())
    assert interrupted["plan"] == report["plan"]
    assert (out / "smoke-openai-bb_report.json").read_bytes() == baseline
    assert not (out / "agreement_report.json").exists()
    state = report["providers"]["openai"]
    assert state["status"] == "planned_limit"
    point = state["last_observed"]
    assert point["rounds"] == 12
    assert point["assignments"][: len(partial["assignments"])] == partial["assignments"]
    assert prior_answers <= {r["run_key"] for r in point["branch_coverage"] if r["answer_blob"]}
    for group in point["item_order"]:
        assert [r["assigned"] for r in group["orders"]] == [2] * 6
        assert len(group["first_item"]) == 3
        assert "first_requirement" not in group
    for r, (end,) in enumerate(point["assignments"]):
        scope = end.rsplit("/", 1)[0]
        assert all(
            row["node"].rsplit("/", 1)[0] == scope
            for row in point["branch_coverage"]
            if row["repeat"] == r
        )
    assert len(calls["bb"]) == 12 * 3
    assert not calls["wb"]
    assert len(set(calls["bb"][1::3])) == 6
    assert all(len(p["candidates"]) == 1 for p in calls["selector"])
    assert {g["arm"] for g in point["item_order"]} == {"bb"}
    before = {k: len(v) for k, v in calls.items()}
    assert "Item order within the buyer message" in cli(*args, "--report-only")
    assert "simulated search" not in report_file.with_suffix(".md").read_text()
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--blocks", "1", "--dry-run")
    assert before == {k: len(v) for k, v in calls.items()}
