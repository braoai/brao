# ruff: noqa: F811 (shared pytest fixture)
"""Independent module permutations, automatic boundaries and named scenarios."""

import json
import shutil
import subprocess
from functools import partial
from pathlib import Path

import pytest
from pydantic import ValidationError
from ruamel.yaml import YAML

from brao import cli as commands
from brao.calibration import buyer_tree
from brao.category import buyer_selector
from brao.category.dialogues import compile_dialogues
from brao.config.briefs import BriefStudy
from brao.errors import CheckpointRequired
from brao.llm.fake import FakeLLM
from brao.runners.blackbox import measure as bb
from brao.runners.blackbox.fake import FakeBlackBox
from tests.runners.research_cases import captured
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli
from tests.runners.test_routed_scenarios import selector


def study(path):
    doc = YAML().load(path)
    del doc["control"]
    doc["modules"]["kit"] = {"text": "Which accessories?", "label": "Shopping list"}
    doc["scenarios"] = {
        "pilot": [["opening", "r1"], "r2", "decision"],
        "rollout": [["opening", "r1"], "r2", "kit", "decision"],
    }
    doc["scenario_labels"] = {"pilot": "Choose a device", "rollout": "Plan a purchase"}
    doc["enumerate"].pop("schedules")
    doc["analysis"] = {
        "method": "fixed",
        "repeats": 1,
        "primary_comparisons": [{"metric": "recommended", "turn": "final"}],
    }
    return doc


def test_independent_scenario_selection_and_labels(buyer, monkeypatch):
    path, out, calls = buyer
    doc = study(path)
    YAML().dump(doc, path)
    selector(monkeypatch, lambda *_: True)
    preview = cli("run", "scenarios", path, "--dry-run")
    for key, label in doc["scenario_labels"].items():
        assert f"{label} ({key})" in preview
    assert "pilot vs rollout" in preview
    assert "Primary comparisons: 1" in preview
    assert "EU only." in cli("check", "control", path, "--dry-run")
    assert not calls["bb"]
    cli("run", "scenarios", path, "--approve-usd", "5")
    report = next(out.glob("routes-*/report.json"))
    data = json.loads(report.read_text())
    assert data["design"]["scenario_labels"] == doc["scenario_labels"]
    assert {r["scenario"] for r in data["rows"]} == {"pilot", "rollout"}
    assert calls["bb"].count("Which accessories?") == 1
    assert "Plan a purchase" in cli("report", "overview", report)


@pytest.mark.parametrize("merge", [True, False])
def test_shared_boundaries_run_and_report(buyer, monkeypatch, merge):
    path, out, calls = buyer
    doc = study(path)
    shared = doc["enumerate"]["shared"]
    shared[0]["merge"] = merge
    if not merge:
        shared.insert(1, {"module": "kit", "at": "end"})
    YAML().dump(doc, path)
    decisions = selector(monkeypatch, lambda p, t: t in ("Need Okta.", "EU only."))
    args = ("enumerate", path)
    preview = cli(*args, "--dry-run")
    assert "r1,r2 vs r2,r1" in preview
    assert "pilot vs rollout" not in preview
    assert preview.count("Recommend one?") == 2
    assert not calls["bb"]
    cli(*args, "--approve-usd", "5")
    assert calls["bb"].count("Recommend one?") == 2
    assert calls["bb"].count("Which accessories?") == (0 if merge else 2)
    if merge:
        assert calls["bb"].count("Which analytics tool? EU only.") == 1
        assert calls["bb"].count("Which analytics tool? Need Okta.") == 1
    else:
        assert calls["bb"].count("Which analytics tool?") == 2
    assert all(
        question not in ("Recommend one?", "Which accessories?")
        for d in decisions
        for question in d["candidates"].values()
    )
    folder = next(out.glob("*/report.json")).parent
    overview = json.loads(cli("report", "overview", folder))
    assert overview["primary"]["status"] == "complete"
    assert overview["final_turn"] == (3 if merge else 5)
    assert overview["decision"] == "Recommend one?"
    assert overview["shared_before"] == ([] if merge else ["opening"])
    assert overview["shared_after"] == ([] if merge else ["kit"])
    cli("report", "compare", folder, "--a", "r1", "--b", "r2", "--turn", "all")
    assert overview["module_ids"] == sorted(
        ["opening", "r1", "r2", "decision"] + ([] if merge else ["kit"])
    )
    assert not overview["fallback_modules"]
    for module, number in [("opening", 1), ("decision", 3 if merge else 5)]:
        result = json.loads(cli("report", "compare", folder, "--module", module))
        col = result["turns"][0]["a"]
        assert col["turn"] == number
        assert all(module in group for group in col["module_groups"])
    matched = json.loads(
        cli(
            "report",
            "replies",
            folder,
            "--where",
            "turn=1,question=opening",
            "--where",
            "turn=final,question=decision",
        )
    )
    assert matched["total"] == 2
    assert all(r["modules"] == ["decision"] for r in matched["items"])
    first = json.loads(cli("report", "replies", folder, "--question", "opening", "--turn", "1"))
    assert first["total"] == 2
    assert all(r["modules"][0] == "opening" for r in first["items"])
    if node := shutil.which("node"):
        runner = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, runner, folder, "primary"], text=True))
        assert "Newcombe" in view["panel"] or "Hoeffding" in view["panel"]


@pytest.mark.parametrize("ask_kit", [True, False])
def test_declined_topics_do_not_block_the_next_question_or_fixed_decision(
    buyer, monkeypatch, ask_kit
):
    path, out, calls = buyer
    doc = study(path)
    doc["enumerate"]["modules"].append("kit")
    doc["modules"]["r2"]["text"] = "We already use Splunk ES."
    doc["enumerate"]["schedules"] = {
        "region": [["r1"], ["r2"], ["kit"]],
        "identity": [["r2"], ["r1"], ["kit"]],
    }
    YAML().dump(doc, path)
    decisions = selector(monkeypatch, lambda p, q: ask_kit and q == "Which accessories?")
    original = FakeBlackBox.run

    async def record(self, prompt, *, location, history=None):
        if prompt == "Recommend one?":
            transcripts.append([m["content"] for m in history if m["role"] == "user"])
        return await original(self, prompt, location=location, history=history)

    transcripts = []
    monkeypatch.setattr(FakeBlackBox, "run", record)
    args = ("enumerate", path)
    cli(*args, "--approve-usd", "5")
    assert calls["bb"].count("Recommend one?") == 2
    assert calls["bb"].count("Which accessories?") == (2 if ask_kit else 0)
    assert sorted(transcripts) == [
        [f"Which analytics tool? {topic}"] + (["Which accessories?"] if ask_kit else [])
        for topic in ("EU only.", "We already use Splunk ES.")
    ]
    assert all(len(d["history"]) == 2 for d in decisions)
    assert all("Recommend one?" not in d["candidates"].values() for d in decisions)
    folder = next(out.glob("*/report.json")).parent
    rows = json.loads(cli("report", "replies", folder, "--where", "turn=final,question=decision"))
    assert rows["total"] == 2
    assert all(r["modules"] == ["decision"] and r["recommended"] for r in rows["items"])
    assert all(r["source_turn"] == 4 for r in rows["items"])
    assert sorted(r["company_named_by_buyer"] for r in rows["items"]) == [False, True]
    middle = json.loads(cli("report", "replies", folder, "--turn", "2"))
    assert middle["total"] == 2
    for item in middle["items"]:
        assert not item["modules"]
        assert not item["run_key"]
        assert item["status"] == "skipped"
    steps = json.loads(cli("report", "transitions", folder, "--dialogue", "1"))["items"]
    assert {r["turn"] for r in steps} == {1}
    assert {r.get("candidate_turn", 2) for r in steps} == {2, 3}
    overview = json.loads(cli("report", "overview", folder))
    assert overview["primary"]["status"] == "complete"
    if node := shutil.which("node"):
        runner = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, runner, folder, "enumeration"], text=True))
        assert "Final answer" in view["single"]["headings"]
    before = len(calls["bb"]), len(decisions)
    cli(*args)
    assert (len(calls["bb"]), len(decisions)) == before


def test_whitebox_closes_on_actual_history_after_skip(buyer, monkeypatch):
    path, out, calls = buyer
    YAML().dump(study(path), path)
    selector(monkeypatch, lambda *_: False)
    captured(
        commands.enumerate_scenarios,
        path,
        box="wb",
        approve_usd=5,
    )
    prompts = [
        [m["content"] for m in history if m.get("role") == "user"] for history in calls["wb"]
    ]
    assert sorted(p for p in prompts if len(p) > 1) == [
        ["Which analytics tool? EU only.", "Recommend one?"],
        ["Which analytics tool? Need Okta.", "Recommend one?"],
    ]
    folder = next(out.glob("*/report.json")).parent
    final = json.loads(cli("report", "replies", folder, "--turn", "final"))
    assert final["total"] == 2
    assert all(r["modules"] == ["decision"] for r in final["items"])


def test_failed_assessment_cannot_trigger_a_skip_or_fixed_closing(buyer, monkeypatch):
    path, _, calls = buyer
    YAML().dump(study(path), path)
    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(lambda _: "{}"))
    args = ("enumerate", path, "--approve-usd", "5")
    with pytest.raises(CheckpointRequired):
        cli(*args)
    assert calls["bb"]
    assert all(q.startswith("Which analytics tool?") for q in calls["bb"])
    selector(monkeypatch, lambda *_: False)
    cli(*args)
    assert calls["bb"].count("Recommend one?") == 2
    assert len(calls["bb"]) == 4


def test_smoke_keeps_the_mandatory_closing_after_a_declined_topic(buyer, monkeypatch):
    path, _, calls = buyer
    selector(monkeypatch, lambda *_: False)
    captured(commands.check_smoke, path, box="both")
    assert "Recommend one?" in calls["bb"]
    assert any(turn[-1]["content"] == "Recommend one?" for turn in calls["wb"])
    assert "Need Okta." not in calls["bb"]
    assert "EU only." not in calls["bb"]


def test_resume_respects_frozen_rejection_rule(buyer, monkeypatch):
    path, out, calls = buyer
    YAML().dump(study(path), path)
    selector(monkeypatch, lambda *_: False)
    args = ("enumerate", path)
    with monkeypatch.context() as patch:
        patch.setattr(buyer_selector, "followup_design", lambda frozen: {})
        cli(*args, "--approve-usd", "5")
    assert "Recommend one?" not in calls["bb"]
    cli(*args)
    folder = next(out.glob("*/report.json")).parent
    final = json.loads(cli("report", "replies", folder, "--turn", "final"))
    assert final["total"] == 2
    assert all(not r["run_key"] for r in final["items"])


@pytest.mark.parametrize("ask", [True, False])
def test_asked_fallback_uses_its_own_id(buyer, monkeypatch, ask):
    path, out, _ = buyer
    doc = study(path)
    doc["modules"]["decision"]["label"] = "Pick an analytics tool"
    doc["enumerate"]["competitor_branch"] = {
        "selection": "mentioned",
        "conditions": {"alternatives": {"min": 2, "status": "mentioned"}},
        "question": "Which of {options} would you choose?",
    }
    YAML().dump(doc, path)

    def extractor(model, env):
        return FakeLLM(
            lambda prompt: (
                '{"vendors":[{"name":"Splunk","outcome":"recommended"}]}'
                if '"vendors"' in prompt
                else '{"shortlist":["Splunk"]}'
            )
        )

    monkeypatch.setattr(bb, "run_blackbox", partial(bb.run_blackbox, llm_factory=extractor))
    selector(monkeypatch, lambda p, t: ask or t in ("Need Okta.", "EU only."))
    cli("enumerate", path, "--approve-usd", "5")
    folder = next(out.glob("*/report.json")).parent
    overview = json.loads(cli("report", "overview", folder))
    assert overview["fallback_modules"] == ["decision"]
    assert "decision" not in overview["module_ids"]
    rows = json.loads(cli("report", "replies", folder, "--where", "turn=final,question=decision"))
    if not ask:
        assert rows["total"] == 0
        all_rows = json.loads(cli("report", "replies", folder))
        assert all_rows["total"] == 2
        assert all(not r["modules"] for r in all_rows["items"])
        no = json.loads(cli("report", "replies", folder, "--where", "turn=final,recommended=false"))
        assert no["total"] == 0
        return
    assert rows["total"] == 2
    assert all(r["modules"] == ["decision"] for r in rows["items"])
    assert all(r["buyer_question"] == "Recommend one?" for r in rows["items"])
    if node := shutil.which("node"):
        runner = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(subprocess.check_output([node, runner, folder, "enumeration"], text=True))
        assert "Pick an analytics tool" in dict(view["single"]["details"]).values()


def test_ordered_shared_groups_and_merged_final(buyer):
    path, _, _ = buyer
    doc = study(path)
    doc["enumerate"]["shared"] = [
        {"module": "opening", "at": "start"},
        {"module": "kit", "at": "end"},
        {"module": "decision", "at": "end", "merge": True},
    ]
    panel = BriefStudy.model_validate(doc).panel()
    turns = compile_dialogues([panel])
    assert [t.modules for t in turns.values() if t.scenario == "order_1"] == [
        ("opening",),
        ("r1",),
        ("r2",),
        ("kit", "decision"),
    ]
    assert [t.text for t in turns.values() if t.scenario == "order_1"] == [
        "Which analytics tool?",
        "EU only.",
        "Need Okta.",
        "Which accessories? Recommend one?",
    ]
    doc["enumerate"]["shared"].pop(1)
    panel = BriefStudy.model_validate(doc).panel()
    turns = compile_dialogues([panel])
    assert [t.modules for t in turns.values() if t.scenario == "order_2"] == [
        ("opening",),
        ("r2",),
        ("r1", "decision"),
    ]
    assert [t.text for t in turns.values() if t.scenario == "order_2"] == [
        "Which analytics tool?",
        "Need Okta.",
        "EU only. Recommend one?",
    ]


@pytest.mark.parametrize(
    "plan",
    [
        {"source": "pilot"},
        {"modules": []},
        {"modules": ["r1", "r1"]},
        {"modules": ["r1", "missing"]},
        {"modules": ["r1", "decision"]},
        {"modules": ["r1"], "shared": [{"module": "r1", "at": "start"}]},
        {"modules": ["r1"], "shared": [{"module": "decision", "at": "start"}]},
        {"modules": ["r1"], "shared": [{"module": "opening", "at": 0}]},
        {"modules": ["r1"], "shared": [{"module": "opening", "at": "start", "merge": 1}]},
        {"modules": ["r1"], "shared": [{"module": "missing", "at": "end"}]},
    ],
)
def test_invalid_enumeration_is_rejected(buyer, plan):
    path, _, _ = buyer
    doc = study(path)
    doc["enumerate"] = plan
    with pytest.raises(ValidationError, match="enumerate"):
        BriefStudy.model_validate(doc)
