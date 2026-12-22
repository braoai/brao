# ruff: noqa: F811 (shared pytest fixture)
import json

import pytest
from ruamel.yaml import YAML

from brao import cli as commands
from brao.calibration.brief_study import load_briefs
from tests.runners.research_cases import captured
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli
from tests.runners.test_routed_scenarios import selector


def price_rule(amount="7291.37"):
    return {
        "type": "factual",
        "module": "price",
        "expected": {"amount": amount, "currency": "USD", "period": "month"},
        "source": {"url": "https://example.test/price", "as_of": "2026-01-01"},
    }


def module_fixture(path, control="whole"):
    config = YAML().load(path)
    config.update(
        verification_rules={"price": price_rule()},
        modules={
            "a": "Question A?",
            "b": {"text": "Question B?", "verify": ["price"]},
            "c": "Question C?",
            "other": "Unrelated buyer situation.",
        },
        scenarios={
            "whole": [["a", "b", "c"]],
            "grouped": [["a", "b"], "c"],
            "each": ["a", "b", "c"],
        },
        enumerate=None,
        control=control,
        control_repeats=1,
    )
    YAML().dump(config, path)
    return config


@pytest.mark.parametrize("box", ["bb", "wb"])
def test_group_boundaries_in_actual_replies_and_portable_funnel(buyer, monkeypatch, box):
    path, out, calls = buyer
    module_fixture(path)
    decisions = selector(monkeypatch, lambda p, t: True)
    captured(commands.run_scenarios, path, box=box, repeats=1, approve_usd=9)
    report = next(out.glob("routes-*/report.json"))
    data = json.loads(report.read_text())
    rows = {r["scenario"]: r for r in data["rows"]}
    assert [[t["modules"] for t in rows[k]["turns"]] for k in ("grouped", "each")] == [
        [["a", "b"], ["c"]],
        [["a"], ["b"], ["c"]],
    ]
    assert [t["prompt"] for t in rows["grouped"]["turns"]] == [
        "Question A? Question B?",
        "Question C?",
    ]
    assert rows["grouped"]["outcome_turn"] == 2
    assert rows["each"]["outcome_turn"] == 3
    for secret in ("7291.37", "Unrelated buyer situation."):
        assert secret not in json.dumps(calls[box])
        assert secret not in json.dumps(decisions)
    key = rows["grouped"]["turns"][0]["run_key"]
    for file in (report, next(out.glob("routes-*/funnel.html"))):
        overview = json.loads(cli("report", "overview", file))
        assert overview["module_groups"]["a+b"] == ["a", "b"]
        assert overview["verification_rules"]["b/price"]["expected"]["amount"] == "7291.37"
        assert json.loads(cli("report", "answer", file, key))["modules"] == ["a", "b"]


def test_control_uses_selected_multiturn_protocol_and_keeps_starts_separate(buyer, monkeypatch):
    path, out, _ = buyer
    config = module_fixture(path, "grouped")
    choices = selector(monkeypatch, lambda p, t: True)
    from functools import partial

    from brao.llm.fake import FakeLLM

    # Control discovery reads vendor roles from the standard post-answer extractor.
    from brao.runners.blackbox import measure
    from brao.runners.blackbox.fake import FakeBlackBox

    history = []

    def native(provider):
        box = FakeBlackBox(
            provider.name,
            lambda prompt: "Splunk and Elastic.",
            model=provider.model,
            item=provider.model,
        )
        history.append(box)
        return box

    original = measure.run_blackbox.func
    roles = '{"vendors":[{"name":"Splunk","outcome":"recommended"},{"name":"Elastic","outcome":"mentioned"}]}'
    monkeypatch.setattr(
        measure,
        "run_blackbox",
        partial(original, runner_factory=native, llm_factory=lambda *_: FakeLLM(lambda _: roles)),
    )
    assert "Question A? Question B?" in cli("check", "control", path, "--dry-run")
    assert not history
    cli("check", "control", path, "--approve-usd", "6")
    messages = [
        (q, h) for box in history for (q, _), h in zip(box.calls, box.histories, strict=True)
    ]
    assert [q for q, _ in messages] == ["Question A? Question B?", "Question C?"]
    assert any("Splunk and Elastic." in json.dumps(h) for _, h in messages[1:])
    report = json.loads((out / "control_report.json").read_text())
    assert report["groups"][0]["started"] == report["groups"][0]["recommended"] == 1
    assert (
        len(
            next(v for v in report["competitors"].values() if v["name"] == "Elastic")[
                "observations"
            ]
        )
        == 2
    )
    assert (out / report["groups"][0]["funnel"]).is_file()
    assert "7291.37" not in json.dumps(choices)
    config["verification_rules"]["limit"] = price_rule(7)
    config["modules"]["a"] = {
        "text": "Question A?",
        "label": "First question",
        "verify": ["limit"],
    }
    YAML().dump(config, path)
    cli("check", "control", path, "--report-only")
    cli("check", "control", path, "--approve-usd", "6")
    assert sum(len(b.calls) for b in history) == 2


def test_smoke_keeps_control_when_enumeration_uses_another_source(buyer):
    from brao.calibration.brief_study import dialogue_design

    path, _, _ = buyer
    config = module_fixture(path)
    config["scenarios"]["other_path"] = ["other", "c"]
    config["enumerate"] = {"modules": ["other", "c"]}
    YAML().dump(config, path)
    cfg, study = load_briefs(path)
    preview = dialogue_design(cfg, study, smoke=True)
    paths = preview["dialogues"]
    assert paths["whole/control/1"][0]["text"] == "Question A? Question B? Question C?"
    assert any(key.startswith("whole/order_") and len(steps) == 2 for key, steps in paths.items())


def test_control_conditional_comparison_before_a_mention_is_a_known_stop(buyer):
    path, out, calls = buyer
    config = module_fixture(path)
    config["modules"]["compare"] = {"selection": "mentioned", "question": "Choose {options}?"}
    config["scenarios"]["conditional"] = ["compare"]
    config["control"] = "conditional"
    YAML().dump(config, path)
    cli("check", "control", path, "--approve-usd", "5")
    group = json.loads((out / "control_report.json").read_text())["groups"][0]
    assert group["started"] == group["not_recommended"] == group["mention_known"] == 1
    assert group["recommended"] == group["mentioned"] == group["unknown"] == 0
    sizing = cli(
        "plan",
        "sample-size",
        out / "control_report.json",
        "--provider",
        "openai",
        "--harness",
        "bb",
        "--scenario",
        "conditional",
        "--denominator",
        "valid",
        "--half-width-pp",
        "10",
    )
    assert "0 valid decision replies, 1 pruned, 0 unknown among 1 starts" in sizing
    assert not calls["bb"]


def test_study_rejects_old_root_and_invalid_groups(buyer):
    from pydantic import ValidationError

    from brao.config.briefs import BriefStudy

    path, _, _ = buyer
    cfg = module_fixture(path)
    for bad in ([], [[]], [["a", "a"]], ["missing"], [[["a"]]]):
        with pytest.raises(ValidationError):
            BriefStudy.model_validate({**cfg, "scenarios": {"whole": bad}})
    for obsolete in ("briefs", "parts"):
        with pytest.raises(ValidationError):
            BriefStudy.model_validate({**cfg, obsolete: []})
    with pytest.raises(ValidationError):
        BriefStudy.model_validate({**cfg, "control": "missing"})
    assert load_briefs(path, control_only=True)[0].message(["a", "b"]) == "Question A? Question B?"


def test_typed_closings_validate_dependencies_and_keep_question_groups(buyer, tmp_path):
    from pydantic import ValidationError

    from brao.category.forms_survey import import_survey
    from brao.config.briefs import BriefStudy

    path, _, _ = buyer
    config = module_fixture(path)
    config["modules"].update(
        {
            "choose": {"selection": "decision", "question": "Which one?"},
            "shortlist": {
                "selection": "mentioned",
                "question": "Choose {options}?",
                "fallback": "choose",
            },
            "rival": {
                "selection": "fixed",
                "competitor": "Elastic",
                "question": "Choose {options}?",
            },
        }
    )
    config["scenarios"].update(
        open_question=["a", "choose"], joined=[["a", "choose"]], compare=["a", "shortlist"]
    )
    study = BriefStudy.model_validate(config)
    assert study.assignment("open_question") == ([["a"]], "choose")
    assert study.context("joined") == "Question A? Which one?"
    assert study.panel("joined").parts.decision == "Which one?"
    responses = tmp_path / "survey.csv"
    responses.write_text("Action\n@decision\nchoose\na\n")
    survey = import_survey(str(responses), study, ["Action"], None, None)
    assert {(tuple(p.topics), p.ending, p.count) for p in survey.paths} == {
        ((), "choose", 2),
        (("a",), "continue", 1),
    }
    for bad in (
        {"role": "decision", "text": "Which one?"},
        {"question": "Choose {options}?", "competitor": "Elastic"},
        {"selection": "fixed", "question": "Choose {options}?"},
        {"selection": "decision", "question": "Which one?", "competitor": "Elastic"},
        {"selection": "mentioned", "question": "Choose {options}?", "fallback": "a"},
        {"selection": "mentioned", "question": "Choose {options}?", "fallback": "shortlist"},
    ):
        with pytest.raises(ValidationError):
            BriefStudy.model_validate({**config, "modules": {**config["modules"], "bad": bad}})
    for invalid in (["choose", "a"], [["choose", "a"]], [["a", "rival"]], ["shortlist", "a"]):
        with pytest.raises(ValidationError):
            BriefStudy.model_validate(
                {**config, "scenarios": {**config["scenarios"], "bad": invalid}}
            )


def test_grouped_decision_is_reported_once_and_its_type_is_frozen(buyer):
    from brao.errors import ConfigError

    path, out, _ = buyer
    config = module_fixture(path)
    config["modules"]["choose"] = {"selection": "decision", "question": "Which one?"}
    config["scenarios"]["joined"] = [["a", "choose"]]
    YAML().dump(config, path)
    args = ("run", "scenarios", path, "--scenario", "joined", "--repeats", "1")
    cli(*args, "--approve-usd", "4")
    source = next(out.glob("routes-*/report.json"))
    result = json.loads(cli("report", "closing", source))["summary"]
    assert len(result) == 1
    assert result[0]["assigned_module"] == result[0]["asked_module"] == "choose"
    assert result[0]["asked_selection"] == "decision"
    assert result[0]["starts"] == result[0]["assigned_starts"] == 1
    assert json.loads(cli("report", "overview", source))["assigned_endings"] == {"joined": "choose"}
    assert json.loads(cli("report", "replies", source))["items"][0]["closing_kind"] == "open"
    config["modules"]["choose"] = "Which one?"
    YAML().dump(config, path)
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--dry-run")
