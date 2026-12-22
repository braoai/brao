"""Run discovery, change competitor selection, and use fresh, budgeted paired samples."""

import json
from functools import partial

import pytest
from ruamel.yaml import YAML

from brao import cli as commands
from brao.answer.discovery import parse_discovery
from brao.budget.pricing import Usage
from brao.calibration import agreement, brief_control
from brao.calibration.brief_study import load_briefs
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError
from brao.llm.fake import FakeLLM
from brao.runners.blackbox.fake import FakeBlackBox
from brao.runners.whitebox import measure as wb
from brao.runners.whitebox.model import Turn
from tests.runners.module_studies import role_config
from tests.runners.research_cases import captured
from tests.runners.saved_dialogues import paired_protocol
from tests.runners.test_company import cli


def test_discovery_uses_names_in_the_reply():
    assert parse_discovery('{"vendors":[]}', "None.") == []
    assert parse_discovery('{"vendors":[{"name":"Zen","outcome":"mentioned"}]}', "Zenith.") is None
    assert parse_discovery('{"vendors":[{"name":"Zen","outcome":"yes"}]}', "Zen.") is None


def test_full_brief_control_does_not_build_the_order_catalog(kit, monkeypatch):
    path = kit.parent / "analytics" / "study.yml"
    yaml = YAML()
    cfg = yaml.load(path)
    cfg.update(
        control="one",
        modules={k: k.upper() + "." for k in "abcdefgh"},
        scenarios={"one": [list("abcdefgh")]},
        enumerate=None,
    )
    yaml.dump(cfg, path)
    monkeypatch.setattr(
        "brao.category.dialogues.permutations",
        lambda *_args, **_kwargs: pytest.fail("control requested permutations"),
    )
    assert "3 runs to do of 3" in cli("check", "control", path, "--dry-run")


def test_control_to_three_comparisons_shared_budget_and_fresh_samples(kit, monkeypatch):
    yaml = YAML()
    path = kit.parent / "analytics" / "study.yml"
    cfg = yaml.load(path)
    brief = "Which Analytics should we consider?"
    cfg.update(
        control="one",
        modules={
            "ask": brief,
            "decision": {"question": "Which do you prefer?", "selection": "decision"},
        },
        scenarios={"one": ["ask"], "topics": [["ask", "decision"]]},
        enumerate={
            "modules": ["ask"],
            "shared": [{"module": "decision", "at": "end"}],
            "competitor_branch": {"question": "{company} or {competitor}?"},
        },
    )
    cfg["buyer_mode"] = "scripted"
    cfg["max_rounds"] = 1

    def update():
        with path.open("w") as stream:
            yaml.dump(cfg, stream)

    update()
    db = kit.parents[1] / "runs/briefs.db"
    assert "3 runs to do of 3" in cli("check", "control", path, "--dry-run")
    assert not db.exists()
    for key in ["OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "SERPER_API_KEY"]:
        monkeypatch.setenv(key, "test-value")
    answer = "I recommend Wazuh, then Splunk. Azure Sentinel is too expensive. Consider NewCo Analytics as well."
    boxes = []

    def black(provider):
        box = FakeBlackBox("openai", lambda _: answer, model=provider.model, item=provider.model)
        boxes.append(box)
        return box

    def extract(model, env):
        return FakeLLM(
            lambda prompt: json.dumps(
                {
                    "vendors": [
                        {"name": "Wazuh", "outcome": "recommended"},
                        {"name": "Splunk", "outcome": "recommended"},
                        {"name": "Azure Sentinel", "outcome": "ruled_out"},
                        {"name": "NewCo Analytics", "outcome": "mentioned"},
                    ]
                }
                if '"vendors"' in prompt
                else {"shortlist": ["Wazuh", "Splunk"]}
            )
        )

    runner = partial(brief_control.run_blackbox, runner_factory=black, llm_factory=extract)
    monkeypatch.setattr(brief_control, "run_blackbox", runner)
    monkeypatch.setattr(agreement, "run_blackbox", runner)

    class Model:
        def __init__(self, p):
            self.p = p

        async def turn(self, messages, tools):
            reply = {"role": "assistant", "content": answer}
            return Turn(
                reply, self.p.model, (Usage("llm", "openai", self.p.model, 300, 50),), "stop", reply
            )

    monkeypatch.setattr(
        wb, "run_whitebox", partial(wb.run_whitebox, model_factory=Model, llm_factory=extract)
    )
    cli("check", "control", path)
    directory = kit.parents[1] / "runs/analytics/checks/.runs" / cfg["name"]
    result = json.loads((directory / "control_report.json").read_text())
    (group,) = result["groups"]
    assert (group["mentioned"], group["recommended"], group["unknown"]) == (3, 3, 0)
    assert all(r["rank"] == 2 and r["answer_uri"] for r in group["answers"])
    assert set(result["web_evidence"]) == {r["run_key"] for r in group["answers"]}
    assert (directory / "control/funnel.html").is_file()
    assert group["web_counts"]["source"]["unknown"] == 3
    assert [prompt for prompt, _ in boxes[0].calls] == [brief] * 3
    assert boxes[0].histories == [[], [], []]
    rivals = result["competitors"]
    assert "splunk_es" not in rivals
    assert rivals["microsoft_sentinel"]["sources"] == ["seller", "model"]
    assert all(o["outcome"] == "ruled_out" for o in rivals["microsoft_sentinel"]["observations"])
    assert rivals["other:newco analytics"]["sources"] == ["model"]
    assert result["study_spent_usd"] > 0
    assert group["measured_usd"] == pytest.approx(result["study_spent_usd"])
    for name in ("NewCo Analytics", "Wazuh"):
        cfg["competitors"].append({"name": name, "main_competitor": True})
    update()
    assert "0 runs to do" in cli("check", "control", path)
    assert "main competitor" in cli("check", "control", path, "--report-only")
    selected = json.loads((directory / "control_report.json").read_text())["competitors"]
    assert selected["other:newco analytics"]["sources"] == ["model"]
    assert selected["other:newco analytics"]["main_competitor"]
    assert len(boxes) == 1
    native_keys = {r["run_key"] for r in group["answers"]}
    captured(commands.check_smoke, path, box="both")
    forecast = json.loads((directory / "agreement_forecast.json").read_text())
    assert (
        0 < forecast["remaining_usd"] < result["study_remaining_usd"] < cfg["budget"]["usd_total"]
    )
    assert "5 final scenarios" in paired_protocol(path, dry_run=True)
    paired_protocol(path)
    cli("check", "control", path, "--report-only")
    refreshed = json.loads((directory / "control_report.json").read_text())
    assert refreshed["groups"][0]["measured_usd"] == group["measured_usd"]
    assert refreshed["study_spent_usd"] > group["measured_usd"]
    report = json.loads((directory / "agreement_report.json").read_text())
    paths = report["plan"]["design"]["dialogues"]
    assert set(paths) == {
        "one/control/1",
        "one/together/2",
        *(f"one/vs__together__{i}/2" for i in range(1, 4)),
    }
    for i, rival in enumerate(cfg["competitors"], 1):
        assert [t["text"] for t in paths[f"one/vs__together__{i}/2"]] == [
            brief,
            f"Splunk Enterprise Security or {rival['name']}?",
        ]
    rows = report["providers"]["openai"]["last_complete"]["funnel"]
    assert all(a["run_key"] not in native_keys for row in rows for a in row["answers"])
    combined = next(
        r for r in report["web_summary"] if r["scope"] == "Full brief including discovery"
    )
    assert set(combined["run_keys"]) >= native_keys
    assert combined["replies"] == combined["stage_replies"] + 3
    stages = {
        r["scope"]: r["replies"]
        for r in report["web_summary"]
        if r["arm"] == "bb" and "brief" in r["scope"].lower()
    }
    assert stages == {
        "Preliminary full-brief control": 3,
        "Full brief": 1,
        "Full brief including discovery": 4,
    }
    assert not any(
        r["arm"] == "wb" and r["scope"] == "Preliminary full-brief control"
        for r in report["web_summary"]
    )
    original_spend = report["spent_usd"]
    assert "Search and company sources" in paired_protocol(path, report_only=True)
    reopened = json.loads((directory / "agreement_report.json").read_text())
    assert reopened["web_evidence"]
    assert reopened["spent_usd"] == original_spend
    assert reopened["providers"] == report["providers"]
    cfg["modules"]["ask"] += " EU only."
    update()
    with pytest.raises(ConfigError, match="frozen control"):
        cli("check", "smoke", path, "--dry-run")
    with pytest.raises(ConfigError, match="frozen"):
        cli("check", "control", path, "--report-only")
    with pytest.raises(ConfigError, match="frozen"):
        paired_protocol(path, dry_run=True)


def test_only_main_competitors_are_capped_and_aliases_are_distinct(kit):
    yaml = YAML()
    path = kit.parent / "analytics" / "study.yml"
    cfg = yaml.load(path)
    cfg["competitors"] = [{"name": n} for n in ("Wazuh", "Elastic", "Sentinel", "NewCo")]
    for count in range(5):
        for i, c in enumerate(cfg["competitors"]):
            c["main_competitor"] = i < count
        with path.open("w") as stream:
            yaml.dump(cfg, stream)
        if count == 4:
            with pytest.raises(ConfigError, match="at most three"):
                load_briefs(path)
        else:
            _, study = load_briefs(path)
            pairs = [t for t in study.buyer_turns.values() if t.competitor]
            assert {t.competitor for t in pairs} == {c["name"] for c in cfg["competitors"][:count]}
            assert len(pairs) == 7 * count
    cfg["competitors"] = [{"name": "Sentinel"}, {"name": "Azure Sentinel"}]
    with path.open("w") as stream:
        yaml.dump(cfg, stream)
    with pytest.raises(ConfigError, match="distinct competitor"):
        load_briefs(path)


def test_control_partial_budget_multiple_providers_and_unknown_extractions(kit, monkeypatch):
    yaml = YAML()
    path = kit.parent / "analytics" / "study.yml"
    cfg = yaml.load(path)
    cfg.update(
        control="one",
        modules={"first": "First buyer?", "second": "Second buyer?"},
        scenarios={"one": ["first"], "two": ["second"]},
        enumerate=None,
    )
    cfg["models"].append(role_config("anthropic"))
    cfg["control_repeats"] = 1
    with path.open("w") as stream:
        yaml.dump(cfg, stream)
    for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "test-value")

    def black(p):
        return FakeBlackBox(
            p.name,
            lambda q: (
                "Consider Wazuh then Splunk. Skip Elastic."
                if q == "First buyer?"
                else "No recommendation."
            ),
            model=p.model,
            item=p.model,
        )

    def extract(model, env):
        return FakeLLM(lambda prompt: "invalid" if "Splunk." in prompt else '{"vendors":[]}')

    monkeypatch.setattr(
        brief_control,
        "run_blackbox",
        partial(brief_control.run_blackbox, runner_factory=black, llm_factory=extract),
    )
    report = kit.parents[1] / "runs/analytics/checks/.runs" / cfg["name"] / "control_report.json"
    with pytest.raises(BudgetCapReached):
        cli("check", "control", path, "--approve-usd", "0")
    partial_report = json.loads(report.read_text())
    assert all(g["started"] == g["unknown"] == 0 for g in partial_report["groups"])
    cli("check", "control", path)
    final = json.loads(report.read_text())
    assert len(final["groups"]) == 2
    assert {g["brief"] for g in final["groups"]} == {"one"}
    assert sum(g["measured_usd"] for g in final["groups"]) == pytest.approx(
        final["study_spent_usd"]
    )
    for g in final["groups"]:
        assert g["started"] == g["planned"] == 1
        assert (g["mentioned"], g["unknown"], g["not_recommended"]) == (
            (1, 1, 0) if g["brief"] == "one" else (0, 0, 1)
        )
    assert final["study_spent_usd"] > partial_report["study_spent_usd"] == 0

    def no_buyer(*args, **kwargs):
        pytest.fail("retrying extraction must not call a buyer")

    prompts = []

    def repaired(prompt):
        prompts.append(prompt)
        assert '"vendors"' in prompt
        assert "Consider Wazuh then Splunk. Skip Elastic." in prompt
        return json.dumps(
            {
                "vendors": [
                    {"name": "Wazuh", "outcome": "recommended"},
                    {"name": "Splunk", "outcome": "recommended"},
                    {"name": "Elastic", "outcome": "ruled_out"},
                ]
            }
        )

    monkeypatch.setattr(brief_control, "run_blackbox", no_buyer)
    monkeypatch.setattr(
        brief_control,
        "reextract",
        partial(
            brief_control.reextract,
            llm_factory=lambda m, e: FakeLLM(repaired),
        ),
    )
    preview = cli("check", "control", path, "--retry-extraction", "--dry-run")
    assert "2/2 saved control answers" in preview
    assert "no buyer requests" in preview
    assert json.loads(report.read_text()) == final
    with pytest.raises(CheckpointRequired):
        cli("check", "control", path, "--retry-extraction", "--approve-usd", "0")
    assert not prompts
    cli("check", "control", path, "--retry-extraction", "--approve-usd", "1")
    assert len(prompts) == 2
    cli("check", "control", path, "--report-only")
    fixed = json.loads(report.read_text())
    assert fixed["study_spent_usd"] > final["study_spent_usd"]
    originals = {(g["provider"], g["brief"]): g for g in final["groups"]}
    for g in fixed["groups"]:
        original = originals[g["provider"], g["brief"]]
        before, after = original["answers"][0], g["answers"][0]
        assert g["measured_usd"] == original["measured_usd"]
        assert (g["started"], g["answered"], g["unknown"]) == (1, 1, 0)
        assert after["run_key"] == before["run_key"]
        assert after["answer_uri"] == before["answer_uri"]
        if g["brief"] == "one":
            assert (g["recommended"], after["rank"], after["status"]) == (1, 2, "valid")
            assert after["extraction_id"]
        else:
            assert after == before
    elastic = next(
        r
        for r in fixed["competitors"].values()
        if any(o["name"] == "Elastic" for o in r["observations"])
    )
    assert [o["outcome"] for o in elastic["observations"]] == ["ruled_out", "ruled_out"]
    assert "0/2 saved control answers" in cli("check", "control", path, "--retry-extraction")
    assert len(prompts) == 2
    assert json.loads(report.read_text()) == fixed
