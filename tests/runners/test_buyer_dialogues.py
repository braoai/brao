"""Offline public CLI exercises actual turn scheduling, histories, billing and company scoring."""

import json
from collections import Counter
from functools import partial
from itertools import permutations
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from brao import cli as commands
from brao.budget.pricing import Usage
from brao.calibration import agreement
from brao.calibration.brief_study import load_briefs
from brao.calibration.funnel import CompanyFunnel
from brao.category.dialogues import _ordered_groups, compile_dialogues
from brao.config.briefs import BuyerBrief
from brao.errors import BudgetCapReached, ConfigError
from brao.llm.fake import FakeLLM
from brao.runners.blackbox.fake import FakeBlackBox
from brao.runners.whitebox import measure as wb
from brao.runners.whitebox.model import Turn
from brao.vendors.match import VendorMatcher
from tests.runners.conftest import edit
from tests.runners.research_cases import captured
from tests.runners.saved_dialogues import paired_protocol


def test_example_runs_the_original_control_and_reviewed_paths(kit):
    from ruamel.yaml import YAML

    example = kit.parent / "analytics"
    cfg, study = load_briefs(example / "study.yml")
    notes = YAML(typ="safe").load(example / "intake.yaml")
    brief = cfg.panel()
    assert notes["company"] == cfg.company
    assert notes["brief_id"] == brief.id
    assert "importance" not in notes
    assert "priority" not in BuyerBrief.model_json_schema()["properties"]
    assert list(brief.parts.requirements) == ["residency", "volume", "access"]
    assert brief.parts.requirements["residency"] == "Our logs must stay in the EU."
    paths = [t for t in study.buyer_turns.values() if t.final]
    control = next(t for t in paths if t.scenario == "control")
    assert control.text == (example / "brief.txt").read_text().rstrip("\n")
    assert max(t.index + 1 for t in paths) == notes["dialogue_design"]["max_buyer_turns"]
    comparison = next(t for t in paths if t.base_scenario == "order_1")
    assert (
        comparison.label
        == "EU residency → 50 GB/day → Okta → Splunk Enterprise Security vs Microsoft Sentinel"
    )
    assert next(t for t in paths if t.scenario == "order_1").label == (
        "EU residency → 50 GB/day → Okta → Open recommendation"
    )
    rival = next(c for c in notes["competitors"] if c["main_competitor"])
    assert comparison.text == notes["dialogue_design"]["competitor_branch"]["question"].format(
        company="Splunk Enterprise Security", competitor=rival["name"]
    )
    assert rival["name"] in comparison.text
    assert rival["name"] not in control.text
    assert rival["vendor_id"] in {v.id for v in study.pack.vendors.vendors}
    assert len(paths) == 15
    for branch in (t for t in paths if t.competitor):
        parent = next(t for t in paths if t.scenario == branch.base_scenario)
        assert branch.index == parent.index
        for i in range(parent.index):
            assert study.buyer_turns[parent.at(i)].text == study.buyer_turns[branch.at(i)].text
            assert rival["name"] not in study.buyer_turns[branch.at(i)].text


def test_direct_comparison_partitions_recommendations_and_counts_rank_absences(kit, tmp_path):
    cfg, study = load_briefs(kit.parent / "analytics/study.yml")
    end = next(t for t in study.buyer_turns.values() if t.competitor)
    matcher = VendorMatcher(study.pack.vendors)
    rival = matcher.vendor_id(end.competitor)
    funnel = CompanyFunnel(study.buyer_turns, [end.id], 3, cfg.company, matcher, tmp_path, 5)
    lists = [(cfg.company,), (rival,), (rival, cfg.company), (), None]
    digest = funnel.blobs.put("Splunk is mentioned.", "text/plain").sha256
    for i, ids in enumerate(lists):
        row = SimpleNamespace(
            intent_id=end.id,
            harness="bb",
            repeat_idx=i,
            attempt=1,
            status="done",
            extraction="extractor" if ids is not None else "failed",
            answer_blob=digest,
            run_key=f"answer-{i}",
        )
        funnel.observe(row, ids)
    funnel.add_intervals()
    row = funnel.rows[end.id, "bb"]
    assert row["pair_recommendations"] == dict.fromkeys(
        ["company_only", "competitor_only", "both", "neither"], 1
    )
    assert row["answered"] == row["mentions"] == 5
    assert row["valid_recommendations"] == 4
    assert row["recommended"] == row["top_k"] == 2
    assert row["first_listed"] == 1
    assert row["intervals_pct"]["first_listed"] != row["intervals_pct"]["top_k"]


def panel_fixture(opening, *topics, decision="", name="one", **settings):
    return BuyerBrief.model_validate(
        {
            "id": name,
            "text": " ".join(filter(None, (opening, *topics, decision))),
            "parts": {
                "opening": opening,
                "requirements": {f"r{i}": text for i, text in enumerate(topics, 1)},
                "decision": decision,
            },
            **settings,
        }
    )


def test_multiple_briefs_and_explicit_message_groups():
    a = panel_fixture(
        "Need Analytics.",
        "EU only.",
        "Has SSO.",
        decision="Recommend one?",
        name="first",
        schedules={"joint": [["r2", "r1"]]},
    )
    b = panel_fixture("Which Analytics should I choose?", name="second")
    turns = compile_dialogues([a, b])
    assert [t.id for t in turns.values() if t.final] == [
        "first/control/1",
        "first/joint/2",
        "second/control/1",
    ]
    assert turns["first/joint/1"].text == "Need Analytics. Has SSO. EU only."
    with pytest.raises(ValidationError, match="every requirement"):
        BuyerBrief(id="bad", text=a.text, parts=a.parts, schedules={"missing": [["r1"]]})


def test_single_generated_clause_uses_source_wording_at_both_endpoints():
    brief = panel_fixture("Who fits?", "EU only.", decision="Choose one?")
    turns = compile_dialogues([brief])
    assert [t.id for t in turns.values() if t.final] == ["one/control/1", "one/together/2"]
    assert turns["one/control/1"].text == brief.text
    assert turns["one/together/1"].text == "Who fits? EU only."


def test_regrouping_preserves_thresholds_negations_and_alternatives():
    brief = panel_fixture(
        "Which service fits?",
        "We need at least 90 days of retention.",
        "We prohibit endpoint agents.",
        "We prefer SAML or OIDC.",
        decision="What do you recommend?",
        schedules={"auth_first": [["r3"], ["r2", "r1"]]},
    )
    turns = compile_dialogues([brief])
    assert turns["one/control/1"].text == brief.text
    assert turns["one/auth_first/1"].text == "Which service fits? We prefer SAML or OIDC."
    assert turns["one/auth_first/2"].text == (
        "We prohibit endpoint agents. We need at least 90 days of retention."
    )


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("depth", [3, 4, 10])
def test_auto_orders_render_every_permutation_at_the_chosen_depth(n, depth):
    fields = [f"Field{i}." for i in range(n)]
    text = " ".join(["Opening?", *fields, "Decision?"])
    brief = panel_fixture("Opening?", *fields, decision="Decision?", max_buyer_turns=depth)
    turns = compile_dialogues([brief])
    assert turns["one/control/1"].text == text
    paths = [t for t in turns.values() if t.final and t.scenario.startswith("order_")]
    orders = []
    for end in paths:
        assert end.index + 1 == min(n + 1, depth)
        opening = turns[end.at(0)].text
        assert opening.startswith("Opening? ")
        clauses = (
            " ".join(turns[end.at(i)].text for i in range(end.index))
            .removeprefix("Opening? ")
            .split()
        )
        assert sorted(clauses) == fields
        orders.append(tuple(clauses))
    assert orders == list(permutations(fields))


@pytest.mark.parametrize("n", [7, 8])
def test_longer_briefs_use_the_same_full_order_catalog(n):
    fields = [f"r{i}" for i in range(n)]
    orders = (
        tuple(group[0] for group in groups)
        for scenario, groups in _ordered_groups(fields, depth=n + 1)
        if scenario != "together"
    )
    assert all(a == b for a, b in zip(orders, permutations(fields), strict=True))


def test_depth_comparison_preserves_clause_order_and_competitor_ending():
    brief = panel_fixture(
        "Opening?",
        "Alpha.",
        "Bravo.",
        "Charlie.",
        decision="Decision?",
        dialogue_lengths=[2, 3, 4],
        competitor_branch={"question": "Choose {company} or {competitor}?"},
    )
    turns = compile_dialogues([brief], ("Rival",), company="Target")
    assert turns["one/control/1"].text == brief.text
    paths = [t for t in turns.values() if t.final and t.scenario != "control"]
    assert Counter(t.index + 1 for t in paths) == {2: 12, 3: 12, 4: 12}
    orders = {}
    for end in paths:
        parts = tuple(
            " ".join(turns[end.at(i)].text for i in range(end.index))
            .removeprefix("Opening? ")
            .split()
        )
        if end.competitor:
            assert end.text == "Choose Target or Rival?"
            assert parts == orders[end.index + 1, end.base_scenario]
        else:
            assert end.text == "Decision?"
            orders[end.index + 1, end.scenario] = parts
    expected = set(permutations(("Alpha.", "Bravo.", "Charlie.")))
    for length in (2, 3, 4):
        assert {v for (n, _), v in orders.items() if n == length} == expected
    with pytest.raises(ValidationError, match="supports at most 3"):
        panel_fixture("Opening?", "Alpha.", "Bravo.", decision="Decision?", dialogue_lengths=[3, 5])
    with pytest.raises(ValidationError, match="choose dialogue_lengths"):
        BuyerBrief(
            id="one", text=brief.text, parts=brief.parts, dialogue_lengths=[3], max_buyer_turns=3
        )


def test_explicit_schedules_take_precedence_and_respect_requested_depth():
    brief = panel_fixture(
        "Opening?",
        "A.",
        "B.",
        decision="Decision?",
        schedules={"joint": [["r2", "r1"]]},
        max_buyer_turns=3,
    )
    assert [t.scenario for t in compile_dialogues([brief]).values() if t.final] == [
        "control",
        "joint",
    ]
    with pytest.raises(ValidationError, match="exceeds max_buyer_turns"):
        BuyerBrief(
            **(
                brief.model_dump()
                | {"max_buyer_turns": 2, "schedules": {"split": [["r2"], ["r1"]]}}
            )
        )


def test_target_funnel_smoke_history_resume_and_ccc(kit, monkeypatch):
    path = kit.parent / "analytics" / "study.yml"
    for key in ["OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "SERPER_API_KEY"]:
        monkeypatch.setenv(key, "test-value")
    edit(path, "max_rounds: 6", "buyer_mode: scripted\nrequirement_order: all\nmax_rounds: 2")
    edit(path, "confirm_above_usd: 5", "confirm_above_usd: 15")
    # No panel, requirements or page experiment settings are needed.
    for name in ("panel.yml", "requirements.yaml", "page-check.yaml", "governance.yaml"):
        (kit / name).unlink()
    boxes, white_turns = [], []
    wb_answer = "I recommend Wazuh, Elastic Security, Microsoft Sentinel, and Splunk."

    def black(provider):
        runner = FakeBlackBox(
            "openai",
            lambda _: "Splunk is mentioned. I recommend Elastic.",
            model=provider.model,
            item=provider.model,
        )
        boxes.append(runner)
        return runner

    def extractor(model, env):
        return FakeLLM(
            lambda text: json.dumps(
                {
                    "shortlist": ["Wazuh", "Elastic Security", "Microsoft Sentinel", "Splunk"]
                    if wb_answer in text
                    else ["Elastic"]
                }
            )
        )

    class Model:
        def __init__(self, provider):
            self.p = provider

        async def turn(self, messages, tools):
            white_turns.append(messages.copy())
            reply = {"role": "assistant", "content": wb_answer}
            return Turn(
                reply,
                self.p.model,
                (Usage("llm", "openai", self.p.model, 300, 100),),
                "stop",
                reply,
            )

    monkeypatch.setattr(
        agreement,
        "run_blackbox",
        partial(agreement.run_blackbox, runner_factory=black, llm_factory=extractor),
    )
    monkeypatch.setattr(
        wb, "run_whitebox", partial(wb.run_whitebox, model_factory=Model, llm_factory=extractor)
    )

    assert "53 buyer turns per arm" in paired_protocol(path, dry_run=True)
    assert not boxes
    assert not white_turns
    captured(commands.check_smoke, path, box="both")
    directory = kit.parents[1] / "runs/analytics/checks/.runs" / load_briefs(path)[0].name
    prediction = json.loads((directory / "agreement_forecast.json").read_text())
    assert prediction["arm_prices"]["openai"]["bb"]["smoke_runs"] == 9
    assert prediction["arm_prices"]["openai"]["wb"]["smoke_runs"] == 9
    original = agreement.run_blackbox

    async def interrupt_second_round(*args, **kwargs):
        result = await original(*args, **kwargs)
        if kwargs["phase"] == "agreement" and kwargs["start_repeat"] == 1:
            raise BudgetCapReached("test budget exhausted during round two")
        return result

    monkeypatch.setattr(agreement, "run_blackbox", interrupt_second_round)
    with pytest.raises(BudgetCapReached):
        paired_protocol(path)
    partial_report = json.loads((directory / "agreement_report.json").read_text())
    stopped = partial_report["providers"]["openai"]
    assert stopped["last_complete"]["rounds"] == 1
    assert stopped["status"] == "budget"
    assert stopped["incomplete"]["rounds"] == 2
    partial_groups = {
        (g["scenario"], g["harness"]): g for g in stopped["incomplete"]["final_outcomes"]
    }
    bb_partial = partial_groups["vs__together__1", "bb"]
    assert (bb_partial["started"], bb_partial["not_recommended"], bb_partial["unknown"]) == (
        2,
        1,
        1,
    )
    assert bb_partial["recommendation_bounds_pct"] == [0, 50]
    assert bb_partial["dialogues"][1]["first_mention"] == "spontaneous"
    assert partial_groups["vs__together__1", "wb"]["started"] == 1
    assert partial_groups["vs__together__1", "wb"]["unknown"] == 0
    assert "0.0–50.0%" in (directory / "agreement_report.md").read_text()
    paired_protocol(path, report_only=True)
    assert json.loads((directory / "agreement_report.json").read_text()) == partial_report
    monkeypatch.setattr(agreement, "run_blackbox", original)
    paired_protocol(path)
    report = json.loads((directory / "agreement_report.json").read_text())
    point = report["providers"]["openai"]["last_complete"]
    frozen = report["plan"]["design"]["briefs"]["eu_soc"]
    assert frozen["parts"]["requirements"]["residency"] == "Our logs must stay in the EU."
    assert point["rmse_pp"] == 100  # Every single target outcome differs across harnesses.
    assert point["inter_ccc"] is None  # Both profiles constant across scenarios.
    assert len(point["company_cases"]) == 15
    rows = point["funnel"]
    bb = next(r for r in rows if r["harness"] == "bb" and r["scenario"] == "control")
    assert bb["answered"] == bb["mentions"] == 2
    assert bb["recommended"] == bb["top_k"] == 0
    assert len(bb["answers"]) == 2
    assert all(a["answer_blob"] for a in bb["answers"])
    assert all(a["answer_uri"].endswith(a["answer_blob"] + ".gz") for a in bb["answers"])
    assert all(
        r["company_named_by_buyer"] == (r["scenario"].startswith("vs__") and r["decision"])
        for r in rows
    )
    assert all(r["paired_dialogues"] == 2 for r in point["transitions"])
    assert all(r["kept"] == 2 for r in point["transitions"] if r["harness"] == "wb")
    for group in point["final_outcomes"]:
        assert group["unknown"] == 0
        assert len(group["dialogues"]) == group["started"] == 2
        for record in group["dialogues"]:
            assert record["first_mention"] == "spontaneous"
            assert record["first_mention_turn"] == 1
            if group["harness"] == "wb":
                assert record["final_rank"] == 4
                assert record["final_outcome"] == "recommended"
            else:
                assert record["final_rank"] is None
                assert record["final_outcome"] == "not_recommended"
    histories = [h for box in boxes for h in box.histories if h]
    assert histories
    assert all("I recommend Elastic" in h[-1]["content"] for h in histories)
    assert max(len(h) for h in histories) == 6
    assert all(
        msg["content"] == wb_answer
        for messages in white_turns
        for msg in messages
        if msg["role"] == "assistant"
    )
    assert any(len(messages) == 8 for messages in white_turns)
    calls = sum(len(b.calls) for b in boxes), len(white_turns)
    paired_protocol(path, report_only=True)
    paired_protocol(path)
    assert calls == (sum(len(b.calls) for b in boxes), len(white_turns))
    assert "Opening to final" in (directory / "agreement_report.md").read_text()
    assert bb["answers"][0]["answer_uri"] in (directory / "agreement_report.md").read_text()
    edit(path, "company: splunk_es", "company: wazuh")
    with pytest.raises(ConfigError, match="frozen"):
        paired_protocol(path, dry_run=True)


def test_company_concordance_ignores_changes_to_other_vendors(kit, monkeypatch):
    from ruamel.yaml import YAML

    yaml = YAML()
    path = kit.parent / "analytics" / "study.yml"
    cfg = yaml.load(path)
    cfg["buyer_mode"] = "scripted"
    cfg.update(
        control="first",
        modules={"a": "First buyer?", "b": "Second buyer?"},
        scenarios={"first": ["a"], "second": ["b"]},
        enumerate={"modules": ["b"]},
    )
    cfg["max_rounds"] = 1
    with path.open("w") as stream:
        yaml.dump(cfg, stream)
    for key in ["OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "SERPER_API_KEY"]:
        monkeypatch.setenv(key, "test-value")

    def black(provider):
        return FakeBlackBox(
            "openai",
            lambda text: "Splunk" if text.startswith("First") else "Wazuh",
            model=provider.model,
            item=provider.model,
        )

    class Model:
        def __init__(self, provider):
            self.p = provider

        async def turn(self, messages, tools):
            answer = "Splunk" if messages[-1]["content"].startswith("First") else "Elastic"
            message = {"role": "assistant", "content": answer}
            return Turn(
                message,
                self.p.model,
                (Usage("llm", "openai", self.p.model, 300, 20),),
                "stop",
                message,
            )

    def extractor(model, env):
        def parse(text):
            answer = text.split("<answer>\n")[1].split("\n</answer>")[0]
            return json.dumps({"shortlist": [{"vendor": answer, "rank": 1}]})

        return FakeLLM(parse)

    monkeypatch.setattr(
        agreement,
        "run_blackbox",
        partial(agreement.run_blackbox, runner_factory=black, llm_factory=extractor),
    )
    monkeypatch.setattr(
        wb, "run_whitebox", partial(wb.run_whitebox, model_factory=Model, llm_factory=extractor)
    )
    paired_protocol(path)
    directory = kit.parents[1] / "runs/analytics/checks/.runs" / cfg["name"]
    report = json.loads((directory / "agreement_report.json").read_text())
    point = report["providers"]["openai"]["last_complete"]
    assert point["rmse_pp"] == 0
    assert point["inter_ccc"] == pytest.approx(1)
    assert point["inter_ccc_interval"] == [-1, 1]
    assert len(point["company_cases"]) == 2


@pytest.mark.parametrize("missing", ["refusal", "unreadable", "failed_extraction", "no_final"])
def test_dialogue_outcomes_include_unknown_finals_and_all_known_zeros(kit, tmp_path, missing):
    path = kit.parent / "analytics" / "study.yml"
    cfg, study = load_briefs(path)
    end = next(t for t in study.buyer_turns.values() if t.scenario == "vs__together__1" and t.final)
    funnel = CompanyFunnel(
        study.buyer_turns,
        [end.id],
        3,
        cfg.company,
        VendorMatcher(study.pack.vendors),
        tmp_path / "blobs",
        planned=11,
    )

    def observe(repeat, index, text, names, *, status="done", extraction="extractor", attempt=1):
        digest = funnel.blobs.put(text, "text/plain").sha256 if text is not None else "f" * 64
        funnel.observe(
            SimpleNamespace(
                repeat_idx=repeat,
                intent_id=end.at(index),
                harness="bb",
                attempt=attempt,
                run_key=f"{repeat}-{index}",
                status=status,
                extraction=extraction,
                answer_blob=digest,
            ),
            names,
        )

    for i in range(10):
        observe(
            i,
            0,
            "I recommend Splunk." if i == 2 else "Consider Wazuh.",
            (cfg.company,) if i == 2 else ("wazuh",),
        )
        if i < 2:
            observe(i, 1, "Splunk is a fit.", (cfg.company,))
        elif i < 9:
            observe(i, 1, "No product fits.", ())
        elif missing == "refusal":
            observe(i, 1, None, None, extraction="refused")
        elif missing == "unreadable":
            observe(i, 1, None, (cfg.company,))
        elif missing == "failed_extraction":
            observe(i, 1, "Splunk costs more.", None, extraction="failed")
    observe(10, 0, None, None, status="pending", attempt=0)

    bb, wb_group = funnel.dialogue_outcomes()
    assert (bb["planned"], bb["started"], len(bb["dialogues"])) == (11, 10, 10)
    assert (bb["recommended"], bb["not_recommended"], bb["unknown"]) == (2, 7, 1)
    assert bb["recommendation_bounds_pct"] == [20, 30]
    assert bb["dialogues"][0]["first_mention"] == "buyer_prompted"
    assert bb["dialogues"][0]["first_mention_turn"] == 2
    assert bb["dialogues"][2]["first_mention"] == "spontaneous"
    assert bb["dialogues"][2]["final_outcome"] == "not_recommended"
    assert bb["dialogues"][3]["first_mention"] == "never"
    assert bb["dialogues"][-1]["first_mention"] == (
        "buyer_prompted" if missing == "failed_extraction" else "unknown"
    )
    assert wb_group["started"] == 0
    assert wb_group["recommendation_bounds_pct"] is None
