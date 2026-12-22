"""Run the public comparison end to end with scripted providers and priced local doubles."""

import json
from functools import partial

import pytest
from ruamel.yaml import YAML

from brao import cli as commands
from brao.budget.pricing import Usage
from brao.calibration import buyer_tree
from brao.category import buyer_selector
from brao.errors import BudgetCapReached, ConfigError
from brao.llm.fake import FakeLLM
from brao.runners.blackbox import measure as bb
from brao.runners.blackbox.fake import FakeBlackBox
from brao.runners.whitebox import measure as wb
from brao.runners.whitebox.model import Turn
from tests.runners.module_studies import install_verifier, set_topics
from tests.runners.research_cases import captured
from tests.runners.saved_dialogues import paired_protocol
from tests.runners.test_company import cli


@pytest.fixture
def buyer(kit, monkeypatch):
    def facts(prompt):
        checks = json.loads(prompt.split("\n")[-1])["checks"]
        return json.dumps({"checks": {key: {"claims": []} for key in checks}})

    install_verifier(monkeypatch, FakeLLM(facts))
    path = kit.parent / "analytics/study.yml"
    yaml = YAML()
    data = yaml.load(path)
    data["name"] = "buyer-modes-test"
    data.pop("selector_max_tokens", None)
    data["max_rounds"] = 2
    data["budget"]["usd_total"] = 30
    set_topics(
        data,
        "Which analytics tool?",
        {"r1": "EU only.", "r2": "Need Okta."},
        "Recommend one?",
        schedules={"region": [["r1"], ["r2"]], "identity": [["r2"], ["r1"]]},
    )
    with path.open("w") as f:
        yaml.dump(data, f)
    for key in ["OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "SERPER_API_KEY"]:
        monkeypatch.setenv(key, "test")
    calls = {"bb": [], "wb": [], "selector": []}

    def extractor(model, env):
        return FakeLLM(lambda _: '{"shortlist":["Splunk"]}')

    def black(provider):
        def answer(text):
            calls["bb"].append(text)
            return f"Splunk. Reply {len(calls['bb'])}."

        return FakeBlackBox("openai", answer, model=provider.model, item=provider.model)

    class White:
        def __init__(self, provider):
            self.provider = provider

        async def turn(self, messages, tools):
            calls["wb"].append(messages.copy())
            answer = {
                "role": "assistant",
                "content": f"Splunk. Reference reply {len(calls['wb'])}.",
            }
            return Turn(
                answer,
                self.provider.model,
                (Usage("llm", "openai", self.provider.model, 100, 10),),
                "stop",
                answer,
            )

    def select(prompt):
        payload = json.loads(prompt.split("\n", 1)[1])
        calls["selector"].append(payload)
        return json.dumps(
            {
                "decisions": [
                    {
                        "id": k,
                        "reason": "Scripted buyer",
                        "suitable": len(payload["history"]) > 2
                        or "EU" in payload["history"][0]["content"],
                    }
                    for k, text in payload["candidates"].items()
                ]
            }
        )

    async def script(history, choices, callback):
        return await callback()

    monkeypatch.setattr(
        bb, "run_blackbox", partial(bb.run_blackbox, runner_factory=black, llm_factory=extractor)
    )
    monkeypatch.setattr(
        wb, "run_whitebox", partial(wb.run_whitebox, model_factory=White, llm_factory=extractor)
    )
    from contextlib import nullcontext

    monkeypatch.setattr(buyer_selector, "local_session", lambda enabled: nullcontext())
    monkeypatch.setattr(buyer_selector, "runtime", lambda: None)
    monkeypatch.setattr(buyer_selector, "evaluate", script)
    monkeypatch.setattr(buyer_tree, "make_llm", lambda *args, **kwargs: FakeLLM(select))
    return path, kit.parents[1] / "runs/analytics/checks/.runs/buyer-modes-test", calls


@pytest.mark.parametrize("harness", ["bb", "wb"])
def test_two_fresh_modes_on_one_box_resume_and_report(buyer, harness):
    path, out, calls = buyer
    collect = partial(
        captured, commands.check_compare_modes, path, provider="openai", harness=harness
    )
    assert "selector calls" in collect(dry_run=True)
    assert not out.exists()
    with pytest.raises(BudgetCapReached):
        collect(approve_usd=0)
    collect()
    report_file = out / f"compare-modes-openai-{harness}_report.json"
    report = json.loads(report_file.read_text())
    point = report["providers"]["openai"]["last_complete"]
    assert point["rounds"] == 2
    assert point["rmse_pp"] == 0
    assert point["inter_ccc"] is None
    assert point["rmse_interval_pp"] == [0, 100]
    assert point["unknown_or_unstarted"] == 0
    assert len(calls["selector"]) == 4
    assert all("Recommend one?" not in r["candidates"].values() for r in calls["selector"])
    assert calls["wb" if harness == "bb" else "bb"] == []
    assert report["spent_usd"] > 0
    shortened = next(
        g
        for g in point["final_outcomes"]
        if g["harness"] == "adaptive" and g["scenario"] == "identity"
    )
    assert shortened["recommended"] == 2
    assert shortened["pruned"] == shortened["unknown"] == 0
    assert all(r["skipped_turns"] == [2] for r in shortened["dialogues"])
    roots = {
        r["harness"]: {a["run_key"] for a in r["answers"]}
        for r in point["funnel"]
        if r["turn"] == 1 and r["scenario"] == "region"
    }
    assert len(roots["scripted"]) == len(roots["adaptive"]) == 2
    assert roots["scripted"].isdisjoint(roots["adaptive"])
    before = {k: len(v) for k, v in calls.items()}
    assert "Branch coverage" in collect(report_only=True)
    collect()
    assert before == {k: len(v) for k, v in calls.items()}
    assert json.loads(report_file.read_text())["invocation_usd"] == 0


def test_adaptive_default_collects_both_boxes_and_freezes_choice(buyer):
    path, out, calls = buyer
    assert "adaptive" in captured(commands.check_smoke, path, box="both", dry_run=True)
    captured(commands.check_smoke, path, box="both")
    assert all(calls.values())
    report = json.loads((out / "smoke_report.json").read_text())
    assert report["plan"]["design"]["modes"] == {"bb": "adaptive", "wb": "adaptive"}
    # Both arms mention Splunk in their replies. The buyer never does.
    for arm in ("bb", "wb"):
        assert {r["scope"] for r in report["web_summary"] if r["arm"] == arm} == {
            "Full brief",
            "Dialogue replies without buyer naming",
        }
    assert (out / "agreement_forecast.json").exists()
    with pytest.raises(ConfigError, match="frozen"):
        paired_protocol(path, buyer_mode="scripted", dry_run=True)


def test_scripted_paired_smoke_resumes_the_mode_selected_on_the_cli(buyer, monkeypatch):
    from brao.calibration import agreement

    path, out, calls = buyer
    assert "buyer_mode" not in YAML().load(path)
    monkeypatch.setattr(agreement, "run_blackbox", bb.run_blackbox)
    collect = partial(captured, commands.check_smoke, path, box="both")
    collect(buyer_mode="scripted")
    report = out / "smoke_report.json"
    original = json.loads(report.read_text())["plan"]
    assert original["design"]["buyer_mode"] == "scripted"
    assert (out / "agreement_forecast.json").is_file()
    before = {name: len(replies) for name, replies in calls.items()}
    collect(report_only=True)
    collect()
    assert json.loads(report.read_text())["plan"] == original
    assert before == {name: len(replies) for name, replies in calls.items()}
    with pytest.raises(ConfigError, match="frozen"):
        collect(buyer_mode="adaptive", dry_run=True)


def test_buyer_can_name_company_without_competitor_branch(buyer):
    path, out, _ = buyer
    yaml = YAML()
    config = yaml.load(path)
    config["modules"]["decision"]["question"] = "Would Splunk be a good fit?"
    with path.open("w") as f:
        yaml.dump(config, f)
    captured(commands.check_smoke, path, box="both")
    report = json.loads((out / "smoke_report.json").read_text())
    for arm in ("bb", "wb"):
        scopes = {r["scope"]: r["replies"] for r in report["web_summary"] if r["arm"] == arm}
        assert scopes == {
            "Full brief": 1,
            "Before buyer named company": 2,
            "After buyer named company": 1,
        }


@pytest.mark.parametrize(
    ("mode", "repair"), [("adaptive", False), ("scripted", False), ("adaptive", True)]
)
def test_mentioned_final_uses_each_arms_own_purchase_options(buyer, monkeypatch, mode, repair):
    from brao.calibration import branch_collection

    path, out, calls = buyer
    yaml = YAML()
    config = yaml.load(path)
    config["buyer_mode"] = mode
    config["requirement_order"] = "all"
    config["competitors"] = [
        {"name": "NewCo", "main_competitor": True, "aliases": ["NewCo AI"]},
        {"name": "OtherCo", "main_competitor": True},
    ]
    brief = config["enumerate"]
    brief["schedules"] = {"region": [["r1"], ["r2"]]}
    brief["competitor_branch"] = {"selection": "mentioned", "question": "Demo from {options}?"}
    with path.open("w") as f:
        yaml.dump(config, f)
    seen = {"bb": [], "wb": []}
    fail_once = repair

    def extract(model, env):
        def classify(prompt):
            nonlocal fail_once
            if '"vendors"' in prompt:
                vendors = []
                if "Products under discussion" in prompt:
                    if fail_once:
                        fail_once = False
                        return "invalid extraction"
                    vendors = [
                        {"name": "Splunk", "outcome": "mentioned"},
                        {"name": "NewCo AI", "outcome": "mentioned"},
                        {"name": "FreshCo", "outcome": "recommended"},
                        {"name": "GoneCo", "outcome": "ruled_out"},
                    ]
                return json.dumps({"vendors": vendors})
            return json.dumps({"shortlist": ["Splunk"]})

        return FakeLLM(classify)

    def black(p):
        def answer(text):
            seen["bb"].append(text)
            if (
                text.startswith("Demo")
                or text == "Which analytics tool? EU only. Need Okta. Recommend one?"
            ):
                return "Try Splunk."
            return "Products under discussion: Splunk, NewCo AI and FreshCo. GoneCo is unsuitable."

        return FakeBlackBox(p.name, answer, model=p.model, item=p.model)

    class White:
        def __init__(self, p):
            self.p = p

        async def turn(self, messages, tools):
            text = messages[-1]["content"]
            seen["wb"].append(text)
            reply = {
                "role": "assistant",
                "content": "Try Splunk." if "Recommend one?" in text else "Which ERP do you use?",
            }
            return Turn(
                reply,
                self.p.model,
                (Usage("llm", self.p.name, self.p.model, 100, 10),),
                "stop",
                reply,
            )

    monkeypatch.setattr(
        bb, "run_blackbox", partial(bb.run_blackbox, runner_factory=black, llm_factory=extract)
    )
    monkeypatch.setattr(
        wb, "run_whitebox", partial(wb.run_whitebox, model_factory=White, llm_factory=extract)
    )
    monkeypatch.setattr(branch_collection, "make_llm", extract)
    collect = partial(captured, commands.check_smoke, path, box="both")
    assert "up to 2 alternatives" in collect(dry_run=True)
    collect()
    if repair:
        state = json.loads((out / "smoke_report.json").read_text())["providers"]["openai"]
        unknown = [
            v
            for v in state["incomplete"]["branch_coverage"]
            if v["status"] == "candidate_evidence_unknown"
        ]
        assert len(unknown) == 1
        assert unknown[0]["ending"]["question"] is None
        before = {k: list(v) for k, v in seen.items()}
        collect()
        assert seen["bb"][:-1] == before["bb"]
        assert seen["wb"] == before["wb"]
    report = json.loads((out / "smoke_report.json").read_text())
    point = report["providers"]["openai"]["last_complete"]
    if repair:
        assert point["costs_by_arm"]["bb"]["extraction_repair_usd"] > 0
    finals = {g["harness"]: g for g in point["funnel"] if "comparison_question" in g}
    named, opened = (finals[arm]["answers"][0] for arm in ("bb", "wb"))
    assert set(named["ending"]["options"]) == {"Splunk Enterprise Security", "NewCo AI", "FreshCo"}
    assert named["ending"]["question"] == seen["bb"][-1]
    assert named["company_named_by_buyer"] is True
    assert opened["ending"]["kind"] == "open"
    assert opened["ending"]["question"] == "Recommend one?"
    assert opened["ending"]["eligible"] == opened["ending"]["options"] == []
    assert [c["met"] for c in opened["ending"]["conditions"]] == [False, False]
    assert [c["met"] for c in named["ending"]["conditions"]] == [True, True]
    assert opened["company_named_by_buyer"] is False
    scopes = {(r["arm"], r["scope"]) for r in report["web_summary"]}
    assert ("bb", "After buyer named company") in scopes
    assert ("wb", "After buyer named company") not in scopes
    assert ("wb", "Dialogue replies without buyer naming") in scopes
    assert seen["wb"].count("Recommend one?") == 1
    assert seen["bb"].count("Recommend one?") == 0
    assert all(
        turns.count("Which analytics tool? EU only. Need Okta. Recommend one?") == 1
        for turns in seen.values()
    )
    if mode == "adaptive":
        routed = [p for p in calls["selector"] if p.get("mentioned_comparison_ids")]
        assert list(routed[0]["candidates"].values()) == [named["ending"]["question"]]
        assert "general_decision_ids" not in routed[0]
    assert "Comparisons drawn from the conversation" in (out / "smoke_report.md").read_text()
    before = {k: list(v) for k, v in seen.items()}
    collect(report_only=True)
    collect()
    assert seen == before
    assert json.loads((out / "smoke_report.json").read_text())["invocation_usd"] == 0


def test_multidepth_cli_reports_each_ending_and_independent_starts(buyer):
    path, out, calls = buyer
    yaml = YAML()
    config = yaml.load(path)
    config["max_rounds"] = 1
    set_topics(
        config,
        "Which product?",
        {"r1": "EU only.", "r2": "Need SSO.", "r3": "Budget fixed."},
        "Recommend one?",
        dialogue_lengths=[2, 3, 4],
        competitor_branch={"question": "Choose {company} or {competitor}?"},
    )
    with path.open("w") as f:
        yaml.dump(config, f)
    paired_protocol(path)
    report = json.loads((out / "agreement_report.json").read_text())
    point = report["providers"]["openai"]["last_observed"]
    assert point["awaiting_orders"] is True
    assert point["unknown_or_unstarted"] == 0
    assigned = [g for g in point["requirement_order"] if g["arm"] == "bb"]
    assert len(assigned) == 6
    orders = [tuple(r["order"]) for g in assigned for r in g["orders"] if r["assigned"]]
    assert len(set(orders)) == 1
    for group in assigned:
        size = group["layout"][0]
        expected = {tuple(row["order"][:size]) for row in group["orders"]}
        first_messages = group["first_message_clauses"]
        assert {tuple(row["clauses"]) for row in first_messages} == expected
        assert [tuple(row["clauses"]) for row in first_messages if row["assigned"]] == [
            orders[0][:size]
        ]
    comparison_file = out / "agreement_bundling.json"
    saved = comparison_file.read_text()
    rows = json.loads(saved)["providers"]["openai"]["comparisons"]
    assert len(rows) == 12  # 3 layout pairs × 2 arms × 2 endings
    assert {r["ending"] for r in rows} == {None, "Microsoft Sentinel"}
    assert all(r["assigned_pairs"] == r["independent_rounds"] == 1 for r in rows)
    assert all(len(r["orders"]) == 6 and r["difference_pp"] is None for r in rows)
    before = {arm: len(v) for arm, v in calls.items()}
    comparison_file.unlink()
    text = paired_protocol(path, report_only=True)
    assert comparison_file.read_text() == saved
    assert before == {arm: len(v) for arm, v in calls.items()}
    assert "Requirement bundling" in text
    assert "Visibility by planned dialogue length" in text
    assert "insufficient data for a panel-wide estimate" in text
    for length in (2, 3, 4):
        for label in ("bb (native search)", "wb (simulated search)"):
            for ending in ("Open recommendation", "Microsoft Sentinel"):
                assert f"| one | {length} | {label} | {ending} | 6 | 1 |" in text


def test_equal_length_bundling_uses_the_closing_even_after_a_skipped_topic(buyer):
    path, out, _ = buyer
    yaml = YAML()
    config = yaml.load(path)
    set_topics(
        config,
        "Which product?",
        {"r1": "Need SSO.", "r2": "EU only.", "r3": "Budget fixed."},
        "Recommend one?",
        schedules={
            "identity_first": [["r1"], ["r2", "r3"]],
            "region_with_identity": [["r1", "r2"], ["r3"]],
        },
    )
    with path.open("w") as f:
        yaml.dump(config, f)
    paired_protocol(path)
    rows = json.loads((out / "agreement_bundling.json").read_text())["providers"]["openai"][
        "comparisons"
    ]
    assert {r["arm"] for r in rows} == {"bb", "wb"}
    for row in rows:
        assert row["assigned_pairs"] == row["independent_rounds"] == 2
        assert row["difference_pp"] == 0
        assert row["unknown_pairs"] == 0
        assert row["orders"][0]["gains"] == row["orders"][0]["losses"] == 0


def test_selector_token_limit_is_priced_reserved_used_and_frozen(buyer, monkeypatch):
    path, out, _ = buyer
    collect = partial(captured, commands.check_smoke, path, box="both")
    preview = collect(dry_run=True)
    assert "up to 1536 output tokens" in preview

    reserved, requested = [], []
    original_reserve = buyer_tree.llm_reserve
    original_complete = FakeLLM.complete

    def reserve(pricing, model, prompt, max_tokens):
        reserved.append(max_tokens)
        return original_reserve(pricing, model, prompt, max_tokens)

    async def complete(self, prompt, **kwargs):
        if prompt.startswith(buyer_selector.RUBRIC):
            requested.append(kwargs["max_tokens"])
        return await original_complete(self, prompt, **kwargs)

    monkeypatch.setattr(buyer_tree, "llm_reserve", reserve)
    monkeypatch.setattr(FakeLLM, "complete", complete)
    original = path.read_text()
    path.write_text(original + "\nselector_max_tokens: 8192\n")
    collect()
    report = json.loads((out / "smoke_report.json").read_text())
    d = report["plan"]["design"]
    assert d["selector_max_tokens"] == 8192
    assert f"${d['selector_prior_usd']['openai']:.4f} per decision" not in preview
    assert reserved == requested
    assert set(requested) == {8192}
    path.write_text(original)
    with pytest.raises(ConfigError, match="frozen"):
        collect(dry_run=True)


def test_suitability_requires_an_explicit_decision_for_every_option():
    assert buyer_selector.decisions(
        '{"decisions":[{"id":"1","suitable":false,"reason":"Asked already"}]}', {"1": "EU"}
    ) == {"1": False}
    with pytest.raises(ValueError, match="coverage"):
        buyer_selector.decisions('{"decisions":[]}', {"1": "EU"})


def test_partial_round_keeps_last_interval_then_resumes_at_selector(buyer, monkeypatch):
    path, out, calls = buyer
    args = ["check", "compare-modes", path, "--provider", "openai", "--harness", "bb"]
    evaluate = buyer_selector.evaluate

    async def stop_after_first_round(history, choices, invoke):
        if len(calls["selector"]) == 3:
            raise BudgetCapReached("test: second-round selector reservation")
        return await evaluate(history, choices, invoke)

    monkeypatch.setattr(buyer_selector, "evaluate", stop_after_first_round)
    with pytest.raises(BudgetCapReached):
        cli(*args, "--tolerance-pp", "5")
    file = out / "compare-modes-openai-bb_report.json"
    state = json.loads(file.read_text())["providers"]["openai"]
    assert state["last_complete"]["rounds"] == 1
    assert state["last_complete"]["rmse_vs_tolerance"] == "inconclusive"
    assert state["incomplete"]["unknown_or_unstarted"] > 0
    assert "rmse_pp" not in state["incomplete"]
    assert all("intervals_pct" not in row for row in state["incomplete"]["funnel"])
    assert all("intervals_pct" in row for row in state["last_complete"]["funnel"])
    assert "inconclusive" in cli(*args, "--report-only")
    billed_roots = {
        r["run_key"]
        for r in state["incomplete"]["branch_coverage"]
        if r["depth"] == 1 and r["status"] == "answered"
    }
    monkeypatch.setattr(buyer_selector, "evaluate", evaluate)
    cli(*args)
    complete = json.loads(file.read_text())["providers"]["openai"]["last_complete"]
    assert complete["rounds"] == 2
    assert all(root in {r["run_key"] for r in complete["branch_coverage"]} for root in billed_roots)
    assert len(calls["bb"]) == 22  # Six scripted replies and five adaptive per round.
    assert complete["costs_by_arm"]["adaptive"]["selector_usd"] > 0
    assert complete["costs_by_arm"]["scripted"]["selector_usd"] == 0
    with pytest.raises(ConfigError, match="frozen"):
        cli(*args, "--tolerance-pp", "10", "--dry-run")


def test_failed_selector_leaves_outcome_unknown_and_exposes_no_empty_decision(buyer, monkeypatch):
    path, out, _ = buyer
    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(lambda _: "{}"))
    args = ["check", "compare-modes", path, "--provider", "openai", "--harness", "bb"]
    cli(*args)
    state = json.loads((out / "compare-modes-openai-bb_report.json").read_text())["providers"][
        "openai"
    ]
    assert state["status"] == "insufficient_evidence"
    assert state["last_complete"] is None
    point = state["incomplete"]
    assert all(
        g["unknown"] == 1 and g["pruned"] == 0
        for g in point["final_outcomes"]
        if g["harness"] == "adaptive"
    )
    assert point["routing"][0]["suitable"] is None


def test_six_orders_branch_on_first_message_then_split_by_next_question(kit):
    from brao.calibration.brief_study import load_briefs

    _, study = load_briefs(kit.parent / "analytics/study.yml")
    ends = [t.id for t in study.buyer_turns.values() if t.final and t.scenario.startswith("order_")]
    tree = buyer_tree.Tree.compile(study, ends, shared=True)
    assert list(map(len, tree.levels)) == [3, 6, 6, 6]
    assert all(len(tree.children[root]) == 2 for root in tree.levels[0])
    assert len({study.buyer_turns[root].text for root in tree.levels[0]}) == 3


def test_native_and_reference_follow_distinct_paths_through_budget_stop_and_resume(
    buyer, monkeypatch
):
    path, out, calls = buyer

    def judge(prompt):
        payload = json.loads(prompt.split("\n", 1)[1])
        history = payload["history"]
        calls["selector"].append(payload)
        first_clause = "Okta" if "Reference reply" in history[-1]["content"] else "EU"
        return json.dumps(
            {
                "decisions": [
                    {
                        "id": k,
                        "suitable": len(history) > 2 or first_clause in history[0]["content"],
                        "reason": "fixture",
                    }
                    for k, text in payload["candidates"].items()
                ]
            }
        )

    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(judge))
    # Allow for the OpenAI whitebox forecast to start the first pair and part of the second.
    limit = 0.30
    with pytest.raises(BudgetCapReached):
        paired_protocol(path, approve_usd=limit)
    report_file = out / "agreement_report.json"
    partial = json.loads(report_file.read_text())
    state = partial["providers"]["openai"]
    assert state["status"] == "budget"
    assert 0 < partial["invocation_usd"] <= limit
    assert state["last_complete"]["rounds"] == 1
    incomplete = state["incomplete"]
    assert incomplete["unknown_or_unstarted"] > 0
    assert "rmse_interval_pp" not in incomplete
    graph_file = out / "agreement_dialogues.jsonl"
    assert all(json.loads(line)["partial"] for line in graph_file.read_text().splitlines())
    saved = {
        r["run_key"]: r["answer_blob"]
        for r in incomplete["branch_coverage"]
        if r["status"] == "answered"
    }
    before = {k: len(v) for k, v in calls.items()}
    assert "Last complete checkpoint: 1" in paired_protocol(path, report_only=True)
    assert before == {k: len(v) for k, v in calls.items()}

    # Display wording can change between visits without invalidating a frozen plan.
    yaml = YAML()
    data = yaml.load(path)
    for key, label in {
        "r1": "EU residency",
        "r2": "Okta",
        "decision": "Open recommendation",
    }.items():
        data["modules"][key]["label"] = label
    with path.open("w") as f:
        yaml.dump(data, f)
    paired_protocol(path)
    report = json.loads(report_file.read_text())
    assert report["plan"] == partial["plan"]
    point = report["providers"]["openai"]["last_complete"]
    assert point["rounds"] == 2
    assert point["unknown_or_unstarted"] == 0
    hits = {c["case"]: c["hits"] for c in point["company_cases"]}
    assert hits["one/region/3"] == hits["one/identity/3"] == {"bb": 2, "wb": 2}
    finished = {
        r["run_key"]: r["answer_blob"]
        for r in point["branch_coverage"]
        if r["status"] == "answered"
    }
    assert saved.items() <= finished.items()
    assert len(finished) == len(calls["bb"]) + len(calls["wb"]) == 24
    assert len(calls["selector"]) == len({r["run_key"] for r in point["routing"]}) == 8
    graph = [json.loads(line) for line in graph_file.read_text().splitlines()]
    assert all(not n["partial"] for n in graph)
    assert all("web_evidence" in node for node in graph)
    for node in graph:
        if node["valid"]:
            recommended = node["visibility_counts"]["Recommended"]
            assert recommended["known"] == node["valid"]
            assert recommended["yes"] == node["recommendations"]
    assert sum(n["answered"] for n in graph) == 24
    for arm in ("bb", "wb"):
        roots = [n for n in graph if n["arm"] == arm and n["role"] == "Opening"]
        assert len(roots) == 2
        assert all(node["first_mentions"] == node["answered"] == 2 for node in roots)
        children = [n for n in graph if n["arm"] == arm and n["parent"] in {r["id"] for r in roots}]
        assert len(children) == 2
        assert all(n["available"] == 2 for n in children)
        assert sorted(n["answered_transitions"] for n in children) == [0, 2]
        assert sorted(n["admitted"] for n in children) == [0, 2]
        assert sorted(n["attempted"] for n in children) == [0, 2]
        assert {e["reason"] for n in children for e in n["transitions"]} == {"fixture"}
    html = (out / "agreement/funnel.html").read_text()
    assert "Buyer questions" in html
    assert "{{GRAPH_DATA}}" not in html
    output = paired_protocol(path, report_only=True)
    assert "EU residency → Okta → Open recommendation (`one/region`)" in output
    assert output.index("Where the company appeared") < output.index(
        "Agreement uses the last 2 complete paired rounds"
    )


def test_real_scenario_script_handles_multiple_and_empty_choices_without_network(monkeypatch):
    import asyncio

    from brao.llm.base import Completion

    monkeypatch.setenv("LANGWATCH_API_KEY", "must-stay-in-parent")
    choices = {"1": "EU only.", "2": "50 GB daily."}
    history = [
        {"role": "user", "content": "Need an analytics tool."},
        {"role": "assistant", "content": "What are your requirements?"},
    ]

    async def check():
        async with buyer_selector.local_session(True):
            for suitable in (True, False):

                async def answer(suitable=suitable):
                    return Completion(
                        json.dumps(
                            {
                                "decisions": [
                                    {"id": k, "suitable": suitable, "reason": "fixture"}
                                    for k in choices
                                ]
                            }
                        ),
                        "offline",
                        (),
                    )

                reply = await buyer_selector.evaluate(history, choices, answer)
                assert buyer_selector.decisions(reply.text, choices) == dict.fromkeys(
                    choices, suitable
                )

    asyncio.run(check())


@pytest.mark.parametrize("suitable", [True, False])
def test_fixed_closings_are_asked_with_or_without_suitable_topics(buyer, monkeypatch, suitable):
    path, out, calls = buyer

    def decide(message):
        choices = json.loads(message.split("\n", 1)[1])["candidates"]
        return json.dumps(
            {
                "decisions": [
                    {"id": key, "suitable": suitable, "reason": "scripted"} for key in choices
                ]
            }
        )

    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(decide))
    cli("check", "compare-modes", path, "--provider", "openai", "--harness", "bb")
    point = json.loads((out / "compare-modes-openai-bb_report.json").read_text())["providers"][
        "openai"
    ]["last_complete"]
    assert point["unknown_or_unstarted"] == 0
    assert point["rmse_pp"] == 0
    assert point["inter_ccc"] is None
    assert calls["bb"].count("Recommend one?") == 8
    assert len(calls["bb"]) == 2 * (6 + (6 if suitable else 4))


def test_competitor_forks_in_fresh_mode_comparison(buyer, monkeypatch):
    path, out, _ = buyer
    yaml = YAML()
    data = yaml.load(path)
    data["enumerate"]["competitor_branch"] = {
        "selection": "random",
        "count": 1,
        "question": "Choose {company} or {competitor}?",
    }
    with path.open("w") as f:
        yaml.dump(data, f)

    def choose(message):
        payload = json.loads(message.split("\n", 1)[1])
        comparison_ids = [
            key for key, text in payload["candidates"].items() if text.startswith("Choose")
        ]
        assert payload.get("reviewed_comparison_ids", []) == comparison_ids
        assert (buyer_selector.COMPARISON_RULE in message) == bool(comparison_ids)
        return json.dumps(
            {
                "decisions": [
                    {
                        "id": key,
                        "suitable": (
                            "EU" in question
                            if len(payload["history"]) <= 2
                            else not question.startswith("Choose")
                        ),
                        "reason": "fixture",
                    }
                    for key, question in payload["candidates"].items()
                ]
            }
        )

    monkeypatch.setattr(buyer_tree, "make_llm", lambda *a, **kw: FakeLLM(choose))
    args = ["check", "compare-modes", path, "--provider", "openai", "--harness", "bb"]
    assert "Microsoft Sentinel" in cli(*args, "--dry-run")
    cli(*args)
    report = json.loads((out / "compare-modes-openai-bb_report.json").read_text())
    point = report["providers"]["openai"]["last_complete"]
    # Both fixed decisions are asked. Only the two optional comparisons are pruned.
    assert point["rmse_pp"] == 0
    assert len(point["company_cases"]) == 4
    pairs = [row for row in point["funnel"] if row.get("competitor")]
    assert len(pairs) == 4
    for row in pairs:
        assert row["company_named_by_buyer"]
        assert row["pair_recommendations"]["company_only"] == (
            2 if row["harness"] == "scripted" else 0
        )
        assert (row["intervals_pct"]["first_listed"] is None) == (row["harness"] == "adaptive")
    markdown = cli(*args, "--report-only")
    assert "2/2 | 2/2 | Microsoft Sentinel 0/2 (2 pruned)" in markdown
    assert "Direct competitor comparisons" in markdown
    assert "Why the buyer asked or skipped the comparison" in markdown
    assert "| Skip | fixture |" in markdown
    assert "Uncertainty by buyer turn" in markdown
    graph = [
        json.loads(line)
        for line in (out / "compare-modes-openai-bb_dialogues.jsonl").read_text().splitlines()
    ]
    scripted_root = next(n for n in graph if n["arm"] == "scripted" and n["parent"] is None)
    adaptive_root = next(n for n in graph if n["arm"] == "adaptive" and n["parent"] is None)
    assert scripted_root["answered"] == 4
    assert adaptive_root["answered"] == 2
    assert all(
        t["admission"] == "fixed" for n in graph if n["arm"] == "scripted" for t in n["transitions"]
    )

    # One seller recommendation is still valid, but its rival cannot be scored.
    from brao.calibration.brief_study import load_briefs
    from brao.calibration.funnel import write_company_report

    row = next(r for r in pairs if r["harness"] == "scripted")
    assert row["valid_recommendations"] == 2
    row["pair_recommendations"]["company_only"] = 1
    _, study = load_briefs(path)
    write_company_report(study, report, "compare-modes-openai-bb")
    markdown = (out / "compare-modes-openai-bb_report.md").read_text()
    assert "| 1/2 | 1 | 0 | 0 | 0 | 0 | 1 |" in markdown


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("order_catalog", "order_catalog"),
        ("first_message", "first_message"),
        ("mention_method", "mention_method"),
        ("comparison_rule_sha256", "frozen plan"),
        ("confidence", "missing its confidence level"),
        ("recommendation_endpoint", "missing its recommendation endpoint"),
        ("modes", "frozen buyer mode"),
    ],
)
def test_incompatible_frozen_dialogue_design_is_rejected_before_collection(buyer, field, message):
    import sqlite3

    path, out, calls = buyer
    yaml = YAML()
    config = yaml.load(path)
    config["enumerate"]["competitor_branch"] = {
        "selection": "fixed",
        "question": "Choose {company} or {competitor}?",
    }
    yaml.dump(config, path)
    captured(commands.check_smoke, path, box="both")
    plan = json.loads((out / "smoke_report.json").read_text())["plan"]
    if field == "modes":
        plan["design"][field]["bb"] = "blind"
    else:
        del plan["design"][field]
    with sqlite3.connect(path.parent / "../../runs/briefs.db") as db:
        db.execute(
            "UPDATE check_plans SET plan=? WHERE stage='buyer-tree-smoke'",
            (json.dumps(plan),),
        )
    before = {arm: len(values) for arm, values in calls.items()}
    with pytest.raises(ConfigError, match=message):
        captured(commands.check_smoke, path, box="both")
    assert before == {arm: len(values) for arm, values in calls.items()}


def test_random_competitors_frozen_across_smoke_main_modes_and_pool_order(kit):
    from brao.calibration.brief_study import dialogue_design, load_briefs
    from brao.calibration.buyer_modes import design

    path = kit.parent / "analytics/study.yml"
    yaml = YAML()
    data = yaml.load(path)
    data["competitors"] = [
        {"name": n} for n in ("Microsoft Sentinel", "Elastic Security", "Wazuh", "QRadar")
    ]
    branch = data["enumerate"]["competitor_branch"]
    branch.update(selection="random", count=3)

    def read():
        with path.open("w") as stream:
            yaml.dump(data, stream)
        return load_briefs(path)

    cfg, study = read()
    full = dialogue_design(cfg, study, smoke=False)
    branches = full["competitor_branches"]
    assert full["competitor_draw"]["pool"] == sorted(c["name"] for c in data["competitors"])
    assert len(branches) == 21
    assert len({r["competitor"] for r in branches.values()}) == 3
    for d in (
        dialogue_design(cfg, study, smoke=True),
        design(cfg, study, None, None, True),
        design(cfg, study, "openai", "wb", False),
    ):
        assert d["competitor_branches"] == branches
    data["competitors"].reverse()
    cfg, study = read()
    assert dialogue_design(cfg, study, smoke=False)["competitor_branches"] == branches
    del data["competitors"][2:]
    with pytest.raises(ConfigError, match="competitor pool"):
        read()
    branch.update(selection="fixed")
    with pytest.raises(ConfigError, match="count only"):
        read()


@pytest.mark.parametrize("mode", ["adaptive", "scripted"])
def test_sampled_order_is_paired_balanced_and_reused_by_reports(buyer, mode):
    from brao.calibration.requirement_order import assigned_ends

    path, out, calls = buyer
    yaml = YAML()
    cfg = yaml.load(path)
    brief = cfg["enumerate"]
    del brief["schedules"]
    brief["max_buyer_turns"] = 4
    brief["competitor_branch"] = {"question": "Choose {company} or {competitor}?"}
    cfg["buyer_mode"] = mode
    with path.open("w") as f:
        yaml.dump(cfg, f)
    preview = paired_protocol(path, dry_run=True)
    assert "randomized in balanced blocks" in preview
    assert not out.exists()
    captured(commands.check_smoke, path, box="both")
    paired_protocol(path)
    report = json.loads((out / "agreement_report.json").read_text())
    point = report["providers"]["openai"]["last_complete"]
    plan = report["plan"]["design"]
    assert point["assignments"] == [assigned_ends(plan, i) for i in range(2)]
    assert set(point["assignments"][0]) & set(point["assignments"][1]) == {"one/control/1"}
    assert point["unknown_or_unstarted"] == 0
    assert {g["rounds_per_arm"] for g in point["company_cases"]} == {1, 2}
    for group in point["requirement_order"]:
        assert sorted(r["assigned"] for r in group["orders"]) == [1, 1]
        gap = mode == "adaptive" and group["ending"] is not None
        assert group["range_pp"] == (100 if gap else 0)
        assert group["mean_pct"] == (50 if gap else 100)
        assert group["range_interval_pp"][0] <= group["range_pp"] <= group["range_interval_pp"][1]
    before = {key: len(values) for key, values in calls.items()}
    assert "### Requirement order" in paired_protocol(path, report_only=True)
    paired_protocol(path)
    assert before == {key: len(values) for key, values in calls.items()}
    cfg["requirement_order"] = "all"
    with path.open("w") as f:
        yaml.dump(cfg, f)
    with pytest.raises(ConfigError, match="frozen plan"):
        paired_protocol(path, dry_run=True)


def test_partial_order_budget_resume_does_not_count_unassigned_as_unknown(buyer, monkeypatch):
    path, out, calls = buyer
    yaml = YAML()
    cfg = yaml.load(path)
    del cfg["enumerate"]["schedules"]
    with path.open("w") as f:
        yaml.dump(cfg, f)
    original = buyer_tree.DialogueRunner.collect_level

    async def interrupt_first_reference(self, *args, **kwargs):
        if self.box == "wb":
            raise BudgetCapReached("fixture stop before the other arm")
        return await original(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(buyer_tree.DialogueRunner, "collect_level", interrupt_first_reference)
        with pytest.raises(BudgetCapReached):
            paired_protocol(path)
    file = out / "agreement_report.json"
    partial = json.loads(file.read_text())["providers"]["openai"]["incomplete"]
    assert partial["unknown_or_unstarted"] == 2  # WB control and assigned order only
    assert any(
        r["assigned"] == 0 and r["unknown"] == 0
        for group in partial["requirement_order"]
        for r in group["orders"]
    )
    saved = [
        (r["run_key"], r["answer_blob"])
        for r in partial["branch_coverage"]
        if r["status"] == "answered"
    ]
    assert saved
    paired_protocol(path)
    point = json.loads(file.read_text())["providers"]["openai"]["last_complete"]
    assert set(saved) <= {(r["run_key"], r["answer_blob"]) for r in point["branch_coverage"]}
    assert point["assignments"][0] == partial["assignments"][0]
    assert point["unknown_or_unstarted"] == 0
    assert len(calls["bb"]) == sum(
        r["arm"] == "bb" and r["status"] == "answered" for r in point["branch_coverage"]
    )


def test_order_spread_distinguishes_unassigned_unknown_and_large_differences():
    from brao.calibration.requirement_order import order_results

    family = {
        "one": {
            "orders": [["A", "B"], ["B", "A"]],
            "paths": {
                f"one/s{i}/4": {"order": i, "layout": [1, 1], "ending": None} for i in (0, 1)
            },
        }
    }
    outcomes = [
        {
            "brief": "one",
            "harness": "bb",
            "scenario": f"s{i}",
            "planned": n,
            "started": n,
            "recommended": hits,
            "unknown": 0,
            "pruned": 0,
        }
        for i, n, hits in [(0, 100, 100), (1, 100, 0)]
    ]
    (result,) = order_results(family, outcomes)
    assert result["mean_pct"] == 50
    assert result["range_interval_pp"][0] > 0
    assert {row["mean_pct"] for row in result["first_requirement"]} == {0, 100}
    outcomes[1].update(planned=0, started=0)
    (result,) = order_results(family, outcomes)
    assert result["range_pp"] is None
    assert result["range_interval_pp"] == [0, 100]
    assert result["unknown"] == 0
    outcomes[1].update(planned=100, started=40, unknown=40)
    (result,) = order_results(family, outcomes)
    assert result["range_interval_pp"] == [0, 100]
    assert result["unknown"] == 100


def test_first_messages_reach_providers_and_shared_replies_count_once(buyer):
    path, out, calls = buyer
    yaml = YAML()
    cfg = yaml.load(path)
    brief = cfg["enumerate"]
    brief.pop("schedules")
    cfg["max_rounds"] = 2
    brief["competitor_branch"] = {"question": "Choose {company} or {competitor}?"}
    with path.open("w") as f:
        yaml.dump(cfg, f)
    paired_protocol(path)
    report = json.loads((out / "agreement_report.json").read_text())
    design = report["plan"]["design"]
    assert design["first_message"] == "context-and-requirements-v1"
    openings = {"Which analytics tool? EU only.", "Which analytics tool? Need Okta."}
    assert "Which analytics tool?" not in calls["bb"]
    for prompt in openings:
        assert calls["bb"].count(prompt) == 1
        assert sum(h[-1]["content"] == prompt for h in calls["wb"]) == 1
    assert {
        p[0]["text"] for key, p in design["dialogues"].items() if "/control/" not in key
    } == openings
    text = paired_protocol(path, report_only=True)
    assert "Visibility in the first reply" in text
    assert "insufficient data for the requested RMSE precision" in text
    for label in ("bb (native search)", "wb (simulated search)"):
        for prompt in openings:
            assert f"| one | {label} | {prompt} | 1 | 1/1 | 1/1 |" in text


def test_manual_connection_retry_preserves_attempts_and_other_nodes(buyer):
    import sqlite3

    path, _, calls = buyer
    collect = partial(captured, commands.check_smoke, path, box="both")
    collect()
    with sqlite3.connect(path.parent / "../../runs/briefs.db") as db:
        keys = [
            r[0]
            for r in db.execute(
                "SELECT run_key FROM runs WHERE phase='smoke' AND intent_id='one/control/1'"
            )
        ]
        assert len(keys) == 2
        for key in keys:
            db.execute("DELETE FROM shortlists WHERE run_key=?", (key,))
            db.execute(
                "UPDATE runs SET status='failed', error='APIConnectionError', "
                "answer_blob=NULL, extraction=NULL, attempt=3 WHERE run_key=?",
                (key,),
            )
        before = {k: len(v) for k, v in calls.items()}
        db.commit()
        collect()
        assert before == {k: len(v) for k, v in calls.items()}
        assert "one extra attempt: 2" in paired_protocol(
            path, smoke=True, retry_connection_errors=True, dry_run=True
        )
        paired_protocol(path, smoke=True, retry_connection_errors=True)
        for key in keys:
            assert db.execute(
                "SELECT status,attempt FROM runs WHERE run_key=?", (key,)
            ).fetchone() == ("done", 4)
        assert {k: len(v) - before[k] for k, v in calls.items()} == {
            "bb": 1,
            "wb": 1,
            "selector": 0,
        }
        db.execute(
            "UPDATE runs SET status='failed', error='invalid response', answer_blob=NULL WHERE run_key=?",
            (keys[0],),
        )
        db.commit()
        assert "one extra attempt: 0" in paired_protocol(
            path, smoke=True, retry_connection_errors=True, dry_run=True
        )


def test_only_the_brief_requirement_order_determines_order_one(buyer):
    from brao.calibration.brief_study import load_briefs

    path, _, _ = buyer
    yaml = YAML()
    config = yaml.load(path)
    brief = config["enumerate"]
    del brief["schedules"]
    yaml.dump(config, path)
    _, study = load_briefs(path)
    assert study.buyer_turns["one/order_1/1"].text == "Which analytics tool? EU only."
    captured(commands.check_smoke, path, box="both")
    brief["priority"] = ["r2"]
    yaml.dump(config, path)
    with pytest.raises(ConfigError, match="priority"):
        load_briefs(path)


def test_order_report_queries_replay_prior_evidence_without_new_calls(buyer, monkeypatch):
    path, out, _ = buyer
    yaml = YAML()
    config = yaml.load(path)
    config["requirement_order"] = "all"
    config["enumerate"]["competitor_branch"] = {
        "selection": "mentioned",
        "question": "Demo from {options}?",
        "max_options": 2,
        "priority": ["Elastic"],
        "conditions": {"company": "mentioned"},
    }
    with path.open("w") as stream:
        yaml.dump(config, stream)
    calls = []

    def black(provider):
        def answer(prompt):
            calls.append(prompt)
            return (
                "Try Splunk."
                if prompt.startswith("Demo from ")
                else "Splunk is an option. Try Elastic."
            )

        return FakeBlackBox(provider.name, answer, model=provider.model, item=provider.model)

    def extract(model, env):
        def classify(prompt):
            if '"vendors"' in prompt:
                return json.dumps(
                    {
                        "vendors": [
                            {"name": "Splunk", "outcome": "mentioned"},
                            {"name": "Elastic", "outcome": "recommended"},
                        ]
                    }
                )
            return json.dumps({"shortlist": ["Elastic" if "Try Elastic." in prompt else "Splunk"]})

        return FakeLLM(classify)

    monkeypatch.setattr(
        bb, "run_blackbox", partial(bb.run_blackbox, runner_factory=black, llm_factory=extract)
    )
    from tests.runners.saved_dialogues import store_dialogues

    store_dialogues(path, mode="scripted")
    before = list(calls)
    source = next(out.glob("orders-*_report.json"))
    graph = out.parents[1] / "enumerate" / "scripted" / "report.json"
    assert graph.samefile(next(out.glob("orders-*/report.json")))
    html = next(out.glob("orders-*/funnel.html"))
    assert json.loads(cli("report", "overview", graph)) == json.loads(
        cli("report", "overview", html)
    )
    snapshot = json.loads(cli("report", "overview", source))
    assert snapshot["complete_starts"] == 2
    assert snapshot["preview_rules"] == ["mentioned", "recommended"]
    for status, kind in (("mentioned", "named"), ("recommended", "open")):
        result = json.loads(cli("report", "closing", source, "--preview", status))
        assert result["counts"][kind] == 2
        assert result["preview_conditions"]["company"] == status
        for row in result["dialogues"]["items"]:
            assert row["observed"] == "named"
            check, rivals = row["preview"]["conditions"]
            assert check["turns"] == ([1, 2] if status == "mentioned" else [])
            assert rivals["observed"] == ["Elastic"]
    key = json.loads(cli("report", "replies", source, "--turn", "final"))["items"][0]["run_key"]
    assert json.loads(cli("report", "answer", source, key))["text"] == "Try Splunk."
    assert json.loads(cli("report", "answer", graph, key)) == json.loads(
        cli("report", "answer", html, key)
    )
    assert calls == before
