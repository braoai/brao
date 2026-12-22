"""A matched scenario reaches both dialogue runners, including a real local page fork."""

import asyncio
import json
from functools import partial

import pytest
from ruamel.yaml import YAML

from brao.calibration import scenario_pairs
from brao.calibration.brief_study import load_briefs
from brao.calibration.company_check import load_check
from brao.calibration.proposals import eligible_inputs
from brao.calibration.scenario_metrics import scenario_report
from brao.config.hashing import sha256_hex
from brao.errors import BudgetCapReached, ConfigError
from brao.llm.fake import FakeLLM
from brao.runners.blackbox.fake import FakeBlackBox
from brao.runners.whitebox import measure as wb
from brao.runners.whitebox.model import Turn
from brao.storage import open_storage
from tests.runners.research_cases import whitebox_pairs
from tests.runners.test_bundle_study import three
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import WebExperiment, check_path, cli  # noqa: F401
from tests.runners.test_routed_scenarios import selector, setup_paths
from tests.runners.test_whitebox_agent import call
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401


def saved(out, stage):
    (path,) = out.glob(f"scenario-{stage}-*.json")
    return json.loads(path.read_text())


def path_args(*indices):
    return [f"one/order_{i}" for i in indices]


@pytest.mark.parametrize(("interrupt", "unlimited"), [(True, False), (False, False), (False, True)])
def test_eight_workers_preserve_receipts_and_the_first_precise_prefix(
    buyer,  # noqa: F811
    monkeypatch,
    interrupt,
    unlimited,
):
    path, out, _ = buyer
    three(path)
    run = partial(whitebox_pairs, path, scenarios=path_args(1, 2, 3, 4))
    run = partial(run, until_precision=unlimited, pairs=None if unlimited else 16)
    harness = path.parent / load_briefs(path)[0].provider_config
    yaml = YAML()
    config = yaml.load(harness)
    with pytest.raises(ConfigError, match="configured provider limit"):
        run(jobs=config["concurrency"]["openai"] + 1, dry_run=True)
    config["concurrency"]["openai"] = 8
    study_config = yaml.load(path)
    study_config["agreement"] = {"rmse_width_pp": 100}
    yaml.dump(study_config, path)
    with harness.open("w") as stream:
        yaml.dump(config, stream)

    started = set()
    finished = set()
    ready = asyncio.Event()
    peers_done = asyncio.Event()

    async def observe(path, cat, ledger, repeat, idx, *args, **kwargs):
        if cat.box == "bb":
            started.add(repeat)
            if len(started) == 8:
                ready.set()
            await asyncio.wait_for(ready.wait(), 5)
        elif repeat == 0 and (0, "bb") in finished and len(finished) < 15:
            await asyncio.wait_for(peers_done.wait(), 5)
        if repeat == 0 and cat.box == "wb" and interrupt:
            return None
        assert (repeat, cat.box) not in finished
        finished.add((repeat, cat.box))
        if len(finished) == 15:
            peers_done.set()
        return {"outcome": "not_recommended", "turns": [], "routing": []}

    monkeypatch.setattr(scenario_pairs, "observe", observe)
    run(jobs=8)
    report = saved(out, "agreement")
    if interrupt:
        assert report["status"] == "Retryable dialogue step pending"
        assert report["recorded_complete_pairs"] == 7
        assert report["contrasts"]["bb vs wb"]["complete_pairs"] == 0
        assert len(report["receipts"]) == 15
        interrupt = False
        run(jobs=2)
        report = saved(out, "agreement")
    assert started == set(range(8))
    assert len(finished) == len(report["receipts"]) == 16
    assert report["recorded_complete_pairs"] == 8
    assert report["precision_stop_pairs"] == report["eligible_scenarios"] == 4
    assert report["precision_history"][-1]["complete_pairs"] == 4
    assert report["status"] == "RMSE precision reached"


def test_matched_agreement_resumes_between_boxes_without_duplicating_control(buyer, monkeypatch):  # noqa: F811
    path, out, calls = buyer
    three(path)
    run = partial(whitebox_pairs, path, scenarios=path_args(1), budget_usd=5)
    assert "0 complete pairs" in run(dry_run=True, pairs=2)
    assert not out.exists()
    original = scenario_pairs.observe

    async def stop_before_wb(path, c, *args, **kwargs):
        if c.box == "wb":
            raise BudgetCapReached("stop before white box")
        return await original(path, c, *args, **kwargs)

    monkeypatch.setattr(scenario_pairs, "observe", stop_before_wb)
    with pytest.raises(BudgetCapReached):
        run(pairs=2)
    before = saved(out, "agreement")
    assert before["contrasts"]["bb vs wb"]["complete_pairs"] == 0
    assert len(before["receipts"]) == 1
    assert before["web_evidence"]
    assert before["web_summary"][0]["arm"] == "bb"
    assert list(out.glob("scenario-agreement-*/funnel.html"))
    assert before["spent_usd"] > 0
    raw = before["observed_funnel"]["one/order_1"]["bb"]
    assert raw["known"] == raw["recommended"] == 1
    assert raw["turns"][0]["mentions"] == raw["turns"][0]["valid_extractions"] == 1
    assert "wb" not in before["observed_funnel"]["one/order_1"]
    first = list(calls["bb"])
    assert first
    assert calls["wb"] == []
    monkeypatch.setattr(scenario_pairs, "observe", original)
    whitebox_pairs(path, scenarios=path_args(1))
    after = saved(out, "agreement")
    assert after["assignments"] == before["assignments"]
    assert before["receipts"][0] == after["receipts"][0]
    assert after["contrasts"]["bb vs wb"]["complete_pairs"] == 2
    assert [r["order"] for r in after["receipts"][::2]] == [
        r["order"] for r in after["receipts"][1::2]
    ]
    assert len(calls["bb"]) == sum(len(r["turns"]) for r in after["receipts"] if r["arm"] == "bb")
    paid = {k: len(v) for k, v in calls.items()}
    summary = run(report_only=True)
    assert "bb (native search) / wb (simulated search): 2 complete pairs" in summary
    assert " / bb (native search): recommended " in summary
    assert " / wb (simulated search): recommended " in summary
    (folder,) = out.glob("scenario-agreement-*/report.json")
    entry = out.parents[1] / "agreement" / "whitebox"
    assert (entry / "report.json").samefile(folder)
    overview = json.loads(cli("report", "overview", entry))
    assert overview["kind"] == "agreement"
    assert overview["agreement"]["scenarios"]["one/order_1"]["paired_prefix"] == 2
    assert json.loads(cli("report", "overview", folder.parent.with_suffix(".json"))) == overview
    paired = json.loads(
        cli(
            "report",
            "compare",
            folder.parent,
            "--turn",
            "final",
            "--pair",
            "1",
            "--metric",
            "answer-links",
        )
    )["turns"][0]
    assert paired["pair_diff"]["run_keys"] == {
        arm: source["run_key"] for arm, source in paired["replies"][0].items() if arm != "pair"
    }
    assert "one/order_1" in json.loads(cli("report", "errors", folder))["scenarios"]
    run()
    assert {k: len(v) for k, v in calls.items()} == paid
    assert saved(out, "agreement")["spent_usd"] == after["spent_usd"]
    yaml = YAML()
    edited = yaml.load(path)
    edited["modules"]["r3"]["text"] = "Retain 180 days."
    yaml.dump(edited, path)
    with pytest.raises(ConfigError, match="frozen plan"):
        run()
    assert {k: len(v) for k, v in calls.items()} == paid


def test_parallel_scenario_pairs_share_a_single_invocation_budget(buyer, monkeypatch):  # noqa: F811
    path, out, calls = buyer
    three(path)
    original = FakeBlackBox.run

    async def expensive(self, *args, **kwargs):
        await asyncio.sleep(0.02)
        # A single OpenAI call must fit the cap while two calls would exceed it.
        self.tokens = (50_000, 10_000)
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(FakeBlackBox, "run", expensive)
    with pytest.raises(BudgetCapReached):
        whitebox_pairs(
            path, scenarios=path_args(1, 2), jobs=4, pairs=8, budget_usd=5, approve_usd=0.3
        )
    assert len(calls["bb"]) == 1
    assert 0 < saved(out, "agreement")["spent_usd"] <= 0.30


def test_selected_paths_are_balanced_across_cycles_and_duplicate_flags_cost_nothing(buyer):  # noqa: F811
    path, out, calls = buyer
    three(path)
    run = partial(whitebox_pairs, path, scenarios=path_args(2, 1, 2), budget_usd=5)
    run(pairs=2, confidence=95)
    original = saved(out, "agreement")
    assert original["planned_pairs_by_scenario"] == {"one/order_1": 2, "one/order_2": 2}
    assert [{row["scenario"] for row in original["assignments"][i : i + 2]} for i in (0, 2)] == [
        {"one/order_1", "one/order_2"}
    ] * 2
    charges = {arm: len(rows) for arm, rows in calls.items()}
    text = whitebox_pairs(path, report_only=True, scenarios=path_args(1, 2))
    assert "95% confidence" in text
    assert {arm: len(rows) for arm, rows in calls.items()} == charges
    with pytest.raises(ConfigError, match="frozen plan"):
        run(confidence=90, report_only=True)


def test_precision_run_extends_the_frozen_prefix_and_stops_at_first_sufficient_pair(
    buyer,  # noqa: F811
    monkeypatch,
):
    path, out, _ = buyer
    three(path)
    _, study = load_briefs(path)
    harness = study.calibration.path
    yaml = YAML()
    config = yaml.load(harness)
    config["agreement"] = {"rmse_width_pp": 74}
    with harness.open("w") as stream:
        yaml.dump(config, stream)

    seen = []
    interrupted = False

    async def observe(path, cat, ledger, repeat, idx, *args, collect, **kwargs):
        nonlocal interrupted
        if not collect:
            return None
        if repeat == 5 and cat.box == "wb" and not interrupted:
            interrupted = True
            return None
        seen.append((repeat, cat.box))
        return {"outcome": "not_recommended", "turns": [], "routing": [], "order": idx}

    monkeypatch.setattr(scenario_pairs, "observe", observe)
    run = partial(whitebox_pairs, path, scenarios=path_args(1, 2, 3, 4))
    assert "Retryable dialogue step pending" in run(until_precision=True)
    before = saved(out, "agreement")
    assert before["design"]["pairs"] is None
    assert before["precision_history"][-1]["complete_pairs"] == 5
    assert before["assignments"][5]["repeat"] == 5
    assert "RMSE precision reached" in run()
    after = saved(out, "agreement")
    assert after["assignments"][: len(before["assignments"])] == before["assignments"]
    assert len(seen) == len(set(seen))
    history = after["precision_history"]
    assert history[-1]["rmse_width_pp"] <= 74 < history[-2]["rmse_width_pp"]
    assert history[0] == before["precision_history"][0]
    assert len(seen) == 2 * history[-1]["complete_pairs"]
    assert after["contrasts"]["bb vs wb"]["inter_ccc"] is None
    run(report_only=True)
    assert len(seen) == 2 * history[-1]["complete_pairs"]


def test_precision_run_with_no_budget_returns_without_spending(buyer):  # noqa: F811
    path, out, calls = buyer
    three(path)
    run = partial(whitebox_pairs, path, scenarios=path_args(1, 2, 3, 4))
    result = run(until_precision=True, budget_usd=0)
    assert "Budget or invocation ceiling reached" in result
    report = saved(out, "agreement")
    assert not report["receipts"]
    assert not report["precision_history"]
    assert not any(calls.values())
    assert report["spent_usd"] == 0
    assert "Budget or invocation ceiling reached" in run(report_only=True)
    assert saved(out, "agreement") == report


def test_precision_run_pauses_after_an_unpriced_pair_of_technical_unknowns(
    buyer,  # noqa: F811
    monkeypatch,
):
    path, out, _ = buyer
    three(path)

    async def unavailable(*args, **kwargs):
        return {"outcome": "unknown", "turns": [], "routing": []}

    monkeypatch.setattr(scenario_pairs, "observe", unavailable)
    text = whitebox_pairs(path, scenarios=path_args(1), until_precision=True)
    assert "Check availability before resuming" in text
    report = saved(out, "agreement")
    assert len(report["receipts"]) == 2
    assert report["precision_history"][-1]["rmse_interval_pp"] == [0, 100]


def test_fixed_page_preview_prices_all_starts_and_only_expected_page_reads(
    buyer,  # noqa: F811
    check_path,  # noqa: F811
    monkeypatch,
):
    path, _, _ = buyer
    three(path)
    reports = []
    describe = scenario_pairs.describe

    def capture(report, echo, **kwargs):
        reports.append(report)
        describe(report, echo, **kwargs)

    monkeypatch.setattr(scenario_pairs, "describe", capture)
    run = partial(whitebox_pairs, path, page=check_path, fact="f_entra", dry_run=True)
    sized = partial(run, scenarios=path_args(1), mde_pp=10, discordance_pct=20, confidence=95)
    text = sized(page_read_pct=40, budget_usd=1)
    assert "168 independent pairs per contrast" in text
    assert "15% gain, 5% loss" in text
    assert "exceeds the stage ceiling" in text
    (report,) = reports
    assert report["spent_usd"] == 0
    assert not report["receipts"]
    assert report["report_file"] is None
    assert not list(load_check(check_path).out.glob("scenario-page-*.json"))
    quote = report["power_cost"]
    arm = quote["full_length_usd_by_arm"]
    assert quote["expected_total_usd"] == pytest.approx(
        168 * (arm["original"] + 0.4 * arm["variant"])
    )
    assert report["estimated_usd"] == pytest.approx(168 * sum(arm.values()))
    assert f"${quote['expected_total_usd']:.2f} expected" in text
    with pytest.raises(ConfigError, match="one assigned buyer scenario"):
        sized(scenarios=path_args(1, 2))
    with pytest.raises(ConfigError, match="explicit --pairs"):
        sized(pairs=4)
    with pytest.raises(ConfigError, match="both --mde-pp and --discordance-pct"):
        run(scenarios=path_args(1), mde_pp=5)
    assert "--buyer-check" in cli(
        "study", "test", check_path, "--mde-pp", "10", "--dry-run", code=2
    )


@pytest.mark.parametrize(
    ("expose", "generated", "priority", "fixed"),
    [
        (False, False, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (False, False, True, False),
        (True, False, True, False),
        (True, False, True, True),
    ],
)
def test_scenario_page_reuses_prefix_and_runs_each_edit_on_its_own_history(
    buyer,  # noqa: F811
    check_path,  # noqa: F811
    monkeypatch,
    expose,
    generated,
    priority,
    fixed,
):
    path, _, _ = buyer
    three(path)
    if priority:
        setup_paths(path)
        config = YAML().load(path)
        brief = config
        brief["modules"].update(
            {
                "organic": {
                    "selection": "mentioned",
                    "question": "Considering {options}, which fits?",
                    "fallback": "stop",
                }
            }
        )
        brief["scenarios"] = {
            "one": brief["scenarios"]["one"],
            "support": ["region", "logs", "identity", "organic"],
        }
        YAML().dump(config, path)
        selector(
            monkeypatch,
            lambda p, text: (
                text != "Need Okta."
                or len(p["history"]) < 4
                or p["history"][-1]["content"] == "Splunk"
            ),
        )
    if generated:
        cli("plan", "mentions", path, "--method", "contextual")
    page_study = load_check(check_path)
    variants = (
        {"v1": "Supports Entra ID.", "v2": "Elastic only."}
        if generated
        else {"variant": "Supports Entra ID."}
    )
    if generated:
        eng, _ = open_storage(page_study.study.calibration)
        eng.dispose()
        _, sheet = page_study.confirmed_facts()
        proposal = {
            **eligible_inputs(page_study, sheet),
            "original": "Original overview.",
            "original_sha256": sha256_hex("Original overview."),
            "accepted": [
                {"id": k, "hypothesis": k, "sha256": sha256_hex(v), "text": v}
                for k, v in variants.items()
            ],
            "requested": 3,
            "rejected": [{"id": "v3"}],
        }
        page_study.bind("proposals", proposal, save=True)
    backend = WebExperiment()
    replies = []

    interrupt_read = expose and not generated
    interrupted_requests = []

    def model(provider):
        class TestAgent:
            async def turn(self, messages, tools):
                replies.append(messages.copy())
                if interrupt_read and messages[-1]["role"] == "tool" and not interrupted_requests:
                    interrupted_requests.append(replies[-2])
                    raise BudgetCapReached("stop after first target read")
                users = [m for m in messages if m["role"] == "user"]
                message = {"role": "assistant"}
                if expose and len(users) >= 2 and messages[-1]["role"] == "user":
                    message["tool_calls"] = [call("fetch", "url", "https://splunk.com/pricing")]
                elif messages[-1]["role"] == "tool":
                    body = json.loads(messages[-1]["content"])["text"]
                    message["content"] = (
                        "Splunk" if body.startswith("Supports Entra ID.") else "Elastic"
                    )
                else:
                    message["content"] = "Elastic" if priority else "Opening answer."
                return Turn(message, provider.model, (), "stop", message)

        return TestAgent()

    def extractor(model, env):
        if generated:

            def grade(prompt):
                reply = prompt.split("<answer>\n[1] ")[1].split("\n</answer>")[0]
                chosen = reply == "Splunk"
                rows = [
                    {
                        "attributes": {"product": "Splunk" if chosen else None},
                        "name": "Splunk",
                        "role": "recommended" if chosen else "absent",
                        "rank": int(chosen),
                        "source": int(chosen),
                    }
                ]
                if reply == "Elastic":
                    rows.append(
                        {
                            "attributes": {"product": "Elastic"},
                            "name": "Elastic",
                            "role": "recommended",
                            "rank": 1,
                            "source": 1,
                        }
                    )
                return json.dumps({"products": rows})

            return FakeLLM(grade)

        if not priority:
            return backend.extractor(model, env)

        def classify(prompt):
            name = "Splunk" if "Splunk\n</answer>" in prompt else "Elastic"
            return json.dumps(
                {
                    "vendors": [{"name": name, "outcome": "recommended"}],
                    "shortlist": [name],
                }
            )

        return FakeLLM(classify)

    monkeypatch.setattr(
        wb,
        "run_whitebox",
        partial(
            wb.run_whitebox,
            model_factory=model,
            fetch_factory=backend.fetcher,
            llm_factory=extractor,
        ),
    )
    chosen = ["scenario:support"] if priority else path_args(1)
    run = partial(whitebox_pairs, path, page=check_path, scenarios=chosen)
    if not generated:
        run = partial(run, fact="f_entra")
    if generated:
        family_preview = run(mde_pp=10, discordance_pct=20, dry_run=True)
        assert "two-sided alpha 0.03333 per contrast" in family_preview
    size = {"mde_pp": 100, "discordance_pct": 100, "confidence": 95} if fixed else {"pairs": 6}
    assert "page |" in run(**size, dry_run=True)
    assert not replies
    if interrupt_read:
        with pytest.raises(BudgetCapReached, match="after first target read"):
            run(**size, budget_usd=6, approve_usd=6)
        assert len(backend.fetches) == 1
        partial_contrast = saved(page_study.out, "page")["contrasts"]["original vs variant"]
        assert partial_contrast["complete_pairs"] == 0
        if fixed:
            assert partial_contrast["fixed_test"]["p_value"] is None
            with pytest.raises(ConfigError, match="frozen A/B plan"):
                run(mde_pp=90, dry_run=True)
            with pytest.raises(ConfigError, match="frozen A/B plan"):
                run(pairs=7, dry_run=True)
        paid_prefix_length = len(replies)
        run(approve_usd=6)
        # Resume starts at the model continuation after the read. Each original and
        # variant then gets its own page text from the preserved fork.
        assert replies[paid_prefix_length][-1]["role"] == "tool"
        assert replies[paid_prefix_length][-1] == replies[paid_prefix_length - 1][-1]
    else:
        run(**size, budget_usd=6, approve_usd=6)
    report = saved(page_study.out, "page")
    entry = page_study.out.parents[1] / "ab" / page_study.config.check.name
    assert (entry / "report.json").is_file()
    assert (entry / "funnel.html").is_file()
    if not any((expose, generated, priority, fixed)):
        with pytest.raises(ConfigError, match="before collection"):
            run(mde_pp=10, discordance_pct=20, dry_run=True)
    if fixed:
        assert report["design"]["power_plan"]["pairs"] == 6
        assert report["power_cost"]["expected_total_usd"] == pytest.approx(report["estimated_usd"])
        assert "p=0.03125" in run(report_only=True)
        assert (
            report["contrasts"]["original vs variant"]["fixed_test"]["decision"]
            == "favours variant"
        )
    controls = [r for r in report["receipts"] if r["arm"] == "original"]
    assert len(controls) == 6
    if priority:
        assert all(r["actual_path"] == ["region", "logs"] for r in controls)
        assert all(r["end_reason"] == "comparison_conditions_unmet" for r in controls)
        assert report["planned_pairs_by_scenario"] == {"one/support": 6}
        assert (
            report["prices"]["original"]["priority_scenarios"]["one/support"]["answer_count"] == 4
        )
        assert report["web_evidence"]
        html = next(page_study.out.glob("scenario-page-*/funnel.html"))
        proof = json.loads(cli("report", "answer", html, controls[0]["turns"][1]["run_key"]))
        assert proof["text"] == "Elastic"
    if generated:
        assert report["design"]["mention_method"] == "contextual"
        assert all(t["mention"] is False for receipt in controls for t in receipt["turns"])
        assert all(
            r["turns"][-1]["mention"] is True for r in report["receipts"] if r["arm"] == "v1"
        )
    for arm in variants:
        result = report["contrasts"][f"original vs {arm}"]
        assert result["complete_pairs"] == 6
        assert result["exposed_pairs"] == (6 if expose else 0)
        assert result["shared_pairs"] == (0 if expose else 6)
        if not expose:
            assert result["below_min_exposed"]
            assert result["low_observed_exposure"]
        treated = [r for r in report["receipts"] if r["arm"] == arm]
        for control, variant in zip(controls, treated, strict=True):
            assert control["turns"][0]["run_key"] == variant["turns"][0]["run_key"]
            if expose:
                assert control["turns"][1]["run_key"] != variant["turns"][1]["run_key"]
                assert variant["outcome"] == (
                    "recommended" if arm in ("v1", "variant") else "not_recommended"
                )
                if priority:
                    assert variant["routing"][0] == control["routing"][0]
                    assert variant["actual_path"] == ["region", "logs", "identity"]
                    assert variant["ending"]["kind"] == "named"
                    assert set(variant["ending"]["options"]) == {
                        "Splunk Enterprise Security",
                        "Elastic",
                    }
                    assert variant["turns"][-1]["prompt"] == variant["ending"]["question"]
                    assert result["change_pp"] == 100
            else:
                assert control["turns"] == variant["turns"]
                assert variant["cost_usd"] == 0
    if expose:
        # Both later re-reads and the next buyer request see the variant's own history.
        assert any(
            len([m for m in v if m["role"] == "user"]) >= 3
            and {"role": "assistant", "content": "Splunk"} in v
            and any(
                m["role"] == "tool"
                and json.loads(m["content"])["text"].startswith("Supports Entra ID.")
                and "_brao_limits" not in json.loads(m["content"])
                for m in v
            )
            and v[-1]["role"] == "user"
            for v in replies
        )
        fetched = [json.loads(v[-1]["content"])["text"] for v in replies if v[-1]["role"] == "tool"]
        assert any(x.startswith("Supports Entra ID.") for x in fetched)
        if generated:
            assert set(fetched) == {"Supports Entra ID.", "Original overview.", "Elastic only."}
            assert report["design"]["contrast_alpha"] == pytest.approx(0.10 / 3)
    count = len(replies)
    run(report_only=True)
    run()
    assert len(replies) == count


def test_agreement_pairs_a_named_priority_and_a_reviewed_schedule(buyer, monkeypatch):  # noqa: F811
    path, out, calls = buyer
    setup_paths(path)
    config = YAML().load(path)
    config["buyer_mode"] = "scripted"
    brief = config
    brief["enumerate"]["schedules"] = {"grouped": [["region", "identity"], ["logs"]]}
    brief["modules"].update(
        {
            "rival": {
                "selection": "fixed",
                "competitor": "Elastic",
                "question": "Considering {options}, which fits?",
            }
        }
    )
    brief["scenarios"] = {
        "one": brief["scenarios"]["one"],
        "support": ["identity", "region", "logs", "rival"],
    }
    YAML().dump(config, path)
    selector(monkeypatch, lambda p, text: text != "EU only.")
    run = partial(whitebox_pairs, path, scenarios=["scenario:support", "one/grouped"])
    preview = run(pairs=1, dry_run=True)
    assert "Named closing with Elastic" in preview
    assert not any(calls.values())
    with pytest.raises(ConfigError, match="assigned"):
        whitebox_pairs(path, dry_run=True, scenarios=["path:identity,@stop"])
    with pytest.raises(ConfigError, match="adaptive"):
        run(buyer_mode="scripted", dry_run=True)
    run(pairs=1, approve_usd=8)
    report = saved(out, "agreement")
    assert report["contrasts"]["bb vs wb"]["complete_pairs"] == 2
    assert report["planned_pairs_by_scenario"] == {"one/grouped": 1, "one/support": 1}
    assert report["design"]["buyer_modes_by_scenario"] == {
        "one/grouped": "scripted",
        "one/support": "adaptive",
    }
    bb, wb = [r for r in report["receipts"] if r.get("scenario") == "support"]
    for row in (bb, wb):
        assert row["actual_path"] == ["identity", "logs"]
        assert row["routing"][0]["excluded"] == ["region"]
        assert row["ending"]["kind"] == "named"
        assert row["ending"]["question"] == row["turns"][-1]["prompt"]
        assert row["outcome"] == "recommended"
    assert bb["turns"][0]["run_key"] != wb["turns"][0]["run_key"]
    assert bb["ending"]["options"] == wb["ending"]["options"]
    html = next(out.glob("*/funnel.html"))
    assert json.loads(cli("report", "answer", html, bb["turns"][0]["run_key"]))["text"].startswith(
        "Splunk"
    )
    graph = json.loads(next(out.glob("scenario-agreement-*/report.json")).read_text())
    index, group = next(
        (i, g)
        for i, g in enumerate(graph["groups"])
        if g["scope"] == "one/support" and g["arm"] == "bb"
    )
    node = next(n["id"] for n in group["nodes"] if n["turn"] == 2)
    edge = json.loads(cli("report", "transitions", html, node, "--group", str(index)))["items"][0]
    assert (edge["admission"], edge["reason"]) == ("admitted", "Allowed")
    assert edge["selector_run"] == bb["routing"][0]["selector"]
    assert edge["parent_run"] == bb["turns"][0]["run_key"]
    before = {k: len(v) for k, v in calls.items()}
    run(report_only=True)
    run()
    assert {k: len(v) for k, v in calls.items()} == before
    brief["scenarios"]["support"] = ["region", "logs", "identity", "rival"]
    YAML().dump(config, path)
    with pytest.raises(ConfigError, match="frozen"):
        run(dry_run=True)


@pytest.mark.parametrize("name", ["grouped", "order_1"])
def test_priority_and_reviewed_assignments_can_share_a_name(buyer, name):  # noqa: F811
    path, _, calls = buyer
    setup_paths(path)
    config = YAML().load(path)
    brief = config
    if name == "grouped":
        brief["enumerate"]["schedules"] = {name: [["identity", "logs"], ["region"]]}
    brief["scenarios"] = {"one": brief["scenarios"]["one"], name: ["region"]}
    YAML().dump(config, path)
    run = partial(whitebox_pairs, path, pairs=1, budget_usd=5, dry_run=True)
    assert "priority" not in run(scenarios=[f"one/{name}"]).lower()
    both = run(scenarios=[f"one/{name}", f"scenario:{name}"])
    assert f"one/{name} | 1 scheduled pairs" in both
    assert f"scenario:one/{name} | 1 scheduled pairs" in both
    assert "2 matched assignments" in both
    assert not any(calls.values())


def test_agreement_uses_the_named_comparison_module_in_both_boxes(buyer, monkeypatch):  # noqa: F811
    path, out, _ = buyer
    setup_paths(path)
    cfg = YAML().load(path)
    cfg["modules"]["sentinel"] = {
        "selection": "fixed",
        "competitor": "Microsoft Sentinel",
        "question": "Would you recommend {options}?",
    }
    cfg["scenarios"].update(support=["region", "decision"], with_rival=["region", "sentinel"])
    YAML().dump(cfg, path)
    selector(monkeypatch, lambda p, text: True)
    run = partial(whitebox_pairs, path)
    assert "Open closing" in run(pairs=1, dry_run=True, scenarios=["support"])
    named = ["with_rival"]
    assert "Named closing with Microsoft Sentinel" in run(scenarios=named, pairs=1, dry_run=True)
    run(scenarios=named, pairs=1, approve_usd=5)
    report = saved(out, "agreement")
    for row in report["receipts"]:
        assert row["ending"]["kind"] == "named"
        assert "Microsoft Sentinel" in row["turns"][-1]["prompt"]
    whitebox_pairs(path, report_only=True, scenarios=named)
    assert "1 complete pairs" in run(scenarios=named, pairs=1, dry_run=True)


def test_scenario_rmse_preserves_opposing_gaps_and_known_pruning():
    members = {k: {"scenario": k} for k in "xy"}
    schedule = [{"repeat": i, "endpoint": k} for i, k in enumerate(["x", "y"])]
    obs = {
        (0, "bb"): {"outcome": "recommended"},
        (0, "wb"): {"outcome": "pruned"},
        (1, "bb"): {"outcome": "not_recommended"},
        (1, "wb"): {"outcome": "recommended"},
    }
    result = scenario_report(members, schedule, obs, ("bb", "wb"), alpha=0.05, page=False)
    assert result["rmse_pp"] == 100
    assert result["inter_ccc"] == pytest.approx(-1)
    change = scenario_report(members, schedule, obs, ("bb", "wb"), alpha=0.05, page=True)
    assert change["change_pp"] == 0
    obs[1, "bb"]["outcome"] = "unknown"
    assert (
        scenario_report(members, schedule, obs, ("bb", "wb"), alpha=0.05, page=False)["rmse_pp"]
        is None
    )
    del obs[0, "wb"]
    assert (
        scenario_report(members, schedule, obs, ("bb", "wb"), alpha=0.05, page=False)[
            "complete_pairs"
        ]
        == 0
    )


def test_opposite_flat_profiles_report_a_gap_and_indeterminate_concordance():
    members = {k: {"scenario": k} for k in "xy"}
    draws = [{"repeat": i, "endpoint": "xy"[i % 2]} for i in range(400)]
    observations = {
        (i, a): {"outcome": value}
        for i in range(400)
        for a, value in [("bb", "recommended"), ("wb", "not_recommended")]
    }
    result = scenario_report(members, draws, observations, ("bb", "wb"), alpha=0.05, page=False)
    assert result["rmse_pp"] == 100
    assert result["inter_ccc"] is None
    assert result["inter_ccc_interval"] is None
    assert result["possibly_undefined"]


def test_whitebox_goal_stops_and_publishes_primary_interval(buyer):  # noqa: F811
    path, out, calls = buyer
    three(path)
    run = partial(
        whitebox_pairs,
        path,
        scenarios=path_args(1),
        goal="equivalence",
        margin_pp=100,
        turn="1",
        metric="hits@1",
        budget_usd=5,
    )
    run(dry_run=True)
    run(approve_usd=5)
    report = saved(out, "agreement")
    primary = report["primary_result"]
    assert primary["pairs"] == 1
    assert primary["decision"] == "Equivalent within margin"
    folder = next(p for p in out.glob("scenario-agreement-*") if p.is_dir())
    assert json.loads(cli("report", "overview", folder))["agreement"]["primary_result"] == primary
    before = len(calls["bb"])
    run(report_only=True)
    assert len(calls["bb"]) == before
