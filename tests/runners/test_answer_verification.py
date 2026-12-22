# ruff: noqa: F811 (shared pytest fixture)
import json
import shutil
import subprocess
from functools import partial
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from brao import cli as commands
from brao.answer.verification import FIELD_INSTRUCTIONS, INSTRUCTIONS
from brao.calibration import answer_verification, brief_control
from brao.errors import CheckpointRequired, ConfigError
from brao.llm.fake import FakeLLM
from brao.runners.blackbox import measure
from brao.runners.blackbox.fake import FakeBlackBox
from tests.answer.test_verification import PRICE, QUANTITY, claim, label
from tests.runners.module_studies import install_verifier
from tests.runners.research_cases import captured
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli
from tests.runners.test_module_scenarios import module_fixture
from tests.runners.test_routed_scenarios import selector


def study_config(path):
    cfg = module_fixture(path)
    cfg.update(
        modules={
            "a": {
                "text": "Which providers fit our budget?",
                "verify": ["bill"],
            },
            "b": {"text": "What is the domain allowance?", "verify": ["domains"]},
        },
        scenarios={"whole": [["a", "b"]], "first": ["a"], "together": [["a", "b"]]},
        verification_rules={
            "bill": dict(PRICE),
            "domains": QUANTITY,
            "included": {**QUANTITY, "claim": "Included sending domains on the Pro plan"},
        },
        verify={"bill": {"at": "final_turn", "when_asked": "a"}, "included": "each_turn"},
    )
    YAML().dump(cfg, path)
    return cfg


def install_provider(monkeypatch, text="Splunk costs USD 40 per month. Pro includes 10 domains."):
    calls = []

    def native(provider):
        def answer(q):
            calls.append(q)
            return text

        return FakeBlackBox(provider.name, answer, model=provider.model, item=provider.model)

    original = measure.run_blackbox.func
    roles = '{"vendors":[{"name":"Splunk","outcome":"recommended"}]}'
    monkeypatch.setattr(
        measure,
        "run_blackbox",
        partial(original, runner_factory=native, llm_factory=lambda *_: FakeLLM(lambda _: roles)),
    )
    monkeypatch.setattr(brief_control, "run_blackbox", measure.run_blackbox)
    return calls


def extractor(monkeypatch, *, broken=False):
    prompts = []

    def extract(prompt):
        prompts.append(prompt)
        payload = json.loads(prompt.removeprefix(INSTRUCTIONS + "\n"))
        checks = {}
        for key, rule in payload["checks"].items():
            if rule["module"] == "quantity":
                c = claim(
                    value="10", subject=label("Splunk", "Splunk"), units=label("domain", "domains")
                )
                c["period"] = None
            else:
                c = claim(value="99" if broken else "40", subject=label("Splunk", "Splunk"))
            checks[key] = {"claims": [c]}
        return json.dumps({"checks": checks})

    install_verifier(monkeypatch, FakeLLM(extract))
    return prompts


def test_custom_fields_automatically_reach_cli_and_html_and_regrade_offline(
    buyer, monkeypatch, tmp_path
):
    path, out, _ = buyer
    cfg = study_config(path)
    sample = {
        "type": "factual",
        "claim": "Coverage terms for the Pro plan",
        "source": PRICE["source"],
        "fields": {
            "paid_addon": {
                "type": "boolean",
                "const": True,
                "description": "Availability of a paid add-on",
            },
            "plan": {"type": "string", "enum": ["ReferenceTierForQA"]},
            "limit": {"type": "integer", "minimum": 1327},
            "expiry": {"type": "string", "const": "2028-08-15"},
        },
    }
    cfg["verification_rules"].update(coverage=sample, coverage_every=sample)
    cfg["verify"] = {
        "coverage_every": "each_turn",
        "coverage": {"at": "final_turn", "when_asked": "a"},
    }
    cfg["modules"]["a"]["verify"] = ["coverage"]
    cfg["modules"]["b"]["verify"] = ["bill"]
    YAML().dump(cfg, path)
    text = "Splunk Pro costs USD 40 per month. Splunk says there is no paid add-on. The plan expires Aug 15, 2028."
    calls = install_provider(monkeypatch, text)
    selector(monkeypatch, lambda p, t: True)
    prompts = []

    def extract(prompt):
        prompts.append(prompt)
        checks = {}
        payload = json.loads(prompt.split("\n")[-1])
        for label_id, request in payload["checks"].items():
            if request["module"] == "price":
                assert prompt.startswith(INSTRUCTIONS)
                checks[label_id] = {"claims": [claim(subject=label("Splunk", "Splunk"))]}
                continue
            assert prompt.startswith(FIELD_INSTRUCTIONS)
            assert set(request) <= {
                "module",
                "field",
                "type",
                "description",
                "claim",
                "question_that_introduced_the_claim",
            }
            field = request["field"]
            values = {
                "paid_addon": (False, "there is no paid add-on"),
                "plan": ("Pro", "Splunk Pro"),
                "expiry": ("Aug 15, 2028", "The plan expires Aug 15, 2028."),
            }
            checks[label_id] = {"claims": []}
            if field in values:
                v, quote = values[field]
                checks[label_id]["claims"].append(
                    {
                        "subject": label("Splunk", "Splunk"),
                        "form": "exact",
                        "scope": "applies",
                        "value": v,
                        "evidence": {"ref": "answer", "quote": quote},
                    }
                )
        return json.dumps({"checks": checks})

    install_verifier(monkeypatch, FakeLLM(extract))
    collect = ["run", "scenarios", path, "--box", "bb", "--repeats", "1"]
    cli(*collect, "--approve-usd", "9")
    assert prompts
    assert calls
    assert not any(
        word in p
        for p in [*prompts, *calls]
        for word in ("ReferenceTierForQA", "1327", "example.test", "Verified pricing.")
    )
    report = next(out.glob("routes-*/report.json"))
    html = tmp_path / "fields"
    cli("report", "funnel", report, "--out", html)

    def query(source, rule, *args):
        return json.loads(
            cli("report", "verification", source, "--a", "scenario:together", "--rule", rule, *args)
        )

    block = query(report, "a/coverage")
    assert query(html, "a/coverage") == block
    assert len(block["checks"]) == 8
    assert len(block["rules"]) == 4
    assert query(report, "a/coverage/expiry")["evidence"]["items"][0]["status"] == "mismatch"
    assert {rule["owner"] for rule in block["rules"].values()} == {"a"}
    assert {x["read"] for x in block["evidence"]["items"]} == {"module_answer", "final_answer"}
    assert {x["status"] for x in query(report, "a/coverage/limit")["evidence"]["items"]} == {
        "not_stated"
    }
    global_answer = query(report, "@study/coverage_every/paid_addon")["evidence"]["items"][0]
    assert global_answer["status"] == "mismatch"
    assert global_answer["observed_values"] == [False]
    assert (
        query(report, "@study/coverage_every/plan")["evidence"]["items"][0]["status"] == "mismatch"
    )
    filters = [
        "--path",
        "scenario:together",
        "--metric",
        "mentioned",
        "--outcome",
        "yes",
        "--verified",
        "a/coverage/limit=not_stated",
        "--verified",
        "@study/coverage_every/paid_addon=mismatch",
    ]
    hits = json.loads(cli("report", "replies", report, *filters))
    assert hits == json.loads(cli("report", "replies", html, *filters))
    assert hits["total"] == hits["total_before_verified"] == 1
    assert hits["items"][0]["reply"]["run_key"] == global_answer["run_key"]
    if node := shutil.which("node"):
        browser = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        screen = json.loads(
            subprocess.check_output(
                [node, browser, html, "verification", "coverage · paid addon · Module answer"],
                text=True,
            )
        )
        assert "Observed · false" in screen["receipt"]
        assert "there is no paid add-on" in screen["receipt"]
    # Change the truth and the options while leaving the extractor's task intact.
    sample["fields"]["paid_addon"]["const"] = False
    sample["fields"]["plan"]["enum"].append("Pro")
    sample["fields"]["expiry"]["format"] = "date"
    YAML().dump(cfg, path)
    monkeypatch.setattr(
        answer_verification,
        "VerifierClient",
        lambda *_a, **_kw: pytest.fail("unexpected paid extraction"),
    )
    assert "0 extraction calls" in cli(
        "answers", "verify", path, "--report", report, "--approve-usd", "0"
    )
    assert (
        query(report, "@study/coverage_every/paid_addon")["evidence"]["items"][0]["status"]
        == "match"
    )
    assert json.loads(cli("report", "replies", report, *filters))["total"] == 0
    assert query(report, "a/coverage/plan")["evidence"]["items"][0]["status"] == "match"
    expiry = query(report, "a/coverage/expiry")["evidence"]["items"][0]
    assert expiry["status"] == "match"
    assert expiry["normalization"] == [{"raw": "Aug 15, 2028", "normalized": "2028-08-15"}]
    if node:
        screen = json.loads(
            subprocess.check_output(
                [node, browser, report.parent, "verification", "coverage · expiry · Module answer"],
                text=True,
            )
        )
        assert "Aug 15, 2028 → 2028-08-15" in screen["receipt"]


def test_cli_batches_grouped_and_final_checks_reads_portable_evidence_and_regrades(
    buyer, monkeypatch, tmp_path
):
    path, out, _ = buyer
    cfg = study_config(path)
    calls = install_provider(monkeypatch)
    user = selector(monkeypatch, lambda p, t: True)
    prompts = extractor(monkeypatch)
    assert "0 extraction calls" in cli("answers", "verify", path, "--dry-run")
    collect = ["run", "scenarios", path, "--box", "bb", "--repeats", "1"]
    assert "Fact verification runs automatically" in cli(*collect, "--dry-run")
    assert not calls
    assert not prompts
    finished = cli(*collect, "--approve-usd", "9")
    assert "2 extraction calls" in finished
    assert "a/bill · module_answer · 2 match" in finished
    checkpoint = next(out.glob("routes-*/report.json"))
    cmd = ["answers", "verify", path, "--report", checkpoint]
    before = checkpoint.read_bytes()
    assert "0 extraction calls" in cli(*cmd, "--dry-run")
    assert checkpoint.read_bytes() == before
    cli(*collect, "--report-only")
    assert len(prompts) == len(calls) == 2
    assert not any("example.test" in p or "40.00" in p for p in [*prompts, *calls])
    assert "Verified pricing." not in json.dumps(user)
    assert max(len(json.loads(p.removeprefix(INSTRUCTIONS + "\n"))["checks"]) for p in prompts) == 3
    html = tmp_path / "export"
    cli("report", "funnel", checkpoint, "--out", html)
    query = ["--a", "scenario:together", "--b", "scenario:first"]

    def read(source, *args):
        return json.loads(cli("report", "verification", source, *query, *args))

    result = read(checkpoint)
    assert read(html) == result
    if node := shutil.which("node"):
        browser = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        screen = json.loads(
            subprocess.check_output([node, browser, html, "verification"], text=True)
        )
        assert not screen["hidden"]
        assert "A \N{MINUS SIGN} B" in screen["summary"]
        assert "1/1" in screen["summary"]
        assert "Observed · 40 USD / month" in screen["receipt"]
        assert "What is the domain allowance?" in screen["receipt"]
    for role in ["module_answer", "final_answer"]:
        s = result["checks"]["a/bill/" + role]
        assert s["a"]["hits"] == s["b"]["hits"] == 1
        assert s["difference_pp"]["observed"] == [0, 0]
    assert result["checks"]["@study/included/each_answer"]["a"]["correct_of_comparable"] == [1, 1]
    assert result["checks"]["b/domains/module_answer"]["difference_pp"] is None
    local = read(html, "--rule", "bill", "--status", "match")["evidence"]["items"]
    assert {e["read"] for e in local} == {"module_answer", "final_answer"}
    assert len({e["extraction_key"] for e in local}) == 2
    assert local[0]["question"]
    assert local[0]["claims"][0]["numbers"][0]["quote"] == "40"
    # Change only the comparison reference. No credentials or additional runs required.
    cfg["verification_rules"]["bill"]["expected"] = {
        "amount": 20,
        "currency": "USD",
        "period": "month",
    }
    YAML().dump(cfg, path)
    monkeypatch.setattr(
        answer_verification,
        "VerifierClient",
        lambda *_a, **_k: pytest.fail("unexpected paid extraction"),
    )
    cli(*cmd, "--approve-usd", "0")
    assert len(read(checkpoint, "--status", "mismatch")["evidence"]["items"]) == 4
    cli("run", "scenarios", path, "--box", "bb", "--repeats", "1", "--approve-usd", "0")
    assert len(read(checkpoint, "--status", "mismatch")["evidence"]["items"]) == 4
    assert len(calls) == 2


def test_auto_verification_shares_invocation_cap_and_resumes_before_more_starts(buyer, monkeypatch):
    path, out, _ = buyer
    study_config(path)
    calls = install_provider(monkeypatch)
    prompts = extractor(monkeypatch)
    # One claim batch costs almost the full approval. Buyer spend already consumed part of it.
    monkeypatch.setattr(answer_verification, "llm_reserve", lambda *_: 9.0)
    cmd = ["run", "scenarios", path, "--scenario", "first", "--repeats", "2"]
    with pytest.raises(CheckpointRequired, match="verification estimate"):
        cli(*cmd, "--approve-usd", "9")
    source = next(out.glob("routes-*/report.json"))
    assert len(calls) == 1
    assert not prompts
    before = json.loads(source.read_text())
    assert before["admitted"] == 1
    assert before["verification"]["cached_claims"] == 0
    with pytest.raises(CheckpointRequired):
        cli(*cmd, "--approve-usd", "0")
    assert len(calls) == 1
    assert not prompts
    monkeypatch.setattr(answer_verification, "llm_reserve", lambda *_: 0.01)
    assert "target reached" in cli(*cmd, "--approve-usd", "9")
    assert len(calls) == 2
    assert len(prompts) == 1
    data = json.loads(source.read_text())
    assert data["admitted"] == 2
    assert data["verification"]["cached_claims"] > 0


def test_control_retry_only_the_failed_claim_keeps_native_reply_and_global_success(
    buyer, monkeypatch
):
    path, out, _ = buyer
    cfg = study_config(path)
    cfg["modules"]["open_choice"] = {"selection": "decision", "question": "Which would you try?"}
    cfg["scenarios"]["whole"][0].append("open_choice")
    YAML().dump(cfg, path)
    calls = install_provider(monkeypatch)
    bad = extractor(monkeypatch, broken=True)
    cli("check", "control", path, "--approve-usd", "4")
    master = out / "control_report.json"
    provider_report = out / json.loads(master.read_text())["groups"][0]["verification_report"]
    closing = json.loads(cli("report", "closing", provider_report))["summary"]
    assert len(closing) == 1
    assert closing[0]["assigned_module"] == closing[0]["asked_module"] == "open_choice"
    verify = ["answers", "verify", path, "--report", master]
    errors = json.loads(cli("report", "verification", master, "--status", "technical_unknown"))
    assert len(errors["evidence"]["items"]) == 2
    assert all("quotation" in x["reason"] for x in errors["evidence"]["items"])
    assert len(bad) == len(calls) == 1
    retry = extractor(monkeypatch)
    cli(*verify, "--approve-usd", "1")
    assert len(retry) == len(calls) == 1
    initial = json.loads(bad[0].removeprefix(INSTRUCTIONS + "\n"))
    retried = json.loads(retry[0].removeprefix(INSTRUCTIONS + "\n"))
    assert "retry" not in initial
    assert retried["retry"]["validation_error"] == errors["evidence"]["items"][0]["reason"]
    assert retried["evidence_locations"] == initial["evidence_locations"]
    assert len(retried["checks"]) == 1
    assert next(iter(retried["checks"].values())) in initial["checks"].values()
    assert not json.loads(cli("report", "verification", master, "--status", "technical_unknown"))[
        "evidence"
    ]["items"]
    assert "0 extraction calls" in cli(*verify, "--dry-run")


def test_stopped_before_module_and_malformed_global_rule(buyer, monkeypatch):
    path, out, _ = buyer
    cfg = study_config(path)
    cfg["scenarios"] = {"whole": [["a", "b"]], "stops": ["a", "b"]}
    YAML().dump(cfg, path)
    selector(monkeypatch, lambda *_: False)
    cli("run", "scenarios", path, "--box", "bb", "--repeats", "1", "--approve-usd", "9")
    source = next(out.glob("routes-*/report.json"))
    result = json.loads(cli("report", "verification", source, "--rule", "domains"))
    assert result["evidence"]["items"][0]["status"] == "not_exposed"
    cfg["verify"]["included"] = {"at": "final_turn", "when_asked": "missing"}
    YAML().dump(cfg, path)
    with pytest.raises(ConfigError, match="when_asked"):
        cli("answers", "verify", path, "--dry-run")


def test_interrupted_after_extractor_response_replays_without_a_second_charge(buyer, monkeypatch):
    from sqlalchemy import update

    from brao.calibration.brief_study import load_briefs
    from brao.storage import schema as t
    from brao.storage import storage_paths
    from brao.storage.db import open_engine

    path, out, _ = buyer
    study_config(path)
    install_provider(monkeypatch)
    prompts = extractor(monkeypatch)
    cli("check", "control", path, "--approve-usd", "4")
    cmd = ["answers", "verify", path, "--report", out / "control_report.json"]
    cli(*cmd, "--approve-usd", "1")
    cfg, study = load_briefs(path)
    engine = open_engine(storage_paths(study.calibration).db)
    with engine.begin() as conn:
        # Simulate the durable state between receiving the paid reply and committing claim rows.
        conn.execute(
            update(t.runs)
            .where(t.runs.c.experiment == cfg.name, t.runs.c.phase == "verify")
            .values(status="running", answer_blob=None)
        )
    engine.dispose()
    assert "0 extraction calls" in cli(*cmd, "--dry-run")
    cli(*cmd, "--approve-usd", "0")
    result = json.loads(
        cli("report", "verification", out / "control_report.json", "--status", "match")
    )
    assert result["evidence"]["total"] == 4
    assert len(prompts) == 1


def test_each_side_keeps_its_reference_and_unknown_diff_uses_shared_receipts(buyer, monkeypatch):
    path, out, _ = buyer
    cfg = study_config(path)
    cfg["verification_rules"]["extra_bill"] = {
        **PRICE,
        "expected": {**PRICE["expected"], "amount": 55},
    }
    cfg["modules"]["c"] = {
        "text": "How much for extra domains?",
        "verify": ["extra_bill"],
    }
    cfg["scenarios"] = {"whole": [["a", "b"]], "first": ["a"], "extra": ["c"]}
    YAML().dump(cfg, path)
    selector(monkeypatch, lambda *_: True)
    install_provider(monkeypatch)
    extractor(monkeypatch)
    cli("run", "scenarios", path, "--repeats", "1", "--approve-usd", "9")
    report = next(out.glob("routes-*/report.json"))
    cli("answers", "verify", path, "--approve-usd", "1")

    def query(*args):
        return json.loads(cli("report", "verification", report, *args))["checks"]

    compared = query("--a", "scenario:first", "--b", "scenario:extra")
    cost = "a/bill/module_answer"
    extra_cost = "c/extra_bill/module_answer"
    assert compared[cost]["a"]["hits"] == 1
    assert compared[cost]["b"] is None
    assert compared[extra_cost]["b"]["hits"] == 0
    assert compared[extra_cost]["a"] is None
    assert compared[cost]["difference_pp"] is compared[extra_cost]["difference_pp"] is None
    pooled = query("--rule", "c/extra_bill")[extra_cost]["a"]
    assert (pooled["starts"], pooled["not_assigned"]) == (1, 1)
    # An unclassified final answer stays technical unknown even if that turn's text exists.
    data = json.loads(report.read_text())
    for item in data["verification"]["rows"]:
        if item["rule"] == "a/bill":
            item["status"] = "technical_unknown"
    report.write_text(json.dumps(data))
    overlap = query("--a", "*", "--b", "scenario:first")
    # Both summaries use the same one applicable start. It can take only one value.
    assert overlap[cost]["difference_pp"]["observed"] == [0, 0]


def test_survey_white_box_silence_is_known_and_final_uses_the_same_reply(
    buyer, monkeypatch, tmp_path
):
    path, out, _ = buyer
    cfg = study_config(path)
    survey = tmp_path / "survey.json"
    survey.write_text(
        json.dumps(
            {
                "version": 1,
                "study": cfg["name"],
                "paths": [{"topics": ["a"], "ending": "stop", "count": 3}],
            }
        )
    )
    selector(monkeypatch, lambda *_: True)
    extraction = FakeLLM(
        lambda p: json.dumps(
            {
                "checks": {
                    key: {"claims": []}
                    for key in json.loads(p.removeprefix(INSTRUCTIONS + "\n"))["checks"]
                }
            }
        )
    )
    install_verifier(monkeypatch, extraction)
    captured(commands.run_scenarios, path, box="wb", survey=survey, repeats=1, approve_usd=9)
    source = next(out.glob("routes-*/funnel.html"))
    result = json.loads(
        cli("report", "verification", source, "--a", "scenario:survey", "--status", "not_stated")
    )
    assert len(extraction.prompts) == 1
    assert {row["read"] for row in result["evidence"]["items"]} == {
        "module_answer",
        "final_answer",
        "each_answer",
    }
    assert result["checks"]["a/bill/module_answer"]["a"]["unknown"] == 0


def test_provider_error_keeps_saved_reply_and_prices_retry(buyer, monkeypatch):
    from brao.llm.base import ProviderUnavailable

    path, out, _ = buyer
    study_config(path)
    native = install_provider(monkeypatch)

    def fail(_):
        raise ProviderUnavailable("test billing interruption", provider="google")

    install_verifier(monkeypatch, FakeLLM(fail))
    cmd = ["answers", "verify", path, "--report", out / "control_report.json"]
    with pytest.raises(ProviderUnavailable, match="billing interruption"):
        cli("check", "control", path, "--approve-usd", "4")
    failed = json.loads(
        cli("report", "verification", out / "control_report.json", "--status", "technical_unknown")
    )
    assert all("billing interruption" in row["reason"] for row in failed["evidence"]["items"])
    retry = extractor(monkeypatch)
    cli("check", "control", path, "--approve-usd", "4")
    assert len(native) == 1
    assert len(retry) == 1
    assert "0 extraction calls" in cli(*cmd, "--dry-run")


def test_local_citation_rules_follow_actual_turns_in_funnel_and_cli(buyer, monkeypatch, tmp_path):
    path, out, _ = buyer
    cfg = study_config(path)
    link = "https://example.com/review"
    expected = [link, "https://example.org/alternate"]
    cfg["verification_rules"] = {
        "docs": {"type": "citations", "any_of": expected},
        "price_docs": {"type": "citations", "any_of": [link]},
        "all_links": {"type": "citations", "any_of": [link]},
    }
    cfg["modules"]["a"]["verify"] = ["docs"]
    cfg["modules"]["b"]["verify"] = ["price_docs"]
    cfg["verify"] = {
        "docs": "final_turn",
        "price_docs": {"at": "final_turn", "when_asked": "b"},
        "all_links": "each_turn",
    }
    cfg["scenarios"]["skips"] = ["a", "b"]
    del cfg["models"][0]["verifier"]
    YAML().dump(cfg, path)
    selector(monkeypatch, lambda *_: False)
    install_provider(monkeypatch)
    monkeypatch.setattr(
        answer_verification,
        "verifier_provider",
        lambda *_: pytest.fail("citations requested a factual extractor"),
    )
    cli("run", "scenarios", path, "--repeats", "1", "--approve-usd", "9")
    report = next(out.glob("routes-*/report.json"))
    preview = cli("answers", "verify", path, "--report", report, "--dry-run")
    assert "0 extraction calls" in preview
    assert "estimate $0.0000" in preview
    cli("answers", "verify", path, "--report", report, "--approve-usd", "0")
    portable = tmp_path / "view"
    cli("report", "funnel", report, "--out", portable)

    def query(source, *opts):
        return json.loads(cli("report", "verification", source, *opts))

    result = query(report, "--a", "scenario:skips", "--read", "final_answer")
    assert query(portable, "--a", "scenario:skips", "--read", "final_answer") == result
    assert {row["rule"]: row["status"] for row in result["evidence"]["items"]} == {
        "@study/docs": "match",
        "b/price_docs": "not_exposed",
    }
    filtered = json.loads(
        cli(
            "report",
            "replies",
            portable,
            "--path",
            "scenario:skips",
            "--turn",
            "final",
            "--verified",
            "docs=match",
        )
    )
    assert filtered["total"] == 1
    all_links = query(report, "--a", "scenario:together", "--rule", "all_links")["checks"]
    assert all_links["@study/all_links/each_answer"]["a"]["cited_of_known"] == [1, 1]
    match = query(
        report, "--a", "scenario:together", "--rule", "price_docs", "--read", "final_answer"
    )
    assert match["evidence"]["items"][0]["matched_urls"] == [link]
    discovery = json.loads(
        cli(
            "report",
            "patterns",
            report,
            "--view",
            "verifications",
            "--rule",
            "@study/docs",
            "--read",
            "final_answer",
            "--min-starts",
            "1",
        )
    )
    assert "@study/docs" in json.dumps(discovery)
    if node := shutil.which("node"):
        browser = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        screen = json.loads(
            subprocess.check_output(
                [node, browser, portable, "verification", "docs · Module answer"], text=True
            )
        )
        assert not screen["hidden"]
        for area in ("summary", "single", "discovery"):
            assert "2 sources" in screen[area]
            assert "https://" not in screen[area]
        for popup in ("expectedSources", "allSources", "selectedSources"):
            assert screen[popup] == {
                "count": "2 sources",
                "title": "Expected sources · docs",
                "urls": expected,
                "labels": expected,
            }
        assert link in screen["receipt"]
        assert expected[1] not in screen["receipt"]
        assert "Cited" in screen["receipt"]


def test_reused_fact_binds_to_module_and_unconditional_final_once(buyer, monkeypatch):
    path, out, _ = buyer
    cfg = study_config(path)
    cfg["verify"] = {"bill": "final_turn"}
    cfg["scenarios"] = {"whole": ["a"]}
    cfg["modules"]["b"].pop("verify")
    YAML().dump(cfg, path)
    calls = install_provider(monkeypatch)
    prompts = extractor(monkeypatch)
    cli("check", "control", path, "--approve-usd", "4")
    facts = json.loads(cli("report", "verification", out / "control_report.json", "--rule", "bill"))
    rows = facts["evidence"]["items"]
    assert {row["read"] for row in rows} == {"module_answer", "final_answer"}
    assert len({row["extraction_key"] for row in rows}) == 1
    assert {row["status"] for row in rows} == {"match"}
    assert len(calls) == len(prompts) == 1


def test_reject_unknown_module_rule_and_inline_definition(buyer):
    from pydantic import ValidationError

    from brao.config.briefs import BriefStudy

    path, _, _ = buyer
    cfg = study_config(path)
    cfg["modules"]["a"]["verify"] = ["missing"]
    with pytest.raises(ValidationError, match="unknown verification rule"):
        BriefStudy.model_validate(cfg)
    cfg["modules"]["a"]["verify"] = {"bill": PRICE}
    with pytest.raises(ValidationError, match="valid list"):
        BriefStudy.model_validate(cfg)


def test_verification_follows_its_own_model_on_fresh_and_saved_replies(buyer, monkeypatch):
    path, out, _ = buyer
    data = study_config(path)
    model = data["models"][0]
    model["verifier"] = "openai/gpt-6.1-sol"
    YAML().dump(data, path)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    install_provider(monkeypatch)
    selector(monkeypatch, lambda *_: True)
    extractor(monkeypatch)
    args = ["run", "scenarios", path, "--repeats", "1"]
    preview = cli(*args, "--dry-run")
    for role in ("buyer", "extractor", "verifier"):
        assert f"{role} {model[role]}" in preview
    cli(*args, "--approve-usd", "9")
    checkpoint = next(out.glob("routes-*/report.json"))
    assert json.loads(checkpoint.read_text())["verification"]["verifier"] == model["verifier"]
    verify = ["answers", "verify", path, "--report", checkpoint, "--dry-run"]
    assert "0 extraction calls" in cli(*verify)
    model["verifier"] = model["extractor"]
    YAML().dump(data, path)
    assert "2 extraction calls (anthropic/claude-sonnet-5-5)" in cli(*verify)


def test_primary_verification_uses_all_starts_and_exposes_accuracy_and_coverage(buyer, monkeypatch):
    path, out, _ = buyer
    config = study_config(path)
    config["analysis"] = {
        "method": "fixed",
        "repeats": 1,
        "primary_comparisons": [
            {"metric": "verification:bill", "turn": "final", "a": "first", "b": "whole"}
        ],
    }
    YAML().dump(config, path)
    install_provider(monkeypatch)
    extractor(monkeypatch)
    args = ["run", "scenarios", path, "--scenario", "first", "--scenario", "whole"]
    assert "Primary verification" in cli(*args, "--dry-run")
    cli(*args, "--approve-usd", 10)
    directory = next(out.glob("routes-*/report.json")).parent
    sample = json.loads(
        cli(
            "report",
            "compare",
            directory,
            "--a",
            "scenario:first",
            "--turn",
            "final",
            "--metric",
            "verification:bill",
        )
    )
    assert sample["turns"][0]["a"]["verification"] == {
        "matched": 1,
        "assigned": 1,
        "comparable": 1,
        "accuracy_pct": 100,
        "coverage_pct": 100,
    }
    saved = json.loads((directory / "report.json").read_text())
    assert saved["primary"]["comparisons"][0]["arm_a"]["yes"] == 1
    if node := shutil.which("node"):
        browser = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        view = json.loads(
            subprocess.check_output(
                [node, browser, directory, "verification-metric", "verification:bill"], text=True
            )
        )
        assert view["active"] == "true"
        assert view["metric"] == "verification:bill"
        assert view["reset"] == "false"
        assert "comparable" not in view["rows"]
        assert "1/1 comparable · 1/1 matched" in view["detail"]
        when_asked, final = [row for row in view["checks"] if row["rule"] == "a/bill"]
        assert when_asked["span"] == 2
        assert when_asked["cells"][1] == "Answer 1 · When asked"
        assert final["cells"][0] == "Final answer"
        assert "Grades & saved replies 1/1 comparable · 1/1 matched" in final["cells"][1]
        assert {"external_link", "external_mention"} <= set(view["web"])
    config["verification_rules"]["bill"]["expected"] = {
        **config["verification_rules"]["bill"]["expected"],
        "amount": 49,
    }
    YAML().dump(config, path)
    with pytest.raises(ConfigError, match="frozen verification"):
        cli("answers", "verify", path, "--report", directory, "--approve-usd", 0)
    assert json.loads((directory / "report.json").read_text())["primary"] == saved["primary"]


def test_verification_checks_every_expanded_comparison(buyer):
    path, _, _ = buyer
    config = study_config(path)
    config["scenarios"]["other"] = ["b"]
    config["analysis"] = {
        "method": "fixed",
        "repeats": 1,
        "primary_comparisons": [{"metric": "verification:bill"}],
    }
    YAML().dump(config, path)
    with pytest.raises(ConfigError, match="not scheduled for other"):
        cli(
            "run",
            "scenarios",
            path,
            "--scenario",
            "first",
            "--scenario",
            "whole",
            "--scenario",
            "other",
            "--dry-run",
        )


@pytest.mark.parametrize("at", ["final_turn", "each_turn"])
def test_enumerate_primary_verification_uses_the_actual_final_answer(buyer, monkeypatch, at):
    path, out, _ = buyer
    config = YAML().load(path)
    config["enumerate"]["shared"] = config["enumerate"]["shared"][:1]
    config["enumerate"]["competitor_branch"] = {
        "selection": "mentioned",
        "question": "Which of {options}?",
    }
    config["verification_rules"] = {"cost": PRICE}
    config["verify"] = {"cost": at}
    config["analysis"] = {
        "method": "fixed",
        "repeats": 1,
        "primary_comparisons": [{"metric": "verification:cost"}],
    }
    YAML().dump(config, path)
    install_provider(monkeypatch)
    prompts = extractor(monkeypatch)
    cli("enumerate", path, "--approve-usd", 10)
    path = next(out.glob("orders-*/report.json"))
    data = json.loads(path.read_text())
    assert prompts
    assert {row["turns"][-1]["sourceTurn"] for row in data["rows"]} == {1, 2}
    assert all(row["turns"][-1]["grades"]["verification:cost"] == "match" for row in data["rows"])
    comparison = data["primary"]["comparisons"][0]
    assert comparison["arm_a"]["yes"] == comparison["arm_b"]["yes"] == 1
    rule = "@study/cost"
    assert rule in json.loads(cli("report", "overview", path))["verification_rules"]
    opening = data["orders"][0][0]
    query = json.loads(
        cli("report", "verification", path, "--rule", rule, "--a", opening, "--b", "@other")
    )
    assert query["group_formation"]["a"] == "before_first_answer"
    evidence = query["evidence"]["items"]
    assert {tuple(item["sides"]) for item in evidence} == {("a",), ("b",)}
    for item in evidence:
        row = next(r for r in data["rows"] if r["id"] == item["dialogue_id"])
        assert item["question"] == data["prompts"][row["order"]][item["turn"] - 1]
        assert row["turns"][item["turn"] - 1]["key"] == item["run_key"]
        # Enumerate funds just the primary endpoint during collection.
        if item["turn"] == row["turns"][-1]["sourceTurn"]:
            assert item["status"] == "match"
        else:
            assert item["status"] == "technical_unknown"
