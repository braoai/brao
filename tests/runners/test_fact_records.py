# ruff: noqa: F811
"""Run typed fact checks through the public CLI with an offline provider."""

import json
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from brao.answer import fact_records, verification
from brao.errors import ConfigError
from brao.llm.fake import FakeLLM
from tests.answer.test_fact_records import LIMIT, claim, part
from tests.runners.module_studies import install_verifier
from tests.runners.test_answer_verification import install_provider, study_config
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import baseline_command, experiment  # noqa: F401
from tests.runners.test_graybox_actions import prepare, read
from tests.runners.test_page_hypothesis import PRICING
from tests.runners.test_routed_scenarios import selector
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401

SENTENCE = "Splunk Grid View supports 20,000 rows."


def setup(buyer, monkeypatch, *, broken=False, sentence=SENTENCE):
    path, out, _ = buyer
    cfg = study_config(path)
    cfg["verification_rules"] = {
        "grid": LIMIT.copy(),
        "table": {**LIMIT, "expected": {"regime": "Other Reference", "value": 99999}},
    }
    cfg["modules"]["a"]["verify"] = ["grid", "table"]
    cfg["modules"]["b"].pop("verify")
    cfg["verify"] = {"grid": {"at": "final_turn", "when_asked": "a"}}
    YAML().dump(cfg, path)
    install_provider(monkeypatch, sentence)
    selector(monkeypatch, lambda p, t: True)
    prompts = []

    def extract(prompt):
        prompts.append(prompt)
        payload = json.loads(prompt.split("\n")[-1])
        assert prompt.startswith(fact_records.INSTRUCTIONS)
        assert "Other Reference" not in prompt
        assert "99999" not in prompt
        assert "example.test" not in prompt
        assert list(payload["checks"]) == ["c1"]
        c = claim(regime=part("Grid View"), value=part(999 if broken else 20000, sentence))
        c["subject"] = part("Splunk")
        return json.dumps({"checks": {"c1": {"claims": [c]}}})

    install_verifier(monkeypatch, FakeLLM(extract))
    return cfg, path, out, prompts


def test_collect_record_once_regrade_both_contexts_and_compare(buyer, monkeypatch):
    cfg, path, out, prompts = setup(buyer, monkeypatch)
    cli("run", "scenarios", path, "--repeats", 1, "--approve-usd", 9)
    report = next(out.glob("routes-*/report.json"))
    assert len(prompts) == 2

    def query(rule):
        return json.loads(
            cli("report", "verification", report, "--a", "scenario:together", "--rule", rule)
        )

    block = query("grid")
    assert set(block["rules"]) == {"a/grid"}
    assert block["rules"]["a/grid"]["by"] == ["regime"]
    assert block["rules"]["a/grid"]["expected"] == LIMIT["expected"]
    rows = block["evidence"]["items"]
    assert len(rows) == 2
    assert {r["read"] for r in rows} == {"module_answer", "final_answer"}
    assert {r["status"] for r in rows} == {"match"}
    other = query("table")["evidence"]["items"][0]
    assert other["status"] == "not_stated"
    assert other["extraction_key"] == rows[0]["extraction_key"]
    assert other["normalization"][0]["selection"] == "other_context"
    assert rows[0]["claims"][0]["fields"]["value"]["quote"] == SENTENCE
    assert rows[0]["normalization"][0]["normalized"] == LIMIT["expected"]
    metric = json.loads(
        cli(
            "report",
            "compare",
            report,
            "--a",
            "scenario:together",
            "--turn",
            "final",
            "--metric",
            "verification:grid",
        )
    )
    assert metric["turns"][0]["a"]["verification"]["matched"] == 1
    assert metric["turns"][0]["a"]["verification"]["assigned"] == 1
    if node := shutil.which("node"):
        browser = Path(__file__).parents[1] / "calibration/scenario_funnel_browser.cjs"
        screen = json.loads(
            subprocess.check_output(
                [node, browser, report.parent, "verification", "grid · Module answer"], text=True
            )
        )
        assert "regime = Grid View · value = 20,000" in screen["summary"]
        assert "[object Object]" not in screen["receipt"]
        assert SENTENCE in screen["receipt"]

    cfg["verification_rules"]["grid"]["expected"] = {"regime": "Grid View", "value": 25_000}
    YAML().dump(cfg, path)
    verify = ["answers", "verify", path, "--report", report]
    assert "0 extraction calls" in cli(*verify, "--approve-usd", 0)
    assert query("grid")["evidence"]["items"][0]["status"] == "mismatch"
    assert query("grid")["rules"]["a/grid"]["revision"] != block["rules"]["a/grid"]["revision"]
    assert len(prompts) == 2
    monkeypatch.setattr(fact_records, "PROTOCOL", "new-protocol")
    assert "2 extraction calls" in cli(*verify, "--dry-run")


def test_record_error_is_technical_unknown_and_retry_isolated(buyer, monkeypatch):
    _, path, out, prompts = setup(buyer, monkeypatch, broken=True)
    cli("run", "scenarios", path, "--repeats", 1, "--approve-usd", 9)
    report = next(out.glob("routes-*/report.json"))
    saved = json.loads(report.read_text())["verification"]
    assert saved["rows"]
    assert {r["status"] for r in saved["rows"]} == {"technical_unknown"}
    assert all("extracted number" in r["reason"] for r in saved["rows"])
    assert "2 extraction calls" in cli("answers", "verify", path, "--report", report, "--dry-run")
    cli("answers", "verify", path, "--report", report, "--approve-usd", 3)
    for prompt in prompts[-2:]:
        retry = json.loads(prompt.split("\n")[-1])["retry"]
        assert retry["instruction"] == fact_records.RETRY
        assert "extracted number" in retry["validation_error"]


@pytest.mark.parametrize("clipped", [False, True])
def test_recheck_archived_scale_without_reusing_a_clipped_count(buyer, monkeypatch, clipped):
    phrase = "999 million" if clipped else "20 thousand"
    _, path, out, prompts = setup(
        buyer, monkeypatch, broken=clipped, sentence=f"Splunk Grid View supports {phrase} rows."
    )
    with monkeypatch.context() as legacy:
        # Simulate the old grounding check which ignored the scale in either direction.
        legacy.setattr(verification, "decimal_token", lambda token, **kw: Decimal(token[1]))
        cli("run", "scenarios", path, "--repeats", 1, "--approve-usd", 9)
    report = next(out.glob("routes-*/report.json"))
    verify = ["answers", "verify", path, "--report", report]
    original = json.loads(report.read_text())["verification"]["rows"]
    if clipped:
        assert {r["status"] for r in original if r["rule"] == "a/grid"} == {"mismatch"}
        assert "2 extraction calls" in cli(*verify, "--dry-run")
    else:
        assert {r["status"] for r in original} == {"technical_unknown"}
        assert "0 extraction calls" in cli(*verify, "--dry-run")
        cli(*verify, "--approve-usd", 0)
        revised = json.loads(report.read_text())["verification"]["rows"]
        assert {r["status"] for r in revised if r["rule"] == "a/grid"} == {"match"}
        assert "0 extraction calls" in cli(*verify, "--dry-run")
    assert len(prompts) == 2


def test_record_primary_freezes_the_tuple(buyer, monkeypatch):
    cfg, path, out, _ = setup(buyer, monkeypatch)
    cfg["analysis"] = {
        "method": "fixed",
        "repeats": 1,
        "primary_comparisons": [
            {"metric": "verification:grid", "turn": "final", "a": "first", "b": "together"}
        ],
    }
    YAML().dump(cfg, path)
    cli(
        "run",
        "scenarios",
        path,
        "--scenario",
        "first",
        "--scenario",
        "together",
        "--approve-usd",
        10,
    )
    report = next(out.glob("routes-*/report.json"))
    saved = json.loads(report.read_text())
    assert saved["primary"]["comparisons"][0]["arm_a"]["yes"] == 1
    cfg["locale"] = "ru-RU"
    YAML().dump(cfg, path)
    with pytest.raises(ConfigError, match="frozen verification"):
        cli("answers", "verify", path, "--report", report, "--dry-run")
    del cfg["locale"]
    cfg["verification_rules"]["grid"]["by"] = []
    YAML().dump(cfg, path)
    with pytest.raises(ConfigError, match="frozen verification"):
        cli("answers", "verify", path, "--report", report, "--approve-usd", 0)


def test_locale_rechecks_cached_quotes_without_repeating_the_buyer_study(buyer, monkeypatch):
    cfg, path, out, prompts = setup(buyer, monkeypatch)
    cli("run", "scenarios", path, "--repeats", 1, "--approve-usd", 9)
    report = next(out.glob("routes-*/report.json"))
    verify = ["answers", "verify", path, "--report", report]
    original = json.loads(report.read_text())["verification"]
    assert original["rules"]["a/grid"]["normalizer"]["locale"] == "en"
    # "20,000" cannot support 20000 after switching to decimal commas.
    cfg["locale"] = "ru-RU"
    YAML().dump(cfg, path)
    assert "2 extraction calls" in cli(*verify, "--dry-run")
    assert json.loads(report.read_text())["verification"] == original
    cfg["locale"] = "en-GB"
    YAML().dump(cfg, path)
    assert "0 extraction calls" in cli(*verify, "--approve-usd", 0)
    saved = json.loads(cli("report", "verification", report, "--rule", "grid"))
    assert saved["rules"]["a/grid"]["normalizer"]["locale"] == "en-GB"
    assert saved["rules"]["a/grid"]["revision"] != original["rules"]["a/grid"]["revision"]
    assert len(prompts) == 2


def test_record_across_saved_agreement_documents(experiment, monkeypatch):
    args, source, _, _, _ = experiment
    path = args[args.index("--buyer-check") + 1]
    cfg = YAML().load(path)
    cfg["verification_rules"] = {
        "grid": {
            **LIMIT,
            "scope": ["native", "raw", "extracted", "delivered", "filtered", "answer"],
            "source": {**LIMIT["source"], "url": PRICING},
        }
    }
    cfg["models"][0]["verifier"] = "anthropic/claude-sonnet-5-5"
    cfg["verify"] = {"grid": "each_turn"}
    YAML().dump(cfg, path)
    prepare(source, [read(text=SENTENCE), read(text=SENTENCE)])
    command, folder = baseline_command(args, source)
    control = source.parent / "page.txt"
    control.write_text("Another product has a really long description.\n\n" + SENTENCE)
    cli(*command, "--pairs", 1, "--original-page", f"{PRICING}={control}", "--approve-usd", 5)
    report = next(folder.glob("graybox-agreement-*/report.json"))
    seen = []

    def extract(prompt):
        payload = json.loads(prompt.split("\n")[-1])
        assert prompt.startswith(fact_records.INSTRUCTIONS.split("TARGET")[0])
        assert "example.test" not in prompt
        c = claim(regime=part("Grid View"), value=part(20_000, SENTENCE))
        c["subject"] = part("Splunk")
        seen.append(payload["target_answer"])
        return json.dumps({"checks": {"c1": {"claims": [c] if SENTENCE in seen[-1] else []}}})

    install_verifier(monkeypatch, FakeLLM(extract))
    verify = ["answers", "verify", path, "--report", report]
    cli(*verify, "--approve-usd", 3)
    assert seen.count(SENTENCE) == 1
    assert "0 extraction calls" in cli(*verify, "--dry-run")
    grades = json.loads(cli("report", "verification", report, "--rule", "grid", "--limit", 100))[
        "evidence"
    ]["items"]
    checks = {(g["box"], g["scope"]): g for g in grades if g["turn"] == 2}
    assert checks["blackbox", "native"]["status"] == "match"
    assert checks["graybox", "raw"]["status"] == "match"
    assert checks["graybox", "extracted"]["status"] == "match"
    assert checks["graybox", "delivered"]["status"] == "not_stated"
    assert checks["graybox", "filtered"]["status"] == "technical_unknown"
    assert checks["blackbox", "answer"]["status"] == "not_stated"
    assert (
        checks["graybox", "extracted"]["pages"][0]["normalization"][0]["normalized"]
        == LIMIT["expected"]
    )
    results = json.loads(cli("report", "extractor", report, "--url", PRICING, "--turn", 2))
    assert results["summary"]["extracted"]["verification"]["@study/grid"]["recall"] == 1
    assert results["summary"]["delivered"]["verification"]["@study/grid"]["recall"] == 0
    # A renamed rule can reuse the same claims, but the paired report must
    # stop advertising and filtering on the retired metric in every view.
    cfg["verification_rules"]["capacity"] = cfg["verification_rules"].pop("grid")
    cfg["verify"] = {"capacity": "each_turn"}
    YAML().dump(cfg, path)
    cli(*verify, "--approve-usd", 0)
    saved = json.loads(report.read_text())
    assert "verification:capacity" in saved["graybox"]["metrics"]
    assert "verification:grid" not in report.read_text()
    assert "recommended" in saved["graybox"]["metrics"]
    with pytest.raises(ConfigError):
        cli("report", "compare", report, "--metric", "verification:grid")
    monkeypatch.setattr(fact_records, "PROTOCOL", "new-protocol")
    assert "Document verification · 3 calls" in cli(*verify, "--dry-run")
