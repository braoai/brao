# ruff: noqa: F811
"""Scoped rules use the same URL evidence as report sources."""

import json

import pytest
from pydantic import TypeAdapter, ValidationError
from ruamel.yaml import YAML

from brao.calibration.source_events import native_events, source_grade
from brao.config.verification import VerificationRule
from brao.errors import ConfigError
from tests.answer.test_verification import PRICE
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import baseline_command, experiment  # noqa: F401
from tests.runners.test_graybox_actions import prepare, read
from tests.runners.test_page_hypothesis import PRICING
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401

EVENTS = ["source", "requested", "returned", "linked"]
FACTS = ["native", "raw", "extracted", "delivered", "filtered", "answer"]
PAGES = {"type": "sources", "any_of": [PRICING]}


@pytest.mark.parametrize(
    ("spec", "valid", "wrong", "default"),
    [(PAGES, EVENTS, "raw", "linked"), (PRICE, FACTS, "source", "answer")],
)
def test_scope_is_typed_non_empty_and_unique(spec, valid, wrong, default):
    model = TypeAdapter(VerificationRule)
    assert model.validate_python(spec).scope == [default]
    assert model.validate_python({**spec, "scope": valid}).scope == valid
    for invalid in [[], [wrong], [default, default], default, None]:
        with pytest.raises(ValidationError):
            model.validate_python({**spec, "scope": invalid})


def test_positive_partial_event_and_known_absence():
    events = native_events(
        {"actions": [{"kind": "fetch", "url": PRICING}], "complete": {"sources": True}}
    )
    assert [source_grade(events, event, [PRICING])["status"] for event in EVENTS] == [
        "mismatch",
        "match",
        "technical_unknown",
        "technical_unknown",
    ]


def test_source_checks_agree_with_replay_receipts_without_llm(experiment):
    args, source, _, requests, _ = experiment
    path = args[args.index("--buyer-check") + 1]
    config = YAML().load(path)
    config["verification_rules"] = {"pages": {**PAGES, "scope": EVENTS}}
    config["verify"] = {"pages": "each_turn"}
    YAML().dump(config, path)
    prepare(source, [read()])
    command, folder = baseline_command(args, source)
    cli(*command, "--pairs", 1, "--approve-usd", 5)
    report = next(folder.glob("graybox-agreement-*/report.json"))
    assert "0 extraction calls" in cli("answers", "verify", path, "--report", report, "--dry-run")
    grades = json.loads(cli("report", "verification", report, "--rule", "pages"))
    evidence = grades["evidence"]["items"]
    assert len(grades["rules"]) == 4
    second = {(g["box"], g["scope"]): g["status"] for g in evidence if g["turn"] == 2}
    assert second["blackbox", "source"] == second["graybox", "source"] == "match"
    assert second["blackbox", "requested"] == "match"
    assert second["graybox", "requested"] == "technical_unknown"
    assert second["graybox", "returned"] == "match"
    assert second["graybox", "linked"] == "mismatch"
    assert len(requests) == 3


def test_event_normalization_follows_document_version():
    def grade(actual, expected, *, documents):
        events = native_events(
            {"answer_links": [{"url": actual}], "complete": {"answer_links": True}}
        )
        return source_grade(events, "linked", [expected], documents=documents)["status"]

    text = "https://vendor.test/цены"
    encoded = "https://vendor.test/%D1%86%D0%B5%D0%BD%D1%8B"
    custom = "https://vendor.test:8443/pricing"
    assert grade(text, encoded, documents=True) == "match"
    assert grade(text, encoded, documents=False) == "mismatch"
    assert grade(custom, custom, documents=True) == "match"


def _checks(args, stages):
    path = args[args.index("--buyer-check") + 1]
    config = YAML().load(path)
    config["verification_rules"] = {
        "pro": {
            **PRICE,
            "scope": stages,
            "claim": "Pro total for one month",
            "source": {**PRICE["source"], "url": PRICING},
        }
    }
    config["models"][0]["verifier"] = "anthropic/claude-sonnet-5-5"
    config["verify"] = {"pro": "each_turn"}
    YAML().dump(config, path)
    return path


def test_document_verifier_prices_deduplicates_and_preserves_by_read(experiment, monkeypatch):
    from brao.llm.fake import FakeLLM
    from tests.answer.test_verification import claim, label
    from tests.runners.module_studies import install_verifier

    args, source, _, requests, _ = experiment
    path = _checks(args, FACTS[:-1])
    sentence = "Splunk costs USD 40 per month."
    prepare(source, [read(text=sentence), read(text=sentence)])
    command, folder = baseline_command(args, source)
    control = source.parent / "pricing.txt"
    control.write_text("Another product has a really long description.\n\n" + sentence)
    cli(*command, "--pairs", 1, "--original-page", f"{PRICING}={control}", "--approve-usd", 5)
    report = next(folder.glob("graybox-agreement-*/report.json"))
    verify = ["answers", "verify", path, "--report", report]
    prompts = []

    def extract(prompt):
        prompts.append(prompt)
        payload = json.loads(prompt.split("\n")[-1])
        assert payload["document"] is True
        assert payload["checks"] == {"c1": {"module": "price", "claim": "Pro total for one month"}}
        assert "Verified pricing." not in prompt
        claims = (
            [claim(subject=label("Splunk", "Splunk"))]
            if sentence in payload["target_answer"]
            else []
        )
        return json.dumps({"checks": {"c1": {"claims": claims}}})

    install_verifier(monkeypatch, FakeLLM(extract))
    pending = json.loads(cli("report", "extractor", report))["summary"]
    assert pending["extracted"]["verification"]["@study/pro"]["native_unknown"] == 2
    assert "Document verification" in cli(*verify, "--dry-run")
    assert not prompts
    # Older portable reports have no scores. Rebuild them during verification
    # from the saved evidence, without collecting the dialogues again.
    archive = json.loads(report.read_text())
    for dialogue in archive["dialogues"]:
        for turn in dialogue["turns"]:
            del turn["extractor"]
    report.write_text(json.dumps(archive))
    cli(*verify, "--approve-usd", 3)
    assert len(prompts) == 3
    assert "0 extraction calls" in cli(*verify, "--dry-run")
    cli(*verify, "--approve-usd", 0)
    assert len(prompts) == 3
    assert len(requests) == 3
    evidence = json.loads(cli("report", "verification", report, "--rule", "pro", "--limit", 100))[
        "evidence"
    ]["items"]
    checks = {(g["scope"], g["box"]): g for g in evidence if g["turn"] == 2}
    assert checks["raw", "graybox"]["status"] == "match"
    assert checks["native", "blackbox"]["status"] == "match"
    assert checks["delivered", "graybox"]["status"] == "not_stated"
    for box in ("blackbox", "graybox"):
        assert checks["filtered", box]["reason"] == "scope_unavailable"
    assert len(checks["extracted", "graybox"]["pages"]) == 2
    result = json.loads(cli("report", "extractor", report, "--url", PRICING, "--turn", 2))
    for stage, recall in [("extracted", 1), ("delivered", 0)]:
        metric = result["summary"][stage]["verification"]["@study/pro"]
        assert metric["comparable"] == metric["native_matches"] == 2
        assert metric["recall"] == recall
        assert metric["unknown"] == 0


def test_stage_verification_uses_the_right_ab_document(experiment, monkeypatch):
    from brao.llm.fake import FakeLLM
    from tests.runners.module_studies import install_verifier

    args, source, check, _, _ = experiment
    path = _checks(args, ["raw", "extracted", "delivered"])
    prepare(source, [read()])
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    report = next(check.out.glob("graybox-ab-openai-*/report.json"))
    verify = ["answers", "verify", args[2], "--buyer-check", path, "--report", report]
    install_verifier(monkeypatch, FakeLLM(lambda _: json.dumps({"checks": {"c1": {"claims": []}}})))
    cli(*verify, "--approve-usd", 3)
    evidence = json.loads(cli("report", "verification", report, "--rule", "pro"))["evidence"][
        "items"
    ]
    for stage in ("raw", "extracted", "delivered"):
        grades = [r for r in evidence if r["turn"] == 2 and r["scope"] == stage]
        assert {r["arm"] for r in grades} == {"a", "b"}
        assert len({r["pages"][0]["text_sha256"] for r in grades}) == 2
        assert all(r["status"] == "not_stated" for r in grades)
    with pytest.raises(ConfigError, match="Agreement"):
        cli("report", "extractor", report)


def test_document_chunks_cover_end_and_never_treat_partial_as_a_miss():
    from brao.calibration.document_verification import CHUNK, chunks, grade_document

    text = "a" * CHUNK + " hidden claim"
    parts = list(chunks(text))
    assert len(parts) == 2
    assert "hidden claim" in parts[-1][1]
    assert all(text[start : start + len(body)] == body for start, body in parts)
    doc = {"chunks": [{"extraction_key": "one"}, {"extraction_key": "two"}]}
    rule = TypeAdapter(VerificationRule).validate_python(PRICE)
    assert grade_document(rule, doc, {"one": {"claims": []}}, {})["status"] == "technical_unknown"


def test_read_grade_denominator_includes_missing_other_side():
    from brao.calibration.document_verification import grade_index, preservation

    common = {"pair": 1, "turn": 1}

    def record(scope, count):
        return {
            **common,
            "scope": scope,
            "rule": "@study/pro@" + scope,
            "box": "blackbox" if scope == "native" else "graybox",
            "pages": [
                {"url": PRICING, "read_id": str(num), "status": "match"} for num in range(count)
            ],
        }

    grades = grade_index({"verification": {"rows": [record("native", 2), record("delivered", 1)]}})
    rows = [
        {"verification": grades[1, 1, PRICING, "0"], "delivered": {}},
        {"verification": grades[1, 1, PRICING, "1"], "reason": "missing_graybox_read"},
    ]
    result = preservation(rows, "delivered")["@study/pro"]
    assert result["native_matches"] == 2
    assert result["unknown"] == result["preserved"] == 1
    assert preservation(rows, "extracted") is None


def test_identical_reply_keys_do_not_imply_identical_documents():
    from brao.calibration.graybox_verification import attach_grades

    result = {"confidence": 90, "groups": [{"arm": "a"}, {"arm": "b"}]}
    rows = [
        {
            "dialogue_id": id_,
            "rule": "@study/pro@raw",
            "read": "each_answer",
            "scope": "raw",
            "turn": 1,
            "run_key": "shared-answer",
            "status": "technical_unknown",
        }
        for id_ in (0, 1)
    ]
    attach_grades(result, {"rows": rows, "rules": {}})
    contrast = result["verification"]["cases"][0]["variant_vs_original"]
    assert contrast["difference_pp"] is None
    assert contrast["observed_difference_bounds_pp"] == [-100, 100]


def test_document_verifier_rejects_partial_number_and_currency():
    from brao.answer.verification import grounded
    from tests.answer.test_verification import claim

    for wrong in ("USD 140", "USD 40.98", "USDT 40"):
        with pytest.raises(ValueError, match=r"extracted number|cuts through"):
            grounded(
                {"claims": [claim()]},
                {"answer": "Resend costs " + wrong + " per month."},
                ["Resend"],
                document=True,
            )


def test_failed_extraction_retains_raw_page_and_missing_b_never_uses_a():
    from brao.calibration.page_reads import local_pages

    doc = {
        "raw_complete": True,
        "raw_blob": "raw",
        "extracted_blob": "extracted",
        "delivered_blob": "delivered",
    }
    entry = {
        "url": PRICING,
        "status": "empty",
        "arm": "a",
        "http_status": 200,
        "documents": {"original": doc},
    }
    turn = {"a": {"answer_blob": "one"}, "b": {"answer_blob": "one"}, "sources": [entry]}
    (result,) = local_pages(turn, "a", replayed=False)
    assert result["raw_blob"] == "raw"
    assert result["reason"] == "extraction_failed"
    entry.update(arm="b", status="ok", changed=True)
    (result,) = local_pages(turn, "b", replayed=False)
    assert not any(result.get(key) for key in ("raw_blob", "extracted_blob", "delivered_blob"))
    entry.pop("arm")
    entry.update(target=True, action="open_page", eligible=True)
    (result,) = local_pages(turn, "b", replayed=True)
    assert not result.get("raw_blob")


def test_scoped_answer_id_stays_unambiguous():
    from brao.calibration.verification_report import matching_rules

    rules = {key: {"owner": "@study", "name": "pro"} for key in ("@study/pro", "@study/pro@native")}
    assert list(matching_rules(rules, "@study/pro")) == ["@study/pro"]
    assert matching_rules(rules, "pro") == rules
