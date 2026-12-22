# ruff: noqa: F811 (shared pytest fixtures)
"""Verify the program's visible result, independently of the page and the reply."""

import json
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

from brao.calibration import graybox
from brao.calibration.claude_filtered import filtered_output
from brao.calibration.page_reads import claude_documents, native_pages
from brao.llm.fake import FakeLLM
from brao.runners.blackbox.fake import FakeBlackBox
from brao.storage.blobs import BlobStore
from tests.answer.test_verification import PRICE, claim, label
from tests.runners.module_studies import install_verifier, role_config
from tests.runners.test_answer_verification import install_provider
from tests.runners.test_blackbox_anthropic import (
    CALLER,
    CONTAINER,
    FETCH,
    NO_SEARCH,
    PROGRAM,
    READ,
    SEARCH,
    message,
    program_output,
)
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import QUESTIONS, baseline_command, experiment, trace  # noqa: F401
from tests.runners.test_module_scenarios import module_fixture
from tests.runners.test_page_hypothesis import SUPPORT
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401

SENTENCE = "Splunk costs USD 40 per month."
EXCERPT = "Splunk Pro supports 10 domains. PRIVATE-OUTPUT"


def output(text=EXCERPT):
    block = program_output(encrypted=False)
    block["content"]["stdout"] = text
    return block


def native():
    call, result = deepcopy(FETCH)
    call["caller"] = result["caller"] = CALLER
    result["content"]["content"]["source"]["data"] = SENTENCE
    return [{"content": [PROGRAM, call, result]}, {"content": [output()]}]


def read_native(tmp_path, raw, *, override=None):
    blobs = BlobStore.local(tmp_path)
    digest = blobs.put(json.dumps(raw), "application/json").sha256
    pages = native_pages({"native_documents": claude_documents(raw, digest)})
    return filtered_output(blobs, pages[0], native=True, archive=override or digest)


def test_program_across_continuations_and_denied_second_url(tmp_path):
    raw = native()
    raw[0]["content"].extend(
        [
            {**FETCH[0], "id": "other", "caller": CALLER},
            {
                **FETCH[1],
                "tool_use_id": "other",
                "caller": CALLER,
                "content": {
                    "type": "web_fetch_tool_result_error",
                    "error_code": "url_not_in_prior_context",
                },
            },
        ]
    )
    assert read_native(tmp_path, raw).text == EXCERPT
    assert read_native(tmp_path, raw, override="a" * 64).reason == "mismatched_program_trace"
    raw[0]["content"][-1]["content"] = FETCH[1]["content"]
    observed = read_native(tmp_path, raw)
    assert observed.text == EXCERPT
    assert [doc.text for doc in observed.inputs] == [SENTENCE, "page text"]


@pytest.mark.parametrize(
    "change",
    [
        {"returned": False},
        {"returned_chars": 0},
        {"caller": "direct"},
        {"search_in_same_program": True},
        {"processing_error": "reported_json_decode_error"},
        {"output_status": "output_unknown"},
        {"wrong_url": True},
        {"old_error": True},
        {},
    ],
)
def test_graybox_validates_receipt_and_program_even_in_older_archives(tmp_path, change):
    url = "https://www.splunk.com/pricing"
    requested = SUPPORT if change.get("wrong_url") else url
    requested += "?utm_source=test"
    text = (
        f"ERR {requested} Expecting value: line 1 column 1 (char 0)"
        if change.get("old_error")
        else EXCERPT
    )
    page = {
        "url": url,
        "tool_use_id": READ["id"],
        "program_id": PROGRAM["id"],
        "delivered_to": "python",
    }
    raw = [
        {"content": [PROGRAM, {**READ, "input": {"url": requested}}]},
        {"content": [output(text)], "brao_page_reads": [{**page, "status": "ok", **change}]},
    ]
    blobs = BlobStore.local(tmp_path)
    digest = blobs.put(json.dumps(raw), "application/json").sha256
    result = filtered_output(blobs, page, native=False, archive=digest)
    if change:
        assert result.reason
        assert result.text is None
    else:
        assert result.text == EXCERPT


def test_graybox_encrypted_output_preserves_the_reason(tmp_path):
    page = {
        "url": READ["input"]["url"],
        "tool_use_id": READ["id"],
        "program_id": PROGRAM["id"],
        "delivered_to": "python",
    }
    raw = [
        {"content": [PROGRAM, READ]},
        {
            "content": [program_output()],
            "brao_page_reads": [{**page, "status": "ok", "output_status": "output_unknown"}],
        },
    ]
    blobs = BlobStore.local(tmp_path)
    digest = blobs.put(json.dumps(raw), "application/json").sha256
    result = filtered_output(blobs, page, native=False, archive=digest)
    assert result.reason == "encrypted_program_output"
    assert result.text is None


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "no-caller",
        "failed",
        "empty",
        "encrypted",
        "ambiguous",
        "duplicate",
        "search",
        "incomplete",
        "wrong-id",
    ],
)
def test_unobservable_output_is_unknown(tmp_path, case):
    raw = native()
    blocks, results = (turn["content"] for turn in raw)
    if case == "missing":
        results.clear()
    if case == "no-caller":
        blocks[-1].pop("caller")
    if case == "failed":
        results[0]["content"]["return_code"] = 1
    if case == "empty":
        results[0] = output("")
    if case == "encrypted":
        results[0] = program_output()
    if case == "ambiguous":
        results.append(output("other text"))
    if case == "duplicate":
        blocks.append(deepcopy(blocks[-1]))
    if case == "search":
        blocks.append({**SEARCH[0], "caller": CALLER})
    if case == "incomplete":
        blocks.append({**FETCH[0], "caller": CALLER, "id": "unresolved"})
    if case == "wrong-id":
        results[0]["tool_use_id"] = "other"
    result = read_native(tmp_path, raw)
    assert result.reason
    assert result.text is None


def grader(monkeypatch):
    seen = []

    def extract(prompt):
        body = json.loads(prompt.split("\n")[-1])
        assert body["document"]
        seen.append(body["target_answer"])
        claims = [claim(subject=label("Splunk", "Splunk"))] if SENTENCE in seen[-1] else []
        return json.dumps({"checks": {"c1": {"claims": claims}}})

    install_verifier(monkeypatch, FakeLLM(extract))
    return seen


def test_native_cli_reports_lost_fact_with_original_buyer_history(buyer, monkeypatch, tmp_path):
    path, out, _ = buyer
    cfg = module_fixture(path)
    cfg["models"] = [role_config("anthropic")]
    cfg["verification_rules"]["price"] = {
        **PRICE,
        "scope": ["native", "filtered"],
        "source": {**PRICE["source"], "url": FETCH[0]["input"]["url"]},
    }
    YAML().dump(cfg, path)
    calls = install_provider(monkeypatch)
    run = FakeBlackBox.run

    async def with_page(self, *args, **kwargs):
        result = await run(self, *args, **kwargs)
        result.raw = native()
        return result

    monkeypatch.setattr(FakeBlackBox, "run", with_page)
    seen = grader(monkeypatch)
    cli("run", "scenarios", path, "--scenario", "grouped", "--repeats", 1, "--approve-usd", 5)
    report = next(out.glob("routes-*/report.json"))
    evidence = json.loads(cli("report", "verification", report, "--rule", "price"))["evidence"][
        "items"
    ]
    assert {r["scope"]: r["status"] for r in evidence} == {
        "native": "match",
        "filtered": "not_stated",
    }
    assert set(seen) == {EXCERPT, SENTENCE}
    saved_calls = len(calls)
    assert "0 extraction calls" in cli("answers", "verify", path, "--report", report, "--dry-run")
    assert len(calls) == saved_calls
    assert len(seen) == 2
    assert "PRIVATE-OUTPUT" not in report.read_text()
    assert "PRIVATE-OUTPUT" not in (report.parent / "funnel.html").read_text()

    # A/B top-ups and the original Native pilot have separate ledgers. Reuse
    # observations only when the exact document and verifier request match.
    from dataclasses import replace

    from brao.calibration.answer_verification import VerificationPlan, rules_for
    from brao.calibration.brief_study import load_briefs

    settings, pilot = load_briefs(path, routing_templates=True)
    original = json.loads(report.read_text())
    page_config = pilot.cal.model_copy(
        update={
            "experiment": pilot.cal.experiment.model_copy(update={"name": "page-test"}),
            "storage": pilot.cal.storage.model_copy(update={"url": "sqlite:///other.db"}),
        }
    )
    page_study = replace(pilot, calibration=replace(pilot.calibration, model=page_config))
    original["study"] = "page-test"
    plan = VerificationPlan(
        original,
        page_study,
        rules_for(settings, set(settings.modules)),
        BlobStore.local(tmp_path / "empty"),
        buyer_study=pilot,
    )
    assert plan.reuse_buyer_claims(pilot) == 2
    assert {r["scope"]: r["status"] for r in plan.report()["rows"]} == {
        "native": "match",
        "filtered": "not_stated",
    }


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
def test_program_ids_are_scoped_to_the_saved_graybox_answer(experiment, monkeypatch):
    args, source, check, _, _ = experiment
    path = args[args.index("--buyer-check") + 1]
    cfg = YAML().load(path)
    cfg["verification_rules"] = {
        "pro": {**PRICE, "scope": ["filtered"], "source": {**PRICE["source"], "url": SUPPORT}}
    }
    cfg["verify"] = {"pro": "each_turn"}
    YAML().dump(cfg, path)
    report = json.loads(source.read_text())
    report["web"] = dict.fromkeys(report["web"], trace([SUPPORT]))
    source.write_text(json.dumps(report))
    outputs = iter([EXCERPT, EXCERPT, SENTENCE])

    async def respond(**kwargs):
        last = kwargs["messages"][-1]["content"]
        if isinstance(last, list):
            return message(
                [output(next(outputs)), {"type": "text", "text": "Splunk."}], usage=NO_SEARCH
            )
        if last == QUESTIONS[1]:
            return message(
                [
                    SEARCH[0],
                    {**SEARCH[1], "content": [{**SEARCH[1]["content"][0], "url": SUPPORT}]},
                    PROGRAM,
                    {**READ, "name": "web_fetch", "input": {"url": SUPPORT}},
                ],
                "tool_use",
                container=CONTAINER,
                usage={
                    **NO_SEARCH,
                    "server_tool_use": {"web_search_requests": 1, "web_fetch_requests": 0},
                },
            )
        return message([{"type": "text", "text": "Elastic."}], usage=NO_SEARCH)

    @asynccontextmanager
    async def client(*args, **kwargs):
        async def lookup(model):
            return SimpleNamespace(max_tokens=13000)

        yield SimpleNamespace(
            messages=SimpleNamespace(create=respond), models=SimpleNamespace(retrieve=lookup)
        )

    monkeypatch.setattr(graybox, "anthropic_client", client)
    command, folder = baseline_command(args, source)
    seen = grader(monkeypatch)
    original = source.parent / "claude-original.txt"
    original.write_text("Test page.")
    cli(*command, "--pairs", 1, "--original-page", f"{SUPPORT}={original}", "--approve-usd", 5)
    agreement = next(folder.glob("graybox-agreement-anthropic-*/report.json"))
    cli(*args, "--pairs", 1, "--approve-usd", 5)
    ab = next(check.out.glob("graybox-ab-anthropic-*/report.json"))
    for saved, study, extra, side, expected in [
        (agreement, path, [], "box", {"blackbox": "technical_unknown", "graybox": "not_stated"}),
        (ab, args[2], ["--buyer-check", path], "arm", {"a": "not_stated", "b": "match"}),
    ]:
        verify = ["answers", "verify", study, *extra, "--report", saved]
        assert "program output" in cli(*verify, "--dry-run")
        cli(*verify, "--approve-usd", 3)
        grades = json.loads(cli("report", "verification", saved, "--rule", "pro"))
        actual = {r[side]: r["status"] for r in grades["evidence"]["items"] if r["turn"] == 2}
        assert actual == expected
        assert "0 extraction calls" in cli(*verify, "--dry-run")
        assert "PRIVATE-OUTPUT" not in saved.read_text()
    assert set(seen) == {EXCERPT, SENTENCE}

    # A derived Agreement keeps A's program trace under its original A/B phase.
    derived = source.parent / "from-ab"
    cli(
        "report",
        "agreement",
        ab,
        "--native-report",
        source,
        "--out",
        derived,
        "--ab-study",
        args[2],
        "--buyer-check",
        path,
    )
    recovered = json.loads(cli("report", "verification", derived, "--rule", "pro"))
    assert {r["box"]: r["status"] for r in recovered["evidence"]["items"] if r["turn"] == 2} == {
        "blackbox": "technical_unknown",
        "graybox": "not_stated",
    }


def add_page(raw, url, text):
    call, result = deepcopy(raw[0]["content"][1:3])
    call.update(id="other", input={"url": url})
    result["tool_use_id"] = call["id"]
    result["content"]["url"] = url
    result["content"]["content"]["source"]["data"] = text
    raw[0]["content"].extend([call, result])


@pytest.mark.parametrize(
    ("first", "second", "attribution", "status", "urls"),
    [
        (SENTENCE, "Other document", "unique", "match", [0]),
        ("Other document", SENTENCE, "unique", "technical_unknown", [1]),
        (SENTENCE, SENTENCE, "multiple", "match", [0, 1]),
        ("First", "Second", "none", "technical_unknown", []),
    ],
)
def test_filtered_pairs_pages_per_program_and_reuses_paid_claims(
    buyer, monkeypatch, first, second, attribution, status, urls
):
    path, out, _ = buyer
    cfg = module_fixture(path)
    cfg["models"] = [role_config("anthropic")]
    addresses = [FETCH[0]["input"]["url"], "https://www.splunk.com/other"]
    cfg["verification_rules"]["price"] = {
        **PRICE,
        "scope": ["native"],
        "source": {**PRICE["source"], "url": addresses[0]},
    }
    YAML().dump(cfg, path)
    install_provider(monkeypatch)
    run = FakeBlackBox.run

    async def with_page(self, *args, **kwargs):
        result = await run(self, *args, **kwargs)
        raw = native()
        raw[0]["content"][2]["content"]["content"]["source"]["data"] = first
        add_page(raw, addresses[1], second)
        raw[-1]["content"] = [output(SENTENCE + " PRIVATE-OUTPUT")]
        result.raw = raw
        return result

    monkeypatch.setattr(FakeBlackBox, "run", with_page)
    seen = grader(monkeypatch)
    cli("run", "scenarios", path, "--scenario", "grouped", "--repeats", 1, "--approve-usd", 5)
    assert seen == [first]
    report = next(out.glob("routes-*/report.json"))
    cfg["verification_rules"]["price"]["scope"] = ["native", "filtered"]
    YAML().dump(cfg, path)
    verify = ["answers", "verify", path, "--report", report]
    count = 1 if first == second else 2
    assert f"{count} extraction calls" in cli(*verify, "--dry-run")
    cli(*verify, "--approve-usd", 5)
    assert seen.count(first) == 1
    assert "0 extraction calls" in cli(*verify, "--dry-run")
    evidence = json.loads(cli("report", "verification", report, "--rule", "price"))["evidence"][
        "items"
    ]
    [row] = [item for item in evidence if item["scope"] == "filtered"]
    [page] = row["pages"]
    assert row["status"] == status
    assert page["output_status"] == "match"
    assert page["attribution"] == attribution
    assert page["matching_urls"] == sorted(addresses[i] for i in urls)
    assert page["input_count"] == 2
    assert "PRIVATE-OUTPUT" not in report.read_text()
    assert "_program_inputs" not in report.read_text()


def test_filtered_client_reads_only_the_delivered_fragment_from_the_right_arm(tmp_path):
    blobs = BlobStore.local(tmp_path)
    url = READ["input"]["url"]
    other = "https://www.splunk.com/other"
    page = {
        "url": url,
        "tool_use_id": READ["id"],
        "program_id": PROGRAM["id"],
        "delivered_to": "python",
    }
    read = {
        **page,
        "status": "ok",
        "arm": "b",
        "changed": True,
        "original_fragment_blob": blobs.put("Never use this", "text/plain").sha256,
        "variant_fragment_blob": blobs.put("Edited", "text/plain").sha256,
    }
    other_read = {
        **page,
        "url": other,
        "tool_use_id": "two",
        "status": "ok",
        "arm": "b",
        "original_fragment_blob": blobs.put("Other", "text/plain").sha256,
    }
    fetch = {**READ, "name": "web_fetch"}
    raw = [
        {"content": [PROGRAM, fetch, {**fetch, "id": "two", "input": {"url": other}}]},
        {"content": [output()], "brao_page_reads": [read, other_read]},
    ]

    def check():
        digest = blobs.put(json.dumps(raw), "application/json").sha256
        return filtered_output(blobs, page, native=False, archive=digest)

    observed = check()
    assert [p.text for p in observed.inputs] == ["Edited", "Other"]
    raw[-1]["content"] = [output(f"Edited\nERR {other} Expecting value: line 1 column 1 (char 0)")]
    assert [p.text for p in check().inputs] == ["Edited"]
    other_read["processing_error"] = "reported_json_decode_error"
    assert [p.text for p in check().inputs] == ["Edited"]
    digest = blobs.put(json.dumps(raw), "application/json").sha256
    assert (
        filtered_output(blobs, other_read, native=False, archive=digest).reason == "program_failed"
    )
    del other_read["processing_error"]
    raw[-1]["content"] = [output()]
    read.pop("variant_fragment_blob")
    assert check().inputs[0].text is None
    other_read["original_fragment_blob"] = "0" * 64
    assert check().inputs[1].text is None


def test_filtered_rate_matches_an_equivalent_price_per_unit():
    from brao.calibration.document_verification import grade_document
    from brao.config.verification import PriceRule

    rule = PriceRule.model_validate(
        {
            **PRICE,
            "scope": ["filtered"],
            "expected": {
                "amount": "0.90",
                "currency": "USD",
                "per": {"value": 1000, "unit": "email"},
            },
        }
    )

    def doc(index):
        return {"url": f"https://example.test/{index}", "chunks": [{"extraction_key": str(index)}]}

    def rate(value, basis):
        return dict(
            claim(value=value),
            period=None,
            per={**label(basis, f"per {basis} emails"), "unit": "email"},
        )

    page = {
        **doc(0),
        "_program_inputs": [{**doc(1), "selected": True}, {**doc(2), "selected": False}],
    }
    jobs = {
        "0": {"claims": [rate("0.0009", "1")]},
        "1": {"claims": [rate("0.90", "1000")]},
        "2": {"claims": [rate("0.90", "1")]},
    }
    result = grade_document(rule, page, jobs, {})
    assert result["status"] == "match"
    assert result["matching_urls"] == [doc(1)["url"]]


def test_filtered_typed_identity_requires_every_field_on_one_page():
    from brao.calibration.document_verification import grade_document
    from tests.answer.test_fact_records import RULE, part
    from tests.answer.test_fact_records import claim as fact

    rule = RULE.model_copy(update={"scope": ["filtered"]})

    def observed(view, value):
        return fact(regime=part(view) if view else None, value=part(value) if value else None)

    def doc(index):
        return {"url": f"https://example.test/{index}", "chunks": [{"extraction_key": str(index)}]}

    page = {
        **doc(0),
        "_program_inputs": [{**doc(1), "selected": True}, {**doc(2), "selected": False}],
    }

    def verify(left, right, stdout):
        jobs = {"0": {"claims": [stdout]}, "1": {"claims": left}}
        if right is not None:
            jobs["2"] = {"claims": right}
        return grade_document(rule, page, jobs, {})

    correct = observed("Grid View", "20000")
    different = observed("Table View", "20000")
    wrong = observed("Grid View", "30000")
    result = verify([different], [wrong], correct)
    assert result["attribution"] == "none"
    assert result["matching_urls"] == []
    result = verify([observed("grid view", "20,000")], [different], correct)
    assert result["attribution"] == "unique"
    assert result["status"] == "match"
    result = verify([observed(None, "20000")], [observed("Grid View", None)], correct)
    assert result["attribution"] == "unknown"
    assert result["matching_urls"] == []
    result = verify([wrong], None, wrong)
    assert result["status"] == "mismatch"
    assert result["attribution"] == "unknown"
    assert result["matching_urls"] == [doc(1)["url"]]
    result = verify([correct], [correct], wrong)
    assert result["attribution"] == "none"
    assert result["output_status"] == "mismatch"
    assert result["status"] == "technical_unknown"
    assert "claims" not in str(result)
