"""Public page audits with a local HTTP transport and a priced verifier double."""

import json

import httpx2
import pytest
from ruamel.yaml import YAML
from tests.answer.test_verification import PRICE, claim, label
from tests.runners.module_studies import install_verifier, role_config
from tests.runners.test_buyer_modes import buyer  # noqa: F401

from brao.cli import main
from brao.config.briefs import BriefStudy
from brao.config.loader import validate_path
from brao.errors import ExitCode
from brao.llm.fake import FakeLLM
from brao.storage import storage_paths
from brao.web import commands
from brao.web.fetch import Fetcher
from brao.web.http import PublicHTTP

HTML = "https://example.test/prices"
MD = HTML + ".md"
SENTENCE = "Splunk costs USD 40 per month."
METADATA_HTML = (
    f'<html><head><title>Terms</title><meta name="description" content="{SENTENCE}">'
    '<meta name="private" content="Unrelated private value"></head>'
    "<body><main><p>Our current price list is available to all customers.</p></main></body></html>"
)


@pytest.fixture
def audit(buyer, monkeypatch):  # noqa: F811
    path, _, calls = buyer
    data = YAML().load(path)
    data["models"] = [role_config("openai")]
    data["budget"]["confirm_above_usd"] = 0
    data["verification_rules"] = {
        "price": {**PRICE, "claim": "Pro monthly price"},
        "cited": {"type": "sources", "any_of": [HTML]},
    }
    data["audit"] = [
        {"urls": [HTML, MD], "verify": ["price"]},
        {"urls": [HTML], "verify": ["price"]},
    ]
    YAML().dump(data, path)
    prompts, fetched = [], []

    async def resolve(_host, _port):
        return ["8.8.8.8"]

    def respond(request):
        fetched.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx2.Response(200, text="User-agent: *\nDisallow: /blocked\n")
        if request.url.path == "/metadata":
            return httpx2.Response(200, headers={"content-type": "text/html"}, text=METADATA_HTML)
        if request.url.path == "/missing":
            return httpx2.Response(404, text=SENTENCE)
        if request.url.path == "/partial":
            return httpx2.Response(206, text=SENTENCE)
        if request.url.path.endswith(".md"):
            return httpx2.Response(
                200, headers={"content-type": "text/markdown"}, text="# Rates\n\n" + SENTENCE
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/html"},
            text='<html><head><link rel="alternate" href="/other.md"></head><body><main>'
            + "<p>Public monthly plans and product comparison for larger teams.</p>"
            + f"<p hidden>{SENTENCE}</p></main></body></html>",
        )

    def fetcher(config, blobs, **kwargs):
        http = PublicHTTP(
            user_agent=config.user_agent,
            resolver=resolve,
            transport=httpx2.MockTransport(respond),
            per_domain_rps=10000,
        )
        return Fetcher(config, blobs, http=http, **kwargs)

    def extract(prompt):
        payload = json.loads(prompt.split("\n")[-1])
        prompts.append(payload)
        assert payload["document"] is True
        assert payload["checks"] == {"c1": {"module": "price", "claim": "Pro monthly price"}}
        assert "Verified pricing." not in prompt
        claims = (
            [claim(subject=label("Splunk", "Splunk"))]
            if SENTENCE in payload["target_answer"]
            else []
        )
        return json.dumps({"checks": {"c1": {"claims": claims}}})

    monkeypatch.setattr(commands, "Fetcher", fetcher)
    install_verifier(monkeypatch, FakeLLM(extract))
    monkeypatch.setenv("BRAO_DEBUG", "1")
    yield path, prompts, fetched
    assert not any(calls.values())


def _grades(page):
    return {row["scope"]: row["status"] for row in page["verification"]["rows"]}


def test_group_preview_pricing_grading_and_regrading(audit, tmp_path, capsys, monkeypatch):
    path, prompts, fetched = audit
    out = tmp_path / "results.json"
    out.write_text("unchanged")
    cmd = ["web", "audit", str(path), "--out", str(out), "--page-chars", "7"]
    report = validate_path(path)
    paths = storage_paths(report.files[report.path])
    with monkeypatch.context() as context:
        context.delenv("GEMINI_API_KEY")
        assert main([*cmd, "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "5 extraction calls" in output
    assert "preview · pending" in output
    assert not paths.db.exists()
    assert not paths.blobs.exists()
    assert fetched == ["/robots.txt", "/prices", "/prices.md"]
    assert not prompts
    assert out.read_text() == "unchanged"
    assert main(cmd) == ExitCode.CHECKPOINT
    assert not prompts
    assert out.read_text() == "unchanged"
    assert main([*cmd, "--approve-usd", "1"]) == 0
    html, md = json.loads(out.read_text())["pages"]
    assert _grades(html) == {"raw": "match", "extracted": "not_stated", "preview": "not_stated"}
    assert _grades(md) == {"raw": "match", "extracted": "match", "preview": "not_stated"}
    assert md["requested_url"] == MD
    assert md["verification"]["rules"]["price"]["source"]["url"] == HTML
    assert md["verification"]["rows"][0]["claims"][0]["numbers"][0]["quote"] == "40"
    assert len(prompts) == 5
    cfg = YAML().load(path)
    cfg["verification_rules"]["price"]["expected"]["amount"] = 99
    YAML().dump(cfg, path)
    capsys.readouterr()
    assert main([*cmd, "--dry-run"]) == 0
    assert "0 extraction calls" in capsys.readouterr().out
    assert main([*cmd, "--approve-usd", "0"]) == 0
    assert len(prompts) == 5
    _, md = json.loads(out.read_text())["pages"]
    assert _grades(md)["extracted"] == "mismatch"


def test_select_one_declared_page_or_one_unbound_rule(audit, tmp_path):
    path, prompts, fetched = audit
    out = tmp_path / "page.json"
    cmd = ["web", "audit", str(path), "--approve-usd", "1", "--out", str(out)]
    assert main([*cmd, MD]) == 0
    assert fetched == ["/robots.txt", "/prices.md"]
    assert len(prompts) == 1
    assert _grades(json.loads(out.read_text())) == {"raw": "match", "extracted": "match"}
    cfg = YAML().load(path)
    cfg.pop("audit")
    YAML().dump(cfg, path)
    assert main([*cmd, MD]) == 0
    assert "verification" not in json.loads(out.read_text())
    assert main([*cmd, MD, "--verify"]) == ExitCode.CONFIG_ERROR
    assert main([*cmd, MD, "--rule", "price"]) == 0
    assert len(prompts) == 1
    assert main([*cmd, HTML, "--verify"]) == 0
    assert len(prompts) == 3
    assert main(cmd) == ExitCode.CONFIG_ERROR


@pytest.mark.parametrize("route", ["blocked", "missing", "partial"])
def test_failed_fetch_cannot_produce_a_negative_fact_grade(audit, tmp_path, route):
    path, prompts, fetched = audit
    out = tmp_path / "page.json"
    url = f"https://example.test/{route}"
    assert main(["web", "audit", str(path), url, "--rule", "price", "--out", str(out)]) == 0
    assert not prompts
    if route == "blocked":
        assert fetched == ["/robots.txt"]
    data = json.loads(out.read_text())
    assert _grades(data) == {"raw": "technical_unknown", "extracted": "technical_unknown"}
    assert all(row.get("reason") for row in data["verification"]["rows"])


def test_yaml_and_cli_reject_invalid_bindings_before_http(audit):
    path, prompts, fetched = audit
    cfg = YAML().load(path)
    cmd = ["web", "audit", str(path), "--dry-run"]
    for rule in ["cited", "absent"]:
        assert main([*cmd, HTML, "--rule", rule]) == ExitCode.CONFIG_ERROR
    for urls, names in [
        ([], ["price"]),
        ([HTML, HTML + "#top"], ["price"]),
        ([HTML], []),
        ([HTML], ["cited"]),
        ([HTML], ["absent"]),
        (["https://user@example.com/"], ["price"]),
    ]:
        cfg["audit"] = [{"urls": urls, "verify": names}]
        YAML().dump(cfg, path)
        assert main(cmd) == ExitCode.CONFIG_ERROR
    assert not prompts
    assert not fetched
    cfg.pop("audit")
    assert "audit" not in BriefStudy.model_validate(cfg).model_dump(mode="json")


def test_mixed_rule_shapes_and_filtered_groups(audit, tmp_path, monkeypatch):
    from tests.answer.test_fact_records import claim as record_claim
    from tests.answer.test_fact_records import part

    path, prompts, fetched = audit
    cfg = YAML().load(path)
    cfg["verification_rules"].update(
        {
            "cost": {
                "type": "factual",
                "scope": ["filtered"],
                "claim": "Monthly price in USD",
                "source": PRICE["source"],
                "schema": {"amount": {"type": "integer"}},
                "expected": {"amount": 40},
            },
            "terms": {
                "type": "factual",
                "source": PRICE["source"],
                "fields": {
                    "automatic_renewal": {"type": "boolean", "const": True},
                    "trial_days": {"type": "integer", "const": 30},
                },
            },
        }
    )
    cfg["audit"].extend(
        [
            {"urls": [MD], "verify": ["cost"]},
            {"urls": [MD], "verify": ["terms"]},
        ]
    )
    YAML().dump(cfg, path)

    def extract(prompt):
        payload = json.loads(prompt.split("\n")[-1])
        prompts.append(payload)
        checks = {}
        for key, request in payload["checks"].items():
            assert "expected" not in request
            if request["module"] == "record":
                record = record_claim(amount=part(40, SENTENCE))
                record["subject"] = part("Splunk")
                checks[key] = {"claims": [record]}
            else:
                checks[key] = {"claims": []}
        return json.dumps({"checks": checks})

    install_verifier(monkeypatch, FakeLLM(extract))
    out = tmp_path / "filtered-groups.json"
    assert (
        main(
            [
                "web",
                "audit",
                str(path),
                "--rule",
                "cost",
                "--rule",
                "terms",
                "--out",
                str(out),
                "--approve-usd",
                "1",
            ]
        )
        == 0
    )
    assert fetched == ["/robots.txt", "/prices.md"]
    assert len(prompts) == 2
    checks = json.loads(out.read_text())["verification"]
    assert set(checks["rules"]) == {"cost", "terms/automatic_renewal", "terms/trial_days"}
    assert len(checks["rows"]) == 6
    for row in checks["rows"]:
        assert row["scope"] in ("raw", "extracted")
        if row["rule"] == "cost":
            assert row["status"] == "match"
            assert row["claims"][0]["fields"]["amount"]["quote"] == SENTENCE
        else:
            assert row["status"] == "not_stated"


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_audit_and_fresh_graybox_extract_the_same_page(audit, tmp_path, provider):
    from brao.calibration.brief_study import load_briefs
    from brao.calibration.graybox import _reader_design
    from brao.calibration.graybox_documents import prepare_documents
    from brao.config.hashing import sha256_hex

    path, prompts, fetched = audit
    cfg = YAML().load(path)
    cfg["models"] = [role_config(provider)]
    url = "https://example.test/metadata"
    cfg["audit"] = [{"urls": [url], "verify": ["price"]}]
    YAML().dump(cfg, path)
    out = tmp_path / "page.json"
    other_provider = "anthropic" if provider == "openai" else "openai"
    unbound = ["web", "audit", str(path), HTML, "--provider", other_provider, "--dry-run"]
    assert main(unbound) == ExitCode.CONFIG_ERROR
    assert not fetched
    assert (
        main(
            [
                "web",
                "audit",
                str(path),
                url,
                "--page-chars",
                "30",
                "--approve-usd",
                "1",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    data = json.loads(out.read_text())
    _, study = load_briefs(path, routing_templates=True)
    reader = _reader_design(study.cal.provider(provider))
    # Compare against an independently prepared original for the current reader.
    original = prepare_documents(
        {url: METADATA_HTML},
        {},
        {url: "text/html"},
        10000,
        claude_metadata="html_metadata" in reader["documents"],
    )[url]["original"]
    assert data["document"]["extracted_blob"] == original.metadata()["extracted_sha256"]
    assert data["extractor_version"] == original.metadata()["extractor"]
    assert data["extraction_provider"] == provider
    expected = "match" if provider == "anthropic" else "not_stated"
    assert data["text_blob"] == sha256_hex(original.extracted[:30])
    assert _grades(data) == {"raw": "match", "extracted": expected, "preview": "not_stated"}
    assert "Unrelated private value" not in original.extracted
    assert fetched == ["/robots.txt", "/metadata"]
    assert len(prompts) == 3


def test_free_probe_selects_profile_without_charging_and_bound_url_needs_one(audit, tmp_path):
    path, prompts, fetched = audit
    cfg = YAML().load(path)
    cfg["models"].append(role_config("anthropic"))
    YAML().dump(cfg, path)
    out = tmp_path / "probe.json"
    cmd = ["web", "audit", str(path), "--out", str(out)]
    assert main([*cmd, HTML]) == ExitCode.CONFIG_ERROR
    assert not fetched
    for provider in [None, "openai", "anthropic"]:
        profile = ["--provider", provider] if provider else []
        assert main([*cmd, "https://example.test/metadata", *profile]) == 0
        data = json.loads(out.read_text())
        assert data["extraction_provider"] == provider
        assert ("head-text" in data["extractor_version"]) == (provider == "anthropic")
        assert "verification" not in data
    assert not prompts
