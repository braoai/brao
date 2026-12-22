"""Seller intake and fact discovery through the real public CLI, offline."""

import json

import pytest
from pydantic import ValidationError

from brao.budget.pricing import Usage
from brao.calibration import fact_research as agent
from brao.calibration.company import page_edit
from brao.calibration.company_check import load_check
from brao.calibration.fact_documents import document_text, local_text
from brao.calibration.fact_sheets import read_sheet, read_yaml
from brao.config.facts import FactSheet
from brao.config.hashing import sha256_hex
from brao.errors import BudgetCapReached, ConfigError
from brao.llm.base import Completion
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.web.fetch import FetchResult
from brao.web.search import Hit, SearchResult
from tests.runners.conftest import edit
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401

MODEL = "gemini/gemini-3.8-flash"
URL = "https://example.org/manual"
DOC = "Editions\nPro is available in the EU.\nVersion 4 includes guided setup."
PUBLIC = "Deployment\nData export is restricted to the Pro plan."


def seller_intake(tmp_path):
    path = tmp_path / "seller.yml"
    path.write_text("""vendor: splunk_es
facts:
  - id: export
    statement: Every plan includes data export.
  - id: private_setup
    statement: Private seller term QUARTZ.
    scope: {plan: Enterprise}
""")
    return path


def test_native_or_yaml_intake_to_page_edit_without_research(check_path, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.delenv("GEMINI_API_KEY")
    draft, approved = tmp_path / "draft.yml", tmp_path / "confirmed.yml"
    intake = seller_intake(tmp_path)
    cli("check", "facts", "init", check_path, "--intake", intake, "--out", draft)
    sheet = read_sheet(draft, "splunk_es")
    assert sheet.sources[0].origin == "seller"
    assert sheet.facts[0].evidence[0].source == f"{intake.resolve()}#facts[1]"
    assert all(f.requirement is None for f in sheet.facts)
    cli(
        "check",
        "facts",
        "confirm",
        check_path,
        draft,
        "--by",
        "Ana",
        "--accept",
        "private_setup",
        "--out",
        approved,
    )
    confirmed = read_sheet(approved, sheet.vendor)
    assert confirmed.status == "confirmed"
    assert [f.id for f in confirmed.facts] == ["private_setup"]
    edit(check_path, "./evidence.yaml", str(approved))
    assert "Enterprise" in page_edit(load_check(check_path), "private_setup").statement
    data = read_yaml(approved)
    data["facts"][0]["statement"] = "Different claim."
    with pytest.raises(ValidationError, match="reviewed content changed"):
        FactSheet.model_validate(data)
    with pytest.raises(ConfigError, match="already exists"):
        cli("check", "facts", "init", check_path, "--out", approved)
    intake.write_text("vendor: another_company\nfacts: [Example]")
    with pytest.raises(ConfigError, match="expected splunk_es"):
        cli(
            "check",
            "facts",
            "init",
            check_path,
            "--intake",
            intake,
            "--out",
            tmp_path / "other.yml",
        )


class Services:
    def __init__(self, monkeypatch):
        self.prompts = []
        self.fetched = []
        self.searched = []
        self.malformed = False
        monkeypatch.setattr(agent, "make_llm", lambda *a, **kw: self)
        monkeypatch.setattr(agent, "Fetcher", lambda *a, **kw: self)
        monkeypatch.setattr(agent.SearchClient, "search", self.search)

    async def complete(self, prompt, *, model, max_tokens):
        self.prompts.append(prompt)
        if prompt.startswith("Plan"):
            assert "QUARTZ" not in prompt
            assert "Every plan includes data export." not in prompt
            result = {"queries": ["Splunk product editions"]}
        else:
            assert "QUARTZ" in prompt
            result = {
                "findings": [
                    {
                        "status": "supported",
                        "statement": "Provides guided setup.",
                        "scope": {"version": "4"},
                        "quotes": [{"source": 1, "quote": "Version 4 includes guided setup."}],
                    },
                    {
                        "status": "conflict",
                        "existing_id": "export",
                        "statement": "Export depends on the plan.",
                        "reason": "The manual restricts export.",
                        "quotes": [
                            {"source": 2, "quote": "Data export is restricted to the Pro plan."}
                        ],
                    },
                    {
                        "status": "supported",
                        "statement": "Has an unlimited warranty.",
                        "quotes": [{"source": 2, "quote": "unlimited warranty"}],
                    },
                ]
            }
        return Completion(
            "bad" if self.malformed and not prompt.startswith("Plan") else json.dumps(result),
            model,
            (Usage("llm", "google", model, input_tokens=100, output_tokens=60),),
        )

    async def search(self, request):
        self.searched.append(request.query)
        return SearchResult(
            request, status="ok", hits=[Hit(URL, "Manual", "unlimited warranty", 1)], units=1
        )

    async def fetch(self, url, **kwargs):
        self.fetched.append(url)
        return FetchResult(url, url, status="ok", text=PUBLIC, truncated=True)

    async def close(self):
        pass


def test_source_conflicts_and_resume(check_path, tmp_path, monkeypatch):  # noqa: F811
    services = Services(monkeypatch)
    draft, researched, approved = (
        tmp_path / n for n in ("draft.yml", "research.yml", "selected.yml")
    )
    cli("check", "facts", "init", check_path, "--intake", seller_intake(tmp_path), "--out", draft)
    file = tmp_path / "manual.md"
    file.write_text(DOC)
    args = (
        "check",
        "facts",
        "discover",
        check_path,
        "--draft",
        draft,
        "--source",
        file,
        "--model",
        MODEL,
        "--engine",
        "brave",
        "--out",
        researched,
    )
    preview = cli(*args, "--dry-run")
    assert "up to 3 searches" in preview
    assert not researched.exists()
    assert not services.prompts
    assert not services.searched
    assert not services.fetched
    with pytest.raises(BudgetCapReached, match="invocation cap"):
        cli(*args, "--approve-usd", "0")
    assert not services.prompts
    services.malformed = True
    with pytest.raises(ConfigError, match="invalid Findings"):
        cli(*args)
    assert not researched.exists()
    services.malformed = False
    assert "2 unresolved" in cli(*args)
    assert len(services.searched) == 1
    assert services.fetched == [URL]
    assert len(services.prompts) == 3  # one plan, the failed extraction, the successful retry
    sheet = read_sheet(researched, "splunk_es")
    assert sheet.status == "draft"
    assert read_sheet(draft, "splunk_es").facts[0].id == "export"
    assert [f.origin for f in sheet.facts] == ["seller", "research"]
    assert "export" not in [f.id for f in sheet.facts]
    assert sheet.sources[-1].truncated
    assert sheet.sources[-1].origin == "search"
    assert [e.source for e in sheet.unresolved[0].evidence] == [sheet.sources[0].source, URL]
    assert not sheet.unresolved[1].evidence
    found = sheet.facts[1]
    assert found.evidence[0].snapshot == sha256_hex(DOC)
    assert found.evidence[0].line_start == found.evidence[0].line_end == 3
    assert found.scope.version == "4"
    assert found.requirement is None
    with pytest.raises(ConfigError, match="unknown or unresolved"):
        cli(
            "check",
            "facts",
            "confirm",
            check_path,
            researched,
            "--accept",
            "export",
            "--by",
            "Ana",
            "--out",
            approved,
        )
    file.write_text("Source updated after research.")
    cli(
        "check",
        "facts",
        "confirm",
        check_path,
        researched,
        "--accept",
        found.id,
        "--by",
        "Ana",
        "--out",
        approved,
    )
    assert read_sheet(approved, sheet.vendor).facts[0].id == found.id
    blobs = storage_paths(load_check(check_path).study.calibration).blobs
    (blobs / BlobStore.relpath(found.evidence[0].snapshot)).unlink()
    with pytest.raises(ConfigError, match="cannot verify"):
        cli(
            "check",
            "facts",
            "confirm",
            check_path,
            researched,
            "--by",
            "Ana",
            "--out",
            tmp_path / "lost.yml",
        )


def test_local_only_discovery_never_searches(check_path, tmp_path, monkeypatch):  # noqa: F811
    services = Services(monkeypatch)
    file = tmp_path / "source.txt"
    file.write_text("QUARTZ\n" + DOC)
    out = tmp_path / "local.yaml"
    cli(
        "check",
        "facts",
        "discover",
        check_path,
        "--source",
        file,
        "--no-web",
        "--model",
        MODEL,
        "--out",
        out,
    )
    assert not services.searched
    assert not services.fetched
    assert len(services.prompts) == 1
    assert read_sheet(out, "splunk_es").sources[0].origin == "supplied"


def test_office_pdf_and_unreadable_sources(tmp_path):
    from docx import Document
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    doc = Document()
    doc.add_paragraph("Available in Pro.")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "EU"
    path = tmp_path / "plan.docx"
    doc.save(path)
    assert local_text(path) == ("Available in Pro.\nEU", False)
    pdf = PdfWriter()
    page = pdf.add_blank_page(width=300, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): pdf._add_object(font)})}
    )
    body = DecodedStreamObject()
    body.set_data(b"BT /F1 12 Tf 20 250 Td (Pro only.) Tj ET")
    page[NameObject("/Contents")] = pdf._add_object(body)
    pdf.write(tmp_path / "plan.pdf")
    assert local_text(tmp_path / "plan.pdf") == ("[Page 1]\nPro only.", False)
    assert document_text(b"binary", "image/png") is None
    path = tmp_path / "scan.pdf"
    PdfWriter().write(path)
    with pytest.raises(ConfigError, match="OCR transcript"):
        local_text(path)


def test_buyer_intake_can_supply_page_facts(kit, check_path, tmp_path, monkeypatch):  # noqa: F811
    from brao.calibration.brief_study import load_briefs

    buyer = kit.parent / "analytics" / "study.yml"
    cfg, initial = load_briefs(buyer)
    draft, confirmed = tmp_path / "buyer-draft.yml", tmp_path / "for-page.yml"
    seller = tmp_path / "notes.yml"
    seller.write_text("facts: [Guided onboarding includes a private workshop.]")
    cli("check", "facts", "init", buyer, "--intake", seller, "--out", draft)
    cli("check", "facts", "confirm", buyer, draft, "--by", "Seller", "--out", confirmed)
    sheet = read_sheet(confirmed, cfg.company)
    monkeypatch.chdir(buyer.parent)
    implicit = tmp_path / "default-for-page.yml"
    cli("check", "facts", "confirm", draft, "--by", "Seller", "--out", implicit)
    assert read_sheet(implicit, cfg.company).facts == sheet.facts
    edit(check_path, "./evidence.yaml", str(confirmed))
    assert (
        page_edit(load_check(check_path), sheet.facts[0].id).statement == sheet.facts[0].statement
    )
    assert load_briefs(buyer)[1].intents_hash == initial.intents_hash
    assert not storage_paths(initial.calibration).db.exists()


def test_narrower_source_and_conflict_within_new_evidence():
    from brao.config.facts import Fact, FactSource

    text = "Enterprise covers EU. Only Pro includes exports."
    doc = agent.Document(
        FactSource(source=URL, origin="search", status="read", snapshot=sha256_hex(text)), text
    )
    draft = FactSheet(
        vendor="acme", status="draft", facts=[Fact(id="region", statement="All plans cover EU.")]
    )
    quote = agent.Quote(source=1, quote="Enterprise covers EU.")
    claim = agent.Finding(
        existing_id="region",
        statement="Covers EU.",
        status="supported",
        scope=agent.FactScope(plan="Enterprise"),
        quotes=[quote],
    )
    export = agent.Finding(
        statement="Exports are included.",
        status="supported",
        quotes=[agent.Quote(source=1, quote="Only Pro includes exports.")],
    )
    conflict = export.model_copy(update={"status": "conflict", "reason": "The sources disagree."})
    result = agent.merge_findings(draft, [doc], [conflict, claim, export], {}, 300)
    assert not result.facts
    assert len(result.unresolved) == 2


def test_discovery_spend_approval(check_path, tmp_path, monkeypatch):  # noqa: F811
    from brao.errors import CheckpointRequired

    services = Services(monkeypatch)
    edit(check_path, "confirm_above_usd: 5", "confirm_above_usd: 0.001")
    out = tmp_path / "research.yml"
    with pytest.raises(CheckpointRequired, match="--approve-usd"):
        cli(
            "check",
            "facts",
            "discover",
            check_path,
            "--model",
            MODEL,
            "--source",
            seller_intake(tmp_path),
            "--no-web",
            "--out",
            out,
        )
    assert not services.prompts
    assert not out.exists()
