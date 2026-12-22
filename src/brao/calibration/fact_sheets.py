"""Free seller intake, source locators and named review of private evidence sheets."""

from __future__ import annotations

import datetime as dt
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError
from ruamel.yaml import YAML

from brao.calibration.brief_study import load_briefs
from brao.calibration.company_check import load_check
from brao.category.commands import Pack
from brao.config.base import Id, NonEmptyStr, StrictModel
from brao.config.briefs import TextModule
from brao.config.facts import Evidence, Fact, FactSheet, FactSource
from brao.config.governance import MAX_QUOTE_CHARS
from brao.config.hashing import sha256_hex
from brao.config.yaml_io import YamlLoadError, load_yaml
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore


class SellerFact(Fact):
    id: Id = "pending"


class SellerIntake(StrictModel):
    vendor: NonEmptyStr | None = None
    facts: list[NonEmptyStr | SellerFact] = Field(min_length=1)


def read_yaml(path: Path) -> Any:
    try:
        return load_yaml(path).data
    except YamlLoadError as exc:
        raise ConfigError(exc.issue.format()) from exc


def sheet_data(data: Any) -> FactSheet:
    try:
        return FactSheet.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc


def read_sheet(path: Path, vendor: str) -> FactSheet:
    sheet = sheet_data(read_yaml(path))
    if sheet.vendor != vendor:
        raise ConfigError(f"the sheet belongs to {sheet.vendor}, expected {vendor}")
    return sheet


def new_file(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise ConfigError(f"{path} already exists. Choose a new output file.")


def save_sheet(path: Path, sheet: FactSheet) -> None:
    """Publish a complete YAML file without replacing another run or seller edits."""
    new_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".fact-sheet-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            writer = YAML()
            writer.default_flow_style = False
            writer.width = 100
            writer.dump(sheet.model_dump(mode="json", exclude_none=True), stream)
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            raise ConfigError(f"{path} already exists. Choose a new output file.") from exc
    finally:
        Path(tmp).unlink(missing_ok=True)


@dataclass(frozen=True)
class FactContext:
    vendor: str
    study: Study
    urls: tuple[str, ...]
    requirements: dict[str, str]
    quote_limit: int


def fact_context(path: Path) -> FactContext:
    # The seller can supply facts at brief intake, before any control or page experiment.
    config = read_yaml(path)
    if isinstance(config, dict) and "modules" in config and "company" in config:
        brief, study = load_briefs(path)
        vendor = next(v for v in study.pack.vendors.vendors if v.id == brief.company)
        url = f"https://{vendor.domains[0]}/" if vendor.domains else None
        return FactContext(
            vendor.id,
            study,
            (url,) if url else (),
            {
                key: module.text
                for key in brief.modules
                if isinstance(module := brief.module(key), TextModule)
            },
            MAX_QUOTE_CHARS,
        )
    page = load_check(path)
    pack = page.study.pack
    assert isinstance(pack, Pack)
    if page.hypothesis:
        urls = tuple(p.url for p in page.hypothesis.pages)
    else:
        assert page.config.target.url
        urls = (page.config.target.url,)
    return FactContext(
        page.config.target.vendor,
        page.study,
        urls,
        {r.id: r.text for group in pack.requirements.groups.values() for r in group},
        page.governance.untrusted_content.max_quote_chars,
    )


def locate(source: FactSource, body: str, quote: str) -> Evidence | None:
    """Use an exact, unambiguous occurrence in the same normalized snapshot the model read."""
    start = body.find(quote)
    if not quote.strip() or start < 0 or body.find(quote, start + 1) >= 0 or not source.snapshot:
        return None
    first = 1 + body.count("\n", 0, start)
    return Evidence(
        source=source.source,
        snapshot=source.snapshot,
        quote=quote,
        line_start=first,
        line_end=first + quote.count("\n"),
    )


def verify_evidence(sheet: FactSheet, blobs: BlobStore, quote_limit: int) -> None:
    sources = {(s.source, s.snapshot): s for s in sheet.sources if s.status == "read"}
    for fact in sheet.facts:
        if fact.origin == "research" and not fact.evidence:
            raise ConfigError(f"{fact.id}: research requires a quote from a source that was read")
        for ref in fact.evidence:
            source = sources.get((ref.source, ref.snapshot))
            text = blobs.available_text(ref.snapshot)
            if (
                not source
                or text is None
                or sha256_hex(text) != ref.snapshot
                or (source.origin != "seller" and len(ref.quote) > quote_limit)
                or locate(source, text, ref.quote) != ref
            ):
                raise ConfigError(f"{fact.id}: cannot verify the quoted lines in {ref.source}")


def as_draft(sheet: FactSheet) -> FactSheet:
    return sheet.model_copy(
        update={
            "status": "draft",
            "confirmed_by": None,
            "confirmed_at": None,
            "reviewed_sha256": None,
        }
    )


def init_sheet(config: Path, out: Path, intake: Path | None) -> FactSheet:
    new_file(out)
    check = fact_context(config)
    vendor = check.vendor
    sheet = FactSheet(vendor=vendor, status="draft")
    if intake is not None:
        raw = read_yaml(intake)
        if isinstance(raw, dict) and "status" in raw:
            sheet = as_draft(read_sheet(intake, vendor))
        else:
            try:
                parsed = SellerIntake.model_validate(raw)
            except ValidationError as exc:
                raise ConfigError(str(exc)) from exc
            if parsed.vendor is not None and parsed.vendor != vendor:
                raise ConfigError(f"the intake belongs to {parsed.vendor}, expected {vendor}")
            facts: list[Fact] = []
            sources: list[FactSource] = []
            blobs = BlobStore.local(storage_paths(check.study.calibration).blobs)
            for i, item in enumerate(parsed.facts, 1):
                record = SellerFact(statement=item) if isinstance(item, str) else item
                if record.origin != "seller" or record.evidence:
                    raise ConfigError("use a full fact sheet to import existing research evidence")
                body = record.scoped_statement
                snapshot = blobs.put(body, "text/plain").sha256
                if sha256_hex(body) != snapshot:
                    raise ConfigError(
                        f"fact {i} contains redacted content; remove it before intake"
                    )
                source = FactSource(
                    source=f"{intake.resolve()}#facts[{i}]",
                    origin="seller",
                    status="read",
                    snapshot=snapshot,
                )
                proof = locate(source, body, body)
                assert proof is not None
                fields = record.model_dump(exclude={"id", "evidence"})
                id_ = record.id if "id" in record.model_fields_set else "f_" + snapshot[:12]
                facts.append(Fact(id=id_, evidence=[proof], **fields))
                sources.append(source)
            sheet = sheet_data(
                {"vendor": vendor, "status": "draft", "facts": facts, "sources": sources}
            )
    save_sheet(out, sheet)
    return sheet


def confirm_sheet(config: Path, draft: Path, out: Path, by: str, accept: list[str]) -> FactSheet:
    new_file(out)
    check = fact_context(config)
    sheet = read_sheet(draft, check.vendor)
    if sheet.status != "draft":
        raise ConfigError("confirmation takes a draft sheet")
    known = {f.id for f in sheet.facts}
    if missing := set(accept) - known:
        raise ConfigError("unknown or unresolved fact IDs: " + ", ".join(sorted(missing)))
    facts = [f for f in sheet.facts if not accept or f.id in accept]
    requirements = check.requirements
    for fact in facts:
        if fact.requirement is not None and fact.requirement not in requirements:
            raise ConfigError(f"{fact.id}: unknown requirement {fact.requirement}")
    selected = sheet.model_copy(update={"facts": facts})
    verify_evidence(
        selected,
        BlobStore.local(storage_paths(check.study.calibration).blobs),
        check.quote_limit,
    )
    stamped = selected.model_copy(
        update={"status": "confirmed", "confirmed_by": by, "confirmed_at": dt.datetime.now(dt.UTC)}
    )
    confirmed = sheet_data(stamped.model_dump() | {"reviewed_sha256": stamped.review_digest()})
    save_sheet(out, confirmed)
    return confirmed
