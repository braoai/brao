"""Audit access to selected pages and optionally verify their facts."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from brao.calibration.graybox_documents import include_html_metadata
from brao.config.briefs import BriefStudy
from brao.config.calibration import ProviderConfig
from brao.config.hashing import sha256_hex
from brao.config.loader import LoadedConfig, ValidationReport
from brao.errors import ConfigError
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.ledger import clean
from brao.storage.report import save_report
from brao.web.fetch import Fetcher
from brao.web.urls import page_url


def _targets(
    study: BriefStudy, url: str | None, verify: bool, rules: list[str] | None
) -> dict[str, list[str]]:
    """One HTTP request per page, independent of how many groups select it."""
    declared: dict[str, str] = {}
    groups: dict[str, list[str]] = {}
    for group in study.audit:
        for page in group.urls:
            key = page_url(page)
            assert key is not None
            target = declared.setdefault(key, page)
            names = groups.setdefault(target, [])
            names.extend(name for name in group.verify if name not in names)
    for name in rules or []:
        if name not in study.verification_rules or study.verification_rules[name].type != "factual":
            raise ConfigError(f"--rule requires a factual verification rule, got {name!r}")
    if url is not None:
        identity = page_url(url)
        if identity is None:
            raise ConfigError("provide a public HTTP(S) URL without credentials")
        if rules:
            return {url: list(dict.fromkeys(rules))}
        bound = groups.get(declared.get(identity, url), [])
        if verify and not bound:
            bound = [
                name
                for name, rule in study.verification_rules.items()
                if rule.type == "factual" and page_url(rule.source.url) == identity
            ]
            if not bound:
                raise ConfigError("no factual rules for this URL; use --rule ID or configure audit")
        return {url: bound}
    if not groups:
        raise ConfigError("provide a URL or configure audit in study.yml")
    if not rules:
        return groups
    if missing := set(rules).difference(*groups.values()):
        raise ConfigError(f"{min(missing)!r} is not in audit; provide a URL to check this rule")
    return {
        page: [name for name in names if name in rules]
        for page, names in groups.items()
        if not set(names).isdisjoint(rules)
    }


def _show(report: dict[str, Any], emit: Callable[[str], None]) -> None:
    if "verification" not in report:
        emit(json.dumps(report, indent=2, ensure_ascii=False))
        return
    emit(f"{report['requested_url']} · {report['status']} · HTTP {report['http_status'] or '—'}")
    verification = report["verification"]
    for row in verification["rows"]:
        if row["scope"] == "raw":
            expected = verification["rules"][row["rule"]]["expected"]
            emit(f"  {row['rule']} · expected {json.dumps(expected, ensure_ascii=False)}")
        observed = row.get("observed_values")
        detail = json.dumps(observed, ensure_ascii=False) if observed else row.get("reason")
        emit(f"    {row['scope']} · {row['status']}" + (f" · {detail}" if detail else ""))


async def audit_page(
    config: LoadedConfig,
    validation: ValidationReport,
    url: str | None,
    *,
    out: Path | None,
    page_chars: int | None,
    emit: Callable[[str], None],
    verify: bool = False,
    rules: list[str] | None = None,
    provider: str | None = None,
    dry_run: bool = False,
    approve_usd: float | None = None,
) -> None:
    study = config.model
    assert isinstance(study, BriefStudy)
    cal = validation.files[config.resolve(study.provider_config)].model
    assert isinstance(cal, ProviderConfig)
    if cal.web.mode == "replay":
        raise ConfigError("web audit is a live HTTP probe; replay mode forbids it")
    targets = _targets(study, url, verify, rules)
    if provider is None and len(study.providers) == 1:
        provider = study.providers[0]
    if (provider is not None or any(targets.values())) and provider not in study.providers:
        raise ConfigError("choose --provider from: " + ", ".join(study.providers))
    runtime = None
    if any(targets.values()):
        from brao.calibration.brief_study import load_briefs

        assert provider is not None
        if not study.roles(provider).verifier:
            raise ConfigError(f"set verifier in models for {provider} to check factual claims")
        _, runtime = load_briefs(config.path, routing_templates=True)

    # A price preview needs the current bodies, but must not overwrite live
    # receipts, initialize a study ledger or retain a second copy of the pages.
    with ExitStack() as stack:
        root = (
            Path(stack.enter_context(TemporaryDirectory()))
            if dry_run
            else storage_paths(config).blobs
        )
        blobs = BlobStore.local(root)
        fetcher = Fetcher(
            cal.web.fetcher,
            blobs,
            source_documents=True,
            retain_document=True,
            claude_metadata=include_html_metadata(provider),
        )
        try:
            pages = [
                (await fetcher.fetch(page, page_chars=page_chars), names)
                for page, names in targets.items()
            ]
        finally:
            await fetcher.close()
        reports = [{**result.report(), "extraction_provider": provider} for result, _ in pages]
        if runtime is not None:
            from brao.calibration.page_audit import verify_pages

            assert provider is not None
            checks = await verify_pages(
                study,
                runtime,
                provider,
                pages,
                blobs,
                page_chars=page_chars,
                dry_run=dry_run,
                approve_usd=approve_usd,
                emit=emit,
            )
            for report, check in zip(reports, checks, strict=True):
                report["verification"] = clean(check)

    for report in reports:
        _show(report, emit)
    if dry_run:
        return
    label = "Saved fact audit" if runtime is not None else "Saved availability audit"
    if out:
        save_report(out, reports[0] if len(reports) == 1 else {"pages": reports})
        emit(f"{label}: {out}")
        return
    for page, report in zip(targets, reports, strict=True):
        path = config.resolve(study.report.out) / "web" / f"audit-{sha256_hex(page)[:16]}.json"
        save_report(path, report)
        emit(f"{label}: {path}")
