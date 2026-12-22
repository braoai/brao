"""Verify what a standalone fetch preserves, without simulating an assistant turn."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

from brao.answer.verification import reference
from brao.calibration import document_verification as dv
from brao.calibration.agreement import collection_lock
from brao.calibration.answer_verification import (
    VerificationPlan,
    expand_rule,
    price_checks,
    run_checks,
    verification_budget,
)
from brao.calibration.page_reads import page_text
from brao.config.briefs import BriefStudy
from brao.config.verification import PageRule
from brao.runners.study import Study
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.web.fetch import FetchResult

Record = dict[str, Any]


def _inputs(result: FetchResult, blobs: BlobStore, page_chars: int | None) -> dict[str, str | None]:
    doc = result.document or {}
    stages: dict[str, str | None] = {"raw": None, "extracted": None}
    if page_chars is not None:
        stages["preview"] = None
    # Error responses can be stored in the same archive as valid pages. Their
    # text must never be treated as evidence about the requested product.
    readable = result.status in ("ok", "empty")
    extraction_failed = (result.error or "").startswith("text_extraction_failed:")
    if (readable or extraction_failed) and dv.supported_raw(doc):
        stages["raw"] = page_text(doc, "raw", {}, blobs)
    if readable:
        stages["extracted"] = page_text(doc, "extracted", {}, blobs)
        if page_chars is not None:
            stages["preview"] = result.text
    return stages


def _schedule(
    plan: VerificationPlan,
    cfg: BriefStudy,
    result: FetchResult,
    names: list[str],
    page_chars: int | None,
) -> Record:
    inputs = _inputs(result, plan.blobs, page_chars)
    publisher = plan.document_publisher(result.requested_url, result.final_url)
    rows: list[Record] = []
    definitions: Record = {}
    for name in names:
        for key, check in expand_rule(name, cfg.verification_rules[name]).items():
            assert not isinstance(check, PageRule)
            plan.rules[key] = check
            definitions[key] = reference(check)
            request = plan.claim_request(check, name)
            for stage, text in inputs.items():
                row: Record = {"rule": key, "scope": stage}
                if text is None or not text.strip():
                    reason = result.error or (
                        result.status
                        if result.status not in ("ok", "empty")
                        else f"missing_{stage}_text"
                    )
                    row.update(status=dv.UNKNOWN, reason=reason)
                else:
                    row.update(plan.document_parts(text, check, request, publisher))
                rows.append(row)
    return {
        "provider": plan.buyer_provider,
        "verifier": plan.provider.model,
        "preview_chars": page_chars,
        "rules": definitions,
        "rows": rows,
    }


async def verify_pages(
    cfg: BriefStudy,
    study: Study,
    provider: str,
    pages: list[tuple[FetchResult, list[str]]],
    blobs: BlobStore,
    *,
    page_chars: int | None,
    dry_run: bool,
    approve_usd: float | None,
    emit: Callable[[str], None],
) -> list[Record]:
    design = {"provider": provider, "company": cfg.company, "scenario_ids": []}
    plan = VerificationPlan({"design": design, "rows": []}, study, {}, blobs)
    checks = [_schedule(plan, cfg, result, rules, page_chars) for result, rules in pages]
    paths = storage_paths(study.calibration)
    # Price the union before making any calls. A single approval covers the
    # entire command, even when YAML groups refer to the same URL or fact.
    with ExitStack() as stack:
        engine = None
        if plan.jobs and (paths.db.is_file() or not dry_run):
            if not dry_run:
                stack.enter_context(collection_lock(study))
            engine = open_engine(paths.db, read_only=dry_run)
            stack.callback(engine.dispose)
            plan.load(engine, BlobStore.local(paths.blobs))
        jobs, strict, estimate = price_checks(plan)
        emit(
            f"{len(pages)} {'page' if len(pages) == 1 else 'pages'} · "
            f"{len(plan.results)}/{len(plan.jobs)} claims cached · "
            f"{len(jobs)} extraction {'call' if len(jobs) == 1 else 'calls'} "
            f"({plan.provider.model}) · estimate ${estimate:.4f}"
        )
        if not dry_run and (jobs or plan.replayed):
            assert engine is not None
            budget = verification_budget(plan, engine, estimate, approve_usd) if jobs else None
            await run_checks(plan, engine, jobs, strict, budget, register=True)
            if budget:
                emit(f"Verification booked ${budget.session:.4f}")
    for page in checks:
        for row in page["rows"]:
            if "status" in row:
                continue
            rule = plan.rules[row["rule"]]
            assert not isinstance(rule, PageRule)
            if dry_run and any(c["extraction_key"] not in plan.results for c in row["chunks"]):
                row["status"] = "pending"
            else:
                row.update(dv.grade_text(rule, row, plan.results, plan.errors))
    return checks
