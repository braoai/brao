"""Public baseline and paired tests of vendor page changes on the user's fixed panel."""

from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from brao.calibration.agreement import collection_lock
from brao.calibration.company_check import CompanyCheck, load_check
from brao.calibration.company_results import company_report, write_company_report
from brao.calibration.levels import confidence_fields, error_probability
from brao.calibration.report_folder import publish_entry
from brao.config.base import DEFAULT_CONFIDENCE
from brao.config.hashing import file_sha256
from brao.errors import BudgetCapReached, ConfigError, ProvidersUnavailable
from brao.runners.blackbox.measure import run_blackbox
from brao.runners.whitebox.agent import PageEdit, PageEdits
from brao.vendors.match import VendorMatcher


def page_edit(check: CompanyCheck, fact_id: str) -> PageEdit:
    sheet, _ = check.confirmed_facts()
    cfg = check.config
    if cfg.target.url is None:
        raise ConfigError("use the reviewed target.hypothesis without --fact")
    if VendorMatcher(check.study.pack.vendors).match_url(cfg.target.url) != cfg.target.vendor:
        raise ConfigError("target.url must match the target vendor in the registry")
    fact = next((f for f in sheet.facts if f.id == fact_id), None)
    if fact is None or fact.meets is False:
        raise ConfigError(f"{fact_id}: choose a confirmed fact, excluding product gaps")
    statement = fact.scoped_statement
    rules = check.governance
    if "add_fact" not in rules.edits.allowed_types:
        raise ConfigError("governance disables add_fact")
    forbidden = rules.always_reject
    if any(
        re.search(pattern, statement, re.I)
        for pattern in (
            *forbidden.hidden_text,
            *forbidden.instructions_to_ai,
            *forbidden.urgency,
        )
    ) or re.search(r"<[^>]+>|https?://", statement, re.I):
        raise ConfigError("the confirmed statement must be permitted visible plain text")
    from brao.web.http import public_url

    try:
        url = str(public_url(cfg.target.url))
    except ValueError as exc:
        raise ConfigError(f"invalid experiment target URL: {exc}") from exc
    return PageEdit(url, statement)


@dataclass
class PageScreen:
    names: list[str]
    original: PageEdits
    variants: dict[str, PageEdits] | None
    design: dict[str, Any]
    family: dict[str, Any] | None


def prepare_page_screen(
    check: CompanyCheck,
    fact_id: str | None,
    generated: bool,
    mode: str | None,
    confidence: float | None = None,
    *,
    native_sources: bool = False,
) -> PageScreen:
    cfg, study = check.config, check.study
    variants = None
    family = None
    sheet, sheet_path = check.confirmed_facts()
    if (mode or cfg.experiment.mode) != "screen" or cfg.experiment.forced_exposure_scenario:
        raise ConfigError("the page screen supports natural exposure in screen mode")
    if cfg.experiment.providers == "auto":
        raise ConfigError("set experiment.providers explicitly for the page test")
    names: list[str] = list(cfg.experiment.providers)
    if set(names) - set(cfg.measurement.providers):
        raise ConfigError(
            "include each experiment provider in measurement.providers for baseline context"
        )
    if study.cal.web.mode == "replay":
        raise ConfigError("the page experiment requires live or record web mode")
    if generated:
        from brao.calibration.proposals import eligible_inputs

        family = check.saved("proposals")
        if family is None:
            raise ConfigError("run brao check propose for this check before the page test")
        alpha = family["analysis"]["familywise_alpha"]
        inputs = eligible_inputs(
            check,
            sheet_path,
            confidence=confidence,
            frozen_alpha=alpha,
            legacy="source_media" not in family,
        )
        if (
            native_sources
            and inputs["analysis"]["providers"].keys() == family["analysis"]["providers"].keys()
        ):
            # Graybox freezes its own source protocol. A change to the simulated
            # search harness does not invalidate a factual review of these pages.
            inputs["analysis"]["providers"] = family["analysis"]["providers"]
        if any(family.get(key) != value for key, value in inputs.items()):
            raise ConfigError("target, facts or governance differ from the frozen proposal family")
        if not family["accepted"]:
            raise ConfigError("no variants passed review; see proposals.json for exclusions")
        if check.hypothesis:
            original = tuple(
                PageEdit(url, text, full_page=True) for url, text in family["originals"].items()
            )
            variants = {
                v["id"]: tuple(
                    PageEdit(p.url, v["pages"][p.url]["text"], full_page=True) for p in original
                )
                for v in family["accepted"]
            }
        else:
            original = (PageEdit(family["url"], family["original"], full_page=True),)
            variants = {
                v["id"]: (PageEdit(original[0].url, v["text"], full_page=True),)
                for v in family["accepted"]
            }
        design = {
            "method": "shared-page-hypothesis-v1"
            if check.hypothesis
            else "shared-frozen-original-full-rewrites-v1",
            "original_sha256": family["original_sha256"],
            "variants": {v["id"]: v["sha256"] for v in family["accepted"]},
            "requested": family["requested"],
            "familywise_alpha": alpha,
            "primary": "all-request paired change in top-k inclusion",
        }
        if check.hypothesis:
            design.update(
                hypothesis_id=check.hypothesis.id,
                hypothesis=check.hypothesis.proposal,
                pages={
                    url: {
                        "control_sha256": meta["control_sha256"],
                        "variant_sha256": family["accepted"][0]["pages"][url]["sha256"],
                    }
                    for url, meta in family["pages"].items()
                },
            )
    else:
        assert fact_id is not None
        if check.saved("proposal-design") is not None:
            raise ConfigError(
                "this check has a proposal family; omit --fact or use a new check.name"
            )
        edit = page_edit(check, fact_id)
        original = (edit,)
        design = {
            "method": "single-confirmed-fact-first-fetch-v1",
            "fact": fact_id,
            "edit": "prepend the confirmed statement to the visible page text",
            "statement": edit.statement,
        }
    controls = check.jobs("bb" if native_sources else "wb", names)
    design.update(
        confirmed_by=sheet.confirmed_by,
        web_after_fork="live; original continuation runs first",
        effect_interval="pointwise paired Hoeffding (1963), independent fixed prefixes",
        fact_sheet_sha256=file_sha256(sheet_path),
        governance_sha256=file_sha256(check.root.resolve(cfg.check.governance)),
        control_hashes={j.spec.provider: j.spec.harness_hash for j in controls},
        low_exposure_threshold=cfg.experiment.low_exposure_threshold,
        min_exposed=cfg.experiment.min_exposed_prefixes.screen,
    )
    if not check.hypothesis:
        design["url"] = original[0].url
    return PageScreen(names, original, variants, design, family)


async def company_stage(
    path: Path,
    *,
    fact_id: str | None = None,
    generated: bool = False,
    mode: str | None = None,
    confidence: float | None = None,
    dry_run: bool = False,
    report_only: bool = False,
    approve_usd: float | None = None,
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    if dry_run and report_only:
        raise ConfigError("--dry-run and --report-only are separate operations")
    check = load_check(path)
    with nullcontext() if dry_run or report_only else collection_lock(check.study):
        return await _company_stage(
            path,
            check,
            fact_id,
            generated,
            mode,
            dry_run,
            report_only,
            approve_usd,
            echo,
            confidence,
        )


async def _company_stage(
    path: Path,
    check: CompanyCheck,
    fact_id: str | None,
    generated: bool,
    mode: str | None,
    dry_run: bool,
    report_only: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
    confidence: float | None,
) -> dict[str, Any]:
    cfg, study = check.config, check.study
    names: list[str] = list(cfg.measurement.providers)
    original: PageEdits = ()
    stage = "baseline"
    design: dict[str, Any] = {}
    family = None
    variants: dict[str, PageEdits] | None = None
    if generated or fact_id is not None:
        screen = prepare_page_screen(check, fact_id, generated, mode, confidence)
        names, original, variants = screen.names, screen.original, screen.variants
        design, family, stage = screen.design, screen.family, "page-test"
    saved = check.saved(stage)
    default = (
        100 * (1 - design.get("familywise_alpha", cfg.experiment.familywise_alpha))
        if original
        else DEFAULT_CONFIDENCE
    )
    design.update(confidence_fields(confidence, saved, default=default))
    level = design["confidence"]
    if family:
        design["familywise_alpha"] = error_probability(level)
    check.bind_panel(save=False, require=report_only)
    if design:
        check.bind(stage, design, save=False, require=report_only)

    def admit() -> None:
        check.bind_panel(save=True)
        if design:
            check.bind(stage, design, save=True)

    selected = check.test if original else check.cases
    if check.hypothesis and original:
        echo(f"Testing {check.hypothesis.id} across {len(original)} target URL(s)")
        for page in original:
            echo(f"  {page.url}")
    echo(
        f"{stage}: {len(selected)} cases, {cfg.measurement.repeats} repeats each; "
        f"providers {', '.join(names)}; {level:g}% confidence"
    )
    echo("Cases: " + ", ".join(i.id for i in selected))
    stop = None
    if not report_only:
        try:
            if original:
                from brao.runners.whitebox.measure import run_whitebox

                await run_whitebox(
                    path,
                    study_override=study,
                    before_collection=admit,
                    phase=stage,
                    page_edits=original,
                    page_variants=variants,
                    providers=names,
                    case_ids=[i.id for i in selected],
                    repeats=cfg.measurement.repeats,
                    dry_run=dry_run,
                    approve_usd=approve_usd,
                    echo=echo,
                )
            else:
                await run_blackbox(
                    path,
                    study_override=study,
                    before_collection=admit,
                    phase=stage,
                    providers=names,
                    intent_ids=[i.id for i in selected],
                    repeats=cfg.measurement.repeats,
                    dry_run=dry_run,
                    approve_usd=approve_usd,
                    echo=echo,
                )
        except (BudgetCapReached, ProvidersUnavailable) as exc:
            stop = exc
    if dry_run:
        return {}
    if family is not None:
        alpha = design["familywise_alpha"] / (family["requested"] * len(names))
        reports = [
            company_report(
                check, names, experiment=True, arm=v["id"], family_alpha=alpha, confidence=level
            )
            | {"arm": v["id"], "hypothesis": v["hypothesis"], "page_sha256": v["sha256"]}
            for v in family["accepted"]
        ]
        report = {
            "check": cfg.check.name,
            "vendor": cfg.target.vendor,
            "stage": stage,
            "requested": family["requested"],
            "original_sha256": family["original_sha256"],
            "family_confidence": 1 - design["familywise_alpha"],
            "k": study.cat.answer.k,
            "design": design,
            "variants": reports,
            "rejected": family["rejected"],
            "interval_scope": reports[0]["interval_scope"],
        }
    else:
        report = company_report(check, names, experiment=bool(original), confidence=level)
        reports = [report]
        if original:
            report["variant"] = design
    for item in reports if original else []:
        for group in item["providers"]:
            pairs = group["paired"]
            known = pairs["known_exposed"] + pairs["known_unexposed"]
            exposure = pairs["known_exposed"] / known if known else None
            group["exposure"] = exposure
            group["below_min_exposed"] = (
                pairs["among_exposed"]["valid_pairs"] < design["min_exposed"]
            )
            group["low_observed_exposure"] = (
                exposure < design["low_exposure_threshold"] if exposure is not None else None
            )
            echo(
                f"{group['provider']}: {pairs['known_exposed']}/{known} read the page; "
                f"{pairs['unknown_exposure']} unknown, "
                f"{pairs['excluded_or_pending_pairs']} incomplete pairs"
            )
            if group["below_min_exposed"] or group["low_observed_exposure"]:
                echo("Limited exposure for the page effect. Interpret this screen descriptively.")
    out = check.out / stage / "report.json" if original else check.out / f"{stage}.json"
    write_company_report(report, out, cfg.report.formats, echo)
    if original:
        entry = publish_entry(
            out.parent, "ab", check.hypothesis.id if check.hypothesis else cfg.check.name
        )
        echo(f"Report folder: {entry}")
    if stop:
        raise stop
    return report
