"""Repeated native answers to the original buyer briefs, before selecting dialogue branches."""

import json
import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from brao.answer.discovery import CONTROL_EXTRACTOR, CONTROL_PHASE, parse_discovery
from brao.answer.mentions import load_evidence, response_object
from brao.answer.mentions import mentioned as company_mentioned
from brao.answer.products import read_products
from brao.answer.revisions import definition, reextract, revision_rows
from brao.budget.guard import Spent, collection_cost_rows, spent
from brao.calibration.agreement import collection_lock
from brao.calibration.agreement_plan import save
from brao.calibration.brief_study import load_briefs, paired_plans
from brao.calibration.buyer_web import count_label, read_web_evidence, web_counts
from brao.calibration.company_check import bind_check_plan, saved_check_plan
from brao.calibration.data import matched_shortlist
from brao.calibration.funnel_graph import write_control_graph
from brao.calibration.visibility import read_cases
from brao.config.base import DEFAULT_CONFIDENCE
from brao.config.briefs import BriefStudy, MentionedComparisonModule
from brao.config.hashing import canonical_json, harness_hash, sha256_hex
from brao.errors import BraoError, BudgetCapReached, ConfigError, ProvidersUnavailable
from brao.runners.blackbox.measure import run_blackbox
from brao.runners.jobs import plan_jobs
from brao.runners.study import Study
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.vendors.match import registry_hash
from brao.vendors.names import normalize_name

ROLE_PRIORITY = {"mentioned": 0, "ruled_out": 1, "recommended": 2}


def control_design(
    cfg: BriefStudy, study: Study, stored: dict[str, Any] | None
) -> tuple[Study, dict[str, Any]]:
    turns = {k: t for k, t in study.buyer_turns.items() if t.scenario == "control"}
    groups = cfg.groups(cfg.control)
    keys = {key for group in groups for key in group}
    for key in list(keys):
        module = cfg.modules[key]
        if isinstance(module, MentionedComparisonModule) and (fallback := module.fallback_module):
            keys.add(fallback)
    protocol = {
        "scenario": cfg.control,
        "messages": groups,
        "modules": {
            key: cfg.module(key).model_dump(
                exclude={"verify", "label", "list_items"}, exclude_none=True
            )
            for key in sorted(keys)
        },
    }
    briefs = (
        {f"{cfg.control}/control/1": cfg.context(cfg.control)} if cfg.single_message_control else {}
    )
    digest = sha256_hex(
        canonical_json([CONTROL_PHASE, CONTROL_EXTRACTOR, protocol, study.mention_design])
    )
    native = replace(
        study,
        buyer_turns=turns,
        intents=[i for i in study.intents if i.id in turns],
        intents_hash=digest,
        extractor_prompt=CONTROL_EXTRACTOR,
    )
    design = {
        **study.mention_design,
        "company": cfg.company,
        "briefs": briefs,
        "control": protocol,
        "repeats": cfg.control_repeats,
        "registry": registry_hash(study.pack.vendors),
        "providers": {
            p: harness_hash(
                study.calibration, study.category, provider=p, harness="bb", intents_hash=digest
            )
            for p in cfg.providers
        },
    }
    design["seller_nominations"] = (
        stored["seller_nominations"]
        if stored
        else [c.name for c in cfg.competitors if c.suggested_by_seller is not False]
    )
    return native, design


def control_report(cfg: BriefStudy, study: Study, design: dict[str, Any]) -> dict[str, Any]:
    paths = storage_paths(study.calibration)
    blobs = BlobStore.local(paths.blobs)
    engine = open_engine(paths.db, read_only=True)
    jobs = plan_jobs(
        study,
        harness="bb",
        phase=CONTROL_PHASE,
        providers=cfg.providers,
        intents=study.intents,
        repeats=cfg.control_repeats,
    )
    matcher = study.product_matcher()
    aliases = {normalize_name(alias): c.name for c in cfg.competitors for alias in c.aliases}
    labels = {v.id: v.name for v in study.pack.vendors.vendors}
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("BEGIN")
            cases = read_cases(conn, jobs, matcher, study.cat.answer.k, cfg.company)
            web = read_web_evidence(
                conn,
                blobs,
                matcher,
                cfg.company,
                {
                    r.run_key: r.answer_blob
                    for replies in cases.values()
                    for r in replies
                    if r.answer_blob
                },
            )
            rows = conn.execute(
                select(t.events.c.run_key, t.events.c.attributes)
                .join(t.runs, t.runs.c.run_key == t.events.c.run_key)
                .where(
                    t.runs.c.experiment == cfg.name,
                    t.runs.c.phase == CONTROL_PHASE,
                    t.events.c.name == "bb.extraction",
                    t.events.c.attempt == t.runs.c.attempt,
                )
            )
            extractions = {row.run_key: row.attributes for row in rows}
            revision = sha256_hex(canonical_json(definition(study, discovery=True)))
            retries = revision_rows(conn, revision, experiment=cfg.name)
            original_cost = collection_cost_rows()
            priced_runs = {
                key: float(usd)
                for key, usd in conn.execute(
                    select(t.costs.c.run_key, func.sum(t.costs.c.usd))
                    .join(t.runs, t.runs.c.run_key == t.costs.c.run_key)
                    .where(
                        t.runs.c.experiment == cfg.name,
                        t.runs.c.phase == CONTROL_PHASE,
                        original_cost,
                    )
                    .group_by(t.costs.c.run_key)
                    .having(func.count(t.costs.c.usd) == func.count())
                    .having(func.count().filter(t.costs.c.kind == "estimate") == 0)
                )
            }
        costs = spent(engine, cfg.name)
    finally:
        engine.dispose()
    competitors: dict[str, dict[str, Any]] = {
        matcher.vendor_id(c.name): {
            "name": c.name,
            "sources": ["seller"] if c.suggested_by_seller else [],
            "main_competitor": c.main_competitor,
            "observations": [],
        }
        for c in cfg.competitors
    }
    for name in design["seller_nominations"]:
        rival = competitors.setdefault(
            matcher.vendor_id(name),
            {
                "name": name,
                "sources": [],
                "main_competitor": False,
                "observations": [],
            },
        )
        rival["sources"] = ["seller"]
    groups = []
    for (provider, case, _), replies in cases.items():
        brief = study.buyer_turns[case]
        buyer_names = matcher.mentions(brief.text)
        buyer_words = " " + normalize_name(brief.text) + " "
        answers: list[dict[str, Any]] = []
        mentioned = mention_known = recommended = answered = valid = started = 0
        for reply in replies:
            status = reply.outcome
            started += status not in ("not_started", "pending")
            attrs = extractions.get(reply.run_key, {})
            mention_evidence = load_evidence(blobs, attrs.get("company_mention"))
            body = reply.answer_blob
            text = blobs.available_text(body) if status in ("valid", "failed_extraction") else None
            if text is not None:
                answered += 1
            elif status == "valid":
                status = "missing_answer"
            evidence = {
                "run_key": reply.run_key,
                "repeat": reply.repeat,
                "brief": brief.brief,
                "modules": cfg.groups(cfg.control)[0],
                "provider": provider,
                "answer_uri": (paths.blobs / BlobStore.relpath(body)).as_uri()
                if text is not None and body
                else None,
            }
            observations = None
            rank = reply.full_rank if status == "valid" else None
            grade = attrs.get("product_grade") if text is not None else None
            if grade:
                status = "valid"
                rank = grade["rank"]
            if status == "valid":
                roles = blobs.available_text(attrs.get("vendors_blob"))
                observations = json.loads(roles) if roles is not None else None
            elif status == "failed_extraction" and text is not None:
                retry = retries.get(reply.run_key)
                if retry and retry["status"] in ("done", "partial"):
                    response = blobs.available_text(retry["response_blob"])
                    if study.mention_target and response is not None:
                        mention_evidence = study.mention_target.evidence(
                            response_object(response), text
                        )
                        if not study.mention_target.legacy:
                            grade = read_products(
                                response_object(response), text, study.mention_target
                            ).grade
                    observations = (
                        parse_discovery(response, text, study.mention_target)
                        if response is not None
                        else None
                    )
                    if grade:
                        rank = grade["rank"]
                        evidence["extraction_id"] = retry["extraction_id"]
                        status = "valid"
                    elif observations is not None:
                        names = [i["name"] for i in observations if i["outcome"] == "recommended"]
                        matched = matched_shortlist(names, matcher, len(names))
                        rank = matched.index(cfg.company) + 1 if cfg.company in matched else None
                        evidence["extraction_id"] = retry["extraction_id"]
                        status = "valid"
            valid += status == "valid"
            rec = (
                grade["recommended"] if grade else (rank is not None if status == "valid" else None)
            )
            recommended += rec is True
            hit = company_mentioned(
                text,
                cfg.company,
                matcher,
                study.mention_target,
                mention_evidence,
                recommended=rec is True,
            )
            mentioned += hit is True
            mention_known += hit is not None
            answers.append(
                evidence
                | {
                    "answer_blob": body if text is not None else None,
                    "status": status,
                    "rank": rank,
                    "recommended": rec,
                    **(grade or {}),
                    "mentioned": hit,
                    **({"mention_evidence": mention_evidence} if study.mention_target else {}),
                    "competitors_extracted": observations is not None,
                }
            )
            observed: dict[str, tuple[str, str]] = {}
            if observations is not None:
                for item in observations:
                    vendor = matcher.vendor_id(
                        aliases.get(normalize_name(item["name"]), item["name"])
                    )
                    if (
                        vendor not in observed
                        or ROLE_PRIORITY[item["outcome"]] > ROLE_PRIORITY[observed[vendor][1]]
                    ):
                        observed[vendor] = (item["name"], item["outcome"])
            for vendor, (name, role) in observed.items():
                if vendor == cfg.company:
                    continue
                rival = competitors.setdefault(
                    vendor,
                    {
                        "name": labels.get(vendor, name),
                        "sources": [],
                        "main_competitor": False,
                        "observations": [],
                    },
                )
                if "model" not in rival["sources"]:
                    rival["sources"].append("model")
                rival["observations"].append(
                    evidence
                    | {
                        "name": name,
                        "outcome": role,
                        "named_in_brief": vendor in buyer_names
                        or f" {normalize_name(name)} " in buyer_words,
                    }
                )
        groups.append(
            {
                "provider": provider,
                "brief": brief.brief,
                "company_named_by_buyer": cfg.company in buyer_names,
                "planned": len(replies),
                "started": started,
                "answered": answered,
                "mentioned": mentioned,
                "mention_known": mention_known,
                "mention_unknown": answered - mention_known,
                "recommended": recommended,
                "not_recommended": valid - recommended,
                "unknown": started - valid,
                "web_counts": web_counts(
                    (a["run_key"] for a in answers if a["answer_blob"]), web, DEFAULT_CONFIDENCE
                ),
                "measured_usd": sum(priced_runs[r.run_key] for r in replies)
                if all(r.run_key in priced_runs for r in replies)
                else None,
                "answers": answers,
            }
        )
    # Selecting a name discovered by the model is not an independent seller nomination.
    # A new name supplied by the seller with no native evidence still belongs in the report.
    for c in cfg.competitors:
        entry = competitors[matcher.vendor_id(c.name)]
        if not entry["sources"] and c.suggested_by_seller is None:
            entry["sources"].append("seller")
    return {
        "company": cfg.company,
        "design": design,
        "hits_at": cfg.report.hits_at,
        "models": {p.name: p.model for p in study.cal.providers if p.name in design["providers"]},
        "groups": groups,
        "web_evidence": web,
        "competitors": competitors,
        "study_spent_usd": costs.total,
        "study_remaining_usd": None
        if costs.unpriced
        else max(0, cfg.budget.usd_total - costs.total),
    }


def study_costs(study: Study) -> Spent:
    db = storage_paths(study.calibration).db
    if not db.is_file():
        return Spent()
    engine = open_engine(db, read_only=True)
    try:
        return spent(engine, study.cal.experiment.name)
    finally:
        engine.dispose()


async def run_scenario_control(
    path: Path,
    cfg: BriefStudy,
    study: Study,
    design: dict[str, Any],
    *,
    dry_run: bool,
    report_only: bool,
    retry_extraction: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
) -> None:
    from brao.calibration.independent_orders import run_orders
    from brao.calibration.routed_scenarios import scenario_catalog
    from brao.calibration.scenario_funnel import ScenarioFunnel
    from brao.storage import open_storage

    if not dry_run and not report_only and not retry_extraction:
        engine, _ = open_storage(study.calibration)
        engine.dispose()
        bind_check_plan(study, CONTROL_PHASE, design, save=True)
    else:
        bind_check_plan(
            study, CONTROL_PHASE, design, save=False, require=report_only or retry_extraction
        )
    _, slots = load_briefs(path, routing_templates=True)
    directory = slots.calibration.resolve(slots.cal.report.out)

    initial = study_costs(study).total
    approved = cfg.budget.confirm_above_usd if approve_usd is None else approve_usd
    matcher = slots.product_matcher()
    aliases = {normalize_name(alias): c.name for c in cfg.competitors for alias in c.aliases}
    rivals: dict[str, Any] = {
        matcher.vendor_id(c.name): {
            "name": c.name,
            "sources": ["seller"] if c.name in design["seller_nominations"] else [],
            "main_competitor": c.main_competitor,
            "observations": [],
        }
        for c in cfg.competitors
    }
    groups = []
    error: BraoError | None = None
    for provider in cfg.providers:
        routed = scenario_catalog(cfg, slots, provider, "bb", None, None, [cfg.control], None)
        routed.stage = f"control-route-{provider}"
        routed.design["control_scenario"] = cfg.control
        try:
            diagnosis = await run_orders(
                path,
                cfg,
                slots,
                provider=provider,
                box="bb",
                brief=None,
                competitor=None,
                repeats=cfg.control_repeats,
                jobs=None,
                confidence=None,
                inherit_mode=False,
                dry_run=dry_run,
                report_only=report_only,
                approve_usd=max(0.0, approved - (study_costs(study).total - initial)),
                echo=echo,
                routed=routed,
                repair=set() if retry_extraction else None,
                extraction_only=retry_extraction,
            )
            if retry_extraction and diagnosis:
                echo(f"{diagnosis['eligible']} dialogues with labels to retry. Buyer requests: 0.")
        except BraoError as exc:
            error = exc
        report_path = directory / routed.stage / "report.json"
        if not dry_run and report_path.is_file():
            data = json.loads(report_path.read_text())
            funnel = ScenarioFunnel(data)
            recommendations = [funnel.value(row, "final", "recommended") for row in funnel.rows]
            mentions = [funnel.value(row, "final", "mentioned") for row in funnel.rows]
            groups.append(
                {
                    "provider": provider,
                    "scenario": cfg.control,
                    "planned": cfg.control_repeats,
                    "started": data["admitted"],
                    "complete": data["complete"],
                    "valid_final_replies": sum(
                        a.get("recommended") is not None
                        for row in funnel.rows
                        if (a := funnel.answer_at(row, "final"))
                    ),
                    "pruned": sum(
                        not row["turns"] and rec is False
                        for row, rec in zip(funnel.rows, recommendations, strict=True)
                    ),
                    "measured_usd": None if study_costs(study).unpriced else data["spent_usd"],
                    "recommended": recommendations.count(True),
                    "not_recommended": recommendations.count(False),
                    "unknown": recommendations.count(None),
                    "mentioned": mentions.count(True),
                    "mention_known": len(mentions) - mentions.count(None),
                    "report": str(report_path.relative_to(directory)),
                    "funnel": routed.stage + "/funnel.html",
                }
            )
            for row in data["rows"]:
                buyer_names: set[str] = set()
                for answer in row["turns"]:
                    buyer_names.update(matcher.mentions(answer["prompt"]))
                    for vendor in answer.get("vendors") or []:
                        name = vendor["name"]
                        key = matcher.vendor_id(aliases.get(normalize_name(name), name))
                        if key == cfg.company:
                            continue
                        entry = rivals.setdefault(
                            key,
                            {
                                "name": name,
                                "main_competitor": False,
                                "sources": [],
                                "observations": [],
                            },
                        )
                        if "model" not in entry["sources"]:
                            entry["sources"].append("model")
                        entry["observations"].append(
                            {
                                "run_key": answer["run_key"],
                                "provider": provider,
                                "repeat": row["id"],
                                "name": name,
                                "outcome": vendor["outcome"],
                                "named_in_brief": key in buyer_names,
                            }
                        )
            g = groups[-1]
            echo(
                f"{cfg.control} / {provider}: {g['recommended']}/{g['started']} "
                f"final recommendations, {g['unknown']} unknown."
            )
            echo(f"Control funnel: {directory / g['funnel']}")
        if error:
            break
    if groups:
        save(
            slots,
            "control_report.json",
            {
                "company": cfg.company,
                "design": design,
                "groups": groups,
                "competitors": rivals,
                "study_spent_usd": study_costs(study).total,
            },
        )
        echo(f"Report: {directory / 'control_report.json'}")
    if error:
        raise error


def _reply_position(reply: dict[str, Any]) -> str:
    """Unresolved competitors can leave a confirmed recommendation without an exact rank."""
    if reply.get("rank"):
        return f"rank {reply['rank']}"
    if reply.get("recommended") is True:
        bounds = reply.get("rank_bounds")
        if bounds:
            return f"recommended (rank {bounds[0]}–{bounds[1]})"
        return "recommended (rank unknown)"
    if reply.get("recommended") is False:
        return "not recommended"
    return "recommendation unknown" if reply["status"] == "valid" else str(reply["status"])


async def run_control(
    path: Path,
    *,
    dry_run: bool,
    report_only: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
    retry_extraction: bool = False,
) -> None:
    if dry_run and report_only:
        raise ConfigError("choose either --dry-run or --report-only")
    if retry_extraction and report_only:
        raise ConfigError("choose either --retry-extraction or --report-only")
    if approve_usd is not None and (not math.isfinite(approve_usd) or approve_usd < 0):
        raise ConfigError("--approve-usd must be finite and nonnegative")
    cfg, study = load_briefs(path, control_only=True)
    db = storage_paths(study.calibration).db
    if (report_only or retry_extraction) and not db.is_file():
        raise ConfigError("no saved control for this study")
    echo(f"Control scenario: {cfg.control}")
    if not cfg.single_message_control:
        _, design = control_design(cfg, study, saved_check_plan(study, CONTROL_PHASE))
        await run_scenario_control(
            path,
            cfg,
            study,
            design,
            dry_run=dry_run,
            report_only=report_only,
            retry_extraction=retry_extraction,
            approve_usd=approve_usd,
            echo=echo,
        )
        return
    if dry_run:
        for roles in cfg.models:
            echo(study.cal.model_summary(roles.provider))
        echo("One buyer message: " + cfg.context(cfg.control))
    from brao.calibration.answer_verification import (
        publish_control_verification,
        rules_for,
        verify_report,
    )

    checks = rules_for(cfg, set(cfg.groups(cfg.control)[0]))
    approval = cfg.budget.confirm_above_usd if approve_usd is None else approve_usd
    with nullcontext() if dry_run else collection_lock(study):
        initial = study_costs(study).total if checks else 0.0
        stored = saved_check_plan(study, CONTROL_PHASE)
        if not stored and db.is_file():
            engine = open_engine(db, read_only=True)
            try:
                paired_plans(cfg, study, engine)
            finally:
                engine.dispose()
        native, design = control_design(cfg, study, stored)
        bind = partial(bind_check_plan, native, CONTROL_PHASE, design)
        bind(save=False, require=report_only or retry_extraction)
        error: BraoError | None = None
        if retry_extraction:
            jobs = plan_jobs(
                native,
                harness="bb",
                phase=CONTROL_PHASE,
                providers=cfg.providers,
                intents=native.intents,
                repeats=cfg.control_repeats,
            )
            try:
                await reextract(
                    path,
                    phase=CONTROL_PHASE,
                    control_study=native,
                    run_keys=[job.spec.run_key for job in jobs],
                    dry_run=dry_run,
                    approve_usd=approve_usd,
                    echo=echo,
                )
            except BraoError as exc:
                if dry_run:
                    raise
                error = exc
        elif not report_only:
            try:
                await run_blackbox(
                    path,
                    phase=CONTROL_PHASE,
                    study_override=native,
                    providers=cfg.providers,
                    repeats=cfg.control_repeats,
                    before_collection=partial(bind, save=True),
                    approve_usd=approve_usd,
                    dry_run=dry_run,
                    echo=echo,
                )
            except (BudgetCapReached, ProvidersUnavailable) as exc:
                error = exc
        if dry_run:
            if checks and not retry_extraction:
                echo(
                    "Fact verification runs automatically under the same approval. "
                    "Extraction is priced on saved control replies."
                )
            return
        if error:
            # A rejected preflight has no frozen plan and no observations to report.
            try:
                bind(save=False, require=True)
            except ConfigError:
                raise error from None
        result = control_report(cfg, native, design)
        publish_control_verification(cfg, native, result)
        save(native, "control_report.json", result)
        directory = native.calibration.resolve(native.cal.report.out)
        company = next(v.name for v in native.pack.vendors.vendors if v.id == cfg.company)
        write_control_graph(
            directory, company, result, BlobStore.local(storage_paths(native.calibration).blobs)
        )
        if checks and not (error or report_only or retry_extraction):
            try:
                for group in result["groups"]:
                    remaining = max(0.0, approval - (study_costs(native).total - initial))
                    await verify_report(
                        cfg,
                        native,
                        directory / group["verification_report"],
                        group["provider"],
                        False,
                        remaining,
                        echo,
                    )
            finally:
                costs = study_costs(native)
                result["study_spent_usd"] = costs.total
                result["study_remaining_usd"] = (
                    None if costs.unpriced else max(0.0, cfg.budget.usd_total - costs.total)
                )
                save(native, "control_report.json", result)
        for group in result["groups"]:
            if funnel := group.get("verification_funnel"):
                echo(f"Verification funnel ({group['provider']}): {directory / funnel}")
            echo(
                f"{group['brief']} / {group['provider']}: "
                f"mentioned {group['mentioned']}/{group['mention_known']} "
                f"known answers ({group['mention_unknown']} unknown). "
                f"Final recommendations {group['recommended']} yes, "
                f"{group['not_recommended']} no, {group['unknown']} unknown "
                f"({group['started']}/{group['planned']} started)."
            )
            for reply in group["answers"]:
                if reply["answer_uri"]:
                    rank = _reply_position(reply)
                    echo(f"  Repeat {reply['repeat'] + 1}: {rank} | {reply['answer_uri']}")
            echo(
                "  Company URL among search sources: " + count_label(group["web_counts"]["source"])
            )
        if any(
            r["status"] == "failed_extraction" and r["answer_uri"]
            for g in result["groups"]
            for r in g["answers"]
        ):
            echo("To price a retry on the saved answers, use --retry-extraction --dry-run.")
        for rival in result["competitors"].values():
            echo(
                f"  {rival['name']} ({', '.join(rival['sources'])}): "
                f"{len(rival['observations'])} native replies"
                + (", main competitor" if rival["main_competitor"] else "")
            )
        if result["study_remaining_usd"] is not None:
            echo(f"Shared study budget remaining: ${result['study_remaining_usd']:.2f}.")
        echo(f"Report: {directory / 'control_report.json'}")
        echo(f"Explore control replies and web sources: {directory / 'control'}")
        if error:
            raise error
