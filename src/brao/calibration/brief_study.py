"""Use customer briefs directly, independently of category-wide intent generation."""

import json
import math
import re
import stat
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from sqlalchemy import Engine, create_engine, select

from brao.answer.mentions import ALIAS_PROTOCOLS, MentionTarget, alias_design
from brao.budget.pricing import Pricing
from brao.calibration.report_folder import study_report_archive
from brao.category.commands import AgentPack
from brao.category.dialogues import (
    ALL_PERMUTATIONS,
    FIRST_MESSAGE,
    BuyerTurn,
    comparison_design,
    compile_dialogues,
    mentioned_design,
    smoke_endpoints,
)
from brao.category.intents import Intent
from brao.category.mentioned_competitors import MENTIONED_METHOD
from brao.config.briefs import BriefStudy, BuyerBrief, MentionMethod, SurveyModule
from brao.config.entities import EntitiesFile
from brao.config.hashing import canonical_json, sha256_hex
from brao.config.loader import ConfigKind, resolve_runtime, validate_path
from brao.config.pricing import PricingFile
from brao.errors import BudgetCapReached, ConfigError
from brao.prompts import read_template, template_path
from brao.runners.study import Study
from brao.storage import storage_paths
from brao.storage.ledger import clean
from brao.vendors.names import normalize_name

FIXED_PAIRED_METHOD = "company-dialogue-recommendation-v2"


def frozen_buyer_mode(value: object) -> str:
    if not isinstance(value, str) or value not in ("adaptive", "scripted"):
        raise ConfigError("the frozen buyer mode must be adaptive or scripted")
    return value


def _check_frozen_plans(
    db: Path,
    cfg: BriefStudy,
    target: MentionTarget | None = None,
    *,
    native_report: dict[str, Any] | None = None,
) -> tuple[str | None, MentionTarget | None, int]:
    """Keep the original buyer and grading protocol when extending a saved study."""
    from brao.calibration.agreement_plan import frozen
    from brao.storage import schema as t
    from brao.storage.db import open_engine

    engine = open_engine(db, read_only=True) if db.is_file() else None
    try:
        plans: list[dict[str, Any] | None] = []
        if engine is not None:
            plans.append(frozen(engine, cfg.name))
            with engine.connect() as conn:
                plans.extend(
                    conn.scalars(
                        select(t.check_plans.c.plan).where(t.check_plans.c.experiment == cfg.name)
                    )
                )
        # A portable report can seed a fresh ledger. Its current labels may
        # belong to a later extraction revision than its original dialogue plan.
        imported = None
        if native_report:
            for source in (
                native_report.get("extraction_revision"),
                native_report.get("design"),
                native_report if "mention_protocol_sha256" in native_report else None,
            ):
                if isinstance(source, dict) and "mention_method" in source:
                    imported = {"mention_protocol": source}
                    plans.append(imported)
                    break
        fixed_paired_mode = None
        checked_protocol = False
        alias_version = max(ALIAS_PROTOCOLS)
        for plan in plans:
            if not plan:
                continue
            # The original control stores its design directly.
            design = plan.get("design", plan)
            if not {
                "briefs",
                "reviewed_dialogues",
                "topic_templates",
                "harnesses",
                "mention_protocol",
                "mention_protocol_sha256",
            }.intersection(design):
                continue
            # Graybox can run from a native report imported into a fresh ledger.
            protocol = design.get("mention_protocol", design)
            if checked_protocol and plan is imported:
                active = target.design if target else alias_design(alias_version)
                if any(
                    protocol.get(k) != active.get(k)
                    for k in ("mention_method", "mention_protocol_sha256")
                ):
                    raise ConfigError(
                        "native labels differ from the frozen study's recommendation rules. "
                        "Use a matching report or a separate study ledger for the imported labels."
                    )
            if cfg.mention_method != protocol.get("mention_method"):
                raise ConfigError(
                    "mention_method differs from the frozen buyer study; "
                    "restore its method or use a new study name"
                )
            digest = protocol.get("mention_protocol_sha256")
            if cfg.mention_method == "aliases":
                saved = next((v for v, sha in ALIAS_PROTOCOLS.items() if sha == digest), None)
                if saved is None:
                    raise ConfigError("unrecognized frozen alias protocol")
                if checked_protocol and alias_version != saved:
                    raise ConfigError("mixed alias protocols in the frozen study")
                alias_version = saved
                checked_protocol = True
            elif target:
                if digest != target.design["mention_protocol_sha256"]:
                    previous = next(
                        (
                            candidate
                            for candidate in (
                                replace(target, previous_roles=True),
                                replace(target, partial_rivals=False),
                                replace(target, strict_sources=False),
                                replace(target, product_ids=False),
                                replace(target, whole_list=True),
                                replace(target, legacy=True),
                            )
                            if digest == candidate.design["mention_protocol_sha256"]
                        ),
                        None,
                    )
                    if checked_protocol or previous is None:
                        raise ConfigError(
                            "the contextual mention target differs from the frozen study"
                        )
                    target = previous
                checked_protocol = True
            if design.get("method") == "scenario-tree-v1":
                modes = design.get("modes")
                boxes = design.get("boxes")
                if (
                    not isinstance(modes, dict)
                    or not modes
                    or not isinstance(boxes, dict)
                    or modes.keys() != boxes.keys()
                ):
                    raise ConfigError("the frozen buyer tree needs a buyer mode for every arm")
                for mode in modes.values():
                    frozen_buyer_mode(mode)
            for catalog in [design, *design.get("harnesses", {}).values()]:
                if {
                    "reviewed_dialogues",
                    "topic_templates",
                    "scenario_templates",
                    "harnesses",
                }.intersection(catalog):
                    frozen_buyer_mode(catalog.get("buyer_mode"))
                if "dialogues" in catalog and catalog.get("first_message") != FIRST_MESSAGE:
                    raise ConfigError("unsupported first_message in the frozen buyer study")
                if ("dialogues" in catalog or "reviewed_dialogues" in catalog) and catalog.get(
                    "order_catalog"
                ) != ALL_PERMUTATIONS:
                    raise ConfigError("unsupported order_catalog in the frozen buyer study")
                for policy in catalog.get("mentioned_comparisons", {}).values():
                    if policy.get("method") != MENTIONED_METHOD or not isinstance(
                        policy.get("conditions"), dict
                    ):
                        raise ConfigError(
                            "unsupported competitor comparison in the frozen buyer study"
                        )
            if design.get("method") == FIXED_PAIRED_METHOD:
                if design.get("buyer_mode") != "scripted":
                    raise ConfigError("unsupported buyer_mode in the frozen fixed paired study")
                fixed_paired_mode = "scripted"
        # Older portable question graphs recorded the method but omitted
        # the version. Only their original ledger can disambiguate it.
        if (
            native_report
            and "agreement" in native_report
            and imported is None
            and (not checked_protocol or native_report.get("mention_method") != cfg.mention_method)
        ):
            raise ConfigError(
                "the native question graph lacks a matching recommendation protocol. "
                "Use the original study ledger or a report with versioned labels."
            )
        return fixed_paired_mode, target, alias_version
    finally:
        if engine is not None:
            engine.dispose()


def paired_route_names(cfg: BriefStudy) -> dict[str, str]:
    """Keep the original reviewed ID when a priority shares its name."""
    names = {}
    panel = cfg.panel()
    for name in cfg.scenarios:
        path = f"{cfg.control}/{name}"
        collides = cfg.control == panel.id and (
            name in (panel.schedules or {})
            or name == "control"
            or re.fullmatch(r"(?:turns_[0-9]+_)?(?:order_[0-9]+|together)", name)
        )
        names[path] = f"scenario:{path}" if collides else path
    return names


def load_briefs(
    path: Path,
    *,
    control_only: bool = False,
    routing_templates: bool = False,
    paired_scenarios: list[str] | None = None,
    native_report: dict[str, Any] | None = None,
) -> tuple[BriefStudy, Study]:
    report = validate_path(path, ConfigKind.STUDY)
    if report.failed():
        raise ConfigError("; ".join(i.format() for i in report.errors[:5]))
    root = report.files[report.path]
    cfg = root.model
    assert isinstance(cfg, BriefStudy)
    if any(isinstance(m, SurveyModule) for m in cfg.modules.values()):
        cfg = cfg.model_copy(
            update={
                "modules": {
                    key: m.model_copy(update={"survey": str(root.resolve(m.survey))})
                    if isinstance(m, SurveyModule)
                    else m
                    for key, m in cfg.modules.items()
                }
            }
        )
    if any(i.code == "placeholder" and i.file == root.path for i in report.warnings):
        raise ConfigError("replace placeholders in the buyer study before running it")
    cal = resolve_runtime(root, report.files[root.resolve(cfg.provider_config)])
    entities = report.files[root.resolve(cfg.category.entities)].model
    assert isinstance(entities, EntitiesFile)
    vendors = entities.registry
    pack = AgentPack(root, cfg, vendors)
    paths = storage_paths(root)
    cal = cal.model_copy(
        update={
            "report": cfg.report.model_copy(
                update={"out": str(study_report_archive(root.resolve(cfg.report.out), cfg.name))}
            ),
        }
    )
    prices = report.files[root.resolve(cfg.budget.pricing)].model
    assert isinstance(prices, PricingFile)
    company = next(v for v in vendors.vendors if v.id == cfg.company)
    mention_target = (
        MentionTarget.from_vendor(company, vendors) if cfg.mention_method == "contextual" else None
    )
    fixed_paired_mode, mention_target, alias_version = _check_frozen_plans(
        paths.db, cfg, mention_target, native_report=native_report
    )
    briefs = [cfg.panel(cfg.control)] if control_only else cfg.panels
    if paired_scenarios:
        # A named assignment only needs routing slots, even for a brief with many
        # requirements. Enumerating its factorial order panel would change that workload.
        named = set(paired_route_names(cfg).values()) | cfg.scenarios.keys()
        routing_templates = all(
            name in named or name.startswith(("scenario:", "path:", "node:"))
            for name in paired_scenarios
        )
    if routing_templates:
        # Allocate reusable turn slots without enumerating permutations or sending
        # any wording from another scenario to the buyer.
        from brao.config.briefs import ComparisonModule

        topic_ids = [
            k
            for k, module in cfg.modules.items()
            if not isinstance(module, (ComparisonModule, SurveyModule))
        ]
        slots = max(1, len(topic_ids)) + 1
        groups = tuple((k,) for k in topic_ids) or ((cfg.control,),)
        turns = {}
        for index in range(slots):
            text = cfg.message([topic_ids[index]]) if index < len(topic_ids) else "Closing"
            turn = BuyerTurn(
                cfg.control, "topics", index, text, index == slots - 1, requirement_groups=groups
            )
            turns[turn.id] = turn
    else:
        turns = compile_dialogues(
            briefs,
            tuple(c.name for c in cfg.competitors if c.main_competitor),
            company=company.name,
            competitor_pool=tuple(c.name for c in cfg.competitors),
            competitor_aliases=tuple(
                sorted(
                    (normalize_name(alias), c.name) for c in cfg.competitors for alias in c.aliases
                )
            ),
            seed=cal.experiment.seed,
            control_only=control_only,
        )
    if not routing_templates:
        # The permutation design is independent of the selected control.
        # Only a one-message text scenario supplies an unconditional one-turn baseline.
        turns = {key: turn for key, turn in turns.items() if turn.scenario != "control"}
        if cfg.single_message_control:
            control = BuyerTurn(
                cfg.control,
                "control",
                0,
                cfg.context(cfg.control),
                True,
                label="Full brief (one turn)",
            )
            turns = {control.id: control, **turns}
    items = [
        Intent(t.id, "curated", {}, [], [t.text], split="customer", requested_counts=[None])
        for t in turns.values()
    ]
    fixed_steps = [t.id for t in turns.values() if t.shared_step]
    digest = sha256_hex(
        canonical_json(
            {
                "protocol": "visible-dialogue-v1",
                "company": cfg.company,
                "turns": [(t.id, t.text, t.final) for t in turns.values()],
                **({"shared_steps": fixed_steps} if fixed_steps else {}),
                **mentioned_design(turns),
                **(mention_target.design if mention_target else alias_design(alias_version)),
            }
        )
    )
    study = Study(
        replace(root, model=cal),
        pack,
        items,
        digest,
        Pricing(prices),
        read_template(template_path("shortlist_extractor", root.path, cfg.answer.extractor_prompt)),
        kind="check",
        buyer_turns=turns,
        mention_target=mention_target,
        alias_version=alias_version,
        fixed_paired_mode=fixed_paired_mode,
    )
    if paths.db.is_file():
        from brao.answer.discovery import CONTROL_PHASE
        from brao.calibration.brief_control import control_design
        from brao.calibration.company_check import saved_check_plan

        stored = saved_check_plan(study, CONTROL_PHASE)
        if stored and control_design(cfg, study, stored)[1] != stored:
            raise ConfigError("control scenario or settings differ from the frozen control plan")
    return cfg, study


def plan_mentions(path: Path, method: MentionMethod | None) -> MentionMethod:
    """Inspect the configured method or set it atomically before buyer collection."""
    from ruamel.yaml import YAML

    from brao.calibration.agreement import collection_lock

    path = path.resolve()
    report = validate_path(path, ConfigKind.STUDY)
    if report.failed():
        raise ConfigError("; ".join(i.format() for i in report.errors[:5]))
    root = report.files[report.path]
    cfg = root.model
    assert isinstance(cfg, BriefStudy)
    db = storage_paths(root).db
    if method is None:
        _check_frozen_plans(db, cfg)
        return cfg.mention_method
    with collection_lock(db):
        yaml = YAML()
        yaml.preserve_quotes = True
        data = yaml.load(path.read_text(encoding="utf-8"))
        current = BriefStudy.model_validate(data)
        if current.name != cfg.name or current.storage != cfg.storage:
            raise ConfigError("study configuration changed; reload the study")
        _check_frozen_plans(db, current.model_copy(update={"mention_method": method}))
        if current.mention_method == method:
            return method
        data["mention_method"] = method
        with TemporaryDirectory(dir=path.parent) as directory:
            pending = Path(directory) / path.name
            with pending.open("w", encoding="utf-8") as stream:
                yaml.dump(data, stream)
            pending.chmod(stat.S_IMODE(path.stat().st_mode))
            pending.replace(path)
    return method


def brief_snapshot(brief: BuyerBrief) -> dict[str, Any]:
    snapshot: dict[str, Any] = clean(brief.model_dump(exclude_none=True))
    return snapshot


def dialogue_design(
    cfg: BriefStudy,
    study: Study,
    *,
    smoke: bool,
    confidence: float | None = None,
    frozen_design: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from brao.calibration.agreement_plan import panel_design

    turns = study.buyer_turns
    ends = [t for t in turns.values() if t.final]
    if smoke:
        ends = smoke_endpoints(ends, cfg.panels[0].id)
    design = panel_design(
        study,
        cfg.providers,
        [t.id for t in ends],
        confidence=confidence,
        frozen_design=frozen_design,
    )
    dialogues = {
        t.id: [{"id": t.at(i), "text": turns[t.at(i)].text} for i in range(t.index + 1)]
        for t in ends
    }
    design.update(
        **study.mention_design,
        method=FIXED_PAIRED_METHOD,
        buyer_mode="scripted",
        company_vendor=cfg.company,
        product_fit="Seller supplies briefs their company can serve.",
        briefs={b.id: brief_snapshot(b) for b in cfg.panels},
        max_rounds=1 if smoke else cfg.max_rounds,
        phase="smoke" if smoke else "agreement",
        dialogues=clean(dialogues),
        turns_per_arm=sum(map(len, dialogues.values())),
        **comparison_design(cfg, turns),
        first_message=FIRST_MESSAGE,
    )
    return design


def paired_plans(
    cfg: BriefStudy, study: Study, engine: Engine
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    from brao.calibration.agreement_plan import frozen
    from brao.storage import schema as tables

    main = frozen(engine, cfg.name)
    if main and main["design"] != dialogue_design(
        cfg, study, smoke=False, frozen_design=main["design"]
    ):
        raise ConfigError("brief study differs from the frozen plan; use a new name")
    smoke_key = (tables.check_plans.c.experiment == cfg.name) & (
        tables.check_plans.c.stage == "brief-smoke"
    )
    with engine.connect() as conn:
        pilot = conn.scalar(select(tables.check_plans.c.plan).where(smoke_key))
    if pilot and pilot["design"] != dialogue_design(
        cfg, study, smoke=True, frozen_design=pilot["design"]
    ):
        raise ConfigError("brief study differs from the frozen smoke; use a new name")
    return main, pilot


async def run_briefs(
    path: Path,
    *,
    smoke: bool,
    dry_run: bool,
    report_only: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
    buyer_mode: str | None = None,
    confidence: float | None = None,
    retry_connection_errors: bool = False,
) -> dict[str, Any]:
    from brao.answer.discovery import CONTROL_PHASE
    from brao.calibration.agreement import collect, collection_lock
    from brao.calibration.agreement_plan import describe, forecast, save
    from brao.calibration.brief_control import control_design
    from brao.calibration.company_check import saved_check_plan
    from brao.storage import open_storage
    from brao.storage import schema as tables
    from brao.storage.db import open_engine

    if dry_run and report_only:
        raise ConfigError("choose either --dry-run or --report-only")
    if approve_usd is not None and (not math.isfinite(approve_usd) or approve_usd < 0):
        raise ConfigError("--approve-usd must be finite and nonnegative")
    cfg, study = load_briefs(path)
    tree_saved = saved_check_plan(study, "buyer-tree-agreement") or saved_check_plan(
        study, "buyer-tree-smoke"
    )
    frozen_mode = tree_saved["design"]["modes"]["bb"] if tree_saved else study.fixed_paired_mode
    mode = buyer_mode or cfg.buyer_mode or frozen_mode
    if frozen_mode and mode != frozen_mode:
        raise ConfigError(f"{frozen_mode} buyer mode was frozen; use a new study name")
    generated_orders = any(not b.schedules and len(b.parts.requirements) >= 2 for b in cfg.panels)
    if (
        mode != "scripted"
        or tree_saved
        or (cfg.requirement_order != "all" and generated_orders)
        or any(
            b.competitor_branch and b.competitor_branch.selection == "mentioned" for b in cfg.panels
        )
    ):
        from brao.calibration.buyer_modes import run_modes

        return await run_modes(
            path,
            cfg,
            study,
            scripted_pair=mode == "scripted",
            confidence=confidence,
            retry_connection_errors=retry_connection_errors,
            smoke=smoke,
            dry_run=dry_run,
            report_only=report_only,
            approve_usd=approve_usd,
            echo=echo,
        )
    if retry_connection_errors:
        raise ConfigError("--retry-connection-errors requires a staged buyer tree")
    db = storage_paths(study.calibration).db
    if dry_run or report_only:
        if db.is_file():
            engine = open_engine(db, read_only=True)
        elif report_only:
            raise ConfigError("no saved study for this company check")
        else:
            engine = create_engine("sqlite://")
            tables.metadata.create_all(engine)
    else:
        engine, _ = open_storage(study.calibration)
    try:
        with nullcontext() if dry_run else collection_lock(study):
            if saved_check_plan(study, "buyer-tree-agreement") or saved_check_plan(
                study, "buyer-tree-smoke"
            ):
                raise ConfigError("adaptive buyer mode was frozen; use a new study name")
            main, pilot = paired_plans(cfg, study, engine)
            saved = pilot if smoke else main
            prior = saved or main or pilot
            design = dialogue_design(
                cfg,
                study,
                smoke=smoke,
                confidence=confidence,
                frozen_design=prior["design"] if prior else None,
            )
            control = saved_check_plan(study, CONTROL_PHASE)
            if control and control != control_design(cfg, study, control)[1]:
                raise ConfigError(
                    "original brief or control settings differ from the frozen control plan"
                )
            if report_only and not saved:
                raise ConfigError("no saved plan for this stage")
            plan = saved or forecast(study, engine, design)
            describe(plan, echo, study)
            if dry_run:
                return plan
            if plan["unavailable"]:
                raise ConfigError("; ".join(plan["unavailable"]))
            if not plan["checkpoints"]:
                raise BudgetCapReached("budget cannot fund a complete paired round")
            if report_only:
                filename = "smoke_report.json" if smoke else "agreement_report.json"
                directory = study.calibration.resolve(study.cal.report.out)
                if (directory / filename).is_file():
                    with (directory / filename).open() as stream:
                        recorded: dict[str, Any] = json.load(stream)
                    if recorded["plan"] != plan:
                        raise ConfigError("saved report belongs to another plan")
                    # Preserve the actual stop reason and invocation expense. If the process
                    # crashed while collecting, reconstruct the last complete look below.
                    if all(
                        s["status"] not in ("pending", "collecting")
                        for s in recorded["providers"].values()
                    ):
                        from brao.calibration.funnel import write_company_report

                        write_company_report(study, recorded, design["phase"])
                        echo((directory / Path(filename).with_suffix(".md")).read_text())
                        return recorded
            if not saved:
                with engine.begin() as conn:
                    if smoke:
                        conn.execute(
                            tables.check_plans.insert().values(
                                experiment=cfg.name, stage="brief-smoke", plan=plan
                            )
                        )
                    else:
                        conn.execute(
                            tables.agreement_plans.insert().values(experiment=cfg.name, plan=plan)
                        )
            result = await collect(
                path, study, engine, plan, approve_usd, echo, report_only=report_only
            )
            if smoke and not report_only:
                next_plan = main or forecast(
                    study, engine, dialogue_design(cfg, study, smoke=False, frozen_design=design)
                )
                describe(next_plan, echo, study)
                save(study, "agreement_forecast.json", next_plan)
            return result
    finally:
        engine.dispose()
