"""Matched studies of separate versus grouped requirements on reviewed dialogues."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable
from contextlib import AsyncExitStack, ExitStack
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine

from brao.budget.guard import Spent, spent
from brao.calibration.agreement import CollectionInProgress, collection_lock
from brao.calibration.agreement_plan import save
from brao.calibration.branch_collection import (
    measured_buyer_peak,
)
from brao.calibration.bundle_design import (
    OrderMode,
    bundle_panel,
    bundle_stage,
    fixed_order,
    named_pair,
)
from brao.calibration.bundle_preview import describe_mode_quotes, matched_prices, mode_comparison
from brao.calibration.bundle_run import describe_bundling, run_bundles
from brao.calibration.buyer_tree import Box
from brao.calibration.company_check import bind_check_plan, read_check_plan
from brao.calibration.dialogue_observations import observe, price_plan, read_journal, stage_cost
from brao.calibration.levels import confidence_fields
from brao.calibration.order_catalog import catalog
from brao.calibration.report_labels import search_mode_label
from brao.category import buyer_selector
from brao.config.briefs import BriefStudy
from brao.errors import ConfigError
from brao.runners.blackbox.measure import branch_buyer_prices
from brao.runners.study import Study
from brao.storage import open_storage, storage_paths
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger, shared_allowance

Json = dict[str, Any]


async def run_bundle_study(
    path: Path,
    cfg: BriefStudy,
    study: Study,
    *,
    provider: str,
    box: Box,
    brief: str | None,
    one_block: bool = False,
    jobs: int | None = None,
    bundle_pair: str | None = None,
    scenario: str | None = None,
    order_mode: OrderMode | None = None,
    compare_order_prices: bool = False,
    layout: str | None,
    competitor: str | None,
    budget_usd: float | None,
    tolerance_pp: float | None,
    confidence: float | None,
    dry_run: bool,
    report_only: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
) -> Json:
    if dry_run and report_only:
        raise ConfigError("choose --dry-run or --report-only")
    if approve_usd is not None and (not math.isfinite(approve_usd) or approve_usd < 0):
        raise ConfigError("--approve-usd must be finite and nonnegative")
    pair = named_pair(bundle_pair) if bundle_pair is not None else None
    if scenario is not None:
        if not pair or order_mode == "all":
            raise ConfigError("--scenario requires --bundle-pair on one representative order")
        target = next(
            (
                t
                for t in study.buyer_turns.values()
                if t.final and f"{t.brief}/{t.scenario}" == scenario
            ),
            None,
        )
        if target is None or not target.requirement_groups:
            raise ConfigError("choose a reviewed dialogue --scenario with separate requirements")
        if brief and brief != target.brief:
            raise ConfigError(f"--scenario {scenario} belongs to brief {target.brief}")
        if competitor and competitor.casefold() != (target.competitor or "").casefold():
            raise ConfigError(f"--competitor differs from the ending of --scenario {scenario}")
        brief, competitor = target.brief, target.competitor
        if any(len(group) != 1 for group in target.requirement_groups):
            raise ConfigError("--scenario must present each requirement in a separate message")
        layout = ",".join("1" for _ in target.requirement_groups)
    c = catalog(
        cfg,
        study,
        provider,
        box,
        brief,
        layout,
        competitor,
        prefer_separate=True,
        allow_single=True,
    )
    order_stage = c.stage
    manual_order = None
    if scenario is not None and pair is not None:
        reviewed = {
            end.rsplit("/", 1)[0]: order
            for end, order in zip(c.endpoints, c.orders, strict=True)
            if any(set(edge) == set(pair) for edge in pairwise(order))
        }
        manual_order = reviewed.get(scenario)
        if manual_order is None:
            raise ConfigError(
                "choose a reviewed --scenario with the two requirements adjacent: "
                + (", ".join(reviewed) or "none for this ending")
            )
        order_mode = "fixed"
    c.stage = bundle_stage(order_stage, pair, "all", scenario)
    concurrency = next(
        (n for name, n in study.cal.design.concurrency.items() if name == provider), 1
    )
    if jobs is not None and not 1 <= jobs <= concurrency:
        raise ConfigError(
            f"--jobs must be between 1 and the configured provider limit {concurrency}"
        )
    jobs = jobs or concurrency
    paths = storage_paths(study.calibration)
    read_only = dry_run or report_only
    if read_only:
        if paths.db.is_file():
            engine = open_engine(paths.db, read_only=True)
        else:
            engine = create_engine("sqlite://")
            t.metadata.create_all(engine)
        blobs = BlobStore.local(paths.blobs)
    else:
        engine, blobs = open_storage(study.calibration)
    try:
        with ExitStack() as locks:
            write_report = not dry_run
            if not dry_run and paths.db.is_file():
                try:
                    locks.enter_context(collection_lock(study))
                except CollectionInProgress:
                    if not report_only:
                        raise
                    write_report = False
            # One WAL snapshot gives a live reader the same ceiling, receipts and costs at
            # the same moment, even if a concurrent collector raises its budget.
            with engine.connect() as snapshot:
                snapshot.exec_driver_sql("BEGIN")
                saved = read_check_plan(snapshot, cfg.name, c.stage)
                fixed_stage = bundle_stage(order_stage, pair, "fixed", scenario)
                saved_fixed = read_check_plan(snapshot, cfg.name, fixed_stage)
                if order_mode is None and saved and saved_fixed:
                    raise ConfigError(
                        "Both order modes have saved studies. "
                        "Select --orders representative or all."
                    )
                mode = order_mode or ("all" if saved else "fixed")
                if mode == "fixed":
                    c.stage, saved = fixed_stage, saved_fixed
                if saved and saved["design"]["bundling"].get("order_mode") != mode:
                    raise ConfigError("the saved bundling plan must record its selected order mode")
                if saved and c.mode != saved["design"]["buyer_mode"]:
                    # Reuse the buyer chosen for this exact bundling experiment.
                    saved_cfg = cfg.model_copy(update={"buyer_mode": saved["design"]["buyer_mode"]})
                    c = replace(
                        catalog(
                            saved_cfg,
                            study,
                            provider,
                            box,
                            c.brief,
                            c.design["layout"],
                            competitor,
                            allow_single=True,
                        ),
                        stage=c.stage,
                    )
                if report_only and saved is None:
                    raise ConfigError("no saved bundling study for this selection")
                old = saved["design"] if saved else {}
                if c.mode == "adaptive":
                    c.design.update(buyer_selector.followup_design(old if saved else None))
                eligible = [manual_order] if manual_order is not None else c.orders
                c.design.update(
                    buyer_selector.endpoint_design(
                        cfg.recommendation_endpoint, old if saved else None
                    )
                )
                budget = budget_usd if budget_usd is not None else old.get("budget_usd")
                margin = tolerance_pp if tolerance_pp is not None else old.get("tolerance_pp", 10)
                level = confidence_fields(confidence, old if saved else None)["confidence"]
                if budget is None or not math.isfinite(budget) or budget <= 0:
                    raise ConfigError("set a finite positive --budget-usd for this stage")
                if not 0 < margin < 100:
                    raise ConfigError("tolerance must be strictly between 0 and 100")
                price_comparison: Json | None = None
                pricing_catalog = c
                selected = next(b for b in cfg.panels if b.id == c.brief)
                parts = selected.parts
                original_order = tuple(parts.requirements)
                panel = bundle_panel(c, pair, parts.requirements | selected.display.requirements)
                # All stages and selections use the same routing menu. Smoke quotes
                # come from this study's original, measured buyer harness.
                c = replace(c, tree=panel.catalog.tree, design=dict(panel.catalog.design))
                c.design["bundling"] = {
                    "method": "paired-boundaries-v1",
                    "order_mode": mode,
                    "mode": "focused" if pair else "followup",
                    "pair": list(pair) if pair else None,
                    "templates_sha256": panel.fingerprint,
                }
                if scenario is not None:
                    c.design["bundling"]["scenario"] = scenario
                funded_orders = eligible
                if mode == "fixed":
                    chosen = (
                        old["bundling"]["representative"]
                        if saved
                        else fixed_order(eligible, original_order, pair)
                    )
                    c.design["bundling"]["representative"] = chosen
                    funded_orders = [tuple(chosen["order"])]
                d = {**c.design, "budget_usd": budget, "tolerance_pp": margin, "confidence": level}
                if saved and {**old, "budget_usd": budget} != d:
                    raise ConfigError(
                        "selection or thresholds differ from the frozen bundling plan"
                    )
                if saved and budget < old["budget_usd"]:
                    raise ConfigError(
                        "Use --approve-usd for an invocation below the saved lifetime budget."
                    )
                extend = bool(saved and budget > old["budget_usd"])
                if extend and report_only:
                    raise ConfigError("use --dry-run to preview a larger lifetime budget")

                prices = (
                    saved["prices"] if saved else price_plan(cfg, study, snapshot, pricing_catalog)
                )
                price_history = []
                if not saved or compare_order_prices:
                    price_history = matched_prices(snapshot, cfg.name, order_stage, panel)
                    if not saved and price_history:
                        prices = {**prices, "matched_pair_history": price_history}
                plan = {"design": d, "prices": prices}
                if extend:
                    assert saved is not None
                    plan["budget_history_usd"] = [
                        *saved.get("budget_history_usd", [old["budget_usd"]]),
                        budget,
                    ]
                initial = spent(snapshot, cfg.name)
                if initial.unpriced:
                    raise ConfigError("study contains unpriced charges")

                def study_allowance(paid: Spent, stage_remaining: float) -> float:
                    cap = cfg.budget.usd_per_provider
                    return max(
                        0.0,
                        min(
                            stage_remaining,
                            cfg.budget.usd_total - paid.total,
                            cap - paid.by_provider.get(provider, 0.0)
                            if cap is not None
                            else math.inf,
                        ),
                    )

                if compare_order_prices:
                    # Compare two fresh designs at today's checkpoint. The selected study's
                    # saved scope, progress and remaining stage balance are reported separately.
                    price_comparison = mode_comparison(
                        panel,
                        eligible,
                        original_order,
                        pair,
                        prices,
                        price_history,
                        (100 - level) / 100,
                        margin,
                        study_allowance(initial, budget),
                        exact_order=manual_order is not None,
                    )
                initial_stage = stage_cost(snapshot, cfg.name, c.stage)
                journal_stage = panel.catalog.stage
                bundle_spend = stage_cost(snapshot, cfg.name, journal_stage)
                frozen_bundles = read_check_plan(snapshot, cfg.name, journal_stage)
                bundle_journal = read_journal(snapshot, cfg.name, journal_stage)
                peak = (
                    measured_buyer_peak(
                        snapshot,
                        cfg.name,
                        journal_stage,
                        provider,
                        panel.catalog.design["harness_hash"],
                    )
                    if box == "bb" and not read_only
                    else None
                )
            invocation = cfg.budget.confirm_above_usd if approve_usd is None else approve_usd

            def current_stage_spend() -> float:
                if read_only:
                    return initial_stage + bundle_spend
                base = stage_cost(engine, cfg.name, c.stage)
                return base + stage_cost(engine, cfg.name, panel.catalog.stage)

            def available() -> float:
                paid = initial if read_only else spent(engine, cfg.name)
                return study_allowance(paid, budget - current_stage_spend())

            def remaining() -> float:
                return max(
                    0.0,
                    min(available(), invocation - (spent(engine, cfg.name).total - initial.total)),
                )

            def store_plan() -> None:
                nonlocal saved, extend
                if saved is None:
                    bind_check_plan(study, c.stage, plan, save=True)
                    saved = plan
                elif extend:
                    with engine.begin() as conn:
                        conn.execute(
                            t.check_plans.update()
                            .where(
                                t.check_plans.c.experiment == cfg.name,
                                t.check_plans.c.stage == c.stage,
                            )
                            .values(plan=plan)
                        )
                    saved, extend = plan, False

            def validate_selector() -> None:
                if c.mode == "adaptive" and remaining() > 0:
                    buyer_selector.runtime()
                    issues = study.pricing.problems([("llm", c.selector)], today=dt.date.today())
                    if issues:
                        raise ConfigError(", ".join(issues))

            selector_ready = False
            async with AsyncExitStack() as stack:
                ledger = await stack.enter_async_context(Ledger(engine, blobs, study.pricing))
                stack.enter_context(shared_allowance(remaining))
                if box == "bb":
                    stack.enter_context(branch_buyer_prices(peak))

                if not read_only and extend:
                    store_plan()

                async def observe_layout(start: int, index: int, funded: bool) -> Json | None:
                    nonlocal selector_ready
                    if funded and not selector_ready:
                        validate_selector()
                        selector_ready = True
                    return await observe(
                        path,
                        panel.catalog,
                        ledger,
                        start,
                        index,
                        cfg,
                        remaining,
                        prices["answer_usd"],
                        echo,
                        collect=funded,
                    )

                bundle_result, bundle_error = await run_bundles(
                    panel,
                    funded_orders,
                    frozen_bundles,
                    bundle_journal,
                    engine=engine,
                    experiment=cfg.name,
                    prices=prices,
                    alpha=(100 - level) / 100,
                    margin=margin,
                    available=available,
                    remaining=remaining,
                    observe=observe_layout,
                    bind_primary=store_plan,
                    read_only=read_only,
                    one_block=one_block,
                    jobs=jobs,
                    echo=echo,
                )
            report: Json = {
                "design": d,
                "jobs": jobs,
                "budget_history_usd": (saved or plan).get(
                    "budget_history_usd", [old.get("budget_usd", budget)]
                ),
                "budget_extension_pending": extend,
                "prices": prices,
                "stage": c.stage,
                "status": bundle_result["status"],
                "detail": bundle_result["detail"],
                "stage_spent_usd": current_stage_spend(),
                "available_usd": available(),
                "bundling": bundle_result,
            }
            echo(
                f"Requirement bundling | {cfg.company} | {provider}/{search_mode_label(box)} | "
                f"{c.brief} | "
                f"{d['ending'] or 'open recommendation'} | {prices['source']}"
            )
            echo(
                f"Stage ${report['stage_spent_usd']:.4f} spent of ${budget:.2f} | "
                f"${report['available_usd']:.2f} available."
            )
            describe_bundling(report, echo)
            echo(f"Status: {report['status']}. {report['detail']}".rstrip())
            if price_comparison is not None:
                report["order_mode_preview"] = price_comparison
                describe_mode_quotes(price_comparison, echo)
            filename = c.stage + "_report.json"
            if write_report and saved is not None and not extend:
                save(study, filename, report)
                echo(f"Report: {study.calibration.resolve(study.cal.report.out) / filename}")
            elif report_only:
                echo("Live collection in progress. Showing its saved observations.")
            if bundle_error:
                raise bundle_error
            return report
    finally:
        engine.dispose()
