"""Collect one fresh buyer dialogue per reviewed order in every complete block."""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, select

from brao.budget.guard import spent
from brao.calibration import primary
from brao.calibration import verification_metrics as vm
from brao.calibration.agreement import CollectionInProgress, collection_lock
from brao.calibration.agreement_plan import describe_dialogue, save
from brao.calibration.answer_verification import RuleBook, attach_saved, rules_for
from brao.calibration.branch_collection import collect_starts, measured_buyer_peak, provider_workers
from brao.calibration.bundle_design import bundle_panel
from brao.calibration.buyer_tree import Box
from brao.calibration.closing_preview import add_closing_previews
from brao.calibration.company_check import bind_check_plan, read_check_plan
from brao.calibration.dialogue_observations import (
    complete_order_blocks,
    funnel,
    observe,
    price_plan,
    read_journal,
    stage_cost,
)
from brao.calibration.dialogue_web import dialogue_web
from brao.calibration.levels import confidence_fields
from brao.calibration.mention_review import reviewed_observation
from brao.calibration.order_catalog import OrderCatalog, catalog
from brao.calibration.report_folder import report_entry
from brao.calibration.report_labels import search_mode_label
from brao.calibration.requirement_order import balanced_order_block
from brao.calibration.routed_scenarios import (
    ScenarioCatalog,
    describe_routes,
    observe_scenario,
    recovery_targets,
)
from brao.category import buyer_selector
from brao.category.scenario_policy import assigned_paths
from brao.config.briefs import BriefStudy
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError, ProvidersUnavailable
from brao.runners.blackbox.measure import branch_buyer_prices
from brao.runners.study import Study
from brao.storage import open_storage, storage_paths
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger, clean, shared_allowance

Json = dict[str, Any]


def _publish(
    engine: Engine,
    blobs: BlobStore,
    study: Study,
    c: OrderCatalog,
    prices: Json,
    receipts: dict[int, Json],
    report: Json,
    book: RuleBook,
) -> Json | None:
    out = study.calibration.resolve(study.cal.report.out)
    name = study.cal.experiment.name
    with engine.connect() as conn:
        conn.exec_driver_sql("BEGIN")
        repairs = t.dialogue_recoveries
        recovered = dict(
            conn.execute(
                select(repairs.c.start, repairs.c.observation).where(
                    repairs.c.experiment == name, repairs.c.stage == c.stage
                )
            ).all()
        )
        labels = read_check_plan(conn, name, "mention-review-" + c.stage) or {}
        recovery: Json = {"receipts": [dict(row, start=i) for i, row in sorted(recovered.items())]}
        if recovered or labels:
            recovery["funnel"] = funnel(
                c,
                [
                    reviewed_observation(recovered.get(i, row), labels)
                    for i, row in receipts.items()
                ],
            )
        if labels:
            recovery["mention_review"] = labels
        document = {
            **report,
            "stage": c.stage,
            "design": c.design,
            "prices": prices,
            "model": next(p.model for p in study.cal.providers if p.name == c.provider),
            "reasoning": next(p.reasoning for p in study.cal.providers if p.name == c.provider),
            "receipts": [dict(row, start=i) for i, row in sorted(receipts.items())],
            "funnel": funnel(c, list(receipts.values())),
            "recovery": recovery,
            "stage_spent_usd": stage_cost(conn, name, c.stage),
            "study_spent_usd": spent(conn, name).total,
        }
        add_closing_previews(conn, blobs, document, c)

        def prepare(snapshot: Json) -> None:
            snapshot["study"] = name
            if book:
                view = vm.order_view(snapshot)
                attach_saved(view, study, engine, blobs, book)
                snapshot["verification"] = view["verification"]

        dialogue_web(conn, blobs, document, {c.box: c}, out, c.stage, render=True, prepare=prepare)
    save(study, c.stage + "_report.json", document)
    return document.get("primary")


def prepare_order_menu(c: OrderCatalog, frozen: Json | None) -> OrderCatalog:
    """Apply the same adaptive continuation choices to a seed and any fresh pairs."""
    if c.mode != "adaptive":
        return c
    c.design.update(buyer_selector.followup_design(frozen))
    if len(c.orders[0]) < 2:
        return c
    # The buyer sees the reviewed alternatives. Only the assigned path gets replies.
    menu = bundle_panel(c, None, {}).catalog
    return replace(c, tree=menu.tree, design={**menu.design, "order_menu": "paired-boundaries-v1"})


async def run_orders(
    path: Path,
    cfg: BriefStudy,
    study: Study,
    *,
    provider: str,
    box: Box,
    brief: str | None,
    competitor: str | None,
    repeats: int | None,
    jobs: int | None,
    confidence: float | None,
    inherit_mode: bool,
    dry_run: bool,
    report_only: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
    routed: ScenarioCatalog | None = None,
    repair: set[int] | None = None,
    extraction_only: bool = False,
    budget_preview: bool = False,
) -> Json | None:
    if dry_run and report_only:
        raise ConfigError("choose --dry-run or --report-only")
    jobs = provider_workers(study, provider, jobs)
    c = routed or catalog(
        cfg,
        study,
        provider,
        box,
        brief,
        None,
        competitor,
        prefer_separate=True,
        allow_single=True,
        independent=True,
        inherit_mode=inherit_mode,
    )
    if not routed and set(c.design["layout"].split(",")) != {"1"}:
        raise ConfigError("brao enumerate needs reviewed paths with one requirement per message")
    out = study.calibration.resolve(study.cal.report.out)
    report_path = out / c.stage / "report.json" if routed else out / (c.stage + "_report.json")
    size = len(c.orders)
    unit = "survey" if routed and c.design["survey"] else "scenario" if routed else "order"
    no_questions = routed and all(
        not topics and end == "stop"
        for key in c.design["scenario_ids"]
        for topics, end, _ in assigned_paths(c.design, key)
    )
    resume_command = (
        "brao check control"
        if c.design.get("control_scenario")
        else "brao run scenarios"
        if routed
        else "brao enumerate"
    )
    if not c.design.get("control_scenario"):
        resume_command += f" --buyer-mode {c.mode}"
    paths = storage_paths(study.calibration)
    if dry_run or report_only:
        if report_only and not paths.db.is_file():
            raise ConfigError(f"no saved {unit} collection for this selection")
        engine = (
            open_engine(paths.db, read_only=True)
            if paths.db.is_file()
            else create_engine("sqlite://")
        )
        if not paths.db.is_file():
            t.metadata.create_all(engine)
        blobs = BlobStore.local(paths.blobs)
    else:
        engine, blobs = open_storage(study.calibration)
    with ExitStack() as stack:
        stack.callback(engine.dispose)
        if not dry_run:
            try:
                stack.enter_context(collection_lock(study))
            except CollectionInProgress:
                if not report_only:
                    raise
                if not report_path.is_file():
                    raise CheckpointRequired(
                        "collection is active; the first report is pending"
                    ) from None
                echo(f"Collection active. Latest published checkpoint: {report_path}")
                return None
        with engine.connect() as conn:
            conn.exec_driver_sql("BEGIN")
            saved = read_check_plan(conn, cfg.name, c.stage)
            if report_only and not saved:
                raise ConfigError(f"no saved {unit} collection for this selection")
            old = saved["design"] if saved else {}
            c.design.update(
                buyer_selector.endpoint_design(cfg.recommendation_endpoint, old or None)
            )
            prices = saved["prices"] if saved else price_plan(cfg, study, conn, c)
            if not routed:
                c = prepare_order_menu(c, old if saved else None)
            target = repeats if repeats is not None else old.get("repeats_per_order")
            if routed:
                target = repeats or cfg.max_rounds
            assigned = (
                {
                    m
                    for end in c.endpoints
                    for node in c.tree.paths[end]
                    for m in (
                        *c.tree.study.buyer_turns[node].modules,
                        *c.tree.study.buyer_turns[node].fallback_modules,
                    )
                }
                if not routed
                else set()
            )
            book = routed.verification_specs if routed else rules_for(cfg, assigned)
            primary_checks: Json = {}
            verify_cost = 0.0
            if cfg.analysis and (not routed or c.stage.startswith("routes-")):
                path_specs = []
                if routed:
                    for key in c.design["scenario_ids"]:
                        depth = max(
                            len(topics) + (end != "stop")
                            for topics, end, _ in assigned_paths(c.design, key)
                        )
                        path_specs.append(primary.Path(key, key, depth))
                else:
                    for topics, end in zip(c.orders, c.endpoints, strict=True):
                        key = ",".join(topics)
                        depth = len(c.design["reviewed_dialogues"][end])
                        path_specs.append(primary.Path(key, topics[0], depth))
                analysis = primary.plan(
                    cfg.analysis,
                    path_specs,
                    collection="scenarios" if routed else "enumerate",
                    provider=provider,
                    box=box,
                    hits_at=cfg.report.hits_at,
                    confidence=confidence,
                    repeats=repeats,
                    frozen=old or None,
                    budget_preview=budget_preview and dry_run,
                    verification_metrics=vm.book_keys(book).values(),
                )
                # Keep the frozen design identical when resuming an existing ledger.
                if not routed and old.get("analysis", {}).get("collection") == "per_order":
                    analysis["collection"] = "per_order"
                for comparison in analysis["comparisons"]:
                    metric, turn = comparison["metric"], str(comparison["turn"])
                    if not metric.startswith(vm.PREFIX):
                        continue
                    # Price a repeated endpoint once, but check every expanded comparison.
                    if f"{metric}:{turn}" not in primary_checks:
                        protocol, estimate = vm.primary_check(
                            book, metric, turn, study=study, buyer=study.cal, provider=provider
                        )
                        primary_checks[f"{metric}:{turn}"] = protocol
                        verify_cost += estimate
                    for selection in comparison["left"] + comparison["right"]:
                        if routed:
                            from brao.calibration.answer_verification import assigned_modules

                            owners = assigned_modules(c.design, selection)
                            if turn != "final":
                                owners = {
                                    m
                                    for topics, _, _ in assigned_paths(c.design, selection)
                                    if int(turn) <= len(topics)
                                    for m in c.design["module_groups"][topics[int(turn) - 1]]
                                }
                        else:
                            end = c.endpoints[[",".join(o) for o in c.orders].index(selection)]
                            route_nodes = c.tree.paths[end]
                            nodes = route_nodes if turn == "final" else [route_nodes[int(turn) - 1]]
                            owners = {m for n in nodes for m in c.tree.study.buyer_turns[n].modules}
                        if not (set(vm.scheduled(book, metric, turn)) & (owners | {"@study"})):
                            raise ConfigError(
                                f"{metric} is not scheduled for {selection} at {turn}"
                            )
                if primary_checks:
                    analysis["verification"] = primary_checks
                c.design["analysis"] = analysis
                confidence = analysis["confidence"]
                if analysis["method"] == "fixed":
                    target = analysis["target"]
                else:
                    target = cfg.analysis.repeats or target
            if not routed:
                # A sequential cap belongs to this invocation, not the frozen analysis.
                sequential = c.design.get("analysis", {}).get("method") == "sequential"
                c.design["repeats_per_order"] = None if sequential else target
            c.design.update(
                **confidence_fields(confidence, old if saved else None),
                budget_usd=old.get("budget_usd", cfg.budget.usd_total),
            )
            if saved and old != c.design:
                raise ConfigError("the selection or settings differ from the frozen orders plan")
            receipts, admitted, allocations = read_journal(conn, cfg.name, c.stage)
            targets: list[Json] = []
            if repair is not None:
                from brao.calibration.recovery_stages import saved_buyer_steps

                records = saved_buyer_steps(conn, cfg.name, provider, box, c.stage)
                targets = recovery_targets(receipts, allocations, records, size, repair)
                if extraction_only:
                    targets = [t for t in targets if t["missing_labels"]]
                limits = {
                    k: max(study.attempt_limit(k), v)
                    for item in targets
                    for k, v in item["network_retries"].items()
                }
                c.tree = replace(
                    c.tree, study=replace(c.tree.study, connection_retry_limits=limits)
                )
            if routed:
                receipts = {i: r for i, r in receipts.items() if r["end_reason"] != "pending"}
            if admitted != set(range(len(admitted))) or admitted != allocations.keys():
                raise ConfigError("the saved orders have an incomplete allocation journal")
            initial = spent(conn, cfg.name)
            peak = (
                measured_buyer_peak(conn, cfg.name, c.stage, provider, c.design["harness_hash"])
                if box == "bb"
                else None
            )

        invocation = cfg.budget.confirm_above_usd if approve_usd is None else approve_usd

        def allowance() -> float:
            paid = spent(engine, cfg.name)
            available = min(
                cfg.budget.usd_total - paid.total, invocation - (paid.total - initial.total)
            )
            if cfg.budget.usd_per_provider is not None:
                available = min(
                    available, cfg.budget.usd_per_provider - paid.by_provider.get(provider, 0.0)
                )
            return max(0.0, available)

        def block_price() -> float:
            if no_questions:
                return 0.0
            paid = sum(row["cost_usd"] for row in receipts.values())
            typical = paid / len(receipts) if paid > 0 else prices["estimated_start_usd"]
            return size * (float(typical) + verify_cost)

        def checkpoint(status: str, complete: int) -> Json | None:
            if routed:
                from brao.calibration.scenario_funnel import publish_scenarios

                return publish_scenarios(engine, blobs, study, routed, complete * size, status)
            return _publish(
                engine,
                blobs,
                study,
                c,
                prices,
                receipts,
                {
                    "status": status,
                    "complete_starts": complete * size,
                    "complete_blocks": complete,
                    "admitted_starts": len(admitted) * size,
                    "next_block_estimated_usd": block_price(),
                },
                book,
            )

        complete = complete_order_blocks(receipts, admitted, size)
        verify_rules = (
            routed.verification_specs
            if routed and c.stage.startswith(("routes-", "control-route-")) and repair is None
            else book
            if not routed and primary_checks and repair is None
            else {}
        )
        attempted_claims: set[str] = set()

        async def verify_checkpoint() -> Json | None:
            if verify_rules:
                from brao.calibration.answer_verification import verify_report

                remaining = max(0.0, invocation - (spent(engine, cfg.name).total - initial.total))
                await verify_report(
                    cfg,
                    study,
                    out / c.stage / "report.json",
                    provider,
                    dry_run,
                    remaining,
                    echo,
                    attempted=attempted_claims,
                    only_primary=not routed,
                )
                if primary_checks and not dry_run:
                    return checkpoint("collecting", complete)
            return None

        echo(
            f"{cfg.name} | {provider}/{search_mode_label(box)} | {c.mode} buyer | "
            f"{size} {unit}{'s' if size != 1 else ''} | "
            f"one fresh dialogue per {unit} per block | next block estimate ${block_price():.2f}"
        )
        echo(study.cal.model_summary(provider, whitebox=box == "wb"))
        diagnosis = {
            "collection": "scenarios",
            "buyer_mode": c.mode,
            "stage": c.stage,
            "admitted": len(admitted) * size,
            "dialogues": targets,
            "eligible": sum(t["eligible"] for t in targets),
            "estimated_usd_at_full_start_price": sum(t["eligible"] for t in targets)
            * prices["estimated_start_usd"],
            "invocation_spent_usd": 0.0,
        }
        if repair is not None and (dry_run or not any(t["eligible"] for t in targets)):
            return diagnosis
        if dry_run:
            if budget_preview and initial.unpriced:
                raise ConfigError("budget precision unavailable while study charges are unpriced")
            if "analysis" in c.design:
                primary.describe(c.design["analysis"], echo)
            if routed and not budget_preview:
                describe_routes(c.design, echo, routed.scenario_labels)
                if c.design["survey"]:
                    echo(
                        "Survey paths: "
                        + json.dumps(c.design["survey"]["paths"], ensure_ascii=False)
                    )
            elif not budget_preview:
                for endpoint in c.endpoints:
                    prompts = clean(c.design["reviewed_dialogues"][endpoint])
                    echo(describe_dialogue(study, endpoint, prompts, show_path=True))
                for policy in c.design.get("mentioned_comparisons", {}).values():
                    echo("  Closing conditions: " + json.dumps(policy["conditions"]))
                    echo(
                        "  If unmet: "
                        + (
                            "stop after the last reply"
                            if policy.get("fallback") == "stop"
                            else "ask the original open question"
                        )
                    )
            left = max(0.0, cfg.budget.usd_total - initial.total)
            if cfg.budget.usd_per_provider is not None:
                left = min(
                    left,
                    max(0.0, cfg.budget.usd_per_provider - initial.by_provider.get(provider, 0.0)),
                )
            echo(
                f"Study ceiling ${cfg.budget.usd_total:.2f}, already spent ${initial.total:.2f}. "
                f"Available for {provider}: ${left:.2f}."
            )
            if approve_usd is not None:
                left = min(left, approve_usd)
            if "analysis" in c.design:
                primary.describe_funding(
                    c.design["analysis"],
                    complete,
                    target,
                    block_price(),
                    left,
                    echo,
                    budget_usd=approve_usd if budget_preview else None,
                )
            if target and not budget_preview:
                blocks_left = max(0, target - complete)
                echo(
                    f"Target {target} per {unit} ({target * size} starts). "
                    f"Estimate for {blocks_left} remaining whole blocks: "
                    f"${blocks_left * block_price():.2f}."
                )
                price = block_price()
                if routed:
                    affordable = (
                        blocks_left
                        if no_questions
                        else min(blocks_left, int(left / price))
                        if price > 0
                        else 0
                    )
                    echo(
                        f"Estimated starts within remaining funds: {affordable * size} of "
                        f"{blocks_left * size} remaining, at the current block price."
                    )
            elif not budget_preview:
                echo("Collect complete blocks within budget.")
            if len(admitted) > complete:
                echo("An admitted block is unfinished. Resume its saved steps first.")
            if primary_checks:
                echo(
                    f"Primary verification · forecast per start ${verify_cost:.4f} included "
                    "(per factual endpoint, 8,000 input bytes plus output allowance). "
                    "Source checks are local. Other configured checks are priced on saved replies."
                )
            if verify_rules:
                echo(
                    "Fact verification runs automatically after each block under the same "
                    "approval. Dialogue estimates cover collection. Extraction is priced "
                    "on saved replies."
                )
                if report_path.is_file():
                    await verify_checkpoint()
            return None
        if report_only:
            prior_status = "saved checkpoint"
            if report_path.is_file():
                previous = json.loads(report_path.read_text())
                if routed:
                    unchanged = (
                        previous["complete"] == complete * size
                        and previous["admitted"] == len(admitted) * size
                    )
                else:
                    unchanged = previous.get("complete_starts") == complete * size and len(
                        previous["receipts"]
                    ) == len(receipts)
                if unchanged:
                    prior_status = previous["status"]
            checkpoint(prior_status, complete)
        else:
            if initial.unpriced:
                raise ConfigError("study contains unpriced charges")
            if not saved and not no_questions and not admitted and allowance() < block_price():
                checkpoint("next complete block exceeds available budget", 0)
                raise BudgetCapReached(
                    f"next complete block exceeds available budget (estimate ${block_price():.2f})"
                )
            bind_check_plan(study, c.stage, {"design": c.design, "prices": prices}, save=True)
            uses_selector = bool(prices["selector_count"]) and not no_questions
            if uses_selector and allowance() > 0 and (target is None or complete < target):
                buyer_selector.runtime()
                issues = study.pricing.problems([("llm", c.selector)], today=dt.date.today())
                if issues:
                    raise ConfigError(", ".join(issues))
            if box == "bb":
                stack.enter_context(branch_buyer_prices(peak))
            async with Ledger(engine, blobs, study.pricing) as ledger:
                observer = (
                    partial(
                        observe_scenario,
                        path,
                        routed,
                        extraction_only=extraction_only,
                        repair_competitors=repair is not None,
                    )
                    if routed
                    else partial(observe, path, c)
                )

                async def collect(start: int, order: int, funded: bool) -> Json | None:
                    return await observer(
                        ledger,
                        start,
                        order,
                        cfg,
                        allowance,
                        prices["answer_usd"],
                        echo,
                        collect=funded,
                    )

                def record(start: int, row: Json) -> None:
                    with engine.begin() as writer:
                        writer.execute(
                            t.dialogue_starts.insert()
                            .prefix_with("OR REPLACE" if routed else "OR ABORT")
                            .values(
                                experiment=cfg.name, stage=c.stage, start=start, observation=row
                            )
                        )
                    receipts[start] = row

                if repair is not None:
                    assignments = [
                        (t["dialogue_id"], t["assignment"]) for t in targets if t["eligible"]
                    ]
                    try:
                        with shared_allowance(allowance):
                            await collect_starts(
                                assignments, jobs, True, allowance, collect, record
                            )
                    finally:
                        checkpoint("recovery", complete_order_blocks(receipts, admitted, size))
                    with engine.connect() as conn:
                        latest, _, _ = read_journal(conn, cfg.name, c.stage)
                        records = saved_buyer_steps(conn, cfg.name, provider, box, c.stage)
                        remaining = recovery_targets(latest, allocations, records, size, repair)
                    return {
                        **diagnosis,
                        "remaining": remaining,
                        "invocation_spent_usd": spent(engine, cfg.name).total - initial.total,
                    }
                status = "target reached"
                try:
                    result = None
                    if receipts and (verify_rules or c.design.get("analysis")):
                        result = checkpoint("collecting", complete)
                        result = await verify_checkpoint() or result
                    while target is None or complete < target:
                        if complete == len(admitted) and primary.stop(result):
                            status = "primary precision reached"
                            break
                        if complete == len(admitted):
                            quote = block_price()
                            available = allowance()
                            if not no_questions and (available < quote or quote <= 0):
                                status = "next complete block exceeds available budget"
                                if not complete:
                                    raise BudgetCapReached(f"{status} (estimate ${quote:.2f})")
                                break
                            # Calibrate on one block, then fill up to the worker limit.
                            blocks = math.ceil(jobs / size) if complete else 1
                            if not no_questions:
                                blocks = min(blocks, int(available / quote))
                            if target is not None:
                                blocks = min(blocks, target - complete)
                            with engine.begin() as writer:
                                for block in range(complete, complete + blocks):
                                    order = balanced_order_block(
                                        c.design["seed"], c.brief, block, size
                                    )
                                    values = {
                                        "experiment": cfg.name,
                                        "stage": c.stage,
                                        "wave": block,
                                    }
                                    writer.execute(t.dialogue_waves.insert().values(**values))
                                    allocations[block] = {"orders": list(order)}
                                    writer.execute(
                                        t.dialogue_allocations.insert().values(
                                            **values, allocation=allocations[block]
                                        )
                                    )
                                    admitted.add(block)
                        assignments = [
                            (block * size + offset, index)
                            for block in range(complete, len(admitted))
                            for offset, index in enumerate(allocations[block]["orders"])
                            if block * size + offset not in receipts
                        ]
                        with shared_allowance(allowance):
                            await collect_starts(
                                assignments, jobs, uses_selector, allowance, collect, record
                            )
                        complete = complete_order_blocks(receipts, admitted, size, complete)
                        if complete < len(admitted):
                            raise CheckpointRequired(
                                f"Saved steps can resume with {resume_command}."
                            )
                        echo(
                            f"{complete} per {unit} | {complete * size} dialogues | "
                            f"study spent ${spent(engine, cfg.name).total:.2f}"
                        )
                        if target is None and not any(r["cost_usd"] > 0 for r in receipts.values()):
                            raise CheckpointRequired(
                                "no measured dialogue cost to plan the next block"
                            )
                        result = checkpoint("collecting", complete)
                        result = await verify_checkpoint() or result
                except (BudgetCapReached, CheckpointRequired, ProvidersUnavailable) as exc:
                    checkpoint(str(exc), complete_order_blocks(receipts, admitted, size, complete))
                    raise
                checkpoint(status, complete)
                echo(status)
        echo(f"Dialogue report: {report_path}")
        directory = out / c.stage
        if not routed or c.stage.startswith("routes-"):
            directory = report_entry(directory, "scenarios" if routed else "enumerate", c.mode)
        echo(f"Report folder: {directory}")
    return None
