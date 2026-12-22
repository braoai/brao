"""Resume saved dialogues after a network failure or a verified contextual review."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from contextlib import AsyncExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

from sqlalchemy import Connection
from sqlalchemy.dialects.sqlite import insert

from brao.budget.guard import spent
from brao.calibration.agreement import collection_lock
from brao.calibration.agreement_plan import save
from brao.calibration.branch_collection import collect_starts, measured_buyer_peak
from brao.calibration.branch_recovery import (
    Recovery,
    can_resume,
    recovery_inputs,
    recovery_quote,
    unfinished_dialogues,
)
from brao.calibration.bundle_design import bundle_panel
from brao.calibration.buyer_tree import Box
from brao.calibration.company_check import read_check_plan
from brao.calibration.dialogue_observations import (
    complete_order_blocks,
    funnel,
    observe,
    read_journal,
    stage_cost,
)
from brao.calibration.mention_review import (
    load_mention_review,
    reviewed_closings,
    reviewed_observation,
)
from brao.calibration.order_catalog import catalog
from brao.category import buyer_selector
from brao.config.briefs import BriefStudy
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError, ProvidersUnavailable
from brao.runners.blackbox.measure import branch_buyer_prices
from brao.runners.study import Study
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger, shared_allowance

Json = dict[str, Any]


async def recover_answers(
    path: Path,
    cfg: BriefStudy,
    study: Study,
    *,
    provider: str,
    box: Box,
    brief: str | None,
    layout: str | None,
    competitor: str | None,
    dialogues: set[int] | None,
    jobs: int | None,
    apply: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
    mention_review: Path | None = None,
    budget_usd: float | None = None,
) -> Json:
    paths = storage_paths(study.calibration)
    if not paths.db.is_file():
        raise ConfigError("no saved dialogues for this selection")
    c = catalog(
        cfg,
        study,
        provider,
        box,
        brief,
        layout,
        competitor,
        allow_single=True,
        prefer_separate=True,
        inherit_mode=True,
        independent=True,
    )
    concurrency = next(
        (n for name, n in study.cal.design.concurrency.items() if name == provider), 1
    )
    if jobs is not None and not 1 <= jobs <= concurrency:
        raise ConfigError(
            f"--jobs must be between 1 and the configured provider limit {concurrency}"
        )
    engine = open_engine(paths.db, read_only=not apply)
    blobs = BlobStore.local(paths.blobs)
    try:
        with collection_lock(study) if apply else nullcontext():
            with engine.connect() as conn:
                conn.exec_driver_sql("BEGIN")
                saved = read_check_plan(conn, cfg.name, c.stage)
                if saved is None:
                    raise ConfigError("no saved order study for this selection")
                design = saved["design"]
                if design.get("order_menu"):
                    panel = bundle_panel(c, None, {}).catalog
                    c = replace(c, tree=panel.tree, design=panel.design)
                c.design.update(buyer_selector.endpoint_design(cfg.recommendation_endpoint, design))
                if "followup_policy" in design:
                    c.design.update(buyer_selector.followup_design(design))
                if any(design.get(key) != value for key, value in c.design.items()):
                    raise ConfigError(
                        "the current brief or harness differs from the saved dialogues"
                    )
                receipts, admitted, allocations = read_journal(conn, cfg.name, c.stage)
                pending = unfinished_dialogues(conn, cfg.name, c, receipts, allocations, blobs)
                if dialogues and not dialogues <= (receipts.keys() | pending.keys()):
                    raise ConfigError(
                        "choose dialogue IDs with a saved observation or order assignment"
                    )
                review_stage = "mention-review-" + c.stage
                stored_labels = read_check_plan(conn, cfg.name, review_stage) or {}
                labels: dict[str, dict[str, str]] = dict(stored_labels)

                def diagnose(reader: Connection) -> Recovery:
                    audit = recovery_inputs(reader, cfg.name, c, receipts, blobs)
                    if labels:
                        for i, closing in reviewed_closings(
                            reader, blobs, c, receipts, audit.unknowns, labels
                        ).items():
                            audit.unknowns[i].update(status="retryable", reviewed_closing=closing)
                    return audit

                if mention_review is not None:
                    prior = recovery_inputs(conn, cfg.name, c, receipts, blobs)
                    incoming = load_mention_review(
                        mention_review, cfg.name, c, receipts, prior.recovered, blobs
                    )
                    if any(k in labels and labels[k] != v for k, v in incoming.items()):
                        raise ConfigError("review conflicts with a previously accepted label")
                    labels.update(incoming)
                audit = diagnose(conn)
                initial = spent(conn, cfg.name)
                initial_stage = stage_cost(conn, cfg.name, c.stage)
                peak = (
                    measured_buyer_peak(conn, cfg.name, c.stage, provider, design["harness_hash"])
                    if box == "bb" and apply
                    else None
                )
            filename = c.stage + "_report.json"
            out = study.calibration.resolve(study.cal.report.out)
            report_path = out / filename
            report = json.loads(report_path.read_text()) if report_path.is_file() else {}
            if report and report.get("design") != design:
                raise ConfigError("the saved report belongs to a different design")
            if initial.unpriced and apply:
                raise ConfigError("study contains unpriced charges")
            if apply and labels != stored_labels:
                # Freeze each label before collection so a restart uses the same question.
                with engine.begin() as writer:
                    stmt = insert(t.check_plans).values(
                        experiment=cfg.name, stage=review_stage, plan=labels
                    )
                    writer.execute(
                        stmt.on_conflict_do_update(
                            index_elements=["experiment", "stage"],
                            set_={"plan": stmt.excluded.plan},
                        )
                    )
            prices = saved["prices"]
            stage_limit = float(design["budget_usd"]) if budget_usd is None else budget_usd
            invocation = cfg.budget.confirm_above_usd if approve_usd is None else approve_usd

            def available() -> float:
                paid = spent(engine, cfg.name) if apply else initial
                cap = cfg.budget.usd_per_provider
                cost = stage_cost(engine, cfg.name, c.stage) if apply else initial_stage
                limits = [stage_limit - cost, cfg.budget.usd_total - paid.total]
                if cap is not None:
                    limits.append(cap - paid.by_provider.get(provider, 0.0))
                return max(0.0, min(limits))

            def remaining() -> float:
                return max(
                    0.0,
                    min(available(), invocation - (spent(engine, cfg.name).total - initial.total)),
                )

            eligible = {
                i: keys
                for i, keys in audit.eligible(True).items()
                if dialogues is None or i in dialogues
            }
            orders = {i: receipts[i]["order"] for i in eligible}
            for i, partial in pending.items():
                if partial["resumable"] and (dialogues is None or i in dialogues):
                    orders[i] = partial["order"]
                    eligible[i] = {step["run_key"]: step["attempt"] for step in partial["steps"]}
            before_count = len(receipts)
            error = None
            if apply and eligible:
                if c.mode == "adaptive" and remaining() > 0:
                    buyer_selector.runtime()
                    issues = study.pricing.problems([("llm", c.selector)], today=dt.date.today())
                    if issues:
                        raise ConfigError(", ".join(issues))
                limits = {
                    key: max(study.attempt_limit(key), attempt + 1)
                    for keys in eligible.values()
                    for key, attempt in keys.items()
                }
                c.tree = replace(
                    c.tree, study=replace(c.tree.study, connection_retry_limits=limits)
                )
                async with AsyncExitStack() as stack:
                    ledger = await stack.enter_async_context(Ledger(engine, blobs, study.pricing))
                    stack.enter_context(shared_allowance(remaining))
                    if box == "bb":
                        stack.enter_context(branch_buyer_prices(peak))

                    async def resume(start: int, order: int, funded: bool) -> Json | None:
                        obs = await observe(
                            path,
                            c,
                            ledger,
                            start,
                            order,
                            cfg,
                            remaining,
                            prices["answer_usd"],
                            echo,
                            collect=funded,
                            mention_review=labels,
                            repair_competitors=True,
                        )
                        return (
                            obs
                            if obs and (start in pending or obs["outcome"] != "unknown")
                            else None
                        )

                    def record(start: int, obs: Json) -> None:
                        # A start without a receipt completes its original assignment.
                        # A repair of an existing unknown remains supplementary.
                        table = t.dialogue_starts if start in pending else t.dialogue_recoveries
                        with engine.begin() as writer:
                            writer.execute(
                                table.insert().values(
                                    experiment=cfg.name, stage=c.stage, start=start, observation=obs
                                )
                            )
                        if start in pending:
                            receipts[start] = obs

                    try:
                        await collect_starts(
                            sorted(orders.items()),
                            jobs or concurrency,
                            c.mode == "adaptive",
                            remaining,
                            resume,
                            record,
                        )
                    except (BudgetCapReached, ProvidersUnavailable, CheckpointRequired) as exc:
                        error = exc
                with engine.connect() as reader:
                    audit = diagnose(reader)
                    pending = unfinished_dialogues(
                        reader, cfg.name, c, receipts, allocations, blobs
                    )
            resumed = len(receipts) - before_count
            if design.get("method") == "balanced-independent-orders-v1":
                blocks = complete_order_blocks(receipts, admitted, len(c.orders))
                report.update(
                    complete_blocks=blocks,
                    complete_starts=blocks * len(c.orders),
                    admitted_starts=len(admitted) * len(c.orders),
                )
            partials = [
                row for i, row in sorted(pending.items()) if dialogues is None or i in dialogues
            ]
            items = [
                {
                    **item,
                    "status": "needs_review"
                    if item["status"] == "retryable" and not can_resume(item)
                    else item["status"],
                    "in_checkpoint": i < report["complete_starts"]
                    if "complete_starts" in report
                    else None,
                    "path": list(c.orders[item["order"]]),
                }
                for i, item in sorted(audit.unknowns.items())
                if dialogues is None or i in dialogues
            ]
            left = sum(can_resume(item) for item in items)
            status = (
                "recovery preview"
                if not apply
                else "recovery pending"
                if left or any(p["resumable"] for p in partials)
                else "recovery pass complete"
            )
            result = {
                "complete_starts": report.get("complete_starts", len(receipts)),
                "stage": c.stage,
                "status": "recovery interrupted" if error else status,
                "detail": str(error) if error else "",
                "available_usd": available(),
                "unfinished_dialogues": partials,
                "resumed_starts": resumed,
                "recovery": {
                    "unknowns": items,
                    "eligible": left,
                    "forecast": recovery_quote(c, blobs, prices, [*items, *partials]),
                    "invocation_spent_usd": stage_cost(engine, cfg.name, c.stage) - initial_stage
                    if apply
                    else 0.0,
                    "exit_code": int(error.exit_code) if error else 0,
                },
            }
            if apply and (eligible or labels):
                from brao.calibration.closing_preview import add_closing_previews
                from brao.calibration.dialogue_web import dialogue_web

                recorded_provider = next(p for p in study.cal.providers if p.name == c.provider)
                report.update(
                    model=recorded_provider.model,
                    reasoning=recorded_provider.reasoning,
                    design=design,
                    stage=c.stage,
                    prices=prices,
                    receipts=[dict(r, start=i) for i, r in sorted(receipts.items())],
                )
                report.setdefault("status", "saved")
                report.setdefault("funnel", funnel(c, list(receipts.values())))
                if resumed:
                    report.update(
                        status="saved checkpoint", funnel=funnel(c, list(receipts.values()))
                    )
                if design.get("method") == "balanced-independent-orders-v1":
                    report.update(
                        stage_spent_usd=stage_cost(engine, cfg.name, c.stage),
                        study_spent_usd=spent(engine, cfg.name).total,
                    )
                report["recovery"] = {
                    **result["recovery"],
                    "receipts": [dict(r, start=i) for i, r in sorted(audit.recovered.items())],
                    "funnel": funnel(
                        c,
                        [
                            reviewed_observation(audit.recovered.get(i, r), labels)
                            for i, r in receipts.items()
                        ],
                    ),
                }
                if labels:
                    report["recovery"]["mention_review"] = labels
                with engine.connect() as reader:
                    add_closing_previews(reader, blobs, report, c)
                    dialogue_web(reader, blobs, report, {box: c}, out, c.stage, render=True)
                save(study, filename, report)
            return result
    finally:
        engine.dispose()
