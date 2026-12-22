"""Fresh scripted/adaptive comparisons and adaptive BB/WB studies on reviewed buyer paths."""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
from sqlalchemy import Engine, create_engine, func, select

from brao.budget.guard import spent
from brao.budget.pricing import Usage
from brao.calibration.agreement import CollectionInProgress, collection_lock
from brao.calibration.agreement_metrics import company_intervals
from brao.calibration.agreement_plan import describe, forecast, frozen, save
from brao.calibration.brief_study import brief_snapshot
from brao.calibration.buyer_tree import Box, DialogueRunner, Tree
from brao.calibration.company_check import bind_check_plan, saved_check_plan
from brao.calibration.funnel import CompanyFunnel, write_company_report
from brao.calibration.levels import confidence_fields
from brao.calibration.list_order import ListOrder
from brao.calibration.report_labels import SEARCH_MODE_PAIR
from brao.calibration.requirement_order import (
    assigned_ends,
    dialogue_counts,
    order_design,
    order_results,
    order_rotation,
)
from brao.category import buyer_selector
from brao.category.dialogues import FIRST_MESSAGE, comparison_design, smoke_endpoints
from brao.config.briefs import BriefStudy
from brao.config.hashing import canonical_json, harness_hash, sha256_hex
from brao.errors import (
    BraoError,
    BudgetCapReached,
    CheckpointRequired,
    ConfigError,
    ProviderCapReached,
    ProvidersUnavailable,
)
from brao.runners.study import Study
from brao.storage import open_storage, storage_paths
from brao.storage import schema as tables
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger, clean
from brao.vendors.match import registry_hash
from brao.web.fetch import shared_robots_cache


@dataclass(frozen=True)
class ScenarioSelection:
    kind: Literal["agreement", "smoke"]
    provider: str
    boxes: tuple[Box, ...]
    scenarios: tuple[str, ...] = ()
    repeats: int | None = None

    @property
    def stage(self) -> str:
        box = self.boxes[0] if len(self.boxes) == 1 else "both"
        base = f"{self.kind}-{self.provider}-{box}"
        if not self.scenarios:
            return base
        return base + "-" + sha256_hex(canonical_json(sorted(self.scenarios)))[:16]


def design(
    cfg: BriefStudy,
    study: Study,
    provider: str | None,
    box: Box | None,
    smoke: bool,
    *,
    scripted_pair: bool = False,
    frozen_endpoint: dict[str, Any] | None = None,
    read_frozen_budget: bool = False,
    confidence: float | None = None,
    list_order: ListOrder | None = None,
    blocks: int | None = None,
    selection: ScenarioSelection | None = None,
) -> dict[str, Any]:
    if provider and provider not in cfg.providers:
        raise ConfigError(f"{provider} is not selected in the brief study")
    ends = [t for t in study.buyer_turns.values() if t.final]
    if selection and selection.scenarios:
        available = {f"{t.brief}/{t.scenario}": t for t in ends}
        unknown = set(selection.scenarios) - available.keys()
        if unknown:
            raise ConfigError(
                f"unknown --scenario {', '.join(sorted(unknown))}. "
                f"Available: {', '.join(available)}"
            )
        ends = [t for key, t in available.items() if key in selection.scenarios]
    if box is not None:
        ends = [t for t in ends if t.index > 0]
        if not ends:
            raise ConfigError("comparing buyer modes requires a brief with follow-up messages")
    rotation: dict[str, Any] = {}
    focus: dict[str, Any] = {}
    max_rounds = 1 if smoke else cfg.max_rounds
    if selection and selection.repeats is not None:
        max_rounds = selection.repeats
    if list_order:
        block_count = blocks or (frozen_endpoint or {}).get("list_order", {}).get("blocks", 1)
        max_rounds = block_count * len(list_order.orders)
        rotation[list_order.brief] = {
            "orders": list_order.orders,
            "paths": list_order.paths,
            "clause": list_order.clause,
            "assignment_key": list_order.stage,
        }
        focus["list_order"] = {
            "brief": list_order.brief,
            "scenario": list_order.scenario,
            "clause": list_order.clause,
            "outer_groups": [list(g) for g in list_order.groups],
            "items": list_order.labels,
            "blocks": block_count,
        }
    elif selection is None and cfg.requirement_order != "all":
        ends, rotation = order_design(cfg, ends)
    if smoke:
        ends = smoke_endpoints(ends, cfg.panels[0].id)
        # A smoke exercises a single example. Freeze the policy for its main run.
    active = rotation if not smoke else {}
    names = [provider] if provider else list(cfg.providers)
    boxes: dict[str, Box] = {"scripted": box, "adaptive": box} if box else {"bb": "bb", "wb": "wb"}
    if list_order:
        # Item permutations are independent native dialogues. A paired study has a
        # different frozen design and cannot be resumed as a native-only collection.
        boxes = {"bb": "bb"}
    if selection:
        boxes = {arm: arm for arm in selection.boxes}
    modes = {key: "scripted" if key == "scripted" else "adaptive" for key in boxes}
    if scripted_pair:
        modes = dict.fromkeys(boxes, "scripted")
    elif cfg.enumerate:
        focus.update(buyer_selector.followup_design(frozen_endpoint))
    endpoints = [t.id for t in ends]
    trees = {
        key: Tree.compile(study, endpoints, shared=modes[key] == "adaptive" and not list_order)
        for key in boxes
    }
    counts = {key: dialogue_counts(tree, active) for key, tree in trees.items()}
    turns = {key: c[0] for key, c in counts.items()}
    selectors, prices, hashes = {}, {}, {}
    for name in names:
        p = study.cal.provider(name)
        if not p or ("wb" in boxes.values() and not p.whitebox):
            raise ConfigError(f"no requested harness configured for {name}")
        selectors[name] = cfg.roles(name).buyer
        model = selectors[name]
        prior = study.pricing.cost(Usage("llm", name, model, 6000, cfg.selector_max_tokens))
        if prior is None:
            raise ConfigError(f"selector model {model} needs token pricing")
        prices[name] = prior
        hashes[name] = {
            h: harness_hash(
                study.calibration,
                study.category,
                provider=name,
                harness=h,
                intents_hash=study.intents_hash,
            )
            for h in set(boxes.values())
        }
    if "wb" in boxes.values() and study.cal.web.mode == "replay":
        raise ConfigError("buyer dialogue studies require live or record white-box web mode")
    phase = f"compare-modes-{provider}-{box}" if box else "smoke" if smoke else "agreement"
    if selection:
        phase = selection.stage
        focus["collection"] = selection.kind
    if list_order:
        phase = list_order.stage
        focus["smoke_hashes"] = {
            name: {
                h: harness_hash(
                    study.calibration,
                    study.category,
                    provider=name,
                    harness=h,
                    intents_hash=list_order.base_intents_hash,
                )
                for h in set(boxes.values())
            }
            for name in names
        }
    comparison = comparison_design(
        cfg,
        {turn.id: turn for turn in ends} if selection else study.buyer_turns,
    )
    if comparison.get("competitor_branches"):
        comparison["comparison_rule_sha256"] = sha256_hex(buyer_selector.COMPARISON_RULE)
    limits = frozen_endpoint if read_frozen_budget and frozen_endpoint else {}
    return {
        **confidence_fields(confidence, frozen_endpoint),
        "method": "scenario-tree-v1",
        **buyer_selector.endpoint_design(cfg.recommendation_endpoint, frozen_endpoint),
        "phase": phase,
        "experiment": cfg.name,
        "boxes": boxes,
        "modes": modes,
        "providers": names,
        "company_vendor": cfg.company,
        "cases": len(ends),
        **comparison,
        "first_message": FIRST_MESSAGE,
        **study.mention_design,
        "case_ids": endpoints,
        **focus,
        **(
            {"order_assignment": "balanced-orders-v1", "order_rotation": active} if rotation else {}
        ),
        "formulations": 1,
        "hashes": hashes,
        "briefs": {
            b.id: brief_snapshot(b)
            for b in cfg.panels
            if not list_order or b.id == list_order.brief
        },
        "dialogues": {
            t.id: [
                {
                    "id": t.at(i),
                    "text": clean(study.buyer_turns[t.at(i)].text),
                    **({"shared_step": True} if study.buyer_turns[t.at(i)].shared_step else {}),
                }
                for i in range(t.index + 1)
            ]
            for t in ends
        },
        "product_fit": "Seller supplies briefs their company can serve.",
        "turn_counts": turns,
        "turns_per_arm": max(turns.values()),
        "selectors": selectors,
        "selector_counts": {k: counts[k][1] if modes[k] == "adaptive" else 0 for k in trees},
        "selector_prior_usd": prices,
        "rubric_sha256": sha256_hex(buyer_selector.RUBRIC),
        "scenario_version": "1.6.1",
        "selector_max_tokens": cfg.selector_max_tokens,
        "max_rounds": max_rounds,
        "registry_sha256": registry_hash(study.pack.vendors),
        "k": study.cat.answer.k,
        "seed": study.cal.experiment.seed,
        **study.cal.design.agreement.model_dump(),
        "usd_total": limits.get("usd_total", cfg.budget.usd_total),
        "usd_per_provider": limits.get("usd_per_provider", cfg.budget.usd_per_provider),
    }


async def point(
    path: Path,
    study: Study,
    ledger: Ledger,
    plan: dict[str, Any],
    name: str,
    n: int,
    remaining: Callable[[], float],
    echo: Callable[[str], None],
    *,
    collect: bool,
    start: int = 0,
) -> dict[str, Any]:
    d = plan["design"]
    ends = d["case_ids"]
    arms = tuple(d["boxes"])
    matrix = np.full((n, len(arms), len(ends)), np.nan)
    assigned = np.zeros((n, len(ends)), dtype=bool)
    funnel = CompanyFunnel(
        study.buyer_turns,
        ends,
        d["k"],
        d["company_vendor"],
        study.product_matcher(),
        storage_paths(study.calibration).blobs,
        n,
        arms=arms,
        mention_target=study.mention_target,
    )
    pruned: dict[tuple[str, str, str, int], int] = {}
    earlier: dict[tuple[str, str, str, int], tuple[str, int | None, str, int]] = {}
    routing: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    # Each list-order assignment gives its selector a single reviewed continuation.
    # Other orderings of the same words are experimental arms, not buyer choices.
    trees = {
        k: Tree.compile(
            study,
            ends,
            shared=d["modes"][k] == "adaptive" and "list_order" not in d,
        )
        for k in arms
    }
    briefs = {k: b["text"] for k, b in d["briefs"].items()}
    for repeat in range(start, n):
        selected = set(assigned_ends(d, repeat))
        assigned[repeat] = [end in selected for end in ends]
        # Counterbalance which arm goes first if a budget stop interrupts a pair.
        order = arms if repeat % 2 == 0 else arms[::-1]
        for arm in order:
            tree = trees[arm]
            scheduled = {node for end in selected for node in tree.paths[end]}
            phase = d["phase"] if arm in ("bb", "wb") else d["phase"] + "-" + arm
            runner = DialogueRunner(
                tree,
                ledger,
                name,
                d["boxes"][arm],
                d["modes"][arm],
                phase,
                repeat,
                d["selectors"][name],
                d["selector_max_tokens"],
                remaining,
                continue_on_skip="followup_policy" in d,
                count_redundant_final=d["recommendation_endpoint"] == "last_substantive",
            )
            await runner.walk(
                path,
                briefs,
                collect=collect,
                echo=echo,
                price=plan["arm_prices"][name][arm]["answer_usd"],
                scheduled=scheduled,
            )
            if collect:
                continue
            for depth, level in enumerate(tree.levels):
                for key in level:
                    if key not in scheduled:
                        continue
                    record = runner.replies.get(key)
                    ending = runner.endings.get(key)
                    if ending and ending.kind == "unknown":
                        status = "candidate_evidence_unknown"
                    elif key in runner.skipped:
                        status = "skipped"
                    elif key in runner.pruned:
                        status = "unsuitable"
                    elif key not in runner.admitted:
                        status = "ancestor_unreached"
                    elif record is None or record.row.status == "pending":
                        status = "awaiting_collection"
                    else:
                        status = "answered" if record.text is not None else "missing_or_failed"
                    coverage.append(
                        {
                            "arm": arm,
                            "repeat": repeat,
                            "node": key,
                            "depth": depth + 1,
                            "status": status,
                            "run_key": runner.jobs[key].spec.run_key,
                            "answer_blob": record.row.answer_blob if record else None,
                            **({"ending": ending.record()} if ending else {}),
                        }
                    )
            routing.extend(
                {"arm": arm, "repeat": repeat, "node": key, **record}
                for key, record in runner.routing.items()
            )
            for i, end_id in enumerate(ends):
                if end_id not in selected:
                    continue
                end = study.buyer_turns[end_id]
                nodes = tree.paths[end_id]
                for j, node in enumerate(nodes):
                    if node in runner.skipped:
                        funnel.skipped.add((end.at(j), arm, repeat))
                    if reply := runner.replies.get(node):
                        row = SimpleNamespace(
                            **(dict(reply.row._mapping) | {"harness": arm, "intent_id": end.at(j)})
                        )
                        funnel.observe(
                            row,
                            reply.ids,
                            ending=runner.endings.get(node),
                            mention_evidence=reply.mention_evidence,
                            product_grade=reply.product_grade,
                        )
                if previous := runner.answered_closings.get(nodes[-1]):
                    reply = runner.replies[previous]
                    metrics = reply.metrics(d["company_vendor"])
                    rec, rank = metrics["recommended"], metrics["rank"]
                    outcome = (
                        "unknown" if rec is None else "recommended" if rec else "not_recommended"
                    )
                    earlier[end.brief, end.scenario, arm, repeat] = (
                        outcome,
                        rank,
                        reply.row.run_key,
                        nodes.index(previous) + 1,
                    )
                    if rec is not None:
                        matrix[repeat, arms.index(arm), i] = rec
                elif cutoff := next(
                    (turn for turn, node in enumerate(nodes, 1) if node in runner.pruned), None
                ):
                    pruned[end.brief, end.scenario, arm, repeat] = cutoff
                    matrix[repeat, arms.index(arm), i] = 0
                elif (final := runner.replies.get(nodes[-1])) and (
                    rec := final.metrics(d["company_vendor"])["recommended"]
                ) is not None:
                    matrix[repeat, arms.index(arm), i] = rec
    if collect:
        return {}
    counts = assigned.sum(axis=0)
    for end_id, count in zip(ends, counts, strict=True):
        end = study.buyer_turns[end_id]
        for j in range(end.index + 1):
            for arm in arms:
                funnel.rows[end.at(j), arm]["planned"] = int(count)
    outcomes = funnel.dialogue_outcomes()
    for group in outcomes:
        group["pruned"] = 0
        group["from_previous_reply"] = 0
        group["reached_valid"] = group["recommended"] + group["not_recommended"]
        for entry in group["dialogues"]:
            dialogue_key = (group["brief"], group["scenario"], group["harness"], entry["repeat"])
            if dialogue_key in earlier:
                outcome, rank, run_key, number = earlier[dialogue_key]
                entry.update(
                    final_outcome=outcome,
                    final_rank=rank,
                    outcome_source="previous_reply",
                    outcome_run_key=run_key,
                    outcome_turn=number,
                )
                if entry.get("first_unknown_mention_turn", 0) > number:
                    # The entire observed prefix led to this decision. The buyer
                    # did not send the redundant question, so there is no missing turn.
                    entry["first_mention"] = "never"
                    del entry["first_unknown_mention_turn"]
                group["from_previous_reply"] += 1
                group["unknown"] -= 1
                group[outcome] += 1
            elif dialogue_key in pruned:
                entry["final_outcome"] = "pruned"
                if entry.get("first_unknown_mention_turn") == pruned[dialogue_key]:
                    entry["first_mention"] = "never"
                    del entry["first_unknown_mention_turn"]
                group["pruned"] += 1
                group["unknown"] -= 1
        started, hits = group["started"], group["recommended"]
        group["recommendation_bounds_pct"] = (
            [100 * hits / started, 100 * (hits + group["unknown"]) / started] if started else None
        )
    result: dict[str, Any] = {
        "rounds": n,
        "branch_coverage": coverage,
        "funnel": list(funnel.rows.values()),
        "final_outcomes": outcomes,
        "transitions": funnel.transitions(),
        "routing": routing,
        "unknown_or_unstarted": int((np.isnan(matrix) & assigned[:, None, :]).sum()),
    }
    rotation = order_rotation(d)
    if rotation:
        result["item_order" if "list_order" in d else "requirement_order"] = order_results(
            rotation, outcomes, confidence=d["confidence"]
        )
        result["assignments"] = [assigned_ends(d, r) for r in range(n)]
    # Include all attempts, selector reservations and each shared reply once.
    with ledger.engine.connect() as conn:
        for arm in arms:
            phase = d["phase"] if arm in ("bb", "wb") else d["phase"] + "-" + arm
            rows = {
                phase_name: (float(amount or 0.0), missing)
                for phase_name, amount, missing in conn.execute(
                    select(
                        tables.runs.c.phase,
                        func.sum(tables.costs.c.usd),
                        func.count().filter(tables.costs.c.usd.is_(None)),
                    )
                    .outerjoin(tables.costs, tables.runs.c.run_key == tables.costs.c.run_key)
                    .where(
                        tables.runs.c.experiment == d["experiment"],
                        tables.runs.c.provider == name,
                        tables.runs.c.harness == d["boxes"][arm],
                        tables.runs.c.harness_hash == d["hashes"][name][d["boxes"][arm]],
                        tables.runs.c.repeat_idx < n,
                        tables.runs.c.attempt > 0,
                        tables.runs.c.phase.in_(
                            [phase, phase + "-selector", phase + "-extraction"]
                        ),
                    )
                    .group_by(tables.runs.c.phase)
                )
            }
            result.setdefault("costs_by_arm", {})[arm] = {
                "answers_usd": rows.get(phase, (0.0, 0))[0],
                "selector_usd": rows.get(phase + "-selector", (0.0, 0))[0],
                **(
                    {"extraction_repair_usd": rows[phase + "-extraction"][0]}
                    if phase + "-extraction" in rows
                    else {}
                ),
                "priced": phase in rows and not any(missing for _, missing in rows.values()),
            }
    if result["unknown_or_unstarted"] == 0:
        funnel.add_intervals(d["confidence"])
        if "list_order" in d or len(arms) == 1:
            return result
        if not counts.all():
            result["awaiting_orders"] = True
            return result
        primary = [i for i, end in enumerate(ends) if end not in d.get("competitor_branches", {})]
        if d.get("collection") == "agreement":
            primary = list(range(len(ends)))
        hits = np.nansum(matrix, axis=0)
        values = (hits / counts)[:, primary][None, :, :] if rotation else matrix[:, :, primary]
        result.update(
            company_intervals(
                values,
                len(plan["checkpoints_by_provider"][name]),
                d["seed"] + n,
                min_cell_repeats=int(min(counts[primary])) if rotation else None,
                confidence=d["confidence"],
            )
        )
        result["rounds"] = n
        if (tolerance := d.get("tolerance_pp")) is not None:
            lo, hi = result["rmse_interval_pp"]
            result["rmse_vs_tolerance"] = (
                "within tolerance"
                if hi <= tolerance
                else "above tolerance"
                if lo > tolerance
                else "inconclusive"
            )
        result["company_cases"] = [
            {
                "case": end,
                "rounds_per_arm": int(counts[i]),
                "hits": {arm: int(hits[j, i]) for j, arm in enumerate(arms)},
                "difference_pp": 100 * float(hits[1, i] - hits[0, i]) / counts[i],
            }
            for i, end in enumerate(ends)
        ]
    return result


async def run_modes(
    path: Path,
    cfg: BriefStudy,
    study: Study,
    *,
    provider: str | None = None,
    box: Box | None = None,
    scripted_pair: bool = False,
    retry_connection_errors: bool = False,
    tolerance_pp: float | None = None,
    confidence: float | None = None,
    smoke: bool = False,
    dry_run: bool,
    report_only: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
    list_order: ListOrder | None = None,
    blocks: int | None = None,
    selection: ScenarioSelection | None = None,
) -> dict[str, Any]:
    if dry_run and report_only:
        raise ConfigError("choose either --dry-run or --report-only")
    if tolerance_pp is not None and not 0 <= tolerance_pp <= 100:
        raise ConfigError("--tolerance-pp must be between 0 and 100")
    if approve_usd is not None and (not math.isfinite(approve_usd) or approve_usd < 0):
        raise ConfigError("--approve-usd must be finite and nonnegative")
    d = design(
        cfg,
        study,
        provider,
        box,
        smoke,
        scripted_pair=scripted_pair,
        confidence=confidence,
        list_order=list_order,
        blocks=blocks,
        selection=selection,
    )
    paths = storage_paths(study.calibration)
    stage = d["phase"] if box or list_order or selection else "buyer-tree-" + d["phase"]
    filename = d["phase"] + "_report.json"
    saved = saved_check_plan(study, stage)
    engine: Engine
    if dry_run or report_only:
        if paths.db.exists():
            engine = open_engine(paths.db, read_only=True)
        elif report_only:
            raise ConfigError("no saved plan for this stage")
        else:
            engine = create_engine("sqlite://")
            tables.metadata.create_all(engine)
        blobs = BlobStore.local(paths.blobs)
    else:
        engine, blobs = open_storage(study.calibration)
    try:
        with ExitStack() as stack:
            if not (dry_run or report_only):
                stack.enter_context(shared_robots_cache())
            directory = study.calibration.resolve(study.cal.report.out)
            report_path = directory / filename
            if not dry_run:
                try:
                    stack.enter_context(collection_lock(study))
                except CollectionInProgress:
                    if not report_only:
                        raise
                    if not report_path.is_file():
                        raise CheckpointRequired(
                            "Collection active. First checkpoint pending."
                        ) from None
                    echo(f"Collection active. Latest published checkpoint: {report_path}")
                    published: dict[str, Any] = json.loads(report_path.read_text())
                    return published
                saved = saved_check_plan(study, stage)
            other = (
                None
                if box or list_order or selection
                else saved_check_plan(
                    study, "buyer-tree-agreement" if smoke else "buyer-tree-smoke"
                )
            )
            prior_plan = saved or other
            if prior_plan:
                d = design(
                    cfg,
                    study,
                    provider,
                    box,
                    smoke,
                    scripted_pair=scripted_pair,
                    frozen_endpoint=prior_plan["design"],
                    read_frozen_budget=report_only,
                    confidence=confidence,
                    list_order=list_order,
                    blocks=blocks,
                    selection=selection,
                )
            if box:
                d["tolerance_pp"] = (
                    saved["design"].get("tolerance_pp")
                    if tolerance_pp is None and saved
                    else tolerance_pp
                )
            plan = saved or forecast(study, engine, d)
            if plan["design"] != d:
                raise ConfigError("buyer design differs from the frozen plan. Use a new study name")
            if not box and not list_order and not selection:
                if saved_check_plan(study, "brief-smoke") or frozen(engine, cfg.name):
                    raise ConfigError("a different buyer mode was frozen; use a new study name")
                if other and other["design"] != design(
                    cfg,
                    study,
                    None,
                    None,
                    not smoke,
                    scripted_pair=scripted_pair,
                    frozen_endpoint=other["design"],
                    read_frozen_budget=report_only,
                ):
                    raise ConfigError("buyer design differs from the other frozen stage")
            if (
                not box
                and not list_order
                and any(study.buyer_turns[end].scenario == "control" for end in d["case_ids"])
            ):
                from brao.answer.discovery import CONTROL_PHASE
                from brao.calibration.brief_control import control_design

                control = saved_check_plan(study, CONTROL_PHASE)
                if control and control != control_design(cfg, study, control)[1]:
                    raise ConfigError("original brief differs from the frozen control")
            for measured in d["providers"]:
                echo(study.cal.model_summary(measured, whitebox="wb" in d["boxes"].values()))
            describe(plan, echo, study)
            if retry_connection_errors:
                if report_only:
                    raise ConfigError(
                        "--retry-connection-errors applies to collection or --dry-run"
                    )
                table = tables.runs.c
                with engine.connect() as conn:
                    rows = conn.execute(
                        select(table.run_key, table.attempt, table.error).where(
                            table.experiment == cfg.name,
                            table.phase.in_([d["phase"], d["phase"] + "-selector"]),
                            table.status == "failed",
                            table.attempt >= 3,
                            table.answer_blob.is_(None),
                        )
                    )
                    limits = {
                        key: attempt + 1
                        for key, attempt, error in rows
                        if any(
                            token in (error or "").lower()
                            for token in ("apiconnectionerror", "cannot connect to host")
                        )
                    }
                study = replace(study, connection_retry_limits=limits)
                echo(
                    f"Exhausted connection failures eligible for one extra attempt: {len(limits)}."
                )
            if dry_run:
                return plan
            if report_only and not saved:
                raise ConfigError("no saved plan for this stage")
            if plan["unavailable"]:
                raise ConfigError("; ".join(plan["unavailable"]))
            if not plan["checkpoints"]:
                raise BudgetCapReached("remaining budget cannot fund one estimated round")
            initial = spent(engine, cfg.name)
            if initial.unpriced:
                raise ConfigError("experiment contains unpriced charges")
            limit = approve_usd if approve_usd is not None else cfg.budget.confirm_above_usd

            def remaining() -> float:
                return max(0.0, limit - (spent(engine, cfg.name).total - initial.total))

            if not report_only:
                if any(d["selector_counts"].values()):
                    buyer_selector.runtime()
                    for model in d["selectors"].values():
                        issues = study.pricing.problems([("llm", model)], today=dt.date.today())
                        if issues:
                            raise ConfigError("; ".join(issues))
                bind_check_plan(study, stage, plan, save=True)
            scope = (
                f"Only {cfg.company}. RMSE and inter-CCC "
                "compare the per-path probability of reaching a final company recommendation. "
                "A path that ends without a decision contributes zero to this event. "
                "Technical failures remain unknown. Intervals use "
                "independent paired rounds across all paths. Gaussian intervals are approximate."
            )
            if d.get("competitor_branches"):
                scope += (
                    " Agreement weights the ordinary endpoints equally. "
                    "Named competitor forks are reported separately."
                )
            if d.get("mentioned_comparisons"):
                scope += (
                    " Agreement compares both arms under the same rule for choosing "
                    "opponents from their own replies. The opponents can differ by arm."
                )
            if order_rotation(d):
                scope += (
                    " One reviewed order per brief and round is shared by both arms. "
                    "Agreement for each order uses the equally weighted ordinary paths after all "
                    "have observations, with bounded intervals based on the smallest cell count."
                )
            if list_order:
                scope = (
                    f"Final recommendations of {cfg.company} by item order in {list_order.clause}. "
                    "Each permutation starts a fresh native dialogue. "
                    "Inference applies to this fixed dialogue scenario."
                )
            elif len(d["boxes"]) == 1:
                scope = (
                    f"Visibility of {cfg.company} in the selected box. "
                    "Each assigned path contributes its observed replies."
                )
            elif selection and not smoke:
                scope = (
                    f"{SEARCH_MODE_PAIR} agreement for {cfg.company} on the selected scenarios. "
                    "Each mode follows the same assigned paths in its own conversation."
                )
            results: dict[str, Any] = {
                p: {"status": "pending", "checkpoints": [], "last_complete": None}
                for p in d["providers"]
            }
            report: dict[str, Any] = {"plan": plan, "scope": scope, "providers": results}

            def persist() -> None:
                total = spent(engine, cfg.name)
                report.update(
                    spent_usd=total.total,
                    spent_usd_by_provider=total.by_provider,
                    invocation_usd=total.total - initial.total,
                )
                write_company_report(study, report, d["phase"])

            if report_only and report_path.is_file():
                stored: dict[str, Any] = json.loads(report_path.read_text())
                if stored["plan"] != plan:
                    raise ConfigError("saved report belongs to another plan")
                write_company_report(study, stored, d["phase"])
                echo(report_path.with_suffix(".md").read_text())
                return stored
            provider_stops: list[BraoError] = []
            async with (
                buyer_selector.local_session(
                    not report_only and any(d["selector_counts"].values())
                ),
                Ledger(engine, blobs, study.pricing) as ledger,
            ):
                previous = dict.fromkeys(d["providers"], 0)
                for n in plan["checkpoints"]:
                    for name, state in results.items():
                        points = plan["checkpoints_by_provider"][name]
                        if not points:
                            state["status"] = "provider_budget"
                        if (
                            n <= previous[name]
                            or n not in points
                            or state["status"] not in ("pending", "collecting")
                        ):
                            continue
                        args = (path, study, ledger, plan, name, n, remaining, echo)
                        if not report_only:
                            state["status"] = "collecting"
                            persist()
                            try:
                                await point(*args, collect=True, start=previous[name])
                            except BraoError as exc:
                                state.update(
                                    status="budget"
                                    if isinstance(exc, BudgetCapReached)
                                    else "interrupted",
                                    message=str(exc),
                                    incomplete=await point(*args, collect=False),
                                )
                                if isinstance(exc, (ProviderCapReached, ProvidersUnavailable)):
                                    state["status"] = (
                                        "provider_budget"
                                        if isinstance(exc, ProviderCapReached)
                                        else "unavailable"
                                    )
                                    provider_stops.append(exc)
                                    persist()
                                    continue
                                persist()
                                raise
                        observation = await point(*args, collect=False)
                        if len(d["boxes"]) == 1:
                            previous[name] = n
                            state.pop("incomplete", None)
                            state.pop("message", None)
                            state.update(
                                status="collecting"
                                if n < points[-1]
                                else "budget_limited_plan"
                                if n < d["max_rounds"]
                                else "planned_limit",
                                last_observed=observation,
                            )
                            if not observation["unknown_or_unstarted"]:
                                state["last_complete"] = observation
                            echo(f"  {name}: {n}/{d['max_rounds']} visibility rounds")
                            continue
                        if list_order:
                            at_cap = n == points[-1]
                            state.update(
                                status="budget_limited_plan"
                                if at_cap and n < d["max_rounds"]
                                else "planned_limit"
                                if at_cap
                                else "collecting",
                                last_observed=observation,
                            )
                            previous[name] = n
                            echo(f"  {name}: {n}/{d['max_rounds']} assigned list-order rounds")
                            continue
                        if observation.get("awaiting_orders"):
                            state.update(
                                status="planned_limit" if n == points[-1] else "collecting",
                                last_observed=observation,
                            )
                            previous[name] = n
                            echo(f"  {name}, {n} rounds: waiting for remaining orders")
                            continue
                        if "rmse_pp" not in observation:
                            state.update(status="insufficient_evidence", incomplete=observation)
                            continue
                        state["checkpoints"].append(observation)
                        state["last_complete"] = observation
                        state.pop("last_observed", None)
                        previous[name] = n
                        state["status"] = (
                            "precision"
                            if observation["rmse_width_pp"] <= d["rmse_width_pp"]
                            else "planned_limit"
                            if n == points[-1]
                            else "collecting"
                        )
                        echo(
                            f"{name}, {n} rounds: RMSE {observation['rmse_pp']:.2f} pp "
                            f"{observation['rmse_interval_pp']}; inter-CCC "
                            f"{observation['inter_ccc']} {observation['inter_ccc_interval']}"
                        )
                    persist()
            if smoke and not report_only and not selection:
                next_plan = saved_check_plan(study, "buyer-tree-agreement") or forecast(
                    study,
                    engine,
                    design(
                        cfg,
                        study,
                        None,
                        None,
                        False,
                        scripted_pair=scripted_pair,
                        frozen_endpoint=d,
                    ),
                )
                describe(next_plan, echo, study)
                save(study, "agreement_forecast.json", next_plan)
            echo(f"Written: {directory / filename}")
            if provider_stops:
                raise provider_stops[0]
            return report
    finally:
        engine.dispose()
