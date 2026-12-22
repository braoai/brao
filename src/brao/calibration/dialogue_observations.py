"""Price, observe and read independent dialogues on reviewed paths."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, func, select

from brao.answer.mentions import mentioned
from brao.budget.guard import collection_cost_rows, mean_run_usd
from brao.budget.pricing import Usage
from brao.calibration.agreement_plan import forecast
from brao.calibration.branch_collection import (
    recover_extraction,
)
from brao.calibration.buyer_tree import DialogueRunner
from brao.calibration.company_check import read_check_plan
from brao.calibration.order_catalog import OrderCatalog
from brao.calibration.rank_metrics import shortlist_recommended
from brao.category import buyer_selector
from brao.category.scenario_policy import assigned_paths
from brao.config.briefs import BriefStudy
from brao.config.hashing import sha256_hex
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.runners.whitebox.forks import DialoguePage
from brao.storage import schema as t
from brao.storage.db import read_connection
from brao.storage.ledger import Ledger

Json = dict[str, Any]


def complete_order_blocks(
    receipts: dict[int, Json], admitted: set[int], size: int, first: int = 0
) -> int:
    """Advance the complete balanced prefix past out-of-order worker completions."""
    while first in admitted and all(
        start in receipts for start in range(first * size, (first + 1) * size)
    ):
        first += 1
    return first


def price_plan(cfg: BriefStudy, study: Study, engine: Connection, c: OrderCatalog) -> Json:
    name, box = c.provider, c.box
    turns = max(len(c.tree.paths[e]) for e in c.endpoints)
    selectors = 0
    if c.mode == "adaptive":
        selectors = max(
            sum(c.tree.needs_selector(node) for node in c.tree.paths[end][:-1])
            for end in c.endpoints
        )
    if "scenario_endings" in c.design:
        routes = [
            (len(topics), ending)
            for key in c.design["scenario_ids"]
            for topics, ending, _ in assigned_paths(c.design, key)
        ]
        turns = max(1, max(n + (end != "stop") for n, end in routes))
        if c.mode == "adaptive":
            selectors = max(max(0, n - 1) for n, _ in routes)
    selector_price, selector_n = 0.0, 0
    if selectors:
        for stage in (f"smoke-{name}-{box}", f"smoke-{name}-both", "buyer-tree-smoke"):
            smoke = read_check_plan(engine, cfg.name, stage)
            frozen = smoke["design"] if smoke else {}
            if (
                frozen.get("selectors", {}).get(name) == c.selector
                and frozen.get("selector_max_tokens") == cfg.selector_max_tokens
                and frozen.get("rubric_sha256") == sha256_hex(buyer_selector.RUBRIC)
                and frozen.get("redundant_final_rule_sha256")
                == c.design.get("redundant_final_rule_sha256")
                and frozen.get("scenario_version") == c.design["scenario_version"]
            ):
                selector_price, selector_n = mean_run_usd(
                    engine,
                    name,
                    box,
                    c.selector,
                    harness_hash=c.design["harness_hash"],
                    experiment=cfg.name,
                    phase=frozen.get("phase", "smoke") + "-selector",
                )
                if selector_n:
                    break
        if not selector_n:
            prior = study.pricing.cost(
                Usage("llm", name, c.selector, 6000, cfg.selector_max_tokens)
            )
            if prior is None:
                raise ConfigError(f"selector {c.selector} needs token pricing")
            selector_price = prior
    data = forecast(
        study,
        engine,
        {
            "providers": [name],
            "boxes": {box: box},
            "hashes": {name: {box: c.design["harness_hash"]}},
            "turn_counts": {box: turns},
            "selector_counts": {box: selectors},
            "selector_prior_usd": {name: selector_price},
            "cases": 1,
            "formulations": 1,
            "usd_total": cfg.budget.usd_total,
            "usd_per_provider": cfg.budget.usd_per_provider,
            "checkpoint_usd": None,
        },
    )
    if data["unavailable"] or not data["round_usd"]:
        raise ConfigError(", ".join(data["unavailable"]) or "no price for a dialogue")
    return {
        **data["arm_prices"][name][box],
        "answer_count": turns,
        "selector_count": selectors,
        "selector_usd": selector_price,
        "selector_smoke_runs": selector_n,
        "estimated_start_usd": data["round_usd"],
    }


def stage_cost(
    engine: Engine | Connection, experiment: str, stage: str, start: int | None = None
) -> float:
    with read_connection(engine) as conn:
        query = (
            select(func.coalesce(func.sum(t.costs.c.usd), 0.0))
            .select_from(t.costs.join(t.runs, t.costs.c.run_key == t.runs.c.run_key))
            .where(
                t.runs.c.experiment == experiment,
                t.runs.c.phase.in_((stage, stage + "-selector", stage + "-extraction")),
                collection_cost_rows(),
            )
        )
        if start is not None:
            query = query.where(t.runs.c.repeat_idx == start)
        return float(conn.scalar(query) or 0)


def read_journal(
    conn: Connection, experiment: str, stage: str
) -> tuple[dict[int, Json], set[int], dict[int, Json]]:
    entries = t.dialogue_starts
    admissions = t.dialogue_waves
    assignments = t.dialogue_allocations
    admitted = set(
        conn.scalars(
            select(admissions.c.wave).where(
                admissions.c.experiment == experiment, admissions.c.stage == stage
            )
        )
    )
    allocations: dict[int, Json] = dict(
        conn.execute(
            select(assignments.c.wave, assignments.c.allocation).where(
                assignments.c.experiment == experiment, assignments.c.stage == stage
            )
        ).all()
    )
    if allocations.keys() - admitted:
        raise ConfigError("a saved block has no admission")
    receipts: dict[int, Json] = dict(
        conn.execute(
            select(entries.c.start, entries.c.observation)
            .where(entries.c.experiment == experiment, entries.c.stage == stage)
            .order_by(entries.c.start)
        ).all()
    )
    return receipts, admitted, allocations


async def observe(
    path: Path,
    c: OrderCatalog,
    ledger: Ledger,
    start: int,
    index: int,
    cfg: BriefStudy,
    remaining: Callable[[], float],
    price: float,
    echo: Callable[[str], None],
    *,
    collect: bool = True,
    include_partial: bool = False,
    page: DialoguePage | None = None,
    mention_review: dict[str, dict[str, str]] | None = None,
    repair_competitors: bool = False,
) -> Json | None:
    runner = DialogueRunner(
        c.tree,
        ledger,
        c.provider,
        c.box,
        c.mode,
        c.stage,
        start,
        c.selector,
        cfg.selector_max_tokens,
        remaining,
        page=page,
        mention_review=mention_review,
        # Reading a partial receipt must never settle or write a selector checkpoint.
        checkpoint_selector=not include_partial,
        continue_on_skip="followup_policy" in c.design,
        count_redundant_final=c.design.get("recommendation_endpoint") == "last_substantive",
    )
    nodes = c.tree.paths[c.endpoints[index]]
    cached_nodes = {key for key in nodes[-2:] if runner.read(runner.jobs[key].spec)}
    await runner.walk(
        path,
        {b.id: b.text for b in cfg.panels},
        collect=collect,
        echo=echo,
        price=price,
        scheduled=set(nodes),
        repair_competitors=repair_competitors,
    )
    source = runner.answered_closings.get(nodes[-1], nodes[-1])
    final = runner.replies.get(source)
    extraction_settled = False
    if final and final.text is not None and final.ids is None and final.row.extraction == "failed":
        final, extraction_settled = await recover_extraction(
            runner,
            runner.jobs[source],
            final,
            collect=collect and source in cached_nodes and not runner.uses_mentioned_comparisons,
        )
        runner.replies[source] = final
    turns: list[Json] = []
    skipped = [i for i, n in enumerate(nodes, 1) if n in runner.skipped]
    named = False
    for number, node in enumerate(nodes, 1):
        reply = runner.replies.get(node)
        if reply is None:
            continue
        metrics = reply.metrics(cfg.company)
        buyer_turn = c.tree.study.buyer_turns[node]
        if skipped:
            named |= bool(buyer_turn.competitor) or cfg.company in runner.matcher.mentions(
                runner.jobs[node].prompt
            )
        turns.append(
            {
                "turn": number,
                "closing": buyer_turn.final
                and bool(
                    buyer_turn.general_closing
                    or buyer_turn.mentioned_comparison
                    or buyer_turn.competitor
                ),
                "node": node,
                **({"company_named_by_buyer": named} if skipped else {}),
                "run_key": reply.row.run_key,
                "answer_blob": reply.row.answer_blob,
                "answered": reply.text is not None,
                "mention": mentioned(
                    reply.text,
                    cfg.company,
                    runner.matcher,
                    c.tree.study.mention_target,
                    reply.mention_evidence,
                    recommended=metrics["recommended"] is True,
                ),
                **(
                    {"mention_evidence": reply.mention_evidence}
                    if c.tree.study.mention_target
                    else {}
                ),
                **metrics,
                "extracted": metrics["recommended"] is not None,
                **({"ending": runner.endings[node].record()} if node in runner.endings else {}),
            }
        )
    if source == nodes[-1] and any(n in runner.pruned for n in nodes):
        outcome = "pruned"
    elif final is None or final.metrics(cfg.company)["recommended"] is None:
        if not include_partial and not (
            extraction_settled
            or runner.terminal_selectors
            or (nodes[-1] in runner.endings and runner.endings[nodes[-1]].kind == "unknown")
            or any(
                reply.text is None and reply.settled(c.tree.study)
                for reply in runner.replies.values()
            )
        ):
            return None
        outcome = "unknown"
    else:
        outcome = "recommended" if final.metrics(cfg.company)["recommended"] else "not_recommended"
    failure = None
    if runner.terminal_selectors:
        failure = "selector_failure"
    elif any(reply.text is None for reply in runner.replies.values()):
        failure = "provider_failure"
    return {
        **({"end_reason": failure} if failure else {}),
        "order": index,
        "outcome": outcome,
        "outcome_source": ("previous_reply" if source != nodes[-1] else "final_reply")
        if final and final.text is not None
        else None,
        "outcome_run_key": final.row.run_key if final and final.text is not None else None,
        "outcome_turn": nodes.index(source) + 1 if final and final.text is not None else None,
        "final_question_skipped": nodes[-1] in runner.pruned,
        **({"skipped_turns": skipped} if skipped else {}),
        "turns": turns,
        "cost_usd": stage_cost(ledger.engine, cfg.name, c.stage, start),
        "routing": list(runner.routing.values()),
        **({"ending": runner.endings[nodes[-1]].record()} if nodes[-1] in runner.endings else {}),
    }


def funnel(c: OrderCatalog, receipts: list[Json]) -> list[Json]:
    rows: list[Json] = [
        {
            "order": list(order),
            "starts": 0,
            "recommended": 0,
            "not_recommended": 0,
            "pruned": 0,
            "unknown": 0,
            "from_previous_reply": 0,
            "final_question_skipped": 0,
            "turns": [
                {
                    "turn": i + 1,
                    "answered": 0,
                    "mention_known": 0,
                    "mentions": 0,
                    "recommended": 0,
                    "valid": 0,
                }
                for i in range(len(c.tree.paths[end]))
            ],
        }
        for order, end in zip(c.orders, c.endpoints, strict=True)
    ]
    for item in receipts:
        row = rows[item["order"]]
        row["starts"] += 1
        row[item["outcome"]] += 1
        row["from_previous_reply"] += item.get("outcome_source") == "previous_reply"
        row["final_question_skipped"] += item.get(
            "final_question_skipped", item["outcome"] == "pruned"
        )
        for obs in item["turns"]:
            step = row["turns"][obs["turn"] - 1]
            step["answered"] += obs["answered"]
            step["mentions"] += obs["mention"] is True
            step["mention_known"] += obs["answered"] and obs["mention"] is not None
            step["recommended"] += shortlist_recommended(obs) is True
            step["valid"] += obs["extracted"]
    return rows
