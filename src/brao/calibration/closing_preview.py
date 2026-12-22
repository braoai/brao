"""Replay the seller condition on saved pre-closing evidence when rendering an order report."""

from __future__ import annotations

from dataclasses import replace
from io import StringIO
from typing import Any

from ruamel.yaml import YAML
from sqlalchemy import Connection, and_, select

from brao.answer.products import PartialRivals
from brao.calibration.buyer_tree import saved_rivals
from brao.calibration.order_catalog import OrderCatalog
from brao.calibration.rank_metrics import shortlist_recommended
from brao.category.mentioned_competitors import MentionedComparison, RoutingReply
from brao.config.briefs import ComparisonConditions, ComparisonStatus
from brao.storage import schema as t
from brao.storage.blobs import BlobStore


def add_closing_previews(
    conn: Connection, blobs: BlobStore, report: dict[str, Any], catalog: OrderCatalog
) -> None:
    design = report["design"]
    saved = design.get("mentioned_comparisons", {}).get(design["brief"])
    if not saved:
        return
    base = MentionedComparison(
        saved["company"],
        saved["question"],
        saved["count"],
        tuple(saved["priority"]),
        tuple(saved["aliases"].items()),
        ComparisonConditions.model_validate(saved["conditions"]),
        fallback=saved.get("fallback", "decision"),
    )
    records = [row for row in report["receipts"] if row["start"] < report["complete_starts"]]
    preclosing = {}
    for row in records:
        endpoint = design["endpoints"][row["order"]]
        count = len(design["reviewed_dialogues"][endpoint]) - 1
        obs = {obs["turn"]: obs for obs in row["turns"]}
        preclosing[row["start"]] = [
            obs.get(i, {}) for i in range(1, count + 1) if i not in row.get("skipped_turns", ())
        ]
    # Restrict reads to the same stored answer and latest extraction in its own attempt.
    keys = {
        s["run_key"]: s["answer_blob"]
        for steps in preclosing.values()
        for s in steps
        if s.get("answered") and s.get("answer_blob")
    }
    vendors: dict[str, list[dict[str, str]] | None] = {}
    partial: dict[str, PartialRivals | None] = {}
    selected = list(keys)
    for i in range(0, len(selected), 400):
        stmt = (
            select(t.events.c.run_key, t.events.c.attributes, t.runs.c.answer_blob)
            .join(
                t.runs,
                and_(
                    t.events.c.run_key == t.runs.c.run_key, t.events.c.attempt == t.runs.c.attempt
                ),
            )
            .where(
                t.events.c.name == f"{design['harness']}.extraction",
                t.events.c.run_key.in_(selected[i : i + 400]),
            )
            .order_by(t.events.c.end.desc(), t.events.c.span_id.desc())
        )
        for key, attrs, answer_blob in conn.execute(stmt):
            if key in vendors or answer_blob != keys[key]:
                continue
            answer = blobs.available_text(answer_blob)
            if answer is not None:
                vendors[key], partial[key] = saved_rivals(
                    blobs, attrs, answer, catalog.tree.study.mention_target
                )
            else:
                vendors[key] = None
    statuses: tuple[ComparisonStatus, ...] = ("mentioned", "recommended")
    matcher = catalog.tree.study.product_matcher()
    exporter = YAML()
    previews: dict[str, Any] = {"conditions": {}, "yaml": {}, "dialogues": {}}
    evidence = {
        start: [
            RoutingReply(
                vendors.get(s.get("run_key", "")),
                s.get("mention"),
                shortlist_recommended(s),
                partial.get(s.get("run_key", "")),
            )
            for s in steps
        ]
        for start, steps in preclosing.items()
    }
    for status in statuses:
        conditions = base.conditions.model_copy(update={"company": status})
        policy = replace(base, conditions=conditions)
        previews["conditions"][status] = conditions.model_dump()
        config = {
            "selection": "mentioned",
            "conditions": conditions.model_dump(),
            "max_options": policy.count + 1,
            "priority": list(policy.priority),
            "question": policy.question,
        }
        stream = StringIO()
        exporter.dump({"competitor_branch": config}, stream)
        previews["yaml"][status] = stream.getvalue()
        for row in records:
            endpoint = design["endpoints"][row["order"]]
            ending = policy.resolve(
                evidence[row["start"]],
                matcher,
                seed=design["seed"],
                endpoint=catalog.tree.paths[endpoint][-1],
                repeat=row["start"],
                open_question=design["reviewed_dialogues"][endpoint][-1],
            )
            check = ending.record()
            if ending.kind == "stop":
                check["kind"] = "skipped"
            previews["dialogues"].setdefault(str(row["start"]), {})[status] = check
    report["closing_previews"] = previews
