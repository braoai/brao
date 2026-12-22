"""Diagnose a recorded unknown before continuing its original dialogue."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, RowMapping, select

from brao.answer.extractor import MAX_TOKENS, extraction_prompt
from brao.answer.mentions import response_object
from brao.answer.products import read_products
from brao.calibration.order_catalog import OrderCatalog
from brao.config.calibration import extractor_provider
from brao.runners.whitebox.costs import llm_reserve
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.storage.ledger import short_error

Record = dict[str, Any]


def unfinished_dialogues(
    conn: Connection,
    experiment: str,
    catalog: OrderCatalog,
    receipts: dict[int, Record],
    allocations: dict[int, Record],
    blobs: BlobStore,
) -> dict[int, Record]:
    """Inspect admitted independent starts even when an outage preceded their first receipt."""
    if catalog.design["method"] != "balanced-independent-orders-v1":
        return {}
    size = len(catalog.orders)
    pending: dict[int, Record] = {}
    for block, allocation in allocations.items():
        for offset, order in enumerate(allocation["orders"]):
            start = block * size + offset
            if start not in receipts:
                pending[start] = {
                    "dialogue": start,
                    "order": order,
                    "path": list(catalog.orders[order]),
                    "saved_replies": [],
                    "saved_selectors": 0,
                    "steps": [],
                    "status": "not_started",
                }
    if not pending:
        return {}
    r = t.runs.c
    phase = catalog.stage
    rows = conn.execute(
        select(t.runs)
        .where(
            r.experiment == experiment,
            r.repeat_idx >= min(pending),
            r.phase.in_((phase, phase + "-selector", phase + "-extraction")),
        )
        .order_by(r.repeat_idx, r.intent_id)
    ).mappings()
    for row in rows:
        item = pending.get(row["repeat_idx"])
        if item is None:
            continue
        path = catalog.tree.paths[catalog.endpoints[item["order"]]]
        if row["intent_id"] not in path:
            continue
        position = path.index(row["intent_id"]) + 1
        if row["status"] == "planned":
            continue
        if item["status"] == "not_started":
            item["status"] = "interrupted"
        step = {
            phase: "reply",
            phase + "-selector": "selector",
            phase + "-extraction": "extraction",
        }[row["phase"]]
        if row["status"] == "done":
            if step == "selector" and row["answer_blob"]:
                item["saved_selectors"] += 1
            if step == "reply":
                if blobs.available_text(row["answer_blob"]) is None:
                    item["steps"].append(
                        {
                            "turn": position,
                            "step": step,
                            "cause": "missing_saved_reply",
                            "run_key": row["run_key"],
                            "attempt": row["attempt"],
                            "error": None,
                        }
                    )
                else:
                    item["saved_replies"].append(
                        {
                            "turn": position,
                            "run_key": row["run_key"],
                            "answer_blob": row["answer_blob"],
                        }
                    )
        elif row["status"] == "failed":
            error = short_error(row["error"] or "")
            cause = (
                "provider_credits"
                if any(
                    word in error.lower()
                    for word in ("no credits remaining", "insufficient_quota", "credit balance")
                )
                else "network"
                if network_failure(error)
                else "technical_failure"
            )
            item["steps"].append(
                {
                    "turn": position + int(step == "selector"),
                    "step": step,
                    "cause": cause,
                    "error": error,
                    "node": row["intent_id"],
                    "run_key": row["run_key"],
                    "attempt": row["attempt"],
                }
            )
    for item in pending.values():
        item["saved_replies"].sort(key=lambda reply: reply["turn"])
        causes = {step["cause"] for step in item["steps"]}
        if causes - {"network", "provider_credits"}:
            item["status"] = "needs_review"
        elif "provider_credits" in causes:
            item["status"] = "provider_action_required"
        elif "network" in causes:
            item["status"] = "network_interruption"
        item["resumable"] = item["status"] in (
            "interrupted",
            "network_interruption",
            "provider_action_required",
        )
    return pending


def network_failure(message: str) -> bool:
    message = message.lower()
    return any(
        token in message
        for token in (
            "apiconnectionerror",
            "apitimeouterror",
            "connecterror",
            "connecttimeout",
            "readtimeout",
            "timeouterror",
            "timed out",
            "cannot connect to host",
            "connection error",
            "connection reset",
            "connection refused",
            "connection aborted",
            "remoteprotocolerror",
            "server disconnected",
            "sslerror",
            "ssleoferror",
            "temporary failure in name resolution",
        )
    )


def _blocking_steps(
    observation: Record, records: dict[str, RowMapping]
) -> list[tuple[int, str, str]]:
    turns = observation["turns"]
    by_key = {v["run_key"]: v["turn"] for v in turns}
    steps = [
        (
            route.get("candidate_turn", by_key.get(route.get("parent_reply"), len(turns)) + 1),
            "selector",
            route["run_key"],
        )
        for route in observation["routing"]
        if route["status"] == "unknown" or route["run_key"] not in records
    ]
    # Any earlier extraction can withhold the evidence required to choose a closing.
    closing_unknown = (observation.get("ending") or {}).get("kind") == "unknown"
    for turn in turns:
        if turn["answered"] and turn["run_key"] not in records:
            steps.append((turn["turn"], "reply", turn["run_key"]))
        elif (closing_unknown and turn.get("competitor_issue")) or (
            not turn["extracted"] and (closing_unknown or turn is turns[-1])
        ):
            steps.append(
                (turn["turn"], "extraction" if turn["answered"] else "reply", turn["run_key"])
            )
    return sorted(steps)


def can_resume(item: Record) -> bool:
    """Only diagnosed repairs may be funded by the explicit recovery command."""
    return bool(
        item.get("network_retry") or item.get("reviewed_closing") or item.get("competitor_retry")
    )


@dataclass
class Recovery:
    recovered: dict[int, Record]
    unknowns: dict[int, Record]
    retries: dict[int, dict[str, int]]

    def eligible(self, network_only: bool) -> dict[int, dict[str, int]]:
        return {
            idx: self.retries[idx]
            for idx, item in self.unknowns.items()
            if item["status"] == "retryable" and (not network_only or can_resume(item))
        }


def _compatible_pool(
    catalog: OrderCatalog, blobs: BlobStore, row: RowMapping, attrs: Record, response: str
) -> bool:
    """Use the same seller check as resume before offering a cached repair."""
    target = catalog.tree.study.mention_target
    answer = blobs.available_text(row["answer_blob"])
    if not target or answer is None:
        return False
    products = read_products(response_object(response), answer, target)
    if row["extraction"] == "extractor":
        saved = blobs.available_text(attrs.get("extraction_response_blob"))
        if (
            not saved
            or read_products(response_object(saved), answer, target).names != products.names
        ):
            return False
    return products.can_complete_pool(
        target.name, attrs["product_grade"], (attrs.get("company_mention") or {}).get("role")
    )


def recovery_inputs(
    conn: Connection,
    experiment: str,
    catalog: OrderCatalog,
    receipts: dict[int, Record],
    blobs: BlobStore,
) -> Recovery:
    stage = catalog.stage
    table = t.dialogue_recoveries
    recovered = dict(
        conn.execute(
            select(table.c.start, table.c.observation).where(
                table.c.experiment == experiment, table.c.stage == stage
            )
        ).all()
    )
    unknowns = {i: obs for i, obs in receipts.items() if obs["outcome"] == "unknown"}
    audit = Recovery(recovered, {}, {})
    if not unknowns:
        return audit
    runs = t.runs.c
    records: dict[str, RowMapping] = {}
    repairs = {}
    dialogue_rows: dict[int, list[RowMapping]] = defaultdict(list)
    # A repair is keyed by the original turn and the hash of the exact saved answer.
    phases = (stage, stage + "-selector", stage + "-extraction")
    for ledger_row in conn.execute(
        select(t.runs).where(
            runs.experiment == experiment,
            runs.phase.in_(phases),
        )
    ).mappings():
        i = ledger_row["repeat_idx"]
        if i in unknowns:
            records[ledger_row["run_key"]] = ledger_row
            if ledger_row["phase"] == stage + "-extraction":
                repairs[i, ledger_row["intent_id"], ledger_row["fork_id"]] = ledger_row
            else:
                dialogue_rows[i].append(ledger_row)
            if ledger_row["status"] == "failed":
                audit.retries.setdefault(i, {})[ledger_row["run_key"]] = ledger_row["attempt"]
    events = t.events.c
    extraction_events = dict(
        conn.execute(
            select(events.run_key, events.attributes)
            .select_from(t.events.join(t.runs))
            .where(
                runs.experiment == experiment,
                runs.phase == stage,
                runs.extraction.in_(("failed", "partial", "extractor")),
                events.name.in_(("bb.extraction", "wb.extraction")),
                events.attempt == runs.attempt,
            )
            .order_by(events.end)
        ).all()
    )
    for i, obs in unknowns.items():
        path = catalog.tree.paths[catalog.endpoints[obs["order"]]]
        positions = {node: n for n, node in enumerate(path, 1)}
        blockers = {key: (turn, step) for turn, step, key in _blocking_steps(obs, records)}
        saved_turns = []
        saved_selectors = 0
        last_recorded = max((t["turn"] for t in obs["turns"]), default=0)
        for recorded in dialogue_rows[i]:
            pos = positions.get(recorded["intent_id"])
            if pos is None:
                continue
            key = recorded["run_key"]
            selector = recorded["phase"] == stage + "-selector"
            if (
                recorded["status"] == "done"
                and blobs.available_text(recorded["answer_blob"]) is not None
            ):
                if selector:
                    saved_selectors += 1
                else:
                    saved_turns.append(pos)
                    if recorded["extraction"] in ("failed", "refused") and pos > last_recorded:
                        blockers[key] = (pos, "extraction")
            elif recorded["status"] in ("done", "failed"):
                # A later attempt can reach a step missing from the original receipt.
                blockers.setdefault(key, (pos + int(selector), "selector" if selector else "reply"))
        steps = []
        for key, (turn, step) in sorted(blockers.items(), key=lambda b: b[1]):
            row = records.get(key)
            attrs = extraction_events.get(key, {}) if step == "extraction" else {}
            reason = (
                (attrs.get("product_grade") or {}).get("competitor_issue")
                or attrs.get("extraction_error")
                or (row and row["error"])
                or ""
            )
            cause = "network" if network_failure(reason) else "technical_failure"
            retry = True
            repair = None
            if not row:
                cause, retry = "missing_run_record", False
            elif row["extraction"] == "refused":
                cause, retry = "refusal", False
            elif row["status"] == "done" and blobs.available_text(row["answer_blob"]) is None:
                cause, retry = "missing_saved_reply", False
            elif step == "extraction":
                repair = repairs.get((i, row["intent_id"], row["answer_blob"]))
                if (attrs.get("product_grade") or {}).get("competitor_issue"):
                    cause = "incomplete_competitors"
                if repair and repair["status"] == "failed":
                    reason = repair["error"] or ""
                    cause = "network" if network_failure(reason) else "technical_failure"
                elif repair and repair["status"] == "done":
                    response = blobs.available_text(repair["answer_blob"])
                    if response is None:
                        cause, retry = "missing_saved_extraction", False
                    elif cause == "incomplete_competitors" and not _compatible_pool(
                        catalog, blobs, row, attrs, response
                    ):
                        cause, retry = "conflicting_competitor_repair", False
                    else:
                        cause = "cached"
            elif row["status"] == "done":
                cause = "cached"
            steps.append(
                {
                    "turn": turn,
                    "step": step,
                    "node": row["intent_id"] if row else None,
                    "answer_blob": row["answer_blob"] if row else None,
                    "run_key": key,
                    "cause": cause,
                    "error": short_error(reason) if reason else None,
                    "retryable": retry,
                    "saved_answer": bool(row and row["answer_blob"]),
                    "status": row["status"] if row else None,
                    "attempt": row["attempt"] if row else None,
                    "model": attrs.get("extractor_model") or (row and row["model_version"]),
                    "repair_status": repair["status"] if repair else None,
                    "repair_key": repair["run_key"] if repair else None,
                }
            )
        resolved = recovered.get(i)
        retryable = bool(steps) and all(s["retryable"] for s in steps)
        network = retryable and all(s["cause"] in ("network", "cached") for s in steps)
        competitors = (
            retryable
            and not resolved
            and (obs.get("ending") or {}).get("kind") == "unknown"
            and any(s["cause"] == "incomplete_competitors" for s in steps)
            and all(s["cause"] in ("incomplete_competitors", "network", "cached") for s in steps)
        )
        audit.retries.setdefault(i, {})
        reason = None
        if not steps:
            reason = (
                "closing evidence unresolved"
                if (obs.get("ending") or {}).get("kind") == "unknown"
                else "no recorded technical failure"
            )
        audit.unknowns[i] = {
            "dialogue": i,
            "order": obs["order"],
            "status": "recovered" if resolved else "retryable" if retryable else "unresolved",
            "network_retry": bool(network and not resolved),
            **({"competitor_retry": True} if competitors else {}),
            "steps": steps,
            "reason": reason,
            "saved_reply_turns": sorted(saved_turns),
            "skipped_turns": obs.get("skipped_turns", []),
            "saved_selectors": saved_selectors,
            "outcome": resolved["outcome"] if resolved else "unknown",
            "outcome_turn": resolved.get("outcome_turn") if resolved else None,
            "outcome_run_key": resolved.get("outcome_run_key") if resolved else None,
        }
    return audit


def recovery_quote(
    catalog: OrderCatalog,
    blobs: BlobStore,
    prices: Record,
    items: list[Record],
) -> Record:
    """Price a pass through missing suffixes using the stage forecast and saved answer texts."""
    study = catalog.tree.study
    extraction_usd = 0.0
    extractions = replies = selectors = 0
    for item in items:
        if not (can_resume(item) or item.get("resumable")):
            continue
        path = catalog.tree.paths[catalog.endpoints[item["order"]]]
        replies += max(
            0,
            len(path)
            - len(item.get("skipped_turns", ()))
            - len(item["saved_replies"] if "saved_replies" in item else item["saved_reply_turns"]),
        )
        if catalog.mode == "adaptive":
            due = sum(catalog.tree.needs_selector(node) for node in path[:-1])
            selectors += max(0, due - item["saved_selectors"])
        for step in item["steps"]:
            if step["step"] != "extraction" or step.get("repair_status") == "done":
                continue
            extractions += 1
            answer = blobs.available_text(step.get("answer_blob")) or ""
            model = extractor_provider(study.cal, catalog.provider).model
            roles = study.vendor_role_template(step["node"])
            prompt = extraction_prompt(
                answer,
                study.extraction_template(roles),
                study.cat.category.name,
                study.mention_target,
                discovery=roles is not None,
            )
            extraction_usd += llm_reserve(study.pricing, model, prompt, MAX_TOKENS)
    return {
        "saved_answers_to_reextract": extractions,
        "remaining_provider_turns": replies,
        "remaining_selector_calls": selectors,
        "estimated_usd": extraction_usd
        + replies * prices["answer_usd"]
        + selectors * prices["selector_usd"],
        "basis": "missing calls forecast from recorded progress, before the closing is selected",
    }
