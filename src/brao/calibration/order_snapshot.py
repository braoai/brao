"""Read a frozen order checkpoint using the same units and intervals as the order funnel."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from brao.calibration.buyer_web import web_signal_labels
from brao.calibration.funnel_final import final_cells
from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.levels import error_probability
from brao.calibration.rank_metrics import (
    grade_details,
    hit_metrics,
    rank_hit,
    shortlist_recommended,
)
from brao.calibration.verification_metrics import GradeIndex, outcome
from brao.config.calibration import DEFAULT_HITS_AT
from brao.errors import ConfigError

Record = dict[str, Any]
ORDER_SCHEMA = "brao.order-funnel.v1"
LEVELS = (90, 95)
OUTCOMES = {"recommended": True, "not_recommended": False, "pruned": False, "unknown": None}


def metric_value(step: Record, key: str, answers: Record) -> bool | None:
    if key.startswith("verification:"):
        return outcome(step.get("grades", {}).get(key))
    if key in ("m", "r"):
        value = step[key]
    elif key.startswith("hits@"):
        reply = answers.get(step.get("key") or "", {})
        if key in reply.get("reviewed_metrics", {}):
            return bool(reply["reviewed_metrics"][key])
        return rank_hit(step["r"], reply.get("rank"), int(key[5:]), reply.get("rank_bounds"))
    elif step["status"] == "skipped":
        return False
    elif step["answered"] and step.get("key"):
        value = (answers.get(step["key"], {}).get("web") or {}).get(key)
    else:
        return None
    return value if isinstance(value, bool) else None


def _cells(
    rows: list[Record],
    count: int,
    turns: int,
    levels: list[float],
    keys: tuple[str, ...],
    answers: Record,
) -> list[list[Record]]:
    by_order: dict[int, list[Record]] = defaultdict(list)
    for row in rows:
        by_order[row["order"]].append(row)
    cells = []
    for index in range(count):
        group = by_order[index]
        n = len(group)
        strata = []
        for t in range(turns):
            metrics = {}
            reached = sum(
                r["turns"][t]["answered"] and r["turns"][t].get("sourceTurn") == t + 1
                for r in group
            )
            for metric in keys:
                values = [metric_value(r["turns"][t], metric, answers) for r in group]
                hits = values.count(True)
                unknown = values.count(None)
                ci = {}
                for level in levels:
                    alpha = error_probability(level) / (len(keys) * count * turns)
                    low = binary_interval_pct(hits, n, alpha)
                    high = binary_interval_pct(hits + unknown, n, alpha)
                    ci[f"{level:g}"] = [low[0], high[1]] if low and high else [0.0, 100.0]
                metrics[metric] = {
                    "n": n,
                    "hits": hits,
                    "unknown": unknown,
                    "reached": reached,
                    "ci": ci,
                }
            strata.append(metrics)
        cells.append(strata)
    return cells


def _add_metrics(snapshot: Record, keys: tuple[str, ...]) -> None:
    if not keys:
        return
    cells = _cells(
        snapshot["rows"],
        len(snapshot["orders"]),
        len(snapshot["cells"][0]),
        snapshot["levels"],
        keys,
        snapshot["answers"],
    )
    for existing_order, new_order in zip(snapshot["cells"], cells, strict=True):
        for existing, new in zip(existing_order, new_order, strict=True):
            existing.update(new)


def _saved_answer(step: Record, web: Record) -> Record:
    evidence = step.get("mention_evidence") or {}
    trace = web.get(step["run_key"])
    return {
        "blob": step.get("answer_blob"),
        "rank": step.get("rank"),
        **grade_details(step),
        "role": evidence.get("role"),
        "quote": evidence.get("quote"),
        "web": (trace or {}).get("signals", {}),
    }


def build_rank_cells(snapshot: Record) -> None:
    cutoffs = snapshot.setdefault("hits_at", list(DEFAULT_HITS_AT))
    _add_metrics(snapshot, tuple(hit_metrics(cutoffs)))
    snapshot["finalCells"] = final_cells(snapshot)


def _extra_routing(report: Record, prompts: list[list[str]], answers: Record) -> list[Record]:
    seen: dict[int, list[Record]] = {}
    extra: list[Record] = []
    for source, receipts in (
        ("original", report["receipts"]),
        ("recovery", report["recovery"]["receipts"]),
    ):
        for row in receipts:
            if not row["routing"]:
                continue
            start = row["start"]
            steps = row["turns"]
            previous = seen.setdefault(start, [])
            decisions = [d for d in row["routing"] if d not in previous]
            previous.extend(decisions)
            if not decisions or (source == "original" and start < report["complete_starts"]):
                continue
            parents = {d["parent_reply"] for d in decisions}
            sample = "partial" if source == "original" else "recovery"
            for step in steps:
                key = step.get("run_key")
                if key in parents:
                    answer = answers.setdefault(key, _saved_answer(step, report["web_evidence"]))
                    answer.setdefault("routing_uses", []).append(
                        {
                            "dialogue_id": start,
                            "sample": sample,
                            "node": step.get("node"),
                            "turn": step["turn"],
                            "buyer_question": prompts[row["order"]][step["turn"] - 1],
                        }
                    )
            extra.append(
                {
                    "id": start,
                    "order": row["order"],
                    "sample": sample,
                    "routing": decisions,
                    "parents": {
                        step["run_key"]: {
                            "turn": step["turn"],
                            "node": step.get("node"),
                            "blob": step.get("answer_blob"),
                        }
                        for step in steps
                        if step.get("run_key") in parents
                    },
                }
            )
    return extra


def from_order_report(report: Record, path: Path) -> Record:
    design = report["design"]
    orders = design["orders"]
    endpoints = design["endpoints"]
    prompts = [design["reviewed_dialogues"][key] for key in endpoints]
    # The prefix is a sequence of buyer messages. A bundled message has a single ID.
    sizes = [int(x) for x in design["layout"].split(",")]
    if not orders or not sizes or min(sizes) < 1 or len(prompts) != len(orders):
        raise ConfigError("incomplete order layout in the frozen report")
    final = len(prompts[0])
    before, after = design.get("shared_before", []), design.get("shared_after", [])
    messages_before_closing = len(before) + len(sizes) + len(after)
    has_closing = final == messages_before_closing + 1
    labels: dict[str, str] = {}
    steps: list[list[str]] = []
    modules: list[list[list[str]]] = []
    fallback = report.get("fallback_modules", {}).get(endpoints[0], [])
    questions: dict[str, str] = {}
    for order, messages, end in zip(orders, prompts, endpoints, strict=True):
        if (
            sum(sizes) != len(order)
            or len(messages) != final
            or final not in (messages_before_closing, messages_before_closing + 1)
        ):
            raise ConfigError("the saved questions do not match the reviewed order layout")
        route = []
        pos = 0
        for size in sizes:
            route.append("+".join(order[pos : pos + size]))
            pos += size
        steps.append(route)
        module_ids = []
        for i, key in enumerate([*before, *route, *after]):
            # Keep stable topic selectors while including the exact shared
            # messages in the turn timeline and routing details.
            if i != len(before) or key not in questions:
                questions[key] = messages[i]
            turn_id = f"{end.rsplit('/', 1)[0]}/{i + 1}"
            module_ids.append(report.get("question_modules", {}).get(turn_id) or key.split("+"))
            labels[key] = report.get("question_labels", {}).get(turn_id) or key.replace(
                "_", " "
            ).replace("+", " + ")
        if has_closing:
            module_ids.append(report.get("question_modules", {}).get(end, []))
        modules.append(module_ids)
    complete = report["complete_starts"]
    original = [r for r in report["receipts"] if r["start"] < complete]
    if sorted(r["start"] for r in original) != list(range(complete)):
        raise ConfigError("incomplete or duplicate start IDs at the recorded order checkpoint")
    rows = []
    answers = {}
    comparisons = design.get("mentioned_comparisons", {})
    previews = report.get("closing_previews", {})
    for r in sorted(original, key=lambda r: r["start"]):
        observed = {obs["turn"]: obs for obs in r["turns"]}
        ending = r.get("ending") or {}
        turns = []
        for num in range(1, final + 1):
            source = (r["outcome_turn"] or final) if num == final else num
            obs = observed.get(source, {})
            answered = bool(obs.get("answered"))
            skipped = not answered and (
                r["outcome"] == "pruned" or num in r.get("skipped_turns", ())
            )
            rec = shortlist_recommended(obs) if answered else None
            key = obs.get("run_key")
            if key:
                answers[key] = _saved_answer(obs, report["web_evidence"])
            asked = modules[r["order"]][source - 1]
            if source == final and fallback and ending.get("kind") == "open":
                asked = fallback
            turns.append(
                {
                    "modules": asked if answered else [],
                    "key": key,
                    "node": obs.get("node"),
                    **(
                        {"company_named_by_buyer": obs["company_named_by_buyer"]}
                        if "company_named_by_buyer" in obs
                        else {}
                    ),
                    "answered": answered,
                    "sourceTurn": source if answered else None,
                    "status": "answered" if answered else "skipped" if skipped else "unknown",
                    "m": obs.get("mention") if answered else False if skipped else None,
                    "r": OUTCOMES[r["outcome"]] if num == final else False if skipped else rec,
                }
            )
        conditional = design["brief"] in comparisons
        kind = ending.get("kind") if conditional else "named" if design["ending"] else "open"
        if not has_closing:
            kind = "skipped"
        rows.append(
            {
                "id": r["start"],
                "order": r["order"],
                "turns": turns,
                "ending": kind or "unknown",
                "endingRecord": ending,
                "lastQuestion": ending.get("question") if conditional else prompts[r["order"]][-1],
                "options": ending.get("options", []),
                "rulePreview": previews.get("dialogues", {}).get(str(r["start"]), {}),
                "routing": r["routing"],
            }
        )
    default = design["confidence"]
    levels = sorted({*LEVELS, default})
    snapshot = {
        "schema": ORDER_SCHEMA,
        "design": design,
        "model": report.get("model"),
        **({"reasoning": report["reasoning"]} if "reasoning" in report else {}),
        "study": path.parent.name,
        "report": path.name,
        "brief": design["buyer_brief"],
        "requirements": questions,
        "prompts": prompts,
        "modules": modules,
        "fallback_modules": fallback,
        "buyer_first_named_turn_by_order": report["buyer_first_named_turn_by_order"],
        "labels": labels,
        "decisionLabel": (
            report.get("question_labels", {}).get(endpoints[0])
            or report.get("fallback_labels", {}).get(endpoints[0])
        )
        if has_closing
        else None,
        "routing_questions": report["routing_questions"],
        "extra_routing": _extra_routing(report, prompts, answers),
        "orders": steps,
        "rows": rows,
        "complete": complete,
        "partial": len(report["receipts"]) - complete,
        "supplementary": len(report["recovery"]["receipts"]),
        "cells": _cells(rows, len(orders), final, levels, ("m", "r"), answers),
        "levels": levels,
        "defaultConfidence": default,
        "answers": answers,
        "texts": {},
        "web": report["web_evidence"],
        "previewConditions": previews.get("conditions", {}),
        "ruleYaml": previews.get("yaml", {}),
    }
    snapshot["webMetrics"] = web_signal_labels(design["provider"], design["harness"])
    snapshot["hits_at"] = list(report.get("hits_at", DEFAULT_HITS_AT))
    _add_metrics(snapshot, tuple(snapshot["webMetrics"]))
    build_rank_cells(snapshot)
    if report.get("verification"):
        snapshot["verification"] = report["verification"]
    refresh_order_metrics(snapshot)
    return snapshot


def refresh_order_metrics(snapshot: Record, *, regraded: bool = False) -> None:
    if regraded:
        # Keep each original family of simultaneous comparisons separate.
        _add_metrics(snapshot, ("m", "r"))
        build_rank_cells(snapshot)
    design = snapshot["design"]
    rows = snapshot["rows"]
    answers = snapshot["answers"]
    steps = snapshot["orders"]
    complete = snapshot["complete"]
    if snapshot.get("verification"):
        grades = GradeIndex(snapshot["verification"])
        snapshot["verificationMetrics"] = grades.labels
        for row in rows:
            turns = row["turns"]
            for i, step in enumerate(turns, 1):
                source = step.get("sourceTurn") or i
                statuses = grades.at(row["id"], str(source), None)
                if i == len(turns):
                    statuses = {**statuses, **grades.at(row["id"], "final", source)}
                step["grades"] = statuses
        _add_metrics(snapshot, tuple(grades.labels))
    if analysis := design.get("analysis"):
        from brao.calibration.primary import evaluate

        starts: dict[str, list[Record]] = defaultdict(list)
        for row in rows:
            starts[",".join(steps[row["order"]])].append(row)

        def values(key: str, turn: str, metric: str) -> list[bool | None]:
            index = -1 if turn == "final" else int(turn) - 1
            event = {"recommended": "r", "mentioned": "m"}.get(metric, metric)
            return [metric_value(r["turns"][index], event, answers) for r in starts[key]]

        snapshot["primary"] = evaluate(analysis, complete // len(steps), values)
