"""Binary grades on the same assigned pairs, budgets and stopping schedule as recommendations."""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import date
from typing import Any

from sqlalchemy import Engine

from brao.budget.guard import Caps, spent
from brao.calibration import agreement_summary as agreement
from brao.calibration.answer_verification import RuleBook, VerificationPlan, extract_batch, requests
from brao.calibration.graybox_format import pair_turn, replies, sides
from brao.calibration.graybox_report import comparison_arms, pooled_summary, turn_summary
from brao.calibration.scenario_pool import ScenarioPool
from brao.calibration.verification_metrics import PREFIX, GradeIndex, counts, outcome, primary_jobs
from brao.errors import ConfigError
from brao.llm.litellm import VerifierClient, supports_strict_schema
from brao.runners.study import Study
from brao.runners.whitebox.costs import CallBudget
from brao.storage.blobs import BlobStore
from brao.storage.ledger import Ledger

Record = dict[str, Any]


def grade_cells(report: Record, grades: GradeIndex, step: str, metric: str) -> dict[int, Record]:
    """Project portable (pair, side) grades back onto the collector's internal slots."""
    labels = sides(report)
    arms = comparison_arms(report["graybox"]["design"]["comparison_kind"])
    cells = {}
    for row in report["dialogues"]:
        pair = row["pair"]
        turn = pair_turn(row, step) or {}
        cell: Record = {"shared": turn.get("shared", False)}
        for index, (side, arm) in enumerate(zip(labels, arms, strict=True)):
            status = (
                grades.at((pair - 1) * 2 + index, step, row.get("final_turn")).get(metric)
                if turn or step == "final"
                else None
            )
            blob = replies(turn).get(side, {}).get("answer_blob")
            cell[arm] = {
                metric: outcome(status),
                "status": status,
                "reached": bool(blob),
                "answer_blob": blob,
            }
        cells[pair] = cell
    return cells


def attach_metrics(report: Record) -> None:
    """Expose the same paired estimates in compare, answer filters and the HTML picker."""
    panel = report.get("graybox", {})
    if "metrics" not in panel:
        return

    # A regrade can rename a rule or replace independent fields with one
    # record. Retire the previous projection, including per-reply filters.
    def clear_grades(values: Record) -> None:
        for key in list(values):
            if key.startswith(PREFIX):
                del values[key]

    parts = panel.get("by_scenario", {})
    for section in (panel, *parts.values()):
        clear_grades(section.get("metrics", {}))
        clear_grades(section.get("metric_turns", {}))
    for dialogue in report["dialogues"]:
        for turn in dialogue.get("outcomes", {}).values():
            for outcomes in turn.values():
                clear_grades(outcomes)

    index = GradeIndex(report["verification"])
    if not index.labels:
        return
    design = panel["design"]
    labels = sides(report)
    arms = comparison_arms(design["comparison_kind"])
    native = arms[0] == "bb"
    rows = report["dialogues"]
    pool = ScenarioPool.from_design(design)
    family = max(1, len(parts))
    confidence = design["confidence"]
    alpha = (100 - confidence) / 100 / family
    fixed_score = panel.get("fixed_score", False)
    panel["metrics"].update(index.labels)
    for metric in index.labels:
        panel["metric_turns"][metric] = {}
        for part in parts.values():
            part["metric_turns"][metric] = {}
        for step in panel["turns"]:
            cells = grade_cells(report, index, step, metric)
            for row in rows:
                for side, arm in zip(labels, arms, strict=True):
                    row["outcomes"][step][side][metric] = cells[row["pair"]][arm][metric]
            sections = {}
            for name, part in (parts or {"": panel}).items():
                group = [row for row in rows if not name or row["scenario"] == name]
                values = [cells[row["pair"]] for row in group]
                entry = turn_summary(values, metric, alpha, arms, fixed_score=fixed_score)
                for side in arms:
                    statuses = [cell[side]["status"] for cell in values]
                    entry["arms"][side]["verification"] = counts(statuses)
                    entry["arms"][side]["scheduled"] = len(statuses) - statuses.count(None)
                if native:
                    # Only graded native repeats are eligible for this diagnostic.
                    scripts = []
                    for row in group:
                        turn = pair_turn(row, step)
                        if turn and cells[row["pair"]]["bb"]["reached"]:
                            prefix = tuple(
                                t["question"] for t in row["turns"] if t["turn"] <= turn["turn"]
                            )
                            scripts.append((prefix, cells[row["pair"]]["bb"][metric]))
                    entry["native_vs_native"] = agreement.native_matches(scripts)
                    entry["native_vs_graybox"] = agreement.matches(entry["original_vs_native"])
                    entry["intervals"] = {}
                    for level in {90, 95, confidence}:
                        reading = turn_summary(
                            values,
                            metric,
                            (100 - level) / 100 / family,
                            arms,
                            fixed_score=fixed_score,
                        )
                        entry["intervals"][f"{level:g}"] = {
                            "blackbox": reading["arms"]["bb"]["interval_pct"],
                            "graybox": reading["arms"]["a"]["interval_pct"],
                            "difference_pp": reading["original_vs_native"][
                                "difference_interval_pp"
                            ],
                        }
                    rates = entry.pop("arms")
                    entry["boxes"] = {"blackbox": rates["bb"], "graybox": rates["a"]}
                part["metric_turns"][metric][step] = entry
                sections[name] = entry
            if pool:
                if pool.weighting is None:
                    combined = agreement.absolute_errors(
                        {name: entry["original_vs_native"] for name, entry in sections.items()}
                    )
                else:
                    combined = pooled_summary(panel["allocation"], sections, metric, arms)
                    for side in arms:
                        statuses = [cell[side]["status"] for cell in cells.values()]
                        combined["arms"][side]["verification"] = counts(statuses)
                        combined["arms"][side]["scheduled"] = len(statuses) - statuses.count(None)
                panel["metric_turns"][metric][step] = combined


async def grade_primary(
    view: Record,
    study: Study,
    buyer: Study,
    engine: Engine,
    blobs: BlobStore,
    book: RuleBook,
    plan: Record,
    remaining: Callable[[], float] | None,
    attempted: set[str],
) -> dict[int, Record]:
    """Use cached claims on resume. A missing claim never turns into a known negative."""
    check = VerificationPlan(view, study, book, blobs, buyer_config=buyer.cal)
    check.load(engine, blobs)
    step = plan["turn"]
    if check.jobs and remaining is not None:
        eligible = primary_jobs(view, check.slots, {step: plan["verification"]})
        config = check.provider
        jobs = requests(
            check, supports_strict_schema(config.model), attempted | (check.jobs.keys() - eligible)
        )
        if jobs:
            if problems := study.pricing.problems([("llm", config.model)], today=date.today()):
                raise ConfigError("cannot price verification: " + ", ".join(problems))
            if not os.environ.get(config.api_key_env):
                raise ConfigError(f"set {config.api_key_env} for the configured verifier")
            limits = study.cal.budget
            client = VerifierClient(config, supports_strict_schema(config.model))
            async with Ledger(engine, blobs, study.pricing) as ledger:
                for job in jobs:
                    budget = CallBudget(
                        Caps(limits.usd_total, limits.usd_per_provider, max(0.0, remaining())),
                        spent(engine, view["study"]),
                    )
                    await extract_batch(
                        check, job, ledger, budget, client, phase=view["stage"] + "-verification"
                    )
                    attempted.update(job.keys.values())
    index = GradeIndex(check.report())
    return grade_cells(view["paired_report"], index, step, plan["metric"])
