"""Observed outcomes and prices for planning one binary rate on a buyer scenario."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from brao.calibration.buyer_web import web_signal_labels
from brao.calibration.order_funnel_query import metric_key
from brao.calibration.paired_sample import PairedPilot
from brao.calibration.rank_metrics import hit_metrics, rank_hit, shortlist_recommended
from brao.calibration.report_folder import report_source
from brao.calibration.requirement_order import order_rotation
from brao.calibration.scenario_funnel import SCHEMA, ScenarioFunnel
from brao.config.calibration import DEFAULT_HITS_AT
from brao.errors import ConfigError

Record = dict[str, Any]


@dataclass(frozen=True)
class Counts:
    starts: int
    hits: int
    valid: int  # A reply exists and this particular event is known.
    unknown: int

    @classmethod
    def from_replies(cls, outcomes: Iterable[tuple[bool | None, bool]]) -> Counts:
        starts = hits = valid = unknown = 0
        for value, reached in outcomes:
            starts += 1
            hits += value is True
            valid += reached and value is not None
            unknown += value is None
        return cls(starts, hits, valid, unknown)

    @classmethod
    def final_recommendations(cls, row: Record) -> Counts:
        valid = row.get("valid_final_replies", row["recommended"] + row["not_recommended"])
        return cls(row["started"], row["recommended"], valid, row["unknown"])


@dataclass(frozen=True)
class SampleEvidence:
    counts: Counts
    provider: str
    harness: str
    rounds: int
    usd: Decimal | None
    description: str
    repeat_unit: str | None = None  # Tree checkpoints price complete arm rounds.
    orders_per_block: int = 1


def _choose(value: str | None, available: Iterable[str], option: str) -> str:
    choices = sorted(set(available))
    if value is not None and value in choices:
        return value
    if value is None and len(choices) == 1:
        return choices[0]
    if option == "--harness" and value == "bb":
        raise ConfigError("choose a report with native replies for this sample-size plan")
    raise ConfigError(f"choose {option} from the saved report: {', '.join(choices) or 'none'}")


def _read(path: Path) -> Record:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError("expected a saved BRAO report object")
    return data


def _scenario_rows(
    funnel: ScenarioFunnel, scenario: str, turn: str, metric: str
) -> tuple[Counts, list[Record]]:
    name = scenario.removeprefix("scenario:")
    if name not in funnel.design["scenario_ids"]:
        raise ConfigError(
            "choose an assigned scenario from: " + ", ".join(funnel.design["scenario_ids"])
        )
    if turn not in funnel.steps or metric not in funnel.metrics:
        raise ConfigError(f"choose a turn from {funnel.steps} and a metric from {funnel.metrics}")
    rows = funnel.select("scenario:" + name)
    counts = Counts.from_replies(
        (funnel.value(row, turn, metric), funnel.answer_at(row, turn) is not None) for row in rows
    )
    return counts, rows


def _scenario_evidence(
    report: Record, provider: str | None, harness: str | None, scenario: str, turn: str, metric: str
) -> SampleEvidence:
    funnel = ScenarioFunnel(report)
    provider = _choose(provider, [funnel.design["provider"]], "--provider")
    harness = _choose(harness, [funnel.design["harness"]], "--harness")
    counts, rows = _scenario_rows(funnel, scenario, turn, metric)
    # A pending start may already have incurred charges without a final receipt.
    # Spend from the other scenarios cannot establish this scenario's price.
    usd = None
    if rows and all(
        row["end_reason"] != "pending"
        and isinstance(cost := row.get("cost_usd"), (int, float))
        and not isinstance(cost, bool)
        and math.isfinite(cost)
        and cost >= 0
        for row in rows
    ):
        usd = sum((Decimal(str(row["cost_usd"])) for row in rows), Decimal(0))
    return SampleEvidence(
        counts, provider, harness, len(rows), usd, "assigned scenario", "full scenario dialogue"
    )


def _control_evidence(
    report: Record,
    path: Path,
    provider: str | None,
    harness: str | None,
    scenario: str,
    turn: str,
    metric: str,
) -> SampleEvidence:
    if harness not in (None, "bb"):
        raise ConfigError("the native control measures only bb")
    groups = [
        row
        for row in report["groups"]
        if (name := row.get("scenario") or row.get("brief"))
        and scenario.removeprefix("scenario:") in (name, f"{name}/control")
    ]
    if not groups:
        raise ConfigError(f"no native control for {scenario} in this report")
    provider = _choose(provider, (row["provider"] for row in groups), "--provider")
    row = next(r for r in groups if r["provider"] == provider)
    multi = "scenario" in row
    finished = (
        row["complete"] == row["planned"]
        if multi
        else all(r["status"] not in {"pending", "running", "not_started"} for r in row["answers"])
    )
    if not row["started"] or row["started"] != row["planned"] or not finished:
        raise ConfigError("the selected native control has unfinished repeats")
    if "measured_usd" not in row:
        raise ConfigError("the control report is missing its measured_usd field")
    if metric == "recommended" and (turn == "final" or (not multi and turn == "1")):
        counts = Counts.final_recommendations(row)
    elif multi:
        linked = row.get("report")
        if not linked or not (path.parent / linked).is_file():
            raise ConfigError("this selection needs the linked turn-by-turn control report")
        detail = _scenario_evidence(
            _read(path.parent / linked), provider, "bb", row["scenario"], turn, metric
        )
        counts = detail.counts
        if counts.starts != row["started"]:
            raise ConfigError("the linked control report has a different number of starts")
    else:
        if turn not in {"1", "final"}:
            raise ConfigError("a single-message control has only Answer 1 and Final answer")
        cutoffs = hit_metrics(report.get("hits_at", DEFAULT_HITS_AT))
        metric_key(metric, web_signal_labels(provider, "bb"), cutoffs)
        if metric == "mentioned":
            valid, hits = row["mention_known"], row["mentioned"]
        elif metric in cutoffs:
            values = [
                rank_hit(
                    a.get("recommended", a["rank"] is not None),
                    a["rank"],
                    cutoffs[metric],
                    a.get("rank_bounds"),
                )
                if a["status"] == "valid" and "rank" in a
                else None
                for a in row["answers"]
            ]
            valid, hits = len(values) - values.count(None), values.count(True)
        else:
            web = row.get("web_counts", {}).get(metric)
            if web is None:
                raise ConfigError(f"the control report has no saved counts for {metric}")
            valid, hits = web["known"], web["yes"]
        counts = Counts(row["started"], hits, valid, row["started"] - valid)
    unit = "native scenario control" if multi else "one-turn native control"
    price = row["measured_usd"]
    return SampleEvidence(
        counts,
        provider,
        "bb",
        counts.starts,
        Decimal(str(price)) if price is not None else None,
        unit,
        unit,
    )


def _checkpoint_counts(
    report: Record,
    point: Record,
    row: Record,
    provider: str,
    harness: str,
    turn: str,
    metric: str,
) -> Counts:
    if turn == "final" and metric == "recommended":
        return Counts.final_recommendations(row)
    cutoffs = hit_metrics(report.get("hits_at", DEFAULT_HITS_AT))
    metric_key(metric, web_signal_labels(provider, harness), cutoffs)
    turns = {
        r["turn"]: {a["repeat"]: a for a in r["answers"]}
        for r in point.get("funnel", [])
        if (r["brief"], r["scenario"], r["harness"]) == (row["brief"], row["scenario"], harness)
    }
    dialogues = row.get("dialogues", [])
    if not turns or len(dialogues) != row["started"]:
        raise ConfigError(
            "this checkpoint has only final totals. Supply saved replies for this selection."
        )
    if turn != "final" and turn not in {str(n) for n in turns}:
        raise ConfigError(f"choose final or a saved answer number from {sorted(turns)}")
    last = max(turns)
    outcomes = []
    for dialogue in dialogues:
        repeat = dialogue["repeat"]
        final_turn = dialogue.get("outcome_turn") or last
        number = final_turn if turn == "final" else int(turn)
        reply = turns.get(number, {}).get(repeat)
        if reply is None:
            ended = (
                number in dialogue.get("skipped_turns", ())
                or dialogue["final_outcome"] == "pruned"
                or (dialogue.get("outcome_source") == "previous_reply" and number > final_turn)
            )
            outcomes.append((False if ended else None, False))
            continue
        if metric == "mentioned":
            value = reply["mentioned"]
        elif metric == "recommended":
            value = shortlist_recommended(reply)
        elif metric in cutoffs:
            value = rank_hit(
                shortlist_recommended(reply),
                reply.get("rank"),
                cutoffs[metric],
                reply.get("rank_bounds"),
            )
        else:
            value = (
                report.get("web_evidence", {})
                .get(reply["run_key"], {})
                .get("signals", {})
                .get(metric)
            )
        outcomes.append((value, True))
    return Counts.from_replies(outcomes)


def _checkpoint_evidence(
    report: Record, provider: str | None, harness: str | None, scenario: str, turn: str, metric: str
) -> SampleEvidence:
    provider = _choose(provider, report["providers"], "--provider")
    state = report["providers"][provider]
    complete = state.get("last_complete") or state.get("last_observed")
    point = complete or state.get("incomplete")
    if not point:
        raise ConfigError(f"no saved checkpoint for provider {provider}")
    rows = point.get("final_outcomes", [])
    matches = [r for r in rows if f"{r['brief']}/{r['scenario']}" == scenario]
    if not matches:
        names = sorted(
            {f"{r['brief']}/{r['scenario']}" for r in rows if harness in (None, r["harness"])}
        )
        raise ConfigError(
            f"choose a final scenario for {provider} from: {', '.join(names) or 'none'}"
        )
    harness = _choose(harness, (r["harness"] for r in matches), "--harness")
    row = next(r for r in matches if r["harness"] == harness)
    counts = _checkpoint_counts(report, point, row, provider, harness, turn, metric)
    rounds = point["rounds"]
    rotation = order_rotation(report.get("plan", {}).get("design", {}))
    entry = rotation.get(row["brief"], {})
    sampled = any(key.rsplit("/", 1)[0] == scenario for key in entry.get("paths", {}))
    block = len(entry["orders"]) if sampled else 1
    if sampled and not counts.starts:
        raise ConfigError("no starts for the selected order at this checkpoint")
    if not complete:
        if not rounds or counts.starts != row["planned"] or counts.unknown:
            raise ConfigError(
                "the selected path has unfinished or unknown outcomes at this checkpoint"
            )
        return SampleEvidence(
            counts,
            provider,
            harness,
            rounds,
            None,
            f"resolved path in a partial checkpoint through round {rounds}",
        )
    charges = point.get("costs_by_arm", {}).get(harness)
    usd = (
        Decimal(str(charges["answers_usd"])) + Decimal(str(charges["selector_usd"]))
        if charges and charges.get("priced")
        else None
    )
    return SampleEvidence(
        counts,
        provider,
        harness,
        rounds,
        usd,
        f"checkpoint through round {rounds}",
        orders_per_block=block,
    )


def sample_evidence(
    source: Path,
    provider: str | None,
    harness: str | None,
    scenarios: list[str] | None,
    turn: str,
    metric: str,
) -> SampleEvidence | PairedPilot:
    path = report_source(source)
    try:
        report = _read(path)
        if panel := report.get("graybox"):
            return PairedPilot.read(panel, provider, scenarios, turn, metric)
        if not scenarios:
            raise ConfigError("select one --scenario for a saved report")
        # A single-rate forecast has always used the last supplied selection.
        scenario = scenarios[-1]
        if report.get("schema") == SCHEMA:
            return _scenario_evidence(report, provider, harness, scenario, turn, metric)
        if isinstance(report.get("groups"), list) and "schema" not in report:
            return _control_evidence(report, path, provider, harness, scenario, turn, metric)
        # Only smoke and agreement checkpoints use the per-round cost model.
        collection = report.get("plan", {}).get("design", {}).get("collection")
        if isinstance(report.get("providers"), dict) and collection in (None, "smoke", "agreement"):
            return _checkpoint_evidence(report, provider, harness, scenario, turn, metric)
        raise ConfigError(
            "supply an assigned-scenario funnel or a buyer control, smoke or agreement checkpoint"
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ConfigError(f"cannot read the saved sample in {path.name}: {exc}") from exc
