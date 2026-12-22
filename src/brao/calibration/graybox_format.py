"""Translate collector slots to the public vocabulary of a paired report."""

from __future__ import annotations

from typing import Any

from brao.calibration import agreement_summary as agreement
from brao.calibration.ab_sensitivity import attach_sensitivity
from brao.calibration.graybox_protocol import public_design
from brao.category.scenario_policy import CLOSING
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import ConfigError

Record = dict[str, Any]
_BOX = {"bb": "blackbox", "a": "graybox"}


def side_field(report: Record) -> str:
    design = report.get("graybox", {}).get("design", {})
    return "box" if design.get("comparison_kind") == "agreement" else "arm"


def sides(report: Record) -> list[str]:
    field = side_field(report)
    return [group[field] for group in report["groups"]]


def replies(turn: Record) -> Record:
    boxes: Record | None = turn.get("boxes")
    return turn if boxes is None else boxes


def pair_turn(row: Record, step: str) -> Record | None:
    """Only final selects a dedicated closing, even when it has a recorded number."""
    number = row["final_turn"] if step == "final" else int(step)
    turn: Record | None = next((t for t in row["turns"] if t["turn"] == number), None)
    if (
        step != "final"
        and turn
        and (turn.get("native_ending") or CLOSING in turn.get("modules", []))
    ):
        return None
    return turn


def _boxes(entries: Record) -> Record:
    return {_BOX[key]: entries[key] for key in _BOX if key in entries}


def _box_label(record: Record) -> Record:
    if "arm" not in record:
        return record
    return {**{k: v for k, v in record.items() if k != "arm"}, "box": _BOX[record["arm"]]}


def name_box_rates(panel: Record) -> None:
    """Publish Agreement rate tables without renaming the stored replies twice."""
    for section in (panel, *panel.get("by_scenario", {}).values()):
        for series in (section["turns"], *section.get("metric_turns", {}).values()):
            for cell in series.values():
                if "arms" in cell:
                    cell["boxes"] = _boxes(cell.pop("arms"))


def _name_boxes(report: Record) -> None:
    """Name boxes once at publication and when reading old portable reports.

    Collection checkpoints still use bb/a. Page receipts and closing decisions
    can be shared with a running collector, so replace those nested values.
    """
    panel = report["graybox"]
    report["groups"] = [_box_label(group) for group in report["groups"]]
    name_box_rates(panel)
    for row in report.get("dialogues", []):
        for turn in row["turns"]:
            turn["boxes"] = _boxes(turn)
            for key in _BOX:
                turn.pop(key, None)
            if turn.get("closing_grounded") is not None:
                turn["closing_grounded"] = _boxes(turn["closing_grounded"])
            if "sources" in turn:
                turn["sources"] = [_box_label(page) for page in turn["sources"]]
        for step, values in (row.get("outcomes") or {}).items():
            row["outcomes"][step] = _boxes(values)
    grades = report.get("verification") or {}
    for case in grades.get("cases", []):
        case["boxes"] = _boxes(case.pop("arms"))
    if "rows" in grades:
        grades["rows"] = [_box_label(grade) for grade in grades["rows"]]


def _archived_outcomes(row: Record, panel: Record, labels: list[str]) -> Record:
    """Rebuild the endpoint index from replies in older portable reports."""
    metrics = ("recommended", *panel.get("metric_turns", {}))
    pruned = row.get("native_final", {}).get("outcome") == "pruned"
    recorded = {turn["turn"] for turn in row["turns"]}
    last = max(recorded, default=0)
    outcomes = {}
    for step in panel["turns"]:
        turn = pair_turn(row, step)
        if turn is not None:
            entries = replies(turn)
        elif step == "final" and pruned:
            # Match endpoint_cell: only a complete replay inherits the early
            # exit. It establishes a missed recommendation, not a non-mention.
            entries = {
                side: {m: False for m in metrics if m != "mentioned"}
                for side in labels
                if side == "blackbox"
                or (
                    not row.get("issue")
                    and all(replies(t).get(side, {}).get("answer_blob") for t in row["turns"])
                )
            }
        elif step == "final":
            entries = {"blackbox": row.get("native_final", {})}
        elif (
            int(step) in recorded
            or (pruned and int(step) > last)
            or (row["final_turn"] is not None and int(step) > row["final_turn"])
        ):
            # A recorded closing is excluded by pair_turn. A missing record
            # at the expected final position, however, remains unknown.
            entries = dict.fromkeys(labels, dict.fromkeys(metrics, False))
        else:
            entries = {}
        outcomes[step] = {
            side: {metric: entries.get(side, {}).get(metric) for metric in metrics}
            for side in labels
        }
    return outcomes


def _native_repeats(report: Record) -> None:
    """Compare every native repeat, including starts collected after the source pilot.

    Reading from the portable outcomes keeps the benchmark in sync with blind
    reviews, and lets a complete older archive be republished without a ledger.
    """
    panel = report["graybox"]
    reference = panel.get("native_reference")
    if not reference:
        return
    rows = report["dialogues"]
    extra = report.get("unreplayed_native", [])
    seeds = reference.get("source_dialogues", reference["dialogues"])
    if seeds > panel.get("seed_pairs", len(rows)) + len(extra):
        # A legacy partial replay only has aggregates for the unreplayed source.
        # Keep that benchmark rather than silently dropping the extra dialogues.
        return
    panel["native_reference"] = agreement.reference_scope(seeds, len(rows) + len(extra))
    for name, part in (panel.get("by_scenario") or {"": panel}).items():
        group = [r for r in rows if not name or r["scenario"] == name]
        outside = [r for r in extra if not name or r["scenario"] == name]
        for step in part["turns"]:
            scripts: dict[str, tuple[str, Record]] = {}
            for row in group:
                turn = pair_turn(row, step)
                if not turn or not (key := turn["boxes"].get("blackbox", {}).get("run_key")):
                    continue
                prefix = [t["question"] for t in row["turns"] if t["turn"] <= turn["turn"]]
                if len(prefix) != turn["turn"] or not all(prefix):
                    continue
                # A scripted closing can vary with the order of the named rivals.
                scripts[sha256_hex(key)] = (
                    sha256_hex(canonical_json(prefix)),
                    row["outcomes"][step]["blackbox"],
                )
            for source in outside:
                if record := source["steps"].get(step):
                    scripts.setdefault(record["reply"], (record["prefix"], record["scores"]))
            for metric in ("recommended", "mentioned", *(f"hits@{k}" for k in panel["hits_at"])):
                series = part["turns"] if metric == "recommended" else part["metric_turns"][metric]
                series[step]["native_vs_native"] = agreement.native_matches(
                    [(q, v.get(metric)) for q, v in scripts.values()]
                )


def normalize_paired_report(report: Record) -> Record:
    """Use one format for the CLI and the HTML viewer, including archived pairs."""
    if not (panel := report.get("graybox")):
        return report
    panel["design"] = public_design(panel["design"])
    # A per-scenario overview contains errors alone. Inspect a detail row to
    # detect archived collector names without altering the overview.
    sample = next(iter(panel.get("by_scenario", {}).values()), panel)
    if side_field(report) == "box" and "arms" in sample["turns"]["final"]:
        _name_boxes(report)
    for row in report.get("dialogues", []):
        if row.get("outcomes") is None:
            row["outcomes"] = _archived_outcomes(row, panel, sides(report))
    if panel["design"].get("agreement_protocol") == agreement.PROTOCOL:
        _native_repeats(report)
    elif panel["design"].get("comparison_kind") == "ab":
        attach_sensitivity(panel)
    return report


def scenario_view(report: Record, selector: str | None) -> Record:
    """Project a saved pool. Keep global pair IDs for report answer and evidence."""
    if selector is None:
        return report
    panel = report["graybox"]
    design = panel["design"]
    names = design.get("scenarios") or [design["scenario"]]
    key = selector.removeprefix("scenario:").removeprefix("order:")
    matches = [name for name in names if key in (name, name.split("/", 1)[-1])]
    if len(matches) != 1:
        raise ConfigError("saved graybox scenario is " + ", ".join(names))
    if "by_scenario" not in panel:
        return report
    name = matches[0]
    part = panel["by_scenario"][name]
    filtered = {
        key: panel[key]
        for key in (
            "source_collection",
            "source_selection",
            "derived_from",
            "fixed_score",
            "report_brao_version",
            "buyer_mode",
            "metrics",
            "hits_at",
            "interval_method",
            "interval_scope",
            "company_label",
            "module_labels",
            "proposal",
        )
        if key in panel
    }
    filtered.update(
        part,
        scenario_label=panel["scenario_labels"][name],
        design={**design, "scenario": name},
        pool_status=panel["status"],
        **({"weighting": panel["weighting"]} if "weighting" in panel else {}),
    )
    result = {
        **report,
        "graybox": filtered,
        "dialogues": [row for row in report["dialogues"] if row["scenario"] == name],
    }
    if saved := report.get("verification"):
        cases = saved.get("by_scenario", {}).get(name, [])
        applied = {case["rule"] for case in cases}
        result["verification"] = {
            **saved,
            "rules": {k: v for k, v in saved["rules"].items() if k in applied},
            "cases": cases,
            "rows": [row for row in saved["rows"] if row["scenario"] == name],
        }
    return result
