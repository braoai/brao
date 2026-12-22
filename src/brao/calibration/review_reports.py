"""Rebuild report views from a reviewed snapshot without rerunning buyer decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from brao.answer.mentions import mention_history
from brao.calibration import agreement_summary as agreement
from brao.calibration.funnel_graph import visibility_counts, write_graph_report
from brao.calibration.funnel_reader import QuestionGraph
from brao.calibration.graybox_format import name_box_rates, pair_turn, replies, sides
from brao.calibration.graybox_report import comparison_arms, paired_summaries
from brao.calibration.order_funnel_query import OrderFunnel
from brao.calibration.order_report import write_order_report
from brao.calibration.order_snapshot import refresh_order_metrics
from brao.calibration.paired_goal import verdict
from brao.calibration.paired_score import METHOD as PAIRED_SCORE
from brao.calibration.scenario_funnel import ScenarioFunnel, write_scenario_report
from brao.errors import ConfigError

Record = dict[str, Any]


def _patch(reply: Record, changes: Record) -> None:
    if labels := changes.get(reply.get("run_key", "")):
        reply.update(labels)
        reply.setdefault("reviewed_metrics", {}).update(labels)
        if "extracted" in reply and "recommended" in labels:
            reply["extracted"] = True


def _graph(graph: Record, changes: Record, first: Record) -> None:
    for group in graph.get("groups", []):
        # A partial or recovered order can have no primary row. The same
        # repeat ID still follows its replies through the separate graph.
        histories: dict[int, bool | None] = {}
        affected: set[int] = set()
        for node in sorted(group["nodes"], key=lambda n: n["turn"]):
            answers = node["answers"]
            for answer in answers:
                _patch(answer, changes)
                if "first_mention" in answer:
                    repeat, key = answer["repeat"], answer["run_key"]
                    earlier = histories.get(repeat, False if node["turn"] == 1 else None)
                    initial, histories[repeat] = mention_history(earlier, answer["mentioned"])
                    if "mentioned" in changes.get(key, {}):
                        affected.add(repeat)
                    if repeat in affected:
                        answer["first_mention"] = first.get(key, initial)
            if "visibility_counts" in node:
                unique = len({a["repeat"] for a in answers}) == len(answers)
                level = (
                    graph["confidence"]
                    if unique and not group["partial"] and not group.get("scope")
                    else None
                )
                visibility_counts(node, group["hits_at"], level)
                node.update(
                    mentions=sum(a["mentioned"] is True for a in answers),
                    recommendations=node["visibility_counts"]["Recommended"]["yes"],
                    first_mentions=sum(a["first_mention"] is True for a in answers),
                    valid=sum(a["extracted"] for a in answers),
                )


def _orders(report: OrderFunnel, changes: Record) -> None:
    data = report.data
    for key, labels in changes.items():
        if answer := data["answers"].get(key):
            answer.setdefault("reviewed_metrics", {}).update(labels)
    for row in report.rows:
        for step in row["turns"]:
            labels = changes.get(step.get("key"), {})
            step["m"] = labels.get("mentioned", step["m"])
            step["r"] = labels.get("recommended", step["r"])
    # The same substantive answer can be projected into the endpoint slot.
    # Compute its first-mention status only at the actual buyer question.
    first = {
        step["key"]: report.receipt(row, i)["first_mention"]
        for row in report.rows
        for i, step in enumerate(row["turns"])
        if step["answered"] and step["sourceTurn"] == i + 1
    }
    _graph(data.get("question_graph", {}), changes, first)
    refresh_order_metrics(data, regraded=True)


def refresh_primary(panel: Record) -> None:
    original = panel.get("primary_result")
    if not original or original["metric"].startswith("verification:"):
        return
    design = panel["design"]
    plan = {key: original[key] for key in design["primary"] if key in original}
    metric, step = plan["metric"], plan["turn"]
    pending = original["decision"] == agreement.PENDING
    key = (
        "original_vs_native" if design["comparison_kind"] == "agreement" else "variant_vs_original"
    )

    def delta(part: Record) -> Record:
        series = part["turns"] if metric == "recommended" else part["metric_turns"][metric]
        change = dict(series[step][key])
        if pending and plan.get("interval_method") == PAIRED_SCORE:
            change["difference_interval_pp"] = None
        return change

    if design.get("agreement_protocol") == agreement.PROTOCOL and panel.get("by_scenario"):
        changes = {name: delta(part) for name, part in panel["by_scenario"].items()}
        result = agreement.decision_summary(changes, plan, pending=pending)
        for name, part in panel["by_scenario"].items():
            part["primary_result"] = {**plan, **result["by_scenario"][name]}
    else:
        result = delta(panel)
        result["decision"] = agreement.PENDING if pending else verdict(plan, result)
    panel["primary_result"] = {**plan, **result}
    if "final_recommendation_conclusion" in panel:
        lo, hi = result["difference_interval_pp"]
        panel["final_recommendation_conclusion"] = (
            "Favours edited pages"
            if lo > 0
            else "Favours original pages"
            if hi < 0
            else "Interval includes zero"
        )


def _paired(data: Record, changes: Record) -> None:
    panel = data["graybox"]
    design = panel["design"]
    arms = comparison_arms(design["comparison_kind"])
    public = sides(data)
    if public != (["blackbox", "graybox"] if arms[0] == "bb" else ["a", "b"]):
        raise ConfigError("review requires both saved sides of the comparison")
    samples: dict[str, list[Record]] = {step: [] for step in panel["turns"]}
    for row in data["dialogues"]:
        for turn in row["turns"]:
            for side in public:
                _patch(replies(turn).get(side, {}), changes)
        for step, cells in samples.items():
            turn = pair_turn(row, step)
            # Structural misses, unasked questions and shared prefixes are
            # properties of the collection. Only an observed reply can change.
            cell: Record = {"shared": bool(turn and turn.get("shared"))}
            for arm, side in zip(arms, public, strict=True):
                reply = replies(turn).get(side, {}) if turn else {}
                outcome = row["outcomes"][step][side]
                outcome.update(changes.get(reply.get("run_key", ""), {}))
                cell[arm] = {
                    **outcome,
                    "reached": bool(reply.get("run_key")),
                    "answer_blob": reply.get("answer_blob"),
                }
            cells.append(cell)
    _graph(data, changes, {})
    updated = paired_summaries(
        design,
        data["dialogues"],
        samples,
        panel["metrics"],
        panel.get("fixed_score", False),
    )
    if arms[0] == "bb":
        name_box_rates(updated)
        # Verification labels and aggregates in legacy reports that did not
        # save unreplayed scores survive a blind product-label review.
        for name, part in (updated.get("by_scenario") or {"": updated}).items():
            old = panel["by_scenario"][name] if name else panel
            for metric, series in {"recommended": part["turns"], **part["metric_turns"]}.items():
                prior = old["turns"] if metric == "recommended" else old["metric_turns"][metric]
                for step, entry in series.items():
                    if "native_vs_native" in prior[step]:
                        entry["native_vs_native"] = prior[step]["native_vs_native"]
    for name, part in updated.get("by_scenario", {}).items():
        part.update({k: v for k, v in panel["by_scenario"][name].items() if k not in part})
    panel.update(updated)
    refresh_primary(panel)


def publish_revision(
    report: QuestionGraph | ScenarioFunnel | OrderFunnel,
    entries: list[Record],
    directory: Path,
) -> None:
    data = report.data
    changes = {
        row["run_key"]: {
            k: v for k, v in row["after"].items() if v is not None and row["before"][k] is None
        }
        for row in entries
    }
    review = data["answer_reviews"][-1]
    if primary := data.get("graybox", {}).get("primary_result", data.get("primary")):
        review["original_primary"] = primary
    if isinstance(report, ScenarioFunnel):
        for row in report.rows:
            earlier: bool | None = False
            for reply in row["turns"]:
                _patch(reply, changes)
                reply["first_mention"], earlier = mention_history(earlier, reply["mentioned"])
        write_scenario_report(directory, data)
    elif isinstance(report, OrderFunnel):
        _orders(report, changes)
        write_order_report(directory, data)
    else:
        _paired(data, changes)
        write_graph_report(directory, data)
