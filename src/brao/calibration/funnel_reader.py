"""Offline access to the JSON used by BRAO reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from brao.calibration.agreement_report import agreement_checkpoint_id, tree_agreement_snapshot
from brao.calibration.brief_study import frozen_buyer_mode
from brao.calibration.funnel_graph import GRAPH_SCHEMA, graph_groups, graph_snapshot
from brao.calibration.graybox_format import normalize_paired_report, side_field
from brao.calibration.order_funnel_query import (
    Metric,
    OrderFunnel,
    Outcome,
    matches_outcome,
    metric_key,
    page,
)
from brao.calibration.order_snapshot import ORDER_SCHEMA, from_order_report
from brao.calibration.rank_metrics import hit_metrics, rank_hit, shortlist_recommended
from brao.calibration.report_folder import report_source
from brao.calibration.scenario_funnel import SCHEMA as SCENARIO_SCHEMA
from brao.calibration.scenario_funnel import ScenarioFunnel
from brao.category.dialogues import ALL_PERMUTATIONS, FIRST_MESSAGE
from brao.category.mentioned_competitors import MENTIONED_METHOD
from brao.errors import ConfigError

Record = dict[str, Any]


def _read(path: Path) -> Record:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read the saved report {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("expected a saved BRAO report object")
    return data


class QuestionGraph:
    def __init__(self, data: Record) -> None:
        required = {
            "groups",
            "texts",
            "web",
            "summary",
            "signals",
            "confidence",
            "stage",
            "company",
            "mention_method",
        }
        if not required <= data.keys():
            raise ConfigError("incomplete question graph in the saved funnel")
        self.data = normalize_paired_report(data)
        self.groups: list[Record] = data["groups"]
        for group in self.groups:
            if not {"box", "provider", side_field(data), "nodes", "web_metrics"} <= group.keys():
                raise ConfigError("incomplete question graph group in the saved funnel")
            if "autodiscovery" in group:
                raise ConfigError("unsupported question graph format")

    def overview(self) -> Record:
        if panel := self.data.get("graybox"):
            field = side_field(self.data)
            return {
                "kind": "graybox",
                "study_type": panel["design"]["comparison_kind"],
                **{k: v for k, v in panel.items() if k not in ("metric_turns", "by_scenario")},
                "groups": [{"group": i, field: g[field]} for i, g in enumerate(self.groups)],
                "verification_rules": list(self.data.get("verification", {}).get("rules", {})),
            }
        modes = {g.get("buyer_mode") for g in self.groups}
        return {
            "kind": "agreement" if "agreement" in self.data else "question_graph",
            **({"buyer_mode": next(iter(modes))} if len(modes) == 1 and None not in modes else {}),
            **(
                {
                    "agreement": {
                        **{
                            k: agreement[k]
                            for k in ("provider", "arms", "metrics", "status", "calibration")
                        },
                        **{
                            k: agreement[k]
                            for k in ("spent_usd", "budget_usd", "native_request")
                            if k in agreement
                        },
                        **(
                            {"primary_result": agreement["primary_result"]}
                            if "primary_result" in agreement
                            else {}
                        ),
                        "scenarios": {
                            k: {
                                field: v[field]
                                for field in (
                                    "label",
                                    "planned",
                                    "started",
                                    "completed",
                                    "paired_prefix",
                                )
                            }
                            for k, v in agreement["scenarios"].items()
                        },
                    }
                }
                if (agreement := self.data.get("agreement")) is not None
                else {}
            ),
            **({"page_test": self.data["page_test"]} if "page_test" in self.data else {}),
            **{
                k: self.data.get(k)
                for k in (
                    "stage",
                    "company",
                    "mention_method",
                    "confidence",
                    "control_graph",
                    "study_stage",
                )
            },
            "summary": self.data["summary"],
            "signals": self.data["signals"],
            "groups": [
                {
                    "group": i,
                    **{k: v for k, v in g.items() if k != "nodes"},
                    "node_count": len(g["nodes"]),
                }
                for i, g in enumerate(self.groups)
            ],
        }

    def group(self, index: int | None) -> Record:
        if index is None and len(self.groups) == 1:
            index = 0
        if index is None or not 0 <= index < len(self.groups):
            raise ConfigError("select a --group ID from brao report overview")
        return self.groups[index]

    def node(self, group: Record, node: str | None) -> Record:
        for n in group["nodes"]:
            if n["id"] == node:
                return dict(n)
        raise ConfigError("select a --node ID from brao report paths for this group")

    def paths(
        self,
        group: Record,
        parent: str | None,
        node: str | None,
        visited: bool,
        offset: int,
        limit: int,
    ) -> Record:
        if parent is not None and node is not None:
            raise ConfigError("choose --node for details or --parent for children")
        if parent is not None:
            self.node(group, parent)
        nodes = [self.node(group, node)] if node else group["nodes"]
        records = [
            {k: v for k, v in n.items() if k not in ("answers", "transitions")}
            for n in nodes
            if (parent is None or n.get("parent") == parent) and (not visited or n["answered"])
        ]
        return page(records, offset, limit)

    def replies(
        self, group: Record, node: Record, metric: Metric, outcome: Outcome | None
    ) -> list[Record]:
        ranks = hit_metrics(group.get("hits_at", ()))
        metric_key(metric, group["web_metrics"], ranks)
        rows = []
        for a in node["answers"]:
            recommended = shortlist_recommended(a)
            saved = self.data.get("web", {}).get(a["run_key"], {}).get("signals", {})
            web = {key: saved.get(key) for key in group["web_metrics"]}
            outcomes = {"mentioned": a.get("mentioned"), "recommended": recommended, **web}
            if metric in ranks:
                outcomes[metric] = a.get(
                    metric,
                    rank_hit(recommended, a.get("rank"), ranks[metric], a.get("rank_bounds")),
                )
            if matches_outcome(outcomes[metric], outcome):
                rows.append(
                    {
                        **a,
                        "recommended": recommended,
                        "web": web,
                        "buyer_question": (a.get("ending") or {}).get("question") or node["prompt"],
                        "modules": a.get("modules", node.get("modules", [])),
                    }
                )
        return rows

    def answer(self, key: str) -> Record:
        uses = []
        sha = None
        for index, group in enumerate(self.groups):
            for node in group["nodes"]:
                for a in node["answers"]:
                    if a["run_key"] == key:
                        sha = a.get("answer_blob") or sha
                        uses.append(
                            {
                                "group": index,
                                "node": node["id"],
                                **a,
                                "buyer_question": (a.get("ending") or {}).get("question")
                                or node["prompt"],
                            }
                        )
        if not uses:
            raise ConfigError("unknown run key; use brao report replies")
        web_evidence = self.data.get("web", {}).get(key)
        if self.data.get("graybox"):
            from brao.calibration.graybox_report import answer_evidence

            web_evidence = answer_evidence(self.data, key)
        return {
            "run_key": key,
            "answer_blob": sha,
            "text": self.data["texts"].get(sha),
            "text_available": bool(self.data["texts"].get(sha)),
            "uses": uses,
            **(
                {"mention_evidence": uses[0]["mention_evidence"]}
                if uses[0].get("mention_evidence")
                else {}
            ),
            "web_evidence": web_evidence,
        }


def _check_policy(policy: Record) -> None:
    if policy.get("method") != MENTIONED_METHOD or not isinstance(policy.get("conditions"), dict):
        raise ConfigError("unsupported conditional closing format in the saved report")


def _check_design(design: Record) -> None:
    if design.get("order_catalog") != ALL_PERMUTATIONS:
        raise ConfigError("unsupported requirement order catalog in the saved report")
    if design.get("mention_method") not in ("aliases", "contextual") or "confidence" not in design:
        raise ConfigError("the saved report needs an explicit mention method and confidence level")
    if design.get("recommendation_endpoint") not in ("last_substantive", "explicit_final"):
        raise ConfigError("unsupported recommendation endpoint in the saved report")
    if design["method"] == "scenario-tree-v1":
        modes = design["modes"]
        if not modes or modes.keys() != design["boxes"].keys():
            raise ConfigError("the saved report needs a buyer mode for every box")
        for mode in modes.values():
            frozen_buyer_mode(mode)
    else:
        frozen_buyer_mode(design.get("buyer_mode"))
        if "ending" not in design:
            raise ConfigError("missing reviewed ending in the saved order design")
    for policy in design.get("mentioned_comparisons", {}).values():
        _check_policy(policy)


def portable_funnel(data: Record) -> QuestionGraph | OrderFunnel | ScenarioFunnel:
    if data.get("schema") == SCENARIO_SCHEMA:
        return ScenarioFunnel(data)
    return _portable(data)


def _portable(data: Record) -> QuestionGraph | OrderFunnel:
    if data["schema"] == GRAPH_SCHEMA:
        return QuestionGraph(data)
    if data["schema"] == ORDER_SCHEMA:
        design = data.get("design", {})
        _check_design(design)
        if design.get("method") != "balanced-independent-orders-v1":
            raise ConfigError("unsupported order funnel design")
        return OrderFunnel(data)
    raise ConfigError(f"unsupported BRAO funnel schema {data['schema']!r}")


def _companion(path: Path, schema: str) -> Record:
    if not path.name.endswith(("_report.json", "_before_recovery.json")):
        return {}
    stage = path.name.removesuffix("_report.json").removesuffix("_before_recovery.json")
    companion = path.parent / stage / "report.json"
    if companion.is_file():
        saved = _read(companion)
        if saved.get("schema") != schema:
            raise ConfigError(f"unsupported companion funnel format in {companion}")
        return _portable(saved).data
    return {}


def read_funnel(path: Path) -> QuestionGraph | OrderFunnel | ScenarioFunnel:
    path = report_source(path)
    data = _read(path)
    try:
        if "schema" in data:
            return portable_funnel(data)
        design = data.get("design", {})
        if design.get("kind") == "agreement" and "assignments" in data:
            companion = path.with_suffix("") / "report.json"
            if companion.is_file():
                graph = _portable(_read(companion))
                if isinstance(graph, QuestionGraph) and (
                    graph.data.get("agreement", {}).get("checkpoint_id")
                    == agreement_checkpoint_id(data)
                ):
                    return graph
            raise ConfigError(
                "publish this agreement checkpoint using the original selection and --report-only"
            )
        if design.get("method") == "balanced-independent-orders-v1":
            _check_design(design)
            return OrderFunnel(from_order_report(data, path), native_checkpoint=True)
        design = data.get("plan", {}).get("design", {})
        if design.get("method") != "scenario-tree-v1" or design.get("collection") != "agreement":
            raise ConfigError(
                "unsupported BRAO report format. Open a current scenario or order checkpoint "
                "or its published funnel."
            )
        _check_design(design)
        if design.get("first_message") != FIRST_MESSAGE:
            raise ConfigError("unsupported opening format in the saved agreement checkpoint")
        # Only the display name and verbatim text come from the companion. Measurements
        # and classifications come from this checkpoint, including a pre-recovery copy.
        saved = _companion(path, GRAPH_SCHEMA)
        stage = path.name.removesuffix("_report.json").removesuffix("_before_recovery.json")
        company = saved.get("company") or next(
            (p["company"] for p in design.get("mentioned_comparisons", {}).values()),
            design["company_vendor"],
        )
        snapshot = graph_snapshot(
            stage,
            company,
            graph_groups(data),
            data["web_evidence"],
            data["web_summary"],
            design["confidence"],
            saved.get("texts", {}).get,
            mention_method=design["mention_method"],
            mention_protocol_sha256=design.get("mention_protocol_sha256"),
        )
        if agreement := tree_agreement_snapshot(data):
            snapshot["agreement"] = agreement
        return QuestionGraph(snapshot)
    except (AttributeError, KeyError, ValueError, IndexError, TypeError) as exc:
        raise ConfigError(
            f"invalid or unsupported BRAO funnel format in {path.name}: {exc}"
        ) from exc


def order_archive(path: Path, funnel: OrderFunnel) -> Record:
    return _companion(path, ORDER_SCHEMA) if funnel.native_checkpoint else funnel.data


def order_graph(archive: Record) -> QuestionGraph:
    graph = archive.get("question_graph")
    if graph is None:
        raise ConfigError("this order report has no archived graph groups; use report paths")
    if graph.get("schema") != GRAPH_SCHEMA:
        raise ConfigError("unsupported question graph format in the saved order funnel")
    return QuestionGraph({**graph, "texts": archive["texts"], "web": archive["web"]})


def read_answer(
    path: Path, key: str, funnel: QuestionGraph | OrderFunnel | ScenarioFunnel
) -> Record:
    if isinstance(funnel, OrderFunnel) and key not in funnel.data["answers"]:
        # A graph group may contain a supplementary or unfinished receipt.
        return order_graph(order_archive(path, funnel)).answer(key)
    result = funnel.answer(key)
    if (
        isinstance(funnel, OrderFunnel)
        and path.name.endswith(("_report.json", "_before_recovery.json"))
        and funnel.native_checkpoint
        and not result["text_available"]
    ):
        sha = funnel.data["answers"][key].get("blob")
        text = order_archive(path, funnel).get("texts", {}).get(sha)
        result.update(text=text, text_available=bool(text))
    return result
