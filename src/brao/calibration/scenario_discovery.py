"""Exploratory pairwise comparisons for independent scenario starts and observed paths."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

from brao.calibration.order_funnel_query import page
from brao.calibration.scenario_funnel import (
    FORMATION_NOTES,
    PATTERN_FORMATION,
    ScenarioFunnel,
    difference,
)
from brao.calibration.verification_report import VerificationIndex
from brao.errors import ConfigError

Record = dict[str, Any]


def ranked_pairs(groups: list[Record], sort: str) -> tuple[int, list[Record]]:
    by_case: dict[str, list[Record]] = defaultdict(list)
    for group in groups:
        by_case[group.get("rule", "")].append(group)
    items = []
    screened = 0
    for case in sorted(by_case):
        for a, b in combinations(sorted(by_case[case], key=lambda g: g["id"]), 2):
            # Each scenario, completed path or closing in a given scope has disjoint starts.
            delta = difference(a["stat"], b["stat"])
            if delta is None:
                continue
            screened += 1
            lo, hi = delta["observed"]
            if sort == "negative" and hi >= 0:
                continue
            score = lo if lo > 0 else min(0, hi)
            items.append(
                {
                    "select_a": a["id"],
                    "select_b": b["id"],
                    "label_a": a["label"],
                    "label_b": b["label"],
                    "a": a["stat"],
                    "b": b["stat"],
                    "difference_pp": delta,
                    "signed_gap_pp": score,
                    **({k: a[k] for k in ("rule", "revision", "read")} if case else {}),
                }
            )

    def sort_key(item: Record) -> tuple[float, str, str, str]:
        score = item["signed_gap_pp"]
        order = -abs(score) if sort == "absolute" else -score if sort == "descending" else score
        return order, item.get("rule", ""), item["select_a"], item["select_b"]

    items.sort(key=sort_key)
    return screened, items


class ScenarioDiscovery:
    def __init__(self, report: ScenarioFunnel, checks: VerificationIndex | None = None):
        self.report = report
        self.checks = checks or VerificationIndex(report)
        self.assigned = sorted(key for key in report.root_keys if key.startswith("scenario:"))
        self.paths = sorted(key for key in report.root_keys if key.startswith("path:"))

    def snapshot(self, levels: dict[float, str]) -> Record:
        """Embed summaries once per observed group. The browser only needs to pair their bounds."""
        roots = self.assigned + self.paths
        events = {
            k: {
                t: {
                    m: {
                        label: self.report.summary(k, t, m, level, per_comparison=True)
                        for level, label in levels.items()
                    }
                    for m in self.report.metrics
                }
                for t in self.report.steps
            }
            for k in roots
        }
        closing_groups: dict[str, list[Record]] = {k: [] for k in self.assigned}
        verifications: Record = {}
        if self.checks.rules:
            for grp in self.report.closing_selections.values():
                closing_groups[grp["assignment"]].append(
                    {
                        **{k: grp[k] for k in ("id", "label", "kind", "options")},
                        "members": [r["id"] for r in grp["rows"]],
                    }
                )
            for k in [*roots, *self.report.closing_selections]:
                cases: Record = {}
                for (rule, read), items in self.checks.samples(self.report.select(k)).items():
                    if read == "each_answer" or (
                        k.startswith("closing:") and read != "final_answer"
                    ):
                        continue
                    cases.setdefault(rule, {})[read] = {
                        label: {
                            status: self.checks.grade_rate(items, status, level)
                            for status in ("match", "mismatch")
                        }
                        for level, label in levels.items()
                    }
                verifications[k] = cases
        return {"events": events, "closing_groups": closing_groups, "verification": verifications}

    def _events(
        self, roots: list[str], turn: str, metric: str, level: float, with_evidence: bool
    ) -> tuple[list[Record], Record, Record]:
        if turn not in self.report.steps or metric not in self.report.metrics:
            raise ConfigError(
                f"choose an answer from {self.report.steps} and metric from {self.report.metrics}"
            )
        overview, groups, evidence = {}, [], {}
        for key in roots:
            overview[key] = {
                t: self.report.summary(key, t, metric, level, per_comparison=True)
                for t in self.report.steps
            }
            groups.append(
                {"id": key, "label": self.report.path_label(key), "stat": overview[key][turn]}
            )
            if with_evidence:
                evidence[key] = self.report.evidence(key, turn, metric)
        return groups, {"turn": turn, "metric": metric, "overview": overview}, evidence

    def _closing_assignment(self, assignment: str | None, selected: set[str]) -> str | None:
        if assignment is not None:
            if assignment not in self.assigned:
                raise ConfigError(f"choose an assigned scenario with --path from {self.assigned}")
            return assignment
        for key in self.assigned:
            cases = self.checks.samples(self.report.select(key), selected)
            if any(read == "final_answer" for _, read in cases):
                return key
        return None

    def _verification_panel(
        self,
        scope: str,
        rule: str | None,
        read: str,
        grade: str,
        level: float,
        assignment: str | None,
        minimum: int,
        with_evidence: bool,
    ) -> tuple[list[Record], Record, Record]:
        selected = {
            k: v
            for k, v in self.checks.select_rules(rule).items()
            if v["owner"] != "@study" or "final_answer" in v.get("read", [])
        }
        if rule is not None and not selected:
            raise ConfigError("use report verification for study-wide checks on individual replies")
        rules = set(selected)
        if scope == "closings":
            if read != "final_answer":
                raise ConfigError("observed closing options compare final_answer only")
            assignment = self._closing_assignment(assignment, rules)
            roots = sorted(
                k
                for k, group in self.report.closing_selections.items()
                if group["assignment"] == assignment
            )
        else:
            if assignment is not None:
                raise ConfigError("--path selects an assigned scenario within --scope closings")
            roots = self.assigned if scope == "branches" else self.paths
        groups: list[Record] = []
        evidence: dict[str, list[Record]] = defaultdict(list)
        excluded_groups: set[str] = set()
        excluded_starts: set[int] = set()
        for key in roots:
            cases = self.checks.samples(self.report.select(key), rules)
            for (case, role), samples in cases.items():
                if role != read:
                    continue
                if len(samples) < minimum:
                    excluded_groups.add(key)
                    excluded_starts.update(x["dialogue_id"] for x in samples)
                    continue
                revision = selected[case]["revision"]
                group = {
                    "id": key,
                    "label": self.report.path_label(key),
                    "rule": case,
                    "revision": revision,
                    "read": read,
                    "stat": self.checks.grade_rate(samples, grade, level),
                }
                if scope == "closings":
                    closing = self.report.closing_selections[key]
                    group.update(kind=closing["kind"], options=closing["options"])
                groups.append(group)
                if with_evidence:
                    for item in samples:
                        receipt = {
                            k: item.get(k)
                            for k in ("dialogue_id", "run_key", "rule", "read", "status", "turn")
                        }
                        evidence[key].append({**receipt, "revision": revision})
        panel = {
            "rule": rule,
            "read": read,
            "grade": grade,
            "assignment": assignment,
            "rules": selected,
            "min_starts": minimum,
            "groups_below_minimum": len(excluded_groups),
            "starts_below_minimum": len(excluded_starts),
            "groups": [{k: v for k, v in g.items() if k != "stat"} | g["stat"] for g in groups],
        }
        return groups, panel, evidence

    def query(
        self,
        *,
        view: str,
        scope: str,
        turn: str,
        metric: str,
        level: float,
        sort: str,
        rule: str | None,
        read: str | None,
        grade: str | None,
        assignment: str | None,
        min_starts: int | None,
        offset: int,
        limit: int,
        dialogue_ids: bool,
    ) -> Record:
        if view == "events":
            if scope == "closings" or any(
                v is not None for v in (rule, read, grade, assignment, min_starts)
            ):
                raise ConfigError(
                    "closing groups and verification filters require --view verifications"
                )
            groups, panel, evidence = self._events(
                self.assigned if scope == "branches" else self.paths,
                turn,
                metric,
                level,
                dialogue_ids,
            )
        else:
            if turn != "final" or metric != "recommended":
                raise ConfigError("use --read and --status to select the verification outcome")
            minimum = min_starts if min_starts is not None else (3 if scope == "closings" else 1)
            groups, panel, evidence = self._verification_panel(
                scope,
                rule,
                read or "final_answer",
                grade or "match",
                level,
                assignment,
                minimum,
                dialogue_ids,
            )
        screened, pairs = ranked_pairs(groups, sort)
        result = page(pairs, offset, limit)
        if dialogue_ids:
            for item in result["items"]:
                for side in ("a", "b"):
                    ids = [
                        r["dialogue_id"]
                        for r in evidence[item["select_" + side]]
                        if r.get("rule") == item.get("rule")
                    ]
                    item[side] = {**item[side], "dialogue_ids": ids}
            result["evidence"] = dict(evidence)
        formation = "after_closing_selection" if scope == "closings" else PATTERN_FORMATION[scope]
        return {
            "study": self.report.data["study"],
            "stage": self.report.data["stage"],
            "company": self.report.data["company"],
            "provider": self.report.design["provider"],
            "box": self.report.design["harness"],
            "status": "exploratory",
            "source": self.report.source,
            "view": view,
            "scope": scope,
            "sort": sort,
            "confidence": level,
            "interval_scope": "per_comparison",
            "study_starts": self.report.data["admitted"],
            "group_formation": formation,
            "interpretation": FORMATION_NOTES[formation],
            "group_starts": {
                k: len(self.report.select(k)) for k in dict.fromkeys(g["id"] for g in groups)
            },
            "comparisons_screened": screened,
            **panel,
            **result,
        }
