"""Portable assigned-scenario and realized-path views of independent buyer dialogues."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import Engine

from brao.answer.markdown import render_reply
from brao.calibration.buyer_web import read_web_evidence, web_signal_labels
from brao.calibration.dialogue_observations import read_journal, stage_cost
from brao.calibration.extraction_audit import attach_retry_issues
from brao.calibration.funnel_intervals import stratified_rate
from brao.calibration.module_comparison import positions
from brao.calibration.order_funnel_query import page
from brao.calibration.primary import selected as selected_primary
from brao.calibration.rank_metrics import answer_hit, hit_metrics
from brao.calibration.reply_filters import ReplyFilter
from brao.calibration.report_folder import publish_entry
from brao.calibration.verification_metrics import GradeIndex, counts, outcome
from brao.category.scenario_policy import CLOSING, STOP, assigned_paths, survey_journey
from brao.config.calibration import DEFAULT_HITS_AT
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.storage.blobs import BlobStore
from brao.vendors.match import VendorMatcher

if TYPE_CHECKING:
    from brao.calibration.routed_scenarios import ScenarioCatalog

Record = dict[str, Any]
SCHEMA = "buyer-scenario-funnel-v2"
UNKNOWN = {"unknown", "unknown_closing", "selector_failure", "provider_failure", "pending"}
UNRESOLVED = "@unknown"
NOT_REACHED = "@not_reached"
PATTERN_FORMATION = {"branches": "before_first_answer", "pairs": "after_complete_path"}
FORMATION_NOTES = {
    "before_first_answer": (
        "Membership is fixed before the first answer. Each group includes all its assigned "
        "starts, including early stops and unresolved outcomes."
    ),
    "after_complete_path": (
        "Membership is determined by the complete observed path and its ending. Earlier replies "
        "can determine later questions, so an early gap can reflect which buyers continued."
    ),
    "observed_prefix": (
        "Membership depends on whether the selected prefix has been observed. Earlier replies can "
        "influence which starts reach this prefix."
    ),
    "after_closing_selection": (
        "Earlier replies determined which providers the buyer named in the closing question. "
        "Each group combines all display orders of the same closing options."
    ),
}


def comparison_step(part: str) -> str:
    return "@comparison:" + part


def branch_steps(row: Record) -> list[str]:
    ending = row["ending"]
    if row["turns"] and row["turns"][-1]["topic"] == CLOSING:
        last = comparison_step(ending["part"]) if ending["kind"] == "named" else CLOSING
    else:
        last = UNRESOLVED if row["end_reason"] in UNKNOWN else STOP
    return [*row["actual_path"], last]


def navigation_steps(row: Record) -> list[str]:
    steps = branch_steps(row)
    if row["end_reason"] == "closing_answer":
        # Pinning the closing question and pinning the end after its reply are two actions.
        steps.append(STOP)
    return steps


def difference(
    a: Record, b: Record, shared_unknown: int = 0, same_by_design: bool = False
) -> Record | None:
    if a["observed"] is None or b["observed"] is None:
        return None
    if same_by_design:
        return {"observed": [0.0, 0.0], "interval": [0.0, 0.0]}
    n, m = a["starts"], b["starts"]
    # A shared unknown has one binary value. Its two weights cancel up to min(1/n, 1/m).
    shared = shared_unknown * min(n, m)
    low = a["hits"] * m - (b["hits"] + b["unknown"]) * n + shared
    high = (a["hits"] + a["unknown"]) * m - b["hits"] * n - shared
    return {
        "observed": [100 * low / (n * m), 100 * high / (n * m)],
        # Both marginal intervals hold simultaneously, including when selections overlap.
        "interval": [
            a["interval"][0] - b["interval"][1],
            a["interval"][1] - b["interval"][0],
        ]
        if a["interval"] is not None and b["interval"] is not None
        else None,
    }


def continuation(row: Record, step: str) -> tuple[str, list[str]]:
    """Return what followed this reply and the exact observed prefix it belongs to."""
    reason = row["end_reason"]
    if step == "final":
        return (UNRESOLVED if reason in UNKNOWN else branch_steps(row)[-1]), []
    steps = navigation_steps(row)
    if step == "opening":
        prefix = steps[:1]
        return prefix[0], prefix
    i = int(step)
    if i < len(row["turns"]):
        prefix = steps[: i + 1]
        return prefix[-1], prefix
    if i == len(row["turns"]):
        action = UNRESOLVED if reason in UNKNOWN else STOP
        return action, steps if steps[-1] == action else []
    return (UNRESOLVED if reason in UNKNOWN else NOT_REACHED), []


def publish_scenarios(
    engine: Engine, blobs: BlobStore, study: Study, c: ScenarioCatalog, complete: int, status: str
) -> Record | None:
    with engine.connect() as conn:
        conn.exec_driver_sql("BEGIN")
        receipts, admitted_blocks, allocations = read_journal(
            conn, study.cal.experiment.name, c.stage
        )
        rows = []
        for block in sorted(admitted_blocks):
            for offset, index in enumerate(allocations[block]["orders"]):
                start = block * len(c.orders) + offset
                rows.append(
                    dict(
                        receipts.get(
                            start,
                            {
                                "scenario": c.design["scenario_ids"][index],
                                "actual_path": [],
                                "turns": [],
                                "routing": [],
                                "end_reason": "pending",
                                "outcome_turn": None,
                                "ending": None,
                            },
                        ),
                        id=start,
                    )
                )
        keys = {
            a["run_key"]: a["answer_blob"] for row in rows for a in row["turns"] if a["answer_blob"]
        }
        evidence = read_web_evidence(
            conn, blobs, VendorMatcher(study.pack.vendors), c.design["company"], keys
        )
        audit: Record = {}
        attach_retry_issues(audit, conn, blobs, study.cal.experiment.name, keys)
    company = next(v.name for v in study.pack.vendors.vendors if v.id == c.design["company"])
    data: Record = {
        **audit,
        "schema": SCHEMA,
        "hits_at": study.cal.report.hits_at,
        "study": study.cal.experiment.name,
        "stage": c.stage,
        "company": company,
        "model": next(p.model for p in study.cal.providers if p.name == c.provider),
        "reasoning": next(p.reasoning for p in study.cal.providers if p.name == c.provider),
        "design": {**c.design, "labels": c.labels, "scenario_labels": c.scenario_labels},
        "status": status,
        "admitted": len(rows),
        "complete": complete,
        "rows": rows,
        "web": evidence,
        "texts": {v: blobs.available_text(v) for v in set(keys.values())},
        "spent_usd": stage_cost(engine, study.cal.experiment.name, c.stage),
    }
    out = study.calibration.resolve(study.cal.report.out)
    if c.verification_specs:
        from brao.calibration.answer_verification import attach_saved

        attach_saved(data, study, engine, blobs, c.verification_specs)
    write_scenario_report(out / c.stage, data)
    if c.stage.startswith("routes-"):
        publish_entry(out / c.stage, "scenarios", c.mode)
    return data.get("primary")


class ScenarioFunnel:
    def __init__(self, data: Record):
        self.data = data
        self.design = data["design"]
        self.rows: list[Record] = data["rows"]
        self.web = web_signal_labels(self.design["provider"], self.design["harness"])
        self.cutoffs = list(data.get("hits_at", DEFAULT_HITS_AT))
        self.hit_metrics = hit_metrics(self.cutoffs)
        self.grades = GradeIndex(data.get("verification", {}))
        self.metrics = [
            "recommended",
            "mentioned",
            *self.hit_metrics,
            *self.grades.labels,
            *self.web,
        ]
        self.levels = sorted({90, 95, self.design["confidence"]})
        ids = self.design["scenario_ids"]
        self.journeys = {
            key: journey for key in ids if (journey := survey_journey(self.design, key))
        }
        single_survey = len(ids) == 1 and bool(self.journeys)
        self.default_scope = "pairs" if single_survey else "branches"
        self.source = (
            "survey" if len(self.journeys) == len(ids) else "mixed" if self.journeys else "manual"
        )
        routes = {key: list(assigned_paths(self.design, key)) for key in ids}
        self.topic_depth = {
            key: max(len(topics) for topics, _, _ in paths) for key, paths in routes.items()
        }
        depth = max(
            len(topics) + (end != "stop") for paths in routes.values() for topics, end, _ in paths
        )
        self.steps = [str(n + 1) for n in range(depth)] + ["final"]
        self.ending_steps = {"decision": CLOSING, "stop": STOP}
        self.module_selections: dict[str, str] = {}
        self.labels = {
            **{topic: topic.replace("_", " ") for topic in self.design["questions"]},
            **self.design["labels"],
            CLOSING: "Open recommendation",
            STOP: "No next question",
            NOT_REACHED: "Ended before this turn",
            UNRESOLVED: "Continuation unknown",
        }
        for part, closing in self.design["closing_parts"].items():
            if rule := closing["rule"]:
                self.module_selections[part] = "mentioned"
                if fallback := closing.get("fallback_module"):
                    self.module_selections[fallback] = "decision"
                status = rule["conditions"]["alternatives"]["status"]
                label = f"{data['company']} and {status} competitors"
            elif rival := closing["competitor"]:
                self.module_selections[part] = "fixed"
                label = f"{data['company']} vs {rival}"
            else:
                self.module_selections[part] = "decision"
                self.ending_steps[part] = CLOSING
                continue
            token = comparison_step(part)
            self.ending_steps[part] = token
            self.labels[token] = label
        self.module_selections.update(self.design.get("module_selections", {}))
        self.assigned_closings = {}
        for scenario, end in self.design["scenario_endings"].items():
            if end != "stop":
                self.assigned_closings[scenario] = end
            elif priority := self.design["priorities"].get(scenario):
                group = self.design.get("module_groups", {}).get(priority[-1], [])
                if group and self.module_selections.get(group[-1]) == "decision":
                    self.assigned_closings[scenario] = group[-1]
        self.groups: dict[str, list[Record]] = {"*": self.rows}
        for name in self.design["scenario_ids"]:
            self.groups["scenario:" + name] = [r for r in self.rows if r["scenario"] == name]
        for r in self.rows:
            if r["end_reason"] not in UNKNOWN:
                name = ",".join(branch_steps(r))
                self.groups.setdefault("path:" + name, []).append(r)
        self.root_keys = tuple(self.groups)
        self.children: dict[str, dict[str, str]] = defaultdict(dict)
        self.stop_turns: dict[str, int] = {}
        for root in self.root_keys:
            if root.startswith("path:"):
                # This selection already fixes every question and its ending.
                continue
            for row in self.groups[root]:
                parent = root
                for step in navigation_steps(row):
                    node = ("node:" + root if parent == root else parent) + "/" + step
                    self.children[parent][step] = node
                    self.groups.setdefault(node, []).append(row)
                    if step == STOP:
                        self.stop_turns[node] = len(row["turns"])
                    parent = node
        self.survey_counts: Counter[str] = Counter()
        self.intended_paths: dict[str, Record] = {}
        prefixes = 0
        for key in ids:
            journey = self.journeys.get(key)
            if journey is None:
                prefixes += 1 + 2 ** max(0, self.topic_depth[key] - 1)
                continue
            counts: Counter[str] = Counter()
            for topics, end, count in routes[key]:
                name = ",".join([*topics, self.ending_steps[end]])
                counts["path:" + name] += count
            self.intended_paths[key] = {
                "complete": counts.total(),
                "incomplete": journey.snapshot.incomplete_responses,
                "stop_offered": journey.snapshot.permits_stop,
                "paths": dict(counts.most_common()),
            }
            if single_survey:
                self.survey_counts = counts
            # Every survey prefix is empirical. Adaptive manual steps on either side
            # may be skipped, so bound their possible subsets before seeing outcomes.
            prefixes += (1 + sum(len(p.topics) for p in journey.snapshot.paths)) * 2 ** (
                len(journey.before) + len(journey.after)
            )
        endings = len({CLOSING, STOP, *self.ending_steps.values()})
        # Each prefix can occur in pooled and assigned selections, with a known ending
        # or an unresolved continuation. Each known completed path adds one selection.
        # Pinning the stop after a closing reuses the completed path's exact strata.
        groups_bound = 2 * prefixes * (endings + 2) + prefixes * endings
        self.series = (
            2
            * groups_bound
            * len(self.steps)
            * len(self.metrics)
            * len(self.design["scenario_ids"])
        )

    def closing_route(self, row: Record) -> tuple[str | None, str | None, str]:
        """Return the assigned (or survey-selected) module, the question sent and its status."""
        ending = row["ending"] or {}
        assigned = self.assigned_closings.get(row["scenario"])
        if row["scenario"] in self.journeys:
            assigned = ending.get("part")
            if assigned is None and row["routing"]:
                choice = row["routing"][-1].get("choice") or ""
                if choice.startswith("@") and choice[1:] in self.module_selections:
                    assigned = choice[1:]
        # A failed provider reply can still have a recorded buyer question.
        turn = row.get("failed_turn") or (row["turns"][-1] if row["turns"] else {})
        modules = turn.get("modules", [])
        if modules and (turn["topic"] == CLOSING or modules[-1] in self.module_selections):
            return assigned, modules[-1], "asked"
        if row["end_reason"] in UNKNOWN or turn.get("topic") == CLOSING:
            return assigned, None, "unknown"
        if assigned and ending.get("kind") != "stop":
            return assigned, None, "skipped"
        return assigned, None, "stop"

    def closing_kind(self, row: Record) -> str:
        _, asked, status = self.closing_route(row)
        if asked is None:
            return status
        selection = self.module_selections.get(asked)
        if selection == "decision":
            return "open"
        if selection in ("fixed", "mentioned"):
            return "named"
        return str((row["ending"] or {}).get("kind", "unknown"))

    def closing_report(
        self,
        path: str,
        kind: str | None,
        dialogue: int | None,
        details: bool,
        offset: int,
        limit: int,
    ) -> Record:
        statuses = ("@stop", "@skipped", "@unknown")
        if kind is not None and kind not in self.module_selections and kind not in statuses:
            raise ConfigError(
                "choose a closing module or status from "
                + ", ".join(sorted((*self.module_selections, *statuses)))
            )
        starts = self.select(path)
        denominators: Counter[str | None] = Counter()
        counts: Counter[tuple[str | None, str | None, str]] = Counter()
        receipts = []
        for row in starts:
            assigned, asked, status = self.closing_route(row)
            denominators[assigned] += 1
            if (kind is not None and kind != (asked or "@" + status)) or (
                dialogue is not None and dialogue != row["id"]
            ):
                continue
            counts[assigned, asked, status] += 1
            if details:
                receipts.append(
                    {
                        "dialogue_id": row["id"],
                        "assigned_module": assigned,
                        "asked_module": asked,
                        "status": status,
                        "end_reason": row["end_reason"],
                        "ending": row["ending"],
                        "source_turn": row["outcome_turn"],
                        "question_run_key": (
                            (row.get("failed_turn") or row["turns"][-1])["run_key"]
                            if asked
                            else None
                        ),
                        "observed_ending": continuation(row, "final")[0],
                    }
                )
        summary = [
            {
                "assigned_module": assigned,
                "assigned_selection": self.module_selections.get(assigned) if assigned else None,
                "asked_module": asked,
                "asked_selection": self.module_selections.get(asked) if asked else None,
                "status": status,
                "starts": n,
                "assigned_starts": denominators[assigned],
                "share_pct": 100 * n / denominators[assigned],
            }
            for (assigned, asked, status), n in sorted(
                counts.items(),
                key=lambda item: (item[0][0] or "", -item[1], item[0][1] or "", item[0][2]),
            )
        ]
        bases = {
            "survey_draw" if r["scenario"] in self.journeys else "assigned_scenario" for r in starts
        }
        result = {
            "assignment_basis": "mixed"
            if len(bases) > 1
            else next(iter(bases), "assigned_scenario"),
            "selection_starts": len(starts),
            "summary": summary,
            "total": counts.total(),
        }
        if details:
            result.update(
                closing_parts=self.design["closing_parts"], **page(receipts, offset, limit)
            )
        return result

    @cached_property
    def closing_selections(self) -> dict[str, Record]:
        selections: dict[str, Record] = {}
        for row in self.rows:
            ending = row.get("ending") or {}
            options = sorted(set(ending.get("options") or []))
            kind = self.closing_kind(row)
            identity = [row["scenario"], kind, options]
            key = "closing:" + json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
            if key not in selections:
                label = " / ".join(options) or {
                    "open": "Open recommendation",
                    "decision": "Open recommendation",
                    "stop": "No next question",
                    "unknown": "Closing unknown",
                }.get(kind, kind.replace("_", " "))
                selections[key] = {
                    "id": key,
                    "label": label,
                    "assignment": "scenario:" + row["scenario"],
                    "kind": kind,
                    "options": options,
                    "rows": [],
                }
            selections[key]["rows"].append(row)
        return selections

    def select(self, key: str) -> list[Record]:
        if key.startswith("closing:") and key in self.closing_selections:
            return list(self.closing_selections[key]["rows"])
        if key.startswith("other:"):
            primary = key.removeprefix("other:")
            excluded = {r["id"] for r in self.select(primary)}
            return [
                r
                for r in self.rows
                if r["id"] not in excluded
                and (not primary.startswith("path:") or r["end_reason"] not in UNKNOWN)
            ]
        if key not in self.groups:
            raise ConfigError(f"unknown selection {key!r}; use report paths")
        return self.groups[key]

    def path_label(self, key: str) -> str:
        if key == "*":
            return "All dialogues"
        if key.startswith("closing:"):
            return str(self.closing_selections[key]["label"])
        if key.startswith("scenario:"):
            scenario = key.removeprefix("scenario:")
            labels: dict[str, str] = self.design.get("scenario_labels", {})
            return labels.get(scenario, scenario.replace("_", " "))
        return " → ".join(self.labels[t] for t in key.removeprefix("path:").split(","))

    def population(self, key: str) -> str:
        """Structural selection identity, independent of which dialogue IDs happened to arrive."""
        if key.startswith("closing:"):
            return key
        assigned: list[str] = self.design["scenario_ids"]
        if key.startswith("other:"):
            primary = key.removeprefix("other:")
            if primary.startswith("scenario:") and len(assigned) == 2:
                return next("scenario:" + s for s in assigned if "scenario:" + s != primary)
            universe = "finished" if primary.startswith("path:") else "all"
            return f"other:{universe}:" + self.population(primary)
        root, _, prefix = key.removeprefix("node:").partition("/")
        if len(assigned) == 1 and root == "scenario:" + assigned[0]:
            root = "*"
        if not prefix:
            return root
        steps = prefix.split("/")
        if root == "*" and steps[-1] == STOP:
            # A terminal pin selects this exact completed path. A closing reply has an extra
            # navigation step for the stop immediately after it.
            if len(steps) > 1 and (steps[-2] == CLOSING or steps[-2].startswith("@comparison:")):
                steps.pop()
            return "path:" + ",".join(steps)
        return f"node:{root}/{prefix}"

    @staticmethod
    def formation(key: str) -> str:
        key = key.removeprefix("other:")
        if key.startswith("closing:"):
            return "after_closing_selection"
        if key.startswith("node:"):
            return "observed_prefix"
        return PATTERN_FORMATION["pairs" if key.startswith("path:") else "branches"]

    def paths(self) -> list[Record]:
        total = sum(self.survey_counts.values())
        return [
            {
                "id": k,
                "label": self.path_label(k),
                "starts": len(rows),
                "survey_count": self.survey_counts[k] if total and k.startswith("path:") else None,
                "survey_total": total or None,
            }
            for k, rows in sorted(
                ((key, self.groups[key]) for key in self.root_keys),
                key=lambda item: (-len(item[1]), item[0]),
            )
        ]

    def top_paths(self, count: int) -> Record:
        observed = [p for p in self.paths() if p["id"].startswith("path:")]
        picked = observed[:count]
        survey_total = self.survey_counts.total() or None
        return {
            "observed_paths": len(observed),
            "study_starts": self.data["admitted"],
            "survey_total": survey_total,
            "items": picked,
            "other_or_unresolved": {
                "starts": self.data["admitted"] - sum(p["starts"] for p in picked),
                "survey_count": survey_total - sum(p["survey_count"] for p in picked)
                if survey_total is not None
                else None,
            },
        }

    def branches(self, key: str) -> list[Record]:
        total = len(self.select(key))
        children = self.children.get(key, {})
        return [
            {
                "id": node,
                "step": step,
                "label": self.labels[step],
                "starts": len(self.groups[node]),
                "parent_starts": total,
            }
            for step, node in sorted(
                children.items(), key=lambda item: (-len(self.groups[item[1]]), item[0])
            )
        ]

    def overview(self) -> Record:
        return {
            **({"primary": self.data["primary"]} if "primary" in self.data else {}),
            "kind": "scenario_funnel",
            "study_type": "scenarios",
            "collection": "scenarios",
            "mention_method": self.design.get("mention_method"),
            "buyer_mode": self.design.get("buyer_mode"),
            "study": self.data["study"],
            "company": self.data["company"],
            "model": self.data["model"],
            "synthetic": bool(self.data.get("synthetic")),
            "spent_usd": self.data["spent_usd"],
            "brief": self.design["brief"],
            "buyer_brief": self.design["buyer_brief"],
            "assigned_priorities": self.design["priorities"],
            "hits_at": self.cutoffs,
            "assigned_endings": {
                scenario: self.assigned_closings.get(scenario, "stop")
                for scenario in self.design["scenario_endings"]
            },
            "module_selections": self.module_selections,
            "ending_steps": self.ending_steps,
            "step_labels": self.labels,
            "closing_parts": self.design["closing_parts"],
            "questions": self.design["questions"],
            "module_groups": self.design.get("module_groups", {}),
            "verification_rules": self.data.get("verification", {}).get("rules", {}),
            "labels": self.design["labels"],
            "closing_rule": self.design.get("mentioned_comparisons", {}).get(self.design["brief"]),
            "survey_paths": self.design["survey"],
            "surveys_by_scenario": self.intended_paths,
            "survey_total": self.survey_counts.total() or None,
            "provider": self.design["provider"],
            "box": self.design["harness"],
            "source": self.source,
            "autodiscovery": {
                "default_scope": self.default_scope,
                "scopes": PATTERN_FORMATION,
                "verification_scopes": {**PATTERN_FORMATION, "closings": "after_closing_selection"},
                "formation_notes": FORMATION_NOTES,
                "views": ["events", "verifications"]
                if any(
                    r["owner"] != "@study" or "final_answer" in r.get("read", [])
                    for r in self.data.get("verification", {}).get("rules", {}).values()
                )
                else ["events"],
                "turns": self.steps,
            },
            "admitted": self.data["admitted"],
            "recorded": sum(r["end_reason"] != "pending" for r in self.rows),
            "complete_balanced_starts": self.data["complete"],
            "pending": sum(r["end_reason"] == "pending" for r in self.rows),
            "unknown_final": sum(self.value(r, "final", "recommended") is None for r in self.rows),
            "paths": self.paths(),
            "metrics": self.metrics,
            "web_metrics": self.web,
            "verification_metrics": self.grades.labels,
            "confidence_levels": self.levels,
            "survey_incomplete": next(iter(self.intended_paths.values()))["incomplete"]
            if len(self.intended_paths) == 1
            else None
            if self.intended_paths
            else 0,
            "end_reasons": dict(Counter(r["end_reason"] for r in self.rows)),
        }

    def answer_at(self, r: Record, step: str) -> Record | None:
        if step not in self.steps:
            raise ConfigError(
                "select final or an answer number from 1 to " + str(len(self.steps) - 1)
            )
        if step == "final":
            return r["turns"][-1] if r["turns"] and r["end_reason"] not in UNKNOWN else None
        n = int(step)
        return r["turns"][n - 1] if n <= len(r["turns"]) else None

    def value(self, r: Record, step: str, metric: str) -> bool | None:
        if metric not in self.metrics:
            raise ConfigError(
                f"unavailable metric {metric}; choose from " + ", ".join(self.metrics)
            )
        if metric in self.grades.labels:
            return outcome(self.grades.at(r["id"], step, r.get("outcome_turn")).get(metric))
        a = self.answer_at(r, step)
        if a is None:
            return None if r["end_reason"] in UNKNOWN else False
        if metric in self.hit_metrics:
            return answer_hit(a, self.hit_metrics[metric])
        if metric in self.web:
            value = self.data["web"].get(a["run_key"], {}).get("signals", {}).get(metric)
        else:
            value = a[metric]
        return value if isinstance(value, bool) else None

    def level(self, requested: float | None) -> float:
        level = self.design["confidence"] if requested is None else requested
        if level not in self.levels:
            raise ConfigError(f"select a saved confidence level from {self.levels}")
        return float(level)

    def summary(
        self, key: str, step: str, metric: str, level: float, *, per_comparison: bool = False
    ) -> Record:
        self.level(level)
        if step not in self.steps or metric not in self.metrics:
            raise ConfigError(f"choose a turn from {self.steps} and a metric from {self.metrics}")
        rows = self.select(key)
        strata: dict[str, list[bool | None]] = defaultdict(list)
        grades = []
        for r in rows:
            if metric in self.grades.labels:
                grade = self.grades.at(r["id"], step, r.get("outcome_turn")).get(metric)
                if grade is None:
                    continue
                grades.append(grade)
            strata[r["scenario"]].append(self.value(r, step, metric))
        reached = sum(self.answer_at(r, step) is not None for r in rows)
        stats = stratified_rate(strata, level, None if per_comparison else self.series)
        if metric in self.grades.labels:
            stats.update(verification=counts(grades), not_assigned=len(rows) - len(grades))
        if (
            metric not in self.hit_metrics
            and not per_comparison
            and not reached
            and not stats["unknown"]
        ):
            stats.update(observed=None, interval=None)
        return {**stats, "reached": reached}

    def turn_visibility(self, key: str, step: str) -> Record:
        """A separate numbered row is useful for a product reply or a still possible one."""
        if step == "final":
            return {"visible": True, "closing_replies": 0}
        number = int(step)
        closing_replies = 0
        visible = False
        for row in self.select(key):
            answer = self.answer_at(row, step)
            if answer is not None:
                if answer["topic"] == CLOSING and self.answer_at(row, "final") is answer:
                    closing_replies += 1
                else:
                    visible = True
            elif row["end_reason"] in UNKNOWN and not row.get("ending"):
                closing_failed = (row.get("failed_turn") or {}).get("topic") == CLOSING
                if not closing_failed and number <= self.topic_depth[row["scenario"]]:
                    visible = True
        return {"visible": visible, "closing_replies": closing_replies}

    def continuations(self, key: str, step: str) -> dict[str, Record]:
        root = key.removeprefix("node:").split("/", 1)[0]
        openings = self.children.get(root, {})
        only_opening = next(iter(openings.values())) if len(openings) == 1 else None
        available = set(self.children.get(key, {}).values())
        if key == root and only_opening:
            # The opening is already given in a single-opening scenario.
            available.update(self.children.get(only_opening, {}).values())
        counts: Counter[str] = Counter()
        pins: dict[str, Record] = {}
        for row in self.select(key):
            choice, prefix = continuation(row, step)
            counts[choice] += 1
            if not prefix:
                continue
            node = "/".join(["node:" + root, *prefix])
            if node in available:
                pins[choice] = {"id": node, "starts": len(self.groups[node])}
            elif node == key or key.startswith(node + "/"):
                parent = node.rsplit("/", 1)[0]
                unpin_to = root if parent in ("node:" + root, only_opening) else parent
                pins[choice] = {"id": node, "starts": len(self.groups[key]), "unpin_to": unpin_to}
        return {
            choice: {
                "label": self.labels[choice],
                "starts": n,
                "branches": [pin] if (pin := pins.get(choice)) and pin["starts"] == n else [],
            }
            for choice, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        }

    def final_details(self, key: str) -> Record:
        rows = self.select(key)
        kinds = Counter(self.closing_kind(r) for r in rows)
        return {
            "starts": len(rows),
            "closing_kinds": dict(kinds),
            "end_reasons": dict(Counter(r["end_reason"] for r in rows)),
        }

    def question_ids(self, answer: Record) -> set[str]:
        topic = answer["topic"]
        modules = answer.get("modules") or self.design.get("module_groups", {}).get(topic, [])
        return {topic, *modules}

    def saved_questions(self) -> set[str]:
        return {
            *self.design["questions"],
            *self.module_selections,
            *(m for g in self.design.get("module_groups", {}).values() for m in g),
            *(m for r in self.rows for t in r["turns"] for m in self.question_ids(t)),
        }

    def matches_filter(self, row: Record, clause: ReplyFilter) -> bool:
        steps = [clause.turn] if clause.turn else self.steps[:-1]
        for step in steps:
            answer = self.answer_at(row, step)
            if answer is None:
                # A failed request records the question but has no negative event evidence.
                if step in ("final", str(len(row["turns"]) + 1)):
                    answer = row.get("failed_turn")
                if answer is None and not (clause.question is None and clause.only_unknown):
                    continue
            if not clause.applies(step, self.question_ids(answer) if answer else set()):
                continue
            if all(
                self.value(row, step, name) is expected for name, expected in clause.events.items()
            ):
                return True
        return False

    def compare_module(
        self, module: str, a: str, b: str | None, metric: str, level: float, ids: bool
    ) -> Record:
        """Use the actual question, including merged modules and the fallback actually asked."""
        if metric not in self.metrics:
            raise ConfigError(
                f"unavailable metric {metric}. Choose from " + ", ".join(self.metrics)
            )

        def groups(key: str) -> dict[int, Record]:
            selected = self.select(key)
            matches: dict[int, list[Record]] = defaultdict(list)
            prompts: dict[int, dict[str, None]] = defaultdict(dict)
            for row in selected:
                answers = list(row["turns"])
                if failed := row.get("failed_turn"):
                    answers.append(failed)
                for number, answer in enumerate(answers, 1):
                    if module in self.question_ids(answer):
                        matches[number].append(row)
                        prompts[number][answer["prompt"]] = None
            result: dict[int, Record] = {}
            for number, rows in matches.items():
                strata: dict[str, list[bool | None]] = defaultdict(list)
                for row in rows:
                    strata[row["scenario"]].append(self.value(row, str(number), metric))
                stats = stratified_rate(strata, level, self.series)
                # A routed subset is an observed cohort. Do not present an assigned-arm CI.
                if len(rows) != len(selected) or self.formation(key) == "after_closing_selection":
                    stats["interval"] = None
                result[number] = {
                    **stats,
                    "turn": number,
                    "buyer_questions": list(prompts[number]),
                    "selected_starts": len(selected),
                    "reached": sum(len(r["turns"]) >= number for r in rows),
                    "dialogue_ids": [r["id"] for r in rows],
                }
            return result

        left = groups(a)
        right = groups(b) if b else None
        turns = []
        for x, y in positions(module, left, right):
            one = left[x]
            row: Record = {"a": one, "difference_pp": None}
            if y is not None:
                two = (right or left)[y]
                row["b"] = two
                overlap = set(one["dialogue_ids"]).intersection(two["dialogue_ids"])
                if x == y and len(overlap) == one["starts"] == two["starts"]:
                    row["shared"] = True
                else:
                    missing = (
                        sum(
                            r["id"] in overlap and self.value(r, str(x), metric) is None
                            for r in self.select(a)
                        )
                        if x == y and overlap
                        else 0
                    )
                    row["difference_pp"] = difference(one, two, missing)
            turns.append(row)
        if not ids:
            for col in [*left.values(), *(right or {}).values()]:
                del col["dialogue_ids"]
        return {
            "study": self.data["study"],
            "module": module,
            "metric": metric,
            "confidence": level,
            "select_a": a,
            "select_b": b,
            "unit": "asked_module",
            "turns": turns,
        }

    def compare(self, a: str, b: str | None, step: str, metric: str, level: float) -> Record:
        shared = []
        same_by_design = False
        # Names returned by the assistant can form an open-ended set of closing groups.
        pairwise = any(self.formation(key) == "after_closing_selection" for key in (a, b) if key)
        if b is not None:
            a_ids = {row["id"] for row in self.select(a)}
            shared = [row for row in self.select(b) if row["id"] in a_ids]
            same_by_design = self.population(a) == self.population(b)
        turns = []
        for t in self.steps if step == "all" else [step]:
            if t not in self.steps:
                raise ConfigError(f"select a turn from {self.steps}")
            display_a = self.turn_visibility(a, t)
            display_b = self.turn_visibility(b, t) if b else None
            if step == "all" and not (display_a["visible"] or (display_b and display_b["visible"])):
                continue
            show_a = step != "all" or display_a["visible"]
            show_b = step != "all" or (display_b and display_b["visible"])
            x = self.summary(a, t, metric, level, per_comparison=pairwise) if show_a else None
            y = self.summary(b, t, metric, level, per_comparison=pairwise) if b and show_b else None
            diff = None
            if x and y:
                missing = sum(
                    self.value(row, t, metric) is None
                    for row in shared
                    if metric not in self.grades.labels
                    or metric in self.grades.at(row["id"], t, row.get("outcome_turn"))
                )
                diff = difference(x, y, missing, same_by_design)
            turns.append(
                {
                    "turn": t,
                    "a": x,
                    "b": y,
                    "display_a": display_a,
                    "display_b": display_b,
                    "difference_pp": diff,
                    **selected_primary(
                        self.data.get("primary"),
                        [a.removeprefix("scenario:")] if a.startswith("scenario:") else [],
                        [b.removeprefix("scenario:")] if b and b.startswith("scenario:") else [],
                        t,
                        metric,
                        level,
                    ),
                    "next_a": self.continuations(a, t) if show_a else {},
                    "next_b": self.continuations(b, t) if b and show_b else None,
                }
            )
        details: Record = {}
        if step in ("final", "all"):
            ra, rb = self.final_details(a), self.final_details(b) if b else None
            hits_at = {}
            for name in self.hit_metrics:
                sa = self.summary(a, "final", name, level, per_comparison=pairwise)
                sb = self.summary(b, "final", name, level, per_comparison=pairwise) if b else None
                missing = sum(self.value(row, "final", name) is None for row in shared)
                hits_at[name] = {
                    "a": sa,
                    "b": sb,
                    "difference_pp": difference(sa, sb, missing, same_by_design) if sb else None,
                }
            details = {"final_ranks_and_closings": {"a": ra, "b": rb, "hits_at": hits_at}}
        return {
            "select_a": a,
            "select_b": b,
            "group_formation": {
                key: {
                    "timing": self.formation(key),
                    "interpretation": FORMATION_NOTES[self.formation(key)],
                }
                for key in (a, b)
                if key is not None
            },
            "overlap": {"shared_starts": len(shared), "same_by_design": same_by_design}
            if b is not None
            else None,
            "stop_after_a": self.stop_turns.get(a),
            "stop_after_b": self.stop_turns.get(b) if b is not None else None,
            "confidence": level,
            "interval_scope": "per_comparison" if pairwise else "study_wide",
            "metric": metric,
            "turns": turns,
            **(
                {
                    "openings_a": self.continuations(a, "opening"),
                    "openings_b": self.continuations(b, "opening") if b else None,
                }
                if step in ("all", "1")
                else {}
            ),
            **details,
        }

    def evidence(self, key: str, step: str, metric: str) -> list[Record]:
        return [
            {
                "dialogue_id": row["id"],
                "run_key": answer["run_key"] if (answer := self.answer_at(row, step)) else None,
                "outcome": self.value(row, step, metric),
            }
            for row in self.select(key)
        ]

    def answer(self, key: str) -> Record:
        for r in self.rows:
            for a in r["turns"]:
                if a["run_key"] == key:
                    return {
                        **a,
                        "dialogue_id": r["id"],
                        "text": self.data["texts"].get(a["answer_blob"]),
                        "web": self.data["web"].get(key),
                        "scenario": r["scenario"],
                        "verification": [
                            item
                            for item in self.data.get("verification", {}).get("rows", [])
                            if item.get("run_key") == key and item["dialogue_id"] == r["id"]
                        ],
                        "actual_path": branch_steps(r),
                        "end_reason": r["end_reason"],
                        "ending": r["ending"],
                    }
        raise ConfigError("no saved answer with that run key")


def write_scenario_report(directory: Path, data: Record) -> None:
    from brao.calibration.comparison_view import publish_comparison
    from brao.calibration.scenario_discovery import ScenarioDiscovery
    from brao.calibration.verification_report import VerificationIndex

    report = ScenarioFunnel(data)
    if analysis := report.design.get("analysis"):
        from brao.calibration.primary import evaluate

        n = data["complete"] // len(report.design["scenario_ids"])
        data["primary"] = evaluate(
            analysis,
            n,
            lambda key, turn, metric: [
                report.value(row, turn, metric)
                for row in report.groups["scenario:" + key]
                if row["id"] < data["complete"]
            ],
        )
    representatives: dict[tuple[int, ...], str] = {}
    aliases = {
        key: representatives.setdefault(tuple(r["id"] for r in rows), key)
        for key, rows in report.groups.items()
    }
    keys = representatives.values()
    level_keys = {
        level: str(int(level)) if level == int(level) else str(level) for level in report.levels
    }
    tables = {
        key: {
            t: {
                m: {label: report.summary(key, t, m, level) for level, label in level_keys.items()}
                for m in report.metrics
            }
            for t in report.steps
        }
        for key in keys
    }
    verification = VerificationIndex(report)
    verification_tables = {
        key: {label: verification.summaries(key, level) for level, label in level_keys.items()}
        for key in keys
        if verification.rules
    }
    publish_comparison(
        directory,
        {
            **data,
            "rows": [{**r, "observed_path": branch_steps(r)} for r in report.rows],
            "summary": report.overview(),
            "web_labels": report.web,
            "grade_labels": report.grades.labels,
            "grade_values": {
                str(r["id"]): {
                    step: {
                        k: outcome(v)
                        for k, v in report.grades.at(r["id"], step, r.get("outcome_turn")).items()
                    }
                    for step in report.steps
                }
                for r in report.rows
            }
            if report.grades.labels
            else {},
            "steps": report.steps,
            "confidence_keys": list(level_keys.values()),
            "stop_turns": report.stop_turns,
            "group_aliases": aliases,
            "selection_design": {
                key: {"population": report.population(key), "formation": report.formation(key)}
                for key in report.groups
            },
            "members": {key: [r["id"] for r in report.groups[key]] for key in keys},
            "tables": tables,
            "verification_tables": verification_tables,
            "turn_visibility": {
                key: {t: report.turn_visibility(key, t) for t in report.steps} for key in keys
            },
            "discovery": ScenarioDiscovery(report, verification).snapshot(level_keys),
            "reply_continuations": {
                row["id"]: {t: continuation(row, t)[0] for t in ["opening", *report.steps]}
                for row in report.rows
            },
            "continuations": {
                key: {t: report.continuations(key, t) for t in ["opening", *report.steps]}
                for key in report.groups
            },
            "reply_html": {k: render_reply(v) for k, v in data["texts"].items() if v},
        },
        "scenarios",
    )
