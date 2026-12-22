"""Read buyer paths, observed continuations and simultaneous contrasts from an order snapshot."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterator
from itertools import combinations
from math import fsum
from typing import Any, Literal

from brao.answer.mentions import mention_history
from brao.calibration.funnel_final import CLOSINGS, closing, final_closings
from brao.calibration.module_comparison import positions
from brao.calibration.order_snapshot import build_rank_cells, metric_value
from brao.calibration.primary import selected as selected_primary
from brao.calibration.rank_metrics import grade_details, hit_metrics
from brao.calibration.reply_filters import ReplyFilter, question_ids, reply_filters
from brao.calibration.verification_metrics import counts as grade_counts
from brao.errors import ConfigError

Record = dict[str, Any]
VisibilityMetric = Literal["mentioned", "recommended"]
Metric = str
Closing = Literal["named", "open", "stop", "skipped", "unknown"]
Outcome = Literal["yes", "no", "unknown"]
Sort = Literal["absolute", "ascending", "descending", "negative"]
PatternScope = Literal["pairs", "branches"]
PathContrast = tuple[tuple[str, ...], list[tuple[str, ...]], list[int], list[int]]
METRICS = {"mentioned": "m", "recommended": "r"}


def metric_key(metric: Metric, web: dict[str, str], ranks: Collection[str] = ()) -> str:
    if metric in METRICS:
        return METRICS[metric]
    if metric in web or metric in ranks:
        return metric
    raise ConfigError(
        f"Metric '{metric}' is unavailable for this report group. "
        f"Choose from {', '.join([*METRICS, *ranks, *web])}."
    )


def page(items: list[Any], offset: int, limit: int) -> Record:
    end = offset + limit
    return {
        "total": len(items),
        "offset": offset,
        "next_offset": end if end < len(items) else None,
        "items": items[offset:end],
    }


def matches_outcome(value: bool | None, wanted: Outcome | None) -> bool:
    return wanted is None or value is {"yes": True, "no": False, "unknown": None}[wanted]


class OrderFunnel:
    def __init__(self, data: Record, *, native_checkpoint: bool = False) -> None:
        required = {
            "orders",
            "rows",
            "cells",
            "answers",
            "prompts",
            "requirements",
            "texts",
            "web",
            "finalCells",
            "webMetrics",
            "buyer_first_named_turn_by_order",
        }
        if not required <= data.keys():
            raise ConfigError("incomplete order funnel in the saved report")
        self.native_checkpoint = native_checkpoint
        self.data = data
        self.orders: list[list[str]] = data["orders"]
        self.rows: list[Record] = data["rows"]
        if not self.orders or not self.orders[0]:
            raise ConfigError("the order report has no reviewed paths")
        self.web: dict[str, str] = data["webMetrics"]
        self.checks: dict[str, str] = data.get("verificationMetrics", {})
        self.events = {**self.web, **self.checks}
        if "hits_at" not in data:
            build_rank_cells(data)
        self.hit_metrics = hit_metrics(data["hits_at"])
        self.final_cells: list[Record] = data["finalCells"]
        self.final = len(data["cells"][0])
        self.before = data["design"].get("shared_before", [])
        self.after = data["design"].get("shared_after", [])
        self.has_closing = self.final > len(self.before) + len(self.orders[0]) + len(self.after)
        self.planned_closings = self._planned_closings()
        self.modules: list[list[list[str]]] = data.get("modules") or [
            [q.split("+") for q in (*self.before, *order, *self.after)]
            + ([[]] if self.has_closing else [])
            for order in self.orders
        ]
        self.module_ids = {key for path in self.modules for group in path for key in group}
        self.all = list(range(len(self.orders)))

    def overview(self) -> Record:
        d = self.data
        design = d.get("design", {})
        counts = Counter(r["order"] for r in self.rows)
        routing = sum(len(r.get("routing", [])) for r in self.rows)
        supplementary_routing = sum(len(r["routing"]) for r in d.get("extra_routing", []))
        return {
            "kind": "order_funnel",
            "study_type": "scenarios",
            "collection": "enumerate",
            "buyer_mode": design.get("buyer_mode"),
            **({"primary": self.data["primary"]} if "primary" in self.data else {}),
            "study": d.get("study"),
            "source": d.get("report"),
            "model": d.get("model"),
            "provider": design.get("provider"),
            "box": design.get("harness"),
            "web_metrics": self.web,
            "verification_metrics": self.checks,
            "verification_rules": d.get("verification", {}).get("rules", {}),
            "hits_at": d["hits_at"],
            "company": design.get("company"),
            "brief": d.get("brief"),
            "questions": d["requirements"],
            "module_ids": sorted(self.module_ids),
            "fallback_modules": d.get("fallback_modules", []),
            "shared_before": self.before,
            "shared_after": self.after,
            "labels": d.get("labels", {}),
            "decision": d["prompts"][0][-1] if self.has_closing else None,
            "decision_label": d.get("decisionLabel"),
            "complete_starts": d["complete"],
            "excluded_partial_starts": d.get("partial", 0),
            "excluded_recovery_receipts": d.get("supplementary", 0),
            **({"follow_up": d["follow_up"]} if d.get("follow_up") else {}),
            "orders": [{"path": order, "starts": counts[i]} for i, order in enumerate(self.orders)],
            "final_turn": self.final,
            "confidence_levels": d["levels"],
            "default_confidence": d["defaultConfidence"],
            "saved_closing": self.saved_policy(),
            "routing": {
                "recorded": bool(routing or supplementary_routing),
                "decisions": routing + supplementary_routing,
                "complete_checkpoint_decisions": routing,
                "additional_decisions": supplementary_routing,
                "selector": "parent reply run key, candidate node ID, or --path and --dialogue",
            },
            "preview_rules": list(d.get("previewConditions", {})),
            "mention_method": design.get("mention_method"),
            "method": {
                "denominator": "all assigned independent starts through the complete checkpoint",
                "weighting": "equal weight per complete order in the selected scope",
                "missing": "unknowns allow either outcome; structurally pruned steps count zero",
                "final": "saved outcome, including an earlier substantive reply when applicable",
                "interval": "simultaneous beta-binomial mixture confidence sequences",
                "series": len(self.orders) * self.final * 2,
                "web_series": len(self.orders) * self.final * len(self.web),
                "final_details": {
                    "weighting": "shares per assigned start in each selected path",
                    "interval": "simultaneous across orders and closing routes",
                    "series": len(self.orders) * len(CLOSINGS),
                    "hits_at_series": len(self.orders) * self.final * len(self.hit_metrics),
                },
                "assumptions": "independent repeats and stable probabilities within each order",
                "reference": "https://doi.org/10.1214/20-AOS1991",
            },
        }

    def saved_policy(self) -> Record:
        if not self.has_closing:
            return {"method": "stop"}
        design = self.data["design"]
        policy = design.get("mentioned_comparisons", {}).get(design["brief"])
        if policy:
            return dict(policy)
        return {
            "method": "fixed_comparison" if design["ending"] else "open",
            "competitor": design["ending"],
        }

    def _planned_closings(self) -> tuple[str, ...]:
        """Keep possible questions even at zero. Show technical outcomes only when observed."""
        policy = self.saved_policy()
        if policy["method"] == "stop":
            return ()
        if policy["method"] == "open":
            return ("open",)
        if policy["method"] == "fixed_comparison" or policy.get("fallback") == "stop":
            return ("named",)
        return ("named", "open")

    def step(self, turn: str) -> int:
        if turn == "final":
            return self.final - 1
        if turn.isdecimal() and 1 <= int(turn) <= self.final:
            return int(turn) - 1
        raise ConfigError(f"turn must be 1 through {self.final}, or final")

    def level(self, confidence: float | None) -> float:
        level = self.data["defaultConfidence"] if confidence is None else confidence
        if level not in self.data["levels"]:
            raise ConfigError(f"choose a saved confidence level from {self.data['levels']}")
        return float(level)

    def ids(self, path: str, other: str | None = None) -> list[int]:
        if path == "*":
            return self.all
        if path == "@other":
            if not other or other in ("*", "@other"):
                raise ConfigError("@other requires a concrete opening in the opposite column")
            path = "@other:" + other.split(",")[0]
        if path.startswith(("@other:", "@siblings:")):
            operator, target = path.split(":", 1)
            prefix = target.split(",")
            if operator == "@other" and len(prefix) != 1:
                raise ConfigError("@other: takes a single opening ID")
            if not any(o[: len(prefix)] == prefix for o in self.orders):
                raise ConfigError(f"unknown reference path {target!r}; use brao report paths")
            ids = [
                i
                for i, o in enumerate(self.orders)
                if o[: len(prefix) - 1] == prefix[:-1] and o[: len(prefix)] != prefix
            ]
        else:
            prefix = path.split(",")
            ids = [i for i, o in enumerate(self.orders) if o[: len(prefix)] == prefix]
        if not ids:
            raise ConfigError(f"no reviewed orders match {path!r}; use brao report paths")
        return ids

    def selected_rows(self, ids: list[int]) -> list[Record]:
        members = set(ids)
        return [r for r in self.rows if r["order"] in members]

    def select(self, key: str) -> list[Record]:
        return self.selected_rows(self.ids(key))

    def population(self, key: str) -> tuple[int, ...]:
        return tuple(self.ids(key))

    @staticmethod
    def formation(key: str) -> str:
        # A prefix selects assigned orders, even if the buyer skipped that question.
        return "before_first_answer"

    def paths(self, prefix: str) -> Record:
        ids = self.ids(prefix)
        depth = (
            0
            if prefix == "*" or prefix.startswith(("@other:", "@siblings:"))
            else len(prefix.split(","))
        )
        children = dict.fromkeys(
            ",".join(self.orders[i][: depth + 1]) for i in ids if depth < len(self.orders[i])
        )
        return {
            "path": prefix,
            "orders": [self.orders[i] for i in ids],
            "assigned": len(self.selected_rows(ids)),
            "children": list(children),
        }

    def shared_path(self, a: list[int], b: list[int], t: int, path_a: str) -> str | None:
        if t < self.final - 1:
            depth = max(0, t + 1 - len(self.before))
            prefix = self.orders[a[0]][:depth]
            if all(self.orders[i][:depth] == prefix for i in (*a, *b)):
                path = ",".join(prefix) or "*"
                # Frozen scripts may word a requirement differently in another order.
                prompts = self.data["prompts"]
                if all(prompts[i][: t + 1] == prompts[a[0]][: t + 1] for i in self.ids(path)):
                    return path
        return path_a if a == b else None

    def bounds(
        self,
        a: list[int],
        b: list[int],
        t: int,
        key: str,
        level: float,
        *,
        other_t: int | None = None,
    ) -> Record:
        # Subtract per-order weights first; overlap then contributes only its net weight.
        left, right = set(a), set(b)

        def weights(ids: set[int]) -> dict[int, float]:
            if key in self.hit_metrics:
                total = sum(self.final_cells[i]["assigned"] for i in ids)
                return {i: self.final_cells[i]["assigned"] / total for i in ids} if total else {}
            return {i: 1 / len(ids) for i in ids}

        weights_a, weights_b = weights(left), weights(right)
        sample: list[list[float]] = [[], []]
        interval: list[list[float]] = [[], []]
        for i in sorted(left | right):
            weight = weights_a.get(i, 0) - weights_b.get(i, 0)
            if not weight:
                continue
            # Each order contains the module once. Different positions have disjoint orders.
            step = t if i in left or other_t is None else other_t
            cell = self.data["cells"][i][step][key]
            n, yes, unknown = cell["n"], cell["hits"], cell["unknown"]
            observed = (100 * yes / n, 100 * (yes + unknown) / n) if n else (0.0, 100.0)
            ci = cell["ci"][f"{level:g}"]
            for end in (0, 1):
                side = end if weight > 0 else 1 - end
                sample[end].append(weight * observed[side])
                interval[end].append(weight * ci[side])
        return {"observed": [fsum(x) for x in sample], "interval": [fsum(x) for x in interval]}

    def summary(self, ids: list[int], t: int, key: str, level: float) -> Record:
        counts = [self.data["cells"][i][t][key] for i in ids]
        bounds = self.bounds(ids, [], t, key, level)
        assigned = sum(x["n"] for x in counts)
        unknown = sum(x["unknown"] for x in counts)
        known = assigned - unknown
        measured = bool(assigned) if key in self.hit_metrics else bool(known) or key not in self.web
        coverage: Record = {"answered": sum(x["reached"] for x in counts)}
        if key in self.checks:
            statuses = [
                r["turns"][t].get("grades", {}).get(key) for r in self.rows if r["order"] in ids
            ]
            measured = any(x is not None for x in statuses)
            coverage["verification"] = grade_counts(statuses)
        if t + 1 == self.final:
            coverage["from_previous_reply"] = sum(
                self.final_cells[i]["from_previous_reply"] for i in ids
            )
        return {
            "orders": [self.orders[i] for i in ids],
            "assigned": assigned,
            "known": known,
            "hits": sum(x["hits"] for x in counts),
            "unknown": unknown,
            **coverage,
            "rate_pct": bounds["observed"] if measured else None,
            "interval_pct": bounds["interval"] if measured else None,
        }

    def final_ranks(self, left: list[int], right: list[int], level: float) -> Record:
        groups = {"shared": left} if left == right else {"a": left, "b": right}
        result = {}
        for metric in self.hit_metrics:
            row: Record = {"difference_pp": None}
            for side, ids in groups.items():
                sample = self.summary(ids, self.final - 1, metric, level)
                row[side] = {
                    "count": sample["hits"],
                    "assigned": sample["assigned"],
                    "unknown": sample["unknown"],
                    "share_pct": sample["rate_pct"][0] if sample["rate_pct"] else None,
                    "rate_pct": sample["rate_pct"],
                    "interval_pct": sample["interval_pct"],
                }
            if left != right and row["a"]["assigned"] and row["b"]["assigned"]:
                row["difference_pp"] = self.bounds(left, right, self.final - 1, metric, level)
                row["difference_pp"]["estimate"] = row["a"]["share_pct"] - row["b"]["share_pct"]
            result[metric] = row
        return result

    def question_kind(self, row: Record, t: int) -> str:
        if self.has_closing and t == self.final - 1:
            return closing(row)
        turn = row["turns"][t]
        steps = [*self.before, *self.orders[row["order"]], *self.after]
        return str(steps[t]) if turn["answered"] else str(turn["status"])

    def continuations(self, ids: list[int], t: int) -> Record:
        if not self.has_closing and t == self.final - 1:
            return {"turn": None, "denominator": len(self.selected_rows(ids)), "choices": []}
        next_t = min(t + 1, self.final - 1)
        rows = self.selected_rows(ids)
        counts = Counter(self.question_kind(r, next_t) for r in rows)
        if self.has_closing and next_t == self.final - 1:
            for kind in self.planned_closings:
                counts.setdefault(kind, 0)
        return {
            "turn": next_t + 1,
            "denominator": len(rows),
            "choices": [
                {"question": k, "count": n, "share_pct": 100 * n / len(rows) if rows else None}
                for k, n in counts.items()
            ],
        }

    def compare_module(
        self, module: str, a: str, b: str | None, metric: Metric, level: float, ids: bool
    ) -> Record:
        key = metric_key(metric, self.events, self.hit_metrics)

        def groups(path: str, other: str) -> dict[int, list[int]]:
            grouped: dict[int, list[int]] = {}
            for index in self.ids(path, other):
                for t, group in enumerate(self.modules[index]):
                    if module in group:
                        grouped.setdefault(t, []).append(index)
            return grouped

        def column(indices: list[int], t: int) -> Record:
            questions = dict.fromkeys(self.data["prompts"][i][t] for i in indices)
            result = {
                **self.summary(indices, t, key, level),
                "turn": t + 1,
                "buyer_questions": list(questions),
                "module_groups": [self.modules[i][t] for i in indices],
            }
            if ids:
                result["dialogue_ids"] = [r["id"] for r in self.selected_rows(indices)]
            return result

        if module not in self.module_ids:
            raise ConfigError(
                f"No saved planned module {module!r}. Choose from "
                + ", ".join(sorted(self.module_ids))
                + ". Use --turn final for the final outcome or replies --where for a fallback."
            )
        left = groups(a, b or "*")
        right = groups(b, a) if b else None
        turns = []
        for x, y in positions(module, left, right):
            row: Record = {"a": column(left[x], x), "difference_pp": None}
            if y is not None:
                indices = (right or left)[y]
                row["b"] = column(indices, y)
                if left[x] == indices:
                    row["shared"] = True
                elif all(row[side]["interval_pct"] is not None for side in ("a", "b")):
                    row["difference_pp"] = self.bounds(left[x], indices, x, key, level, other_t=y)
            turns.append(row)
        return {
            "study": self.data["study"],
            "module": module,
            "metric": metric,
            "confidence": level,
            "select_a": a,
            "select_b": b,
            "unit": "independent_order",
            "turns": turns,
        }

    def compare(self, a: str, b: str, turns: list[int], metric: Metric, level: float) -> Record:
        left, right = self.ids(a, b), self.ids(b, a)
        key = metric_key(metric, self.events, self.hit_metrics)
        path_a, path_b = self.explicit_path(a, b), self.explicit_path(b, a)

        def column(ids: list[int], path: str, step: int) -> Record:
            return {
                **self.summary(ids, step, key, level),
                "path": path,
                "continuations": self.continuations(ids, step),
            }

        rows = []
        for t in turns:
            planned = selected_primary(
                self.data.get("primary"),
                (",".join(self.orders[i]) for i in left),
                (",".join(self.orders[i]) for i in right),
                "final" if t + 1 == self.final else str(t + 1),
                metric,
                level,
            )
            shared = None if "primary" in planned else self.shared_path(left, right, t, path_a)
            if shared is not None:
                rows.append(
                    {
                        "turn": t + 1,
                        "shared": column(self.ids(shared), shared, t),
                        "difference_pp": None,
                    }
                )
            else:
                col_a, col_b = column(left, path_a, t), column(right, path_b, t)
                keys = dict.fromkeys(
                    item["question"]
                    for col in (col_a, col_b)
                    for item in col["continuations"]["choices"]
                )
                for col in (col_a, col_b):
                    choices = {v["question"]: v for v in col["continuations"]["choices"]}
                    col["continuations"]["choices"] = [
                        choices.get(
                            k,
                            {
                                "question": k,
                                "count": 0,
                                "share_pct": 0 if col["assigned"] else None,
                            },
                        )
                        for k in keys
                    ]
                rows.append(
                    {
                        "turn": t + 1,
                        "a": col_a,
                        "b": col_b,
                        **planned,
                        "difference_pp": self.bounds(left, right, t, key, level)
                        if col_a["interval_pct"] is not None and col_b["interval_pct"] is not None
                        else None,
                    }
                )
            if t == self.final - 1:
                rows[-1]["final_decision"] = {
                    "confidence": level,
                    "closings": final_closings(
                        self.final_cells, left, right, level, self.planned_closings
                    )
                    if self.has_closing
                    else [],
                    "hits_at": self.final_ranks(left, right, level),
                }
        return {
            "study": self.data["study"],
            "metric": metric,
            "confidence": level,
            "path_a": a,
            "path_b": b,
            "turns": rows,
        }

    @staticmethod
    def explicit_path(path: str, other: str) -> str:
        return "@other:" + other.split(",")[0] if path == "@other" else path

    def patterns(
        self, t: int, metric: Metric, level: float, sort: Sort, scope: PatternScope = "pairs"
    ) -> list[Record]:
        depth = min(max(0, t + 1 - len(self.before)), len(self.orders[0]))
        key = metric_key(metric, self.events, self.hit_metrics)
        groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for i, order in enumerate(self.orders):
            groups[tuple(order[:depth])].append(i)

        contrasts = (
            ((a, [b], groups[a], groups[b]) for a, b in combinations(groups, 2))
            if scope == "pairs"
            else self._branch_contrasts(depth)
        )
        summaries: dict[tuple[int, ...], Record] = {}
        results = []
        for a, alternatives, left, right in contrasts:
            for ids in (left, right):
                if tuple(ids) not in summaries:
                    summaries[tuple(ids)] = self.summary(ids, t, key, level)
            if any(summaries[tuple(ids)]["interval_pct"] is None for ids in (left, right)):
                continue
            bounds = self.bounds(left, right, t, key, level)
            low, high = bounds["observed"]
            if sort == "negative" and high >= 0:
                continue
            results.append(
                {
                    "path_a": list(a),
                    "paths_b": [list(b) for b in alternatives],
                    "select_a": ",".join(a),
                    "select_b": ",".join(alternatives[0])
                    if len(alternatives) == 1
                    else "@siblings:" + ",".join(a),
                    "a": summaries[tuple(left)],
                    "b": summaries[tuple(right)],
                    "difference_pp": bounds,
                    "signed_gap_pp": low if low > 0 else min(high, 0),
                }
            )

        def score(item: Record) -> float:
            gap = float(item["signed_gap_pp"])
            return -abs(gap) if sort == "absolute" else -gap if sort == "descending" else gap

        return sorted(results, key=score)

    def _branch_contrasts(self, depth: int) -> Iterator[PathContrast]:
        parents: dict[tuple[str, ...], dict[str, list[int]]] = {}
        for index, order in enumerate(self.orders):
            for pos in range(depth):
                children = parents.setdefault(tuple(order[:pos]), defaultdict(list))
                children[order[pos]].append(index)
        priority = {k: i for i, k in enumerate(self.data["requirements"])}
        for parent, children in parents.items():
            if len(children) < 2:
                continue
            keys = sorted(children, key=lambda k: priority.get(k, len(priority)))
            for child in keys[:1] if len(keys) == 2 else keys:
                siblings = [k for k in keys if k != child]
                left, right = children[child], sorted(i for k in siblings for i in children[k])
                yield (*parent, child), [(*parent, k) for k in siblings], left, right

    def prompt(self, row: Record, t: int) -> str | None:
        src = row["turns"][t].get("sourceTurn")
        step = (src - 1) if src is not None else t
        if step == self.final - 1:
            return row.get("lastQuestion")
        return str(self.data["prompts"][row["order"]][step])

    def _mention_origin(self, row: Record, t: int) -> tuple[bool | None, bool | None]:
        step = row["turns"][t]
        source = step.get("sourceTurn")
        if not step["answered"] or source is None:
            return None, None
        earlier: bool | None = False
        for previous in row["turns"][: source - 1]:
            if previous.get("status") == "skipped":
                continue
            _, earlier = mention_history(earlier, previous["m"] if previous["answered"] else None)
        first, _ = mention_history(earlier, row["turns"][source - 1]["m"])

        if source == self.final and row["ending"] == "named":
            return first, True
        if "company_named_by_buyer" in step:
            return first, bool(step["company_named_by_buyer"])
        first_named = self.data["buyer_first_named_turn_by_order"][row["order"]]
        if first_named is not None and first_named <= source:
            return first, True
        if not self.has_closing or source < self.final or row["ending"] == "open":
            return first, False
        return first, None

    def receipt(self, row: Record, t: int) -> Record:
        step = row["turns"][t]
        record = self.data["answers"].get(step.get("key")) or {}
        first, named = self._mention_origin(row, t)
        return {
            "dialogue_id": row["id"],
            "order": self.orders[row["order"]],
            "turn": t + 1,
            "source_turn": step.get("sourceTurn"),
            "status": step["status"],
            "answered_at_turn": step["answered"] and step.get("sourceTurn") == t + 1,
            "buyer_question": self.prompt(row, t),
            "modules": self.asked_modules(row, t),
            "run_key": step.get("key"),
            **({"node": step["node"]} if step.get("node") else {}),
            "mentioned": step["m"],
            "first_mention": first,
            "company_named_by_buyer": named,
            "recommended": step["r"],
            "web": {key: metric_value(step, key, self.data["answers"]) for key in self.web},
            "rank": record.get("rank"),
            **grade_details(record),
            **(
                {"closing": closing(row), "options": row.get("options", [])}
                if t == self.final - 1
                else {}
            ),
        }

    def asked_modules(self, row: Record, t: int) -> list[str]:
        step = row["turns"][t]
        if not step["answered"]:
            return []
        source = (step.get("sourceTurn") or t + 1) - 1
        return list(step.get("modules", self.modules[row["order"]][source]))

    def _matches_filter(self, row: Record, clause: ReplyFilter) -> bool:
        steps = [self.step(clause.turn)] if clause.turn else range(self.final)
        for t in steps:
            step = row["turns"][t]
            source = step.get("sourceTurn")
            if not step["answered"] or not source:
                if clause.question is None and clause.only_unknown:
                    return all(
                        metric_value(
                            step,
                            metric_key(name, self.events, self.hit_metrics),
                            self.data["answers"],
                        )
                        is None
                        for name in clause.events
                    )
                continue
            if clause.turn != "final" and source != t + 1:
                continue
            question = self.question_kind(row, source - 1)
            if not clause.applies(
                clause.turn or str(t + 1),
                question_ids(question).union(self.asked_modules(row, t)),
            ):
                continue
            if all(
                metric_value(
                    step, metric_key(name, self.events, self.hit_metrics), self.data["answers"]
                )
                is expected
                for name, expected in clause.events.items()
            ):
                return True
        return False

    def replies(
        self,
        ids: list[int],
        t: int,
        metric: Metric,
        outcome: Outcome | None,
        question: str | None,
        dialogue: int | None,
        where: list[str] | None = None,
    ) -> list[Record]:
        key = metric_key(metric, self.events, self.hit_metrics)
        filters = reply_filters(
            where,
            [*(str(i + 1) for i in range(self.final)), "final"],
            [*METRICS, *self.hit_metrics, *self.events],
            {
                *self.planned_closings,
                *self.data["requirements"],
                *self.module_ids,
                *self.data.get("fallback_modules", []),
            },
        )
        return [
            {
                **self.receipt(r, t),
                **(
                    {"outcome": metric_value(r["turns"][t], key, self.data["answers"])}
                    if filters
                    else {}
                ),
            }
            for r in self.selected_rows(ids)
            if (dialogue is None or r["id"] == dialogue)
            and (
                question is None
                or question == self.question_kind(r, t)
                or question in self.asked_modules(r, t)
            )
            and all(self._matches_filter(r, f) for f in filters)
            and matches_outcome(metric_value(r["turns"][t], key, self.data["answers"]), outcome)
        ]

    def answer(self, key: str) -> Record:
        record = self.data["answers"].get(key)
        if record is None:
            raise ConfigError("unknown run key; use brao report replies")
        occurrences = [
            self.receipt(r, t)
            for r in self.rows
            for t, step in enumerate(r["turns"])
            if step.get("key") == key
        ]
        text = self.data["texts"].get(record.get("blob"))
        return {
            "run_key": key,
            "text": text,
            "text_available": bool(text),
            "role": record.get("role"),
            "quote": record.get("quote"),
            "rank": record.get("rank"),
            **grade_details(record),
            "web": record.get("web"),
            "web_evidence": self.data["web"].get(key),
            "uses": [*occurrences, *record.get("routing_uses", [])],
        }

    def transitions(
        self,
        node: str | None,
        path: str,
        turn: int | None,
        dialogue: int | None,
        offset: int,
        limit: int,
    ) -> Record:
        order_ids = self.ids(path)
        rows = self.selected_rows(order_ids) + [
            row for row in self.data.get("extra_routing", []) if row["order"] in order_ids
        ]
        items = []
        recorded = False
        for row in rows:
            if dialogue is not None and row["id"] != dialogue:
                continue
            parents = row.get("parents")
            if parents is None:
                parents = {
                    t["key"]: {
                        "turn": t["sourceTurn"],
                        "node": t.get("node"),
                        "blob": self.data["answers"].get(t["key"], {}).get("blob"),
                    }
                    for t in row["turns"]
                    if t.get("key") and t.get("sourceTurn")
                }
            for decision in row.get("routing", []):
                recorded = True
                parent = decision["parent_reply"]
                evidence = parents.get(parent, {})
                depth, parent_node = evidence.get("turn"), evidence.get("node")
                choices = decision.get("suitable") or {}
                if turn is not None and turn != depth:
                    continue
                if (
                    node
                    and node not in (parent, parent_node, decision.get("run_key"))
                    and node not in choices
                ):
                    continue
                items.append(
                    {
                        "dialogue_id": row["id"],
                        "order": self.orders[row["order"]],
                        "sample": row.get("sample", "complete"),
                        "turn": depth,
                        "parent_node": parent_node,
                        "parent_blob": evidence.get("blob"),
                        **decision,
                        "questions": {
                            k: self.data.get("routing_questions", {}).get(k) for k in choices
                        },
                    }
                )
        return {"recorded": recorded, "path": path, **page(items, offset, limit)}

    def rule(
        self,
        ids: list[int],
        preview: VisibilityMetric | None,
        dialogue: int | None,
        kind: Closing | None,
        offset: int,
        limit: int,
    ) -> Record:
        selected = self.selected_rows(ids)
        counts: Counter[str] = Counter(dict.fromkeys(self.planned_closings, 0))
        items = []
        if preview and preview not in self.data.get("previewConditions", {}):
            raise ConfigError(
                "no saved rule replay in this report. Use the observed closing or "
                "select a snapshot with rule previews."
            )
        for row in selected:
            observed = closing(row)
            replay = (row.get("rulePreview") or {}).get(preview) if preview else None
            state = (replay or {}).get("kind", "unavailable") if preview else observed
            counts[state] += 1
            if (kind is None or kind == state) and (dialogue is None or row["id"] == dialogue):
                items.append(
                    {
                        "dialogue_id": row["id"],
                        "observed": observed,
                        "recorded_kind": (row.get("endingRecord") or {}).get("kind"),
                        "recorded_question": row.get("lastQuestion"),
                        "asked_question": row.get("lastQuestion")
                        if observed in ("named", "open")
                        else None,
                        "options": row.get("options", []),
                        "saved_checks": (row.get("endingRecord") or {}).get("conditions"),
                        **({"preview": replay} if preview else {}),
                    }
                )
        return {
            "saved_policy": self.saved_policy(),
            "assigned": len(selected),
            "view": preview or "observed",
            "counts": counts,
            "preview_conditions": self.data.get("previewConditions", {}).get(preview),
            "preview_yaml": self.data.get("ruleYaml", {}).get(preview),
            "dialogues": page(items, offset, limit),
        }

    def follow_up(
        self, a: str, b: str, turn: str, metric: Metric, level: float, width: float
    ) -> Record:
        t = self.step(turn)
        metric_key(metric, self.events, self.hit_metrics)
        shared = self.shared_path(self.ids(a, b), self.ids(b, a), t, self.explicit_path(a, b))

        def path(value: str, opposite: str) -> Any:
            value = self.explicit_path(value, opposite)
            if value.startswith("@other:"):
                return {"other_openings_than": value.split(":", 1)[1]}
            if value.startswith("@siblings:"):
                return {"other_siblings_than": value.split(":", 1)[1].split(",")}
            return [] if value == "*" else value.split(",")

        return {
            "status": "offline proposal",
            "study": self.data["study"],
            "source": self.data["report"],
            "source_starts": self.data["complete"],
            "target": "shared rate" if shared else "difference",
            "paths": [path(a, b), path(b, a)],
            "turn": "final" if t == self.final - 1 else t + 1,
            "metric": metric,
            "confidence": level,
            "half_width_pp": width,
            "requires_new_budget": True,
        }
