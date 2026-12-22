"""Read the same saved fact checks and denominators in the portable funnel and the agent CLI."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

from brao.calibration.funnel_intervals import stratified_rate
from brao.calibration.order_funnel_query import OrderFunnel, page
from brao.errors import ConfigError

if TYPE_CHECKING:
    from brao.calibration.scenario_funnel import ScenarioFunnel

Record = dict[str, Any]
STATUSES = ("match", "mismatch", "not_stated", "ambiguous", "not_exposed", "technical_unknown")
ROLES = ("module_answer", "final_answer", "each_answer")


def matching_rules(book: Record, name: str | None) -> Record:
    # Preserve the exact answer ID for --verified even when document
    # diagnostics have been added to the same rule.
    if name in book:
        return {name: book[name]}
    return {
        key: v
        for key, v in book.items()
        if name is None
        or name in (v["name"], v.get("series"), f"{v.get('owner', key.split('/')[0])}/{v['name']}")
    }


class VerificationIndex:
    def __init__(self, report: ScenarioFunnel | OrderFunnel):
        self.report = report
        data = report.data.get("verification", {})
        self.rules = data.get("rules", {})
        self.by_start: dict[int, list[Record]] = defaultdict(list)
        self.dialogues = {r["id"]: r for r in report.rows}
        for item in data.get("rows", []):
            self.by_start[item["dialogue_id"]].append(item)
        # Every rule in one portable report has one frozen reference revision.
        series = (
            len(report.orders) * report.final if isinstance(report, OrderFunnel) else report.series
        )
        self.series = series * max(
            1, sum(len(rule.get("read", ["each_answer"])) for rule in self.rules.values())
        )

    def select_rules(self, name: str | None) -> Record:
        rules = matching_rules(self.rules, name)
        if name is not None and not rules:
            raise ConfigError(
                "unknown verification rule; use report overview for the saved rule IDs"
            )
        return rules

    def matching_replies(self, filters: list[str]) -> set[tuple[int, str]]:
        """Find saved replies with every requested rule and grade on that same reply."""
        required: list[set[tuple[str, str]]] = []
        for expression in filters:
            name, separator, grade = expression.partition("=")
            name, grade = name.strip(), grade.strip()
            if not separator or not name or not grade:
                raise ConfigError("use --verified RULE=GRADE")
            if grade not in STATUSES:
                raise ConfigError(f"unknown grade {grade!r}; choose from " + ", ".join(STATUSES))
            rules = self.select_rules(name)
            # The same named rule can be bound to both a module and the whole study.
            identities = {
                (key.split("/", 1)[1], rule.get("revision")) for key, rule in rules.items()
            }
            if len(identities) != 1:
                raise ConfigError(f"ambiguous rule {name!r}; use one of " + ", ".join(rules))
            required.append({(key, grade) for key in rules})

        found: dict[tuple[int, str], set[tuple[str, str]]] = defaultdict(set)
        for dialogue_id, records in self.by_start.items():
            for record in records:
                if key := record.get("run_key"):
                    found[dialogue_id, key].add((record["rule"], record["status"]))
        return {
            reply
            for reply, grades in found.items()
            if all(grades & acceptable for acceptable in required)
        }

    def samples(
        self, rows: list[Record], selected_rules: set[str] | None = None
    ) -> dict[tuple[str, str], list[Record]]:
        cases: dict[tuple[str, str], list[Record]] = defaultdict(list)
        for row in rows:
            for item in self.by_start[row["id"]]:
                if selected_rules is None or item["rule"] in selected_rules:
                    cases[item["rule"], item["read"]].append(item)
        return cases

    @staticmethod
    def grade_rate(
        items: list[Record], grade: str, level: float, series: int | None = None
    ) -> Record:
        strata: dict[str, list[bool | None]] = defaultdict(list)
        for item in items:
            status = item["status"]
            strata[item["scenario"]].append(
                None if status == "technical_unknown" else status == grade
            )
        return stratified_rate(strata, level, series)

    def summaries(
        self,
        selection: str,
        level: float,
        selected_rules: set[str] | None = None,
        *,
        per_comparison: bool = False,
    ) -> Record:
        rows = self.report.select(selection)
        result = {}
        for (rule, read), items in self.samples(rows, selected_rules).items():
            counts = Counter(x["status"] for x in items)
            matches = counts["match"]
            comparable = matches + counts["mismatch"]
            summary = {
                "rule": rule,
                "rules": [rule],
                "revision": self.rules[rule]["revision"],
                "read": read,
                "selection_starts": len(rows),
                "starts": len({x["dialogue_id"] for x in items}),
                "observations": len(items),
                "counts": {s: counts[s] for s in STATUSES},
            }
            definition = self.rules[rule]
            if definition.get("type") == "sources" and definition["scope"] != ["linked"]:
                summary["matched_of_known"] = [matches, comparable]
            elif definition.get("type") in ("citations", "sources"):
                summary["cited_of_known"] = [matches, comparable]
            else:
                summary["correct_of_comparable"] = [matches, comparable]
                summary["claims_of_known"] = [
                    comparable + counts["ambiguous"],
                    len(items) - counts["technical_unknown"],
                ]
            if read != "each_answer":
                summary.update(
                    self.grade_rate(items, "match", level, None if per_comparison else self.series)
                )
                summary["not_assigned"] = len(rows) - len(items)
            result[f"{rule}/{read}"] = summary
        return result

    def query(
        self,
        a: str,
        b: str | None,
        level: float,
        rule: str | None,
        status: str | None,
        read: str | None,
        offset: int,
        limit: int,
    ) -> Record:
        from brao.calibration.scenario_funnel import difference

        if status is not None and status not in STATUSES:
            raise ConfigError("choose a verification status from " + ", ".join(STATUSES))
        if read is not None and read not in ROLES:
            raise ConfigError("choose --read from " + ", ".join(ROLES))
        rules = self.select_rules(rule)
        selected = set(rules)
        pairwise = any(
            self.report.formation(key) == "after_closing_selection" for key in (a, b) if key
        )
        lhs = self.summaries(a, level, selected, per_comparison=pairwise)
        rhs = self.summaries(b, level, selected, per_comparison=pairwise) if b else {}
        members_a = {r["id"] for r in self.report.select(a)}
        members_b = {r["id"] for r in self.report.select(b)} if b else set()
        shared_missing: Counter[str] = Counter()
        evidence = []
        for i in sorted(members_a | members_b):
            for item in self.by_start[i]:
                if item["rule"] not in selected:
                    continue
                key = item["rule"] + "/" + item["read"]
                if i in members_a and i in members_b and item["status"] == "technical_unknown":
                    shared_missing[key] += 1
                if (read and read != item["read"]) or (status and status != item["status"]):
                    continue
                row = self.dialogues[i]
                turn = item.get("turn")
                question = None
                if turn and isinstance(self.report, OrderFunnel):
                    # The saved step is a scheduled position. A skipped question
                    # must not shift later grades or change the actual closing.
                    question = self.report.prompt(row, turn - 1)
                elif turn:
                    answer = (
                        row["turns"][turn - 1]
                        if turn <= len(row["turns"])
                        else row.get("failed_turn")
                    )
                    question = answer["prompt"] if answer else None
                evidence.append(
                    {
                        **item,
                        "revision": self.rules[item["rule"]]["revision"],
                        "sides": [s for s, ids in (("a", members_a), ("b", members_b)) if i in ids],
                        "question": question,
                    }
                )
        comparisons = {}
        for key in sorted(lhs.keys() | rhs.keys()):
            left, right = lhs.get(key), rhs.get(key)
            stage = key.rsplit("/", 1)[1]
            if read and read != stage:
                continue
            gap = None
            if left and right and b and stage != "each_answer":
                gap = difference(
                    left,
                    right,
                    shared_missing[key],
                    self.report.population(a) == self.report.population(b),
                )
            comparisons[key] = {"a": left, "b": right, "difference_pp": gap}
        return {
            "a": a,
            "b": b,
            "group_formation": {
                "a": self.report.formation(a),
                "b": self.report.formation(b) if b else None,
            },
            "confidence": level,
            "interval_scope": "per_comparison" if pairwise else "study_wide",
            "rules": rules,
            "checks": comparisons,
            "evidence": page(evidence, offset, limit),
        }
