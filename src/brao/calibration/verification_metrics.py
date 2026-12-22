"""One binary match per configured rule, response stage and assigned dialogue."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from brao.calibration.document_verification import STAGES
from brao.errors import ConfigError

if TYPE_CHECKING:
    from brao.calibration.answer_verification import RuleBook

Record = dict[str, Any]
PREFIX = "verification:"
DOCUMENT = frozenset(STAGES)


def selectors(names: list[str]) -> dict[str, str]:
    """The short rule name is sufficient only for a single field. Keep source scopes distinct."""
    fields: dict[str, set[str]] = defaultdict(set)
    for name in names:
        fields[name.split("/")[0]].add(name)
    return {
        name: PREFIX + (name.split("/")[0] if len(fields[name.split("/")[0]]) == 1 else name)
        for name in names
    }


def book_keys(book: RuleBook) -> dict[str, str]:
    return selectors(
        [
            key
            for group in book.values()
            for key, b in group.items()
            if not DOCUMENT.intersection(getattr(b.rule, "scope", ()))
        ]
    )


def scheduled(book: RuleBook, metric: str, step: str) -> RuleBook:
    """Resolve the same endpoint for planning and collection, without grading other scopes."""
    from brao.calibration.answer_verification import BoundCheck

    keys = book_keys(book)
    selected: RuleBook = {}
    for owner, checks in book.items():
        for key, binding in checks.items():
            if keys.get(key) != metric:
                continue
            reads = [
                r
                for r in binding.reads
                if r == "each_answer" or (r == "final_answer") == (step == "final")
            ]
            if reads:
                selected.setdefault(owner, {})[key] = BoundCheck(binding.rule, reads)
    if not selected:
        raise ConfigError(
            f"{metric} is not scheduled for turn {step}. "
            f"Check verify and choose from {sorted(set(keys.values()))}"
        )
    return selected


def freeze(book: RuleBook, verifier: Record | None) -> Record:
    from brao.answer.verification import reference
    from brao.calibration.answer_verification import PROTOCOL

    return {
        "protocol": PROTOCOL,
        "verifier": verifier,
        "rules": {
            f"{owner}/{key}": {"read": b.reads, "revision": reference(b.rule)["revision"]}
            for owner, group in book.items()
            for key, b in group.items()
        },
    }


def outcome(status: str | None) -> bool | None:
    if status in {"match", "mismatch", "not_exposed", "not_stated", "ambiguous"}:
        return status == "match"
    return None


def counts(statuses: Sequence[str | None]) -> Record:
    matched = statuses.count("match")
    comparable = matched + statuses.count("mismatch")
    n = len(statuses)
    return {
        "matched": matched,
        "comparable": comparable,
        "assigned": n,
        "accuracy_pct": 100 * matched / comparable if comparable else None,
        "coverage_pct": 100 * comparable / n if n else None,
    }


class GradeIndex:
    def __init__(self, checks: Record):
        rules = checks.get("rules", {})
        names = {
            rule: rule.split("/", 1)[1]
            for rule in rules
            if "/" in rule and not DOCUMENT.intersection(rules[rule].get("scope") or ())
        }
        keys = selectors(list(names.values()))
        self.labels = {
            key: key.removeprefix(PREFIX).replace("_", " ").replace("/", " · ").replace("@", " · ")
            for key in keys.values()
        }
        self.rows: dict[int, dict[str, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
        for item in checks.get("rows", ()):
            if (name := names.get(item["rule"])) is None:
                continue
            read = item["read"]
            step = "final" if read == "final_answer" else str(item.get("turn") or "")
            if step:
                statuses = self.rows[item["dialogue_id"]][step]
                key = keys[name]
                status = item["status"]
                # A global each-turn check and a module can refer to the same claim.
                statuses[key] = (
                    status if statuses.get(key, status) == status else "technical_unknown"
                )
            if read == "each_answer" and step:
                self.rows[item["dialogue_id"]]["each:" + step][keys[name]] = item["status"]

    def at(self, dialogue: int, step: str, final: int | None) -> dict[str, str]:
        turns = self.rows.get(dialogue, {})
        if step == "final" and final:
            return {**turns.get("each:" + str(final), {}), **turns.get(step, {})}
        return turns.get(step, {})


def order_view(snapshot: Record) -> Record:
    """Expose the actual buyer messages to the same verifier used by named scenarios."""
    if not snapshot.get("stage") or not snapshot.get("study"):
        raise ConfigError("this archived order report lacks a study or stage ID for verification")
    ids = [",".join(order) for order in snapshot["orders"]]
    groups = {
        s: sorted({m for turn in modules for m in turn} | set(snapshot.get("fallback_modules", [])))
        for s, modules in zip(ids, snapshot["modules"], strict=True)
    }
    rows = []
    for row in snapshot["rows"]:
        turns = []
        seen = set()
        for i, step in enumerate(row["turns"]):
            if not step.get("answered") or step["key"] in seen:
                continue
            seen.add(step["key"])
            turns.append(
                {
                    "modules": step["modules"],
                    "run_key": step["key"],
                    "answer_blob": snapshot["answers"][step["key"]]["blob"],
                    "prompt": row.get("lastQuestion")
                    if i == len(row["turns"]) - 1
                    else snapshot["prompts"][row["order"]][i],
                    "position": i + 1,
                }
            )
        completed = row["turns"][-1]["answered"]
        rows.append(
            {
                "id": row["id"],
                "scenario": ids[row["order"]],
                "turns": turns,
                "routing": [],
                "end_reason": "closing_answer" if completed else "pending",
                "outcome_turn": len(turns) if completed else None,
            }
        )
    return {
        "study": snapshot["study"],
        "stage": snapshot["stage"],
        "texts": snapshot["texts"],
        "web": snapshot["web"],
        "rows": rows,
        "design": {
            "company": snapshot["design"]["company"],
            "provider": snapshot["design"]["provider"],
            "scenario_ids": ids,
            "survey": None,
            "module_groups": {m: [m] for group in groups.values() for m in group},
            "priorities": groups,
            "scenario_endings": dict.fromkeys(ids, "stop"),
        },
    }


def primary_check(
    book: RuleBook, metric: str, step: str, *, study: Any, buyer: Any, provider: str
) -> tuple[Record, float]:
    """Freeze the reference and verifier. Price only fact checks, never URL matching."""
    from brao.answer.verification import MAX_TOKENS
    from brao.config.calibration import verifier_provider
    from brao.config.verification import PageRule
    from brao.runners.whitebox.costs import llm_reserve

    target = scheduled(book, metric, step)
    paid = any(
        not isinstance(binding.rule, PageRule)
        for items in target.values()
        for binding in items.values()
    )
    if not paid:
        return freeze(target, None), 0.0
    model = verifier_provider(buyer, provider)
    # Forecast before answers exist. The call budget re-prices each actual prompt before use.
    estimate = llm_reserve(study.pricing, model.model, "x" * 8000, MAX_TOKENS)
    protocol = freeze(target, {"provider": model.name, "model": model.model})
    # A module binding can add the introducing question to an otherwise global
    # claim. Freeze this context too, without scheduling a second paid endpoint.
    if global_rules := target.get("@study"):
        protocol["context_modules"] = sorted(
            owner
            for owner, checks in book.items()
            if any(
                name in global_rules and "module_answer" in b.reads for name, b in checks.items()
            )
        )
    return protocol, estimate


def primary_jobs(data: Record, slots: list[Record], checks: dict[str, Record]) -> set[str]:
    """Claims for selected endpoints only, evaluated on their actual answer positions."""
    # The final answer can be a previous response reused after a skipped closing.
    finals = {
        row["id"]: row["turns"][end - 1].get("position", end)
        for row in data["rows"]
        if (end := row.get("outcome_turn"))
    }
    from brao.calibration.graybox_format import pair_turn

    pairs = data.get("paired_report", {}).get("dialogues", [])
    eligible = set()
    for selector, check in checks.items():
        step = selector.rsplit(":", 1)[-1]
        omitted = {row["pair"] for row in pairs if step != "final" and pair_turn(row, step) is None}
        for slot in slots:
            if slot["dialogue_id"] // 2 + 1 in omitted:
                continue
            if not (key := slot.get("extraction_key")):
                continue
            binding = check["rules"].get(slot["rule"])
            if not binding or slot["read"] not in binding["read"]:
                continue
            expected = finals.get(slot["dialogue_id"]) if step == "final" else int(step)
            if expected is not None and slot.get("turn") == expected:
                eligible.add(key)
    return eligible
