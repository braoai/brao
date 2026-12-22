"""Compile reviewed buyer language into a finite, reproducible conversation panel."""

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import permutations
from typing import Any

from brao.category.mentioned_competitors import MentionedComparison
from brao.config.briefs import BriefStudy, BuyerBrief
from brao.errors import ConfigError
from brao.prompts import render
from brao.redact import redact
from brao.vendors.names import normalize_name


@dataclass(frozen=True)
class BuyerTurn:
    brief: str
    scenario: str
    index: int
    text: str
    final: bool
    competitor: str | None = None
    base_scenario: str | None = None
    label: str = ""
    requirement_groups: tuple[tuple[str, ...], ...] = ()
    general_closing: bool = False
    shared_step: bool = False
    mentioned_comparison: MentionedComparison | None = None
    discover_vendors: bool = False
    question_label: str | None = None
    modules: tuple[str, ...] = ()
    fallback_modules: tuple[str, ...] = ()
    fallback_label: str | None = None

    @property
    def id(self) -> str:
        return self.at(self.index)

    def at(self, index: int) -> str:
        return f"{self.brief}/{self.scenario}/{index + 1}"


def question_metadata(turns: dict[str, BuyerTurn]) -> dict[str, Any]:
    """Keep message composition in the report, outside the frozen experiment design."""
    return {
        "question_labels": {k: t.question_label for k, t in turns.items() if t.question_label},
        "question_modules": {k: list(t.modules) for k, t in turns.items()},
        "fallback_modules": {
            k: list(t.fallback_modules) for k, t in turns.items() if t.fallback_modules
        },
        "fallback_labels": {k: t.fallback_label for k, t in turns.items() if t.fallback_label},
    }


ALL_PERMUTATIONS = "all-permutations-v1"
FIRST_MESSAGE = "context-and-requirements-v1"


def _ordered_groups(conditions: list[str], depth: int) -> Iterator[tuple[str, list[list[str]]]]:
    n = len(conditions)
    if n < 2:
        yield "together", [conditions] if conditions else []
        return
    # Each permutation is an order-of-addition condition (Peng et al., doi:10.1093/biomet/asz025).
    # The message boundaries are our grouping rule and stay the same across orders.
    groups = min(depth - 1, n)
    for j, row in enumerate(permutations(conditions), 1):
        yield (
            f"order_{j}",
            [list(row[i * n // groups : (i + 1) * n // groups]) for i in range(groups)],
        )
    if groups > 1:
        yield "together", [conditions]


def compile_dialogues(
    briefs: list[BuyerBrief],
    main_competitors: tuple[str, ...] = (),
    *,
    company: str = "",
    competitor_pool: tuple[str, ...] = (),
    competitor_aliases: tuple[tuple[str, str], ...] = (),
    seed: int = 0,
    control_only: bool = False,
) -> dict[str, BuyerTurn]:
    turns: dict[str, BuyerTurn] = {}
    for brief in briefs:
        control = BuyerTurn(
            brief.id,
            "control",
            0,
            brief.text,
            True,
            label="Full brief (one turn)",
            modules=tuple(brief.display.control_modules),
        )
        turns[control.id] = control
        if control_only:
            continue
        paths: dict[str, list[str]] = {}
        seen_dialogues: set[tuple[str, ...] | tuple[tuple[str, ...], ...]] = {(brief.text,)}
        labels: dict[str, str] = {}
        disclosures: dict[str, list[str]] = {}
        layouts: dict[str, tuple[tuple[str, ...], ...]] = {}
        comparisons: dict[str, tuple[str, str]] = {}
        parts = brief.parts
        if parts.requirements:
            order = list(parts.requirements)
            variants: Iterable[tuple[str, list[list[str]]]]
            if brief.schedules:
                variants = brief.schedules.items()
            elif brief.dialogue_lengths:
                variants = (
                    (f"turns_{length}_{name}", groups)
                    for length in sorted(brief.dialogue_lengths)
                    for name, groups in _ordered_groups(order, length - parts.fixed_turns + 1)
                    if len(groups) + parts.fixed_turns == length
                )
            else:
                variants = _ordered_groups(
                    order,
                    brief.max_buyer_turns - parts.fixed_turns + 1
                    if brief.max_buyer_turns
                    else len(order) + 1,
                )
            captions = parts.requirements | brief.display.requirements
            for name, groups in variants:
                messages = parts.topic_messages(groups)
                dialogue = [*messages, parts.decision] if parts.decision else messages
                layout = tuple(tuple(g) for g in groups)
                key = tuple(dialogue) if brief.schedules else layout
                if key not in seen_dialogues:
                    seen_dialogues.add(key)
                    paths[name] = dialogue
                    layouts[name] = layout
                    titles = [" + ".join(captions[k] for k in group) for group in groups]
                    if brief.display.trailing:
                        titles[-1] += " + " + brief.display.trailing
                    disclosures[name] = [*brief.display.before, *titles, *brief.display.after]
                    labels[name] = " → ".join(
                        filter(None, [*disclosures[name], brief.display.decision or parts.decision])
                    )
        branch = brief.competitor_branch
        mentioned = None
        if branch and branch.selection == "mentioned":
            mentioned = MentionedComparison.from_branch(
                branch,
                company,
                main_competitors,
                competitor_aliases,
                fallback="decision" if parts.decision else "stop",
            )
            for name in layouts:
                if not parts.decision:
                    paths[name].append(branch.question)
                labels[name] = " → ".join([*disclosures[name], "Choice from this conversation"])
        elif branch:
            opponents = main_competitors
            if branch.count is not None:
                # Stable sampling without replacement, independent of pool order and harness.
                def draw_key(name: str, brief_id: str = brief.id) -> bytes:
                    return hashlib.sha256(
                        f"{seed}/{brief_id}/{normalize_name(name)}".encode()
                    ).digest()

                opponents = tuple(sorted(competitor_pool, key=draw_key)[: branch.count])
            for parent, dialogue in list(paths.items()):
                for i, opponent in enumerate(opponents, 1):
                    name = f"vs__{parent}__{i}"
                    question = render(branch.question, {"company": company, "competitor": opponent})
                    if question == dialogue[-1]:
                        raise ConfigError("pairwise and ordinary decision questions must differ")
                    paths[name] = [
                        *(dialogue[:-1] if parts.decision else dialogue),
                        question,
                    ]
                    labels[name] = " → ".join([*disclosures[parent], f"{company} vs {opponent}"])
                    comparisons[name] = (opponent, parent)
        for name, messages in paths.items():
            branch_info = comparisons.get(name)
            label = " ".join(redact(labels[name]).split())
            topic_labels = disclosures.get(branch_info[1] if branch_info else name, [])
            layout_groups = layouts[branch_info[1] if branch_info else name]
            # Mirror BriefParts.topic_messages. Keep the names of merged shared modules
            # without changing the permutable tokens used by path selectors.
            topic_ids = list(layout_groups)
            topic_ids[0] = (*brief.display.opening_modules, *topic_ids[0])
            topic_ids[-1] = (*topic_ids[-1], *brief.display.trailing_modules)
            message_ids = [
                *(tuple(k.split("+")) for k in parts.before),
                *topic_ids,
                *(tuple(k.split("+")) for k in parts.after),
            ]
            for i, text in enumerate(messages):
                final = i == len(messages) - 1
                caption = topic_labels[i] if i < len(topic_labels) else None
                fallback = final and mentioned is not None and bool(parts.decision)
                modules = message_ids[i] if i < len(message_ids) else ()
                if final and name in layouts and parts.decision and not mentioned:
                    caption = brief.display.decision
                    modules = tuple(brief.display.decision_modules)
                turn = BuyerTurn(
                    brief.id,
                    name,
                    i,
                    text,
                    final,
                    competitor=branch_info[0] if branch_info and final else None,
                    base_scenario=branch_info[1] if branch_info and final else None,
                    label=label,
                    question_label=caption,
                    modules=modules,
                    fallback_modules=tuple(brief.display.decision_modules) if fallback else (),
                    fallback_label=brief.display.decision if fallback else None,
                    requirement_groups=layout_groups,
                    general_closing=final and name in layouts and bool(parts.decision),
                    shared_step=(
                        i < len(parts.before)
                        or len(topic_labels) - len(parts.after) <= i < len(topic_labels)
                        or (final and name in layouts and brief.shared_decision and not mentioned)
                    ),
                    mentioned_comparison=mentioned if name in layouts else None,
                )
                turns[turn.id] = turn
    return turns


def smoke_endpoints(ends: list[BuyerTurn], source: str) -> list[BuyerTurn]:
    result = [t for t in ends if t.scenario == "control"]
    group = [t for t in ends if t.brief == source and t.scenario != "control"]
    longest = max((t for t in group if not t.competitor), key=lambda t: t.index, default=None)
    if longest is None:
        return result
    result.append(longest)
    sibling = next((t for t in group if t.base_scenario == longest.scenario), None)
    if sibling:
        result.append(sibling)
    return result


def mentioned_design(turns: dict[str, BuyerTurn]) -> dict[str, Any]:
    policies = {t.brief: t.mentioned_comparison for t in turns.values() if t.mentioned_comparison}
    return (
        {"mentioned_comparisons": {key: p.snapshot() for key, p in policies.items()}}
        if policies
        else {}
    )


def comparison_design(cfg: BriefStudy, turns: dict[str, BuyerTurn]) -> dict[str, Any]:
    # Freeze the entire draw even when smoke exercises only one of its endpoints.
    branches = {
        t.id: {"competitor": t.competitor, "base_scenario": t.base_scenario}
        for t in turns.values()
        if t.competitor
    }
    design: dict[str, Any] = {"order_catalog": ALL_PERMUTATIONS}
    if branches:
        design["competitor_branches"] = branches
    design.update(mentioned_design(turns))
    if any(b.competitor_branch and b.competitor_branch.selection == "random" for b in cfg.panels):
        design["competitor_draw"] = {
            "method": "sha256-per-brief-v1",
            "pool": sorted(c.name for c in cfg.competitors),
        }
    return design
