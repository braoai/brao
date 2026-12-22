"""Vary one reviewed enumeration while keeping the surrounding dialogue fixed."""

from dataclasses import dataclass, replace
from itertools import permutations
from typing import Any

from brao.category.dialogues import BuyerTurn
from brao.config.briefs import BriefStudy, list_item_spans
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import ConfigError
from brao.runners.study import Study


@dataclass(frozen=True)
class ListOrder:
    brief: str
    scenario: str
    clause: str
    groups: tuple[tuple[str, ...], ...]
    labels: dict[str, str]
    orders: list[list[str]]
    paths: dict[str, dict[str, Any]]
    base_intents_hash: str

    @property
    def stage(self) -> str:
        return f"list-order-{self.brief}-{self.scenario}-{self.clause}"


def prepare_list_order(
    cfg: BriefStudy, study: Study, scenario: str, clause: str
) -> tuple[Study, ListOrder]:
    ends = {
        f"{t.brief}/{t.scenario}": t
        for t in study.buyer_turns.values()
        if t.final and t.requirement_groups
    }
    if scenario not in ends:
        raise ConfigError("choose a staged --scenario from: " + ", ".join(ends))
    end = ends[scenario]
    brief = next(b for b in cfg.panels if b.id == end.brief)
    parts = brief.parts
    labels = brief.display.list_items.get(clause)
    if not labels:
        raise ConfigError(f"set modules.{clause}.list_items for the selected order in {brief.id}")
    source = parts.requirements[clause]
    spans = list_item_spans(source, labels)
    items = [key for _, _, key in spans]
    orders = [list(order) for order in permutations(items)]
    groups = end.requirement_groups
    target = next(i for i, group in enumerate(groups) if clause in group)
    turns: dict[str, BuyerTurn] = {}
    paths: dict[str, dict[str, Any]] = {}
    base_intents = {intent.id: intent for intent in study.intents}
    intents = []
    for index, order in enumerate(orders):
        # Replace from the right so label lengths cannot move an unprocessed slot.
        phrase = source
        for (start, stop, _), item in reversed(list(zip(spans, order, strict=True))):
            phrase = phrase[:start] + labels[item] + phrase[stop:]
        pieces = [phrase if k == clause else parts.requirements[k] for k in groups[target]]
        if target == 0 and parts.opening:
            pieces.insert(0, parts.opening)
        if target == len(groups) - 1 and parts.trailing:
            pieces.append(parts.trailing)
        name = f"list_{index + 1}"
        caption = f"{end.label} ({clause}: {' → '.join(labels[key] for key in order)})"
        for i in range(end.index + 1):
            original = study.buyer_turns[end.at(i)]
            turn = replace(
                original,
                scenario=name,
                label=caption,
                text=" ".join(pieces) if i == len(parts.before) + target else original.text,
            )
            turns[turn.id] = turn
            intents.append(replace(base_intents[original.id], id=turn.id, texts=[turn.text]))
            if turn.final:
                paths[turn.id] = {
                    "order": index,
                    "layout": [len(g) for g in groups],
                    "ending": turn.competitor,
                }
    focus = ListOrder(
        brief.id, end.scenario, clause, groups, labels, orders, paths, study.intents_hash
    )
    identity = [(t.id, t.text, t.final) for t in turns.values()]
    digest = sha256_hex(canonical_json([study.intents_hash, identity]))
    return replace(study, buyer_turns=turns, intents=intents, intents_hash=digest), focus
