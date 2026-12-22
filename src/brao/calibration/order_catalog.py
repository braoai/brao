"""Freeze one reviewed stratum for sequential tests of requirement order."""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Any

from brao.calibration.buyer_tree import Box, Tree
from brao.calibration.company_check import collection_stage, saved_check_plan
from brao.category import buyer_selector
from brao.category.dialogues import ALL_PERMUTATIONS, mentioned_design
from brao.config.briefs import BriefStudy, BuyerBrief
from brao.config.hashing import canonical_json, harness_hash, sha256_hex
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.vendors.match import registry_hash


@dataclass
class OrderCatalog:
    tree: Tree
    orders: list[tuple[str, ...]]
    endpoints: list[str]
    brief: str
    provider: str
    box: Box
    mode: str
    selector: str
    stage: str
    design: dict[str, Any]
    default_order_layout: str | None


def order_stage(
    provider: str,
    box: str,
    brief: str,
    layout: str,
    ending: str | None,
    *,
    independent: bool = False,
) -> str:
    scope = canonical_json([brief, layout, ending])
    prefix = "orders" if independent else "bundle"
    return f"{prefix}-{provider}-{box}-{sha256_hex(scope)[:16]}"


def catalog(
    cfg: BriefStudy,
    study: Study,
    provider: str,
    box: Box,
    brief: str | None,
    layout: str | None,
    competitor: str | None,
    *,
    prefer_separate: bool = False,
    allow_single: bool = False,
    inherit_mode: bool = False,
    independent: bool = False,
    panel: BuyerBrief | None = None,
) -> OrderCatalog:
    p = study.cal.provider(provider)
    if provider not in cfg.providers or not p or (box == "wb" and not p.whitebox):
        raise ConfigError(f"{provider}/{box} is not configured for this study")
    if box == "wb" and study.cal.web.mode == "replay":
        raise ConfigError("bundling and order studies require a live or record white-box harness")
    choice = panel or cfg.panel()
    if brief is not None and brief != choice.id:
        raise ConfigError("select a reviewed brief with fixed requirement orders")
    ends = [
        t
        for t in study.buyer_turns.values()
        if t.final and t.brief == choice.id and t.requirement_groups
    ]
    # The selector sees all reviewed continuations of its actual prefix, including
    # named endings. Only the assigned endpoint can receive a provider response.
    eligible = [t for t in ends if (t.competitor or "").casefold() == (competitor or "").casefold()]
    groups: dict[str, dict[tuple[str, ...], str]] = {}
    for t in eligible:
        key = ",".join(str(len(g)) for g in t.requirement_groups)
        order = tuple(k for g in t.requirement_groups for k in g)
        members = groups.setdefault(key, {})
        if order in members:
            raise ConfigError(f"ambiguous reviewed paths for {order} in layout {key}")
        members[order] = t.id
    order_layouts = [key for key, members in groups.items() if len(members) >= 2]
    default_order_layout = order_layouts[0] if len(order_layouts) == 1 else None
    choices = list(groups) if allow_single else order_layouts
    if layout is None and prefer_separate:
        layout = next((key for key in choices if set(key.split(",")) == {"1"}), None)
    if layout is None:
        layout = default_order_layout
    if layout is None and len(choices) == 1:
        layout = choices[0]
    if layout not in choices:
        raise ConfigError(
            "select --layout from the available layouts: " + (", ".join(choices) or "none")
        )
    orders = sorted(groups[layout])
    endpoints = [groups[layout][order] for order in orders]
    end = study.buyer_turns[endpoints[0]]
    stage = order_stage(provider, box, choice.id, layout, end.competitor, independent=independent)
    if independent:
        stage, mode = collection_stage(study, stage, cfg.buyer_mode, saved_only=inherit_mode)
    else:
        frozen = saved_check_plan(study, stage) if inherit_mode or cfg.buyer_mode is None else None
        mode = frozen["design"]["buyer_mode"] if frozen else cfg.buyer_mode or "adaptive"
    tree = Tree.compile(study, [e.id for e in ends], shared=mode == "adaptive")
    selector = cfg.roles(provider).buyer
    data = {
        "method": "balanced-independent-orders-v1" if independent else "reviewed-order-bundles-v1",
        "brief": choice.id,
        "layout": layout,
        "ending": end.competitor,
        "company": cfg.company,
        "order_catalog": ALL_PERMUTATIONS,
        **study.mention_design,
        "provider": provider,
        "harness": box,
        "buyer_mode": mode,
        "orders": [list(order) for order in orders],
        "endpoints": endpoints,
        "possible_orders": factorial(len(orders[0])),
        "seed": study.cal.experiment.seed,
        "buyer_brief": choice.text,
        **mentioned_design({t.id: t for t in ends}),
        "reviewed_dialogues": {
            t.id: [study.buyer_turns[t.at(i)].text for i in range(t.index + 1)] for t in ends
        },
        "harness_hash": harness_hash(
            study.calibration,
            study.category,
            provider=provider,
            harness=box,
            intents_hash=study.intents_hash,
        ),
        "registry_sha256": registry_hash(study.pack.vendors),
        "selector": selector if mode == "adaptive" else None,
        "selector_max_tokens": cfg.selector_max_tokens if mode == "adaptive" else None,
        "selector_rule": sha256_hex(buyer_selector.RUBRIC + buyer_selector.COMPARISON_RULE)
        if mode == "adaptive"
        else None,
        "scenario_version": "1.6.1" if mode == "adaptive" else None,
    }
    if choice.parts.before or choice.parts.after:
        data["shared_before"] = list(choice.parts.before)
        data["shared_after"] = list(choice.parts.after)
    return OrderCatalog(
        tree,
        orders,
        endpoints,
        choice.id,
        provider,
        box,
        mode,
        selector,
        stage,
        data,
        default_order_layout,
    )
