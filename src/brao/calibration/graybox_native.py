"""Continue a native scenario under the paired study's ledger and budget."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from brao.calibration.buyer_web import read_web_evidence
from brao.calibration.graybox_sources import NativeDialogue, scenario_dialogue
from brao.calibration.order_catalog import OrderCatalog
from brao.calibration.order_catalog import catalog as order_catalog
from brao.calibration.order_funnel_query import OrderFunnel
from brao.calibration.routed_scenarios import ScenarioCatalog, observe_scenario, scenario_catalog
from brao.calibration.scenario_funnel import ScenarioFunnel
from brao.category.buyer_selector import endpoint_design
from brao.category.scenario_policy import CLOSING
from brao.config.briefs import BriefStudy
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.storage import storage_paths
from brao.storage.ledger import Ledger
from brao.vendors.match import VendorMatcher

Json = dict[str, Any]


def retryable_closing(receipt: Json) -> bool:
    """Only reopen an unasked comparison on a locally collected native path."""
    ending = receipt.get("ending") or {}
    turns = receipt.get("turns") or []
    return bool(
        receipt.get("end_reason") == "unknown_closing"
        and not receipt.get("closing_recovery_exhausted")
        and receipt.get("outcome_turn") is None
        and ending.get("kind") == "unknown"
        and ending.get("question") is None
        and ending.get("part")
        and turns
        and all(t.get("topic") != CLOSING and t.get("answer_blob") for t in turns)
    )


def native_catalog(
    cfg: BriefStudy, buyer: Study, owner: Study, report: object, scenario: str, stage: str
) -> tuple[OrderCatalog | None, str]:
    if not isinstance(report, (OrderFunnel, ScenarioFunnel)):
        return (
            None,
            "fresh native collection requires an assigned scenario or order and its buyer study",
        )
    # Preserve the buyer harness, including its prompts, extraction and selector. The
    # paired study owns the new run keys, blobs, prices and spend, also for page A/B.
    storage = storage_paths(owner.calibration)
    cal = buyer.cal.model_copy(
        update={
            "experiment": buyer.cal.experiment.model_copy(
                update={"name": owner.cal.experiment.name}
            ),
            "budget": owner.cal.budget,
            "storage": owner.cal.storage.model_copy(
                update={"url": f"sqlite:///{storage.db}", "blobs": str(storage.blobs)}
            ),
            "report": owner.cal.report,
        }
    )
    native = replace(
        buyer, calibration=replace(buyer.calibration, model=cal), pricing=owner.pricing
    )
    if isinstance(report, OrderFunnel):
        from brao.calibration.independent_orders import prepare_order_menu

        recorded = report.data["design"]
        if recorded.get("method") != "balanced-independent-orders-v1":
            return None, "native order assignment unavailable in the seed"
        try:
            order = order_catalog(
                cfg.model_copy(update={"buyer_mode": recorded["buyer_mode"]}),
                native,
                recorded["provider"],
                "bb",
                recorded["brief"],
                recorded["layout"],
                recorded.get("ending"),
                allow_single=True,
                independent=True,
            )
            order.design.update(endpoint_design(cfg.recommendation_endpoint, recorded))
            order = prepare_order_menu(order, recorded)
        except ConfigError as exc:
            return None, str(exc)
        for key, value in order.design.items():
            if recorded.get(key) != value:
                return None, f"native order differs from the seed report at {key}"
        steps = [",".join(row) for row in order.orders]
        if scenario not in steps:
            return None, "the native order is unavailable for new collection"
        return replace(order, stage=stage), ""
    if scenario not in cfg.scenarios:
        return None, "fresh native collection requires a named scenario funnel and its buyer study"
    recorded = report.design
    cat = scenario_catalog(
        cfg,
        native,
        recorded["provider"],
        "bb",
        None,
        None,
        [scenario],
        None,
        frozen_surveys=recorded.get("survey_modules"),
        buyer_mode=recorded.get("buyer_mode", "adaptive"),
    )
    cat.design.update(endpoint_design(cfg.recommendation_endpoint, None))
    # A seed can contain other assignments. Match only the selected route's entries.
    for key, value in cat.design.items():
        if key == "scenario_ids":
            continue
        previous = recorded.get(key)
        if isinstance(value, dict) and isinstance(previous, dict):
            previous = {k: previous.get(k) for k in value}
        if value != previous:
            return None, f"native scenario differs from the seed report at {key}"
    if recorded.get("control_scenario"):
        cat.design["control_scenario"] = recorded["control_scenario"]
    return replace(cat, stage=stage), ""


async def acquire(
    catalog: OrderCatalog,
    cfg: BriefStudy,
    ledger: Ledger,
    number: int,
    remaining: Callable[[], float],
    price: float,
    echo: Callable[[str], None],
    *,
    scenario: str,
    fresh_seed: int | None = None,
    collect: bool = True,
    retry_closing: Json | None = None,
) -> Json | None:
    study = catalog.tree.study
    if fresh_seed is not None:
        experiment = study.cal.experiment.model_copy(update={"seed": fresh_seed})
        updated = study.cal.model_copy(update={"experiment": experiment})
        study = replace(study, calibration=replace(study.calibration, model=updated))
        catalog = replace(
            catalog,
            tree=replace(catalog.tree, study=study),
            design={**catalog.design, "seed": fresh_seed},
        )
    owned = cfg.model_copy(update={"name": study.cal.experiment.name, "budget": study.cal.budget})
    if not isinstance(catalog, ScenarioCatalog):
        from brao.calibration.dialogue_observations import observe

        index = catalog.orders.index(tuple(scenario.split(",")))
        row = await observe(
            study.calibration.path,
            catalog,
            ledger,
            number,
            index,
            owned,
            remaining,
            price,
            echo,
            collect=collect,
            include_partial=not collect,
        )
        if row is None:
            return None
        # Translate the receipt to the same chronological transcript as a saved order.
        # A skipped question is not a message. The terminal reference may reuse a reply.
        endpoint = catalog.endpoints[index]
        asked = []
        final = None
        for turn in row["turns"]:
            if not turn["answered"]:
                continue
            buyer_turn = study.buyer_turns[endpoint].at(turn["turn"] - 1)
            part = study.buyer_turns[buyer_turn]
            ending = turn.get("ending") or {}
            fallback = ending.get("kind") == "open" and part.fallback_modules
            asked.append(
                {
                    **turn,
                    "prompt": ending.get("question") or part.text,
                    "modules": list(part.fallback_modules if fallback else part.modules),
                    "mentioned": turn.get("mention"),
                }
            )
            if turn["turn"] == row["outcome_turn"]:
                final = len(asked)
        return {
            **row,
            "turns": asked,
            "outcome_turn": final,
            "end_reason": row.get("end_reason", "order_complete"),
        }
    return await observe_scenario(
        study.calibration.path,
        catalog,
        ledger,
        number,
        0,
        owned,
        remaining,
        price,
        echo,
        collect=collect,
        retry_closing=retry_closing,
    )


def native_input(
    number: int, receipt: Json, ledger: Ledger, buyer: Study, company: str, scores: dict[str, Json]
) -> NativeDialogue:
    keys = {t["run_key"]: t["answer_blob"] for t in receipt["turns"] if t.get("answer_blob")}
    with ledger.engine.connect() as conn:
        web = read_web_evidence(
            conn, ledger.blobs, VendorMatcher(buyer.pack.vendors), company, keys
        )
    texts = {digest: ledger.blobs.available_text(digest) for digest in keys.values()}
    return scenario_dialogue(number, receipt, web, texts, scores)
