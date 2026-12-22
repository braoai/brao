"""Matched dialogues on explicitly selected scenarios for BB/WB agreement or a page A/B test."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, create_engine

from brao.budget.guard import spent
from brao.calibration.agreement import CollectionInProgress, collection_lock
from brao.calibration.agreement_plan import save
from brao.calibration.branch_collection import collect_starts, measured_buyer_peak
from brao.calibration.brief_study import frozen_buyer_mode, load_briefs, paired_route_names
from brao.calibration.buyer_tree import Box, Tree
from brao.calibration.company import PageScreen, prepare_page_screen
from brao.calibration.company_check import bind_check_plan, load_check, read_check_plan
from brao.calibration.dialogue_observations import observe, price_plan, read_journal, stage_cost
from brao.calibration.dialogue_web import dialogue_web
from brao.calibration.levels import error_probability
from brao.calibration.order_catalog import OrderCatalog
from brao.calibration.paired_goal import (
    checks_after_each_pair,
    describe_plan,
    plan_forecast,
    primary_plan,
    receipt_event,
    verdict,
)
from brao.calibration.rank_metrics import shortlist_recommended
from brao.calibration.report_folder import publish_entry
from brao.calibration.report_labels import SEARCH_MODE_PAIR, SIMULATED_SEARCH, search_mode_label
from brao.calibration.routed_scenarios import (
    ScenarioCatalog,
    describe_routes,
    observe_scenario,
    scenario_catalog,
)
from brao.calibration.scenario_metrics import (
    agreement_checkpoints,
    paired_binary_changes,
    scenario_report,
)
from brao.category import buyer_selector
from brao.category.dialogues import BuyerTurn, mentioned_design
from brao.config.base import DEFAULT_CONFIDENCE
from brao.config.briefs import BriefStudy
from brao.config.hashing import canonical_json, harness_hash, sha256_hex
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError, ProvidersUnavailable
from brao.runners.blackbox.measure import branch_buyer_prices
from brao.runners.study import Study
from brao.runners.whitebox.forks import DialoguePage, control_exposures, page_coverage, target_reads
from brao.storage import open_storage, storage_paths
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger, shared_allowance
from brao.vendors.match import registry_hash
from brao.web.fetch import shared_robots_cache

Json = dict[str, Any]


@dataclass
class PairedCatalog(OrderCatalog):
    priority_routes: dict[str, ScenarioCatalog]


def selected_paths(
    cfg: BriefStudy, study: Study, scenarios: list[str] | None
) -> dict[str, BuyerTurn | None]:
    ends = {f"{t.brief}/{t.scenario}": t for t in study.buyer_turns.values() if t.final}
    named = paired_route_names(cfg)
    selections = scenarios or [f"{b.id}/{key}" for b in cfg.panels for key in b.schedules or {}]
    selected: dict[str, BuyerTurn | None] = {}
    for key in selections:
        if key in cfg.scenarios:
            key = "scenario:" + f"{cfg.control}/{key}"
        if key.startswith("scenario:"):
            short = key.removeprefix("scenario:")
            matches = sorted(k for k in named if k == short or k.split("/")[1] == short)
            if len(matches) != 1:
                raise ConfigError(
                    f"select a named assignment by BRIEF/ID: {', '.join(sorted(named))}"
                )
            selected[named[matches[0]]] = None
            continue
        if key.startswith(("path:", "node:")):
            raise ConfigError(
                "an observed path or pin is selected after replies; "
                "choose an assigned --scenario BRIEF/ID"
            )
        if key in named and (named[key] == key or key not in ends):
            selected[named[key]] = None
        elif key in ends:
            selected[key] = ends[key]
        else:
            available = ", ".join(sorted(ends.keys() | set(named.values())))
            raise ConfigError(f"unknown --scenario {key}. Available: {available}")
    if not selected:
        raise ConfigError("select a reviewed --scenario or an assigned scenario:NAME")
    return dict(sorted(selected.items()))


def paired_stage(
    kind: str, provider: str, scenarios: list[str], competitor: str | None = None
) -> str:
    scope = sorted(scenarios)
    if competitor:
        scope.append("competitor:" + competitor.casefold())
    return f"scenario-{kind}-{provider}-" + sha256_hex(canonical_json(scope))[:16]


def assignments(members: dict[str, Json], count: int, seed: int) -> list[Json]:
    """Visit each selected path once per cycle. Extending the schedule preserves its prefix."""
    rng = random.Random(seed)
    bag: list[str] = []
    draws = []
    for repeat in range(count):
        if not bag:
            bag = sorted(members)
            rng.shuffle(bag)
        endpoint = bag.pop()
        draws.append({"repeat": repeat, **members[endpoint]})
    return draws


def paired_catalog(
    cfg: BriefStudy,
    study: Study,
    provider: str,
    box: Box,
    selected: dict[str, BuyerTurn | None],
    buyer_mode: str,
    routing_study: Study,
    competitor: str | None,
) -> PairedCatalog:
    harness = study.cal.provider(provider)
    if not harness or provider not in cfg.providers or (box == "wb" and not harness.whitebox):
        raise ConfigError(f"no {box} harness configured for {provider}")
    if box == "wb" and study.cal.web.mode == "replay":
        raise ConfigError("buyer dialogues require a live or record white-box harness")
    reviewed = {key: t for key, t in selected.items() if t is not None}
    routes = {
        key: scenario_catalog(
            cfg,
            routing_study,
            provider,
            box,
            None,
            competitor,
            [key.removeprefix("scenario:")],
            None,
        )
        for key, turn in selected.items()
        if turn is None
    }
    endpoints = [t.id for t in reviewed.values()]
    briefs = {key.removeprefix("scenario:").partition("/")[0] for key in selected}
    # A matched draw follows one path. The adaptive buyer can assess its alternatives
    # among the reviewed paths selected for this comparison.
    tree = Tree.compile(study, endpoints, shared=buyer_mode == "adaptive")
    selector = cfg.roles(provider).buyer
    design = {
        "buyer_briefs": {b.id: b.text for b in cfg.panels if b.id in briefs},
        "scenario_templates": {
            path: [study.buyer_turns[t.at(i)].text for i in range(t.index + 1)]
            for path, t in reviewed.items()
        },
        **mentioned_design({t.id: t for t in reviewed.values()}),
        **({"priority_scenarios": {key: c.design for key, c in routes.items()}} if routes else {}),
        "harness_hash": harness_hash(
            study.calibration,
            study.category,
            provider=provider,
            harness=box,
            intents_hash=study.intents_hash,
        ),
        "registry_sha256": registry_hash(study.pack.vendors),
        "buyer_mode": buyer_mode,
        "selector": selector if buyer_mode == "adaptive" else None,
        "selector_max_tokens": cfg.selector_max_tokens if buyer_mode == "adaptive" else None,
        "selector_rule": sha256_hex(buyer_selector.RUBRIC + buyer_selector.COMPARISON_RULE)
        if buyer_mode == "adaptive"
        else None,
        "scenario_version": "1.6.1" if buyer_mode == "adaptive" else None,
    }
    orders = [tuple(k for group in t.requirement_groups for k in group) for t in reviewed.values()]
    return PairedCatalog(
        tree,
        orders,
        endpoints,
        ", ".join(sorted(briefs)),
        provider,
        box,
        buyer_mode,
        selector,
        "",
        design,
        None,
        routes,
    )


def page_branch(
    conn: Connection,
    control: Json,
    phase: str,
    screen: PageScreen,
    arm: str,
) -> tuple[DialoguePage | None, Json | None]:
    """Find the first observed read in dialogue order. A failed turn can leave exposure unknown."""
    turns = control["turns"]
    exposures = control_exposures(conn, [turn["run_key"] for turn in turns], valid_only=False)
    for i, turn in enumerate(turns):
        if turn["run_key"] not in exposures:
            break
        blob = exposures[turn["run_key"]]
        if blob is not None:
            edits = screen.variants[arm] if screen.variants else screen.original
            return DialoguePage(
                edits, True, turn["node"], blob, phase, tuple(t["node"] for t in turns[:i])
            ), None
    else:
        # A technical failure in routing can hide a later read. A final answer with
        # unreadable extraction still establishes that the completed path was unexposed.
        if turns and (control["outcome"] != "unknown" or control.get("outcome_run_key")):
            return None, {**control, "cost_usd": 0.0, "exposed": False, "shared_control": True}
    return None, {
        "outcome": "unknown",
        "exposed": None,
        "shared_control": False,
        "cost_usd": 0.0,
        "turns": [],
        "routing": [],
        "reason": "unknown control exposure",
    }


def paired_route_receipt(row: Json, order: int) -> Json:
    """Keep the original routing decisions and expose the paired endpoint and answer fields."""
    at = row["outcome_turn"]
    source = row["turns"][at - 1] if at else None
    value = source["recommended"] if source else None
    turns = [*row["turns"]]
    if "failed_turn" in row:
        turns.append(row["failed_turn"])
    return {
        **row,
        "order": order,
        "outcome": {True: "recommended", False: "not_recommended", None: "unknown"}[value],
        "outcome_run_key": source["run_key"] if source else None,
        "outcome_source": ("final_reply" if source["topic"] == "@decision" else "previous_reply")
        if source
        else None,
        "turns": [
            {
                **turn,
                "turn": i,
                "answered": bool(turn["answer_blob"]),
                "mention": turn["mentioned"],
                "extracted": turn["recommended"] is not None,
                **({"ending": row["ending"]} if turn["topic"] == "@decision" else {}),
            }
            for i, turn in enumerate(turns, 1)
        ],
    }


def hypothesis_coverage(
    conn: Connection,
    urls: list[str],
    arms: list[str],
    schedule: list[Json],
    observations: dict[tuple[int, str], Json],
) -> dict[str, Json]:
    keys = {turn["run_key"] for row in observations.values() for turn in row["turns"]}
    reads = target_reads(conn, sorted(keys))
    result = {}
    for arm in arms:
        dialogues = []
        for assignment in schedule:
            row = observations.get((assignment["repeat"], arm), {})
            seen = {url for turn in row.get("turns", []) for url in reads.get(turn["run_key"], ())}
            complete = bool(row.get("outcome_run_key") or row.get("outcome") == "pruned")
            dialogues.append((seen, complete))
        result[arm] = page_coverage(urls, dialogues)
    return result


def observed_funnel(
    schedule: list[Json],
    receipts: dict[tuple[int, str], Json],
) -> dict[str, dict[str, Json]]:
    """Descriptive counts include each saved arm of an interrupted pair."""
    rows: dict[str, dict[str, Json]] = {}
    for (repeat, arm), receipt in sorted(receipts.items()):
        scenario = schedule[repeat]["scenario"]
        row = rows.setdefault(scenario, {}).setdefault(
            arm,
            {
                "saved": 0,
                "known": 0,
                "recommended": 0,
                "unknown": 0,
                "dialogues_with_observed_mention": 0,
                "mention_unknown": 0,
                "turns": [],
            },
        )
        row["saved"] += 1
        row["unknown"] += receipt["outcome"] == "unknown"
        row["known"] += receipt["outcome"] != "unknown"
        row["recommended"] += receipt["outcome"] == "recommended"
        turns = receipt["turns"]
        if any(t["mention"] is True for t in turns):
            row["dialogues_with_observed_mention"] += 1
        elif not turns or any(not t["answered"] or t["mention"] is None for t in turns):
            row["mention_unknown"] += 1
        for turn in turns:
            while len(row["turns"]) < turn["turn"]:
                row["turns"].append(
                    {
                        "turn": len(row["turns"]) + 1,
                        "answers": 0,
                        "mention_known": 0,
                        "mentions": 0,
                        "valid_extractions": 0,
                        "recommended": 0,
                    }
                )
            counts = row["turns"][turn["turn"] - 1]
            counts["answers"] += turn["answered"]
            counts["mentions"] += turn["mention"] is True
            counts["mention_known"] += turn["answered"] and turn["mention"] is not None
            counts["valid_extractions"] += turn["extracted"]
            counts["recommended"] += shortlist_recommended(turn) is True
    return rows


def describe(report: Json, echo: Callable[[str], None], *, report_only: bool = False) -> None:
    d = report["design"]
    mode = SEARCH_MODE_PAIR if d["kind"] == "agreement" else SIMULATED_SEARCH
    echo(f"{d['kind']} | {d['company']} | {d['provider']} · {mode} | {', '.join(d['scenarios'])}")
    if pages := d.get("page", {}).get("pages"):
        echo(f"Testing {d['page']['hypothesis_id']} · {d['page']['hypothesis']}")
        for url in pages:
            echo(f"  {url}")
        if report["receipts"]:
            for arm, counts in report["page_coverage"].items():
                echo(
                    f"{arm} · {counts['any']}/{counts['assigned']} read any target URL, "
                    f"{counts['all']} read all, {counts['none']} read none, "
                    f"{counts['unknown']} unknown."
                )
                for url, hits in counts["by_url"].items():
                    echo(
                        f"  {hits['read']}/{counts['assigned']} read · "
                        f"{hits['unknown']} unknown · {url}"
                    )
    if plan := d.get("power_plan"):
        cost = report["power_cost"]
        echo(
            f"Fixed A/B plan · +{plan['mde_pp']:g} pp in final recommendations → "
            f"{plan['pairs']} independent pairs per contrast → "
            f"${cost['expected_total_usd']:.2f} expected for all arms."
        )
        echo(
            f"Assumed discordance {plan['discordance_pct']:g}% of all starts "
            f"({plan['gain_pct']:g}% gain, {plan['loss_pct']:g}% loss). "
            f"Power {plan['achieved_power_pct']:.2f}% at that effect "
            f"(target {plan['target_power_pct']:g}%, "
            f"two-sided alpha {plan['alpha']:.4g} per contrast), "
            "assuming stable rates and resolved paired changes."
        )
        echo(
            f"Cost uses one full-length original per start and full-length variant pricing "
            f"on the {plan['page_read_pct']:g}% of starts expected to read any target URL "
            f"(${cost['expected_usd_per_assignment']:.4f} per start). Actual spend depends on "
            "dialogue length and shared replies."
        )
        if plan["page_read_pct"] < 100:
            echo(
                f"If every start reads a target URL, the full-length forecast is "
                f"${report['estimated_usd']:.2f}."
            )
        if cost["expected_total_usd"] > d["budget_usd"]:
            echo("The forecast exceeds the stage ceiling. The fixed sample target stays in force.")
    if primary := report.get("primary_result"):
        echo(
            f"Primary outcome · {primary['metric']} at {primary['turn']} · {primary['method']} "
            f"{primary['goal']} · {primary['decision']}"
        )
    if d["kind"] == "agreement" and not primary:
        echo(
            f"{d['rmse_width_pp']:g} pp target for total RMSE interval width "
            f"at {100 * (1 - d['contrast_alpha']):g}% confidence."
        )
        if report.get("jobs") is not None and not report_only:
            echo(f"Up to {report['jobs']} matched pairs can run concurrently in this invocation.")
        if (
            report.get("recorded_complete_pairs", 0)
            > report["contrasts"]["bb vs wb"]["complete_pairs"]
        ):
            echo(
                f"Agreement uses the first {report['contrasts']['bb vs wb']['complete_pairs']} "
                f"pairs in the frozen order. The funnel includes all "
                f"{report['recorded_complete_pairs']} complete pairs and every saved partial pair."
            )
    if d["pairs"] is None:
        target = primary["goal"] if primary else "RMSE precision"
        stopping = (
            "Collect within the remaining budget"
            if primary and primary["goal"] == "precision" and primary["half_width_pp"] is None
            else f"Collect until {target} or budget"
        )
        echo(
            f"{stopping}. The current schedule holds "
            f"{len(report['assignments'])} pairs across {report['eligible_scenarios']} "
            f"selected scenarios. Full-length price of this schedule: "
            f"${report['estimated_usd']:.2f}."
        )
    elif not plan:
        echo(
            f"{len(report['assignments'])} matched assignments ({d['pairs']} pairs per scenario). "
            f"{report['eligible_scenarios']} selected "
            f"scenarios. Planned cost at full dialogue length: ${report['estimated_usd']:.2f}."
        )
    scope = "remaining for collection" if report_only else "available this invocation"
    echo(f"Stage ceiling ${d['budget_usd']:.2f}, {scope} ${report['available_usd']:.2f}.")
    if report["planned_coverage"] < report["eligible_scenarios"]:
        echo(
            f"The schedule covers {report['planned_coverage']} distinct scenarios. "
            "A point estimate needs observations in every selected scenario."
        )
    for name, count in report["planned_pairs_by_scenario"].items():
        echo(f"  {name} | {count} scheduled pairs")
        route = d["harnesses"][d["arms"][0]].get("priority_scenarios", {}).get(name)
        if route and report["status"] == "Preview":
            describe_routes(route, echo)

    def interval(bounds: list[float] | None, digits: int = 2) -> str:
        if bounds is None:
            return "undefined"
        return f"[{bounds[0]:.{digits}f}, {bounds[1]:.{digits}f}]"

    def point(value: float | None) -> str:
        return "insufficient data" if value is None else f"{value:.3g}"

    if report["observed_funnel"]:
        echo("Observed company results by scenario and arm, including partial pairs")
        for scenario, rows in report["observed_funnel"].items():
            for arm in d["arms"]:
                if arm in rows:
                    row = rows[arm]
                    unknown_mentions = row.get("mention_unknown", 0)
                    known_mentions = row["saved"] - unknown_mentions
                    echo(
                        f"  {scenario} / {search_mode_label(arm)}: recommended "
                        f"{row['recommended']}/{row['known']} known, "
                        f"{row['unknown']} unknown; observed mention in "
                        f"{row['dialogues_with_observed_mention']}/{known_mentions} "
                        f"known dialogues ({unknown_mentions} unknown)"
                    )
    for scope, issues in report.get("agreement_diagnostics", {}).items():
        for issue in issues:
            echo(
                f"{scope} / {search_mode_label(issue['arm'])} · {issue['stage']} · {issue['cause']}"
                f" · {issue['occurrences']} occurrences in {len(issue['pairs'])} pairs"
            )
    for label, result in report["contrasts"].items():
        if plan and report["status"] == "Preview" and not report["receipts"]:
            continue
        comparison = SEARCH_MODE_PAIR if label == "bb vs wb" else label
        echo(
            f"{comparison}: {result['complete_pairs']} complete pairs, "
            f"{result['sampled_scenarios']}/{result['selected_scenarios']} scenarios; "
            f"{result['confidence']:g}% intervals"
        )
        if "change_pp" in result:
            echo(
                f"  Recommendation change {point(result['change_pp'])} pp "
                f"{interval(result['change_interval_pp'])}; "
                f"target read in {result['exposed_pairs']} pairs, "
                f"{result['shared_pairs']} shared unexposed, "
                f"{result['unknown_exposure_pairs']} unknown."
            )
            if fixed := result.get("fixed_test"):
                verdict = fixed["status"]
                if "p_value_below" in fixed:
                    verdict = f"{fixed['decision']}, p<{fixed['p_value_below']:g}"
                elif fixed["p_value"] is not None:
                    verdict = f"{fixed['decision']}, p={fixed['p_value']:.4g}"
                echo(
                    f"  Fixed two-sided McNemar test · {verdict} "
                    f"({fixed['gains']} gains, {fixed['losses']} losses). "
                    "The change interval above is time-uniform."
                )
            if result["complete_pairs"] and (
                result["below_min_exposed"] or result["low_observed_exposure"]
            ):
                echo(
                    f"  Limited page exposure: {result['valid_exposed_pairs']} pairs have a read "
                    "and both outcomes. Evidence about the text after a read is limited."
                )
        else:
            ccc = interval(result["inter_ccc_interval"], 3)
            if result["inter_ccc_interval"] is not None:
                ccc = f"{point(result['inter_ccc'])} {ccc}"
            echo(
                f"  RMSE {point(result['rmse_pp'])}, "
                f"interval {interval(result['rmse_interval_pp'])} pp | inter-CCC {ccc}"
            )
            if result["inter_ccc_reason"]:
                echo("  " + result["inter_ccc_reason"])
            elif result["possibly_undefined"]:
                echo("  Flat underlying profiles are compatible with these data.")
    if report.get("precision_history"):
        echo(
            f"Complete {SEARCH_MODE_PAIR} pairs | scenarios seen | RMSE interval (pp) | width (pp) "
            "| inter-CCC interval"
        )
        for h in report["precision_history"]:
            echo(
                f"  {h['complete_pairs']} | "
                f"{h['sampled_scenarios']}/{report['eligible_scenarios']} "
                f"| {interval(h['rmse_interval_pp'])} | {h['rmse_width_pp']:.2f} "
                f"| {interval(h['inter_ccc_interval'], 3)}"
            )
    echo(f"{report['status']}. Booked ${report['spent_usd']:.2f}.")
    if report.get("report_folder"):
        echo(f"Report folder: {report['report_folder']}")
    elif report["report_file"]:
        echo(f"Checkpoint: {report['report_file']}")


async def run_scenario_pairs(
    buyer: Path,
    cfg: BriefStudy,
    study: Study,
    *,
    provider: str,
    scenarios: list[str] | None,
    competitor: str | None = None,
    buyer_mode: str | None = None,
    page: Path | None = None,
    fact: str | None = None,
    mode: str | None = None,
    jobs: int | None = None,
    goal: str | None = None,
    method: str | None = None,
    metric: str = "recommended",
    turn: str = "final",
    margin_pp: float | None = None,
    half_width_pp: float | None = None,
    until_precision: bool = False,
    confidence: float | None = None,
    pairs: int | None = None,
    mde_pp: float | None = None,
    discordance_pct: float | None = None,
    power: float | None = None,
    page_read_pct: float | None = None,
    budget_usd: float | None = None,
    dry_run: bool = False,
    report_only: bool = False,
    approve_usd: float | None = None,
    echo: Callable[[str], None] = print,
) -> Json:
    if dry_run and report_only:
        raise ConfigError("choose --dry-run or --report-only")
    if pairs is not None and pairs < 1:
        raise ConfigError("--pairs must be positive")
    if until_precision and pairs is not None:
        raise ConfigError("choose --pairs or --until-precision")
    if page and (until_precision or jobs is not None):
        raise ConfigError("--until-precision and --jobs require BB/WB agreement")
    if confidence is not None:
        error_probability(confidence)
    for label, value in [("--budget-usd", budget_usd), ("--approve-usd", approve_usd)]:
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ConfigError(f"{label} must be finite and nonnegative")
    selected = selected_paths(cfg, study, scenarios)
    power_options = {
        "mde_pp": mde_pp,
        "discordance_pct": discordance_pct,
        "target_power_pct": power,
        "page_read_pct": page_read_pct,
    }
    sizing = any(value is not None for value in power_options.values())
    if sizing and (not page or len(selected) != 1):
        raise ConfigError("fixed A/B power planning requires one assigned buyer scenario")
    if sizing and pairs is not None:
        raise ConfigError("choose a fixed power plan or an explicit --pairs count")
    members = {
        (turn.id if turn else path): {"scenario": path, "endpoint": turn.id if turn else path}
        for path, turn in selected.items()
    }
    has_priority = None in selected.values()
    if competitor and not has_priority:
        raise ConfigError("--competitor selects a brief-wide ending for a named priority scenario")
    # Mixed panels need a separate slot for every requirement even when a reviewed
    # schedule bundles several requirements into a single message.
    routing_study = (
        load_briefs(buyer, routing_templates=True)[1]
        if has_priority and any(selected.values())
        else study
    )
    limit = next((v for name, v in study.cal.design.concurrency.items() if name == provider), 1)
    if jobs is not None and not 1 <= jobs <= limit:
        raise ConfigError(f"--jobs must be between 1 and the configured provider limit {limit}")
    workers = jobs or 1
    screen = None
    default_alpha = error_probability(DEFAULT_CONFIDENCE)
    comparisons = 1
    default_pairs = cfg.max_rounds
    boxes: dict[str, Box] = {"bb": "bb", "wb": "wb"}
    kind = "agreement"
    if page:
        page_study = load_check(page)
        if page_study.config.target.vendor != cfg.company:
            raise ConfigError("the page and buyer study must select the same company")
        screen = prepare_page_screen(page_study, fact, fact is None, mode, confidence)
        if provider not in screen.names:
            raise ConfigError("the selected provider must be enabled in experiment.providers")
        default_pairs = page_study.config.measurement.repeats
        variants = list(screen.variants or {"variant": screen.original})
        boxes = dict.fromkeys(["original", *variants], "wb")
        if len(boxes) != len(variants) + 1:
            raise ConfigError("a page variant cannot be named original")
        default_alpha = screen.design.get(
            "familywise_alpha", page_study.config.experiment.familywise_alpha
        )
        comparisons = (screen.family["requested"] if screen.family else 1) * len(screen.names)
        study = replace(
            page_study.study,
            intents=study.intents,
            intents_hash=study.intents_hash,
            buyer_turns=study.buyer_turns,
            mention_target=study.mention_target,
            alias_version=study.alias_version,
        )
        routing_study = replace(
            study,
            intents=routing_study.intents,
            intents_hash=routing_study.intents_hash,
            buyer_turns=routing_study.buyer_turns,
        )
        cfg = cfg.model_copy(update={"name": study.cal.experiment.name, "budget": study.cal.budget})
        kind = "page"
    stage = paired_stage(kind, provider, list(selected), competitor)
    arms = list(boxes)
    cats: dict[str, PairedCatalog] = {}
    read_only = dry_run or report_only
    paths = storage_paths(study.calibration)
    if read_only:
        engine = (
            open_engine(paths.db, read_only=True)
            if paths.db.is_file()
            else create_engine("sqlite://")
        )
        if not paths.db.is_file():
            t.metadata.create_all(engine)
        blobs = BlobStore.local(paths.blobs)
    else:
        engine, blobs = open_storage(study.calibration)
    try:
        with ExitStack() as stack:
            collecting_elsewhere = False
            if not dry_run and paths.db.is_file():
                try:
                    stack.enter_context(collection_lock(study))
                except CollectionInProgress:
                    if not report_only:
                        raise
                    collecting_elsewhere = True
            with engine.connect() as conn:
                conn.exec_driver_sql("BEGIN")
                saved = read_check_plan(conn, cfg.name, stage)
                if report_only and not saved:
                    raise ConfigError("no saved paired study for these scenarios")
                old = saved["design"] if saved else {}
                saved_mode = frozen_buyer_mode(old.get("buyer_mode")) if saved else None
                routing = buyer_mode or saved_mode or cfg.buyer_mode or "adaptive"
                if has_priority:
                    if buyer_mode == "scripted":
                        raise ConfigError("named priority scenarios require an adaptive buyer")
                    if not any(selected.values()):
                        routing = "adaptive"
                rules = buyer_selector.endpoint_design(
                    cfg.recommendation_endpoint, old.get("endpoint") if saved else None
                )
                if routing == "adaptive" and any(selected.values()):
                    rules.update(
                        buyer_selector.followup_design(old.get("endpoint") if saved else None)
                    )
                for box in set(boxes.values()):
                    c = paired_catalog(
                        cfg, study, provider, box, selected, routing, routing_study, competitor
                    )
                    for i, arm in enumerate(arms):
                        if boxes[arm] == box:
                            phase = f"{stage}-arm-{i}"
                            cats[arm] = replace(
                                c,
                                stage=phase,
                                design={**c.design, **rules},
                                priority_routes={
                                    key: replace(
                                        route, stage=phase, design={**route.design, **rules}
                                    )
                                    for key, route in c.priority_routes.items()
                                },
                            )
                primary = old.get("paired_goal")
                if (
                    kind == "agreement"
                    and not saved
                    and len(selected) == 1
                    and pairs is not None
                    and not until_precision
                    and not goal
                    and not method
                ):
                    method = "fixed"
                if (
                    goal
                    or method
                    or metric != "recommended"
                    or turn != "final"
                    or margin_pp is not None
                    or half_width_pp is not None
                ):
                    primary = primary_plan(
                        kind,
                        goal or ("improvement" if screen else "equivalence"),
                        method or "sequential",
                        metric,
                        turn,
                        10
                        if margin_pp is None and not screen and goal != "precision"
                        else margin_pp,
                        half_width_pp,
                        cfg.report.hits_at,
                    )
                if primary and (len(arms) != 2 or len(selected) != 1 or until_precision or sizing):
                    raise ConfigError(
                        "a paired goal requires one scenario and one contrast; "
                        "use power or RMSE separately"
                    )
                n = (
                    None
                    if until_precision
                    or (
                        primary
                        and primary["method"] == "sequential"
                        and pairs is None
                        and not old.get("pairs")
                    )
                    else pairs
                    if pairs is not None
                    else old.get("pairs", default_pairs)
                )
                alpha = (
                    error_probability(confidence) / comparisons
                    if confidence is not None
                    else old.get("contrast_alpha", default_alpha / comparisons)
                )
                power_plan = old.get("power_plan")
                if power_plan:
                    if pairs is not None or any(
                        value is not None and value != power_plan[key]
                        for key, value in power_options.items()
                    ):
                        raise ConfigError("use a new study name to change the frozen A/B plan")
                elif sizing:
                    if saved:
                        raise ConfigError("plan fixed A/B power before collection in a fresh study")
                    if mde_pp is None or discordance_pct is None:
                        raise ConfigError(
                            "fixed A/B planning requires both --mde-pp and --discordance-pct"
                        )
                    from brao.calibration.page_power import fixed_page_plan

                    power_plan = fixed_page_plan(
                        mde_pp,
                        discordance_pct,
                        80 if power is None else power,
                        100 if page_read_pct is None else page_read_pct,
                        alpha,
                    )
                if power_plan:
                    n = power_plan["pairs"]
                budget = (
                    budget_usd
                    if budget_usd is not None
                    else old.get("budget_usd", cfg.budget.usd_total)
                )
                seed = study.cal.experiment.seed
                design = {
                    "version": "matched-scenario-dialogues-v1",
                    **study.mention_design,
                    "kind": kind,
                    "company": cfg.company,
                    "scenarios": list(selected),
                    "buyer_mode": routing,
                    **(
                        {
                            "buyer_modes_by_scenario": {
                                key: "adaptive" if turn is None else routing
                                for key, turn in selected.items()
                            }
                        }
                        if has_priority
                        else {}
                    ),
                    "provider": provider,
                    "arms": arms,
                    "seed": seed,
                    "pairs": n,
                    "budget_usd": budget,
                    "contrast_alpha": alpha,
                    "endpoint": rules,
                    "harnesses": {a: cats[a].design for a in arms},
                    "rmse_width_pp": None if screen else study.cal.design.agreement.rmse_width_pp,
                    "primary": "company recommended at any rank per assigned dialogue",
                    **({"paired_goal": primary} if primary else {}),
                }
                if screen:
                    design["page"] = {
                        **screen.design,
                        "primary": design["primary"],
                        "effect_interval": "paired gain/loss mixture confidence sequences",
                    }
                if power_plan:
                    design["power_plan"] = power_plan
                if saved and old != design:
                    raise ConfigError(
                        "scenario study differs from the frozen plan; use a new study name"
                    )
                pair_cap = n * len(selected) if n is not None else None
                initial_pairs = pair_cap or len(selected)
                schedule = (
                    saved["assignments"] if saved else assignments(members, initial_pairs, seed)
                )
                prices = saved["prices"] if saved else {}
                if not saved:
                    for arm, c in cats.items():
                        by_path = {
                            key: price_plan(cfg, route.tree.study, conn, route)
                            for key, route in c.priority_routes.items()
                        }
                        prices[arm] = price_plan(cfg, study, conn, c) if c.endpoints else {}
                        if by_path:
                            prices[arm]["priority_scenarios"] = by_path
                entries, _, _ = read_journal(conn, cfg.name, stage)
                peak = (
                    measured_buyer_peak(
                        conn,
                        cfg.name,
                        cats["bb"].stage,
                        provider,
                        cats["bb"].design["harness_hash"],
                    )
                    if "bb" in cats and not read_only
                    else None
                )
                initial = spent(conn, cfg.name)
                if initial.unpriced:
                    raise ConfigError("study contains unpriced charges")
                initial_cost = sum(stage_cost(conn, cfg.name, c.stage) for c in cats.values())
            observations = {(i // len(arms), arms[i % len(arms)]): v for i, v in entries.items()}
            arm_estimates = {
                end: {
                    arm: prices[arm]["priority_scenarios"][end]["estimated_start_usd"]
                    if end in c.priority_routes
                    else len(c.tree.paths[end]) * prices[arm]["answer_usd"]
                    + (len(c.tree.paths[end]) - 1) * prices[arm]["selector_usd"]
                    for arm, c in cats.items()
                }
                for end in members
            }
            estimates = {end: sum(quoted.values()) for end, quoted in arm_estimates.items()}
            invocation = cfg.budget.confirm_above_usd if approve_usd is None else approve_usd

            def current_cost(repeat: int | None = None) -> float:
                return sum(stage_cost(engine, cfg.name, c.stage, repeat) for c in cats.values())

            def remaining() -> float:
                paid = spent(engine, cfg.name)
                cap = cfg.budget.usd_per_provider
                return max(
                    0,
                    min(
                        budget - current_cost(),
                        cfg.budget.usd_total - paid.total,
                        invocation - (paid.total - initial.total),
                        cap - paid.by_provider.get(provider, 0) if cap is not None else math.inf,
                    ),
                )

            def scores(arm: str, prefix: int | None = None) -> Json:
                result = scenario_report(
                    members,
                    schedule if prefix is None else schedule[:prefix],
                    observations,
                    (arms[0], arm),
                    alpha=alpha,
                    page=screen is not None,
                )
                if screen:
                    if power_plan:
                        from brao.calibration.page_power import fixed_page_result

                        result["fixed_test"] = fixed_page_result(power_plan, result["scenarios"][0])
                    known = result["exposed_pairs"] + result["shared_pairs"]
                    rate = result["exposed_pairs"] / known if known else None
                    result["observed_exposure_rate"] = rate
                    result["below_min_exposed"] = (
                        result["valid_exposed_pairs"] < screen.design["min_exposed"]
                    )
                    result["low_observed_exposure"] = (
                        rate < screen.design["low_exposure_threshold"] if rate is not None else None
                    )
                return result

            prefix = 0
            precision_at: int | None = None

            def primary_result(end: int) -> Json:
                assert primary is not None
                values = []
                shared_unknown = 0
                for draw in schedule[:end]:
                    first, second = (observations[draw["repeat"], a] for a in arms)
                    pair = (receipt_event(first, primary), receipt_event(second, primary))
                    values.append(pair)
                    shared_unknown += int(
                        pair == (None, None) and bool(second.get("shared_control"))
                    )
                change = paired_binary_changes(values, alpha, shared_unknown=shared_unknown)
                decision = verdict(primary, change)
                if primary["method"] == "fixed" and end != pair_cap:
                    decision = "Fixed sample pending"
                return {**primary, **change, "decision": decision}

            def advance_prefix() -> None:
                # Check every completed scheduled prefix, regardless of worker finish order.
                nonlocal prefix, precision_at
                while prefix < len(schedule) and all((prefix, a) in observations for a in arms):
                    prefix += 1
                    if primary:
                        if (
                            precision_at is None
                            and checks_after_each_pair(primary)
                            and primary_result(prefix)["decision"] != "Inconclusive"
                        ):
                            precision_at = prefix
                        continue
                    if screen or precision_at is not None:
                        continue
                    result = scores(arms[1], prefix)
                    lo, hi = result["rmse_interval_pp"]
                    if (
                        result["sampled_scenarios"] == result["selected_scenarios"]
                        and hi - lo <= design["rmse_width_pp"]
                    ):
                        precision_at = prefix

            def extend_schedule(minimum: int) -> None:
                size = len(schedule)
                expanded = assignments(members, max(2 * size, minimum), seed)
                if expanded[:size] != schedule:
                    raise ConfigError("the assignment generator differs from the saved prefix")
                with engine.begin() as conn:
                    conn.execute(
                        t.check_plans.update()
                        .where(
                            t.check_plans.c.experiment == cfg.name,
                            t.check_plans.c.stage == stage,
                        )
                        .values(plan={"design": design, "assignments": expanded, "prices": prices})
                    )
                schedule.extend(expanded[size:])

            stop = None
            error = None
            advance_prefix()
            if not read_only:
                adaptive = has_priority or cats[arms[0]].mode == "adaptive"
                if adaptive:
                    buyer_selector.runtime()
                bind_check_plan(
                    study,
                    stage,
                    {"design": design, "assignments": schedule, "prices": prices},
                    save=True,
                )
                with shared_allowance(remaining), branch_buyer_prices(peak), shared_robots_cache():
                    async with (
                        Ledger(engine, blobs, study.pricing) as ledger,
                        buyer_selector.local_session(adaptive and workers == 1 and remaining() > 0),
                    ):

                        async def collect_pair(r: int, _index: int, _funded: bool) -> Json | None:
                            nonlocal stop
                            end = schedule[r]["endpoint"]
                            pair_cost = current_cost(r) if n is None else None
                            for i, arm in enumerate(arms):
                                if (r, arm) in observations:
                                    continue
                                c = cats[arm]
                                treatment = None
                                receipt = None
                                if screen:
                                    if i == 0:
                                        treatment = DialoguePage(screen.original)
                                    else:
                                        with engine.connect() as conn:
                                            treatment, receipt = page_branch(
                                                conn,
                                                observations[r, arms[0]],
                                                cats[arms[0]].stage,
                                                screen,
                                                arm,
                                            )
                                if receipt is None:
                                    funded = remaining() > 0
                                    if route := c.priority_routes.get(end):
                                        row = await observe_scenario(
                                            buyer,
                                            route,
                                            ledger,
                                            r,
                                            0,
                                            cfg,
                                            remaining,
                                            prices[arm]["priority_scenarios"][end]["answer_usd"],
                                            echo,
                                            collect=funded,
                                            page=treatment,
                                        )
                                        receipt = (
                                            paired_route_receipt(row, list(members).index(end))
                                            if row
                                            else None
                                        )
                                    else:
                                        receipt = await observe(
                                            buyer,
                                            c,
                                            ledger,
                                            r,
                                            c.endpoints.index(end),
                                            cfg,
                                            remaining,
                                            prices[arm]["answer_usd"],
                                            echo,
                                            collect=funded,
                                            page=treatment,
                                        )
                                    if receipt is None:
                                        stop = (
                                            "Retryable dialogue step pending"
                                            if funded
                                            else "Budget or invocation ceiling reached"
                                        )
                                        return None
                                    if treatment and treatment.treated:
                                        receipt.update(exposed=True, shared_control=False)
                                # The first arm survives interruption or failure of its partner.
                                with engine.begin() as conn:
                                    conn.execute(
                                        t.dialogue_starts.insert().values(
                                            experiment=cfg.name,
                                            stage=stage,
                                            start=r * len(arms) + i,
                                            observation=receipt,
                                        )
                                    )
                                observations[r, arm] = receipt
                            if (
                                pair_cost is not None
                                and all(observations[r, a]["outcome"] == "unknown" for a in arms)
                                and current_cost(r) == pair_cost
                            ):
                                stop = (
                                    "Both dialogue outcomes unknown without a new charge. "
                                    "Check availability before resuming."
                                )
                                return None
                            return observations[r, arms[-1]]

                        while precision_at is None and not stop:
                            if n is None and prefix + workers > len(schedule) and remaining() > 0:
                                extend_schedule(prefix + workers)
                            if prefix == len(schedule):
                                break
                            # Bound paid work ahead of the earliest unanswered pair.
                            wave = [
                                (r, r)
                                for r in range(prefix, min(prefix + workers, len(schedule)))
                                if any((r, a) not in observations for a in arms)
                            ]
                            try:
                                await collect_starts(
                                    wave,
                                    workers,
                                    adaptive and workers > 1,
                                    remaining,
                                    collect_pair,
                                    lambda *_: None,
                                )
                            except (
                                BudgetCapReached,
                                CheckpointRequired,
                                ProvidersUnavailable,
                            ) as exc:
                                stop, error = str(exc), exc
                            advance_prefix()
            counts = Counter(row["scenario"] for row in schedule)
            contrasts = {f"{arms[0]} vs {arm}": scores(arm, precision_at) for arm in arms[1:]}
            status = (
                (primary_result(precision_at)["decision"] if primary else "RMSE precision reached")
                if precision_at is not None
                else "Assignment limit reached"
                if pair_cap is not None and len(observations) == len(arms) * pair_cap
                else "Budget or invocation ceiling reached"
                if not read_only and not stop and remaining() <= 0
                else stop or ("Preview" if dry_run else "Collection incomplete")
            )
            filename = stage + ".json"
            report_path = study.calibration.resolve(study.cal.report.out) / filename
            current_report = False
            stored: Json = {}
            if report_only and collecting_elsewhere:
                status = "Collection in progress"
            elif report_only and report_path.is_file():
                try:
                    stored = json.loads(report_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    stored = {}
                current_report = (
                    stored.get("design") == design
                    and len(stored.get("receipts", [])) == len(observations)
                    and stored.get("spent_usd") == initial_cost
                )
                if current_report:
                    status = stored["status"]
            write_report = not read_only or (
                report_only and not collecting_elsewhere and not current_report
            )
            report = {
                "design": design,
                "assignments": schedule,
                "prices": prices,
                "planned_pairs_by_scenario": {key: counts[key] for key in selected},
                "eligible_scenarios": len(selected),
                "planned_coverage": len({d["endpoint"] for d in schedule}),
                "available_usd": max(
                    0.0,
                    min(
                        math.inf if report_only else invocation,
                        budget - initial_cost,
                        cfg.budget.usd_total - initial.total,
                        cfg.budget.usd_per_provider - initial.by_provider.get(provider, 0)
                        if cfg.budget.usd_per_provider is not None
                        else math.inf,
                    ),
                )
                if read_only
                else remaining(),
                "estimated_usd": sum(estimates[d["endpoint"]] for d in schedule),
                "spent_usd": initial_cost if read_only else current_cost(),
                "status": status,
                "receipts": [
                    {"repeat": r, "arm": a, **v} for (r, a), v in sorted(observations.items())
                ],
                "observed_funnel": observed_funnel(schedule, observations),
                "contrasts": contrasts,
                "report_file": str(report_path) if write_report or current_report else None,
            }
            if primary:
                report["primary_result"] = primary_result(precision_at or prefix)
                report["forecast"] = plan_forecast(
                    primary,
                    alpha,
                    next(iter(estimates.values())),
                    report["available_usd"],
                    pair_cap,
                )
                if dry_run:
                    echo(describe_plan(primary, report["forecast"]))
            if power_plan:
                arm_costs = next(iter(arm_estimates.values()))
                read_probability = power_plan["page_read_pct"] / 100
                expected = arm_costs["original"] + read_probability * sum(
                    arm_costs[arm] for arm in arms[1:]
                )
                report["power_cost"] = {
                    "full_length_usd_by_arm": arm_costs,
                    "expected_usd_per_assignment": expected,
                    "expected_total_usd": power_plan["pairs"] * expected,
                }
            if not screen:
                report["jobs"] = stored.get("jobs") if report_only else workers
                report["recorded_complete_pairs"] = sum(
                    all((d["repeat"], a) in observations for a in arms) for d in schedule
                )
                report["precision_stop_pairs"] = precision_at
                report["precision_history"] = agreement_checkpoints(
                    members,
                    schedule,
                    observations,
                    contrasts["bb vs wb"],
                    alpha=alpha,
                    pair_cap=pair_cap,
                )
            if screen and "pages" in screen.design:
                with engine.connect() as reader:
                    report["page_coverage"] = hypothesis_coverage(
                        reader, list(screen.design["pages"]), arms, schedule, observations
                    )
            if not dry_run and (observations or (not screen and (report_only or stop))):
                with engine.connect() as reader:
                    reader.exec_driver_sql("BEGIN")
                    rendered = dialogue_web(
                        reader,
                        blobs,
                        report,
                        cats,
                        report_path.parent,
                        stage,
                        render=not collecting_elsewhere,
                    )
                if current_report:
                    write_report = (
                        stored.get("web_evidence") != report["web_evidence"]
                        or stored.get("page_coverage") != report.get("page_coverage")
                        or stored.get("agreement_collection") != report.get("agreement_collection")
                        or (
                            stored.get("agreement_diagnostics")
                            != report.get("agreement_diagnostics")
                        )
                    )
                if rendered:
                    route = (
                        ("ab", screen.design.get("hypothesis_id", cfg.name))
                        if screen
                        else ("agreement", "whitebox")
                    )
                    report["report_folder"] = str(publish_entry(report_path.parent / stage, *route))
            if write_report:
                save(study, filename, report)
            if dry_run:
                echo(
                    study.cal.model_summary(
                        provider, whitebox=True, buyer_roles=cfg.roles(provider)
                    )
                )
            describe(report, echo, report_only=report_only)
            if error and precision_at is None:
                raise error
            return report
    finally:
        engine.dispose()
