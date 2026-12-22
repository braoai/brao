"""USD forecast for cumulative paired BB/WB collection on the frozen panel."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from sqlalchemy import Connection, Engine, select

from brao.budget.guard import mean_run_usd, spent
from brao.budget.pricing import Usage
from brao.calibration.levels import confidence_fields
from brao.calibration.report_labels import SEARCH_MODE_PAIR, search_mode_label
from brao.calibration.requirement_order import order_rotation
from brao.config.calibration import Provider, extractor_provider
from brao.config.hashing import Harness, harness_hash
from brao.errors import ConfigError
from brao.runners.blackbox.measure import PRIOR_EXTRACTION_TOKENS, prior_usage
from brao.runners.jobs import select_intents
from brao.runners.study import Study
from brao.storage import schema as t
from brao.vendors.match import registry_hash

PHASE = "agreement"
METHOD = "fixed-panel-rmse-v1"


def whitebox_prior(study: Study, provider: Provider) -> list[Usage]:
    wb = provider.whitebox
    assert wb is not None
    ext = extractor_provider(study.cal, provider.name)
    usage = [
        Usage("llm", provider.name, provider.model, 24000, 4500),
        Usage("llm", ext.name, ext.model, *PRIOR_EXTRACTION_TOKENS),
    ]
    if study.cal.web.mode != "replay":
        usage.append(Usage("search_api", provider.name, wb.search, units=3))
    return usage


def panel_design(
    study: Study,
    selected: Sequence[str] | None,
    case_ids: Sequence[str] | None = None,
    *,
    confidence: float | None = None,
    frozen_design: dict[str, Any] | None = None,
) -> dict[str, Any]:
    names = sorted(
        set(
            selected
            if selected is not None
            else [p.name for p in study.cal.providers if p.whitebox]
        )
    )
    if not names:
        raise ConfigError("agreement requires at least one provider with both BB and WB")
    if study.cal.web.mode == "replay":
        raise ConfigError("paired agreement requires live or record web mode")
    cases = select_intents(study.intents, ids=case_ids)
    lengths = {len(i.texts) for i in cases}
    if len(lengths) != 1 or 0 in lengths:
        raise ConfigError("agreement needs a nonempty fixed panel with equal formulation counts")
    hashes: dict[str, dict[str, str]] = {}
    arms: tuple[Harness, ...] = ("bb", "wb")
    for name in names:
        p = study.cal.provider(name)
        if p is None or p.whitebox is None:
            raise ConfigError(f"{name} needs both a black box and a white box")
        hashes[name] = {
            arm: harness_hash(
                study.calibration,
                study.category,
                provider=name,
                harness=arm,
                intents_hash=study.intents_hash,
            )
            for arm in arms
        }
    return {
        **confidence_fields(confidence, frozen_design),
        "method": METHOD,
        "experiment": study.cal.experiment.name,
        "providers": names,
        "hashes": hashes,
        "intents_sha256": study.intents_hash,
        "cases": len(cases),
        **({"case_ids": [i.id for i in cases]} if case_ids is not None else {}),
        "formulations": lengths.pop(),
        "registry_sha256": registry_hash(study.pack.vendors),
        "k": study.cat.answer.k,
        "seed": study.cal.experiment.seed,
        **study.cal.design.agreement.model_dump(),
        "usd_total": study.cal.budget.usd_total,
        "usd_per_provider": study.cal.budget.usd_per_provider,
    }


def schedule(cap: int, step: int) -> list[int]:
    if cap < 1:
        return []
    return [*range(step, cap, step), cap]


def affordable_rounds(
    rates: dict[str, Decimal], remaining: Decimal, balances: dict[str, Decimal]
) -> dict[str, int]:
    """Advance active providers equally; retire a capped provider before redistributing."""
    rounds = dict.fromkeys(rates, 0)
    active = dict(rates)
    while active and (price := sum(active.values())) > 0:
        increment = int(remaining // price)
        for name, rate in active.items():
            if name in balances and rate:
                increment = min(increment, max(0, int(balances[name] // rate) - rounds[name]))
        for name in active:
            rounds[name] += increment
        remaining -= increment * price
        available = {
            p: r
            for p, r in active.items()
            if p not in balances or (rounds[p] + 1) * r <= balances[p]
        }
        if len(available) == len(active):
            break
        active = available
    return rounds


def forecast(study: Study, engine: Engine | Connection, design: dict[str, Any]) -> dict[str, Any]:
    paid = spent(engine, study.cal.experiment.name)
    remaining = max(Decimal(0), Decimal(str(design["usd_total"])) - Decimal(str(paid.total)))
    costs: dict[str, Any] = {}
    rates: dict[str, Decimal] = {}
    reasons = ["ledger contains unpriced charges"] if paid.unpriced else []
    for name in design["providers"]:
        p = study.cal.provider(name)
        assert p is not None
        ext = extractor_provider(study.cal, name)
        costs[name] = {}
        arms = design.get("boxes", {"bb": "bb", "wb": "wb"})
        for arm, box in arms.items():
            usage = (
                [*prior_usage(p), Usage("llm", ext.name, ext.model, *PRIOR_EXTRACTION_TOKENS)]
                if box == "bb"
                else whitebox_prior(study, p)
            )
            mean, count = mean_run_usd(
                engine,
                name,
                box,
                p.model,
                harness_hash=design.get("smoke_hashes", design["hashes"])[name][box],
                experiment=study.cal.experiment.name,
                phase=("smoke", f"smoke-{name}-{box}", f"smoke-{name}-both"),
                extracted_only=True,
            )
            prices = [study.pricing.cost(u) for u in usage]
            per = (
                mean
                if count
                else (None if None in prices else sum(v for v in prices if v is not None))
            )
            costs[name][arm] = {
                "answer_usd": per,
                "source": "measured smoke" if count else "pricing prior",
                "smoke_runs": count,
            }
            if per is None:
                reasons.append(f"{name}/{arm} has no complete price")
        if all(row["answer_usd"] is not None for row in costs[name].values()):
            rates[name] = sum(
                (
                    Decimal(str(row["answer_usd"]))
                    * design.get("turn_counts", {}).get(
                        arm, design.get("turns_per_arm", design["cases"])
                    )
                    * design["formulations"]
                    + Decimal(str(design.get("selector_prior_usd", {}).get(name, 0)))
                    * design.get("selector_counts", {}).get(arm, 0)
                )
                for arm, row in costs[name].items()
            )
    full = sum(rates.values(), Decimal(0))
    caps = dict.fromkeys(design["providers"], 0)
    if not reasons and full > 0:
        balances = {}
        if design["usd_per_provider"] is not None:
            balances = {
                p: Decimal(str(design["usd_per_provider"]))
                - Decimal(str(paid.by_provider.get(p, 0)))
                for p in rates
            }
        caps = affordable_rounds(rates, remaining, balances)
    elif not reasons:
        reasons.append("a zero estimated price cannot determine a finite round limit")
    if "max_rounds" in design:
        caps = {name: min(n, design["max_rounds"]) for name, n in caps.items()}
    cap = min(caps.values())
    step = (
        max(1, (max(caps.values()) + 3) // 4)
        if not design["checkpoint_usd"] or not full
        else max(1, int(Decimal(str(design["checkpoint_usd"])) // full))
    )
    per_provider = {p: schedule(n, step) for p, n in caps.items()}
    return {
        "design": design,
        "spent_usd": paid.total,
        "remaining_usd": float(remaining),
        "arm_prices": costs,
        "round_usd_by_provider": {p: float(v) for p, v in rates.items()},
        "round_usd": None if reasons else float(full),
        "round_cap": cap,
        "round_cap_by_provider": caps,
        "checkpoints_by_provider": per_provider,
        "checkpoints": sorted({n for points in per_provider.values() for n in points}),
        "unavailable": reasons,
    }


def frozen(engine: Engine, experiment: str) -> dict[str, Any] | None:
    with engine.connect() as conn:
        return conn.execute(
            select(t.agreement_plans.c.plan).where(t.agreement_plans.c.experiment == experiment)
        ).scalar_one_or_none()


def describe_dialogue(
    study: Study, endpoint: str, prompts: Sequence[str], *, show_path: bool
) -> str:
    """Use the same path labels and buyer wording for both order previews."""
    turn = study.buyer_turns.get(endpoint)
    path_id = endpoint.rsplit("/", 1)[0] if show_path else endpoint
    title = f"{turn.label} ({path_id})" if turn and turn.label else path_id
    messages = list(prompts)
    if turn and turn.mentioned_comparison:
        policy = turn.mentioned_comparison
        fallback = messages[-1] if policy.fallback == "decision" else "stop"
        messages[-1] = f"{policy.question} [empty pool: {fallback}]"
    return f"  {title}: " + " → ".join(messages)


def describe(
    plan: dict[str, Any],
    echo: Callable[[str], None],
    study: Study,
) -> None:
    d = plan["design"]
    focus = d.get("list_order")
    measure = (
        "List-order" if focus else "Visibility" if len(d.get("boxes", {})) == 1 else "Agreement"
    )
    echo(f"{measure} confidence: {d.get('confidence', 95):g}%.")
    if "turns_per_arm" in d:
        if "boxes" in d:
            assignments = ", ".join(
                f"{d['modes'][arm]} · {search_mode_label(box)}" for arm, box in d["boxes"].items()
            )
            echo(f"Buyer and search modes: {assignments}.")
            if focus:
                count = len(order_rotation(d)[focus["brief"]]["orders"])
                echo(
                    f"Item order within {focus['clause']} on {focus['brief']}/{focus['scenario']}. "
                    f"{focus['blocks']} balanced block(s) of {count} native dialogues. "
                    "All other messages are fixed."
                )
            elif d.get("order_assignment"):
                echo(
                    "Requirement order: one reviewed order per brief per main round, "
                    "randomized in balanced blocks and shared across arms, depths and endings."
                )
            echo(
                f"Dialogue forecast: provider replies {d['turn_counts']}, "
                f"selector calls {d['selector_counts']} per round."
            )
            echo(f"  Target: {d['company_vendor']}. Endpoint: reached and recommended at any rank.")
        else:
            echo(f"Paired company study: {d['cases']} final scenarios, {SEARCH_MODE_PAIR}.")
            echo(
                f"  Target: {d['company_vendor']}. "
                f"{d['turns_per_arm']} buyer turns per arm per round."
            )
            echo("  Final outcome: company recommended at any position in the final reply.")
        for brief, policy in d.get("mentioned_comparisons", {}).items():
            gate = policy["conditions"]
            alt = gate["alternatives"]
            fallback = (
                "end on the previous reply"
                if policy.get("fallback") == "stop"
                else "use the original open question"
            )
            echo(
                f"  Closing conditions: {policy['company']} {gate['company']}, "
                f"at least {alt['min']} distinct {alt['status']} rival(s)"
                + (f", groups: {alt['groups']}" if "groups" in alt else "")
                + "".join(f", {name} {status}" for name, status in gate["vendors"].items())
                + f". If unmet, {fallback}."
            )
            echo(
                f"  {brief}: compare {policy['company']} with up to {policy['count']} "
                "alternatives already discussed in this dialogue. "
                f"Priority: {', '.join(policy['priority']) or 'none'}. "
                "Fill remaining places by seeded draw. "
                f"Comparison wording: {policy['question']}"
            )
        if branches := d.get("competitor_branches"):
            for brief_id in d["briefs"]:
                rivals = dict.fromkeys(
                    b["competitor"] for key, b in branches.items() if key.split("/")[0] == brief_id
                )
                if rivals:
                    scope = (
                        " Included in the selected agreement panel."
                        if d.get("collection") == "agreement"
                        else ""
                        if d.get("collection")
                        else " Reported separately from primary agreement."
                    )
                    echo(f"  {brief_id} pairwise comparisons: {', '.join(rivals)}.{scope}")
        for endpoint, conversation in d["dialogues"].items():
            messages = [t["text"] for t in conversation]
            echo(describe_dialogue(study, endpoint, messages, show_path=bool(d.get("collection"))))
    else:
        echo(
            f"Paired agreement: {d['cases']} cases × {d['formulations']} formulations, "
            f"{SEARCH_MODE_PAIR}."
        )
    for name, arms in plan["arm_prices"].items():
        for arm, row in arms.items():
            amount = "unknown" if row["answer_usd"] is None else f"${row['answer_usd']:.4f}"
            echo(
                f"  {name}/{search_mode_label(arm)}: {amount} per answer ({row['source']}, "
                f"{row['smoke_runs']} smoke runs)"
            )
        if "selectors" in d and any(d["selector_counts"].values()):
            echo(
                f"  {name} selector: {d['selectors'][name]}, "
                f"up to {d['selector_max_tokens']} output tokens, "
                f"${d['selector_prior_usd'][name]:.4f} per decision at planning prices."
            )
        if "selectors" in d and d.get("tolerance_pp") is not None:
            echo(f"  Largest acceptable RMSE: {d['tolerance_pp']:g} pp.")
        if "boxes" not in d and any(
            path.split("/")[1] in {"comparison", "comparison_1", "comparison_2", "comparison_3"}
            for path in d.get("dialogues", {})
        ):
            prices = [a["answer_usd"] for a in arms.values()]
            if None not in prices:
                echo(
                    f"  {name}: each two-turn competitor comparison adds "
                    f"${2 * sum(prices):.4f} per round across both arms."
                )
    cost = plan["round_usd"]
    echo(
        f"  Remaining at planning: ${plan['remaining_usd']:.2f}; shared round: "
        + (f"${cost:.4f}" if cost is not None else "unknown")
    )
    if cost is not None:
        total = sum(
            rate * plan["round_cap_by_provider"][name]
            for name, rate in plan["round_usd_by_provider"].items()
        )
        echo(f"  Forecast through every funded checkpoint: ${total:.2f} at planning prices.")
    for name, points in plan["checkpoints_by_provider"].items():
        echo(
            f"  {name}: {plan['round_cap_by_provider'][name]} estimated rounds; "
            f"checkpoints: {points}"
        )
        if focus:
            count = len(order_rotation(d)[focus["brief"]]["orders"])
            price = plan["round_usd_by_provider"].get(name)
            if price is not None:
                echo(f"  {name}: estimated full block ${count * price:.2f}.")
    for reason in plan["unavailable"]:
        echo(f"  Unavailable: {reason}")


def save(study: Study, filename: str, document: dict[str, Any]) -> None:
    out = study.calibration.resolve(study.cal.report.out) / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(document, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(out)


def after_smoke(
    study: Study, engine: Engine, names: Sequence[str] | None, echo: Callable[[str], None]
) -> None:
    providers = [
        p.name for p in study.cal.providers if p.whitebox and (not names or p.name in names)
    ]
    if not providers or study.cal.web.mode == "replay":
        return
    locked = frozen(engine, study.cal.experiment.name)
    if locked:
        echo("Agreement forecast uses the previously frozen case selection and checkpoints.")
        describe(locked, echo, study)
        save(study, "agreement_forecast.json", locked)
        return
    try:
        design = panel_design(study, providers)
    except ConfigError as exc:
        echo(f"Paired agreement unavailable: {exc}")
        return
    plan = forecast(study, engine, design)
    describe(plan, echo, study)
    save(study, "agreement_forecast.json", plan)
