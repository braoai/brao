"""Smoke and pilot stages of a calibration study (black box; the white box joins in M4/M5).

- smoke: 1 train intent × 2 freeform repeats per provider. Checks keys, APIs and the
  post-response extractor, then prints and saves the next pilot's remaining cost estimate.
- pilot: `design.pilot` train intents × repeats. Measures the black box's split-half reliability
  (METRICS §3) and forecasts, with the Spearman–Brown formula, the repeats the main run needs to
  reach `calibration.reliability.target`, with their cost. The chosen number goes to
  `design.repeats.bb` and PREREG part A before the main run.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from brao.budget.forecast import CostForecast, CostLine, format_cost_forecast
from brao.budget.guard import mean_run_usd
from brao.calibration.data import load_runs
from brao.calibration.forecast import spearman_brown
from brao.calibration.reliability import METHOD, Reliability, split_half, supports
from brao.calibration.web_activity import ActivityReport
from brao.config.calibration import Provider
from brao.config.hashing import harness_hash
from brao.errors import ConfigError
from brao.llm.base import LLM
from brao.llm.factory import make_llm
from brao.runners.blackbox.base import BlackBoxRunner
from brao.runners.blackbox.factory import make_blackbox
from brao.runners.blackbox.measure import Summary, run_blackbox
from brao.runners.jobs import Job, plan_jobs, select_intents
from brao.runners.study import Study, load_study
from brao.storage import open_storage
from brao.vendors.match import VendorMatcher

SMOKE_INTENTS = 1
SMOKE_REPEATS = 2
FORECAST_FILE = "pilot_forecast.json"
SMOKE_FORECAST_FILE = "smoke_forecast.json"


def saved_blackbox_plan(study: Study, phase: str, providers: Sequence[str] | None) -> list[Job]:
    """Reconstruct the exact smoke, pilot or main plan for offline reports."""
    if phase not in ("smoke", "pilot", "main"):
        raise ConfigError(f"unknown black-box phase: {phase}")
    names = list(dict.fromkeys(providers)) if providers else [p.name for p in study.cal.providers]
    if unknown := set(names) - {p.name for p in study.cal.providers}:
        raise ConfigError(f"unknown providers: {', '.join(sorted(unknown))}")
    is_smoke = phase == "smoke"
    spec = study.cal.design.pilot
    assert spec is not None
    repeats: int | dict[str, int]
    if phase == "main":
        intents = study.intents
        repeats = {}
        for name in names:
            configured = study.cal.provider(name)
            assert configured is not None
            count = study.cal.design.repeats.bb_for(configured.name)
            if count is None:
                raise ConfigError(f"design.repeats.bb is not set for {name}")
            repeats[name] = count
    else:
        intents = select_intents(
            study.intents,
            split="train",
            limit=SMOKE_INTENTS if is_smoke else spec.intents,
            seed=study.cal.experiment.seed,
        )
        repeats = SMOKE_REPEATS if is_smoke else spec.repeats
    return plan_jobs(
        study,
        harness="bb",
        phase=phase,
        providers=names,
        intents=intents,
        repeats=repeats,
    )


@dataclass(frozen=True)
class Factories:
    runner: Callable[[Provider], BlackBoxRunner] = make_blackbox
    llm: Callable[[str, str], LLM] = make_llm


REAL = Factories()  # the official SDK runners and adapters; tests pass fakes


async def smoke(
    path: Path,
    *,
    providers: Sequence[str] | None = None,
    approve_usd: float | None = None,
    dry_run: bool = False,
    echo: Callable[[str], None] = print,
    factories: Factories = REAL,
    today: dt.date | None = None,
) -> Summary:
    summary = await run_blackbox(
        path,
        phase="smoke",
        providers=providers,
        split="train",
        limit=SMOKE_INTENTS,
        repeats=SMOKE_REPEATS,
        approve_usd=approve_usd,
        dry_run=dry_run,
        echo=echo,
        runner_factory=factories.runner,
        llm_factory=factories.llm,
        today=today,
    )
    if dry_run:
        return summary
    study = load_study(path)
    spec = study.cal.design.pilot
    assert spec is not None
    # Use the exact same plan, retry policy, extractor pricing and cost history as --pilot.
    # dry_run does not call providers or plan/start any runs in the ledger.
    estimate = await run_blackbox(
        path,
        phase="pilot",
        providers=providers,
        split=spec.split,
        limit=spec.intents,
        repeats=spec.repeats,
        dry_run=True,
        echo=lambda _: None,
        today=today,
    )
    forecast = CostForecast(
        experiment=study.cal.experiment.name,
        phase="pilot",
        planned_runs=estimate.planned,
        estimated_runs=estimate.todo,
        providers={
            name: CostLine(e.runs, e.per_run, e.source, e.usd)
            for name, e in estimate.estimate.items()
        },
        total_usd=estimate.estimate_usd,
        basis="remaining plan",
        notes=[
            "Includes extraction. Measured costs use completed runs with matching harness hashes; "
            "otherwise the configured pricing prior is used.",
            "Smoke covers one intent; pilot covers more intents. Both use freeform answers "
            "and extraction. This is a planning estimate, not a spending cap "
            "or confidence interval.",
            "Completed pilot runs are skipped; previous costs are not included in this estimate.",
        ],
    )
    if estimate.given_up:
        forecast.notes.append(
            f"{sum(estimate.given_up.values())} pilot runs exhausted their retries and will not "
            "be retried or included in the remaining cost."
        )
    summary.next_stage_forecast = forecast
    out = study.calibration.resolve(study.cal.report.out) / SMOKE_FORECAST_FILE
    out.write_text(json.dumps(asdict(forecast), indent=2) + "\n", encoding="utf-8")
    for line in format_cost_forecast(forecast):
        echo(line)
    echo(f"  written: {out}")
    from brao.calibration.agreement_plan import after_smoke

    engine, _ = open_storage(study.calibration)
    try:
        after_smoke(study, engine, providers, echo)
    finally:
        engine.dispose()
    return summary


@dataclass
class ProviderForecast:
    provider: str
    reliability: Reliability
    valid_runs: int
    excluded_runs: int  # failed or refused runs plus failed extractions (§13)
    missing_runs: int  # planned pilot runs that never finished (budget stop, interruption)
    unknown_share: float | None  # share of shortlist slots with other:* names (§13)
    usd_per_run: float | None  # measured mean cost of a completed run
    repeats: int | None  # fewest repeats reaching the target; None: cannot forecast
    cost_samples: int = 0


@dataclass
class PilotForecast:
    experiment: str
    target: float
    paraphrases: int
    pilot_intents: int
    main_intents: int  # every frozen intent (train + holdout) runs in the main study
    providers: list[ProviderForecast]
    recommended: dict[str, int | None]  # design.repeats.bb: each provider's own count
    table: list[dict[str, Any]] = field(default_factory=list)  # repeats -> reliability, cost
    notes: list[str] = field(default_factory=list)
    web_activity: ActivityReport | None = None
    main_cost: CostForecast | None = None
    analysis_version: str = METHOD

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n"


async def pilot(
    path: Path,
    *,
    providers: Sequence[str] | None = None,
    approve_usd: float | None = None,
    dry_run: bool = False,
    echo: Callable[[str], None] = print,
    factories: Factories = REAL,
    today: dt.date | None = None,
) -> PilotForecast | None:
    """Run (or resume) the black-box pilot, then print and write the repeats forecast."""
    study = load_study(path)
    spec = study.cal.design.pilot
    assert spec is not None
    summary = await run_blackbox(
        path,
        phase="pilot",
        providers=providers,
        split=spec.split,
        limit=spec.intents,
        repeats=spec.repeats,
        approve_usd=approve_usd,
        dry_run=dry_run,
        echo=echo,
        runner_factory=factories.runner,
        llm_factory=factories.llm,
        today=today,
    )
    if dry_run:
        return None
    names = list(providers) if providers else [p.name for p in study.cal.providers]
    engine, _ = open_storage(study.calibration)
    try:
        forecast = await asyncio.to_thread(analyze_pilot, study, engine, names)
        forecast.web_activity = summary.web_activity
    finally:
        engine.dispose()
    out = study.calibration.resolve(study.cal.report.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / FORECAST_FILE).write_text(forecast.to_json(), encoding="utf-8")
    for line in format_forecast(forecast):
        echo(line)
    echo(f"  written: {out / FORECAST_FILE}")
    return forecast


def analyze_pilot(study: Study, engine: Any, providers: Sequence[str]) -> PilotForecast:
    cal, cat = study.cal, study.cat
    matcher = VendorMatcher(study.pack.vendors)
    spec = cal.design.pilot
    assert spec is not None
    intents = select_intents(
        study.intents, split=spec.split, limit=spec.intents, seed=cal.experiment.seed
    )
    plan = plan_jobs(
        study,
        harness="bb",
        phase="pilot",
        providers=providers,
        intents=intents,
        repeats=spec.repeats,
    )
    runs = load_runs(
        engine,
        matcher,
        experiment=cal.experiment.name,
        phase="pilot",
        harness="bb",
        k=cat.answer.k,
        providers=providers,
        planned={job.spec.run_key: job.spec.provider for job in plan},
    )
    target = cal.reliability.target
    paraphrases = Counter(len(i.texts) for i in study.intents).most_common(1)[0][0]
    per_provider: list[ProviderForecast] = []
    for name in providers:
        found = runs.get(name)
        if found is None:
            empty = split_half(
                {},
                {},
                seed=cal.experiment.seed,
                family_size=len(cal.providers),
                stream=f"pilot:bb:train:{name}",
                settings=cal.reliability,
                target=target,
                paraphrases=paraphrases,
            )
            per_provider.append(ProviderForecast(name, empty, 0, 0, 0, None, None, None))
            continue
        support = supports(found.runs)  # black box only until the white box runs (M4)
        rel = split_half(
            found.runs,
            support,
            seed=cal.experiment.seed,
            # Fixed family even when rerunning just one provider; filter/order never changes alpha.
            family_size=len(cal.providers),
            stream=f"pilot:bb:train:{name}",
            settings=cal.reliability,
            target=target,
            paraphrases=paraphrases,
        )
        provider = cal.provider(name)
        assert provider is not None
        current_hash = harness_hash(
            study.calibration,
            study.category,
            provider=name,
            harness="bb",
            intents_hash=study.intents_hash,
        )
        mean, n = mean_run_usd(engine, name, "bb", provider.model, harness_hash=current_hash)
        per_provider.append(
            ProviderForecast(
                provider=name,
                reliability=rel,
                valid_runs=found.valid,
                excluded_runs=found.failed_runs + found.refused + found.failed_extraction,
                missing_runs=found.missing,
                unknown_share=found.unknown_slots / found.slots if found.slots else None,
                usd_per_run=mean if n else None,
                repeats=rel.recommendation if not found.missing else None,
                cost_samples=n,
            )
        )
    forecast = PilotForecast(
        experiment=cal.experiment.name,
        target=target,
        paraphrases=paraphrases,
        pilot_intents=max((p.reliability.intents for p in per_provider), default=0),
        main_intents=len(study.intents),
        providers=per_provider,
        recommended={p.provider: p.repeats if not p.missing_runs else None for p in per_provider},
    )
    lines: dict[str, CostLine] = {}
    repeat_notes = []
    for p in per_provider:
        provider = cal.provider(p.provider)
        assert provider is not None
        configured = cal.design.repeats.bb_for(provider.name)
        main_repeats = configured if configured is not None else forecast.recommended[p.provider]
        count = forecast.main_intents * main_repeats if main_repeats is not None else None
        lines[p.provider] = CostLine(
            count,
            p.usd_per_run,
            f"measured ({p.cost_samples} runs)" if p.usd_per_run is not None else "unavailable",
            count * p.usd_per_run if count is not None and p.usd_per_run is not None else None,
        )
        origin = "design.repeats.bb" if configured is not None else "pilot recommendation"
        repeat_notes.append(
            f"{p.provider}: {main_repeats or 'unknown'} repeats per intent ({origin})."
        )
    count_total = (
        sum(row.runs or 0 for row in lines.values())
        if all(row.runs is not None for row in lines.values())
        else None
    )
    forecast.main_cost = CostForecast(
        experiment=cal.experiment.name,
        phase="main",
        planned_runs=count_total,
        estimated_runs=count_total,
        providers=lines,
        total_usd=sum(row.usd or 0.0 for row in lines.values())
        if all(row.usd is not None for row in lines.values())
        else None,
        basis="full plan",
        notes=[
            *repeat_notes,
            "Black box and extraction only; white box, tuning and replay are not priced.",
            "Full plan before subtracting any existing main runs; this is not a spending cap.",
        ],
    )
    forecast.table = _table(forecast)
    forecast.notes = _notes(forecast)
    return forecast


def _table(forecast: PilotForecast) -> list[dict[str, Any]]:
    step = forecast.paraphrases
    top = max(10 * step, max((n or 0 for n in forecast.recommended.values()), default=0))
    priced = [p for p in forecast.providers if p.usd_per_run is not None]
    per_repeat = (
        sum(p.usd_per_run or 0.0 for p in priced) * forecast.main_intents
        if len(priced) == len(forecast.providers)
        else None
    )
    rows = []
    # Keep the report bounded even when a tiny positive Rel implies millions of repeats.
    scenarios = sorted(set(range(step, 10 * step + 1, step)) | {top})
    for m in scenarios:
        reliability = {
            p.provider: (
                round(spearman_brown(p.reliability.rel, m / p.reliability.mean_runs), 3)
                if p.reliability.rel is not None and p.reliability.mean_runs > 0
                else None
            )
            for p in forecast.providers
        }
        rows.append(
            {
                "repeats": m,
                "reliability": reliability,
                "main_bb_usd": round(m * per_repeat, 2) if per_repeat is not None else None,
            }
        )
    return rows


def _notes(forecast: PilotForecast) -> list[str]:
    notes = [
        "Supports U come from black-box runs only: the white box has not run yet (METRICS §2).",
        "Main-run cost covers the black box and extraction, using compatible completed-run costs.",
        "Rel uses mean raw correlation then mirrored Spearman–Brown; PrPl-EB intervals control "
        "Monte Carlo error only. Scenario point forecasts are not certified recommendations.",
    ]
    for p in forecast.providers:
        if p.repeats is None:
            notes.append(
                f"{p.provider}: no automatic allocation; reliability status {p.reliability.status} "
                f"({p.reliability.cells} cells). An unresolved numerical interval does not by "
                "itself mean more paid model runs are needed."
            )
        notes.extend(f"{p.provider}: {note}" for note in p.reliability.notes)
        if p.unknown_share is not None and p.unknown_share > 0.15:
            notes.append(
                f"{p.provider}: {p.unknown_share:.0%} of shortlist slots are unknown names "
                "(> 15%, METRICS §13): review the unmatched names and update the registry"
            )
        if p.usd_per_run is None:
            notes.append(f"{p.provider}: no measured cost per run; total cost is unknown")
        if p.missing_runs:
            notes.append(
                f"{p.provider}: {p.missing_runs} planned pilot runs never finished; rerun "
                "complete the missing pilot observations"
            )
    return notes


def format_forecast(forecast: PilotForecast) -> list[str]:
    lines = [
        f"pilot forecast (black box): target reliability {forecast.target:.2f}, "
        f"{forecast.pilot_intents} pilot intents, main run {forecast.main_intents} intents; "
        f"analysis {forecast.analysis_version}"
    ]
    for p in forecast.providers:
        rel = p.reliability
        shown = f"{rel.rel:.2f}" if rel.rel is not None else "NA"
        band = (
            f"; MC interval [{rel.interval[0]:.5f}, {rel.interval[1]:.5f}]"
            if rel.interval is not None
            else ""
        )
        cost = f"${p.usd_per_run:.3f}/run" if p.usd_per_run is not None else "cost unknown"
        unknown = f"{p.unknown_share:.0%}" if p.unknown_share is not None else "n/a"
        needs = f"needs {p.repeats} repeats" if p.repeats is not None else "cannot forecast"
        lines.append(
            f"  {p.provider}: Rel {shown}{band} at n={rel.mean_runs:.1f} ({rel.cells} cells); "
            f"{rel.status}, splits {rel.splits}/{rel.attempted_splits}, "
            f"undefined {rel.undefined_splits}; "
            f"valid {p.valid_runs}, excluded {p.excluded_runs}, missing {p.missing_runs}; "
            f"unknown names {unknown}; "
            f"{cost} -> {needs}"
        )
    names = [p.provider for p in forecast.providers]
    lines.append("  scenarios below use equal repeats for all providers (not the recommended plan)")
    lines.append("  repeats  " + "  ".join(f"{n:>9}" for n in names) + "   main bb cost")
    for row in forecast.table:
        cells = "  ".join(
            f"{row['reliability'][n]:>9.3f}" if row["reliability"][n] is not None else f"{'NA':>9}"
            for n in names
        )
        cost = f"${row['main_bb_usd']:.2f}" if row["main_bb_usd"] is not None else "unknown"
        lines.append(f"  {row['repeats']:>7}  {cells}   {cost}")
    shown = ", ".join(
        f"{p}: {n if n is not None else 'unknown'}" for p, n in forecast.recommended.items()
    )
    lines.append(f"  recommended: design.repeats.bb: {{{shown}}}")
    if forecast.main_cost is not None:
        lines.extend(format_cost_forecast(forecast.main_cost))
    else:
        lines.append(
            "  main total: unknown; repeats cannot be recommended for the complete provider plan. "
            "Inspect the scenarios above or set design.repeats.bb explicitly."
        )
    for note in forecast.notes:
        lines.append(f"  note: {note}")
    return lines
