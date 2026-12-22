"""Black-box measurement (M3): plan → price and key checks → estimate → approval → runs.

Each run sends the frozen buyer brief to the provider's own agent with its native web search,
records the answer, the
raw API responses (blob), the agent's visible actions (events), citations and every cost, then
extracts the shortlist with another provider's model (METRICS §0, §13).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, create_engine, func, select
from sqlalchemy.pool import StaticPool

from brao.answer.discovery import CONTROL_PHASE
from brao.answer.extractor import MAX_TOKENS, Extraction, extract, extraction_prompt
from brao.answer.mentions import persist_evidence
from brao.budget.forecast import CostForecast
from brao.budget.guard import BudgetGuard, Caps, Spent, mean_run_usd, spent
from brao.budget.pricing import Usage
from brao.calibration.web_activity import ActivityReport, analyze_activity, format_activity
from brao.config.calibration import CalibrationConfig, Provider, RoleEndpoint, extractor_provider
from brao.config.hashing import canonical_json, harness_hash, sha256_hex
from brao.errors import (
    BudgetCapReached,
    CheckpointRequired,
    ConfigError,
    ProviderCapReached,
    ProvidersUnavailable,
    SnapshotUnavailable,
)
from brao.llm.base import LLM, LLMError, LLMRefusal, ProviderUnavailable
from brao.llm.factory import make_llm
from brao.redact import redact
from brao.runners.blackbox.anthropic import AnthropicBlackBox
from brao.runners.blackbox.base import BlackBoxRunner
from brao.runners.blackbox.factory import make_blackbox
from brao.runners.history import save_turn, with_history
from brao.runners.jobs import Job, plan_jobs, select_intents
from brao.runners.study import Study, load_study
from brao.runners.whitebox.costs import llm_reserve
from brao.storage import open_storage, storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import StorageError, open_engine
from brao.storage.ledger import Citation, Ledger, RunHandle, RunSpec, short_error
from brao.storage.schema import costs, metadata
from brao.vendors.match import registry_hash

MIN_MEASURED_RUNS = 2  # below this, estimates use the priors (a smoke run gives 2)
MAX_ERRORS_SHOWN = 10
MAX_ATTEMPTS = 3  # a run that failed this often is not retried again (reported as given up)

# Conservative per-run usage before any run of the provider is measured: searches return long
# result pages, so input tokens dominate. The pilot replaces these with measured costs.
PRIOR_TOKENS = {"anthropic": (60_000, 4_000), "openai": (40_000, 8_000)}
PRIOR_SEARCHES = 5
PRIOR_FETCHES = 3
PRIOR_EXTRACTION_TOKENS = (3_000, 500)


@dataclass
class BuyerProbe:
    peak: float | None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    attempted: bool = False


_branch_probe: ContextVar[BuyerProbe | None] = ContextVar("branch_buyer_probe", default=None)


@contextmanager
def branch_buyer_prices(measured: float | None) -> Iterator[None]:
    """One cold probe and one observed price floor across this stage's nested runners."""
    token = _branch_probe.set(BuyerProbe(measured))
    try:
        yield
    finally:
        _branch_probe.reset(token)


@dataclass(frozen=True)
class Extractor:
    provider: RoleEndpoint
    llm: LLM


@dataclass
class ProviderEstimate:
    runs: int
    per_run: float
    source: str  # "measured (n runs)" or "prior"

    @property
    def usd(self) -> float:
        return self.runs * self.per_run


@dataclass
class Summary:
    planned: int
    todo: int
    estimate: dict[str, ProviderEstimate]
    done: Counter[str] = field(default_factory=Counter)  # by provider
    failed: Counter[str] = field(default_factory=Counter)
    refused: Counter[str] = field(default_factory=Counter)  # done, excluded (§13), not retried
    given_up: Counter[str] = field(default_factory=Counter)  # failed MAX_ATTEMPTS times
    cost_unknown: int = 0  # calls booked at their reservation because their cost is unknown
    extraction: Counter[str] = field(default_factory=Counter)  # extractor | failed
    usd: float = 0.0
    stopped: str | None = None  # a global cap: nothing more started
    stopped_providers: dict[str, str] = field(default_factory=dict)  # per-provider caps
    unavailable: dict[str, str] = field(default_factory=dict)  # API provider -> reason
    skipped: int = 0  # not started because a cap was reached
    errors: list[str] = field(default_factory=list)  # first failures (redacted), for the report
    web_activity: ActivityReport | None = None
    next_stage_forecast: CostForecast | None = None

    @property
    def estimate_usd(self) -> float:
        return sum(e.usd for e in self.estimate.values())


def prior_usage(provider: Provider) -> list[Usage]:
    tokens_in, tokens_out = PRIOR_TOKENS[provider.name]
    usage = [Usage("llm", provider.name, provider.model, tokens_in, tokens_out)]
    usage.append(Usage("tool", provider.name, f"{provider.name}_web_search", units=PRIOR_SEARCHES))
    if provider.name == "anthropic" and provider.blackbox.page_reading:
        usage.append(Usage("tool", "anthropic", "anthropic_web_fetch", units=PRIOR_FETCHES))
    return usage


async def run_blackbox(
    path: Path,
    *,
    phase: str = "main",
    providers: Sequence[str] | None = None,
    split: str | None = None,
    intent_ids: Sequence[str] | None = None,
    study_override: Study | None = None,
    before_collection: Callable[[], None] | None = None,
    limit: int | None = None,
    repeats: int | None = None,
    start_repeat: int = 0,
    expected_answer_usd: float | None = None,
    approve_usd: float | None = None,
    dry_run: bool = False,
    echo: Callable[[str], None] = print,
    runner_factory: Callable[[Provider], BlackBoxRunner] = make_blackbox,
    llm_factory: Callable[[str, str], LLM] = make_llm,
    today: dt.date | None = None,
) -> Summary:
    study = study_override or load_study(path)
    cal = study.cal
    names = list(providers) if providers else [p.name for p in cal.providers]
    configs: dict[str, Provider] = {}
    for name in names:
        found = cal.provider(name)
        if found is None:
            raise ConfigError(f"provider '{name}' is not configured in {path}")
        configs[name] = found
    extractor_configs = {name: extractor_provider(cal, name) for name in names}
    intents = select_intents(
        study.intents, split=split, ids=intent_ids, limit=limit, seed=cal.experiment.seed
    )
    n_repeats: dict[str, int] = {}
    for name, provider in configs.items():
        count = repeats if repeats is not None else cal.design.repeats.bb_for(provider.name)
        if count is None:
            raise ConfigError(
                f"design.repeats.bb is not set for {name}. Set the count in the panel config."
            )
        n_repeats[name] = count
    jobs = plan_jobs(
        study,
        harness="bb",
        phase=phase,
        providers=names,
        intents=intents,
        repeats=n_repeats,
        start_repeat=start_repeat,
    )
    _check_prices(study, configs, extractor_configs, today or dt.date.today())
    if not dry_run:
        _check_keys(configs, extractor_configs)

    if dry_run and phase == CONTROL_PHASE:
        paths = storage_paths(study.calibration)
        blobs = BlobStore.local(paths.blobs)
        if paths.db.is_file():
            engine = open_engine(paths.db, read_only=True)
        else:
            engine = create_engine(
                "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
            )
            metadata.create_all(engine)
    else:
        engine, blobs = open_storage(study.calibration)
    try:
        async with Ledger(engine, blobs, study.pricing) as ledger:
            status = await ledger.attempts(j.spec for j in jobs)
            todo: list[Job] = []
            given_up: Counter[str] = Counter()
            for job in with_history(jobs, study, engine, blobs):
                state, tries = status.get(job.spec.run_key, ("new", 0))
                if state == "done":
                    continue
                if state == "failed" and tries >= study.attempt_limit(job.spec.run_key):
                    given_up[job.spec.provider] += 1
                    continue
                todo.append(job)
            estimate = _estimate(study, engine, todo, configs, extractor_configs)
            if expected_answer_usd is not None:
                estimate = {
                    p: ProviderEstimate(e.runs, expected_answer_usd, "frozen agreement forecast")
                    for p, e in estimate.items()
                }
            summary = Summary(planned=len(jobs), todo=len(todo), estimate=estimate)
            summary.given_up = given_up
            if given_up:
                echo(
                    f"  not retried (failed {MAX_ATTEMPTS} times): "
                    + ", ".join(f"{p} {n}" for p, n in sorted(given_up.items()))
                )
            already = await asyncio.to_thread(spent, engine, cal.experiment.name)
            _print_estimate(echo, summary, already, cal, phase, len(intents))
            if dry_run:
                return summary
            if todo:
                _approve(summary, already, cal, approve_usd)
                if before_collection:
                    before_collection()
                await _register(ledger, study)
                await ledger.plan(j.spec for j in todo)
                # Without an approval, one invocation may spend at most confirm_above_usd.
                session = approve_usd if approve_usd is not None else cal.budget.confirm_above_usd
                guard = BudgetGuard(
                    Caps(cal.budget.usd_total, cal.budget.usd_per_provider, session),
                    already,
                    {p: e.per_run for p, e in estimate.items()},
                )
                runners = {p: runner_factory(configs[p]) for p in names}
                extractors = {
                    p: Extractor(e, llm_factory(e.model, e.api_key_env))
                    for p, e in extractor_configs.items()
                }
                await _execute(todo, study, ledger, runners, extractors, guard, summary, echo)
        # The writer is flushed before analysis. Resume reports include completed earlier runs;
        # budget-stopped plans include missing runs rather than silently shrinking the denominator.
        if phase != "agreement" and not study.buyer_turns:
            summary.web_activity = await asyncio.to_thread(
                analyze_activity,
                engine,
                blobs,
                [j.spec for j in jobs],
            )
            out = study.calibration.resolve(cal.report.out)
            out.mkdir(parents=True, exist_ok=True)
            report_path = out / f"{phase}_web_activity.json"
            report_path.write_text(summary.web_activity.to_json(), encoding="utf-8")
            for line in format_activity(summary.web_activity):
                echo(line)
            echo(f"  written: {report_path}")
    finally:
        engine.dispose()
    _print_summary(echo, summary)
    stops = [summary.stopped] if summary.stopped else []
    stops += list(summary.stopped_providers.values())
    if (
        (phase == "agreement" or study.buyer_turns)
        and not summary.stopped
        and len(summary.stopped_providers) == 1
    ):
        p, reason = next(iter(summary.stopped_providers.items()))
        raise ProviderCapReached(reason, p)
    if stops:
        raise BudgetCapReached(f"{'; '.join(stops)}; {summary.skipped} runs not started")
    if summary.unavailable:
        raise ProvidersUnavailable(
            "provider access unavailable: "
            + "; ".join(summary.unavailable.values())
            + f"; {summary.skipped} runs left pending; fix access before resuming",
            set(summary.unavailable),
        )
    return summary


# -- checks and estimate --


def _check_prices(
    study: Study,
    configs: dict[str, Provider],
    extractors: dict[str, RoleEndpoint],
    today: dt.date,
) -> None:
    items = [item for p in configs.values() for item in p.blackbox_price_items()]
    items += [("llm", e.model) for e in extractors.values()]
    problems = study.pricing.problems(items, today=today)
    if problems:
        raise ConfigError(
            "pricing.yaml cannot price this run (live stages need every price): "
            + "; ".join(problems)
        )


def _check_keys(configs: dict[str, Provider], extractors: dict[str, RoleEndpoint]) -> None:
    envs = {p.api_key_env for p in configs.values()} | {e.api_key_env for e in extractors.values()}
    missing = sorted(env for env in envs if not os.environ.get(env))
    if missing:
        raise ConfigError(
            f"set {', '.join(missing)} in the environment (API keys come only from env vars)"
        )


def _estimate(
    study: Study,
    engine: Engine,
    todo: list[Job],
    configs: dict[str, Provider],
    extractors: dict[str, RoleEndpoint],
) -> dict[str, ProviderEstimate]:
    counts = Counter(j.spec.provider for j in todo)
    result: dict[str, ProviderEstimate] = {}
    for name, provider in configs.items():
        current_hash = harness_hash(
            study.calibration,
            study.category,
            provider=name,
            harness="bb",
            intents_hash=study.intents_hash,
        )
        mean, n = mean_run_usd(engine, name, "bb", provider.model, harness_hash=current_hash)
        if n >= MIN_MEASURED_RUNS:
            result[name] = ProviderEstimate(counts[name], mean, f"measured ({n} runs)")
            continue
        per_run = sum(study.pricing.cost(u) or 0.0 for u in prior_usage(provider))
        tokens_in, tokens_out = PRIOR_EXTRACTION_TOKENS
        extraction = Usage(
            "llm", extractors[name].name, extractors[name].model, tokens_in, tokens_out
        )
        per_run += study.pricing.cost(extraction) or 0.0
        result[name] = ProviderEstimate(counts[name], per_run, "prior")
    return result


def _print_estimate(
    echo: Callable[[str], None],
    summary: Summary,
    already: Spent,
    cal: CalibrationConfig,
    phase: str,
    n_intents: int,
) -> None:
    echo(
        f"black box, {cal.experiment.name} ({phase}): {summary.todo} runs to do of "
        f"{summary.planned} planned ({n_intents} intents)"
    )
    for name, e in summary.estimate.items():
        echo(f"  {name}: {e.runs} runs × ~${e.per_run:.3f} ({e.source}) = ${e.usd:.2f}")
    echo(
        f"  estimate ${summary.estimate_usd:.2f}; spent so far ${already.total:.2f} of "
        f"budget.usd_total ${cal.budget.usd_total:.2f}"
    )
    if already.unpriced:
        echo(f"  warning: {already.unpriced} recorded costs have no price")


def _approve(
    summary: Summary, already: Spent, cal: CalibrationConfig, approve_usd: float | None
) -> None:
    total = summary.estimate_usd
    remaining = cal.budget.usd_total - already.total
    if total > remaining:
        raise BudgetCapReached(
            f"the estimate ${total:.2f} exceeds the remaining budget ${remaining:.2f} "
            "(budget.usd_total)"
        )
    if total > cal.budget.confirm_above_usd and (approve_usd is None or approve_usd < total):
        suggested = math.ceil(total * 100) / 100
        raise CheckpointRequired(
            f"estimated ${total:.2f} is above budget.confirm_above_usd "
            f"(${cal.budget.confirm_above_usd:.2f}): re-run with --approve-usd {suggested:.2f} "
            "or more; runs stop before spending more than the approved amount"
        )


async def _register(ledger: Ledger, study: Study) -> None:
    cal, cat = study.cal, study.cat
    snapshot = {
        "calibration": cal.model_dump(mode="json"),
        "category": cat.model_dump(mode="json"),
        "intents_hash": study.intents_hash,
        "pricing_hash": study.pricing.hash,
    }
    await ledger.register_experiment(
        cal.experiment.name,
        kind=study.kind,
        category=cat.category.id,
        config_hash=sha256_hex(canonical_json(snapshot)),
        snapshot=snapshot,
    )
    await ledger.register_intents(
        cat.category.id,
        study.intents_hash,
        [
            {
                "intent_id": i.id,
                "source": i.source,
                "split": i.split,
                "persona": i.persona,
                "requirements": i.requirements,
                "brief": i.texts[0],
                "paraphrases": i.texts[1:],
                "source_url": i.source_url,
            }
            for i in study.intents
        ],
    )
    vendors = study.pack.vendors
    await ledger.register_vendors(
        cat.category.id,
        registry_hash(vendors),
        [
            {
                "vendor_id": v.id,
                "name": v.name,
                "aliases": list(v.aliases),
                "domains": list(v.domains),
                "url_patterns": list(v.url_patterns),
            }
            for v in vendors.vendors
        ],
    )


# -- execution --


async def _execute(
    todo: list[Job],
    study: Study,
    ledger: Ledger,
    runners: dict[str, BlackBoxRunner],
    extractors: dict[str, Extractor],
    guard: BudgetGuard,
    summary: Summary,
    echo: Callable[[str], None],
) -> None:
    concurrency: dict[str, int] = {str(k): v for k, v in study.cal.design.concurrency.items()}
    sems = {p: asyncio.Semaphore(concurrency.get(p, 1)) for p in runners}
    probes = {p: asyncio.Lock() for p in runners}  # one run at a time until a cost is seen
    every = max(1, len(todo) // 20)
    finished = 0

    def stopped(provider: str) -> bool:
        return (
            summary.stopped is not None
            or provider in summary.stopped_providers
            or provider in summary.unavailable
            or extractors[provider].provider.name in summary.unavailable
        )

    async def attempt(job: Job) -> None:
        provider = job.spec.provider
        probe = _branch_probe.get()
        if probe is not None and probe.peak is not None:
            guard.reserve[provider] = max(guard.reserve[provider], probe.peak)
        if stopped(provider):
            summary.skipped += 1
            return
        try:
            reserved = guard.admit(provider)
        except ProviderCapReached as exc:
            summary.stopped_providers.setdefault(provider, str(exc))
            summary.skipped += 1
            return
        except BudgetCapReached as exc:
            summary.stopped = summary.stopped or str(exc)
            summary.skipped += 1
            return
        usd = 0.0
        handle = None
        try:
            handle = await ledger.start(job.spec)
            usd = await measure_reply(
                job,
                study,
                handle,
                runners[provider],
                extractors[provider],
                summary,
                reserved,
                guard=guard,
            )
            if (
                probe
                and probe.peak is not None
                and summary.done[provider]
                and not summary.cost_unknown
            ):
                probe.peak = max(probe.peak, usd)
        except asyncio.CancelledError:
            # TaskGroup allows siblings to continue after a child is cancelled.
            # Include settled pauses and an outstanding reservation exactly once.
            if handle is not None:
                await ledger.writer.flush()
                with ledger.engine.connect() as conn:
                    usd = float(
                        conn.scalar(
                            select(func.sum(costs.c.usd)).where(
                                costs.c.run_key == job.spec.run_key,
                                costs.c.attempt == handle.attempt,
                            )
                        )
                        or 0
                    )
            raise
        finally:
            guard.settle(provider, reserved, usd)
            summary.usd += usd

    async def one(job: Job) -> None:
        nonlocal finished
        provider = job.spec.provider
        async with sems[provider]:
            probe = _branch_probe.get()
            if probe and probe.peak is None:
                async with probe.lock:
                    if probe.peak is None:
                        if probe.attempted:
                            summary.skipped += 1
                            return
                        probe.attempted = True
                        await attempt(job)
                        return
                await attempt(job)
            elif guard.observed(provider) or probe:
                await attempt(job)
            else:
                async with probes[provider]:
                    await attempt(job)
        finished += 1
        if finished % every == 0 or finished == len(todo):
            echo(f"  [{finished}/{len(todo)}] ${summary.usd:.2f} spent")

    try:
        async with asyncio.TaskGroup() as group:
            for job in todo:
                group.create_task(one(job))
    except BaseExceptionGroup as group_error:
        raise group_error.exceptions[0] from None


async def _record_costs(handle: RunHandle, usage: Sequence[Usage]) -> tuple[float, bool]:
    """Record each usage; returns the total and whether every one of them had a price."""
    total, priced = 0.0, True
    for u in usage:
        cost = await handle.cost(u)
        if cost is None:
            priced = False
        total += cost or 0.0
    return total, priced


async def measure_reply(
    job: Job,
    study: Study,
    handle: RunHandle,
    runner: BlackBoxRunner,
    extractor: Extractor,
    summary: Summary,
    reserved: float,
    *,
    guard: BudgetGuard | None = None,
    direct_page_price: Callable[[int], float] | None = None,
) -> float:
    """One run. Failures of this run never stop the others; only storage failures propagate.

    Money: every usage is recorded; when a call's cost is unknown (an unreadable or timed-out
    call, or a usage without a price) the run's reservation is booked as an estimate instead."""
    spec = job.spec
    location = job.location if runner.localized else None
    usd = 0.0
    span: Any = None
    agent_done = False
    checkpointed = False
    buyer_cost_id: int | None = None
    recorded = 0
    claude = isinstance(runner, AnthropicBlackBox)

    request_usd = reserved

    def check(conn: Connection, need: float) -> None:
        assert guard is not None
        guard.check_request(spec.provider, need, spent(conn, spec.experiment))

    async def reserve(need: float, item: str) -> int:
        if guard is not None:
            return await handle.reserve_cost(need, item, check=check)
        # Replays already have a shared, stage-specific ledger allowance.
        return await handle.reserve_cost(need, item)

    async def settle_request(usage: tuple[Usage, ...]) -> None:
        """Settle a charged request before doing any local page I/O."""
        nonlocal buyer_cost_id, recorded, usd
        assert buyer_cost_id is not None
        cost, priced = await handle.settle_cost(buyer_cost_id, usage[recorded:])
        recorded = len(usage)
        usd += cost
        if not priced:
            summary.stopped = "unpriced Claude usage before continuation"
            raise LLMError(summary.stopped, usage=usage, cost_unknown=True)
        buyer_cost_id = None
        usd -= request_usd

    async def admit_request(usage: tuple[Usage, ...], direct_chars: int = 0) -> None:
        """Fund each request before the network call, including an API continuation."""
        nonlocal buyer_cost_id, usd, request_usd
        assert buyer_cost_id is None
        if direct_chars and direct_page_price:
            request_usd = max(reserved, direct_page_price(direct_chars))
        try:
            buyer_cost_id = await reserve(request_usd, f"buyer:{runner.provider}/{runner.model}")
        except BudgetCapReached as exc:
            if not usage:
                raise
            # A partial assistant response is not a completed buyer turn. Keep
            # this attempt and its exact spend visible for an explicit retry.
            maximum = study.attempt_limit(spec.run_key)
            retry = (
                "Retry restarts this answer."
                if handle.attempt < maximum
                else "Attempt limit reached. This answer will remain unknown."
            )
            reason = (
                f"Claude continuation stopped by budget ({exc}). "
                f"Attempt {handle.attempt}/{maximum}. {retry}"
            )
            if isinstance(exc, ProviderCapReached):
                summary.stopped_providers[runner.provider] = reason
            else:
                summary.stopped = reason
            raise LLMError(reason, usage=usage) from exc
        usd += request_usd

    try:
        if ending := study.buyer_endings.get(spec.intent_id):
            await ending.save(handle)
        prompt_blob = await handle.blob(job.prompt, "text/plain")
        span = handle.span(
            f"{spec.harness}.run",
            provider=spec.provider,
            model=runner.model,
            requested_location=job.location,
            location=location,
            prompt_blob=prompt_blob,
        )
        # Record response-only options per attempt. Older runs can coexist with
        # newly observed web results without invalidating the dialogue protocol.
        if response_include := getattr(runner, "response_include", None):
            span.set(response_include=response_include)
        try:
            if not claude:
                await admit_request(())
            if isinstance(runner, AnthropicBlackBox):
                # The native runner is shared by concurrent workers. Each call
                # owns its ledger hooks so one reply cannot settle another.
                result = await runner.run(
                    job.prompt,
                    location=location,
                    history=job.history,
                    settle_request=settle_request,
                    before_request=admit_request,
                )
            elif job.history:
                result = await runner.run(job.prompt, location=location, history=job.history)
            else:
                result = await runner.run(job.prompt, location=location)
        except SnapshotUnavailable as exc:
            if trace := getattr(runner, "tool_trace", None):
                span.set(tool_trace_blob=await handle.blob(json.dumps(trace), "application/json"))
            await _failed(handle, span, summary, spec, exc)
            raise
        except asyncio.CancelledError:
            if buyer_cost_id is None and not recorded:
                # Still looking up the model or waiting for the first reservation.
                await handle.defer()
            else:
                # Cancellation after sending retains the pending charge. During
                # page I/O only the earlier, settled request has a cost.
                if trace := getattr(runner, "tool_trace", None):
                    span.set(
                        tool_trace_blob=await handle.blob(json.dumps(trace), "application/json")
                    )
                if buyer_cost_id is not None:
                    summary.cost_unknown += 1
                await _failed(
                    handle, span, summary, spec, LLMError(f"{runner.provider} request cancelled")
                )
            raise
        except LLMError as exc:
            if isinstance(exc, ProviderUnavailable):
                summary.unavailable.setdefault(exc.provider, redact(str(exc)))
            cost, priced = await _record_costs(handle, exc.usage[recorded:])
            usd += cost
            if exc.cost_unknown or not priced:
                if buyer_cost_id is None:
                    usd += await _book(handle, summary, reserved, runner)
                else:
                    summary.cost_unknown += 1
            elif buyer_cost_id is not None:
                await handle.release_cost(buyer_cost_id)
                usd -= request_usd
            if trace := getattr(runner, "tool_trace", None):
                span.set(tool_trace_blob=await handle.blob(json.dumps(trace), "application/json"))
            await _failed(handle, span, summary, spec, exc)
            return usd
        agent_done = True
        citations = _unique(result.citations)

        async def save_answer() -> None:
            nonlocal checkpointed, usd, span
            if buyer_cost_id is not None and any(u.kind == "llm" for u in result.usage[recorded:]):
                cost, priced = await handle.settle_cost(buyer_cost_id, result.usage[recorded:])
                if not priced:
                    summary.stopped = (
                        f"unpriced {'Claude' if claude else 'OpenAI'} usage after final response"
                    )
            else:
                cost, priced = await _record_costs(handle, result.usage[recorded:])
                priced = priced and any(entry.kind == "llm" for entry in result.usage)
            usd += cost
            if not priced:
                if buyer_cost_id is None:
                    usd += await _book(handle, summary, reserved, runner)
                else:
                    summary.cost_unknown += 1
            elif buyer_cost_id is not None:
                usd -= request_usd
            probe = _branch_probe.get()
            if probe and priced:
                probe.peak = max(probe.peak or 0, usd)
            raw_blob = await handle.blob(
                json.dumps(result.raw, ensure_ascii=False), "application/json"
            )
            # Preserve the agent response in the error span even if extraction later fails.
            span.set(raw_blob=raw_blob)
            if trace := getattr(runner, "tool_trace", None):
                span.set(tool_trace_blob=await handle.blob(json.dumps(trace), "application/json"))
            if study.buyer_turns or spec.harness == "graybox":
                await save_turn(
                    handle,
                    result.turn_messages
                    or [
                        {"role": "user", "content": job.prompt},
                        {"role": "assistant", "content": result.text},
                    ],
                )
            for action in result.actions:
                await handle.event(
                    f"{spec.harness}.action",
                    parent=span,
                    kind=action.kind,
                    query=action.query,
                    url=action.url,
                )
            # Commit the buyer outcome and its activity before the extractor can spend money or
            # crash. Until extraction finishes this is an excluded, repairable outcome (§13).
            # Collection resume skips it; `answers reextract` can repair train answers explicitly.
            await span.end(
                "ok",
                served_model=result.model,
                raw_blob=raw_blob,
                actions=len(result.actions),
                citations=len(citations),
            )
            span = None  # the buyer span is complete; never write it twice on a later error
            await handle.finish(
                [], citations, extraction="failed", answer=result.text, model_version=result.model
            )
            checkpointed = True

        if claude:
            # Once the API has returned, let local persistence finish on a
            # cooperative cancellation. Never shield the next network call.
            saving = asyncio.create_task(save_answer())
            try:
                await asyncio.shield(saving)
            except asyncio.CancelledError:
                await saving
                raise
            if summary.stopped:
                return usd
        else:
            await save_answer()
        span = handle.span(f"{spec.harness}.extraction", extractor_model=extractor.provider.model)
        cat = study.cat
        cost_id: int | None = None
        # A provider can be unavailable as an extractor too. Keep answers already in flight;
        # leave their extraction failed and repair it later without paying the buyer again.
        if extractor.provider.name in summary.unavailable:
            extraction = Extraction(
                None,
                "failed",
                extractor.provider.model,
                (),
                error=summary.unavailable[extractor.provider.name],
            )
        else:
            # Durable reservation: even SIGKILL during extraction cannot make this call free.
            # Actual usage is committed before the reservation is released. A crash between
            # those writes can overbook, but cannot erase a possible charge.
            roles = study.vendor_role_template(spec.intent_id)
            discovery = spec.phase == CONTROL_PHASE or roles is not None
            template = study.extraction_template(roles)
            prompt = extraction_prompt(
                result.text,
                template,
                cat.category.name,
                study.mention_target,
                discovery=discovery,
            )
            extract_usd = llm_reserve(study.pricing, extractor.provider.model, prompt, MAX_TOKENS)
            cost_id = await reserve(extract_usd, extractor.provider.model)
            usd += extract_usd
            try:
                extraction = await extract(
                    result.text,
                    category_name=cat.category.name,
                    template=template,
                    discovery=discovery,
                    mention_target=study.mention_target,
                    llm=extractor.llm,
                    model=extractor.provider.model,
                )
            except StorageError:
                raise
            except Exception as exc:
                extraction = Extraction(
                    None,
                    "failed",
                    extractor.provider.model,
                    (),
                    cost_unknown=True,
                    error=redact(f"{type(exc).__name__}: {exc}"),
                )
        if extraction.unavailable_provider:
            summary.unavailable.setdefault(
                extraction.unavailable_provider, redact(extraction.error or "access unavailable")
            )
        if cost_id is not None:
            cost, priced = await _record_costs(handle, extraction.usage)
            usd += cost
            if extraction.cost_unknown or not priced:
                summary.cost_unknown += 1
            else:
                await handle.release_cost(cost_id)
                usd -= extract_usd
        if extraction.company_mention is not None:
            span.set(company_mention=await persist_evidence(handle, extraction.company_mention))
        if extraction.mention_issue:
            span.set(mention_issue=extraction.mention_issue)
        if extraction.product_grade:
            span.set(product_grade=extraction.product_grade)
        if study.mention_target and extraction.response is not None:
            span.set(extraction_response_blob=await handle.blob(extraction.response, "text/plain"))
        if extraction.vendor_observations is not None:
            span.set(
                vendors_blob=await handle.blob(
                    json.dumps(extraction.vendor_observations, ensure_ascii=False),
                    "application/json",
                )
            )
        await span.end(
            "ok",
            extraction=extraction.method,
            extractor_model=extraction.model,
            extraction_error=short_error(extraction.error) if extraction.error else None,
        )
        span = None
        await handle.finish(
            extraction.names or [],
            citations,
            extraction=extraction.method,
            answer=result.text,
            model_version=result.model,
        )
        summary.extraction[extraction.method] += 1
        summary.done[spec.provider] += 1
        return usd
    except BudgetCapReached as exc:
        if checkpointed:
            if span is not None:
                await span.end("error", error=str(exc))
            summary.done[spec.provider] += 1
            summary.extraction["failed"] += 1
        else:
            await handle.defer()
            summary.skipped += 1
        if isinstance(exc, ProviderCapReached):
            summary.stopped_providers[spec.provider] = str(exc)
        else:
            summary.stopped = str(exc)
        return usd
    except (StorageError, SnapshotUnavailable):
        raise
    except Exception as exc:  # a bug or an SDK surprise: fail this run, keep the others going
        if checkpointed:
            # Never change a saved buyer outcome back to failed/runnable because postprocessing
            # broke. Its original answer, citations and costs stay available for explicit repair.
            message = short_error(f"{type(exc).__name__}: {exc}")
            if span is not None:
                await span.end("error", error=message)
            summary.done[spec.provider] += 1
            summary.extraction["failed"] += 1
            if len(summary.errors) < MAX_ERRORS_SHOWN:
                summary.errors.append(f"{spec.provider} {spec.intent_id}: extraction: {message}")
            return usd
        if not agent_done:
            if buyer_cost_id is None:
                usd += await _book(handle, summary, reserved, runner)
            else:
                summary.cost_unknown += 1
        await _failed(handle, span, summary, spec, exc)
        return usd


async def _book(
    handle: RunHandle, summary: Summary, reserved: float, runner: BlackBoxRunner
) -> float:
    summary.cost_unknown += 1
    return await handle.book_estimate(reserved, f"unknown:{runner.provider}/{runner.model}")


async def _failed(
    handle: RunHandle, span: Any, summary: Summary, spec: RunSpec, exc: Exception
) -> None:
    """A refusal is an outcome: the run is done, excluded (§13) and not retried. Anything else
    fails the attempt; the run is retried on the next invocation, up to MAX_ATTEMPTS."""
    message = redact(f"{type(exc).__name__}: {exc}")
    refusal = isinstance(exc, LLMRefusal)
    if len(summary.errors) < MAX_ERRORS_SHOWN:
        summary.errors.append(f"{spec.provider} {spec.intent_id}#{spec.repeat_idx}: {message}")
    if span is not None:
        await span.end("error", error=message, refusal=refusal)
    if refusal:
        summary.refused[spec.provider] += 1
        await handle.finish([], extraction="refused")
    else:
        summary.failed[spec.provider] += 1
        await handle.fail(message)


def _unique(citations: Sequence[Citation]) -> list[Citation]:
    seen: set[tuple[str, str]] = set()
    unique: list[Citation] = []
    for c in citations:
        if (c.url, c.kind) not in seen:
            seen.add((c.url, c.kind))
            unique.append(c)
    return unique


def _print_summary(echo: Callable[[str], None], summary: Summary) -> None:
    for name in summary.estimate:
        echo(
            f"  {name}: {summary.done[name]} done, {summary.failed[name]} failed, "
            f"{summary.refused[name]} refused, {summary.given_up[name]} given up"
        )
    methods = ", ".join(f"{m} {n}" for m, n in sorted(summary.extraction.items())) or "none"
    echo(f"  extraction: {methods}; spent ${summary.usd:.2f}")
    if summary.web_activity is not None:
        saved_failed = Counter(
            r.provider
            for r in summary.web_activity.runs
            if r.status == "done" and r.extraction == "failed"
        )
        if saved_failed:
            echo(
                "  saved answers with failed extraction (not regenerated): "
                + ", ".join(f"{p} {n}" for p, n in sorted(saved_failed.items()))
            )
            echo("  use `brao answers reextract` for explicit, versioned train-answer repair")
    if summary.cost_unknown:
        echo(f"  {summary.cost_unknown} calls had an unknown cost: booked at their reservation")
    for error in summary.errors:
        echo(f"  failed: {error}")
    for provider, reason in summary.stopped_providers.items():
        echo(f"  stopped {provider}: {reason}")
    for provider, reason in summary.unavailable.items():
        echo(f"  unavailable {provider}: {reason}")
    if summary.stopped:
        echo(f"  stopped: {summary.stopped}")
