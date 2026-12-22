"""White-box collection. Serial execution keeps call-level cost admission auditable."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, func, select

from brao.answer.extractor import MAX_TOKENS, extract, extraction_prompt
from brao.answer.mentions import persist_evidence
from brao.budget.guard import Caps, spent
from brao.budget.pricing import Usage, UsageKind
from brao.calibration.agreement_plan import whitebox_prior
from brao.config.calibration import Provider, extractor_provider
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import (
    BudgetCapReached,
    CheckpointRequired,
    ConfigError,
    ProviderCapReached,
    ProvidersUnavailable,
)
from brao.llm.base import LLM, LLMRefusal, ProviderUnavailable
from brao.llm.factory import make_llm
from brao.prompts import read_template, template_path
from brao.runners.blackbox.measure import _register
from brao.runners.history import save_turn, with_history
from brao.runners.jobs import Job, plan_jobs, select_intents
from brao.runners.study import Study, load_study
from brao.runners.whitebox.agent import (
    AgentState,
    PageEdits,
    initial_messages,
    run_agent,
    turn_tools,
)
from brao.runners.whitebox.checkpoints import CHECKPOINT_PHASES, StepJournal
from brao.runners.whitebox.costs import CallBudget, llm_reserve
from brao.runners.whitebox.forks import DialoguePage, control_exposures, load_state, variant
from brao.runners.whitebox.model import LiteLLMModel, ToolModel, Turn
from brao.runners.whitebox.replay import ReplayBinding, bind_jobs
from brao.storage import open_storage
from brao.storage import schema as t
from brao.storage.db import StorageError
from brao.storage.ledger import Citation, Ledger, short_error
from brao.storage.report import save_report
from brao.web.fetch import Fetcher
from brao.web.layer import WebLayer, web_contract
from brao.web.recording import RecordingStore
from brao.web.search import SearchClient, SearchResult


def check_window(engine: Engine, study: Study, phase: str, now: dt.datetime) -> None:
    """BB and WB of the same phase must fit the preregistered collection window."""
    with engine.connect() as conn:
        first = conn.execute(
            select(func.min(t.runs.c.started_at)).where(
                t.runs.c.experiment == study.cal.experiment.name,
                t.runs.c.phase == phase,
                t.runs.c.harness.in_(["bb", "wb"]),
                t.runs.c.started_at.is_not(None),
            )
        ).scalar()
    if first and now - dt.datetime.fromisoformat(first) > dt.timedelta(
        days=study.cal.web.window_days
    ):
        raise ConfigError(
            f"{phase} collection window of {study.cal.web.window_days} days expired; "
            "use a new experiment for a fresh BB/WB comparison"
        )


def plan(
    study: Study,
    names: Sequence[str],
    smoke: bool,
    *,
    phase: str | None = None,
    repeats: int | None = None,
    start_repeat: int = 0,
) -> list[Job]:
    for name in names:
        provider = study.cal.provider(name)
        if provider is None or provider.whitebox is None:
            raise ConfigError(f"{name} has no configured white box")
        if provider.whitebox.results_k > 10:
            raise ConfigError("the implemented search adapters support results_k in 1..10")
    if repeats is None:
        repeats = 2 if smoke else study.cal.design.repeats.wb
    if not repeats:
        raise ConfigError("set design.repeats.wb before main white-box collection")
    intents = select_intents(
        study.intents,
        split="train" if smoke else None,
        limit=1 if smoke else None,
        seed=study.cal.experiment.seed,
    )
    return plan_jobs(
        study,
        harness="wb",
        phase=phase or ("smoke" if smoke else "main"),
        providers=names,
        intents=intents,
        repeats=repeats,
        start_repeat=start_repeat,
    )


def forecast(study: Study, jobs: list[Job]) -> dict[str, Any]:
    rows = {}
    for name in dict.fromkeys(j.spec.provider for j in jobs):
        provider = study.cal.provider(name)
        assert provider is not None
        assert provider.whitebox is not None
        replay = study.cal.web.mode == "replay"
        usage = whitebox_prior(study, provider)
        per_run = sum(study.pricing.cost(u) or 0 for u in usage)
        count = sum(j.spec.provider == name for j in jobs)
        rows[name] = {
            "runs": count,
            "per_run_usd": per_run,
            "usd": per_run * count,
            "basis": (
                "prior: 3 LLM turns, extraction; recorded web costs $0; not measured"
                if replay
                else "prior: 3 LLM turns, 3 searches, extraction; not measured"
            ),
        }
    return {"providers": rows, "estimated_usd": sum(r["usd"] for r in rows.values())}


def completed_turn(messages: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Retain the research trace, but reset per-question tool budgets."""
    completed = []
    for msg in messages[:-1]:
        if msg["role"] == "tool":
            payload = json.loads(msg["content"])
            payload.pop("_brao_limits", None)
            msg = {**msg, "content": canonical_json(payload)}
        completed.append(msg)
    # A successful finish(answer) is terminal in this loop. Leaving it as a
    # dangling tool call would require a tool result before the next question.
    last = messages[-1]
    completed.append({"role": "assistant", "content": text} if last.get("tool_calls") else last)
    return completed


async def one(
    job: Job,
    study: Study,
    ledger: Ledger,
    budget: CallBudget,
    provider: Provider,
    *,
    model_factory: Callable[[Provider], ToolModel],
    llm_factory: Callable[[str, str], LLM],
    search_factory: Any,
    fetch_factory: Any,
    replay: ReplayBinding | None = None,
    edits: PageEdits = (),
    resume: AgentState | None = None,
    apply_edit: bool = False,
) -> None:
    wb = provider.whitebox
    assert wb is not None
    system = read_template(
        template_path("whitebox_system", study.calibration.path, wb.system_prompt)
    )
    first_request = canonical_json(
        {
            "messages": resume.messages
            if resume
            else initial_messages(job.prompt, system, wb, job.history),
            "tools": turn_tools(
                wb, step=resume.steps if resume else 0, calls=resume.calls if resume else 0
            ),
        }
    )
    checkpoint_steps = job.spec.phase.startswith(CHECKPOINT_PHASES) and not replay
    if not checkpoint_steps:
        budget.ensure(
            provider.name,
            llm_reserve(study.pricing, provider.model, first_request, wb.max_output_tokens),
        )
    handle = await ledger.start(job.spec)
    journal = StepJournal(handle) if checkpoint_steps else None
    checkpointed = False
    search: SearchClient | None = None
    fetcher: Fetcher | None = None
    recording = (
        replay.recording
        if replay
        else sha256_hex(canonical_json({"run_key": job.spec.run_key, "attempt": handle.attempt}))
    )
    layer: WebLayer | None = None
    read_urls: set[str] = set()
    try:
        if ending := study.buyer_endings.get(job.spec.intent_id):
            await ending.save(handle)
        store = RecordingStore(study.calibration.resolve(study.cal.web.snapshot_dir), ledger.blobs)
        if replay is None:
            search = search_factory(wb.search, study.cal.search_engines[wb.search])
            fetcher = fetch_factory(study.cal.web.fetcher, ledger.blobs)
        else:
            await handle.event("wb.replay", **replay.model_dump())

        async def searched(query: str) -> SearchResult:
            assert search is not None
            request = search.request(
                query,
                country=job.location or study.cal.web.default_location or "US",
                count=wb.results_k,
            )
            unit = Usage("search_api", provider.name, wb.search, units=1)
            estimate = study.pricing.cost(unit)
            assert estimate is not None
            result = await budget.call(
                handle,
                estimate,
                wb.search,
                lambda: search.search(request),
                lambda r: (
                    [Usage("search_api", provider.name, wb.search, units=r.units)]
                    if r.units is not None
                    else []
                ),
            )
            return result

        layer = WebLayer(
            mode=study.cal.web.mode,
            store=store,
            recording=recording,
            contract=web_contract(study.cal, provider),
            source={
                "run_key": job.spec.run_key,
                "attempt": handle.attempt,
                "intents_hash": study.intents_hash,
            },
            search=searched if replay is None else None,
            fetcher=fetcher,
            expected_digest=replay.digest if replay else None,
            checkpoints=journal,
        )
        model = model_factory(provider)

        pending_step = ""

        async def remember_turn(result: Turn) -> None:
            if journal and pending_step:
                await journal.write(
                    pending_step,
                    {
                        "message": result.message,
                        "model": result.model,
                        "finish_reason": result.finish_reason,
                        "raw": result.raw,
                    },
                )

        async def turn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
            nonlocal pending_step
            request = canonical_json({"messages": messages, "tools": tools})
            step_key = journal.key("model", request) if journal else ""
            cached = journal.read(step_key) if journal else None
            pending_step = step_key if cached is None else ""
            if cached is not None:
                return Turn(
                    cached["message"], cached["model"], (), cached["finish_reason"], cached["raw"]
                )
            prompt_blob = await handle.blob(request, "application/json")
            estimate = llm_reserve(study.pricing, provider.model, request, wb.max_output_tokens)
            result = await budget.call(
                handle,
                estimate,
                provider.model,
                lambda: model.turn(messages, tools),
                lambda r: r.usage,
            )
            raw_blob = await handle.blob(canonical_json(result.raw), "application/json")
            await handle.event(
                "wb.turn",
                prompt_blob=prompt_blob,
                raw_blob=raw_blob,
                model=result.model,
                finish_reason=result.finish_reason,
            )
            return result

        async def checkpoint(state: AgentState) -> None:
            digest = await handle.blob(canonical_json(asdict(state)), "application/json")
            await handle.event("wb.page_fork", state_blob=digest)

        result = await run_agent(
            job.prompt,
            system=system,
            config=wb,
            web=layer,
            country=job.location or study.cal.web.default_location or "US",
            turn=turn,
            pages=edits,
            read_urls=read_urls if edits else None,
            checkpoint=checkpoint if edits and not resume and not apply_edit else None,
            apply_edit=apply_edit,
            resume=resume,
            history=job.history,
            accepted_turn=remember_turn if journal else None,
        )
        # A page fork can resume in the middle of this question. Slice the actual
        # transcript, including the version of each fetched page this arm received.
        start = max(i for i, msg in enumerate(result.messages) if msg["role"] == "user")
        current = result.messages[start:]
        if study.buyer_turns:
            await save_turn(handle, completed_turn(current, result.text))
        transcript = await handle.blob(canonical_json(current), "application/json")
        citations = observed_citations(layer)
        citations.extend(
            Citation(url, "answer")
            for url in sorted(
                {u.rstrip(".,;:!?") for u in re.findall(r"https?://[^\s<>\)\]\"']+", result.text)}
            )
        )
        await handle.event(
            "wb.result",
            transcript_blob=transcript,
            recording=recording,
            mode=study.cal.web.mode,
            steps=result.steps,
            tool_errors=result.tool_errors,
        )
        await handle.finish(
            [], citations, extraction="failed", answer=result.text, model_version=result.model
        )
        checkpointed = True
        ext = extractor_provider(study.cal, provider.name)
        roles = study.vendor_role_template(job.spec.intent_id)
        template = study.extraction_template(roles)
        prompt = extraction_prompt(
            result.text,
            template,
            study.cat.category.name,
            study.mention_target,
            discovery=roles is not None,
        )
        estimate = llm_reserve(study.pricing, ext.model, prompt, MAX_TOKENS)
        extraction = await budget.call(
            handle,
            estimate,
            ext.model,
            lambda: extract(
                result.text,
                category_name=study.cat.category.name,
                template=template,
                discovery=roles is not None,
                mention_target=study.mention_target,
                llm=llm_factory(ext.model, ext.api_key_env),
                model=ext.model,
            ),
            lambda r: r.usage,
        )
        await handle.event(
            "wb.extraction",
            method=extraction.method,
            error=extraction.error,
            extractor_model=extraction.model,
            company_mention=await persist_evidence(handle, extraction.company_mention),
            mention_issue=extraction.mention_issue,
            product_grade=extraction.product_grade,
            extraction_response_blob=await handle.blob(extraction.response, "text/plain")
            if study.mention_target and extraction.response is not None
            else None,
            vendors_blob=await handle.blob(
                canonical_json(extraction.vendor_observations), "application/json"
            )
            if extraction.vendor_observations is not None
            else None,
        )
        await handle.finish(
            extraction.names or [],
            citations,
            extraction=extraction.method,
            answer=result.text,
            model_version=result.model,
        )
        if extraction.unavailable_provider:
            raise ProviderUnavailable(
                extraction.error or "extractor unavailable",
                provider=extraction.unavailable_provider,
            )
    except BudgetCapReached:
        if not checkpointed:
            await handle.defer()
        raise
    except StorageError:
        raise
    except Exception as exc:
        if not checkpointed:
            if isinstance(exc, LLMRefusal):
                await handle.finish([], extraction="refused")
            else:
                await handle.fail(short_error(str(exc)))
        await handle.event("wb.error", error=short_error(str(exc)), saved_answer=checkpointed)
        raise
    finally:
        if read_urls:
            await handle.event("wb.target_pages_read", urls=sorted(read_urls))
        if layer is not None:
            for event in layer.events:
                evidence_blob = await handle.blob(
                    canonical_json(event["evidence"]), "application/json"
                )
                await handle.event(
                    "wb.web",
                    **{k: v for k, v in event.items() if k != "evidence"},
                    evidence_blob=evidence_blob,
                )
        if search is not None:
            await search.close()
        if fetcher is not None:
            await fetcher.close()


def observed_citations(layer: WebLayer) -> list[Citation]:
    citations: dict[tuple[str, str], Citation] = {}
    for event in layer.events:
        evidence = event["evidence"]
        if event["tool"] == "search":
            for hit in evidence.get("hits", []):
                citations[(hit["url"], "search_result")] = Citation(
                    hit["url"], "search_result", hit["title"]
                )
        elif evidence.get("status") == "ok":
            url = evidence["final_url"]
            citations[(url, "fetched")] = Citation(url, "fetched")
    return list(citations.values())


def write_report(
    engine: Engine,
    study: Study,
    jobs: list[Job],
    names: Sequence[str],
    phase: str,
    *,
    booked: float = 0,
    unknown: int = 0,
    errors: Sequence[str] = (),
    unavailable: Sequence[str] = (),
    capped: Sequence[str] = (),
    replay_sources: dict[str, ReplayBinding] | None = None,
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Rebuild derived results from saved attempts, without clients or paid retries."""
    cal = study.cal
    keys = [j.spec.run_key for j in jobs]
    with engine.connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                select(t.runs).where(t.runs.c.run_key.in_([j.spec.run_key for j in jobs]))
            ).mappings()
        ]
        web_events = [
            dict(r)
            for r in conn.execute(
                select(t.events.c.run_key, t.events.c.attributes)
                .join(
                    t.runs,
                    (t.events.c.run_key == t.runs.c.run_key)
                    & (t.events.c.attempt == t.runs.c.attempt),
                )
                .where(
                    t.runs.c.run_key.in_([j.spec.run_key for j in jobs]),
                    t.events.c.name == "wb.web",
                )
            ).mappings()
        ]
        result_events = dict(
            conn.execute(
                select(t.events.c.run_key, t.events.c.attributes)
                .join(
                    t.runs,
                    (t.events.c.run_key == t.runs.c.run_key)
                    & (t.events.c.attempt == t.runs.c.attempt),
                )
                .where(
                    t.runs.c.run_key.in_([j.spec.run_key for j in jobs]),
                    t.events.c.name == "wb.result",
                )
            ).all()
        )
        cited: dict[str, int] = dict(
            conn.execute(
                select(t.citations.c.run_key, func.count())
                .where(
                    t.citations.c.run_key.in_([j.spec.run_key for j in jobs]),
                    t.citations.c.kind == "answer",
                )
                .group_by(t.citations.c.run_key)
            ).all()
        )
        turns: dict[str, int] = dict(
            conn.execute(
                select(t.events.c.run_key, func.count())
                .join(
                    t.runs,
                    (t.events.c.run_key == t.runs.c.run_key)
                    & (t.events.c.attempt == t.runs.c.attempt),
                )
                .where(t.runs.c.run_key.in_(keys), t.events.c.name == "wb.turn")
                .group_by(t.events.c.run_key)
            ).all()
        )
        costs = list(
            conn.execute(
                select(t.costs.c.run_key, t.costs.c.kind, t.costs.c.usd).where(
                    t.costs.c.run_key.in_(keys)
                )
            )
        )
    stored = {r["run_key"]: r for r in rows}
    rows = [
        stored.get(j.spec.run_key)
        or {
            "run_key": j.spec.run_key,
            "provider": j.spec.provider,
            "status": "pending",
            "attempt": 0,
            "extraction": None,
            "error": None,
        }
        for j in jobs
    ]
    outcomes = []
    for row in rows:
        key = row["run_key"]
        events = [e["attributes"] for e in web_events if e["run_key"] == key]
        outcomes.append(
            {k: row[k] for k in ("run_key", "provider", "status", "attempt", "extraction", "error")}
            | {
                "given_up": row["status"] == "failed" and row["attempt"] >= 3,
                "search_calls": sum(e["tool"] == "search" for e in events),
                "fetch_calls": sum(e["tool"] == "fetch" for e in events),
                "successful_fetches": sum(
                    e["tool"] == "fetch" and e["status"] == "ok" for e in events
                ),
                "web_errors": sum(e["status"] not in ("ok", "empty") for e in events),
                "answer_url_references": cited.get(key, 0),
                "steps": turns.get(key, 0),
                "tool_errors": result_events.get(key, {}).get("tool_errors"),
                "recording": result_events.get(key, {}).get("recording"),
                "replay_source": (
                    replay_sources[key].model_dump()
                    if replay_sources and key in replay_sources
                    else None
                ),
                "booked_usd": sum(c.usd or 0 for c in costs if c.run_key == key),
            }
        )
    report = {
        "experiment": cal.experiment.name,
        "phase": phase,
        "harness": "wb",
        "web_mode": cal.web.mode,
        "planned": len(jobs),
        "invocation_booked_usd": booked,
        "unknown_costs": unknown,
        "plan_booked_usd": sum(c.usd or 0 for c in costs),
        "plan_unknown_reserves": sum(c.kind == "estimate" for c in costs),
        "plan_unpriced_costs": sum(c.usd is None for c in costs),
        "runs": outcomes,
        "web": web_events,
        "errors": errors,
        "unavailable": sorted(unavailable),
        "capped_providers": sorted(capped),
        "note": "Done means answer saved, not successful research. "
        "No calibration badge or Gate 1 verdict.",
    }
    filename = (
        f"{phase.removesuffix('-recorded-replay')}_whitebox_replay.json"
        if cal.web.mode == "replay"
        else f"{phase}_whitebox.json"
    )
    out = study.calibration.resolve(cal.report.out) / filename
    save_report(out, report)
    for name in names:
        selected_rows = [r for r in outcomes if r["provider"] == name]
        echo(
            f"  {name}: {sum(r['status'] == 'done' for r in selected_rows)} done, "
            f"{sum(r['status'] == 'failed' for r in selected_rows)} failed; "
            f"{sum(r['search_calls'] for r in selected_rows)} searches, "
            f"{sum(r['fetch_calls'] for r in selected_rows)} fetch attempts, "
            f"{sum(r['successful_fetches'] for r in selected_rows)} successful fetches"
        )
    echo(
        f"Saved white-box report: {out}; plan ${report['plan_booked_usd']:.4f}, "
        f"this invocation ${booked:.4f}"
    )
    return report


async def run_whitebox(
    path: Path,
    *,
    smoke: bool = False,
    providers: Sequence[str] | None = None,
    dry_run: bool = False,
    report_only: bool = False,
    pending_only: bool = False,
    phase: str | None = None,
    study_override: Study | None = None,
    before_collection: Callable[[], None] | None = None,
    page_edits: PageEdits = (),
    page_variants: dict[str, PageEdits] | None = None,
    dialogue_page: DialoguePage | None = None,
    dialogue_histories: dict[str, list[dict[str, Any]]] | None = None,
    case_ids: Sequence[str] | None = None,
    repeats: int | None = None,
    start_repeat: int = 0,
    expected_answer_usd: float | None = None,
    replay_map: Path | None = None,
    approve_usd: float | None = None,
    echo: Callable[[str], None] = print,
    model_factory: Callable[[Provider], ToolModel] = LiteLLMModel,
    llm_factory: Callable[[str, str], LLM] = make_llm,
    search_factory: Any = SearchClient,
    fetch_factory: Any = Fetcher,
) -> dict[str, Any]:
    study = study_override or load_study(path)
    cal = study.cal
    replay_mode = cal.web.mode == "replay"
    if replay_mode != (replay_map is not None):
        raise ConfigError(
            "web.mode: replay requires --replay-map; --replay-map requires web.mode: replay"
        )
    names = list(dict.fromkeys(providers or [p.name for p in cal.providers if p.whitebox]))
    jobs = plan(study, names, smoke, phase=phase, repeats=repeats, start_repeat=start_repeat)
    if case_ids is not None:
        wanted = {i.id for i in select_intents(study.intents, ids=case_ids)}
        jobs = [job for job in jobs if job.spec.intent_id in wanted]
    if page_edits:
        arms = list(page_variants) if page_variants is not None else ["variant"]
        jobs = [job for control in jobs for job in [control, *(variant(control, a) for a in arms)]]
    sources: dict[str, ReplayBinding] = {}
    if replay_map is not None:
        from brao.storage import storage_paths
        from brao.storage.blobs import BlobStore
        from brao.storage.db import open_engine

        paths = storage_paths(study.calibration)
        source_engine = open_engine(paths.db, read_only=True)
        try:
            store = RecordingStore(
                study.calibration.resolve(cal.web.snapshot_dir), BlobStore.local(paths.blobs)
            )
            jobs, sources = bind_jobs(replay_map, study, jobs, source_engine, store)
        finally:
            source_engine.dispose()
    phase = (phase or ("smoke" if smoke else "main")) + ("-recorded-replay" if replay_mode else "")
    if report_only:
        if dry_run:
            raise ConfigError("--report-only cannot be combined with --dry-run")
        engine, _ = open_storage(study.calibration)
        try:
            return write_report(
                engine, study, jobs, names, phase, replay_sources=sources, echo=echo
            )
        finally:
            engine.dispose()
    configs = [p for p in cal.providers if p.name in names]
    items: list[tuple[UsageKind, str]] = []
    for provider in configs:
        assert provider.whitebox is not None
        items += [
            ("llm", provider.model),
            ("llm", extractor_provider(cal, provider.name).model),
        ]
        if not replay_mode:
            items.append(("search_api", provider.whitebox.search))
    problems = study.pricing.problems(items, today=dt.datetime.now(dt.UTC).date())
    if problems:
        raise ConfigError("; ".join(problems))
    engine, blobs = open_storage(study.calibration)
    errors: list[str] = []
    unavailable: set[str] = set()
    capped: set[str] = set()
    stop: BudgetCapReached | None = None
    try:
        async with Ledger(engine, blobs, study.pricing) as ledger:
            statuses = await ledger.attempts(j.spec for j in jobs)
            if dialogue_page:
                if page_edits or dialogue_histories is None:
                    raise ConfigError("a dialogue page needs its assigned conversation history")
                ready = [replace(j, history=dialogue_histories[j.spec.intent_id]) for j in jobs]
            else:
                ready = with_history(jobs, study, engine, blobs)
            todo = [
                j
                for j in ready
                if statuses.get(j.spec.run_key, ("pending", 0))[0] != "done"
                and (
                    statuses.get(j.spec.run_key, ("pending", 0))[0] != "failed"
                    or statuses[j.spec.run_key][1] < study.attempt_limit(j.spec.run_key)
                )
                and (
                    not (pending_only or page_edits)
                    or statuses.get(j.spec.run_key, ("pending", 0)) == ("pending", 0)
                )
            ]
            if page_edits:
                with engine.connect() as conn:
                    forks = control_exposures(
                        conn, [j.spec.run_key for j in jobs if not j.spec.arm], valid_only=True
                    )
                pending_controls = {j.spec.run_key for j in todo if not j.spec.fork_id}
                todo = [
                    j
                    for j in todo
                    if not j.spec.fork_id
                    or j.spec.fork_id in pending_controls
                    or forks.get(j.spec.fork_id) is not None
                ]
            cost = forecast(study, todo)
            if expected_answer_usd is not None:
                cost["estimated_usd"] = expected_answer_usd * len(todo)
                for row in cost["providers"].values():
                    row.update(
                        per_run_usd=expected_answer_usd,
                        usd=expected_answer_usd * row["runs"],
                        basis="frozen agreement forecast",
                    )
            echo(
                f"white box {phase}: {len(todo)}/{len(jobs)} runs to do; "
                f"estimate ${cost['estimated_usd']:.4f}"
            )
            for name, row in cost["providers"].items():
                echo(f"  {name}: {row['runs']} runs, ~${row['usd']:.4f}; {row['basis']}")
            if todo and not replay_mode and not (page_edits or dialogue_page):
                check_window(engine, study, phase, dt.datetime.now(dt.UTC))
            if dry_run:
                return cost
            already = spent(engine, cal.experiment.name)
            if already.unpriced:
                raise ConfigError("experiment has unpriced costs")
            preflight = cost["estimated_usd"]
            if todo and phase and phase.startswith(CHECKPOINT_PHASES):
                with engine.connect() as conn:
                    started = set(
                        conn.scalars(
                            select(t.events.c.run_key)
                            .distinct()
                            .where(
                                t.events.c.name == "wb.branch_step",
                                t.events.c.run_key.in_([job.spec.run_key for job in todo]),
                            )
                        )
                    )
                # Resumed steps have already been paid. CallBudget and the shared
                # reservation gate still admit every missing billable operation.
                preflight = sum(
                    cost["providers"][job.spec.provider]["per_run_usd"]
                    for job in todo
                    if job.spec.run_key not in started
                )
            if preflight > cal.budget.usd_total - already.total:
                raise BudgetCapReached("white-box estimate exceeds the remaining experiment budget")
            if preflight > cal.budget.confirm_above_usd and (
                approve_usd is None or approve_usd < preflight
            ):
                raise CheckpointRequired(
                    f"approve the white-box estimate with --approve-usd {preflight:.2f}"
                )
            pending_providers = {job.spec.provider for job in todo}
            for selected in configs:
                if selected.name not in pending_providers:
                    continue
                assert selected.whitebox is not None
                cfg = cal.search_engines[selected.whitebox.search]
                envs = [
                    selected.api_key_env,
                    extractor_provider(cal, selected.name).api_key_env,
                ]
                if not replay_mode:
                    envs.append(cfg.api_key_env)
                for env in envs:
                    if not os.environ.get(env):
                        raise ConfigError(f"missing key in {env}")
                if (
                    not replay_mode
                    and selected.whitebox.search == "brave"
                    and not cfg.storage_rights
                ):
                    raise ConfigError("Brave private recording requires storage_rights: true")
            if before_collection:
                before_collection()
            await _register(ledger, study)
            await ledger.plan(j.spec for j in jobs)
            budget = CallBudget(
                Caps(
                    cal.budget.usd_total,
                    cal.budget.usd_per_provider,
                    approve_usd if approve_usd is not None else cal.budget.confirm_above_usd,
                ),
                already,
            )
            for index, job in enumerate(todo):
                p = cal.provider(job.spec.provider)
                assert p is not None
                assert p.whitebox is not None
                if p.name in capped or (
                    {p.name, p.whitebox.search, extractor_provider(cal, p.name).name} & unavailable
                ):
                    continue
                try:
                    branch = None
                    edits = dialogue_page.edits if dialogue_page else page_edits
                    if dialogue_page and dialogue_page.fork_node == job.spec.intent_id:
                        assert dialogue_page.fork_blob is not None
                        branch = load_state(blobs, dialogue_page.fork_blob)
                        branch = branch.with_pages(edits, p.whitebox.page_chars)
                    if job.spec.fork_id:
                        with engine.connect() as conn:
                            digest = control_exposures(
                                conn, [job.spec.fork_id], valid_only=True
                            ).get(job.spec.fork_id)
                        if digest is None:
                            continue
                        branch = load_state(blobs, digest)
                        if page_variants and job.spec.arm:
                            edits = page_variants[job.spec.arm]
                            branch = branch.with_pages(edits, p.whitebox.page_chars)
                    if not replay_mode and not (page_edits or dialogue_page):
                        check_window(engine, study, phase, dt.datetime.now(dt.UTC))
                    await one(
                        job,
                        study,
                        ledger,
                        budget,
                        p,
                        model_factory=model_factory,
                        llm_factory=llm_factory,
                        search_factory=search_factory,
                        fetch_factory=fetch_factory,
                        replay=sources.get(job.spec.run_key),
                        edits=edits,
                        resume=branch,
                        apply_edit=bool(dialogue_page and dialogue_page.treated),
                    )
                except ProviderCapReached as exc:
                    capped.add(p.name)
                    errors.append(short_error(str(exc)))
                    stop = exc
                except BudgetCapReached as exc:
                    stop = exc
                    break
                except ProviderUnavailable as exc:
                    unavailable.add(exc.provider)
                    errors.append(short_error(str(exc)))
                except (StorageError, ConfigError):
                    raise
                except Exception as exc:
                    errors.append(short_error(f"{p.name}: {type(exc).__name__}: {exc}"))
                echo(f"  [{index + 1}/{len(todo)}] ${budget.session:.4f} booked")
        report = {}
        # Agreement has a single cumulative report across both harnesses. The
        # completed web events and costs are already durable in the ledger.
        if phase != "agreement" and not page_edits and not study.buyer_turns:
            report = write_report(
                engine,
                study,
                jobs,
                names,
                phase,
                booked=budget.session,
                unknown=budget.unknown,
                errors=errors,
                unavailable=sorted(unavailable),
                capped=sorted(capped),
                replay_sources=sources,
                echo=echo,
            )
        if stop:
            raise stop
        if unavailable:
            raise ProvidersUnavailable(
                "white-box API access unavailable: " + ", ".join(sorted(unavailable)), unavailable
            )
        if smoke and not replay_mode:
            from brao.calibration.agreement_plan import after_smoke

            after_smoke(study, engine, names, echo)
        return report
    finally:
        engine.dispose()
