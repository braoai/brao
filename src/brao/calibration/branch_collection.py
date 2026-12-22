"""Collect independent assigned starts and recover missing steps from their ledgers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import Any

from sqlalchemy import Connection, func, select

from brao.answer.discovery import parse_discovery
from brao.answer.extractor import MAX_TOKENS, extract, extraction_prompt
from brao.answer.mentions import persist_evidence, response_object
from brao.answer.products import read_products
from brao.budget.guard import Caps, collection_cost_rows, spent
from brao.calibration.buyer_tree import DialogueRunner, Reply
from brao.category import buyer_selector
from brao.config.calibration import extractor_provider
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError, ProvidersUnavailable
from brao.llm.factory import make_llm
from brao.runners.jobs import Job
from brao.runners.study import Study
from brao.runners.whitebox.costs import CallBudget, llm_reserve
from brao.storage import schema as t
from brao.storage.ledger import Ledger, RunSpec

Observation = dict[str, Any]


def provider_workers(study: Study, provider: str, jobs: int | None) -> int:
    limit = next((n for name, n in study.cal.design.concurrency.items() if name == provider), 1)
    if jobs is not None and not 1 <= jobs <= limit:
        raise ConfigError(f"--jobs must be between 1 and the configured provider limit {limit}")
    return jobs or limit


def measured_buyer_peak(
    conn: Connection, experiment: str, stage: str, provider: str, harness_hash: str
) -> float | None:
    r, costs = t.runs.c, t.costs.c
    settled = (
        select(func.sum(costs.usd).label("usd"))
        .select_from(t.runs.join(t.costs))
        .where(
            r.experiment == experiment,
            r.phase.in_((stage, "smoke")),
            r.provider == provider,
            r.harness == "bb",
            r.harness_hash == harness_hash,
            r.status == "done",
            costs.attempt == r.attempt,
            collection_cost_rows(),
        )
        .group_by(r.run_key)
        .having(
            func.count().filter(costs.kind == "estimate") == 0,
            func.count().filter(costs.kind == "llm", costs.provider == provider) > 0,
            func.count() == func.count(costs.usd),
        )
        .subquery()
    )
    value = conn.scalar(select(func.max(settled.c.usd)))
    return float(value) if value is not None else None


async def collect_starts(
    assignments: Sequence[tuple[int, int]],
    jobs: int,
    adaptive: bool,
    remaining: Callable[[], float],
    observe: Callable[[int, int, bool], Awaitable[Observation | None]],
    save: Callable[[int, Observation], None],
) -> None:
    """Drain in-flight starts on a failure. Unassigned starts keep their frozen indices."""
    work = iter(assignments)
    stop = False
    deferred: list[tuple[int, int]] = []
    budget_errors: list[BudgetCapReached | CheckpointRequired] = []
    step_pending = False

    async def worker() -> None:
        nonlocal stop, step_pending
        try:
            async with buyer_selector.local_session(adaptive and remaining() > 0):
                while not stop:
                    assignment = next(work, None)
                    if assignment is None:
                        return
                    start, order = assignment
                    funded = remaining() > 0
                    try:
                        observation = await observe(start, order, funded)
                    except (BudgetCapReached, CheckpointRequired) as exc:
                        deferred.append(assignment)
                        budget_errors.append(exc)
                        stop = True
                        return
                    if observation is not None:
                        save(start, observation)
                    elif funded:
                        # A retryable step failed. Avoid buying a wave of failures
                        # during an outage. Each active worker still saves its result.
                        stop = True
                        step_pending = True
        except BaseException:
            stop = True
            raise

    results = await asyncio.gather(
        *(worker() for _ in range(min(jobs, len(assignments)))), return_exceptions=True
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result
    if budget_errors:
        if jobs == 1 or len(assignments) == 1 or step_pending or remaining() <= 0:
            raise budget_errors[0]
        # Concurrent calls may temporarily hold the balance needed by another
        # worker. After settlement, give the deferred assignments one serial pass.
        await collect_starts([*deferred, *work], 1, adaptive, remaining, observe, save)


async def recover_extraction(
    runner: DialogueRunner, job: Job, buyer: Reply, *, collect: bool
) -> tuple[Reply, bool]:
    """Recover a saved answer's extraction, keeping its original text and independent run."""
    return await recover_saved_extraction(
        runner.tree.study,
        runner.ledger,
        job,
        buyer,
        runner.read,
        runner.remaining,
        phase=runner.phase,
        collect=collect,
    )


async def recover_saved_extraction(
    study: Study,
    ledger: Ledger,
    job: Job,
    buyer: Reply,
    read: Callable[[RunSpec], Reply | None],
    remaining: Callable[[], float],
    *,
    phase: str,
    collect: bool,
) -> tuple[Reply, bool]:
    assert buyer.text is not None
    assert buyer.row.answer_blob
    spec = replace(job.spec, phase=phase + "-extraction", fork_id=buyer.row.answer_blob)
    roles = study.vendor_role_template(job.spec.intent_id)
    template = study.extraction_template(roles)
    prior = read(spec)
    if collect and (prior is None or prior.retryable(study)):
        ext = extractor_provider(study.cal, job.spec.provider)
        prompt = extraction_prompt(
            buyer.text,
            template,
            study.cat.category.name,
            study.mention_target,
            discovery=roles is not None,
        )
        reserve = llm_reserve(study.pricing, ext.model, prompt, MAX_TOKENS)
        caps = study.cal.budget
        budget = CallBudget(
            Caps(caps.usd_total, caps.usd_per_provider, remaining()),
            spent(ledger.engine, spec.experiment),
        )
        budget.ensure(job.spec.provider, reserve)
        llm = make_llm(ext.model, ext.api_key_env)
        await ledger.plan([spec])
        handle = await ledger.start(spec)
        if handle.attempt == 1:
            # A successful first repair may replace every disputed row. Keep
            # the original once and tie it to the exact saved reply.
            unresolved = [
                row
                for row in (buyer.mention_evidence or {}).get("entities", [])
                if row.get("issue") or row.get("rank_issue")
            ]
            if unresolved:
                await handle.event(
                    "extraction.retry_issues",
                    origin="original",
                    source_attempt=buyer.row.attempt,
                    source_run_key=job.spec.run_key,
                    source_answer_blob=buyer.row.answer_blob,
                    evidence=await persist_evidence(handle, {"entities": unresolved}),
                )
        try:
            answer = buyer.text
            result = await budget.call(
                handle,
                reserve,
                ext.model,
                lambda: extract(
                    answer,
                    category_name=study.cat.category.name,
                    template=template,
                    discovery=roles is not None,
                    mention_target=study.mention_target,
                    llm=llm,
                    model=ext.model,
                ),
                lambda r: r.usage,
            )
        except BudgetCapReached:
            await handle.defer()
            raise
        # A failed run has no answer blob, and the next retry replaces its
        # run status. Keep the disputed rows on this immutable attempt instead.
        evidence = result.company_mention or {}
        disputed = [
            row for row in evidence.get("entities", []) if row.get("issue") or row.get("rank_issue")
        ]
        if disputed:
            await handle.event(
                "extraction.retry_issues",
                source_run_key=job.spec.run_key,
                source_answer_blob=buyer.row.answer_blob,
                evidence=await persist_evidence(handle, {"entities": disputed}),
                extraction_response_blob=(
                    await handle.blob(result.response, "text/plain") if result.response else None
                ),
            )
        if result.names is None and not result.product_grade:
            await handle.fail(result.error or "extraction failed")
            if result.unavailable_provider:
                raise ProvidersUnavailable(
                    result.error or "extractor unavailable", {result.unavailable_provider}
                )
        else:
            await handle.finish(
                result.names or [],
                answer=result.response,
                extraction=result.method,
                model_version=result.model,
            )
        prior = read(spec)
    if prior and (prior.ids is not None or getattr(prior.row, "extraction", None) == "partial"):
        grade = None
        partial_rivals = None
        if study.mention_target and not study.mention_target.legacy and prior.text:
            if buyer.ids is not None and prior.ids != buyer.ids:
                # A repair cannot combine one model's role with a different ordering.
                return buyer, True
            products = read_products(response_object(prior.text), buyer.text, study.mention_target)
            grade = products.grade
            if roles:
                partial_rivals = products.partial_rivals
            if buyer.product_grade:
                old = buyer.mention_evidence or {}
                if roles and products.can_complete_pool(
                    study.mention_target.name, buyer.product_grade, old.get("role")
                ):
                    preserved = dict(buyer.product_grade)
                    preserved.pop("competitor_issue", None)
                    return replace(
                        buyer,
                        vendors=products.vendors,
                        # Show the evidence that actually supplied the repaired
                        # rival pool. Keep any reviewed seller label unchanged.
                        mention_evidence=(
                            {
                                **old,
                                "entities": products.evidence["entities"],
                                "pool_repaired": True,
                            }
                            if products.evidence and products.evidence.get("entities")
                            else buyer.mention_evidence
                        ),
                        product_grade=preserved,
                        partial_rivals=None,
                    ), True
                return buyer, True
        vendors = (
            parse_discovery(prior.text, buyer.text, study.mention_target)
            if roles and prior.text is not None
            else None
        )
        mention = buyer.mention_evidence
        if (
            study.mention_target
            and prior.text is not None
            and not (mention and "reviewer" in mention)
        ):
            mention = study.mention_target.evidence(response_object(prior.text), buyer.text)
        # A mention-only repair must preserve the purchase options and ranks already scored.
        return replace(
            buyer,
            ids=buyer.ids if buyer.ids is not None else prior.ids,
            vendors=buyer.vendors if buyer.vendors is not None else vendors,
            partial_rivals=partial_rivals if buyer.vendors is None else None,
            mention_evidence=mention,
            product_grade=grade,
        ), True
    return buyer, bool(prior and prior.settled(study))
