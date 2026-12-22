"""Append-only extraction revisions for saved buyer answers."""

from __future__ import annotations

import datetime as dt
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, delete, func, insert, select, update

from brao.answer.buyer_revisions import BuyerSelection
from brao.answer.discovery import CONTROL_PHASE
from brao.answer.extractor import MAX_TOKENS, Extraction, extract, extraction_prompt
from brao.budget.guard import BudgetGuard, Caps, spent
from brao.budget.pricing import Usage
from brao.config.calibration import extractor_provider
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import (
    BraoError,
    BudgetCapReached,
    CheckpointRequired,
    ConfigError,
    ProviderCapReached,
)
from brao.llm.base import LLM
from brao.llm.factory import make_llm
from brao.redact import redact
from brao.runners.study import Study, load_study
from brao.runners.whitebox.costs import llm_reserve
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine, read_connection, utc_now
from brao.storage.ledger import Ledger, clean, short_error

MAX_EXTRACTION_ATTEMPTS = 3
EXTRACTION_VERSION = "shortlist-extractor-v1"


def definition(study: Study, *, discovery: bool = False) -> dict[str, Any]:
    return {
        **study.mention_design,
        "version": "vendor-discovery-v1" if discovery else EXTRACTION_VERSION,
        "full_list": True,
        "category": study.cat.category.name,
        "template_sha256": sha256_hex(study.extractor_prompt),
        "models": {
            p.name: extractor_provider(study.cal, p.name).model for p in study.cal.providers
        },
        "max_tokens": MAX_TOKENS,
        "effort": "low",
    }


def source_runs(
    study: Study,
    engine: Engine,
    *,
    phase: str,
    providers: Sequence[str] | None = None,
    run_keys: Sequence[str] | None = None,
    include_successful: bool = False,
) -> list[dict[str, Any]]:
    """Train answers only. Scope is explicit; never read held-out response blobs for audits."""
    names = set(providers or [p.name for p in study.cal.providers])
    unknown = names - {p.name for p in study.cal.providers}
    if unknown:
        raise ConfigError(f"providers not configured: {sorted(unknown)}")
    train = [i.id for i in study.intents if i.split == "train"]
    query = select(t.runs).where(
        t.runs.c.experiment == study.cal.experiment.name,
        t.runs.c.category == study.cat.category.id,
        t.runs.c.phase == phase,
        t.runs.c.harness == "bb",
        t.runs.c.provider.in_(names),
        t.runs.c.intent_id.in_(train),
        t.runs.c.status == "done",
        t.runs.c.answer_blob.is_not(None),
        t.runs.c.extraction.in_(("failed", "extractor") if include_successful else ("failed",)),
    )
    if run_keys is not None:
        query = query.where(t.runs.c.run_key.in_(run_keys))
    with engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(query.order_by(t.runs.c.run_key)).mappings()]
        # A config cannot relabel recorded holdout as train. Refuse ambiguous registry snapshots
        # as well: repeating a split-sensitive operation needs the original frozen pack.
        stored = conn.execute(
            select(t.intents.c.intent_id, t.intents.c.intents_hash, t.intents.c.split).where(
                t.intents.c.category == study.cat.category.id
            )
        ).all()
    for row in rows:
        matching = [r for r in stored if r.intent_id == row["intent_id"]]
        if not matching or any(r.split != "train" for r in matching):
            raise ConfigError(f"{row['run_key']}: recorded intent is not unambiguously train")
        if not any(r.intents_hash == study.intents_hash for r in matching):
            raise ConfigError("use the original frozen intents for extraction/audit")
    if run_keys is not None and set(run_keys) != {r["run_key"] for r in rows}:
        raise ConfigError(
            "some requested runs are outside this experiment/phase/train selection "
            "or have no eligible saved answer; use --include-successful if needed"
        )
    return rows


def failed_control_runs(study: Study, engine: Engine, keys: Sequence[str]) -> list[dict[str, Any]]:
    """Only failed extractions of completed replies from the frozen native control."""
    query = select(t.runs).where(
        t.runs.c.experiment == study.cal.experiment.name,
        t.runs.c.category == study.cat.category.id,
        t.runs.c.phase == CONTROL_PHASE,
        t.runs.c.harness == "bb",
        t.runs.c.status == "done",
        t.runs.c.extraction == "failed",
        t.runs.c.answer_blob.is_not(None),
    )
    with engine.connect() as conn:
        return [
            dict(row)
            for start in range(0, len(keys), 500)
            for row in conn.execute(
                query.where(t.runs.c.run_key.in_(keys[start : start + 500])).order_by(
                    t.runs.c.run_key
                )
            ).mappings()
        ]


def revision_rows(
    engine: Engine | Connection, revision: str, *, experiment: str | None = None
) -> dict[str, dict[str, Any]]:
    """Latest attempt per run of an explicitly chosen revision; failures never fall back."""
    with read_connection(engine) as conn:
        attempts = t.answer_extractions.c
        query = select(t.answer_extractions).where(attempts.revision == revision)
        if experiment is not None:
            query = query.join(t.runs, t.runs.c.run_key == attempts.run_key).where(
                t.runs.c.experiment == experiment,
                t.runs.c.answer_blob == attempts.answer_blob,
                t.runs.c.attempt == attempts.run_attempt,
            )
        rows = conn.execute(query.order_by(attempts.created_at, attempts.attempt)).mappings()
        return {r["run_key"]: dict(r) for r in rows}


@dataclass
class ReextractReport:
    revision: str
    definition: dict[str, Any]
    selected: int
    todo: int
    estimate_usd: float
    done: int = 0
    partial: int = 0
    failed: int = 0
    skipped: int = 0
    given_up: int = 0
    usd: float = 0.0
    selected_revision_usd: float | None = None
    mention_unknown: int | None = None
    unavailable: dict[str, str] = field(default_factory=dict)
    results: list[dict[str, Any]] = field(default_factory=list)


async def reextract(
    path: Path,
    *,
    phase: str,
    providers: Sequence[str] | None = None,
    run_keys: Sequence[str] | None = None,
    include_successful: bool = False,
    dry_run: bool = False,
    approve_usd: float | None = None,
    echo: Callable[[str], None] = print,
    llm_factory: Callable[[str, str], LLM] = make_llm,
    today: dt.date | None = None,
    control_study: Study | None = None,
    buyer: BuyerSelection | None = None,
) -> ReextractReport:
    study = buyer.study if buyer else control_study or load_study(path)
    discovery = control_study is not None
    spec = definition(study, discovery=discovery)
    if buyer:
        spec.update(buyer.protocol())
    revision = sha256_hex(canonical_json(spec))
    paths = storage_paths(study.calibration)
    engine = open_engine(paths.db, read_only=dry_run and (discovery or buyer is not None))
    blobs = BlobStore.local(paths.blobs)
    try:
        if buyer:
            sources = buyer.sources(engine, run_keys, include_successful)
        elif discovery:
            if phase != CONTROL_PHASE or run_keys is None:
                raise ConfigError("control extraction requires the run keys of a frozen control")
            sources = failed_control_runs(study, engine, run_keys)
        else:
            sources = source_runs(
                study,
                engine,
                phase=phase,
                providers=providers,
                run_keys=run_keys,
                include_successful=include_successful,
            )
        previous = revision_rows(engine, revision, experiment=study.cal.experiment.name)
        todo = []
        exhausted = 0
        matcher = study.product_matcher()
        for row in sources:
            old = previous.get(row["run_key"])
            if (
                old
                and old["answer_blob"] == row["answer_blob"]
                and old["run_attempt"] == row["attempt"]
            ):
                if old["status"] in ("done", "partial"):
                    if not buyer or not study.mention_target:
                        continue
                    issue = buyer.result(row, old, blobs, matcher).get("mention_issue")
                    if issue in (None, "ambiguous_referent"):
                        continue
                if old["attempt"] >= MAX_EXTRACTION_ATTEMPTS:
                    exhausted += 1
                    continue
            todo.append(row)
        configs = {row["provider"]: extractor_provider(study.cal, row["provider"]) for row in todo}
        problems = study.pricing.problems(
            [("llm", p.model) for p in configs.values()], today=today or dt.date.today()
        )
        if problems:
            raise ConfigError("cannot price extraction: " + "; ".join(problems))
        prompts: dict[str, str] = {}
        priors: dict[str, float] = {}
        answer_prices: dict[str, float] = {}
        for row in todo:
            answer = blobs.get(row["answer_blob"]).decode("utf-8")
            prompt = extraction_prompt(
                answer,
                study.extraction_template(row.get("role_template")),
                study.cat.category.name,
                study.mention_target,
                discovery=discovery or bool(row.get("role_template")),
            )
            prompts[row["run_key"]] = prompt
            provider = configs[row["provider"]]
            prior: float | None
            if buyer:
                prior = llm_reserve(study.pricing, provider.model, prompt, MAX_TOKENS)
                answer_prices[row["run_key"]] = prior
            else:
                prior = study.pricing.cost(
                    Usage(
                        "llm",
                        provider.name,
                        provider.model,
                        max(3000, math.ceil(len(prompt.encode("utf-8")) / 3)),
                        MAX_TOKENS,
                    )
                )
            assert prior is not None
            priors[row["provider"]] = max(priors.get(row["provider"], 0), prior)
        estimate = (
            sum(answer_prices.values()) if buyer else sum(priors[r["provider"]] for r in todo)
        )
        report = ReextractReport(
            revision, spec, len(sources), len(todo), estimate, given_up=exhausted
        )
        scope = " and ".join(buyer.stages) if buyer else "control" if discovery else "train"
        echo(
            f"extraction revision {revision}: {len(todo)}/{len(sources)} saved {scope} answers; "
            f"estimate ${estimate:.4f}; {exhausted} given up; no buyer requests"
        )
        if dry_run:
            return report
        missing = {p.api_key_env for p in configs.values() if not os.environ.get(p.api_key_env)}
        if missing:
            raise ConfigError(f"set {', '.join(sorted(missing))} in the environment")
        already = spent(engine, study.cal.experiment.name)
        budget = study.cal.budget
        if estimate > budget.usd_total - already.total:
            raise BudgetCapReached("extraction estimate exceeds the remaining experiment budget")
        cap = approve_usd if approve_usd is not None else budget.confirm_above_usd
        if estimate > cap:
            raise CheckpointRequired(
                f"extraction estimate ${estimate:.4f} exceeds invocation "
                f"approval ${cap:.2f}; use --approve-usd after review"
            )
        guard = BudgetGuard(Caps(budget.usd_total, budget.usd_per_provider, cap), already, priors)
        clients: dict[str, LLM] = {}
        stop: BudgetCapReached | None = None
        provider_stops: dict[str, ProviderCapReached] = {}
        async with Ledger(engine, blobs, study.pricing) as ledger:
            definition_blob = await ledger.put_blob(canonical_json(spec), "application/json")
            for row in todo:
                origin = row["provider"]
                provider = configs[origin]
                if provider.name in report.unavailable or origin in provider_stops or stop:
                    report.skipped += 1
                    continue
                try:
                    if buyer:
                        # Each source text has its own price. The guard still retains the
                        # most expensive observed result when admitting a subsequent call.
                        guard.reserve[origin] = answer_prices[row["run_key"]]
                    reserved = guard.admit(origin)
                except ProviderCapReached as exc:
                    provider_stops[origin] = exc
                    report.skipped += 1
                    continue
                except BudgetCapReached as exc:
                    stop = exc
                    report.skipped += 1
                    continue
                key = sha256_hex(
                    canonical_json([row["run_key"], row["attempt"], row["answer_blob"], revision])
                )
                old = previous.get(row["run_key"])
                attempt = old["attempt"] + 1 if old and old["extraction_key"] == key else 1
                extraction_id = sha256_hex(f"{key}:{attempt}")
                prompt_blob = await ledger.put_blob(prompts[row["run_key"]], "text/plain")
                record = {
                    "extraction_id": extraction_id,
                    "extraction_key": key,
                    "run_key": row["run_key"],
                    "run_attempt": row["attempt"],
                    "answer_blob": row["answer_blob"],
                    "revision": revision,
                    "definition_blob": definition_blob,
                    "attempt": attempt,
                    "status": "running",
                    "requested_model": provider.model,
                    "prompt_blob": prompt_blob,
                    "created_at": utc_now(),
                }

                def begin(conn: Connection, record: dict[str, Any] = record) -> None:
                    conn.execute(insert(t.answer_extractions).values(**record))

                await ledger.writer.submit(begin)
                await ledger.writer.flush()
                if provider.model not in clients:
                    clients[provider.model] = llm_factory(provider.model, provider.api_key_env)
                await ledger.record_cost(
                    Usage("estimate", provider.name, f"pending:{provider.model}"),
                    experiment=row["experiment"],
                    run_key=row["run_key"],
                    attempt=row["attempt"],
                    extraction_id=extraction_id,
                    usd=reserved,
                )
                try:
                    result = await extract(
                        blobs.get(row["answer_blob"]).decode("utf-8"),
                        category_name=study.cat.category.name,
                        template=study.extraction_template(row.get("role_template")),
                        discovery=discovery or bool(row.get("role_template")),
                        mention_target=study.mention_target,
                        llm=clients[provider.model],
                        model=provider.model,
                    )
                except Exception as exc:
                    result = Extraction(
                        None,
                        "failed",
                        provider.model,
                        (),
                        cost_unknown=True,
                        error=short_error(f"{type(exc).__name__}: {exc}"),
                    )
                usd = 0.0
                unknown = result.cost_unknown
                for usage in result.usage:
                    cost = await ledger.record_cost(
                        usage,
                        experiment=row["experiment"],
                        run_key=row["run_key"],
                        attempt=row["attempt"],
                        extraction_id=extraction_id,
                    )
                    usd += cost or 0
                    unknown |= cost is None
                if unknown:
                    usd += reserved
                guard.settle(origin, reserved, usd)
                report.usd += usd
                response_blob = (
                    await ledger.put_blob(result.response, "text/plain")
                    if result.response is not None
                    else None
                )
                values = clean(
                    {
                        "status": "partial"
                        if result.method == "partial"
                        else "done"
                        if result.names is not None
                        else "failed",
                        "names": result.names,
                        "served_model": result.model,
                        "response_blob": response_blob,
                        "error": short_error(result.error) if result.error else None,
                        "finished_at": utc_now(),
                    }
                )

                def finish(
                    conn: Connection,
                    values: dict[str, Any] = values,
                    eid: str = extraction_id,
                    unknown: bool = unknown,
                    model: str = provider.model,
                ) -> None:
                    # The reservation survives interruption. Settle only this extraction's
                    # provisional cost, after any returned usage has been durably booked.
                    pending = conn.execute(
                        select(t.costs.c.cost_id)
                        .join(t.extraction_costs)
                        .where(
                            t.extraction_costs.c.extraction_id == eid,
                            t.costs.c.kind == "estimate",
                            t.costs.c.item == f"pending:{model}",
                        )
                    ).scalar_one()
                    if unknown:
                        conn.execute(
                            update(t.costs)
                            .where(t.costs.c.cost_id == pending)
                            .values(item=f"unknown:{model}")
                        )
                    else:
                        conn.execute(
                            delete(t.extraction_costs).where(
                                t.extraction_costs.c.cost_id == pending
                            )
                        )
                        conn.execute(delete(t.costs).where(t.costs.c.cost_id == pending))
                    conn.execute(
                        update(t.answer_extractions)
                        .where(t.answer_extractions.c.extraction_id == eid)
                        .values(**values)
                    )

                await ledger.writer.submit(finish)
                await ledger.writer.flush()
                if result.method == "partial":
                    report.partial += 1
                elif result.names is None:
                    report.failed += 1
                else:
                    report.done += 1
                if result.unavailable_provider:
                    report.unavailable[result.unavailable_provider] = redact(
                        result.error or "access unavailable"
                    )
                echo(
                    f"  {origin} reply · extractor {provider.model} · {values['status']} "
                    f"· ${report.usd:.4f} spent"
                )
        current = revision_rows(engine, revision, experiment=study.cal.experiment.name)
        if buyer:
            # A later report or a different stage selection may reuse a funded attempt.
            # Include all charges for this revision of each selected source answer.
            with engine.connect() as conn:
                costs = {
                    key: float(amount)
                    for key, amount in conn.execute(
                        select(t.answer_extractions.c.run_key, func.sum(t.costs.c.usd))
                        .select_from(t.answer_extractions.join(t.extraction_costs).join(t.costs))
                        .where(
                            t.answer_extractions.c.revision == revision,
                            t.costs.c.experiment == study.cal.experiment.name,
                        )
                        .group_by(t.answer_extractions.c.run_key)
                    )
                }
            report.selected_revision_usd = sum(costs.get(row["run_key"], 0.0) for row in sources)
        for source in sources:
            latest = current.get(source["run_key"])
            report.results.append(
                {
                    "run_key": source["run_key"],
                    "provider": source["provider"],
                    "source_answer_blob": source["answer_blob"],
                    "status": latest["status"] if latest else "missing",
                    "names": latest["names"] if latest else None,
                    "extraction_id": latest["extraction_id"] if latest else None,
                    **(buyer.result(source, latest, blobs, matcher) if buyer else {}),
                }
            )
        from brao.calibration.agreement_plan import save

        if buyer and study.mention_target:
            report.mention_unknown = sum(row["mentioned"] is None for row in report.results)
            echo(
                f"Contextual mentions: {len(report.results) - report.mention_unknown} known, "
                f"{report.mention_unknown} unknown. Inspect mention_issue for each unknown."
            )
            incomplete_pools = sum("competitor_issue" in r for r in report.results)
            echo(
                f"Recommended unknown {sum(r['recommended'] is None for r in report.results)}"
                f" · uncertain ranks {sum('rank_issue' in r for r in report.results)}"
                f" · incomplete competitor lists {incomplete_pools}"
            )
        label = phase
        if buyer:
            label = "-".join([*buyer.stages, buyer.box, *buyer.providers])
            if buyer.buyer_mode:
                label += "-" + buyer.buyer_mode
            if not include_successful:
                label += "-failed"
            if run_keys:
                label += "-" + sha256_hex(canonical_json(sorted(set(run_keys))))[:16]
        filename = f"extractions/{label}-{revision}.json"
        save(study, filename, asdict(report))
        report_path = study.calibration.resolve(study.cal.report.out) / filename
        echo(f"  written: {report_path}")
        if report.selected_revision_usd is not None:
            echo(
                f"  Selected revision spent ${report.selected_revision_usd:.4f} across attempts "
                f"(${report.usd:.4f} this invocation)."
            )
        if not discovery:
            echo("  Original shortlists unchanged; select revision explicitly.")
        if stop:
            raise stop
        if provider_stops:
            raise next(iter(provider_stops.values()))
        if report.unavailable or report.failed or report.given_up:
            raise BraoError("extraction incomplete; inspect the saved report before resuming")
        return report
    finally:
        engine.dispose()
