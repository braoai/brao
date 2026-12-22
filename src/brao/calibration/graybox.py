"""Paired page experiments with native buyer questions and provider-specific graybox tools."""

from __future__ import annotations

import datetime as dt
import json
import math
from collections import Counter
from collections.abc import Callable
from contextlib import AsyncExitStack, ExitStack
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, func, select
from sqlalchemy.dialects.sqlite import insert

from brao.budget.guard import spent
from brao.budget.pricing import Usage, UsageKind
from brao.calibration import agreement_summary as agreement
from brao.calibration import graybox_native, graybox_protocol
from brao.calibration import verification_metrics as vm
from brao.calibration.agreement import CollectionInProgress, collection_lock
from brao.calibration.answer_verification import assigned_modules, attach_saved, rules_for
from brao.calibration.branch_collection import (
    collect_starts,
    provider_workers,
    recover_saved_extraction,
)
from brao.calibration.buyer_tree import Reply, read_saved_reply
from brao.calibration.company import prepare_page_screen
from brao.calibration.company_check import (
    bind_check_plan,
    load_check,
    read_check_plan,
    saved_check_plan,
)
from brao.calibration.dialogue_observations import stage_cost
from brao.calibration.extraction_audit import attach_retry_issues
from brao.calibration.fixed_pairs import collect_fixed_pairs
from brao.calibration.funnel_graph import write_graph_report
from brao.calibration.funnel_reader import QuestionGraph, read_funnel
from brao.calibration.graybox_actions import action_plan
from brao.calibration.graybox_context import (
    PageSnapshots,
    SnapshotUnavailable,
    TurnContext,
    page_versions,
)
from brao.calibration.graybox_cost import ReplayPrice, forecast_settings, native_reply_cost
from brao.calibration.graybox_documents import (
    Documents,
    include_html_metadata,
    prepare_documents,
    snapshot_media,
    source_url,
)
from brao.calibration.graybox_format import replies
from brao.calibration.graybox_report import delivered_fragments, make_report
from brao.calibration.graybox_sources import (
    NativeDialogue,
    NativeTurn,
    native_pool,
)
from brao.calibration.graybox_verification import (
    attach_grades,
    restore_web_evidence,
    verification_view,
)
from brao.calibration.levels import error_probability
from brao.calibration.order_catalog import OrderCatalog
from brao.calibration.order_funnel_query import OrderFunnel
from brao.calibration.paired_goal import (
    checks_after_each_pair,
    describe_plan,
    plan_forecast,
    price_fixed_sample,
    primary_plan,
    verdict,
)
from brao.calibration.paired_score import METHOD as PAIRED_SCORE
from brao.calibration.report_folder import publish_entry, report_entry
from brao.calibration.routed_scenarios import mentioned_policy
from brao.calibration.scenario_funnel import ScenarioFunnel
from brao.calibration.scenario_pool import ScenarioPool
from brao.category import buyer_selector
from brao.category.dialogues import BuyerTurn
from brao.category.mentioned_competitors import MentionedComparison, RoutingReply
from brao.category.scenario_policy import assigned_paths
from brao.config.briefs import BriefStudy, MentionedComparisonModule
from brao.config.calibration import Provider, extractor_provider
from brao.config.hashing import canonical_json, harness_hash, sha256_hex
from brao.errors import (
    BudgetCapReached,
    CheckpointRequired,
    ConfigError,
    ProvidersUnavailable,
    ReservationDenied,
)
from brao.llm.anthropic import anthropic_client
from brao.llm.factory import make_llm
from brao.llm.openai import openai_client
from brao.redact import redact
from brao.runners.blackbox import measure
from brao.runners.blackbox.anthropic import (
    CODE_EXECUTION,
    CONTINUATIONS,
    PARALLEL_RECOVERY,
    PageReader,
)
from brao.runners.blackbox.base import RUN_TIMEOUT_S, BlackBoxRunner
from brao.runners.blackbox.claude_diagnostics import program_errors, record_program_results
from brao.runners.blackbox.factory import anthropic_runner
from brao.runners.graybox import OpenAIGraybox
from brao.runners.history import saved_turn
from brao.runners.jobs import Job
from brao.runners.study import Study
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger, RunSpec, shared_allowance
from brao.web.fetch import (
    CLAUDE_EXTRACTOR_VERSION,
    CLAUDE_META,
    FETCH_VERSION,
    SOURCE_EXTRACTOR_VERSION,
    Fetcher,
)

Json = dict[str, Any]
ACTION_METHOD = graybox_protocol.OPENAI
CLAUDE_METHOD = graybox_protocol.ANTHROPIC


def save_progress(engine: Engine, experiment: str, stage: str, number: int, record: Json) -> None:
    with engine.begin() as conn:
        statement = insert(t.dialogue_starts).values(
            experiment=experiment, stage=stage, start=number, observation=record
        )
        conn.execute(
            statement.on_conflict_do_update(
                index_elements=["experiment", "stage", "start"],
                set_={"observation": statement.excluded.observation},
            )
        )


def replay_spec(
    study: Study, stage: str, protocol: str, pair: int, turn: NativeTurn, arm: str, provider: str
) -> RunSpec:
    return RunSpec(
        study.cal.experiment.name,
        stage,
        study.cat.category.id,
        provider,
        "graybox",
        protocol,
        turn.run_key,
        0,
        pair,
        arm=arm,
    )


def _lookup_retries(engine: Engine, experiment: str, stage: str) -> dict[str, int]:
    """Only free model lookups failed before Messages. Never retry a billed turn here."""
    run, cost = t.runs.c, t.costs.c
    charged = (
        select(cost.run_key)
        .where(cost.run_key == run.run_key, cost.attempt == run.attempt)
        .exists()
    )
    with engine.connect() as conn:
        return {
            key: attempt + 1
            for key, attempt in conn.execute(
                select(run.run_key, run.attempt).where(
                    run.experiment == experiment,
                    run.phase == stage,
                    run.provider == "anthropic",
                    run.status == "failed",
                    run.attempt >= 3,
                    run.answer_blob.is_(None),
                    run.error.in_(
                        [
                            "LLMError: Anthropic model lookup failed (APIConnectionError)",
                            "LLMError: Anthropic model lookup failed (APITimeoutError)",
                        ]
                    ),
                    ~charged,
                )
            )
        }


def _claude_search_usage(engine: Engine, experiment: str, stage: str) -> Json:
    """Audit the provider's actual search usage across continuations of a saved reply."""
    # Tool blocks include rejected searches. Only sum charged units on the
    # successful attempt. The spend ledger still includes all failed attempts.
    with engine.connect() as conn:
        charged = conn.scalar(
            select(func.sum(t.costs.c.units))
            .select_from(t.runs.join(t.costs, t.costs.c.run_key == t.runs.c.run_key))
            .where(
                t.runs.c.experiment == experiment,
                t.runs.c.phase == stage,
                t.runs.c.status == "done",
                t.runs.c.attempt == t.costs.c.attempt,
                t.costs.c.item == "anthropic_web_search",
            )
        )
    return {"charged": charged or 0}


def _attach_tool_attempts(
    result: Json, engine: Engine, blobs: BlobStore, experiment: str, stage: str
) -> None:
    """Keep earlier failures visible on retry, outside the measured reply's evidence."""
    with engine.connect() as conn:
        rows = conn.execute(
            select(t.events.c.run_key, t.events.c.attempt, t.events.c.status, t.events.c.attributes)
            .join(t.runs, t.runs.c.run_key == t.events.c.run_key)
            .where(
                t.runs.c.experiment == experiment,
                t.runs.c.phase == stage,
                t.events.c.name == "graybox.run",
            )
            .order_by(t.events.c.attempt)
        ).all()
    attempts: dict[str, list[Json]] = {}
    archives = {}
    for key, attempt, status, attrs in rows:
        digest = attrs.get("tool_trace_blob")
        if digest and (payload := blobs.available_text(digest)):
            trace = json.loads(payload)
            if (
                status == "ok"
                and "program_errors" not in trace
                and attrs.get("raw_blob")
                and (raw := blobs.available_text(attrs["raw_blob"]))
            ):
                trace["program_errors"] = program_errors(json.loads(raw))
            attempts.setdefault(key, []).append({"attempt": attempt, "status": status, **trace})
            continue
        if status == "ok" and attrs.get("raw_blob"):
            archives[key] = (attempt, attrs["raw_blob"])
    for row in result["dialogues"]:
        for turn in row["turns"]:
            for side in ("a", "b", "graybox"):
                reply = replies(turn).get(side)
                if not reply or not (key := reply.get("run_key")):
                    continue
                if key in attempts:
                    reply["tool_attempts"] = attempts[key]
                # Older studies retained raw successful programs in private storage.
                # Export only the diagnostic flags, never stdout or program source.
                if key in archives and reply.get("answer_blob"):
                    pages = [
                        p
                        for p in turn.get("sources", [])
                        if p.get("box", p.get("arm")) == side and p.get("program_id")
                    ]
                    number, archived = archives[key]
                    if raw := blobs.available_text(archived):
                        responses = json.loads(raw)
                        record_program_results(responses, pages)
                        # The raw response can establish a program failure even
                        # when the program stopped before its first web_fetch.
                        if failures := program_errors(responses):
                            reply.setdefault("tool_attempts", []).append(
                                {
                                    "attempt": number,
                                    "status": "ok",
                                    "calls": None,
                                    "trace_source": "saved_response",
                                    "program_errors": failures,
                                }
                            )


def _replay_receipt(
    ledger: Ledger,
    spec: RunSpec,
    reply: Reply,
    company: str,
    observed: RoutingReply,
    *,
    incomplete: bool,
    exhausted: bool = False,
    settled: bool = False,
) -> Json:
    """Pair a reply with the tool receipts from that exact attempt."""
    fetches = {}
    if spec.provider == "anthropic" and reply.row.answer_blob:
        with ledger.engine.connect() as conn:
            attrs = conn.scalar(
                select(t.events.c.attributes).where(
                    t.events.c.run_key == spec.run_key,
                    t.events.c.attempt == reply.row.attempt,
                    t.events.c.name == "graybox.run",
                )
            )
        raw = ledger.blobs.available_text((attrs or {}).get("raw_blob"))
        responses = json.loads(raw) if raw else []
        if not responses or "brao_page_reads" not in responses[-1]:
            raise ConfigError("restore the saved Claude page-read receipt before resuming")
        fetches["page_reads"] = responses[-1]["brao_page_reads"]
        fetches["search_sources"] = responses[-1]["search_sources"]
        fetches["search_queries"] = responses[-1]["search_queries"]
    return {
        **fetches,
        "run_key": spec.run_key,
        "answer_blob": reply.row.answer_blob,
        "status": reply.row.status,
        "extraction": reply.row.extraction,
        "terminal_failure": exhausted,
        "retry_extraction": incomplete and observed.company_recommended is None and not settled,
        "recovered_extraction": incomplete and observed.company_recommended is not None,
        **reply.metrics(company),
        "mentioned": observed.company_mentioned,
        "error": reply.row.error,
    }


def _attach_reply(cell: Json, arm: str, receipt: Json, *, claude: bool) -> None:
    if claude:
        # A retry may stop between arms. Keep each sibling's original page receipts.
        retained = [p for p in cell.get("sources", []) if p.get("arm") != arm]
        retained.extend({**read, "arm": arm} for read in receipt.pop("page_reads", []))
        cell.update(
            sources=retained,
            changed_urls=[item["url"] for item in retained if item.get("changed")],
            shared=False,
        )
    cell[arm] = receipt


async def report_evidence(
    ledger: Ledger,
    study: Study,
    stage: str,
    protocol: str,
    company: str,
    selected: list[NativeDialogue],
    saved: dict[int, Json],
    scores: dict[str, Json],
    provider: str,
    *,
    active: frozenset[int] = frozenset(),
) -> dict[str, str]:
    """Read each unique replay's saved text and mention decision, including repaired extractions."""
    texts: dict[str, str] = {}
    matcher = study.product_matcher()
    read = partial(read_saved_reply, ledger, study, matcher)
    for row in selected:
        record = saved.get(row.number, {})
        cells = record.get("turns", {})
        for turn in row.turns:
            cell = cells.get(str(turn.number), {})
            # A local interruption may leave only the durable run, even before
            # an issue or the first Claude cell reached the pair journal.
            recover_claude = (
                provider == "anthropic" and row.number in saved and row.number not in active
            )
            if str(turn.number) not in cells and not recover_claude:
                continue
            for arm in ("a", "b"):
                if arm == "b" and stage.startswith("graybox-agreement-"):
                    continue
                receipt = cell.get(arm, {})
                key, digest = receipt.get("run_key"), receipt.get("answer_blob")
                if key in scores or (not digest and not record.get("issue") and not recover_claude):
                    continue
                spec = replay_spec(study, stage, protocol, row.number, turn, arm, provider)
                reply = read(spec)
                if not digest:
                    # The answer is committed before the extraction reservation. A budget
                    # stop here can leave an empty cell or a failed attempt in the pair.
                    # Rebuild the view only. Keep the issue and the incomplete pair.
                    if not reply or (key and key != spec.run_key):
                        continue
                    if not reply.text and reply.row.status != "failed":
                        continue
                    if recover_claude:
                        cells[str(turn.number)] = cell
                        if not record.get("issue"):
                            record["issue"] = f"Interrupted before saving turn {turn.number}"
                    if not reply.text:
                        # Access and continuation stops can interrupt Replay.answer
                        # before even the first receipt has reached the pair journal.
                        if recover_claude:
                            cell[arm] = {
                                **receipt,
                                "run_key": spec.run_key,
                                "answer_blob": None,
                                "status": "failed",
                                "error": reply.row.error,
                                "recommended": None,
                                "mentioned": None,
                            }
                        continue
                    key, digest = spec.run_key, reply.row.answer_blob
                    observed = reply.for_routing(company, matcher, study)
                    receipt = _replay_receipt(
                        ledger,
                        spec,
                        reply,
                        company,
                        observed,
                        incomplete=observed.company_recommended is None,
                    )
                    _attach_reply(cell, arm, receipt, claude=provider == "anthropic")
                if reply and reply.text and receipt.get("recovered_extraction"):
                    reply, _ = await recover_saved_extraction(
                        study,
                        ledger,
                        Job(spec, turn.question, None),
                        reply,
                        read,
                        lambda: 0.0,
                        phase=stage,
                        collect=False,
                    )
                texts[digest] = (
                    (reply.text if reply else None) or ledger.blobs.available_text(digest) or ""
                )
                scores[key] = {
                    "mentioned": reply.for_routing(company, matcher, study).company_mentioned
                    if reply
                    else None,
                    **(
                        {"mention_evidence": reply.mention_evidence}
                        if reply and reply.mention_evidence
                        else {}
                    ),
                }
            for item in cell.get("sources", []):
                for digest in delivered_fragments(item, cell).values():
                    if (
                        digest not in texts
                        and (fragment := ledger.blobs.available_text(digest)) is not None
                    ):
                        texts[digest] = fragment
    return texts


def _reader_design(provider: Provider) -> Json:
    """Record the provider's reader in the frozen plan, never select one from a checkpoint."""
    config = provider.graybox
    page = config.page_chars if config else None
    claude = provider.name == "anthropic"
    documents: Json = {
        "version": 2,
        "fetch": FETCH_VERSION,
        "extractor": CLAUDE_EXTRACTOR_VERSION if claude else SOURCE_EXTRACTOR_VERSION,
        "forecast": "cumulative-passages-v1" if claude else "cumulative-actions-v1",
        "markdown": "utf8-text-v1",
        "supplied": "source-before-extraction-v1",
    }
    if not claude:
        turn = config.turn_chars if config else None
        return {
            "method": ACTION_METHOD,
            "documents": documents,
            "action_replay": {
                "version": 1,
                "replace": ["open_page", "find_in_page"],
                "page_chars": page,
                "turn_chars": turn,
                "allocation": "native_length",
                "url_only": "shared_unedited",
                "url_identity": "public-page-v2",
            },
            "page_chars": page,
            "turn_chars": turn,
        }
    documents["html_metadata"] = ["canonical", *("meta-" + name for name in CLAUDE_META), "title"]
    direct = provider.blackbox.tool_execution == "direct"
    return {
        "method": CLAUDE_METHOD,
        "documents": documents,
        "page_result_format": "web_fetch_result-v1",
        "page_callers": ["direct" if direct else CODE_EXECUTION],
        "page_chars": page,
        **({} if direct else {"programmatic_page_chars": page}),
        "continuations": {
            **CONTINUATIONS,
            **({} if direct else {"parallel_recovery": PARALLEL_RECOVERY}),
        },
    }


class Replay:
    def __init__(
        self,
        ledger: Ledger,
        study: Study,
        provider: Provider,
        stage: str,
        protocol: str,
        company: str,
        reply_price: ReplayPrice,
        remaining: Callable[[], float],
        client: Any,
        location: str | None = None,
        page_callers: tuple[str, ...] = ("direct",),
    ) -> None:
        self.ledger, self.study, self.provider = ledger, study, provider
        self.stage, self.protocol, self.company = stage, protocol, company
        self.reply_price, self.remaining = reply_price, remaining
        self.peak_cost = 0.0
        self.client = client
        self.location = location
        self.page_callers = page_callers
        self.matcher = study.product_matcher()
        self.read = partial(read_saved_reply, ledger, study, self.matcher)
        extractor = extractor_provider(study.cal, provider.name)
        self.extractor = measure.Extractor(
            extractor, make_llm(extractor.model, extractor.api_key_env)
        )

    async def answer(
        self,
        row: NativeDialogue,
        turn: NativeTurn,
        arm: str,
        history: list[dict[str, Any]],
        evidence: Json | None,
        reader: PageReader | None = None,
        programmatic_reader: PageReader | None = None,
    ) -> tuple[Json, str | None, RoutingReply]:
        study = self.study
        claude = self.provider.name == "anthropic"
        if claude and reader is None and programmatic_reader is None:
            raise ConfigError("Claude graybox requires a page reader")
        spec = replay_spec(
            study, self.stage, self.protocol, row.number, turn, arm, self.provider.name
        )
        job = Job(spec, turn.question, self.location, history=history)
        state, tries = (await self.ledger.attempts([spec])).get(spec.run_key, ("new", 0))
        if state != "done" and tries < study.attempt_limit(spec.run_key):
            reserve = max(
                self.peak_cost,
                self.reply_price(row, turn.number, history=history, evidence=evidence),
            )
            if self.remaining() + 1e-10 < reserve:
                raise ReservationDenied(
                    f"next graybox reply needs approximately ${reserve:.3f}; "
                    "resume with additional budget"
                )
            await self.ledger.plan([spec])
            summary = measure.Summary(1, 1, {})
            runner: BlackBoxRunner = (
                anthropic_runner(
                    self.provider,
                    page_reader=reader,
                    programmatic_reader=programmatic_reader,
                    client=self.client,
                )
                if claude
                else OpenAIGraybox(self.provider, evidence, turn.number, self.client)
            )
            usage = await measure.measure_reply(
                job,
                study,
                await self.ledger.start(spec),
                runner,
                self.extractor,
                summary,
                reserve,
                direct_page_price=self.reply_price.direct_page_price if claude else None,
            )
            self.peak_cost = max(self.peak_cost, usage)
            if summary.stopped:
                # Only a pre-send denial can be deferred automatically. A
                # paused Claude continuation may have incurred real charges.
                if summary.skipped:
                    raise ReservationDenied(summary.stopped)
                raise BudgetCapReached(summary.stopped)
            if summary.unavailable:
                raise ProvidersUnavailable(
                    "graybox model or extractor unavailable: "
                    + "; ".join(summary.unavailable.values()),
                    set(summary.unavailable),
                )
        reply = self.read(spec)
        if reply is None:
            raise ConfigError("missing graybox run receipt")
        exhausted = False
        if not reply.text:
            state, tries = (await self.ledger.attempts([spec])).get(spec.run_key, ("new", 0))
            exhausted = state == "done" or tries >= study.attempt_limit(spec.run_key)
        incomplete = bool(reply.text and reply.metrics(self.company)["recommended"] is None)
        settled = False
        if incomplete and state == "done":
            reply, settled = await recover_saved_extraction(
                study,
                self.ledger,
                job,
                reply,
                self.read,
                self.remaining,
                phase=self.stage,
                collect=True,
            )
        if reply.text:
            with self.ledger.engine.connect() as conn:
                history.extend(saved_turn(conn, self.ledger.blobs, spec.run_key, reply.row.attempt))
        observed = reply.for_routing(self.company, self.matcher, study)
        if (
            reply.row.answer_blob
            and self.ledger.blobs.available_text(reply.row.answer_blob) is None
        ):
            raise ConfigError("restore the missing saved graybox answer blob before resuming")
        receipt = _replay_receipt(
            self.ledger,
            spec,
            reply,
            self.company,
            observed,
            incomplete=incomplete,
            exhausted=exhausted,
            settled=settled,
        )
        return receipt, reply.text, observed

    def grounded(
        self, policy: MentionedComparison, turn: NativeTurn, prior: list[RoutingReply], repeat: int
    ) -> bool | None:
        assert turn.ending is not None
        current = policy.resolve(
            prior,
            self.matcher,
            seed=0,
            endpoint=turn.run_key,
            repeat=repeat,
            open_question=turn.question,
        )
        if current.kind == "unknown":
            return None
        if current.kind != turn.ending["kind"]:
            return False
        allowed = {policy.identity(self.matcher, n) for n in current.eligible} | {self.company}
        if all(policy.identity(self.matcher, n) in allowed for n in turn.ending.get("options", [])):
            return True
        # A partial pool can support a comparison without establishing
        # whether a specific option in the recorded native question was absent.
        if any(c.get("pool_complete") is False for c in current.conditions):
            return None
        return False

    async def dialogue(
        self,
        row: NativeDialogue,
        record: Json,
        snapshots: PageSnapshots,
        *,
        baseline_only: bool = False,
        closing_policy: MentionedComparison | None = None,
        survey_policies: dict[str, MentionedComparison] | None = None,
    ) -> None:
        history: dict[str, list[dict[str, Any]]] = {"a": [], "b": []}
        observed: dict[str, list[RoutingReply]] = {"a": [], "b": []}
        claude = self.provider.name == "anthropic"
        # Claude can request different URLs in each arm, even on the first question.
        split = claude

        def save() -> None:
            save_progress(
                self.ledger.engine, self.study.cal.experiment.name, self.stage, row.number, record
            )

        record["issue"] = None
        for expected, turn in enumerate(row.turns, 1):
            if (
                turn.number != expected
                or not turn.question
                or (not claude and not turn.replayable())
            ):
                record["terminal"] = True
                record["issue"] = f"incomplete native question or web trace at turn {expected}"
                save()
                return
            context = TurnContext(None, None, [], []) if claude else await snapshots.context(turn)
            split |= bool(context.changed)
            sources = []
            for item in context.sources:
                entry = dict(item)
                for field in ("original_fragment", "variant_fragment"):
                    if field in entry:
                        snippet = entry.pop(field)
                        entry[field + "_blob"] = self.ledger.blobs.put(snippet, "text/plain").sha256
                sources.append(entry)
            cell = record["turns"].setdefault(str(turn.number), {})
            if not claude:
                cell.update(sources=sources, changed_urls=context.changed, shared=not split)
                if context.actions is not None:
                    cell.update(
                        replay_mode="native_results" if context.actions else "no_web",
                        replayed_actions=context.actions,
                    )
                else:
                    cell["replay_mode"] = "url_fallback" if turn.used_web else "no_web"
                save()
            arms = [("a", context.a)] if baseline_only else [("a", context.a), ("b", context.b)]
            for arm, payload in arms:
                policy = closing_policy
                if survey_policies is not None and turn.ending:
                    policy = survey_policies.get(turn.ending.get("part", ""))
                if policy and turn.ending:
                    cell.setdefault("closing_grounded", {})[arm] = self.grounded(
                        policy, turn, observed[arm], row.number
                    )
                if arm == "b" and not split:
                    cell["b"] = cell["a"]
                    history["b"] = list(history["a"])
                    observed["b"] = list(observed["a"])
                    continue
                if claude:
                    reply, text, observation = await self.answer(
                        row,
                        turn,
                        arm,
                        history[arm],
                        None,
                        reader=(
                            partial(snapshots.read_page, arm=arm)
                            if "direct" in self.page_callers
                            else None
                        ),
                        programmatic_reader=(
                            partial(snapshots.read_page, arm=arm)
                            if CODE_EXECUTION in self.page_callers
                            else None
                        ),
                    )
                else:
                    reply, text, observation = await self.answer(
                        row, turn, arm, history[arm], payload
                    )
                _attach_reply(cell, arm, reply, claude=claude)
                observed[arm].append(observation)
                save()
                if not text:
                    record["terminal"] = reply["terminal_failure"]
                    record["issue"] = (
                        f"turn {turn.number}, {arm.upper()}: {reply['error'] or reply['status']}"
                    )
                    save()
                    return
            save()
        if row.final is None and not row.pruned:
            record["terminal"] = True
            record["issue"] = "native final answer unavailable"
            save()


def _require_verification_step(
    scenario: str,
    metric: str,
    step: int,
    owners: set[str],
    selected: list[NativeDialogue],
    source: QuestionGraph | OrderFunnel | ScenarioFunnel,
    top_up: OrderCatalog | None,
) -> None:
    """Reject impossible checks before spending. A closing is addressed as final."""

    def scheduled(parts: tuple[str, ...] | list[str]) -> bool:
        return "@study" in owners or not owners.isdisjoint(parts)

    if any(
        t.number == step and not t.closing and scheduled(t.modules)
        for row in selected
        if (row.scenario or scenario) == scenario
        for t in row.turns
    ):
        return
    if top_up:
        # A skipped follow-up can bring a later question forward, never before the opening.
        def possible(messages: list[list[str]]) -> bool:
            return any(
                scheduled(parts) and (i == step or (top_up.mode == "adaptive" and i > step > 1))
                for i, parts in enumerate(messages, 1)
            )

        if isinstance(source, OrderFunnel):
            idx = source.orders.index(scenario.split(","))
            ordinary = source.final - int(source.has_closing)
            if possible(source.modules[idx][:ordinary]):
                return
        else:
            design = top_up.design
            for topics, _, _ in assigned_paths(design, scenario.split("/", 1)[-1]):
                if possible([design["module_groups"][topic] for topic in topics]):
                    return
    raise ConfigError(
        f"{metric} is not scheduled for {scenario} at turn {step}. "
        "Select an ordinary answer with this check or use --turn final for a closing."
    )


async def run_graybox(
    page: Path | None,
    cfg: BriefStudy,
    buyer: Study,
    source: Path,
    scenario: str | list[str],
    *,
    weighting: str = "equal",
    source_report: QuestionGraph | OrderFunnel | ScenarioFunnel | None = None,
    pairs: int | None,
    jobs: int | None = None,
    requested_provider: str | None = None,
    original_pages: list[str] | None = None,
    goal: str | None = None,
    method: str | None = None,
    metric: str = "recommended",
    turn: str = "final",
    margin_pp: float | None = None,
    half_width_pp: float | None = None,
    mde_pp: float | None = None,
    discordance_pct: float | None = None,
    power: float | None = None,
    confidence: float | None,
    approve_usd: float | None,
    budget_usd: float | None,
    dry_run: bool,
    report_only: bool,
    echo: Callable[[str], None],
) -> Json:
    if dry_run and report_only:
        raise ConfigError("choose --dry-run or --report-only")
    for value in (approve_usd, budget_usd):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ConfigError("USD limits must be finite and nonnegative")
    if confidence is not None:
        error_probability(confidence)
    check = load_check(page) if page else None
    kind = "ab" if check else "agreement"
    study = (
        replace(check.study, mention_target=buyer.mention_target, alias_version=buyer.alias_version)
        if check
        else buyer
    )
    display = next(v.name for v in buyer.pack.vendors.vendors if v.id == cfg.company)
    source_report = source_report or read_funnel(source)
    names, rows, requested, scores = native_pool(
        source, scenario, cfg.company, display, source_report
    )
    selection = ScenarioPool(tuple(names), weighting)
    pool = selection if len(names) > 1 else None
    name, stage = graybox_protocol.collection_id(kind, requested["provider"], names)
    source_kind = (
        "enumerate"
        if isinstance(source_report, OrderFunnel)
        else "scenarios"
        if isinstance(source_report, ScenarioFunnel)
        else "agreement"
    )
    source_mode = source_report.data.get("design", {}).get("buyer_mode")
    selection_label = f"{len(names)} scenarios" if pool else names[0]
    if pool and mde_pp is not None:
        raise ConfigError(
            "power sizing assumes a single scenario. Use --pairs or --goal precision for a pool"
        )
    provider_name = requested.pop("provider")
    if requested_provider and requested_provider != provider_name:
        raise ConfigError("--provider must match the provider in the native report")
    provider = study.cal.provider(provider_name)
    native_provider = buyer.cal.provider(provider_name)
    if (
        provider is None
        or native_provider is None
        or provider_name not in cfg.providers
        or (check and check.config.target.vendor != cfg.company)
    ):
        raise ConfigError("graybox needs the same seller and native provider in both studies")
    claude = provider.name == "anthropic"
    if claude and provider.blackbox != native_provider.blackbox:
        raise ConfigError(
            "match the Claude native search and page-reading settings in both studies"
        )
    if claude and not native_provider.blackbox.page_reading:
        raise ConfigError("Claude graybox needs blackbox.page_reading enabled for the native buyer")
    model_label = "Claude" if claude else "ChatGPT"
    if any(requested.get(k) is None for k in ("model", "reasoning")):
        echo("Native model or reasoning metadata missing. Only supplied fields can be checked.")
    if any(
        requested[k] != getattr(provider, k)
        for k in ("model", "reasoning")
        if requested.get(k) is not None
    ) or (
        native_provider.model,
        native_provider.reasoning,
    ) != (provider.model, provider.reasoning):
        raise ConfigError(
            f"match the recorded {model_label} model and buyer reasoning in the page study"
        )
    page_design: Json = {}
    originals: dict[str, str] = {}
    edits: dict[str, str] = {}
    media: dict[str, str] = {}
    previous = saved_check_plan(study, stage) or {}
    prospective = bool(dry_run and mde_pp is not None and previous)
    # Reader changes affect the model's evidence. Never mix protocols in one estimate.
    method_id = CLAUDE_METHOD if claude else ACTION_METHOD
    if previous and not prospective and not graybox_protocol.compatible(previous, method_id):
        raise ConfigError(
            f"Unsupported saved graybox protocol {previous.get('method')!r} for {provider.name}. "
            f"Read its published report with brao report overview or start a new study "
            f"with a separate ledger for {method_id}."
        )
    # Preserve the collection key and decision rule of previously frozen runs.
    separate = not check and (
        not previous or previous.get("agreement_protocol") == agreement.PROTOCOL
    )
    if separate:
        selection = ScenarioPool(tuple(names), None)
        pool = selection if len(names) > 1 else None
    elif not check and pool:
        weighting = previous["weighting"]
        pool = selection = ScenarioPool(tuple(names), weighting)
        echo("Archived Agreement · keeping its frozen weighted decision on resume.")
    level = confidence if confidence is not None else 90.0
    if original_pages:
        from brao.calibration.proposals import snapshot as read_snapshot

        for item in original_pages:
            url, sep, filename = item.rpartition("=")
            key = source_url(url)
            if not sep or not key or key in originals or not Path(filename).is_file():
                raise ConfigError("--original-page requires one distinct URL=FILE per page")
            originals[key] = read_snapshot(Path(filename))
            if not report_only:
                media[key] = snapshot_media(filename, originals[key])
    if check:
        screen = prepare_page_screen(check, None, True, None, confidence, native_sources=True)
        if (
            provider.name not in screen.names
            or not screen.variants
            or len(screen.variants) != 1
            or not screen.family
        ):
            raise ConfigError(f"select one reviewed B variant for {model_label}")
        level = (
            confidence
            if confidence is not None
            else 100 * (1 - screen.family["analysis"]["familywise_alpha"])
        )
        originals = page_versions(screen.original)
        arm, changes = next(iter(screen.variants.items()))
        edits = page_versions(changes)
        if edits.keys() != originals.keys():
            raise ConfigError("graybox A and B require matching target URLs")
        if not report_only:
            for url, mime in screen.family.get("source_media", {}).items():
                media[source_url(url) or url] = mime
            for url, text in originals.items():
                if url not in media:
                    # Previously reviewed families had no file format. Never
                    # feed unmatched old HTML and plain copy to different readers.
                    media[url] = snapshot_media("", text)
                    if media[url] != snapshot_media("", edits[url]):
                        raise ConfigError(f"review matching source formats for {url} before A/B")
        page_design = {
            "hypothesis": screen.design.get("hypothesis_id", arm),
            "variant": arm,
            "fact_sheet_sha256": screen.family["fact_sheet_sha256"],
            "governance_sha256": screen.family["governance_sha256"],
        }
    if pool and previous and previous.get("scenarios") != names:
        raise ConfigError("keep the frozen --scenario order on resume")
    if pool and previous and not separate and previous.get("weighting") != weighting:
        raise ConfigError("keep the frozen --weighting on resume or choose a new study name")
    settings_key = stage + "-collection"
    settings = saved_check_plan(study, settings_key) or {}
    native_annotations = settings.get("native_annotations")
    if native_annotations is None:
        native_annotations = {
            t.run_key: {
                **scores.get(t.run_key, {}),
                "recommended": t.recommended,
            }
            for row in rows
            for t in row.turns
        }
    else:
        rows = [
            replace(
                row,
                turns=tuple(
                    replace(t, recommended=native_annotations.get(t.run_key, {}).get("recommended"))
                    for t in row.turns
                ),
            )
            for row in rows
        ]
        # Earlier checkpoints froze only the native answer links. Complete
        # their traces from the input once. Later exports must keep the original
        # distinction between searched and directly opened URLs, even when the
        # combined list of replay URLs (and hence the protocol hash) is the same.
        if not settings.get("native_web_saved"):
            native_annotations = {key: dict(item) for key, item in native_annotations.items()}
            for key, annotation in native_annotations.items():
                current = scores.get(key, {}).get("web", {})
                kept = annotation.get("web", {})
                annotation["web"] = {
                    **current,
                    **kept,
                    "complete": {**current.get("complete", {}), **kept.get("complete", {})},
                }
        scores = dict(native_annotations)
    original_plan = previous.get("primary", {})
    followup = {} if prospective else settings.get("precision_followup", {})
    frozen = {} if prospective else followup.get("plan", original_plan)
    if prospective:
        method = method or "fixed"
    if confidence is None and previous:
        level = previous["confidence"]
    chosen_goal = goal or frozen.get("goal") or ("improvement" if check else "equivalence")
    margin_pp = margin_pp if margin_pp is not None else frozen.get("margin_pp")
    if chosen_goal == "equivalence" and margin_pp is None:
        margin_pp = 10.0
    plan = primary_plan(
        kind,
        chosen_goal,
        # A goal specifies what to measure. Only the method permits early stopping.
        method or frozen.get("method") or "fixed",
        metric,
        turn,
        margin_pp,
        half_width_pp if half_width_pp is not None else frozen.get("half_width_pp"),
        cfg.report.hits_at,
    )
    # Old designs and explicit power plans use the gain/loss criterion they
    # were sized for. A report-only rebuild must retain the original protocol.
    if plan["method"] == "fixed" and (
        frozen.get("interval_method") == PAIRED_SCORE or (not previous and mde_pp is None)
    ):
        plan["interval_method"] = PAIRED_SCORE
    extend_for_precision = (
        not prospective
        and check is not None
        and original_plan.get("goal") == "improvement"
        and original_plan.get("method") == plan["method"] == "sequential"
        and plan["goal"] == "precision"
        and all(plan[k] == original_plan[k] for k in ("turn", "metric"))
    )
    early_stop = checks_after_each_pair(plan)
    # Freeze when we may stop, not the number of workers available on a given day.
    # Existing studies promised a look before each additional paid pair.
    batch_stopping = previous.get("sequential_stopping") == "batch" if previous else early_stop
    workers = provider_workers(study, provider.name, jobs)
    if early_stop and not batch_stopping:
        if jobs and jobs != 1:
            raise ConfigError("this saved study checks after each pair. Resume with --jobs 1")
        workers = 1
    adaptive_pool = bool(separate and pool and early_stop)
    continue_with_pending_sources = (kind == "agreement" and plan["method"] == "sequential") or (
        plan["goal"] == "precision" and plan["half_width_pp"] is None
    )
    if mde_pp is not None and (plan["method"], metric, turn, chosen_goal) != (
        "fixed",
        "recommended",
        "final",
        "improvement",
    ):
        raise ConfigError("power planning uses fixed final recommendations")

    def route_config(
        assignment: str,
    ) -> tuple[MentionedComparison | None, dict[str, MentionedComparison] | None, Json]:
        short_name = assignment.split("/", 1)[-1]
        module = (
            cfg.modules.get(cfg.assignment(short_name)[1])
            if source_kind != "enumerate" and short_name in cfg.scenarios
            else None
        )
        policy = (
            mentioned_policy(cfg, module, display)
            if isinstance(module, MentionedComparisonModule)
            else None
        )
        planned_modules: set[str] = set()
        if isinstance(source_report, OrderFunnel):
            idx = source_report.orders.index(assignment.split(","))
            planned_modules.update(k for message in source_report.modules[idx] for k in message)
            planned_modules.update(source_report.data.get("fallback_modules") or [])
            end = source_report.data["design"]["endpoints"][idx]
            if end in buyer.buyer_turns:
                policy = buyer.buyer_turns[end].mentioned_comparison
        if policy is None and source_kind != "enumerate":
            policy = next(
                (
                    v.mentioned_comparison
                    for v in buyer.buyer_turns.values()
                    if v.mentioned_comparison and v.scenario == short_name
                ),
                None,
            )
        if isinstance(source_report, ScenarioFunnel) and pool:
            planned_modules = set(assigned_modules(source_report.design, short_name))
        survey_modules = None
        survey_policies = None
        if isinstance(source_report, ScenarioFunnel) and short_name in source_report.journeys:
            survey_modules = sorted(assigned_modules(source_report.design, short_name))
            survey_policies = {
                key: mentioned_policy(cfg, part, display)
                for key in survey_modules
                if isinstance((part := cfg.modules.get(key)), MentionedComparisonModule)
            }
        return (
            policy,
            survey_policies,
            {
                "closing_policy": policy.snapshot(adaptive=False) if policy else None,
                **({"assigned_modules": sorted(planned_modules)} if planned_modules else {}),
                **(
                    {
                        "survey_question_modules": survey_modules,
                        "survey_closing_policies": {
                            key: p.snapshot(adaptive=False) for key, p in survey_policies.items()
                        },
                    }
                    if survey_policies is not None
                    else {}
                ),
            },
        )

    policies = {key: route_config(key) for key in names}
    primary_book = {}
    verify_pair_price = 0.0
    if metric.startswith(vm.PREFIX):
        for key in names:
            assigned = set(policies[key][2].get("assigned_modules", []))
            short = key.split("/", 1)[-1]
            if not assigned and short in cfg.scenarios:
                groups, end = cfg.assignment(short)
                assigned.update(m for group in groups for m in group)
                assigned.add(end)
            if not assigned:
                assigned.update(
                    m
                    for row in rows
                    if row.scenario in (key, None, "")
                    for t in row.turns
                    for m in t.modules
                )
            catalog_rules = rules_for(cfg, assigned)
            vm.scheduled(catalog_rules, metric, turn)
            primary_book.update(catalog_rules)
        frozen_check, grade_cost = vm.primary_check(
            primary_book, metric, turn, study=study, buyer=buyer.cal, provider=provider.name
        )
        verify_pair_price = 2 * grade_cost
        plan["verification"] = frozen_check
        echo(
            f"Verification · two sides · estimated ${verify_pair_price:.4f} per pair included. "
            "URL checks cost $0. Fact estimates use 8,000 input bytes plus output allowance."
        )
    # Compare complete plans, including the versioned verification endpoint.
    if extend_for_precision and original_plan.get("verification") != plan.get("verification"):
        raise ConfigError(
            "keep the frozen verification rule, schedule and verifier for the precision follow-up"
        )
    if followup and plan != followup["plan"]:
        raise ConfigError("keep the saved precision follow-up plan on resume")
    if extend_for_precision and not followup and report_only:
        raise ConfigError("start the precision follow-up before requesting its report")
    scenario_labels = {
        key: ({} if source_kind == "enumerate" else cfg.scenario_labels).get(
            key.split("/", 1)[-1],
            " → ".join(
                cfg.label(m) if m in cfg.modules else m.replace("_", " ")
                for m in key.split("/", 1)[-1].split(",")
            ),
        )
        for key in names
    }

    def register_turns(row: NativeDialogue) -> None:
        assignment = row.scenario or name
        short_name = assignment.split("/", 1)[-1]
        named = source_kind != "enumerate" and short_name in cfg.scenarios
        discovery = named or policies[assignment][0] is not None
        study.buyer_turns.update(
            {
                t.run_key: BuyerTurn(
                    "graybox",
                    assignment,
                    t.number - 1,
                    t.question,
                    t.number == row.final,
                    discover_vendors=discovery and (named or t.number != row.final),
                )
                for t in row.turns
            }
        )

    native_stage = stage + "-native"
    # Local pair IDs may equal a source start. Use a separate deterministic
    # stream for fresh survey draws and option permutations in a pooled run.
    fresh_seed = (
        int(sha256_hex(canonical_json([buyer.cal.experiment.seed, native_stage]))[:15], 16)
        if pool
        else None
    )
    catalogs: dict[str, OrderCatalog] = {}
    replay_only_reason = ""
    for key in names:
        # Enumerate compiles every order and the full adaptive menu together.
        # All assignments can share that one catalog and select by index.
        if source_kind == "enumerate" and catalogs:
            catalogs[key] = catalogs[names[0]]
            continue
        candidate, reason = graybox_native.native_catalog(
            cfg, buyer, study, source_report, key.split("/", 1)[-1], native_stage
        )
        if candidate is None:
            replay_only_reason = reason
            break
        catalogs[key] = candidate
    # Never extend just the scenarios whose native inputs could be reconstructed.
    catalog = catalogs[names[0]] if len(catalogs) == len(names) else None
    catalog_design = (
        {key: cat.design for key, cat in catalogs.items()}
        if pool and source_kind != "enumerate"
        else catalog.design
        if catalog
        else None
    )
    native_plan_hash = sha256_hex(canonical_json(catalog_design)) if catalog else None

    active_names = set(names)
    fresh_choices: dict[int, str] = {}

    def fresh_assignment(number: int) -> str:
        if adaptive_pool:
            if number in fresh_choices:
                return fresh_choices[number]
            return agreement.resolve_assignment(names, fresh_choices, active_names)

        # Deterministic across retries, including a crash before a receipt was written.
        return names[(number - rows[-1].number - 1) % len(names)]

    def fresh_dialogue(number: int, receipt: Json, ledger: Ledger) -> NativeDialogue:
        fresh = graybox_native.native_input(number, receipt, ledger, buyer, cfg.company, scores)
        return replace(fresh, scenario=fresh_assignment(number)) if pool else fresh

    if (
        settings.get("native_plan_hash")
        and native_plan_hash != settings["native_plan_hash"]
        and not report_only
    ):
        raise ConfigError("the fresh native scenario differs from the frozen collection")
    study = replace(study, buyer_turns={})
    for row in rows:
        register_turns(row)
    experiment = study.cal.experiment.name
    # A page study may have a separate provider file with only credentials and
    # native settings. Inherit the buyer study's reader unless explicitly set.
    if check and provider.graybox is None:
        provider = provider.model_copy(update={"graybox": native_provider.graybox})
    reader_design = _reader_design(provider)
    metadata = include_html_metadata(provider.name)
    documents: Documents = {}
    if not report_only:
        documents = prepare_documents(
            originals, edits, media, study.cal.web.fetcher.max_bytes, claude_metadata=metadata
        )
        reader_design["documents"]["pages"] = {
            url: {side: doc.metadata() for side, doc in versions.items()}
            for url, versions in documents.items()
        }
        if not claude and documents:
            reader_design["documents"]["forecast"] = "selected-passages-v1"
        reader_design["input_forecast"] = forecast_settings(provider, reader_design, rows)
    if report_only and previous:
        # A report reads only saved receipts. A new cap or extractor installed
        # since collection must neither relabel the archive nor prevent a read.
        reader_design = {
            k: previous[k]
            for k in (
                "method",
                "documents",
                "input_forecast",
                "action_replay",
                "page_chars",
                "turn_chars",
                "page_callers",
                "programmatic_page_chars",
                "page_result_format",
                "continuations",
            )
            if k in previous
        }
    page_callers = tuple(reader_design.get("page_callers", ["direct"]))
    action_policy = reader_design.get("action_replay")
    design = {
        **reader_design,
        **({"provider": provider.name} if claude else {}),
        "company": cfg.company,
        "buyer_study": cfg.name,
        **({} if pool else {"scenario": name}),
        "model": provider.model,
        "reasoning": provider.reasoning,
        "mention_method": cfg.mention_method,
        "native_request_reported": requested,
        "comparison_kind": kind,
        **({"agreement_protocol": agreement.PROTOCOL} if separate else {}),
        "primary": original_plan if extend_for_precision else plan,
        **({"sequential_stopping": "batch"} if batch_stopping else {}),
        **page_design,
        "pages": previous["pages"]
        if report_only and previous and not check and not original_pages
        else {
            u: {
                "a": sha256_hex(redact(text)),
                **({"b": sha256_hex(redact(edits[u]))} if check else {}),
            }
            for u, text in originals.items()
        },
        "native_sha256": sha256_hex(
            canonical_json(
                [r.frozen_input(include_actions=action_policy is not None) for r in rows]
            )
        ),
        "buyer_hash": previous["buyer_hash"]
        if report_only and previous
        else harness_hash(
            buyer.calibration,
            buyer.category,
            provider=provider.name,
            harness="bb",
            intents_hash=buyer.intents_hash,
        ),
        "page_hash": previous["page_hash"]
        if report_only and previous
        else harness_hash(
            study.calibration,
            study.category,
            provider=provider.name,
            harness="bb",
            intents_hash=study.intents_hash,
        ),
        "mention_protocol": study.mention_design,
        **(
            {
                "scenarios": names,
                **({} if separate else {"weighting": weighting}),
                "scenario_routes": {key: policies[key][2] for key in names},
                "fresh_native_seed": fresh_seed,
            }
            if pool
            else policies[name][2]
        ),
        "fetcher": previous["fetcher"]
        if report_only and "fetcher" in previous
        else study.cal.web.fetcher.model_dump(mode="json"),
        **({"native_search_country": buyer.cal.web.default_location} if claude else {}),
        "confidence": level,
    }
    protocol = graybox_protocol.freeze(design, {} if prospective else previous)
    if not prospective:
        bind_check_plan(study, stage, design, save=False, require=report_only)
    elif not check or metric != "recommended" or turn != "final":
        raise ConfigError("power planning uses fixed final recommendations in a page test")
    paths = storage_paths(study.calibration)
    directory = study.calibration.resolve(study.cal.report.out) / stage
    route = (
        ("ab", check.hypothesis.id if check.hypothesis else experiment)
        if check
        else ("agreement", "graybox")
    )
    entry = report_entry(directory, *route)
    power_plan = settings.get("power_plan")
    sizing = any(value is not None for value in (mde_pp, discordance_pct, power))
    if sizing:
        if report_only or pairs is not None:
            raise ConfigError("use sizing options on their own or with --dry-run")
        if mde_pp is None or discordance_pct is None:
            raise ConfigError("graybox sizing needs --mde-pp and --discordance-pct")
        from brao.calibration.graybox_power import graybox_power_plan

        proposed = graybox_power_plan(
            mde_pp, discordance_pct, 80 if power is None else power, error_probability(level)
        )
        if settings and not dry_run:
            if not power_plan or any(
                power_plan[k] != proposed[k]
                for k in ("mde_pp", "discordance_pct", "target_power_pct", "alpha")
            ):
                raise ConfigError("freeze a graybox power plan before collection in a fresh study")
        else:
            power_plan = proposed
    if power_plan and pairs is not None and pairs != power_plan["pairs"]:
        raise ConfigError(f"the frozen graybox power plan requires {power_plan['pairs']} pairs")
    default_target = (
        len(rows)
        if plan["method"] == "sequential" or not check
        else min(len(rows), max(len(names), check.config.measurement.repeats))
    )
    prior_target = settings.get("pairs")
    if (
        "auto_extend" not in settings
        and plan["method"] == "sequential"
        and prior_target == len(rows)
    ):
        prior_target = None
    target = pairs if pairs is not None else prior_target
    if power_plan:
        target = power_plan["pairs"]
    if target is None and (plan["method"] != "sequential" or catalog is None):
        target = default_target
    budget_usd = (
        budget_usd
        if budget_usd is not None
        else settings.get("budget_usd", study.cal.budget.usd_total)
    )
    if target is not None and target < 1:
        raise ConfigError("--pairs must be positive")
    if target is not None and target < len(names):
        raise ConfigError("--pairs is the total cap and must cover every selected scenario")
    if prior_target and target and target < prior_target and not (dry_run and sizing):
        raise ConfigError("keep the saved pair count or extend it on collection with --pairs")
    if settings and plan["method"] == "fixed" and not power_plan and target != settings["pairs"]:
        raise ConfigError("the fixed pair count is frozen; start a new study for a new target")
    if target and target > len(rows) and catalog is None and not (dry_run and sizing):
        raise ConfigError(
            f"the plan requires {target} distinct native dialogues, "
            f"the report supplies {len(rows)}; {replay_only_reason}"
        )
    selected = rows[:target]
    targets = set(design["pages"])
    if primary_book and turn != "final" and not report_only:
        for key in names:
            _require_verification_step(
                key,
                metric,
                int(turn),
                set(vm.scheduled(primary_book, metric, turn)),
                selected,
                source_report,
                catalogs[key] if catalog and (target is None or target > len(rows)) else None,
            )

    def eligible(native: NativeTurn, *, check_change: bool = False) -> bool:
        if action_policy is None:
            return bool(targets.intersection(native.urls))
        actions = action_plan(native, action_policy)
        if not actions or not actions.targets(targets):
            return False
        if check_change and documents and check:
            return any(
                result.select(documents[result.url]["original"].extracted, native.question)
                != result.select(documents[result.url]["variant"].extracted, native.question)
                for result in actions.results
                if result.editable and result.url and result.url in documents
            )
        return True

    url_only = (
        sum(t.used_web and t.web_search_calls is None for r in selected for t in r.turns)
        if action_policy
        else 0
    )
    from brao.calibration.edit_exposure import exposure_window, preview_edits

    first_candidate: Counter[int] = Counter()
    changed_pairs = 0
    incomplete = 0
    calls = 0
    extractor = extractor_provider(study.cal, provider.name)
    extract_price = study.pricing.cost(
        Usage("llm", extractor.name, extractor.model, *measure.PRIOR_EXTRACTION_TOKENS)
    )
    if extract_price is None:
        raise ConfigError(f"configure {model_label} extractor token prices for graybox")
    overhead = extract_price
    if claude:
        search_price = study.pricing.cost(
            Usage(
                "tool",
                provider.name,
                "anthropic_web_search",
                units=measure.PRIOR_SEARCHES,
            )
        )
        if search_price is None:
            raise ConfigError("configure the Anthropic web search price for graybox")
        overhead += search_price
    assumptions = reader_design.get("input_forecast") or forecast_settings(provider, reader_design)
    reply_price = ReplayPrice(study.pricing, provider, reader_design, assumptions, overhead)
    estimate = 0.0
    replay_prices = []
    for row in selected:
        before = estimate
        seen = False
        split = claude
        # The cost estimate includes all replies. Edit opportunity stops at the endpoint.
        limit, _ = exposure_window(
            plan["turn"], row.final, row.pruned, [(t.number, t.closing) for t in row.turns]
        )
        if plan["turn"] == "final" and row.native_issue(require_sources=not claude):
            incomplete += 1
            replay_prices.append(0.0)
            continue
        for expected, native in enumerate(row.turns, 1):
            if (
                (not claude and not native.replayable())
                or not native.question
                or expected != native.number
            ):
                incomplete += 1
                break
            if not seen and eligible(native):
                if native.number <= limit:
                    first_candidate[native.number] += 1
                seen = True
            if check and seen and not split:
                split = eligible(native, check_change=True)
                changed_pairs += int(split and native.number <= limit)
            copies = 1 + int(split and bool(check))
            calls += copies
            estimate += copies * reply_price(row, native.number)
        estimate += verify_pair_price
        replay_prices.append(estimate - before)
        if not row.turns and not row.pruned:
            incomplete += 1
    candidate_count = sum(first_candidate.values())
    fresh_prices: dict[str, tuple[float, float]] = {}
    can_skip_all_questions = False
    fresh_native_price = fresh_pair_price = 0.0
    native_prices: list[tuple[UsageKind, str]] = []
    if catalog:
        native_extractor = extractor_provider(buyer.cal, provider.name)
        native_prices.extend(native_provider.blackbox_price_items())
        native_prices.append(("llm", native_extractor.model))
        try:
            native_reply_price = native_reply_cost(study.pricing, native_provider, native_extractor)
        except ConfigError as exc:
            if not report_only and (target is None or target > len(rows)):
                raise
            # A missing optional top-up price must not prevent replay of a
            # fixed, fully supplied sample or inspection of saved evidence.
            catalog, replay_only_reason = None, str(exc)
    if catalog:
        for key, cat in catalogs.items():
            if isinstance(source_report, OrderFunnel):
                turns = topics = source_report.final
            else:
                routes = list(assigned_paths(cat.design, key.split("/", 1)[-1]))
                can_skip_all_questions |= any(not path for path, _, _ in routes)
                turns = max(len(path) + (end != "stop") for path, end, _ in routes)
                topics = max(len(path) for path, _, _ in routes)
            selector_calls = max(0, topics - 1) if cat.mode == "adaptive" else 0
            price = study.pricing.cost(
                Usage("llm", provider.name, cat.selector, 6000, cfg.selector_max_tokens)
            )
            if selector_calls:
                native_prices.append(("llm", cat.selector))
                if price is None:
                    raise ConfigError(f"configure a token price for native selector {cat.selector}")
            native_price = turns * native_reply_price + selector_calls * (price or 0)
            replay_price = sum(reply_price(None, i) for i in range(1, turns + 1))
            fresh_prices[key] = (
                native_price,
                native_price + replay_price * (2 if check else 1) + verify_pair_price,
            )
        fresh_native_price = max(v[0] for v in fresh_prices.values())
        fresh_pair_price = max(v[1] for v in fresh_prices.values())
        if not fresh_pair_price and target is None:
            catalog = None
            replay_only_reason = (
                "every buyer path ends before a question; set --pairs for a fixed number of starts"
            )

    def check_cap(reader: Engine) -> None:
        if target is None or prospective:
            return
        with reader.connect() as conn:
            started_ids = conn.scalars(
                select(t.dialogue_starts.c.start).where(
                    t.dialogue_starts.c.experiment == experiment,
                    t.dialogue_starts.c.stage.in_((stage, native_stage)),
                )
            ).all()
        if adaptive_pool:
            # Finalized scenarios can skip seed IDs. The cap counts actual
            # assignments, including a pending native/replay pair just once.
            if len(set(started_ids)) > target:
                raise ConfigError("the pair cap cannot exclude already started pairs")
            return
        allowed = {r.number for r in rows[:target]}
        if any(
            number not in allowed and not (0 < number - rows[-1].number <= target - len(rows))
            for number in started_ids
        ):
            raise ConfigError("the pair cap cannot exclude already started pairs")

    def paired_spend(db: Engine) -> float:
        return (
            stage_cost(db, experiment, stage)
            + stage_cost(db, experiment, native_stage)
            + stage_cost(db, experiment, stage + "-verification")
        )

    def native_receipts(reader: Engine) -> dict[int, Json]:
        starts = t.dialogue_starts.c
        with reader.connect() as conn:
            return dict(
                conn.execute(
                    select(starts.start, starts.observation)
                    .where(starts.experiment == experiment, starts.stage == native_stage)
                    .order_by(starts.start)
                ).all()
            )

    def closing_repairs(receipts: dict[int, Json]) -> dict[int, Json]:
        if catalog is None or source_kind == "enumerate" or prospective:
            return {}
        return {n: r for n, r in receipts.items() if graybox_native.retryable_closing(r)}

    remaining_study, spent_stage = study.cal.budget.usd_total, 0.0
    repair_ids: list[int] = []
    if paths.db.exists():
        reader = open_engine(paths.db, read_only=True)
        try:
            book = spent(reader, experiment)
            remaining_study = max(0.0, study.cal.budget.usd_total - book.total)
            spent_stage = paired_spend(reader)
            if settings:
                check_cap(reader)
                if dry_run and not report_only:
                    repair_ids = list(closing_repairs(native_receipts(reader)))
                    if (
                        claude
                        and not prospective
                        and (retry := _lookup_retries(reader, experiment, stage))
                    ):
                        echo(
                            "Graybox replies eligible after an unbilled model lookup "
                            f"failure: {len(retry)}."
                        )
        finally:
            reader.dispose()
    allocation = selection.allocation([r.scenario or name for r in selected])
    if target and target > len(rows):
        extra, remainder = divmod(target - len(rows), len(names))
        for i, key in enumerate(names):
            allocation[key]["assigned"] += extra + int(i < remainder)
            if weighting == "repeats":
                allocation[key]["weight"] = allocation[key]["assigned"] / target
    preview = {
        "study_type": kind,
        "pair_workers": workers,
        **({} if separate else {"weighting": weighting}),
        "allocation": allocation,
        "design": design,
        "pairs": target,
        "available_native_dialogues": len(rows),
        "native_top_up_available": catalog is not None,
        "estimated_new_pair_usd": fresh_pair_price if catalog else None,
        "estimated_new_pair_usd_by_scenario": {
            key: costs[1] for key, costs in fresh_prices.items()
        },
        "candidate_pairs": candidate_count,
        **({"url_fallback_turns": url_only} if action_policy else {}),
        "first_candidate_by_turn": dict(first_candidate),
        "incomplete_native_prefixes": incomplete,
        "retryable_native_closings": repair_ids,
        "max_reply_calls": calls,
        "estimated_usd": estimate,
        "study_remaining_usd": remaining_study,
        "stage_spent_usd": spent_stage,
        "stage_cap_usd": budget_usd,
        "report_folder": str(entry),
    }
    if check and documents:
        preview["edit_exposure"] = preview_edits(
            documents,
            selected,
            scores,
            design,
            names,
            plan["turn"],
            echo,
            provider.blackbox if claude else None,
        )
    eligibility = (
        "eligible target page results" if action_policy else "target URL reported by native search"
    )
    echo(
        f"{model_label} graybox · {selection_label} · "
        f"{len(selected)}/{len(rows)} native dialogues"
        + (f" · {eligibility} in {candidate_count}/{len(selected)}" if targets else "")
    )
    if not report_only:
        label = "A/B" if check else "Agreement"
        detail = f"{label} · up to {workers} concurrent pair{'s' if workers != 1 else ''}"
        if plan["method"] == "fixed":
            detail += f" · fixed target of {target} total pairs"
        if early_stop:
            detail += (
                " · stopping rule checked after each pair"
                if workers == 1
                else " · stopping rule checked after each batch. A threshold crossed "
                "within a batch can be missed. Use --jobs 1 for pairwise checks."
            )
        elif plan["method"] == "fixed" and workers > 1:
            detail += " · free workers take the next pair when the budget allows"
        echo(detail)
        if workers > 1:
            echo("Concurrent calls can cost more than reserved. Leave room in the budget.")
    if separate:
        echo("Agreement · separate decisions by scenario · native repeatability uses saved replies")
        if pool:
            echo("Initial assignment plan" if adaptive_pool else "Planned assignments by scenario")
            for key, share in allocation.items():
                unit = "pair" if share["assigned"] == 1 else "pairs"
                echo(f"  {key} · {share['assigned']} {unit}")
            if adaptive_pool:
                echo("Skip resolved scenarios. The total cap applies across all assignments.")
    elif pool:
        echo(f"Pool · {weighting} · {'planned' if target else 'initial'} pairs and weights")
        for key, share in allocation.items():
            unit = "pair" if share["assigned"] == 1 else "pairs"
            echo(f"  {key} · {share['assigned']} {unit} · {share['weight']:.1%}")
    if dry_run:
        echo(study.cal.model_summary(provider_name, buyer_roles=cfg.roles(provider_name)))
        if documents:
            for url, versions in documents.items():
                echo(f"  {url} · {versions['original'].media}")
                for side, doc in versions.items():
                    echo(
                        f"    {side} · {len(doc.raw.encode()):,} bytes → "
                        f"{len(doc.extracted):,} extracted characters"
                    )
                if check and versions["original"].extracted == versions["variant"].extracted:
                    echo("    No difference after extraction. This page cannot deliver a change.")
            if check and action_policy:
                preview["changed_passage_pairs"] = changed_pairs
                echo(
                    f"Different selected A/B passages in {changed_pairs}/{len(selected)} "
                    "saved pairs through the selected turn before replay."
                )
    if claude:
        echo("Claude uses live native search. Page text is supplied only on a brao page read.")
        echo("Client web_fetch · text documents · web_fetch_result-v1.")
        echo("HTML reads include selected metadata before the page text.")
        descriptions = []
        for caller in page_callers:
            programmatic = caller == CODE_EXECUTION
            limit = reader_design["programmatic_page_chars" if programmatic else "page_chars"]
            read_route = "via Python" if programmatic else "direct"
            length = f"up to {limit:,} characters" if limit else "full extracted text"
            descriptions.append(f"{read_route} · {length}")
        echo("Page reads: " + ", ".join(descriptions) + ".")
    elif action_policy:
        page_limit = action_policy["page_chars"]
        turn_limit = action_policy["turn_chars"]
        echo(
            "OpenAI replays each action in order. Search snippets stay fixed. Only recorded "
            "open_page and find_in_page text can be replaced."
        )
        if page_limit:
            echo(f"Limit each result to the first {page_limit:,} characters.")
        if turn_limit:
            echo(f"Results share {turn_limit:,} characters per turn by native length.")
        if not page_limit and not turn_limit:
            echo("Using the recorded length of each result without additional clipping.")
    if url_only:
        echo(
            f"URL-only fallback for {url_only} turns without recorded actions. Unedited snapshots."
        )
        if page := reader_design["page_chars"]:
            echo(f"Use up to {page:,} characters per URL-only page.")
        if shared := reader_design["turn_chars"]:
            echo(f"Share {shared:,} characters across URL-only pages each turn.")
        if not page and not shared:
            echo("URL-only replay uses full extracted pages. Long inputs can exceed model context.")
    if action_policy and targets and not candidate_count:
        echo("No eligible target reads through the selected turn in this sample.")
    if dry_run and assumptions.get("mode") == "model":
        scope = (
            f"{assumptions['reads_per_turn']} page reads per turn"
            if claude
            else f"action sizes and ~{assumptions['fresh_turn_chars']:,} characters for new turns"
        )
        echo(
            f"Estimate assumes {assumptions['base_input_tokens']:,} base input tokens per reply "
            f"plus prior and current passages at ~{assumptions['chars_per_token']} characters "
            f"per token, using {scope}."
        )
    elif dry_run and assumptions.get("mode") == "python":
        echo(
            f"Estimate assumes {assumptions['base_input_tokens']:,} input tokens per reply. "
            "Python filters the page. Only its output adds model context."
        )
        if extra := assumptions.get("continuation_input_tokens"):
            echo(f"Estimate adds {extra:,} input tokens for one continuation per reply.")
    if dry_run and claude:
        echo(
            f"Estimate assumes {measure.PRIOR_SEARCHES} searches per reply. "
            "Searches, reads and continuations have no brao count limit. "
            "Each continuation requires a new budget reservation."
        )
    if first_candidate:
        echo(
            "First target URL by answer: "
            + ", ".join(
                f"{turn} ({count} dialogues)" for turn, count in sorted(first_candidate.items())
            )
        )
    if incomplete:
        echo(f"Incomplete native question or web evidence in {incomplete} dialogues.")
    if repair_ids:
        echo(
            f"Native comparisons eligible for recovery: {len(repair_ids)} "
            f"(pair IDs {', '.join(map(str, repair_ids))}). "
            "Extraction, missing answers and replay share the remaining stage budget."
        )
    if report_only:
        echo(f"Rebuilding the report from saved replies, with no paid calls. Report: {entry}")
    else:
        echo(
            f"Replay of these {len(selected)} dialogues: up to {calls} replies "
            "including extraction, "
            f"approximately ${estimate:.2f}. Report: {entry}"
        )
    echo(f"Study balance: ${remaining_study:.2f}. Paired study spent: ${spent_stage:.2f}.")
    allowance = min(
        remaining_study,
        max(0, budget_usd - spent_stage) if budget_usd is not None else remaining_study,
    )
    if catalog and not report_only:
        limit_label = (
            f"up to {target} total pairs"
            if target
            else (
                "until the sequential goal or budget limit"
                if early_stop
                else "within the remaining budget"
            )
        )
        echo(
            f"Fresh native dialogues after the saved sample: {limit_label}. "
            f"Full-length estimate per new pair: ${fresh_native_price:.2f} native, "
            f"${fresh_pair_price:.2f} including replay; both use this stage budget."
        )
    elif not report_only:
        echo(f"Saved dialogues only: {replay_only_reason}.")
    forecast = plan_forecast(
        plan,
        error_probability(level),
        fresh_pair_price
        if catalog and (target is None or target > len(rows))
        else estimate / len(selected),
        allowance,
        target,
    )
    if pool:
        # A gain threshold from an unstratified sample is invalid for this estimand.
        forecast.pop("minimum_gains_if_zero_losses", None)
        if "sufficient_complete_pairs" in forecast:
            per_scenario = plan_forecast(
                plan,
                error_probability(level) / len(names),
                forecast["estimated_usd_per_pair"],
                allowance,
                target,
            ).get("sufficient_complete_pairs")
            forecast.pop("sufficient_complete_pairs")
            forecast.pop("sufficient_estimated_usd")
        else:
            per_scenario = None
        if per_scenario:
            forecast["sufficient_pairs_per_scenario"] = per_scenario
            counts = Counter(r.scenario for r in rows)
            # New native work starts only after all seed rows have been replayed.
            sufficient = (
                len(rows) + len(names) * (per_scenario - min(counts.values()))
                if min(counts.values()) < per_scenario
                else per_scenario * len(names)
            )
            if adaptive_pool:
                sufficient = per_scenario * len(names)
            forecast.update(
                sufficient_complete_pairs=sufficient,
                sufficient_estimated_usd=sufficient * forecast["estimated_usd_per_pair"],
            )
    if target and plan.get("interval_method") == PAIRED_SCORE and not report_only:
        price_fixed_sample(
            forecast,
            target,
            replay_prices,
            [fresh_prices[k][1] for k in names] if catalog and len(selected) == len(rows) else [],
            allowance,
            resumed=bool(spent_stage),
        )
    preview["forecast"] = forecast
    if not report_only:
        echo(describe_plan(plan, forecast))
        if separate and pool and forecast.get("sufficient_pairs_per_scenario"):
            echo(
                "Conservative planning target per scenario "
                f"of {forecast['sufficient_pairs_per_scenario']} complete pairs."
            )
    if power_plan and not report_only:
        assert target is not None
        projected = estimate * target / len(selected)
        preview.update(
            power_plan=power_plan,
            projected_replay_usd=projected,
            additional_native_dialogues_required=max(0, target - len(rows)),
        )
        echo(
            f"Power plan for Recommended at Final answer: +{power_plan['mde_pp']:g} pp, "
            f"{power_plan['discordance_pct']:g}% discordant pairs. At {target} independent pairs, "
            f"{power_plan['achieved_power_pct']:.2f}% power for the lower {level:g}% paired "
            f"bound to exceed zero (target {power_plan['target_power_pct']:g}%)."
        )
        echo(
            f"Projected replay cost ${projected:.2f} using the recorded source paths; "
            "optional fact verification is priced separately."
        )
        if target > len(rows):
            echo(f"Native dialogues required beyond this report: {target - len(rows)}.")
        if dry_run and sizing and settings and power_plan != settings.get("power_plan"):
            echo("Prospective estimate for a new study. The existing collection keeps its plan.")
    if dry_run:
        published = directory / "report.json"
        if previous and not prospective and published.is_file():
            last = json.loads(published.read_text(encoding="utf-8"))["graybox"]
            primary = last.get("primary_result", {})
            if extend_for_precision:
                milestone = followup.get("original_result", primary)
                if milestone.get("decision") not in {"Improvement", "Decline"}:
                    raise ConfigError(
                        "precision follow-up requires a completed sequential improvement decision"
                    )
                echo(
                    f"Precision follow-up includes the original {milestone['pairs']} pairs "
                    f"({milestone['decision']}). The stage ceiling includes all prior spend."
                )
            if (
                early_stop
                and (not extend_for_precision or followup)
                and not primary.get("unresolved_scenarios")
                and primary.get("goal") == plan["goal"]
                and primary.get("decision")
                not in (
                    None,
                    "Inconclusive",
                )
            ):
                echo(
                    f"Saved decision: {primary['decision']} at {primary['pairs']} pairs. "
                    "Resuming requires no new calls."
                )
                preview["estimated_additional_usd"] = 0.0
        return preview
    with ExitStack() as stack:
        try:
            stack.enter_context(collection_lock(study))
        except CollectionInProgress:
            if not report_only:
                raise
            published = directory / "report.json"
            if not published.exists():
                raise ConfigError("collection is active; the first report is pending") from None
            echo(f"Collection active · latest published report · {directory}")
            snapshot: Json = json.loads(published.read_text(encoding="utf-8"))
            return snapshot
        engine = open_engine(paths.db, read_only=True) if report_only else open_engine(paths.db)
        blobs = BlobStore.local(paths.blobs)
        try:
            with engine.connect() as conn:
                saved: dict[int, Json] = {
                    row.start: row.observation
                    for row in conn.execute(
                        select(t.dialogue_starts.c.start, t.dialogue_starts.c.observation).where(
                            t.dialogue_starts.c.experiment == experiment,
                            t.dialogue_starts.c.stage == stage,
                        )
                    )
                }

            check_cap(engine)
            # Snapshot before scheduling. At most one extra attempt per failed lookup
            # per resume, with the original run ID and the normal budget checks.
            if claude and not report_only:
                retries = _lookup_retries(engine, experiment, stage)
                if retries:
                    study = replace(study, connection_retry_limits=retries)
                    for record in saved.values():
                        if record.get("terminal") and any(
                            cell.get(arm, {}).get("run_key") in retries
                            for cell in record.get("turns", {}).values()
                            for arm in ("a", "b")
                        ):
                            record.pop("terminal")

            def completed(row: NativeDialogue) -> bool:
                return row.number in saved and row.replay_complete(
                    saved[row.number], "b" if check else "a"
                )

            def settled(row: NativeDialogue) -> bool:
                return completed(row) or saved.get(row.number, {}).get("terminal") is True

            if adaptive_pool:
                # The next eligible saved repeat may be beyond the original
                # round-robin prefix. Keep its stable ID and enforce the total cap.
                selected = list(rows)
            pending = [
                row
                for row in selected
                if not settled(row)
                or any(
                    cell.get(arm, {}).get("retry_extraction")
                    for cell in saved.get(row.number, {}).get("turns", {}).values()
                    for arm in ("a", "b")
                )
            ]

            def replay_estimate(row: NativeDialogue) -> float:
                if plan["turn"] == "final" and row.native_issue(require_sources=not claude):
                    return 0.0
                quote = verify_pair_price
                cells = saved.get(row.number, {}).get("turns", {})
                split = claude
                for turn in row.turns:
                    if not claude and not turn.replayable():
                        break
                    split |= eligible(turn, check_change=True)
                    cell = cells.get(str(turn.number), {})
                    for arm in ("a", "b") if check and split else ("a",):
                        reply = cell.get(arm, {})
                        if not reply.get("answer_blob"):
                            quote += reply_price(row, turn.number)
                        elif reply.get("retry_extraction"):
                            quote += extract_price or 0
                return quote

            def pending_estimate() -> float:
                quote = 0.0
                optional = []
                for row in pending:
                    if adaptive_pool and row.number not in saved and row.number not in native_saved:
                        optional.append(replay_estimate(row))
                    else:
                        quote += replay_estimate(row)
                if not adaptive_pool:
                    return min(allowance, quote + (allowance if can_extend() else 0))
                # The pending list includes *all* eligible seed IDs. Only the
                # remaining slots can trigger calls, even if some seeds are skipped.
                if target is None:
                    return allowance if can_extend() else min(allowance, quote + sum(optional))
                started = enrolled()
                slots = max(0, target - len(started))
                seeds = sorted(optional, reverse=True)[:slots]
                if can_extend():
                    # Every new scenario with a seed starts on saved evidence.
                    # Later slots can instead need a fresh native + replay.
                    unstarted = {r.scenario for r in pending} - {r.scenario for r in started}
                    quote += sum(
                        fresh_prices[r.scenario][1]
                        for r in unfinished
                        if r.scenario in active_names
                    )
                    for i in range(len(unstarted), len(seeds)):
                        seeds[i] = max(seeds[i], fresh_pair_price)
                    quote += (slots - len(seeds)) * fresh_pair_price
                return min(allowance, quote + sum(seeds))

            native_saved = native_receipts(engine)
            # Only the native top-ups belong to this journal. Never edit the
            # frozen source report or retry a newly ambiguous ending in a loop.
            retry_closings = {} if report_only else closing_repairs(native_saved)
            for number, old in retry_closings.items():
                native_saved[number] = {**old, "end_reason": "pending"}
                if saved.get(number, {}).get("issue") == "native final answer unavailable":
                    # Older journals marked the missing final as terminal. Keep
                    # every replay cell so an earlier-turn study reuses its work.
                    saved[number].pop("terminal", None)
                    saved[number].pop("issue", None)
            if adaptive_pool:
                for number, record in native_saved.items():
                    # The named buyer checkpoints its own receipt after each
                    # turn, replacing the initial reservation until completion.
                    choice = (
                        record.get("agreement_scenario")
                        or record.get("scenario")
                        or saved.get(number, {}).get("scenario")
                    )
                    if choice not in names:
                        raise ConfigError("saved native assignment is missing its scenario")
                    fresh_choices[number] = choice
            if (
                native_saved
                and not adaptive_pool
                and target is not None
                and len(rows) + len(native_saved) > target
            ):
                raise ConfigError("the pair cap cannot exclude already started native dialogues")
            native_ledger = Ledger(engine, blobs)
            for number, receipt in native_saved.items():
                if receipt["end_reason"] == "pending":
                    continue
                fresh = fresh_dialogue(number, receipt, native_ledger)
                register_turns(fresh)
                selected.append(fresh)
                if not settled(fresh) or any(
                    arm.get("retry_extraction")
                    for cell in saved.get(number, {}).get("turns", {}).values()
                    for arm in cell.values()
                    if isinstance(arm, dict)
                ):
                    pending.append(fresh)

            async def read_reservations(
                active: frozenset[int] = frozenset(),
            ) -> list[NativeDialogue]:
                reservations: list[NativeDialogue] = []
                for number, receipt in native_saved.items():
                    if receipt["end_reason"] == "pending":
                        if number in active:
                            # Don't invoke order recovery on a live native collector.
                            reservations.append(fresh_dialogue(number, receipt, native_ledger))
                            continue
                        with engine.connect() as conn:
                            receipt = conn.execute(
                                select(t.dialogue_starts.c.observation).where(
                                    t.dialogue_starts.c.experiment == experiment,
                                    t.dialogue_starts.c.stage == native_stage,
                                    t.dialogue_starts.c.start == number,
                                )
                            ).scalar_one()
                        # Enumerate stores replies individually before the complete order
                        # receipt. Recover the paid prefix without advancing the buyer.
                        if (
                            source_kind == "enumerate"
                            and catalog is not None
                            and (
                                not report_only
                                or native_plan_hash == settings.get("native_plan_hash")
                            )
                            and not receipt["turns"]
                        ):
                            assignment = fresh_assignment(number)
                            receipt = (
                                await graybox_native.acquire(
                                    catalogs[assignment],
                                    cfg,
                                    native_ledger,
                                    number,
                                    lambda: 0.0,
                                    native_reply_price,
                                    echo,
                                    scenario=assignment,
                                    fresh_seed=fresh_seed,
                                    collect=False,
                                )
                                or receipt
                            )
                        reservations.append(fresh_dialogue(number, receipt, native_ledger))
                return reservations

            unfinished = await read_reservations()

            # A survey may finish at its first step or a comparison may have
            # no eligible options. A budget cannot bound a run of empty starts.
            empty_starts: set[str] = set()

            def track_start(row: NativeDialogue) -> None:
                if row.turns:
                    empty_starts.clear()
                else:
                    empty_starts.add(row.scenario or name)

            for prior in selected:
                if prior.number in native_saved:
                    track_start(prior)

            def empty_cycle() -> bool:
                return target is None and bool(active_names) and active_names <= empty_starts

            def reservations() -> list[int]:
                # Recovery of an earlier replay may have settled this scenario
                # even with the reserved outcome unknown. Keep its ID and slot,
                # but never pay for another turn after a decision.
                return [
                    r.number for r in unfinished if not adaptive_pool or r.scenario in active_names
                ]

            def next_number() -> int:
                return max(rows[-1].number, max(native_saved, default=0)) + 1

            def can_extend() -> bool:
                if catalog is None:
                    return False
                # Finishing an already assigned native dialogue does not use a
                # new slot, even when the last available slot was reserved.
                if reservations():
                    return True
                if empty_cycle():
                    return False
                if adaptive_pool:
                    return bool(active_names) and (target is None or len(enrolled()) < target)
                return target is None or len(selected) < target

            def replay_batch(balance: float) -> dict[int, NativeDialogue]:
                # The first replay can always try its next step. Add siblings
                # only while the estimate for their remaining work fits.
                batch: dict[int, NativeDialogue] = {}
                slots = target - len(enrolled()) if adaptive_pool and target else workers
                for seed_row in pending[:workers]:
                    if seed_row.number not in saved and seed_row.number not in native_saved:
                        if slots <= 0:
                            break
                        slots -= 1
                    if workers > 1:
                        cost = replay_estimate(seed_row)
                        if batch and cost > balance + 1e-10:
                            break
                        balance -= cost
                    batch[seed_row.number] = seed_row
                del pending[: len(batch)]
                return batch

            def reserve_native(number: int, scenario: str) -> None:
                record: Json = {"end_reason": "pending", "turns": []}
                if adaptive_pool:
                    fresh_choices[number] = scenario
                    record["agreement_scenario"] = scenario
                save_progress(engine, experiment, native_stage, number, record)
                native_saved[number] = record

            def reserve_native_batch(balance: float) -> list[int]:
                # Restore partial assignments before spending on new starts. They
                # already occupy their slots, and can finish at the pair cap.
                count = min(workers, provider_workers(buyer, provider.name, None))
                numbers: list[int] = []
                if prior := reservations():
                    for number in prior[:count]:
                        price = fresh_prices[fresh_assignment(number)][1]
                        if numbers and price > balance:
                            break
                        balance -= price
                        numbers.append(number)
                    return numbers
                if target is not None:
                    used = len(enrolled()) if adaptive_pool else len(selected)
                    count = min(count, target - used)
                elif can_skip_all_questions:
                    # Check for a full cycle of empty starts before another cycle.
                    count = min(count, len(active_names - empty_starts))
                first = next_number()
                for number in range(first, first + count):
                    scenario = fresh_assignment(number)
                    price = fresh_prices[scenario][1]
                    if price > balance:
                        if numbers:
                            break
                        raise BudgetCapReached(
                            f"Insufficient budget for the next native pair (estimate ${price:.2f})"
                        )
                    balance -= price
                    reserve_native(number, scenario)
                    numbers.append(number)
                return numbers

            graded: dict[int, Json] = {}
            tried_claims: set[str] = set()

            async def grade_rows(
                batch: list[NativeDialogue], allowance_fn: Callable[[], float] | None
            ) -> None:
                if not primary_book or not batch:
                    return
                from brao.calibration.paired_verification import grade_primary

                annotations = dict(scores)
                texts = await report_evidence(
                    Ledger(engine, blobs),
                    study,
                    stage,
                    protocol,
                    cfg.company,
                    batch,
                    saved,
                    annotations,
                    provider.name,
                )
                audit = make_report(
                    design,
                    batch,
                    saved,
                    texts,
                    "Grading",
                    0.0,
                    scores=annotations,
                    hits_at=cfg.report.hits_at,
                )
                audit.update(stage=stage, study=experiment)
                audit["graybox"]["source_collection"] = source_kind
                restore_web_evidence(audit, study, engine, blobs)
                view = verification_view(audit, cfg)
                graded.update(
                    await grade_primary(
                        view,
                        study,
                        buyer,
                        engine,
                        blobs,
                        rules_for(cfg, set(view["design"]["module_groups"])),
                        plan,
                        allowance_fn,
                        tried_claims,
                    )
                )

            def fixed_pending(current: list[NativeDialogue]) -> bool:
                return plan["method"] == "fixed" and (
                    target is None or len(current) < target or not all(settled(r) for r in current)
                )

            def primary_result(current: list[NativeDialogue], rule: Json = plan) -> Json:
                from brao.calibration.graybox_report import primary_change

                change = primary_change(
                    current,
                    saved,
                    scores,
                    rule,
                    kind,
                    error_probability(level),
                    pool=pool,
                    graded=graded,
                )
                pending_sample = fixed_pending(current)
                if separate and pool:
                    if pending_sample:
                        if rule.get("interval_method") == PAIRED_SCORE:
                            for part in change["by_scenario"].values():
                                part["difference_interval_pp"] = None
                        change = agreement.decision_summary(
                            change["by_scenario"], rule, pending=True
                        )
                    return {**rule, **change}
                decision = (
                    verdict(rule, change) if change["difference_interval_pp"] else "Inconclusive"
                )
                if pending_sample:
                    if rule.get("interval_method") == PAIRED_SCORE:
                        change["difference_interval_pp"] = None
                    decision = "Fixed sample pending"
                return {**rule, **change, "decision": decision}

            # A pending source is assigned even when later pairs have completed.
            # A future dialogue that ends before a question is not assigned yet.
            def enrolled() -> list[NativeDialogue]:
                started = [r for r in selected if r.number in saved or r.number in native_saved]
                if unfinished:
                    return sorted(started + unfinished, key=lambda row: row.number)
                return started

            def stopping_decision() -> str:
                if not early_stop:
                    return agreement.UNKNOWN
                current = enrolled()
                result = primary_result(current)
                if adaptive_pool:
                    active_names.intersection_update(result["unresolved_scenarios"])
                    # A resolved scenario never receives another paid start.
                    # Unknown receipts stay assigned, even when evidence is missing.
                    pending[:] = [
                        r
                        for r in pending
                        if r.scenario in active_names
                        and (
                            r.number in saved
                            or r.number in native_saved
                            or target is None
                            or len(current) < target
                        )
                    ]
                    # Previously assigned repairs already occupy their slots, even
                    # when the next available seed has a smaller ID.
                    pending.sort(
                        key=lambda r: r.number not in saved and r.number not in native_saved
                    )
                    if active_names:
                        return agreement.UNKNOWN
                return str(result["decision"])

            def admit(row: NativeDialogue) -> Json:
                if row.number not in saved:
                    saved[row.number] = {"turns": {}, "scenario": row.scenario or name}
                    save_progress(engine, experiment, stage, row.number, saved[row.number])
                return saved[row.number]

            prefix = enrolled()
            await grade_rows(prefix, None)
            if extend_for_precision and not followup:
                original_result = primary_result(prefix, original_plan)
                if original_result["decision"] not in {"Improvement", "Decline"} or any(
                    number > (prefix[-1].number if prefix else 0) for number in saved
                ):
                    raise ConfigError(
                        "precision follow-up requires the full sample at the original decision"
                    )
                followup = {
                    "plan": plan,
                    "original_result": original_result,
                    "original_spent_usd": paired_spend(engine),
                }
            prior_decision = stopping_decision() if prefix else agreement.UNKNOWN
            if (
                (pending or can_extend())
                and prior_decision == "Inconclusive"
                and not report_only
                and approve_usd is None
                and pending_estimate() > study.cal.budget.confirm_above_usd
            ):
                raise CheckpointRequired(
                    "set --approve-usd for the graybox replay after reviewing its estimate"
                )
            if not report_only:
                bind_check_plan(study, stage, design, save=True)
                with engine.begin() as conn:
                    if (read_check_plan(conn, experiment, settings_key) or {}) != settings:
                        raise ConfigError("another collector updated the plan; retry")
                    collection = {
                        "pairs": target,
                        "auto_extend": target is None,
                        "native_plan_hash": native_plan_hash,
                        "budget_usd": budget_usd,
                        "native_annotations": native_annotations,
                        "native_web_saved": True,
                    }
                    if followup:
                        collection["precision_followup"] = followup
                    if power_plan:
                        collection["power_plan"] = power_plan
                    conn.execute(
                        insert(t.check_plans)
                        .values(experiment=experiment, stage=settings_key, plan=collection)
                        .on_conflict_do_update(
                            index_elements=["experiment", "stage"], set_={"plan": collection}
                        )
                    )
            initial = spent(engine, experiment)
            if not report_only and initial.unpriced:
                raise ConfigError("the page study contains unpriced charges")
            cap = approve_usd if approve_usd is not None else study.cal.budget.confirm_above_usd

            def remaining() -> float:
                book = spent(engine, experiment)
                if book.unpriced:
                    return 0.0
                limits = [
                    study.cal.budget.usd_total - book.total,
                    cap - (book.total - initial.total),
                ]
                if budget_usd is not None:
                    limits.append(budget_usd - paired_spend(engine))
                if study.cal.budget.usd_per_provider is not None:
                    limits.extend(
                        study.cal.budget.usd_per_provider - book.by_provider.get(p, 0)
                        for p in (provider.name, extractor.name)
                    )
                return min(limits)

            from brao.calibration.extractor_report import Cache, attach_extractor

            extractor_cache: Cache = {}

            async def publish(status: str | None, active: frozenset[int] = frozenset()) -> Json:
                # Refresh paid prefixes after an interruption. Counts and stopping
                # decisions must include the same assignments that appear in the report.
                unfinished[:] = await read_reservations(active)
                started = enrolled()
                # Recovery can edit a partial receipt. Never write those reconstructed
                # fields back into a conversation still being collected.
                snapshot = saved.copy() if active else saved
                for number in active:
                    if number in saved:
                        snapshot[number] = deepcopy(saved[number])
                annotations = dict(scores)
                texts = await report_evidence(
                    Ledger(engine, blobs),
                    study,
                    stage,
                    protocol,
                    cfg.company,
                    started,
                    snapshot,
                    annotations,
                    provider.name,
                    active=active,
                )
                finished = sum(completed(row) for row in selected)
                if adaptive_pool and status is None:
                    stopping_decision()
                    if not pending and not can_extend():
                        if any(not settled(r) for r in started if r.scenario in active_names):
                            status = "Incomplete"
                        elif all(completed(r) for r in started):
                            status = "Complete"
                        else:
                            status = "Complete with unknown outcomes"
                if (
                    status in (None, "Complete", "Complete with unknown outcomes")
                    and not pending
                    and empty_cycle()
                ):
                    status = (
                        "No buyer questions in a full round of native starts. "
                        "Set --pairs to continue."
                    )
                status = status or (
                    "Ready to continue native collection"
                    if not pending and can_extend() and report_only
                    else "Incomplete"
                    if pending or reservations()
                    else "Complete"
                    if finished == len(selected)
                    else "Complete with unknown outcomes"
                    if all(settled(r) for r in selected)
                    else "Incomplete"
                )
                result = make_report(
                    design,
                    started,
                    snapshot,
                    texts,
                    status,
                    paired_spend(engine),
                    scores=annotations,
                    hits_at=cfg.report.hits_at,
                    native_reference=rows if separate else None,
                    fixed_pending=fixed_pending(started),
                )
                result.update(stage=stage, study=experiment)
                with engine.connect() as conn:
                    attach_retry_issues(
                        result,
                        conn,
                        blobs,
                        experiment,
                        {
                            a["run_key"]: a["answer_blob"]
                            for group in result["groups"]
                            for node in group["nodes"]
                            for a in node["answers"]
                            if a.get("answer_blob")
                        },
                    )
                # Keep the publication self-contained, including a pool whose
                # budget ran out before every assignment got a first pair.
                panel = result["graybox"]
                if primary_book:
                    await grade_rows([r for r in started if r.number not in active], None)
                if claude:
                    _attach_tool_attempts(result, engine, blobs, experiment, stage)
                    panel["source_coverage"]["search_requests"] = _claude_search_usage(
                        engine, experiment, stage
                    )
                panel.update(
                    scenarios=names,
                    source_collection=source_kind,
                    buyer_mode=source_mode,
                    **({} if separate else {"weighting": weighting}),
                    planned_allocation=allocation if target and not adaptive_pool else None,
                )
                if not pool:
                    panel["allocation"] = selection.allocation([name] * len(started))
                    for dialogue in result["dialogues"]:
                        number = dialogue["pair"]
                        dialogue["scenario"] = name
                        dialogue["source_dialogue"] = (
                            number - int(source_kind != "agreement")
                            if number <= rows[-1].number
                            else None
                        )
                if check:
                    from brao.calibration.edit_exposure import delivered_edits

                    panel["edit_exposure"] = delivered_edits(result, blobs)
                    for scenario_id, coverage in panel["edit_exposure"]["by_scenario"].items():
                        if coverage["pairs"]:
                            echo(
                                f"  {scenario_id} · changed text returned to B in "
                                f"{coverage['changed_pairs']}/{coverage['pairs']} pairs "
                                f"({coverage['unknown_pairs']} unknown)."
                            )
                if followup:
                    result["graybox"]["precision_followup"] = followup
                if power_plan:
                    result["graybox"]["power_plan"] = power_plan
                panel["interval_method"] = "Paired gain/loss Bernoulli mixture confidence sequences"
                panel["interval_scope"] = (
                    "One metric, turn and paired contrast across independent pairs. "
                    "Each gain and loss sequence receives half of the contrast's error allowance."
                )
                if panel.get("fixed_score"):
                    panel["interval_method"] = "Paired Newcombe score intervals (method 10)"
                    panel["interval_scope"] = (
                        "One prespecified metric and turn across independent pairs."
                    )
                if pool and separate:
                    panel["interval_scope"] = (
                        "One metric and turn. Simultaneous intervals across all assigned scenarios "
                        "using Bonferroni allocation. Each scenario is assessed separately."
                    )
                elif pool:
                    result["graybox"]["interval_scope"] = (
                        "One metric and turn. Simultaneous intervals across scenarios "
                        "with Bonferroni allocation, combined using the assigned scenario weights."
                    )
                if panel.get("fixed_score"):
                    panel["interval_scope"] += (
                        " Approximate at the planned sample. Unknown outcomes use a conservative "
                        "bound across possible scores."
                    )
                elif plan.get("interval_method") == PAIRED_SCORE:
                    panel["interval_scope"] += (
                        " Interim estimates only. The fixed interval is pending."
                    )
                result["graybox"]["primary_result"] = primary_result(started)
                if separate and pool:
                    for key, part in panel["by_scenario"].items():
                        part["primary_result"] = {
                            **plan,
                            **panel["primary_result"]["by_scenario"][key],
                        }
                reason = status
                if status == "Complete":
                    reason = (
                        "Native sample exhausted"
                        if catalog is None
                        and (target == len(rows) or not target or len(started) < target)
                        else "Pair limit reached"
                    )
                if (
                    report_only
                    and status == "Ready to continue native collection"
                    and not reservations()
                    and allowance < fresh_prices[fresh_assignment(next_number())][1]
                ):
                    next_price = fresh_prices[fresh_assignment(next_number())][1]
                    reason = status = (
                        f"Insufficient budget for next native pair (${next_price:.2f})"
                    )
                    result["graybox"]["status"] = status
                    for group in result["groups"]:
                        group["status"] = status
                result["graybox"].update(
                    planned_pairs=target,
                    completed_pairs=finished,
                    seed_pairs=sum(r.number <= rows[-1].number for r in started),
                    new_native_starts=len(native_saved),
                    new_native_spent_usd=stage_cost(engine, experiment, native_stage),
                    replay_spent_usd=stage_cost(engine, experiment, stage),
                    budget_usd=budget_usd,
                    stop_reason=reason,
                )
                decision = result["graybox"]["primary_result"]["decision"]
                if (
                    early_stop
                    and not panel["primary_result"].get("unresolved_scenarios")
                    and decision != "Inconclusive"
                    and status != "Collecting"
                ):
                    status = result["graybox"]["status"] = decision
                    result["graybox"]["stop_reason"] = decision
                    for group in result["groups"]:
                        group["status"] = status
                if (
                    check
                    and plan["turn"] == "final"
                    and plan["metric"] == "recommended"
                    and decision != "Fixed sample pending"
                    and (
                        bounds := panel["turns"]["final"]["variant_vs_original"][
                            "difference_interval_pp"
                        ]
                    )
                ):
                    low, high = bounds
                    panel["final_recommendation_conclusion"] = (
                        "Favours edited pages"
                        if low > 0
                        else "Favours original pages"
                        if high < 0
                        else "Interval includes zero"
                    )
                result["graybox"].update(
                    company_label=display,
                    scenario_label=f"{len(names)} scenarios" if pool else scenario_labels[name],
                    scenario_labels=scenario_labels,
                    proposal=check.hypothesis.proposal if check and check.hypothesis else None,
                    module_labels={key: cfg.label(key) for key in cfg.modules},
                )
                restore_web_evidence(result, study, engine, blobs)
                attach_extractor(result, blobs, extractor_cache)
                view = verification_view(result, cfg)
                checks = rules_for(cfg, set(view["design"]["module_groups"]))
                if checks:
                    attach_saved(view, study, engine, blobs, checks, buyer_config=buyer.cal)
                    attach_grades(result, view["verification"])
                write_graph_report(directory, result)
                publish_entry(directory, *route)
                echo(
                    f"{status} · {finished}"
                    + (f"/{target}" if target else "")
                    + " dialogue replays complete · "
                    f"${result['graybox']['spent_usd']:.2f} · {entry}"
                )
                return result

            stop = None
            if primary_book and prefix and not report_only and prior_decision == "Inconclusive":
                try:
                    await grade_rows(prefix, remaining)
                except (BudgetCapReached, ProvidersUnavailable) as exc:
                    return await publish(str(exc))
                prior_decision = stopping_decision()
            if prior_decision != "Inconclusive":
                return await publish(prior_decision)
            # Free outcomes still enter the same sequential prefix as paid pairs.
            while pending and not report_only:
                row = pending[0]
                issue = row.native_issue(require_sources=not claude)
                if (row.turns or not row.pruned) and not (plan["turn"] == "final" and issue):
                    break
                record = admit(row)
                if issue:
                    record.update(issue=issue, terminal=True)
                    save_progress(engine, experiment, stage, row.number, record)
                pending.pop(0)
                if early_stop and (decision := stopping_decision()) != "Inconclusive":
                    return await publish(decision)
            work = not report_only and (pending or can_extend())
            if work and remaining() <= 0:
                stop = "Insufficient budget for the next graybox reply"
            elif work:
                measure._check_keys({provider.name: provider}, {provider.name: extractor})
                price_items: list[tuple[UsageKind, str]] = [
                    ("llm", provider.model),
                    ("llm", extractor.model),
                ]
                if claude:
                    price_items.append(("tool", "anthropic_web_search"))
                if can_extend():
                    price_items.extend(native_prices)
                problems = study.pricing.problems(price_items, today=dt.date.today())
                if problems:
                    raise ConfigError("; ".join(problems))
                fetcher = Fetcher(
                    study.cal.web.fetcher,
                    blobs,
                    retain_document=True,
                    source_documents=True,
                    claude_metadata=metadata,
                )
                try:
                    snapshots = PageSnapshots(
                        engine,
                        blobs,
                        fetcher,
                        experiment,
                        stage,
                        documents,
                        provider.blackbox if claude else None,
                        page_chars=reader_design["page_chars"],
                        turn_chars=reader_design.get("turn_chars"),
                        action_policy=action_policy,
                    )
                    async with (
                        AsyncExitStack() as native_sessions,
                        Ledger(engine, blobs, study.pricing) as ledger,
                        (anthropic_client if claude else openai_client)(
                            provider.api_key_env, timeout=RUN_TIMEOUT_S, retries=0
                        ) as client,
                    ):
                        await measure._register(ledger, study)
                        replay = Replay(
                            ledger,
                            study,
                            provider,
                            stage,
                            protocol,
                            cfg.company,
                            reply_price,
                            remaining,
                            client,
                            location=buyer.cal.web.default_location if claude else None,
                            page_callers=page_callers,
                        )
                        await publish("Collecting")
                        native_session_started = False
                        rolling = plan["method"] == "fixed" and workers > 1

                        async def collect_pair(
                            number: int, _index: int, _funded: bool
                        ) -> Json | None:
                            nonlocal stop
                            if number not in batch:
                                scenario = fresh_assignment(number)
                                try:
                                    receipt = await graybox_native.acquire(
                                        catalogs[scenario],
                                        cfg,
                                        ledger,
                                        number,
                                        remaining,
                                        native_reply_price,
                                        echo,
                                        scenario=scenario,
                                        fresh_seed=fresh_seed,
                                        retry_closing=retry_closings.get(number),
                                    )
                                except BudgetCapReached as exc:
                                    # Resume a partial native dialogue explicitly.
                                    stop = str(exc)
                                    return None
                                if receipt is None:
                                    stop = "Native dialogue incomplete; resume the same command"
                                    return None
                                if adaptive_pool:
                                    receipt["agreement_scenario"] = scenario
                                if number in retry_closings and number in saved:
                                    # Clear the stale terminal flag before committing
                                    # a repaired final, even if replay is interrupted.
                                    save_progress(engine, experiment, stage, number, saved[number])
                                save_progress(engine, experiment, native_stage, number, receipt)
                                native_saved[number] = receipt
                                fresh = fresh_dialogue(number, receipt, ledger)
                                register_turns(fresh)
                                batch[number] = fresh
                                if rolling:
                                    selected.append(fresh)
                                    selected.sort(key=lambda r: r.number)
                            current = batch[number]
                            record = admit(current)
                            failed_native = native_saved.get(number, {}).get("end_reason") in {
                                "provider_failure",
                                "selector_failure",
                            }
                            issue = current.native_issue(require_sources=not claude)
                            if plan["turn"] == "final" and issue:
                                retryable = graybox_native.retryable_closing(
                                    native_saved.get(number, {})
                                )
                                record.update(issue=issue, terminal=not retryable)
                                save_progress(engine, experiment, stage, number, record)
                            else:
                                closing, surveys, _ = policies[current.scenario or name]
                                try:
                                    await replay.dialogue(
                                        current,
                                        record,
                                        snapshots,
                                        baseline_only=not check,
                                        closing_policy=closing,
                                        survey_policies=surveys,
                                    )
                                except (
                                    BudgetCapReached,
                                    ProvidersUnavailable,
                                    SnapshotUnavailable,
                                ) as exc:
                                    record["issue"] = str(exc)
                                    save_progress(engine, experiment, stage, number, record)
                                    if (
                                        isinstance(exc, SnapshotUnavailable)
                                        and continue_with_pending_sources
                                    ):
                                        echo(f"Pair {number} awaits its source. {exc}")
                                        return record
                                    if isinstance(exc, BudgetCapReached) and not isinstance(
                                        exc, ReservationDenied
                                    ):
                                        # Do not let the worker pool retry a paid partial turn.
                                        stop = str(exc)
                                        return None
                                    raise
                                ready.add(number)
                            if failed_native:
                                stop = "Native collection failed; inspect the saved pair"
                                return None
                            return record

                        async def fixed_collection(limit: int) -> None:
                            # The assignment order is fixed before any completion.
                            # Native slots already reserved on disk count towards it.
                            prior = reservations()
                            native_workers = provider_workers(buyer, provider.name, None)

                            def cost(number: int) -> float:
                                if number in batch:
                                    return replay_estimate(batch[number])
                                return fresh_prices[fresh_assignment(number)][1]

                            def take(active: set[int]) -> int | None:
                                if stop:
                                    return None
                                # Protect the estimated remaining work of siblings,
                                # in addition to the ledger gate on each actual call.
                                available = remaining() - sum(cost(n) for n in active)
                                if pending:
                                    row = pending[0]
                                    if active and replay_estimate(row) > available + 1e-10:
                                        return None
                                    batch[row.number] = pending.pop(0)
                                    admit(row)
                                    return row.number
                                at_cap = len(rows) + len(native_saved) >= limit
                                if not catalog or (not prior and at_cap):
                                    return None
                                if sum(n not in batch for n in active) >= native_workers:
                                    return None
                                number = prior[0] if prior else next_number()
                                price = cost(number)
                                if price > available + 1e-10:
                                    if active:
                                        return None
                                    if not prior:
                                        raise BudgetCapReached(
                                            "Insufficient budget for the next native pair "
                                            f"(estimate ${price:.2f})"
                                        )
                                if prior:
                                    prior.pop(0)
                                else:
                                    reserve_native(number, fresh_assignment(number))
                                return number

                            async def run(number: int) -> Json | None:
                                adaptive = (
                                    number not in batch
                                    and catalogs[fresh_assignment(number)].mode == "adaptive"
                                )
                                async with buyer_selector.local_session(adaptive):
                                    return await collect_pair(number, 0, remaining() > 0)

                            async def checkpoint(active: set[int]) -> None:
                                settled_rows = [batch[n] for n in sorted(ready - active)]
                                await grade_rows(settled_rows, remaining)
                                ready.intersection_update(active)
                                await publish("Collecting", frozenset(active))

                            await collect_fixed_pairs(workers, take, run, checkpoint)
                            if not stop:
                                await grade_rows([batch[n] for n in sorted(ready)], remaining)

                        with shared_allowance(remaining):
                            if rolling:
                                assert target is not None
                                batch: dict[int, NativeDialogue] = {}
                                ready: set[int] = set()
                                await fixed_collection(target)
                            while not rolling and (pending or can_extend()):
                                if early_stop:
                                    decision = stopping_decision()
                                    if decision != "Inconclusive":
                                        stop = decision
                                        break
                                    if not pending and not can_extend():
                                        break
                                # Freeze the assignment prefix before concurrent work.
                                # Each call still reserves its share of the same ledger.
                                batch = replay_batch(remaining())
                                ready = set()
                                top_up = not batch
                                numbers = list(batch) or reserve_native_batch(remaining())
                                adaptive = top_up and any(
                                    catalogs[fresh_assignment(n)].mode == "adaptive"
                                    for n in numbers
                                )
                                if adaptive and workers == 1 and not native_session_started:
                                    await native_sessions.enter_async_context(
                                        buyer_selector.local_session(True)
                                    )
                                    native_session_started = True

                                try:
                                    await collect_starts(
                                        [(number, 0) for number in numbers],
                                        workers,
                                        adaptive and workers > 1,
                                        remaining,
                                        collect_pair,
                                        lambda *_: None,
                                    )
                                finally:
                                    if top_up:
                                        # Completion order must never change assignments,
                                        # even if a sibling stopped with a paid prefix.
                                        for number in numbers:
                                            if number in batch:
                                                selected.append(batch[number])
                                                track_start(batch[number])
                                        selected.sort(key=lambda r: r.number)
                                        unfinished[:] = [
                                            r for r in unfinished if r.number not in batch
                                        ]
                                if stop:
                                    break
                                await grade_rows(
                                    [batch[n] for n in numbers if n in ready], remaining
                                )
                                if workers > 1 or len(saved) == 1 or len(saved) % 5 == 0:
                                    await publish("Collecting")
                except (BudgetCapReached, ProvidersUnavailable, SnapshotUnavailable) as exc:
                    stop = str(exc)
                finally:
                    await fetcher.close()
            return await publish(stop)
        finally:
            engine.dispose()
