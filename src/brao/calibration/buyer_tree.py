"""Run the reviewed buyer messages on each arm's own visible transcript."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import select

from brao.answer.discovery import parse_discovery
from brao.answer.mentions import (
    MentionTarget,
    apply_mention_review,
    load_evidence,
    mentioned,
    response_object,
)
from brao.answer.products import PartialRivals, read_products
from brao.budget.guard import Caps, spent
from brao.calibration.data import matched_shortlist
from brao.calibration.rank_metrics import seller_metrics
from brao.category import buyer_selector
from brao.category.mentioned_competitors import Ending, RoutingReply
from brao.errors import BudgetCapReached, ConfigError, ProvidersUnavailable
from brao.llm.base import Completion, ProviderUnavailable
from brao.llm.factory import make_llm
from brao.runners.jobs import Job, plan_jobs
from brao.runners.study import Study
from brao.runners.whitebox.costs import CallBudget, llm_reserve
from brao.runners.whitebox.forks import DialoguePage
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.storage.db import StorageError
from brao.storage.ledger import Ledger, RunSpec, short_error
from brao.vendors.match import VendorMatcher

Box = Literal["bb", "wb"]


@dataclass
class Tree:
    study: Study
    paths: dict[str, list[str]]
    children: dict[str, list[str]]
    levels: list[list[str]]

    def needs_selector(self, node: str) -> bool:
        return any(
            not self.study.buyer_turns[key].shared_step for key in self.children.get(node, ())
        )

    @classmethod
    def compile(cls, study: Study, endpoints: list[str], *, shared: bool) -> Tree:
        representatives: dict[tuple[str, ...], str] = {}
        aliases: dict[str, str] = {}
        paths: dict[str, list[str]] = {}
        children: dict[str, dict[str, None]] = defaultdict(dict)
        levels: list[dict[str, None]] = []
        for end_id in endpoints:
            end = study.buyer_turns[end_id]
            prefix: tuple[str, ...] = (end.brief,) if shared else (end.brief, end.scenario)
            path: list[str] = []
            for i in range(end.index + 1):
                key = end.at(i)
                turn = study.buyer_turns[key]
                # A conditional closing can share its open fallback text with another
                # node, but only disclosure nodes produce competitor evidence.
                if turn.mentioned_comparison:
                    prefix += ("mentioned-final" if turn.final else "mentioned-disclosure",)
                # Equal wording alone cannot merge a fixed step with an adaptive one.
                prefix += ("shared" if turn.shared_step else "adaptive", turn.text)
                node = representatives.setdefault(prefix, key)
                aliases[key] = node
                if len(levels) <= i:
                    levels.append({})
                levels[i][node] = None
                if path:
                    children[path[-1]][node] = None
                path.append(node)
            paths[end_id] = path
        return cls(
            replace(study, buyer_prefixes=aliases),
            paths,
            {key: list(nodes) for key, nodes in children.items()},
            [list(nodes) for nodes in levels],
        )


@dataclass
class Reply:
    row: Any
    text: str | None
    ids: tuple[str, ...] | None
    vendors: list[dict[str, Any]] | None = None
    mention_evidence: dict[str, Any] | None = None
    product_grade: dict[str, Any] | None = None
    partial_rivals: PartialRivals | None = None

    def metrics(self, seller: str) -> dict[str, Any]:
        return seller_metrics(seller, self.ids, self.product_grade)

    def for_routing(self, seller: str, matcher: VendorMatcher, study: Study) -> RoutingReply:
        recommended = self.metrics(seller)["recommended"]
        seen = mentioned(
            self.text,
            seller,
            matcher,
            study.mention_target,
            self.mention_evidence,
            recommended=recommended is True,
        )
        return RoutingReply(self.vendors, seen, recommended, self.partial_rivals)

    def retryable(self, study: Study) -> bool:
        return bool(
            self.row.status != "done"
            and (
                self.row.status != "failed"
                or self.row.attempt < study.attempt_limit(self.row.run_key)
            )
        )

    def settled(self, study: Study) -> bool:
        return bool(
            self.row.status == "done"
            or (
                self.row.status == "failed"
                and self.row.attempt >= study.attempt_limit(self.row.run_key)
            )
        )


def saved_rivals(
    blobs: BlobStore,
    attrs: dict[str, Any],
    text: str,
    target: MentionTarget | None,
) -> tuple[list[dict[str, Any]] | None, PartialRivals | None]:
    """Use the same frozen extractor evidence for live routing and offline previews."""
    data = blobs.available_text(attrs.get("vendors_blob"))
    if data is not None:
        return parse_discovery('{"vendors":' + data + "}", text, saved=True), None
    if (
        target
        and target.product_version >= 6
        and (
            (attrs.get("product_grade") or {}).get("competitor_issue")
            or (target.product_version == 7 and attrs.get("mention_issue"))
        )
    ):
        # A rejected seller row can still leave useful competitor evidence.
        # Both harnesses keep the model output for this purpose.
        raw = blobs.available_text(attrs.get("extraction_response_blob"))
        if raw:
            return None, read_products(response_object(raw), text, target).partial_rivals
    return None, None


def read_saved_reply(
    ledger: Ledger,
    study: Study,
    matcher: VendorMatcher,
    spec: RunSpec,
    mention_review: dict[str, dict[str, str]] | None = None,
) -> Reply | None:
    with ledger.engine.connect() as conn:
        row = conn.execute(select(t.runs).where(t.runs.c.run_key == spec.run_key)).first()
        if row is None:
            return None
        text = ledger.blobs.available_text(row.answer_blob) if row.status == "done" else None
        ids = None
        if text is not None and row.extraction == "extractor":
            names = list(
                conn.scalars(
                    select(t.shortlists.c.raw_name)
                    .where(t.shortlists.c.run_key == spec.run_key)
                    .order_by(t.shortlists.c.rank)
                )
            )
            ids = matched_shortlist(names, matcher, len(names))
        vendors = None
        partial_rivals = None
        mention_evidence = None
        grade = None
        if text is not None and (
            study.mention_target or study.vendor_role_template(spec.intent_id)
        ):
            attrs = conn.scalar(
                select(t.events.c.attributes)
                .where(
                    t.events.c.run_key == spec.run_key,
                    t.events.c.attempt == row.attempt,
                    t.events.c.name == f"{spec.harness}.extraction",
                )
                .order_by(t.events.c.end.desc())
                .limit(1)
            )
            mention_evidence = (
                load_evidence(ledger.blobs, attrs.get("company_mention")) if attrs else None
            )
            grade = attrs.get("product_grade") if attrs else None
            reviewed = (mention_review or {}).get(spec.run_key)
            if reviewed and reviewed["answer_blob"] == row.answer_blob:
                mention_evidence = apply_mention_review(mention_evidence, reviewed)
            if attrs:
                vendors, partial_rivals = saved_rivals(
                    ledger.blobs, attrs, text, study.mention_target
                )
        return Reply(
            row,
            text if row.extraction != "refused" else None,
            ids,
            vendors,
            mention_evidence,
            grade,
            partial_rivals,
        )


class DialogueRunner:
    def __init__(
        self,
        tree: Tree,
        ledger: Ledger,
        name: str,
        box: Box,
        mode: str,
        phase: str,
        repeat: int,
        selector: str,
        selector_max_tokens: int,
        remaining: Callable[[], float],
        *,
        checkpoint_selector: bool = False,
        continue_on_skip: bool = False,
        count_redundant_final: bool = False,
        page: DialoguePage | None = None,
        mention_review: dict[str, dict[str, str]] | None = None,
    ):
        self.tree, self.ledger = tree, ledger
        self.name, self.box, self.mode, self.phase = name, box, mode, phase
        self.selector, self.remaining = selector, remaining
        self.selector_max_tokens = selector_max_tokens
        self.checkpoint_selector = checkpoint_selector
        self.continue_on_skip = continue_on_skip
        self.mention_review = mention_review or {}
        self.count_redundant_final = count_redundant_final
        self.answered_closings: dict[str, str] = {}
        self.matcher = tree.study.product_matcher()
        jobs = plan_jobs(
            tree.study,
            harness=box,
            phase=phase,
            providers=[name],
            intents=tree.study.intents,
            repeats=repeat + 1,
            start_repeat=repeat,
        )
        self.page = page
        self.jobs = {j.spec.intent_id: j for j in jobs}
        if page:
            for node in page.shared_nodes:
                job = self.jobs[node]
                self.jobs[node] = replace(job, spec=replace(job.spec, phase=page.control_phase))
        self.replies: dict[str, Reply] = {}
        # A skip advances the schedule without adding a message to either model's history.
        # Only a terminal rejection prunes a path under the new enumeration policy.
        self.skipped: set[str] = set()
        self.pruned: set[str] = set()
        self.terminal_selectors: set[str] = set()
        self.admitted: set[str] = set()
        self.routing: dict[str, dict[str, Any]] = {}
        self.endings: dict[str, Ending] = {}
        self.uses_mentioned_comparisons = any(
            tree.study.buyer_turns[end].mentioned_comparison for end in tree.paths
        )

    def read(self, spec: RunSpec) -> Reply | None:
        return read_saved_reply(
            self.ledger, self.tree.study, self.matcher, spec, self.mention_review
        )

    def visible_prefix(self, key: str) -> list[str]:
        study = self.tree.study
        turn = study.buyer_turns[key]
        prior = (study.buyer_prefixes[turn.at(i)] for i in range(turn.index))
        return [node for node in prior if node not in self.skipped]

    def prepare_children(self, parent: str, last_reply: str | None = None) -> list[str]:
        study = self.tree.study
        choices = []
        for key in self.tree.children[parent]:
            turn = study.buyer_turns[key]
            if turn.final and (policy := turn.mentioned_comparison):
                job = self.jobs[key]
                with self.ledger.engine.connect() as conn:
                    saved = conn.scalar(
                        select(t.events.c.attributes)
                        .where(
                            t.events.c.run_key == job.spec.run_key,
                            t.events.c.name == "buyer.ending",
                        )
                        .order_by(t.events.c.attempt.desc(), t.events.c.end.desc())
                        .limit(1)
                    )
                if saved:
                    ending = Ending.from_record(saved, self.ledger.blobs)
                else:
                    seller = self.matcher.vendor_id(policy.company)
                    evidence = [
                        self.replies[prior].for_routing(seller, self.matcher, study)
                        for prior in self.visible_prefix(key)
                    ]
                    ending = policy.resolve(
                        evidence,
                        self.matcher,
                        seed=study.cal.experiment.seed,
                        endpoint=key,
                        repeat=job.spec.repeat_idx,
                        open_question=turn.text,
                    )
                self.endings[key] = ending
                if ending.kind == "stop":
                    # The gate settled the dialogue. No further answer or selector is due.
                    self.answered_closings[key] = last_reply or parent
                    self.pruned.add(key)
                if ending.question is None:
                    continue
                self.jobs[key] = replace(job, prompt=ending.question)
            choices.append(key)
        return choices

    def saved_selector_response(
        self, spec: RunSpec, choices: dict[str, str], decision_ids: tuple[str, ...]
    ) -> Completion | None:
        with self.ledger.engine.connect() as conn:
            attrs = conn.scalar(
                select(t.events.c.attributes)
                .where(
                    t.events.c.run_key == spec.run_key, t.events.c.name == "buyer.selector_response"
                )
                .order_by(t.events.c.attempt.desc(), t.events.c.end.desc())
                .limit(1)
            )
        if attrs:
            raw = self.ledger.blobs.available_text(attrs["response_blob"])
            if raw is not None:
                try:
                    buyer_selector.decisions(raw, choices)
                    buyer_selector.answered_closings(raw, decision_ids)
                except ValueError:
                    return None
                return Completion(raw, attrs["model"], ())
        return None

    async def select(
        self,
        node: Job,
        history: list[dict[str, str]],
        brief: str,
        collect: bool,
        children: list[str],
        last_reply: str | None = None,
    ) -> set[str]:
        last_reply = last_reply or node.spec.intent_id
        choices = {str(i): self.jobs[key].prompt for i, key in enumerate(children, 1)}
        mentioned_ids = tuple(
            str(i)
            for i, key in enumerate(children, 1)
            if key in self.endings and self.endings[key].kind == "named"
        )
        decision_ids = tuple(
            str(i)
            for i, key in enumerate(children, 1)
            if self.count_redundant_final
            and self.tree.study.buyer_turns[key].general_closing
            and str(i) not in mentioned_ids
        )
        spec = replace(node.spec, phase=node.spec.phase + "-selector")
        record = self.read(spec)
        cached = (
            self.saved_selector_response(spec, choices, decision_ids)
            if (self.checkpoint_selector and record and record.retryable(self.tree.study))
            else None
        )
        if (collect or cached) and (not record or record.retryable(self.tree.study)):
            study = self.tree.study
            comparison_ids = tuple(
                str(i) for i, key in enumerate(children, 1) if study.buyer_turns[key].competitor
            )
            message = buyer_selector.prompt(
                brief,
                history,
                choices,
                comparison_ids=comparison_ids,
                decision_ids=decision_ids,
                mentioned_ids=mentioned_ids,
            )
            cap = study.cal.budget
            budget = CallBudget(
                Caps(cap.usd_total, cap.usd_per_provider, self.remaining()),
                spent(self.ledger.engine, spec.experiment),
            )
            reserve = llm_reserve(study.pricing, self.selector, message, self.selector_max_tokens)
            p = study.cal.endpoint(self.selector)
            if cached is None:
                budget.ensure(self.name, reserve)
            await self.ledger.plan([spec])
            handle = await self.ledger.start(spec)

            async def invoke() -> Completion:
                if cached:
                    return cached
                llm = make_llm(self.selector, p.api_key_env, fallbacks=False)
                reply = await budget.call(
                    handle,
                    reserve,
                    self.selector,
                    lambda: llm.complete(
                        message, model=self.selector, max_tokens=self.selector_max_tokens
                    ),
                    lambda reply: reply.usage,
                )
                if self.checkpoint_selector:
                    digest = await handle.blob(reply.text, "text/plain")
                    await handle.event(
                        "buyer.selector_response", response_blob=digest, model=reply.model
                    )
                    await self.ledger.writer.flush()
                return reply

            try:
                async with buyer_selector.local_session(True) if not collect else nullcontext():
                    reply = await buyer_selector.evaluate(history, choices, invoke)
                buyer_selector.decisions(reply.text, choices)
                buyer_selector.answered_closings(reply.text, decision_ids)
            except StorageError:
                raise
            except ProviderUnavailable as exc:
                await handle.fail(str(exc))
                raise ProvidersUnavailable(str(exc), {exc.provider}) from exc
            except BudgetCapReached:
                await handle.defer()
                raise
            except ConfigError as exc:
                await handle.fail(str(exc))
                raise
            except Exception as exc:
                # A failed judgement leaves this subtree unknown. Independent siblings continue.
                if self.checkpoint_selector:
                    await handle.event("buyer.selector_error", error=short_error(str(exc)))
                await handle.fail(str(exc))
            else:
                await handle.finish(
                    [], answer=reply.text, extraction="selector", model_version=reply.model
                )
            record = self.read(spec)
        decision = (
            buyer_selector.assessments(record.text, choices)
            if record and record.text is not None
            else None
        )
        self.routing[node.spec.intent_id] = {
            "run_key": spec.run_key,
            "parent_reply": self.replies[last_reply].row.run_key,
            **(
                {"candidate_turn": self.tree.study.buyer_turns[node.spec.intent_id].index + 2}
                if node.spec.intent_id in self.skipped
                else {}
            ),
            "answer_blob": record.row.answer_blob if record else None,
            "status": "evaluated" if decision is not None else "unknown",
            "suitable": {k: decision[str(i)][0] for i, k in enumerate(children, 1)}
            if decision is not None
            else None,
            "reasons": {k: decision[str(i)][1] for i, k in enumerate(children, 1)}
            if decision is not None
            else None,
        }
        if decision is not None and decision_ids and record and record.text is not None:
            redundant = buyer_selector.answered_closings(record.text, decision_ids)
            decisions = {
                key: str(i) in redundant
                for i, key in enumerate(children, 1)
                if str(i) in decision_ids
            }
            self.routing[node.spec.intent_id]["answered_in_last_reply"] = decisions
            self.answered_closings.update(
                {key: last_reply for key, yes in decisions.items() if yes}
            )
        if decision is None:
            if record and record.settled(self.tree.study):
                self.terminal_selectors.add(node.spec.intent_id)
            return set()
        return self.admit(children, self.routing[node.spec.intent_id]["suitable"])

    def admit(self, children: list[str], suitable: dict[str, bool]) -> set[str]:
        allowed = {k for k in children if suitable[k]}
        for key in set(children) - allowed:
            if self.continue_on_skip and key in self.tree.children:
                self.skipped.add(key)
            else:
                self.pruned.add(key)
        return allowed

    def reuse_assessment(self, key: str, last: str, choices: list[str]) -> bool:
        """A sibling can already have been assessed against this exact transcript."""
        if key not in self.skipped or last not in self.routing:
            return False
        prior = self.routing[last]
        by_prompt = {
            self.jobs[k].prompt: k
            for k in prior.get("suitable") or {}
            if not self.tree.study.buyer_turns[k].final
        }
        if any(
            self.tree.study.buyer_turns[k].final or self.jobs[k].prompt not in by_prompt
            for k in choices
        ):
            return False
        aliases = {k: by_prompt[self.jobs[k].prompt] for k in choices}
        self.routing[key] = {
            **prior,
            "reused": True,
            "candidate_turn": self.tree.study.buyer_turns[key].index + 2,
            "suitable": {k: prior["suitable"][alias] for k, alias in aliases.items()},
            "reasons": {k: prior["reasons"][alias] for k, alias in aliases.items()},
        }
        self.admitted.update(self.admit(choices, self.routing[key]["suitable"]))
        return True

    async def advance(self, key: str, briefs: dict[str, str], collect: bool) -> None:
        study = self.tree.study
        visible = self.visible_prefix(key)
        if key not in self.skipped:
            visible.append(key)
        last = visible[-1]
        children = self.prepare_children(key, last)
        if self.mode == "scripted":
            self.admitted.update(children)
            return
        # Shared steps are fixed, including the closing after a declined topic.
        self.admitted.update(k for k in children if study.buyer_turns[k].shared_step)
        choices = [k for k in children if not study.buyer_turns[k].shared_step]
        if not choices or self.reuse_assessment(key, last, choices):
            return
        history = []
        for prior in visible:
            answer = self.replies[prior].text
            assert answer is not None
            history.extend(
                [
                    {"role": "user", "content": self.jobs[prior].prompt},
                    {"role": "assistant", "content": answer},
                ]
            )
        # The scheduled node keys the selector checkpoint even if that node was
        # skipped. Evidence always refers to the last real assistant reply.
        brief = briefs[study.buyer_turns[key].brief]
        self.admitted.update(
            await self.select(self.jobs[key], history, brief, collect, choices, last)
        )

    async def walk(
        self,
        config: Path,
        briefs: dict[str, str],
        *,
        collect: bool,
        echo: Callable[[str], None],
        price: float,
        scheduled: set[str] | None = None,
        repair_competitors: bool = False,
    ) -> None:
        study = self.tree.study

        self.admitted.update(self.tree.levels[0])
        ready = self.admitted
        for level in self.tree.levels:
            pending: list[str] = []
            nodes = [
                key for key in level if key in ready and (scheduled is None or key in scheduled)
            ]
            if collect and nodes:
                for key in nodes:
                    saved = self.read(self.jobs[key].spec)
                    if not saved or saved.retryable(study):
                        pending.append(key)
                if pending:
                    await self.collect_level(config, pending, price, echo)
            for key in level:
                if key in self.skipped and (scheduled is None or key in scheduled):
                    await self.advance(key, briefs, collect)
            for key in nodes:
                job = self.jobs[key]
                observed = self.read(job.spec)
                if not observed:
                    continue
                failed_extraction = observed.row.extraction == "failed"
                missing_pool = bool(
                    self.uses_mentioned_comparisons
                    and (observed.product_grade or {}).get("competitor_issue")
                    and study.vendor_role_template(job.spec.intent_id)
                )
                if observed.text is not None and (
                    (failed_extraction and self.uses_mentioned_comparisons) or missing_pool
                ):
                    from brao.calibration.branch_collection import recover_extraction

                    observed, _ = await recover_extraction(
                        self,
                        job,
                        observed,
                        collect=collect
                        and job.spec.intent_id not in pending
                        and (
                            (self.uses_mentioned_comparisons and failed_extraction)
                            or (missing_pool and repair_competitors)
                        ),
                    )
                self.replies[key] = observed
                if observed.text is None or key not in self.tree.children:
                    continue
                await self.advance(key, briefs, collect)

    async def collect_level(
        self, config: Path, nodes: list[str], price: float, echo: Callable[[str], None]
    ) -> None:
        kw: dict[str, Any] = {
            "providers": [self.name],
            "study_override": replace(
                self.tree.study,
                buyer_skipped=frozenset(self.skipped),
                buyer_endings={key: self.endings[key] for key in nodes if key in self.endings},
            ),
            "phase": self.phase,
            "start_repeat": self.jobs[nodes[0]].spec.repeat_idx,
            "repeats": self.jobs[nodes[0]].spec.repeat_idx + 1,
            "expected_answer_usd": price,
            "approve_usd": self.remaining(),
            "echo": echo,
        }
        if self.box == "bb":
            from brao.runners.blackbox.measure import run_blackbox

            await run_blackbox(config, intent_ids=nodes, **kw)
        else:
            from brao.runners.whitebox.measure import run_whitebox

            if self.page:
                from brao.runners.history import Messages, saved_turn

                histories: dict[str, Messages] = {}
                with self.ledger.engine.connect() as conn:
                    for node in nodes:
                        histories[node] = []
                        for prior in self.visible_prefix(node):
                            row = self.replies[prior].row
                            histories[node].extend(
                                saved_turn(conn, self.ledger.blobs, row.run_key, row.attempt)
                            )
                kw.update(dialogue_page=self.page, dialogue_histories=histories)
            await run_whitebox(config, case_ids=nodes, **kw)
