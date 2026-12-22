"""Verify saved buyer replies and cache grounded claims separately from seller references."""

from __future__ import annotations

import asyncio
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from decimal import Decimal
from functools import cached_property
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, select

from brao.answer import fact_records
from brao.answer import verification as v
from brao.answer.mentions import response_object
from brao.budget.guard import Caps, spent
from brao.calibration import claude_filtered
from brao.calibration import document_verification as dv
from brao.calibration.agreement import collection_lock
from brao.calibration.brief_study import load_briefs
from brao.calibration.page_reads import page_text
from brao.calibration.rank_metrics import grade_details
from brao.calibration.source_events import Events, native_events, paired_events, source_grade
from brao.category.scenario_policy import assigned_paths
from brao.config.briefs import BriefStudy, ModuleDetails
from brao.config.calibration import CalibrationConfig, RoleEndpoint, verifier_provider
from brao.config.hashing import canonical_json, sha256_hex
from brao.config.verification import (
    Check,
    CitationRule,
    FactCheck,
    FieldCheck,
    FieldsRule,
    GatedFinal,
    PageRule,
    ReadAt,
    RecordRule,
    SourcesRule,
    VerificationRule,
)
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError
from brao.llm.base import LLMError, LLMRefusal, ProviderUnavailable
from brao.llm.litellm import VerifierClient, supports_strict_schema
from brao.redact import redact
from brao.runners.study import Study
from brao.runners.whitebox.costs import CallBudget, llm_reserve
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger, RunSpec, short_error
from brao.vendors.match import VendorMatcher

Record = dict[str, Any]


@dataclass
class BoundCheck:
    rule: Check
    reads: list[ReadAt]


RuleBook = dict[str, dict[str, BoundCheck]]
GLOBAL = "@study"
UNKNOWN = "technical_unknown"
PROTOCOL = "grounded-claims-v1"


def _protocol(request: Record) -> str:
    return fact_records.PROTOCOL if request["module"] == "record" else PROTOCOL


def expand_rule(name: str, rule: VerificationRule) -> dict[str, Check]:
    checks: dict[str, Check]
    if isinstance(rule, FieldsRule):
        checks = {
            f"{name}/{field}": FieldCheck(
                type="factual",
                scope=rule.scope,
                field=field,
                expected=schema,
                source=rule.source,
                claim=rule.claim or name.replace("_", " "),
            )
            for field, schema in rule.fields.items()
        }
    else:
        checks = {name: rule}
    return checks


def rules_for(cfg: BriefStudy, modules: set[str]) -> RuleBook:
    book: RuleBook = {}

    def bind(owner: str, name: str, read: ReadAt) -> None:
        rule = cfg.verification_rules[name]
        checks = expand_rule(name, rule)
        for key, check in checks.items():
            # A separate series per stage prevents pooling page and answer grades.
            # Keep the unsuffixed answer ID for existing --verified selectors.
            bindings: dict[str, Check]
            if isinstance(check, CitationRule):
                bindings = {key: check}
            else:
                bindings = {
                    key
                    if stage == "answer" or (stage == "linked" and len(check.scope) == 1)
                    else f"{key}@{stage}": check.model_copy(update={"scope": [stage]})
                    for stage in check.scope
                }
            for label, item in bindings.items():
                binding = book.setdefault(owner, {}).setdefault(label, BoundCheck(item, []))
                binding.reads.append(read)

    for owner in sorted(modules):
        module = cfg.modules.get(owner)
        if isinstance(module, ModuleDetails):
            for name in module.verify:
                bind(owner, name, "module_answer")
    for name, schedule in cfg.verify.items():
        if isinstance(schedule, GatedFinal):
            if schedule.when_asked in modules:
                bind(schedule.when_asked, name, "final_answer")
        else:
            bind(GLOBAL, name, "each_answer" if schedule == "each_turn" else "final_answer")
    return book


def assigned_modules(design: Record, scenario: str) -> set[str]:
    catalog = design["module_groups"]
    keys: set[str] = set()
    for topics, closing, _ in assigned_paths(design, scenario):
        keys.update(key for topic in topics for key in catalog[topic])
        if closing != "stop":
            keys.add(closing)
            if fallback := design["closing_parts"].get(closing, {}).get("fallback_module"):
                keys.add(fallback)
    return keys


@dataclass
class Work:
    spec: RunSpec
    request: Record
    group: str
    locale: str


@dataclass
class Batch:
    context: Record
    refs: dict[str, str]
    keys: list[str] = field(default_factory=list)


def read_checks(raw: str, keys: Mapping[str, str]) -> Record:
    parsed = response_object(raw, parse_float=v.exact_number)
    if parsed is None:
        raise ValueError("verifier response is not a valid JSON object")
    checks = parsed.get("checks")
    if set(parsed) != {"checks"} or not isinstance(checks, dict) or set(checks) - keys.keys():
        raise ValueError("invalid extraction response keys")
    return checks


class VerificationPlan:
    def __init__(
        self,
        data: Record,
        study: Study,
        book: RuleBook,
        blobs: BlobStore,
        *,
        engine: Engine | None = None,
        buyer_config: CalibrationConfig | None = None,
        buyer_study: Study | None = None,
    ):
        from brao.calibration.scenario_funnel import UNKNOWN as unfinished

        self.study = study
        self.blobs = blobs
        # Paired page tests use their own ledger and prices. The buyer study owns
        # the fact rules and the model credentials used to read those claims.
        self.buyer_config = buyer_config or study.cal
        self.buyer_provider = data["design"]["provider"]
        self.web = data.get("web", {})
        self.paired = data.get("paired_report")
        self.buyer_blobs = (
            BlobStore.local(storage_paths(buyer_study.calibration).blobs) if buyer_study else None
        )
        self.buyer_archives: dict[tuple[str, str, str], str] = {}
        self.archives: dict[tuple[str, str, str], str] = {}
        if self.buyer_provider == "anthropic" and any(
            "filtered" in getattr(b.rule, "scope", ())
            for group in book.values()
            for b in group.values()
        ):
            archive_data = data
            if self.paired and self.paired["graybox"].get("derived_from"):
                from brao.calibration.graybox_protocol import original_stage

                archive_data = {**data, "stage": original_stage(self.paired["graybox"])}
            if engine is not None:
                self.archives = claude_filtered.archives(engine, archive_data)
            if buyer_study and (db := storage_paths(buyer_study.calibration).db).is_file():
                # The initial native dialogues can be in a separate buyer ledger.
                # Resolve by run key AND answer digest, never by URL or pair number.
                buyer_engine = open_engine(db, read_only=True)
                try:
                    self.buyer_archives = claude_filtered.archives(
                        buyer_engine, {**data, "study": buyer_study.cal.experiment.name}
                    )
                finally:
                    buyer_engine.dispose()
        self.events: dict[tuple[str, str], Events] = {}
        self.link_cache: dict[str, list[str]] = {}
        self.source_grades: dict[tuple[str, str, str], Record] = {}
        self.citation_grades: dict[tuple[str, str], Record] = {}
        target = next(x for x in study.pack.vendors.vendors if x.id == data["design"]["company"])
        self.names = list(dict.fromkeys([target.name, *target.aliases]))
        # A vendor's own domain can identify the vendor, never a particular
        # model or plan. Entity field names in the registry are user-defined.
        fields = set(target.attributes)
        self.publisher = (
            target.id
            if not fields
            or (len(fields) == 1 and fields <= {"company", "vendor", "brand", "manufacturer"})
            else None
        )
        self.matcher = VendorMatcher(study.pack.vendors)
        self.document_jobs: dict[tuple[str, str], list[Record]] = {}
        self.jobs: dict[str, Work] = {}
        self.batches: dict[str, Batch] = {}
        self.slots: list[Record] = []
        self.rules: dict[str, Check] = {}
        self.definitions: Record = {}
        self.results: dict[str, Record] = {}
        self.replayed: dict[str, str] = {}
        self.errors: dict[str, str] = {}
        design = data["design"]
        by_scenario = {s: assigned_modules(design, s) for s in design["scenario_ids"]}
        for owner, checks in book.items():
            for name, binding in checks.items():
                rule = binding.rule
                key = f"{owner}/{name}"
                self.rules[key] = rule
                kind = (
                    rule.type
                    if isinstance(rule, PageRule)
                    else rule.expected.type
                    if isinstance(rule, FieldCheck)
                    else rule.module
                )
                scope = "global" if owner == GLOBAL else "module"
                self.definitions[key] = {
                    **v.reference(rule),
                    "name": name.split("/")[0].split("@")[0],
                    "owner": owner,
                    "read": binding.reads,
                    "series": f"{scope}/{kind}/{name}",
                }
        for row in data["rows"]:
            turns = row["turns"]
            failed = row.get("failed_turn")
            incomplete = row["end_reason"] in unfinished
            ruled_out = {
                module
                for route in row["routing"]
                for topic in route.get("excluded", [])
                for module in design["module_groups"].get(topic, [])
            }
            actual = {m: i for i, a in enumerate(turns) for m in a["modules"]}
            requested = by_scenario[row["scenario"]]
            for owner in (GLOBAL, *sorted(requested)):
                for name, binding in book.get(owner, {}).items():
                    key = f"{owner}/{name}"
                    if "each_answer" in binding.reads:
                        for index in range(len(turns)):
                            self.add(row, data["texts"], key, "each_answer", index)
                        if failed:
                            self.add(row, data["texts"], key, "each_answer", None, UNKNOWN)
                        continue
                    exposed = actual.get(owner)
                    for read in binding.reads:
                        if owner != GLOBAL and exposed is None:
                            unknown = (incomplete and owner not in ruled_out) or (
                                failed and owner in failed.get("modules", [])
                            )
                            self.add(
                                row,
                                data["texts"],
                                key,
                                read,
                                None,
                                UNKNOWN if unknown else "not_exposed",
                            )
                        elif read == "module_answer":
                            self.add(row, data["texts"], key, read, exposed)
                        elif row["outcome_turn"] and not incomplete:
                            self.add(row, data["texts"], key, read, row["outcome_turn"] - 1)
                        else:
                            self.add(row, data["texts"], key, read, None, UNKNOWN)

    @cached_property
    def provider(self) -> RoleEndpoint:
        return verifier_provider(self.buyer_config, self.buyer_provider)

    def add(
        self,
        row: Record,
        texts: Record,
        key: str,
        read: str,
        index: int | None,
        missing: str | None = None,
    ) -> None:
        slot = {"dialogue_id": row["id"], "scenario": row["scenario"], "rule": key, "read": read}
        rule = self.rules[key]
        slot["scope"] = "linked" if isinstance(rule, CitationRule) else rule.scope[0]
        self.slots.append(slot)
        if index is None:
            slot.update(
                status=missing,
                reason="unresolved_dialogue" if missing == UNKNOWN else "module_not_presented",
            )
            if (failed := row.get("failed_turn")) and missing == UNKNOWN:
                slot["failed_run_key"] = failed["run_key"]
                if read == "each_answer" or (
                    read == "module_answer" and key.split("/", 1)[0] in failed["modules"]
                ):
                    slot.update(turn=len(row["turns"]) + 1, run_key=failed["run_key"])
            return
        turns = row["turns"][: index + 1]
        a = turns[-1]
        slot.update(turn=a.get("position", index + 1), run_key=a["run_key"])
        text = texts.get(a["answer_blob"])
        owner, name = key.split("/", 1)
        if isinstance(rule, SourcesRule):
            run_key = a.get("run_key")
            if not run_key:
                slot.update(status=UNKNOWN, reason="missing_answer_receipt")
                return
            side = a.get("side", "native")
            event_key = (run_key, side)
            if event_key not in self.events:
                self.events[event_key] = (
                    paired_events(
                        self.paired,
                        a["paired_turn"],
                        side,
                        replayed=self.buyer_provider == "openai",
                        link_cache=self.link_cache,
                    )
                    if self.paired
                    else native_events(self.web.get(run_key, {}), text)
                )
            grade_key = (run_key, side, name)
            if grade_key not in self.source_grades:
                self.source_grades[grade_key] = source_grade(
                    self.events[event_key],
                    rule.scope[0],
                    rule.any_of,
                    documents=bool(
                        self.paired
                        and self.paired["graybox"]["design"].get("documents", {}).get("version")
                        == 2
                    ),
                )
            slot.update(self.source_grades[grade_key])
            return
        if isinstance(rule, CitationRule):
            if not a.get("run_key"):
                slot.update(status=UNKNOWN, reason="missing_answer_receipt")
                return
            identity = (a["run_key"], name)
            if identity not in self.citation_grades:
                self.citation_grades[identity] = v.grade_citations(
                    rule, text, self.web.get(a["run_key"], {})
                )
            slot.update(self.citation_grades[identity])
            return
        if slot["scope"] != "answer":
            self.document_check(slot, rule, a, texts)
            return
        if not isinstance(text, str) or not text.strip():
            slot.update(status=UNKNOWN, reason="missing_answer_text")
            return
        questions = [t["prompt"] for t in turns]
        previous = [texts.get(t["answer_blob"]) for t in turns[:-1]]
        context = {
            "seller": self.names,
            "buyer_messages": questions,
            "previous_replies": previous,
            "target_answer": text,
        }
        request = self.claim_request(rule, name)
        if owner != GLOBAL:
            request["question_that_introduced_the_claim"] = next(
                t["prompt"] for t in turns if owner in t["modules"]
            )
        elif any(
            "module_answer" in self.definitions.get(f"{module}/{name}", {}).get("read", [])
            for module in a["modules"]
        ):
            # Both bindings inspect the same question and answer; share the grounded extraction.
            request["question_that_introduced_the_claim"] = a["prompt"]
        slot["extraction_key"] = self.schedule(rule, context, request)

    @staticmethod
    def claim_request(rule: FactCheck, name: str) -> Record:
        request: Record = {"module": rule.module, "claim": rule.claim or name.replace("_", " ")}
        if isinstance(rule, RecordRule):
            # One extraction for every reference with the same question and schema.
            # Only the local grader knows which context and values are expected.
            request.update(
                schema={
                    key: field.model_dump(exclude_none=True)
                    for key, field in rule.attributes.items()
                },
                by=rule.by,
            )
        if isinstance(rule, FieldCheck):
            request.update(field=rule.field, type=rule.expected.type)
            if rule.expected.description:
                request["description"] = rule.expected.description
        return request

    def document_check(self, slot: Record, rule: FactCheck, answer: Record, texts: Record) -> None:
        stage = slot["scope"]
        url = rule.source.url
        native = answer.get("side", "native") in ("native", "blackbox")
        if stage == "filtered":
            if self.buyer_provider != "anthropic":
                slot.update(status=UNKNOWN, reason="scope_unavailable")
                return
        elif native != (stage == "native"):
            slot.update(status=UNKNOWN, reason="scope_unavailable")
            return
        slot["pages"] = []
        pages = dv.documents(
            answer,
            self.web.get(answer.get("run_key"), {}),
            stage,
            url,
            replayed=self.buyer_provider == "openai",
        )
        for page in pages:
            receipt: Record = {"url": page["url"], "read_id": page["read_id"]}
            slot["pages"].append(receipt)
            if stage == "delivered":
                receipt["delivered_to"] = page.get("delivered_to")
            if page.get("reason") and not (
                (stage == "delivered" and page["reason"] == "replayed_native")
                or (stage == "raw" and page["reason"] == "extraction_failed")
            ):
                receipt.update(status=UNKNOWN, reason=page["reason"])
                continue
            if stage == "raw" and not dv.supported_raw(page):
                receipt.update(status=UNKNOWN, reason="incomplete_or_unsupported_raw")
                continue
            if stage == "filtered":
                # The original arm is called graybox in an Agreement report.
                arm = "native" if native else "a" if answer["side"] == "graybox" else answer["side"]
                key_pair = (arm, answer.get("run_key", ""), answer.get("answer_blob", ""))
                archive = self.archives.get(key_pair)
                store = self.blobs
                if native and not archive and self.buyer_blobs:
                    store, archive = self.buyer_blobs, self.buyer_archives.get(key_pair)
                output = claude_filtered.filtered_output(
                    store, page, native=native, archive=archive
                )
                if output.program_id:
                    receipt["program_id"] = output.program_id
                if output.reason:
                    receipt.update(status=UNKNOWN, reason=output.reason)
                    continue
                text = output.text
                receipt["stdout_chars"] = len(text or "")
            else:
                text = page_text(page, stage, texts, self.blobs)
                if native and text is None and self.buyer_blobs:
                    text = page_text(page, stage, texts, self.buyer_blobs)
            if text is None or not text.strip():
                receipt.update(status=UNKNOWN, reason=f"missing_{stage}_text")
                continue
            name = self.definitions[slot["rule"]]["name"]
            request = self.claim_request(rule, name)
            publisher = self.document_publisher(page["url"], page.get("final_url"))
            if stage == "filtered" and len(output.inputs) > 1:
                # The program can blend several publishers or add conclusions.
                # Never credit the entire stdout to the rule's reference URL.
                publisher = None
                inputs = []
                for i, doc in enumerate(output.inputs):
                    item: Record = {"url": doc.url, "selected": i == output.selected}
                    if doc.text and doc.text.strip():
                        item.update(
                            self.document_parts(
                                doc.text,
                                rule,
                                request,
                                self.document_publisher(doc.url, doc.final_url),
                            )
                        )
                    inputs.append(item)
                receipt["_program_inputs"] = inputs
            receipt.update(self.document_parts(text, rule, request, publisher))
        if not pages:
            slot.update(status=UNKNOWN, reason="no_matching_page_read")

    def document_publisher(self, url: str, final_url: str | None) -> str | None:
        # A manufacturer's domain cannot ground an assertion about a
        # particular model. Also check the final destination of redirects.
        if (
            self.publisher
            and self.matcher.match_url(url) == self.publisher
            and self.matcher.match_url(final_url or url) == self.publisher
        ):
            return self.names[0]
        return None

    def document_parts(
        self, text: str, rule: FactCheck, request: Record, publisher: str | None
    ) -> Record:
        # Preserve existing extraction keys across stages and collections.
        # Attribution is a local comparison, never part of a paid prompt.
        digest = sha256_hex(text)
        key = (digest, canonical_json([publisher, request]))
        if key not in self.document_jobs:
            parts = []
            for start, chunk in dv.chunks(redact(text)):
                context = {
                    "seller": self.names,
                    "document": True,
                    "publisher": publisher,
                    "target_answer": chunk,
                }
                parts.append(
                    {"offset": start, "extraction_key": self.schedule(rule, context, request)}
                )
            self.document_jobs[key] = parts
        return {"text_sha256": digest, "chunks": self.document_jobs[key]}

    def schedule(self, rule: FactCheck, context: Record, request: Record) -> str:
        group = sha256_hex(canonical_json(context))
        if group not in self.batches:
            refs = v.locations(context["target_answer"], context.get("buyer_messages", []))
            if context.get("publisher"):
                refs["publisher"] = context["publisher"]
            self.batches[group] = Batch(context, refs)
        # A change in the record wire format invalidates claim and recovery
        # keys for records only, including claims extracted from documents.
        protocol: Any = _protocol(request)
        if context.get("document"):
            protocol = [dv.PROTOCOL, v.document_instructions(rule.module)]
            if isinstance(rule, RecordRule):
                protocol.append(fact_records.PROTOCOL)
        signature = sha256_hex(
            canonical_json(
                [
                    protocol,
                    v.instructions(rule.module),
                    v.MAX_TOKENS,
                    self.provider.model,
                    request,
                    group,
                ]
            )
        )
        spec = RunSpec(
            self.study.cal.experiment.name,
            "verify",
            self.study.cat.category.id,
            self.provider.name,
            "verify-claim",
            signature,
            "claim",
            0,
            0,
        )
        cache = spec.run_key
        if cache not in self.jobs:
            # Extraction prompts are locale independent. Revalidate each saved
            # quote locally and freeze the normalizer in the reference revision.
            self.jobs[cache] = Work(spec, request, group, rule.locale)
            self.batches[group].keys.append(cache)
        return cache

    def ground(self, key: str, data: Any) -> Record:
        work = self.jobs[key]
        batch = self.batches[work.group]
        return v.grounded(
            data,
            batch.refs,
            self.names,
            module=work.request["module"],
            request=work.request,
            document=bool(batch.context.get("document")),
            locale=work.locale,
        )

    def _cached(self, key: str, data: Record) -> Record:
        # Older receipts could accept "30" clipped from "30 million". Bind the
        # saved observation to the original passage again before trusting it.
        request = self.jobs[key].request
        fields = request.get("schema", {}).values() if request["module"] == "record" else [request]
        if request["module"] in ("field", "record") and not any(
            field.get("type") in ("integer", "number") for field in fields
        ):
            return data
        for claim in data["claims"]:
            # Decimal operands in our receipts are serialized in machine
            # notation. Their verbatim quotes still use the study locale.
            for operand in (*claim.get("numbers", []), claim.get("per")):
                if operand:
                    operand["value"] = Decimal(operand["value"])
            # These headers are derived locally, never part of a provider response.
            for part in (
                *claim.get("numbers", []),
                *claim.get("fields", {}).values(),
                claim.get("evidence"),
            ):
                if part:
                    part.pop("headers", None)
        return self.ground(key, data)

    def load(self, engine: Engine, blobs: BlobStore) -> None:
        keys = list(self.jobs)
        rejected_numbers = set()
        with engine.connect() as conn:
            for i in range(0, len(keys), 500):
                query = select(
                    t.runs.c.run_key, t.runs.c.status, t.runs.c.answer_blob, t.runs.c.error
                ).where(t.runs.c.run_key.in_(keys[i : i + 500]))
                for key, status, blob, error in conn.execute(query):
                    if status == "done" and (raw := blobs.available_text(blob)):
                        try:
                            self.results[key] = self._cached(key, json.loads(raw))
                        except ValueError as exc:
                            self.errors[key] = short_error(str(exc))
                    elif error:
                        self.errors[key] = str(error)
                        if status == "failed" and str(error).endswith(
                            (v.NUMBER_ERROR, v.BASIS_ERROR)
                        ):
                            rejected_numbers.add(key)
            # A completed provider call may have been interrupted before its claim rows committed.
            # Also retry local validation of a previously rejected numeric quote
            # using only the latest matching receipt, before proposing another call.
            if self.jobs.keys() - self.results.keys():
                receipts = (
                    select(t.events.c.attributes, t.runs.c.status)
                    .join(t.runs, t.runs.c.run_key == t.events.c.run_key)
                    .where(
                        t.runs.c.experiment == self.study.cal.experiment.name,
                        t.runs.c.status.in_(
                            ["running", "done"] if rejected_numbers else ["running"]
                        ),
                        t.runs.c.harness == "verify-batch",
                        t.events.c.attempt == t.runs.c.attempt,
                        t.events.c.name == "verify.extraction",
                    )
                    .order_by(t.events.c.start.desc())
                )
                seen: set[str] = set()
                for event, status in conn.execute(receipts):
                    remaining = {
                        label: key
                        for label, key in event["keys"].items()
                        if key in self.jobs
                        and key not in self.results
                        and key not in seen
                        and (status == "running" or key in rejected_numbers)
                    }
                    if not remaining:
                        continue
                    seen.update(remaining.values())
                    try:
                        raw = blobs.available_text(event["response_blob"]) or ""
                        checks = read_checks(raw, event["keys"])
                    except ValueError:
                        continue
                    for label, key in remaining.items():
                        try:
                            self.results[key] = self.ground(key, checks.get(label))
                        except ValueError as exc:
                            self.errors[key] = short_error(str(exc))
                        else:
                            self.errors.pop(key, None)
                            self.replayed[key] = event["model"]

    def reuse_buyer_claims(self, buyer: Study) -> int:
        """Only reuse identical claim requests, never copy a grade or a dialogue."""
        paths = storage_paths(buyer.calibration)
        if not paths.db.is_file():
            return 0
        # The request hash includes the model, instructions, schema and exact context.
        # Only the ledger namespace differs for the original native pilot.
        lookup = {
            replace(
                job.spec,
                experiment=buyer.cal.experiment.name,
                category=buyer.cat.category.id,
            ).run_key: key
            for key, job in self.jobs.items()
            if key not in self.results and key not in self.errors
        }
        if not lookup:
            return 0
        engine = open_engine(paths.db, read_only=True)
        blobs = BlobStore.local(paths.blobs)
        keys = list(lookup)
        reused = 0
        try:
            with engine.connect() as conn:
                runs = t.runs.c
                for i in range(0, len(keys), 500):
                    query = select(runs.run_key, runs.answer_blob, runs.model_version).where(
                        runs.status == "done", runs.run_key.in_(keys[i : i + 500])
                    )
                    for old_key, digest, model in conn.execute(query):
                        key = lookup[old_key]
                        if raw := blobs.available_text(digest):
                            try:
                                self.results[key] = self._cached(key, json.loads(raw))
                            except (KeyError, TypeError, ValueError):
                                continue
                            self.replayed[key] = model or self.provider.model
                            reused += 1
        finally:
            engine.dispose()
        return reused

    def report(self) -> Record:
        rows = []
        for slot in self.slots:
            item = dict(slot)
            if item.get("pages"):
                rule = self.rules[item["rule"]]
                assert not isinstance(rule, PageRule)
                item.update(dv.grade_documents(rule, item["pages"], self.results, self.errors))
            if key := item.get("extraction_key"):
                if key in self.results:
                    rule = self.rules[item["rule"]]
                    assert not isinstance(rule, PageRule)
                    item.update(v.grade(rule, self.results[key]))
                else:
                    item.update(status=UNKNOWN, reason=self.errors.get(key, "awaiting_extraction"))
            rows.append(item)
        return {
            "rules": self.definitions,
            "rows": rows,
            "requested_claims": len(self.jobs),
            "cached_claims": len(self.results),
            "verifier": self.provider.model if self.jobs else None,
            "local_citation_checks": len(self.citation_grades),
            "local_source_checks": len(self.source_grades),
            "protocol": PROTOCOL,
            "document_protocol": dv.PROTOCOL,
            **(
                {"filtered_protocol": claude_filtered.PROTOCOL}
                if any(s["scope"] == "filtered" for s in self.slots)
                else {}
            ),
        }


def attach_saved(
    data: Record,
    study: Study,
    engine: Engine,
    blobs: BlobStore,
    book: RuleBook,
    *,
    buyer_config: CalibrationConfig | None = None,
    buyer_study: Study | None = None,
) -> None:
    if book:
        plan = VerificationPlan(
            data,
            study,
            book,
            blobs,
            engine=engine,
            buyer_config=buyer_config,
            buyer_study=buyer_study,
        )
        plan.load(engine, blobs)
        if buyer_study:
            plan.reuse_buyer_claims(buyer_study)
        data["verification"] = plan.report()


@dataclass
class Request:
    batch: Batch
    keys: dict[str, str]
    prompt: str
    schema: Record
    reserve: float


def requests(
    plan: VerificationPlan, strict: bool, attempted: set[str] | None = None
) -> list[Request]:
    todo = []
    for group in plan.batches.values():
        missing = set(group.keys) - plan.results.keys()
        if attempted:
            missing.difference_update(attempted)
        # Isolate a failed check on retry. Limit the number of receipts sharing an output allowance.
        isolate = {
            k
            for k in missing
            if k in plan.errors and not plan.errors[k].startswith("Provider error:")
        }
        by_protocol: dict[str, list[str]] = defaultdict(list)
        for key in sorted(missing - isolate):
            by_protocol[v.instructions(plan.jobs[key].request["module"])].append(key)
        batches = [keys[i : i + 4] for keys in by_protocol.values() for i in range(0, len(keys), 4)]
        batches.extend([k] for k in sorted(isolate))
        for batch in batches:
            keys = {f"c{i}": k for i, k in enumerate(batch, 1)}
            context = group.context
            module = plan.jobs[batch[0]].request["module"]
            if batch[0] in isolate:
                context = {
                    **context,
                    "retry": {
                        "validation_error": plan.errors[batch[0]],
                        "instruction": fact_records.RETRY
                        if module == "record"
                        else (
                            "Re-extract the claim from the original evidence. For attribution, "
                            "quote the seller's name from the applicable heading, cell or passage. "
                            "A table amount and seller must be in the same row, or the seller "
                            "must head the amount's column in row 1. If separate rows of a "
                            "summary list the seller and price, look for the same assertion "
                            "in a comparison table or prose. A row label can supply the period. "
                            "For a price, prefer a stated total. If summing charges, quote each "
                            "amount with the wording that distinguishes that charge."
                        ),
                    },
                }
            checks = {label: plan.jobs[key].request for label, key in keys.items()}
            prompt = v.prompt(context, checks, group.refs)
            schema = {}
            if strict:
                schema = (
                    fact_records.response_schema(checks)
                    if module == "record"
                    else v.response_schema(module, keys)
                )
            billed_input = prompt + canonical_json(schema) if strict else prompt
            reserve = llm_reserve(
                plan.study.pricing, plan.provider.model, billed_input, v.MAX_TOKENS
            )
            todo.append(Request(group, keys, prompt, schema, reserve))
    return todo


async def extract_batch(
    plan: VerificationPlan,
    req: Request,
    ledger: Ledger,
    budget: CallBudget,
    llm: VerifierClient,
    *,
    phase: str = "verify",
) -> None:
    model = plan.provider.model
    protocol = _protocol(plan.jobs[next(iter(req.keys.values()))].request)
    mode = "json_schema" if req.schema else "prompt_json"
    spec = RunSpec(
        plan.study.cal.experiment.name,
        phase,
        plan.study.cat.category.id,
        plan.provider.name,
        "verify-batch",
        sha256_hex(canonical_json([req.prompt, model, protocol, mode, req.schema])),
        "batch",
        0,
        0,
    )
    budget.ensure(plan.provider.name, req.reserve)
    await ledger.plan([spec])
    handle = await ledger.start(spec)
    try:
        result = await budget.call(
            handle,
            req.reserve,
            model,
            lambda: llm.extract(req.prompt, req.schema, v.MAX_TOKENS),
            lambda r: r.usage,
        )
        raw = result.text
        await handle.event(
            "verify.extraction",
            keys=req.keys,
            response_mode=mode,
            response_schema_blob=(
                await handle.blob(canonical_json(req.schema), "application/json")
                if req.schema
                else None
            ),
            response_blob=await handle.blob(raw, "text/plain"),
            model=result.model,
            prompt_blob=await handle.blob(req.prompt, "text/plain"),
        )
        checks = read_checks(raw, req.keys)
        for label, key in req.keys.items():
            work = plan.jobs[key]
            await ledger.plan([work.spec])
            item = await ledger.start(work.spec)
            try:
                observation = plan.ground(key, checks.get(label))
            except ValueError as exc:
                error = short_error(str(exc))
                plan.errors[key] = error
                await item.fail(error)
            else:
                await item.finish(
                    [],
                    extraction=protocol,
                    answer=json.dumps(observation),
                    model_version=result.model,
                )
                plan.results[key] = observation
        await handle.finish([], extraction=protocol, answer=raw, model_version=result.model)
    except Exception as exc:
        provider_error = isinstance(exc, LLMError) and not isinstance(exc, LLMRefusal)
        error = short_error(("Provider error: " if provider_error else "") + str(exc))
        await handle.fail(error)
        for key in req.keys.values():
            if key not in plan.results:
                plan.errors[key] = error
                work = plan.jobs[key]
                if await ledger.plan([work.spec]):
                    item = await ledger.start(work.spec)
                    await item.fail(error)
        if isinstance(exc, (ProviderUnavailable, BudgetCapReached)) or not isinstance(
            exc, (ValueError, LLMError)
        ):
            raise


def control_view(
    cfg: BriefStudy, study: Study, master: Record, group: Record, blobs: BlobStore
) -> Record:
    """Read one-message controls using the scenario funnel's start and reply format."""
    from brao.calibration.scenario_funnel import SCHEMA
    from brao.config.base import DEFAULT_CONFIDENCE

    protocol = master["design"]["control"]
    scenario = protocol["scenario"]
    modules = protocol["messages"][0]
    topic = "+".join(modules)
    question = next(iter(master["design"]["briefs"].values()))
    provider = group["provider"]
    rows, texts = [], {}
    for answer in group["answers"]:
        if answer["status"] in ("not_started", "pending"):
            continue
        blob = answer["answer_blob"]
        turn = {key: answer[key] for key in ("run_key", "mentioned", "rank", "answer_blob")}
        turn.update(grade_details(answer))
        turn.update(
            node=topic,
            topic=topic,
            modules=modules,
            prompt=question,
            first_mention=answer["mentioned"],
            company_named_by_buyer=group["company_named_by_buyer"],
            recommended=answer.get("recommended", bool(answer["rank"]))
            if answer["status"] == "valid"
            else None,
        )
        if blob:
            texts[blob] = blobs.available_text(blob)
        row = {
            "id": answer["repeat"],
            "scenario": scenario,
            "actual_path": [topic] if blob else [],
            "turns": [turn] if blob else [],
            "outcome_turn": 1 if blob else None,
            "routing": [],
            "ending": None,
            "end_reason": "scenario_stop" if blob else "provider_failure",
        }
        if not blob:
            row["failed_turn"] = turn
        rows.append(row)
    design = {
        "provider": provider,
        "company": cfg.company,
        "harness": "bb",
        "confidence": DEFAULT_CONFIDENCE,
        "brief": scenario,
        "buyer_brief": question,
        "control_scenario": scenario,
        "scenario_ids": [scenario],
        "priorities": {scenario: [topic]},
        "scenario_endings": {scenario: "stop"},
        "questions": {topic: question},
        "module_groups": {topic: modules},
        "module_selections": {
            key: module["selection"]
            for key, module in protocol["modules"].items()
            if "selection" in module
        },
        "labels": {topic: "Full control message"},
        "closing_parts": {},
        "survey": None,
    }
    return {
        "schema": SCHEMA,
        "stage": "control-route-" + provider,
        "hits_at": cfg.report.hits_at,
        "study": cfg.name,
        "design": design,
        "model": next(p.model for p in study.cal.providers if p.name == provider),
        "company": next(v.name for v in study.pack.vendors.vendors if v.id == cfg.company),
        "admitted": len(rows),
        "complete": group["answered"],
        "status": "control",
        "spent_usd": group["measured_usd"],
        "rows": rows,
        "texts": texts,
        "web": master["web_evidence"],
    }


def publish_control_verification(cfg: BriefStudy, study: Study, master: Record) -> None:
    from brao.calibration.scenario_funnel import write_scenario_report

    book = rules_for(cfg, set(master["design"]["control"]["messages"][0]))
    if not book:
        return
    paths = storage_paths(study.calibration)
    engine = open_engine(paths.db, read_only=True)
    try:
        blobs = BlobStore.local(paths.blobs)
        directory = study.calibration.resolve(study.cal.report.out)
        for group in master["groups"]:
            data = control_view(cfg, study, master, group, blobs)
            attach_saved(data, study, engine, blobs, book)
            write_scenario_report(directory / data["stage"], data)
            group["verification_report"] = data["stage"] + "/report.json"
            group["verification_funnel"] = data["stage"] + "/funnel.html"
    finally:
        engine.dispose()


def _saved_report(
    directory: Path, source: Path | None, provider: str | None, *, allow_derived: bool = False
) -> Path | None:
    from brao.calibration.report_folder import report_source

    if source is not None:
        selected = report_source(source).resolve()
        root = directory.resolve()
        if selected.is_file() and (
            selected == root / "control_report.json"
            or (
                selected.name == "report.json" and (selected.parent.parent == root or allow_derived)
            )
        ):
            return selected
        raise ConfigError("--report must identify a saved report in this study's report directory")
    files = sorted(directory.glob("routes-*/report.json"))
    if provider:
        files = [p for p in files if json.loads(p.read_text())["design"]["provider"] == provider]
    if len(files) > 1:
        raise ConfigError("select --report from: " + ", ".join(str(p) for p in files))
    if files:
        return files[0]
    control = directory / "control_report.json"
    return control if control.exists() else None


async def run_verification(
    path: Path,
    source: Path | None,
    provider: str | None,
    dry_run: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
    *,
    buyer_check: Path | None = None,
) -> None:
    cfg, study = load_briefs(buyer_check or path, routing_templates=True)
    buyer = study
    buyer_config = study.cal
    if buyer_check is not None:
        from brao.calibration.company_check import load_check

        page = load_check(path)
        if source is None or cfg.company != page.config.target.vendor:
            raise ConfigError("provide a graybox --report and a buyer study for the same seller")
        study = page.study
    with nullcontext() if dry_run else collection_lock(study):
        await verify_report(
            cfg,
            study,
            source,
            provider,
            dry_run,
            approve_usd,
            echo,
            graybox=buyer_check is not None,
            buyer_config=buyer_config,
            buyer_study=buyer if buyer_check is not None else None,
        )


def price_checks(
    plan: VerificationPlan, excluded: set[str] | None = None
) -> tuple[list[Request], bool, float]:
    """Apply the same deduplication, schema and pricing to page audits and saved replies."""
    from datetime import date

    study = plan.study
    config = plan.provider if plan.jobs else None
    excluded = excluded or set()
    pending = plan.jobs.keys() - plan.results.keys() - excluded
    strict = bool(pending and config and supports_strict_schema(config.model))
    jobs = requests(plan, strict, excluded)
    if (
        jobs
        and config
        and (issues := study.pricing.problems([("llm", config.model)], today=date.today()))
    ):
        raise ConfigError("cannot price verification: " + ", ".join(issues))
    estimate = sum(j.reserve for j in jobs)
    return jobs, strict, estimate


def verification_budget(
    plan: VerificationPlan, engine: Engine, estimate: float, approve_usd: float | None
) -> CallBudget:
    import os

    study, config = plan.study, plan.provider
    limits = study.cal.budget
    cap = limits.confirm_above_usd if approve_usd is None else approve_usd
    caps = Caps(limits.usd_total, limits.usd_per_provider, cap)
    initial = spent(engine, study.cal.experiment.name)
    if initial.unpriced:
        raise ConfigError("study contains unpriced charges")
    budget = CallBudget(caps, initial)
    if estimate > cap + 1e-12:
        raise CheckpointRequired(
            f"verification estimate ${estimate:.4f} exceeds approval ${cap:.2f}; use --approve-usd"
        )
    budget.ensure(config.name, estimate)
    if not os.environ.get(config.api_key_env):
        raise ConfigError(f"set {config.api_key_env} for the configured verifier")
    return budget


async def run_checks(
    plan: VerificationPlan,
    engine: Engine,
    jobs: list[Request],
    strict: bool,
    budget: CallBudget | None,
    *,
    attempted: set[str] | None = None,
    register: bool = False,
    workers: int = 1,
) -> None:
    async with Ledger(engine, plan.blobs, plan.study.pricing) as ledger:
        if register:
            from brao.runners.blackbox.measure import _register

            await _register(ledger, plan.study)
        for rule in plan.rules.values():
            snapshot = v.reference(rule)
            snapshot.pop("revision")
            await ledger.put_blob(canonical_json(snapshot), "application/json")
        for key, model in plan.replayed.items():
            spec = plan.jobs[key].spec
            await ledger.plan([spec])
            recovered = await ledger.start(spec)
            await recovered.finish(
                [],
                extraction=_protocol(plan.jobs[key].request),
                answer=json.dumps(plan.results[key]),
                model_version=model,
            )
        if jobs:
            assert budget is not None
            client = VerifierClient(plan.provider, strict)
            for start in range(0, len(jobs), workers):
                group = jobs[start : start + workers]
                # Check the combined reservations before any concurrent call starts.
                budget.ensure(plan.provider.name, sum(job.reserve for job in group))
                outcomes = await asyncio.gather(
                    *(extract_batch(plan, job, ledger, budget, client) for job in group),
                    return_exceptions=True,
                )
                for job, outcome in zip(group, outcomes, strict=True):
                    if outcome is None and attempted is not None:
                        attempted.update(job.keys.values())
                for outcome in outcomes:
                    if isinstance(outcome, BaseException):
                        raise outcome


async def verify_report(
    cfg: BriefStudy,
    study: Study,
    source: Path | None,
    provider: str | None,
    dry_run: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
    *,
    attempted: set[str] | None = None,
    graybox: bool = False,
    only_primary: bool = False,
    buyer_config: CalibrationConfig | None = None,
    buyer_study: Study | None = None,
) -> None:
    """Price or verify one checkpoint while the caller owns the collection lock."""
    from brao.calibration.report_folder import write_text
    from brao.calibration.scenario_funnel import SCHEMA, write_scenario_report

    if approve_usd is not None and (not math.isfinite(approve_usd) or approve_usd < 0):
        raise ConfigError("--approve-usd must be finite and nonnegative")
    if provider and provider not in cfg.providers:
        raise ConfigError("--provider must name a buyer provider in this study")
    directory = study.calibration.resolve(study.cal.report.out)
    paths = storage_paths(study.calibration)
    selected = _saved_report(directory, source, provider, allow_derived=buyer_study is not None)
    if selected is None or not paths.db.is_file():
        if dry_run and source is None:
            count = sum(len(rules) for rules in rules_for(cfg, set(cfg.modules)).values())
            echo(
                f"{count} configured checks. No saved scenario or control replies. "
                "0 extraction calls · $0.0000. Preview again after collection."
            )
            return
        raise ConfigError("no saved scenario or control report and ledger for this study")
    saved = json.loads(selected.read_text())
    derived = bool(buyer_study and saved.get("graybox", {}).get("derived_from"))
    # Only report agreement --out produces a standalone, verifiable export.
    # Check its frozen A/B parent below, before any paid call or write.
    if (
        not derived
        and selected.name == "report.json"
        and selected.parent.parent != directory.resolve()
    ):
        raise ConfigError("--report must identify a saved report in this study's report directory")
    from brao.calibration.order_snapshot import ORDER_SCHEMA

    order = saved.get("schema") == ORDER_SCHEMA
    blobs = BlobStore.local(paths.blobs)
    group = None
    if selected.name == "control_report.json":
        groups = [g for g in saved["groups"] if provider in (None, g["provider"])]
        # A saved control can include a retired assistant with no current verifier assignment.
        if len(groups) != 1 or groups[0]["provider"] not in cfg.providers:
            choices = [g["provider"] for g in saved["groups"] if g["provider"] in cfg.providers]
            if not choices:
                raise ConfigError("the control report has no assistant configured in this study")
            raise ConfigError("select a control --provider from: " + ", ".join(choices))
        group = groups[0]
        if "report" in group:
            target = _saved_report(directory, directory / group["report"], provider)
            assert target is not None
            data = json.loads(target.read_text())
        else:
            data = control_view(cfg, study, saved, group, blobs)
    else:
        data = saved
    if order:
        from brao.calibration.verification_metrics import order_view

        data = order_view(saved)
    if saved.get("graybox", {}).get("design", {}).get("comparison_kind") == "agreement":
        graybox = True
    if graybox:
        from brao.calibration.company_check import saved_check_plan
        from brao.calibration.graybox_protocol import public_design
        from brao.calibration.graybox_verification import verification_view

        design = saved.get("graybox", {}).get("design")
        if (
            not design
            or design.get("company") != cfg.company
            or design.get("buyer_study") != cfg.name
            or saved.get("study") != study.cal.experiment.name
            or (
                not derived
                and public_design(saved_check_plan(study, saved["stage"]) or {})
                != public_design(design)
            )
        ):
            raise ConfigError("select the frozen graybox report and its original buyer study")
        if derived:
            from brao.calibration.ab_agreement import validate_verification_source

            validate_verification_source(study, saved)
        data = verification_view(saved, cfg)
    if (
        (not graybox and not order and data.get("schema") != SCHEMA)
        or data.get("study") != study.cal.experiment.name
        or data["design"].get("company") != cfg.company
        or data["design"]["provider"] not in cfg.providers
        or (provider and data["design"]["provider"] != provider)
        or Path(data["stage"]).name != data["stage"]
        or (
            not derived
            and selected.name != "control_report.json"
            and selected.parent.name != data["stage"]
        )
    ):
        raise ConfigError("select this study's assigned-scenario, survey or control report")
    design = data["design"]
    modules = set().union(*(assigned_modules(design, s) for s in design["scenario_ids"]))
    book = rules_for(cfg, modules)
    from brao.calibration.verification_metrics import primary_check

    frozen_checks = saved.get("design", {}).get("analysis", {}).get("verification", {})
    if graybox:
        primary = saved["graybox"]["design"]["primary"]
        if "verification" in primary:
            frozen_checks = {f"{primary['metric']}:{primary['turn']}": primary["verification"]}
    for selector, reference in frozen_checks.items():
        metric, turn = selector.rsplit(":", 1)
        current, _ = primary_check(
            book,
            metric,
            turn,
            study=study,
            buyer=buyer_config or study.cal,
            provider=design["provider"],
        )
        if current != reference:
            raise ConfigError(
                f"{metric} differs from the frozen verification rule, schedule or verifier"
            )
    if not book:
        raise ConfigError("no verify rules apply to this collection")
    engine = open_engine(paths.db, read_only=dry_run)
    try:
        web_checks = any(
            isinstance(bound.rule, PageRule) or bound.rule.scope != ["answer"]
            for checks in book.values()
            for bound in checks.values()
        )
        if web_checks and graybox:
            from brao.calibration.graybox_verification import restore_web_evidence

            restore_web_evidence(saved, study, engine, blobs)
            data["web"] = saved["web"]
        elif web_checks and design["provider"] == "anthropic":
            from brao.calibration.buyer_web import read_web_evidence

            web = data.setdefault("web", {})
            answers = {
                turn["run_key"]: turn["answer_blob"]
                for row in data["rows"]
                for turn in row["turns"]
                if turn.get("answer_blob")
                and turn.get("run_key")
                and "native_documents" not in web.get(turn["run_key"], {})
            }
            with engine.connect() as conn:
                traces = read_web_evidence(
                    conn, blobs, VendorMatcher(study.pack.vendors), cfg.company, answers
                )
            for key, trace in traces.items():
                if docs := trace.get("native_documents"):
                    web.setdefault(key, {})["native_documents"] = docs
        plan = VerificationPlan(
            data,
            study,
            book,
            blobs,
            engine=engine,
            buyer_config=buyer_config,
            buyer_study=buyer_study if derived else None,
        )
        plan.load(engine, blobs)
        if derived and buyer_study and (reused := plan.reuse_buyer_claims(buyer_study)):
            echo(f"Reused {reused} matching claims from the original buyer ledger.")
        config = plan.provider if plan.jobs else None
        excluded = set(attempted or ())
        if only_primary or (graybox and frozen_checks):
            from brao.calibration.verification_metrics import primary_jobs

            allowed = primary_jobs(data, plan.slots, frozen_checks)
            if only_primary:
                excluded.update(plan.jobs.keys() - allowed)
            elif allowed - plan.results.keys():
                # Keep the stopping decision and the published primary grades
                # on the same ledger, including any retries after interruption.
                excluded.update(allowed)
                echo("Resume the paired run to complete its pending primary checks.")
        jobs, strict, estimate = price_checks(plan, excluded)
        model = f" ({config.model})" if config else ""
        echo(
            f"{data['stage']} · {len(plan.slots)} verification outcomes · "
            f"{len(plan.results)}/{len(plan.jobs)} claims cached · "
            f"{len(jobs)} extraction calls{model} "
            f"· {len(plan.citation_grades) + len(plan.source_grades)} local source checks ($0) "
            f"· estimate ${estimate:.4f}"
        )
        if any(s["scope"] in dv.STAGES for s in plan.slots):
            page_jobs = [j for j in jobs if j.batch.context.get("document")]
            echo(
                f"Document verification · {len(page_jobs)} calls after deduplication · "
                f"${sum(j.reserve for j in page_jobs):.4f} included above. "
                + (
                    "Filtered checks send available Claude program output and, for multi-page "
                    "programs, uncached input passages to the verifier."
                    if any(s["scope"] == "filtered" for s in plan.slots)
                    else "Only available page text is sent to the verifier."
                )
            )
        if jobs:
            echo(
                "Verifier output: strict JSON Schema via LiteLLM."
                if strict
                else "Verifier output: provider SDK with locally validated JSON."
            )
        if dry_run:
            return
        budget = verification_budget(plan, engine, estimate, approve_usd) if jobs else None
        try:
            from brao.calibration.branch_collection import provider_workers

            workers = provider_workers(study, plan.buyer_provider, None) if derived else 1
            await run_checks(
                plan, engine, jobs, strict, budget, attempted=attempted, workers=workers
            )
        finally:
            data["verification"] = plan.report()
            if graybox:
                from brao.calibration.extractor_report import attach_extractor
                from brao.calibration.funnel_graph import write_graph_report
                from brao.calibration.graybox_verification import attach_grades

                attach_extractor(saved, blobs, {}, recover=True, buyer_blobs=plan.buyer_blobs)
                attach_grades(saved, data["verification"])
                write_graph_report(selected.parent if derived else directory / data["stage"], saved)
            elif order:
                from brao.calibration.order_report import write_order_report
                from brao.calibration.order_snapshot import refresh_order_metrics

                saved["verification"] = data["verification"]
                refresh_order_metrics(saved)
                write_order_report(directory / data["stage"], saved)
            else:
                write_scenario_report(directory / data["stage"], data)
            if group is not None and "report" not in group:
                group.update(
                    verification_report=data["stage"] + "/report.json",
                    verification_funnel=data["stage"] + "/funnel.html",
                )
                write_text(selected, json.dumps(saved, ensure_ascii=False))
            output = selected.parent if derived else directory / data["stage"]
            echo(f"Verification report folder: {output}")
            echo(f"Grounded extractions: {len(plan.results)}/{len(plan.jobs)}")
            grades: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
            for row in data["verification"]["rows"]:
                grades[row["rule"], row["read"]][row["status"]] += 1
            for (rule_id, read), counts in sorted(grades.items()):
                echo(
                    f"  {rule_id} · {read} · "
                    + ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))
                )
    finally:
        engine.dispose()
