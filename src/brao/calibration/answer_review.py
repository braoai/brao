"""Blinded, offline resolution of unknown seller metrics in published reports."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from brao.calibration.funnel_reader import QuestionGraph, portable_funnel
from brao.calibration.graybox_format import replies, sides
from brao.calibration.order_funnel_query import OrderFunnel
from brao.calibration.rank_metrics import answer_hit, shortlist_recommended
from brao.calibration.report_folder import report_source
from brao.calibration.scenario_funnel import ScenarioFunnel
from brao.config.hashing import sha256_hex
from brao.errors import ConfigError

Record = dict[str, Any]
Funnel = QuestionGraph | OrderFunnel | ScenarioFunnel
SCHEMA = "brao.answer-review.v1"


class ReviewItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    question: str
    answer: str
    labels: dict[str, bool | None]
    quote: str = Field(max_length=4000)
    note: str = Field(default="", max_length=4000)


class Queue(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_id: str = Field(alias="schema")
    source_sha256: str
    company: str
    items: list[ReviewItem]


@dataclass(frozen=True)
class Case:
    key: str
    blob: str
    before: dict[str, bool | None]
    item: ReviewItem


def _saved(report: Funnel) -> Iterator[tuple[str, str, Record]]:
    """One saved reply may also stand for the final answer or the other A/B arm."""
    if isinstance(report, ScenarioFunnel):
        for row in report.rows:
            for reply in row["turns"]:
                yield reply["prompt"], reply["answer_blob"], reply
    elif isinstance(report, OrderFunnel):
        for row in report.rows:
            for i, step in enumerate(row["turns"]):
                if step["answered"] and (key := step.get("key")):
                    answer = report.data["answers"][key]
                    yield (
                        report.prompt(row, i) or "",
                        answer["blob"],
                        {
                            **answer,
                            "run_key": key,
                            "mentioned": step["m"],
                            "recommended": step["r"],
                        },
                    )
        # The graph also retains incomplete rounds and supplementary replies.
        for group in report.data.get("question_graph", {}).get("groups", []):
            for node in group["nodes"]:
                for reply in node["answers"]:
                    question = (reply.get("ending") or {}).get("question") or node["prompt"]
                    yield question, reply["answer_blob"], reply
    elif "graybox" in report.data:
        labels = sides(report.data)
        for row in report.data["dialogues"]:
            for turn in row["turns"]:
                for side in labels:
                    if reply := replies(turn).get(side):
                        yield turn["question"], reply.get("answer_blob"), reply
    else:
        raise ConfigError("review requires a Scenarios, Enumerate, Agreement or A/B report")


def _queue(report: Funnel, digest: str) -> tuple[Queue, dict[str, Case]]:
    data = report.data
    panel = data.get("graybox", data)
    company = panel.get("company_label") or data.get("company_name") or data.get("company")
    if not company:
        raise ConfigError("review requires the measured product name")
    cases: dict[str, Case] = {}
    seen: dict[str, tuple[str, Record]] = {}
    for question, blob, reply in _saved(report):
        key = reply.get("run_key")
        text = data["texts"].get(blob)
        if not key or not text or not text.strip():
            continue
        if key in seen and not isinstance(report, QuestionGraph):
            # Order rows take precedence over their supplementary graph views.
            continue
        before = {"mentioned": reply.get("mentioned"), "recommended": shortlist_recommended(reply)}
        for k in panel.get("hits_at", []):
            metric = f"hits@{k}"
            recorded = reply.get(metric)
            before[metric] = recorded if isinstance(recorded, bool) else answer_hit(reply, k)
        if key in seen:
            # Never let the grade of one arm replace a known outcome in another.
            if seen[key] != (blob, before):
                raise ConfigError("inconsistent evidence for a shared reply in the source report")
            continue
        seen[key] = (blob, before)
        missing: dict[str, bool | None] = {
            name: None for name, value in before.items() if value is None
        }
        if not missing:
            continue
        # The reviewer gets neither identifiers nor the order of collection.
        token = sha256_hex(json.dumps([digest, key, blob]))[:32]
        item = ReviewItem(id=token, question=question, answer=text, labels=missing, quote="")
        cases[token] = Case(key, blob, before, item)
    queue = Queue(
        schema=SCHEMA, source_sha256=digest, company=company, items=[c.item for c in cases.values()]
    )
    return queue, cases


def _load(source: Path) -> tuple[Funnel, Queue, dict[str, Case]]:
    # Hash and parse the same snapshot. A running collector can republish at any time.
    try:
        raw = report_source(source).read_bytes()
        report = portable_funnel(json.loads(raw))
        queue, cases = _queue(report, hashlib.sha256(raw).hexdigest())
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ConfigError("review requires a published report directory or report.json") from exc
    return report, queue, cases


def export_review(source: Path, out: Path) -> Record:
    _, queue, _ = _load(source)
    secrets.SystemRandom().shuffle(queue.items)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        # Blinding removes assignment metadata, but replies may contain private text.
        fd = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(queue.model_dump_json(by_alias=True, indent=2) + "\n")
    except OSError as exc:
        raise ConfigError(f"cannot create {out}, choose a new review file") from exc
    return {
        "out": str(out),
        "replies": len(queue.items),
        "unknown": dict(Counter(key for item in queue.items for key in item.labels)),
    }


def _resolve(case: Case, item: ReviewItem) -> Record:
    if (item.question, item.answer, item.labels.keys()) != (
        case.item.question,
        case.item.answer,
        case.item.labels.keys(),
    ):
        raise ConfigError(f"{item.id}: only edit unknown labels, quote and note")
    supplied = {m: v for m, v in item.labels.items() if v is not None}
    if not supplied:
        return {}
    if not item.quote.strip() or item.quote not in case.item.answer:
        raise ConfigError(f"{item.id}: include a verbatim quote from the saved answer")

    # A hit at a narrower cutoff implies every wider hit, recommendation and
    # mention. The reverse implication holds for negative outcomes only.
    hits = sorted((m for m in case.before if m.startswith("hits@")), key=lambda m: int(m[5:]))
    chain = [*hits, "recommended", "mentioned"]
    after = {**case.before, **supplied}
    for metric, value in supplied.items():
        i = chain.index(metric)
        implied = chain[i + 1 :] if value else chain[:i]
        for name in implied:
            if after[name] is not None and after[name] != value:
                raise ConfigError(f"{item.id}: {metric} conflicts with {name}")
            after[name] = value
    return {
        "id": item.id,
        "run_key": case.key,
        "answer_blob": case.blob,
        "before": case.before,
        "labels": supplied,
        "after": after,
        "quote": item.quote,
        "note": item.note,
    }


def _unique(values: list[tuple[str, Any]]) -> Record:
    result = dict(values)
    if len(result) != len(values):
        raise ConfigError("duplicate key in the review JSON")
    return result


def apply_review(source: Path, review: Path, reviewer: str, out: Path) -> Record:
    from brao.calibration.review_reports import publish_revision

    if not reviewer.strip():
        raise ConfigError("identify the reviewer with --reviewer")
    if out.exists() or out.is_symlink():
        raise ConfigError("choose a new directory for the reviewed report")
    report, queue, cases = _load(source)
    try:
        document = json.loads(review.read_bytes(), object_pairs_hook=_unique)
        submitted = Queue.model_validate(document)
    except (OSError, ValidationError, ValueError) as exc:
        raise ConfigError("invalid review JSON, use true, false or null for each label") from exc
    if (submitted.schema_id, submitted.source_sha256, submitted.company) != (
        SCHEMA,
        queue.source_sha256,
        queue.company,
    ):
        raise ConfigError("review belongs to a different report snapshot, export a fresh queue")
    ids = {item.id for item in submitted.items}
    if ids != cases.keys() or len(submitted.items) != len(cases):
        raise ConfigError("keep every review item exactly once, leave uncertain labels null")
    entries = [row for item in submitted.items if (row := _resolve(cases[item.id], item))]
    if not entries:
        raise ConfigError("no unknown labels were resolved")
    resolved = Counter(
        m
        for row in entries
        for m, v in row["after"].items()
        if row["before"][m] is None and v is not None
    )
    summary = {
        "reviewer": reviewer.strip(),
        "reviewed_at": datetime.now(UTC).isoformat(),
        "source_sha256": queue.source_sha256,
        "queued": len(cases),
        "reviewed": len(entries),
        "resolved": dict(resolved),
    }
    report.data.setdefault("answer_reviews", []).append({**summary, "items": entries})
    # Never publish half a revision or overwrite a live report, even via a symlink.
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            directory = Path(tmp) / "revision"
            publish_revision(report, entries, directory)
            if out.exists() or out.is_symlink():
                raise ConfigError("choose a new directory for the reviewed report")
            directory.rename(out)
    except OSError as exc:
        raise ConfigError(f"cannot publish the reviewed report to {out}") from exc
    return {"out": str(out), **summary}
