"""Preserve disputed extraction attempts separately from the active reply grades."""

from typing import Any

from sqlalchemy import Connection, select

from brao.answer.mentions import load_evidence
from brao.storage import schema as t
from brao.storage.blobs import BlobStore

Record = dict[str, Any]


def attach_retry_issues(
    report: Record,
    conn: Connection,
    blobs: BlobStore,
    experiment: str,
    answers: dict[str, str],
) -> None:
    report.pop("extraction_retries", None)
    if not answers:
        return
    events, runs = t.events.c, t.runs.c
    attempts: dict[str, list[Record]] = {}
    rows = conn.execute(
        select(events.run_key, events.attempt, events.attributes)
        .join(t.runs, runs.run_key == events.run_key)
        .where(runs.experiment == experiment, events.name == "extraction.retry_issues")
        .order_by(events.run_key, events.attempt, events.end)
    )
    for retry_key, attempt, attrs in rows:
        key = attrs["source_run_key"]
        # A run can be retried with a different answer. Only export evidence
        # belonging to the exact reply in this publication.
        if not answers.get(key) or answers[key] != attrs["source_answer_blob"]:
            continue
        evidence = load_evidence(blobs, attrs["evidence"]) or {}
        attempts.setdefault(key, []).append(
            {
                "retry_run_key": retry_key,
                "origin": attrs.get("origin", "retry"),
                "attempt": attrs.get("source_attempt", attempt),
                **evidence,
            }
        )
    if attempts:
        report["extraction_retries"] = attempts
