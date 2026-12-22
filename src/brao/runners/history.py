"""Private model context, scoped to one saved run and attempt.

The buyer, extractors and reports see only the visible answers. A model also needs
its own prior tool calls, results and opaque provider state. Persist just the delta
for this question so sibling paths can share a prefix without sharing their tails.
"""

import json
from dataclasses import replace
from typing import Any

from sqlalchemy import Connection, Engine, select

from brao.errors import ConfigError
from brao.runners.jobs import Job
from brao.runners.study import Study
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.storage.ledger import RunHandle

Messages = list[dict[str, Any]]


async def save_turn(handle: RunHandle, messages: Messages) -> None:
    # Preserve order, including the contents of signed messages. Do not copy this
    # blob into the buyer-visible transcript or any exported web observations.
    digest = await handle.blob(json.dumps(messages, ensure_ascii=False), "application/json")
    await handle.event("buyer.model_turn", messages_blob=digest)


def saved_turn(conn: Connection, blobs: BlobStore, key: str, attempt: int) -> Messages:
    attrs = conn.scalar(
        select(t.events.c.attributes).where(
            t.events.c.run_key == key,
            t.events.c.attempt == attempt,
            t.events.c.name == "buyer.model_turn",
        )
    )
    raw = blobs.available_text((attrs or {}).get("messages_blob"))
    messages = json.loads(raw) if raw else None
    if (
        not isinstance(messages, list)
        or not messages
        or not all(isinstance(m, dict) for m in messages)
    ):
        raise ConfigError(f"restore the missing model history for run {key} before resuming")
    return messages


def with_history(jobs: list[Job], study: Study, engine: Engine, blobs: BlobStore) -> list[Job]:
    if not study.buyer_turns:
        return jobs
    ready: list[Job] = []
    with engine.connect() as conn:
        for job in jobs:
            turn = study.buyer_turns[job.spec.intent_id]
            history: Messages = []
            for i in range(turn.index):
                prior_id = turn.at(i)
                prior = study.buyer_turns[study.buyer_prefixes.get(prior_id, prior_id)]
                if prior.id in study.buyer_skipped:
                    continue
                key = replace(job.spec, intent_id=prior.id).run_key
                row = conn.execute(
                    select(t.runs.c.answer_blob, t.runs.c.attempt).where(
                        t.runs.c.run_key == key,
                        t.runs.c.status == "done",
                        t.runs.c.extraction != "refused",
                    )
                ).first()
                if row is None or blobs.available_text(row.answer_blob) is None:
                    break
                history.extend(saved_turn(conn, blobs, key, row.attempt))
            else:
                ready.append(replace(job, history=history))
    return ready
