"""Bind each page variant to the current completed control attempt's first exposure."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from sqlalchemy import Connection, select

from brao.runners.jobs import Job
from brao.runners.whitebox.agent import AgentState, PageEdits
from brao.storage import schema as t
from brao.storage.blobs import BlobStore


@dataclass(frozen=True)
class DialoguePage:
    """Page treatment from the first actual read, including subsequent buyer turns."""

    edits: PageEdits
    treated: bool = False
    fork_node: str | None = None
    fork_blob: str | None = None
    control_phase: str = ""
    shared_nodes: tuple[str, ...] = ()


def variant(control: Job, arm: str = "variant") -> Job:
    spec = replace(control.spec, arm=arm, fork_id=control.spec.run_key)
    return replace(control, spec=spec)


def control_exposures(
    conn: Connection, keys: Sequence[str], *, valid_only: bool
) -> dict[str, str | None]:
    """A valid control without a fork shares its single outcome between arms."""
    result: dict[str, str | None] = {}
    r, e = t.runs, t.events
    for start in range(0, len(keys), 500):
        rows = conn.execute(
            select(r.c.run_key, e.c.attributes)
            .outerjoin(
                e,
                (e.c.run_key == r.c.run_key)
                & (e.c.attempt == r.c.attempt)
                & (e.c.name == "wb.page_fork"),
            )
            .where(
                r.c.run_key.in_(keys[start : start + 500]),
                (
                    (r.c.status == "done") & (r.c.extraction == "extractor")
                    if valid_only
                    else (
                        e.c.attributes.is_not(None)
                        | ((r.c.status == "done") & r.c.answer_blob.is_not(None))
                    )
                ),
            )
        )
        result.update({key: attrs["state_blob"] if attrs else None for key, attrs in rows})
    return result


def load_state(blobs: BlobStore, digest: str) -> AgentState:
    return AgentState(**json.loads(blobs.get(digest)))


def target_reads(conn: Connection, keys: Sequence[str]) -> dict[str, set[str]]:
    """Reads in the current attempt, including the tool batch inherited at the fork."""
    runs, events = t.runs, t.events
    reads: dict[str, set[str]] = {}
    for start in range(0, len(keys), 500):
        query = (
            select(events.c.run_key, events.c.attributes)
            .join(runs, (runs.c.run_key == events.c.run_key) & (runs.c.attempt == events.c.attempt))
            .where(
                events.c.name == "wb.target_pages_read",
                events.c.run_key.in_(keys[start : start + 500]),
            )
        )
        for key, attrs in conn.execute(query):
            reads.setdefault(key, set()).update(attrs["urls"])
    return reads


def page_coverage(
    urls: Sequence[str], dialogues: Iterable[tuple[set[str], bool]]
) -> dict[str, Any]:
    """One count per assigned start. An incomplete history can establish a read."""
    by_url = {url: {"read": 0, "unknown": 0} for url in urls}
    assigned = any_read = all_read = all_unknown = none = unknown = 0
    for observed, complete in dialogues:
        assigned += 1
        any_read += bool(observed)
        all_read += len(observed) == len(urls)
        all_unknown += not complete and len(observed) < len(urls)
        none += complete and not observed
        unknown += not complete and not observed
        for url, counts in by_url.items():
            counts["read"] += url in observed
            counts["unknown"] += not complete and url not in observed
    return {
        "assigned": assigned,
        "any": any_read,
        "all": all_read,
        "all_unknown": all_unknown,
        "none": none,
        "unknown": unknown,
        "by_url": by_url,
    }
