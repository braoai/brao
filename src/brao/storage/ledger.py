"""Run ledger: idempotent run keys, resume after a crash, events, costs, results.

Lifecycle of a run: `plan` (pending) -> `start` (running, attempt + 1) -> `finish` (done) or
`fail` (failed). A restart calls `plan` again: done runs are skipped; pending, failed and runs left
`running` by a crash are returned and start again with the next attempt number. Events and costs
of every attempt are kept; shortlist and citations are written once, atomically with `done`, and
only by the latest attempt (a late `finish` of an older attempt is refused).

Known limits: one process per experiment (`plan` cannot tell a crashed run from one another
process is running right now); a span is written when it ends, so the open span of a crashed
attempt is lost.

Every string written goes through `redact()` first, before any truncation.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from types import TracebackType
from typing import Any

from sqlalchemy import Connection, Engine, delete, select, update
from sqlalchemy.dialects.sqlite import insert  # Postgres (v0.2) has the same on_conflict API

from brao.budget.pricing import Pricing, Usage
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import BudgetCapReached, ReservationDenied
from brao.redact import redact
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.storage.db import StorageError, utc_now
from brao.storage.writer import Writer

MAX_ERROR_CHARS = 500
MAX_ATTRIBUTES_BYTES = 16_384  # attributes stay small; payloads belong in blobs

# Each nested runner has its own ledger. Sibling tasks in a branch collection
# inherit the same gate; only the durable reservation is serialized.
_allowance: ContextVar[tuple[asyncio.Lock, Callable[[], float]] | None] = ContextVar(
    "brao_shared_allowance", default=None
)


@contextmanager
def shared_allowance(remaining: Callable[[], float]) -> Iterator[None]:
    token = _allowance.set((asyncio.Lock(), remaining))
    try:
        yield
    finally:
        _allowance.reset(token)


def clean(value: Any) -> Any:
    """Redact every string inside `value` (dict keys, nested lists and dicts included)."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, Mapping):
        return {redact(str(k)): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def clean_attributes(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Redacted, strictly JSON, small: raises at the call site instead of failing in the writer."""
    cleaned = clean(attrs)
    try:
        encoded = json.dumps(cleaned, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"span attributes must be plain JSON values: {exc}") from exc
    if len(encoded.encode("utf-8")) > MAX_ATTRIBUTES_BYTES:
        raise ValueError(
            f"span attributes exceed {MAX_ATTRIBUTES_BYTES} bytes: store the payload as a blob "
            "and put its hash in the attributes"
        )
    result: dict[str, Any] = json.loads(encoded)
    return result


def short_error(text: str) -> str:
    return redact(text)[:MAX_ERROR_CHARS]  # redact first: truncation could cut a secret in half


@dataclass(slots=True)
class _Holder:
    value: Any = None


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Everything that identifies one agent run.

    `harness_hash` is the config hash of the run_key (config/hashing.py). `experiment` and
    `phase` keep e.g. pilot runs apart from the main run: they are collected in different windows
    and the main run is pre-registered, so pilot results are never reused for it.
    """

    experiment: str
    phase: str
    category: str
    provider: str
    harness: str
    harness_hash: str
    intent_id: str
    paraphrase_id: int
    repeat_idx: int
    arm: str | None = None
    fork_id: str | None = None

    @property
    def run_key(self) -> str:
        return sha256_hex(canonical_json(asdict(self)))


@dataclass(frozen=True, slots=True)
class Citation:
    url: str
    kind: str  # answer | search_result | fetched
    title: str | None = None


class Ledger:
    def __init__(self, engine: Engine, blobs: BlobStore, pricing: Pricing | None = None) -> None:
        self.engine = engine
        self.blobs = blobs
        self.pricing = pricing
        self.writer = Writer(engine)

    async def __aenter__(self) -> Ledger:
        await self.writer.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            await self.writer.close()
        except StorageError:
            if exc is None:  # do not mask the exception that ended the block
                raise

    # -- experiments and blobs --

    async def register_experiment(
        self,
        name: str,
        *,
        kind: str,
        category: str,
        config_hash: str,
        snapshot: Mapping[str, Any],
    ) -> None:
        """Record an experiment and the config it runs with; refuses a name reused differently."""
        sha = await self.put_blob(canonical_json(clean(snapshot)), "application/json")
        row = clean({"name": name, "kind": kind, "category": category, "created_at": utc_now()})
        config = clean(
            {
                "experiment": name,
                "config_hash": config_hash,
                "snapshot_blob": sha,
                "created_at": row["created_at"],
            }
        )
        existing = _Holder()

        def op(conn: Connection) -> None:
            conn.execute(insert(t.experiments).values(**row).on_conflict_do_nothing())
            found = conn.execute(
                select(t.experiments.c.kind, t.experiments.c.category).where(
                    t.experiments.c.name == row["name"]
                )
            ).one()
            existing.value = (found.kind, found.category)
            conn.execute(insert(t.experiment_configs).values(**config).on_conflict_do_nothing())

        await self.writer.submit(op)
        await self.writer.flush()
        if existing.value != (row["kind"], row["category"]):
            kind_found, category_found = existing.value
            raise StorageError(
                f"experiment '{row['name']}' already exists as a {kind_found} of category "
                f"'{category_found}': choose another experiment name"
            )

    async def register_intents(
        self, category: str, intents_hash: str, rows: Sequence[Mapping[str, Any]]
    ) -> None:
        """Store a frozen intents file (idempotent: one copy per category and file hash).

        Each row: intent_id, source, split, persona, requirements, brief, paraphrases, source_url.
        """
        values = [clean({"category": category, "intents_hash": intents_hash, **r}) for r in rows]

        def op(conn: Connection) -> None:
            if values:
                conn.execute(insert(t.intents).on_conflict_do_nothing(), values)

        await self.writer.submit(op)
        await self.writer.flush()

    async def register_vendors(
        self, category: str, registry_hash: str, rows: Sequence[Mapping[str, Any]]
    ) -> None:
        """Store a registry snapshot (idempotent: matching is post-hoc, by registry hash).

        Each row: vendor_id, name, aliases, domains, url_patterns.
        """
        values = [clean({"category": category, "registry_hash": registry_hash, **r}) for r in rows]

        def op(conn: Connection) -> None:
            if values:
                conn.execute(insert(t.vendors).on_conflict_do_nothing(), values)

        await self.writer.submit(op)
        await self.writer.flush()

    async def put_blob(self, data: bytes | str, media_type: str) -> str:
        ref = await asyncio.to_thread(self.blobs.put, data, media_type)
        row = clean(
            {
                "sha256": ref.sha256,
                "size": ref.size,
                "media_type": ref.media_type,
                "created_at": utc_now(),
            }
        )

        def op(conn: Connection) -> None:
            conn.execute(insert(t.blobs).values(**row).on_conflict_do_nothing())

        await self.writer.submit(op)
        return ref.sha256

    # -- runs --

    async def plan(self, specs: Iterable[RunSpec]) -> list[RunSpec]:
        """Register runs (idempotent) and return those still to do, in the given order."""
        unique = list({spec.run_key: spec for spec in specs}.values())
        now = utc_now()
        rows = [
            clean(asdict(spec))
            | {
                "run_key": spec.run_key,
                "status": "pending",
                "answer_format": "freeform",
                "attempt": 0,
                "created_at": now,
            }
            for spec in unique
        ]

        def op(conn: Connection) -> None:
            if rows:
                conn.execute(insert(t.runs).on_conflict_do_nothing(), rows)

        await self.writer.submit(op)
        await self.writer.flush()
        done = await asyncio.to_thread(self._done_keys, [s.run_key for s in unique])
        return [spec for spec in unique if spec.run_key not in done]

    async def completed(self, specs: Iterable[RunSpec]) -> set[str]:
        """Run keys among `specs` that are already done (read-only: nothing is registered)."""
        return await asyncio.to_thread(self._done_keys, [s.run_key for s in specs])

    async def attempts(self, specs: Iterable[RunSpec]) -> dict[str, tuple[str, int]]:
        """(status, attempts so far) of the registered runs among `specs` (read-only)."""
        return await asyncio.to_thread(self._attempts, [s.run_key for s in specs])

    def _attempts(self, keys: list[str]) -> dict[str, tuple[str, int]]:
        found: dict[str, tuple[str, int]] = {}
        with self.engine.connect() as conn:
            for start in range(0, len(keys), 500):
                chunk = keys[start : start + 500]
                query = select(t.runs.c.run_key, t.runs.c.status, t.runs.c.attempt).where(
                    t.runs.c.run_key.in_(chunk)
                )
                for key, status, attempt in conn.execute(query):
                    found[key] = (status, int(attempt))
        return found

    def _done_keys(self, keys: list[str]) -> set[str]:
        found: set[str] = set()
        with self.engine.connect() as conn:
            for start in range(0, len(keys), 500):
                chunk = keys[start : start + 500]
                query = select(t.runs.c.run_key).where(
                    t.runs.c.run_key.in_(chunk), t.runs.c.status == "done"
                )
                found.update(conn.execute(query).scalars())
        return found

    async def start(self, spec: RunSpec) -> RunHandle:
        """Begin the next attempt of a planned run (the attempt number is assigned in SQL)."""
        key = spec.run_key
        now = utc_now()
        attempt = _Holder()

        def op(conn: Connection) -> None:
            attempt.value = conn.execute(
                update(t.runs)
                .where(t.runs.c.run_key == key)
                .values(
                    status="running",
                    attempt=t.runs.c.attempt + 1,
                    started_at=now,
                    finished_at=None,
                    error=None,
                )
                .returning(t.runs.c.attempt)
            ).scalar()

        await self.writer.submit(op)
        await self.writer.flush()
        if attempt.value is None:
            raise StorageError(f"run {key} was not planned")
        return RunHandle(self, spec, int(attempt.value))

    # -- costs --

    async def record_cost(
        self,
        usage: Usage,
        *,
        experiment: str | None = None,
        run_key: str | None = None,
        attempt: int | None = None,
        usd: float | None = None,
        extraction_id: str | None = None,
    ) -> float | None:
        """Record what was consumed; committed before returning (money spent must not get lost).

        `usd` is given only for kind "estimate": an amount booked when a call may have been billed
        but its usage is unknown, so spent totals and caps never count it as free."""
        if usage.kind == "estimate":
            if usd is None:
                raise ValueError("an estimate needs its usd amount")
        else:
            usd = self.pricing.cost(usage) if self.pricing else None
        row = clean(asdict(usage)) | {
            "experiment": redact(experiment) if experiment is not None else None,
            "run_key": run_key,
            "attempt": attempt,
            "usd": usd,
            "pricing_hash": self.pricing.hash if self.pricing else None,
            "created_at": utc_now(),
        }

        def op(conn: Connection) -> None:
            cost_id = conn.execute(
                insert(t.costs).values(**row).returning(t.costs.c.cost_id)
            ).scalar_one()
            if extraction_id is not None:
                conn.execute(
                    insert(t.extraction_costs).values(
                        cost_id=cost_id,
                        extraction_id=extraction_id,
                    )
                )

        await self.writer.submit(op)
        await self.writer.flush()
        return usd


class Span:
    """An OpenTelemetry-like span; `end()` writes it."""

    def __init__(self, handle: RunHandle, name: str, parent_id: str | None, attrs: dict[str, Any]):
        self.handle = handle
        self.span_id = secrets.token_hex(8)
        self.name = name
        self.parent_id = parent_id
        self.start = utc_now()
        self.attributes = dict(attrs)

    def set(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    async def end(self, status: str = "ok", **attrs: Any) -> None:
        self.attributes.update(attrs)
        row = clean(
            {
                "span_id": self.span_id,
                "run_key": self.handle.spec.run_key,
                "attempt": self.handle.attempt,
                "parent_id": self.parent_id,
                "name": self.name,
                "start": self.start,
                "end": utc_now(),
                "status": status,
            }
        ) | {"attributes": clean_attributes(self.attributes)}

        def op(conn: Connection) -> None:
            conn.execute(insert(t.events).values(**row))

        await self.handle.ledger.writer.submit(op)

    async def __aenter__(self) -> Span:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc is None:
            await self.end()
        else:
            await self.end("error", error=short_error(f"{type(exc).__name__}: {exc}"))


class RunHandle:
    def __init__(self, ledger: Ledger, spec: RunSpec, attempt: int) -> None:
        self.ledger = ledger
        self.spec = spec
        self.attempt = attempt

    def span(self, name: str, *, parent: Span | None = None, **attrs: Any) -> Span:
        return Span(self, name, parent.span_id if parent else None, attrs)

    async def event(self, name: str, *, parent: Span | None = None, **attrs: Any) -> None:
        await self.span(name, parent=parent, **attrs).end()

    async def blob(self, data: bytes | str, media_type: str) -> str:
        return await self.ledger.put_blob(data, media_type)

    async def cost(self, usage: Usage) -> float | None:
        return await self.ledger.record_cost(
            usage, experiment=self.spec.experiment, run_key=self.spec.run_key, attempt=self.attempt
        )

    async def book_estimate(self, usd: float, item: str) -> float:
        """Book `usd` for a call whose real cost is unknown (see Ledger.record_cost)."""
        usage = Usage("estimate", self.spec.provider, item)
        await self.ledger.record_cost(
            usage,
            experiment=self.spec.experiment,
            run_key=self.spec.run_key,
            attempt=self.attempt,
            usd=usd,
        )
        return usd

    async def reserve_cost(
        self, usd: float, item: str, *, check: Callable[[Connection, float], None] | None = None
    ) -> int:
        """Persist a provisional charge before a call; a crash leaves it booked, not free.

        Keep the reservation until the billed usage is committed, except when
        cancellation proves the caller never received permission to send.
        """
        row = clean(asdict(Usage("estimate", self.spec.provider, f"pending:{item}"))) | {
            "experiment": redact(self.spec.experiment),
            "run_key": self.spec.run_key,
            "attempt": self.attempt,
            "usd": usd,
            "pricing_hash": self.ledger.pricing.hash if self.ledger.pricing else None,
            "created_at": utc_now(),
        }
        cost_id = _Holder()
        denied: BudgetCapReached | None = None

        def op(conn: Connection) -> None:
            nonlocal denied
            if check is not None:
                # Read and reserve in one writer transaction. A budget pause
                # is a normal outcome, not a writer failure for sibling jobs.
                try:
                    check(conn, usd)
                except BudgetCapReached as exc:
                    denied = exc
                    return
            cost_id.value = conn.execute(
                insert(t.costs).values(**row).returning(t.costs.c.cost_id)
            ).scalar_one()

        async def commit() -> None:
            try:
                await self.ledger.writer.submit(op)
                await self.ledger.writer.flush()
            except asyncio.CancelledError:
                # The writer can commit after the waiting worker is cancelled.
                # The caller cannot have sent a request before receiving its ID.
                await self.ledger.writer.flush()
                if cost_id.value is not None:
                    await self.release_cost(int(cost_id.value))
                raise

        gate = _allowance.get()
        if gate is None:
            await commit()
        else:
            lock, remaining = gate
            async with lock:
                balance = remaining()
                if usd > balance + 1e-12:
                    raise ReservationDenied(
                        f"shared allowance has ${balance:.4f}; next call needs ${usd:.4f}"
                    )
                await commit()
        if denied is not None:
            raise denied
        return int(cost_id.value)

    async def defer(self) -> None:
        """Leave a budget-paused run resumable. A pre-call denial uses no attempt."""

        def op(conn: Connection) -> None:
            paid = conn.scalar(
                select(t.costs.c.cost_id)
                .where(t.costs.c.run_key == self.spec.run_key, t.costs.c.attempt == self.attempt)
                .limit(1)
            )
            conn.execute(
                update(t.runs)
                .where(
                    t.runs.c.run_key == self.spec.run_key,
                    t.runs.c.attempt == self.attempt,
                    t.runs.c.status == "running",
                )
                .values(status="pending", attempt=self.attempt - int(paid is None))
            )

        await self.ledger.writer.submit(op)
        await self.ledger.writer.flush()

    def _pending(self, cost_id: int) -> tuple[Any, ...]:
        return (
            t.costs.c.cost_id == cost_id,
            t.costs.c.run_key == self.spec.run_key,
            t.costs.c.attempt == self.attempt,
            t.costs.c.kind == "estimate",
            t.costs.c.item.startswith("pending:"),
        )

    async def settle_cost(self, cost_id: int, usage: Sequence[Usage]) -> tuple[float, bool]:
        """Replace one reservation with the entire billed request in one transaction."""
        if not usage or any(u.kind == "estimate" for u in usage):
            raise ValueError("expected actual usage for a reserved request")
        pricing = self.ledger.pricing
        prices = [pricing.cost(u) if pricing else None for u in usage]
        priced = None not in prices
        rows = [
            clean(asdict(u))
            | {
                "experiment": redact(self.spec.experiment),
                "run_key": self.spec.run_key,
                "attempt": self.attempt,
                "usd": charge,
                "pricing_hash": pricing.hash if pricing else None,
                "created_at": utc_now(),
            }
            for u, charge in zip(usage, prices, strict=True)
        ]

        matched = _Holder(0)

        def op(conn: Connection) -> None:
            filters = self._pending(cost_id)
            if priced:
                matched.value = conn.execute(delete(t.costs).where(*filters)).rowcount
            else:
                matched.value = conn.scalar(select(t.costs.c.cost_id).where(*filters))
            if matched.value:
                conn.execute(insert(t.costs), rows)

        await self.ledger.writer.submit(op)
        await self.ledger.writer.flush()
        if not matched.value:
            raise StorageError("cost reservation does not belong to this run attempt")
        return sum(cost or 0.0 for cost in prices), priced

    async def release_cost(self, cost_id: int) -> None:
        """Release only this attempt's provisional charge, never a recorded actual cost."""
        removed = _Holder(0)

        def op(conn: Connection) -> None:
            removed.value = conn.execute(delete(t.costs).where(*self._pending(cost_id))).rowcount

        await self.ledger.writer.submit(op)
        await self.ledger.writer.flush()
        if not removed.value:
            raise StorageError("cost reservation does not belong to this run attempt")

    async def finish(
        self,
        shortlist: Sequence[str],
        citations: Sequence[Citation] = (),
        *,
        extraction: str,
        answer: str | None = None,
        model_version: str | None = None,
    ) -> None:
        """Mark this attempt done together with its shortlist and citations (one transaction)."""
        answer_sha = await self.blob(answer, "text/plain") if answer is not None else None
        key = self.spec.run_key
        attempt = self.attempt
        names = [
            clean({"run_key": key, "rank": i + 1, "raw_name": n}) for i, n in enumerate(shortlist)
        ]
        cites = [
            clean({"run_key": key, "idx": i, "url": c.url, "kind": c.kind, "title": c.title})
            for i, c in enumerate(citations)
        ]
        values = clean(
            {
                "status": "done",
                "finished_at": utc_now(),
                "extraction": extraction,
                "answer_blob": answer_sha,
                "model_version": model_version,
                "error": None,
            }
        )
        updated = _Holder(0)

        def op(conn: Connection) -> None:
            updated.value = conn.execute(
                update(t.runs)
                .where(t.runs.c.run_key == key, t.runs.c.attempt == attempt)
                .values(**values)
            ).rowcount
            if not updated.value:
                return  # a newer attempt owns the run: leave its results alone
            conn.execute(delete(t.shortlists).where(t.shortlists.c.run_key == key))
            conn.execute(delete(t.citations).where(t.citations.c.run_key == key))
            if names:
                conn.execute(insert(t.shortlists), names)
            if cites:
                conn.execute(insert(t.citations), cites)

        await self.ledger.writer.submit(op)
        await self.ledger.writer.flush()
        self._check_current(updated.value)

    async def fail(self, error: str) -> None:
        key = self.spec.run_key
        attempt = self.attempt
        values = {"status": "failed", "finished_at": utc_now(), "error": short_error(error)}
        updated = _Holder(0)

        def op(conn: Connection) -> None:
            updated.value = conn.execute(
                update(t.runs)
                .where(t.runs.c.run_key == key, t.runs.c.attempt == attempt)
                .values(**values)
            ).rowcount

        await self.ledger.writer.submit(op)
        await self.ledger.writer.flush()
        self._check_current(updated.value)

    def _check_current(self, rowcount: int) -> None:
        if not rowcount:
            raise StorageError(
                f"attempt {self.attempt} of run {self.spec.run_key} is stale: a newer attempt "
                "started, so its result was not recorded"
            )
