"""The single database writer.

Async code never writes to SQLite directly: it submits write operations to a queue. One task drains
the queue in batches and applies each batch in one transaction on a worker thread, so there is
exactly one writer per process (SQLite's busy timeout serializes writers across processes).

Failure handling:
- If a batch fails, its operations are retried one by one, so one bad operation cannot roll back
  the others (e.g. another run's costs). The writer then stops: every later submit / flush / close
  raises, naming the failure and how many queued writes were not applied.
- Once closing has started, or the writer task has ended for any reason (including cancellation),
  submit raises and flush never waits forever.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, Engine

from brao.storage.db import StorageError

WriteOp = Callable[[Connection], None]


@dataclass(slots=True)
class _Barrier:
    future: asyncio.Future[None]


class _Stop:
    pass


@dataclass
class _State:
    error: BaseException | None = None
    dropped: int = 0
    closing: bool = False


class Writer:
    def __init__(self, engine: Engine, *, max_batch: int = 500) -> None:
        self._engine = engine
        self._max_batch = max_batch
        # Unbounded: a put never blocks, so nothing can wait on a queue nobody drains any more.
        self._queue: asyncio.Queue[WriteOp | _Barrier | _Stop] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._state = _State()

    # -- public API --

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="brao-db-writer")

    async def submit(self, op: WriteOp) -> None:
        self._check()
        self._queue.put_nowait(op)

    async def flush(self) -> None:
        """Wait until everything submitted so far is committed (raises if it cannot be)."""
        self._check()
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._queue.put_nowait(_Barrier(future))
        task = self._task
        assert task is not None
        await asyncio.wait({future, task}, return_when=asyncio.FIRST_COMPLETED)
        if future.done():
            future.result()  # raises the writer failure, if any
            return
        raise self._failure()  # the writer ended before reaching our barrier

    async def close(self) -> None:
        """Apply everything submitted, stop the writer and raise if any write failed."""
        if self._task is None:
            return
        task = self._task
        if not self._state.closing:
            self._state.closing = True
            self._queue.put_nowait(_Stop())
        await asyncio.wait({task})
        if self._state.error is not None:
            raise self._failure()

    # -- internals --

    def _failure(self) -> StorageError:
        state = self._state
        if state.error is None:
            return StorageError("the database writer stopped")
        message = f"the database writer failed: {type(state.error).__name__}: {state.error}"
        if state.dropped:
            message += f" ({state.dropped} queued writes were not applied)"
        return StorageError(message)

    def _check(self) -> None:
        if self._task is None:
            raise StorageError("the database writer is not running")
        if self._state.error is not None:
            raise self._failure()
        if self._state.closing or self._task.done():
            raise StorageError("the database writer is closed")

    async def _run(self) -> None:
        try:
            while True:
                batch = [await self._queue.get()]
                while len(batch) < self._max_batch:
                    try:
                        batch.append(self._queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                ops: list[WriteOp] = [
                    item for item in batch if not isinstance(item, (_Barrier, _Stop))
                ]
                if ops:
                    await asyncio.to_thread(self._apply, ops)
                self._resolve(batch)
                if self._state.error is not None or any(isinstance(i, _Stop) for i in batch):
                    return
        except BaseException as exc:  # including cancellation: never leave waiters hanging
            if self._state.error is None:
                self._state.error = exc
            raise
        finally:
            self._state.closing = True
            self._fail_remaining()

    def _resolve(self, batch: list[Any]) -> None:
        for item in batch:
            if isinstance(item, _Barrier) and not item.future.done():
                if self._state.error is None:
                    item.future.set_result(None)
                else:
                    item.future.set_exception(self._failure())

    def _fail_remaining(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            if isinstance(item, _Barrier):
                if not item.future.done():
                    item.future.set_exception(self._failure())
            elif not isinstance(item, _Stop):
                self._state.dropped += 1

    def _apply(self, ops: list[WriteOp]) -> None:
        """One transaction per batch; on failure, retry op by op so only the bad op is lost."""
        try:
            with self._engine.begin() as conn:
                for op in ops:
                    op(conn)
            return
        except Exception as exc:
            if len(ops) == 1:
                self._state.error = self._state.error or exc
                return
        for op in ops:
            try:
                with self._engine.begin() as conn:
                    op(conn)
            except Exception as exc:
                self._state.error = self._state.error or exc
