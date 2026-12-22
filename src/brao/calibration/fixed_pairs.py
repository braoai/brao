"""Run a fixed allocation without waiting for the slowest pair in each group."""

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

from brao.errors import ReservationDenied

Result = dict[str, Any] | None


async def collect_fixed_pairs(
    workers: int,
    admit: Callable[[set[int]], int | None],
    run: Callable[[int], Coroutine[Any, Any, Result]],
    checkpoint: Callable[[set[int]], Awaitable[None]],
) -> None:
    """Only the dispatcher assigns IDs. A worker owns every turn of its pair.

    An admission may be temporarily unaffordable while other requests hold funds.
    In that case wait for a completion and ask again. Never refill a stopped run.
    """
    active: dict[int, asyncio.Task[Result]] = {}
    completed = 0
    try:
        while True:
            while len(active) < workers:
                number = admit(set(active))
                if number is None:
                    break
                active[number] = asyncio.create_task(run(number))
            if not active:
                return
            if completed >= workers:
                await checkpoint(set(active))
                completed = 0

            done, _ = await asyncio.wait(active.values(), return_when=asyncio.FIRST_COMPLETED)
            # Inspect all simultaneous finishes before issuing another paid start.
            retry: list[int] = []
            stopped = False
            concurrent = len(active) > 1
            for number, task in list(active.items()):
                if task not in done:
                    continue
                del active[number]
                try:
                    if task.result() is None:
                        stopped = True
                    completed += 1
                except ReservationDenied:
                    if not concurrent:
                        raise
                    retry.append(number)
            if stopped or retry:
                # Only a pre-send denial can be retried automatically, once and
                # serially after siblings have settled their durable reservations.
                results = await asyncio.gather(*active.values(), return_exceptions=True)
                for number, result in zip(active, results, strict=True):
                    if isinstance(result, ReservationDenied):
                        retry.append(number)
                    elif isinstance(result, BaseException):
                        raise result
                    elif result is None:
                        stopped = True
                completed += len(active)
                active.clear()
                if stopped:
                    return
                for number in sorted(retry):
                    if await run(number) is None:
                        return
    except asyncio.CancelledError:
        for task in active.values():
            task.cancel()
        raise
    finally:
        # On an error, keep clients and the ledger open for already-paid siblings.
        if active:
            await asyncio.gather(*active.values(), return_exceptions=True)
