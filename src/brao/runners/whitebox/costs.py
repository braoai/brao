"""Per-call durable reservations for a sequential white-box collection process."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

from brao.budget.guard import Caps, Spent
from brao.budget.pricing import Pricing, Usage
from brao.config.pricing import TokenPrice
from brao.errors import BudgetCapReached, ConfigError, ProviderCapReached
from brao.storage.ledger import RunHandle

T = TypeVar("T")


def llm_reserve(pricing: Pricing, model: str, text: str, output_tokens: int) -> float:
    """A conservative token prior, not an API guarantee. No tokenizer network downloads.

    UTF-8 bytes plus message/tool framing bound ordinary text tokenization conservatively. Actual
    usage replaces the reserve when known; cache writes use the highest configured input rate.
    """
    price = pricing.entry("llm", model)
    if not isinstance(price, TokenPrice):
        raise ConfigError(f"no token price for {model}")
    n_input = len(text.encode("utf-8")) + 2048
    rates = (
        price.long_context
        if price.long_context and n_input > price.long_context.above_tokens
        else price
    )
    rate_in = max(rates.input_per_mtok, rates.cache_write_per_mtok or 0)
    return (n_input * rate_in + output_tokens * rates.output_per_mtok) / 1_000_000


class CallBudget:
    def __init__(self, caps: Caps, already: Spent) -> None:
        self.caps, self.total = caps, already.total
        self.providers = dict(already.by_provider)
        self.session = 0.0
        self.unknown = 0

    def ensure(self, provider: str, estimate: float) -> None:
        for label, cap, committed in (
            ("budget.usd_total", self.caps.total, self.total),
            ("invocation cap", self.caps.session, self.session),
        ):
            if committed + estimate > cap + 1e-12:
                raise BudgetCapReached(
                    f"{label} ${cap:.4f}: next call needs ~${estimate:.4f}, ${committed:.4f} booked"
                )
        if (
            self.caps.per_provider is not None
            and self.providers.get(provider, 0) + estimate > self.caps.per_provider + 1e-12
        ):
            raise ProviderCapReached(f"provider cap reached for {provider}", provider)

    async def call(
        self,
        handle: RunHandle,
        estimate: float,
        item: str,
        invoke: Callable[[], Awaitable[T]],
        usage: Callable[[T], Sequence[Usage]],
    ) -> T:
        provider = handle.spec.provider
        self.ensure(provider, estimate)
        reservation = await handle.reserve_cost(estimate, item)
        self._add(provider, estimate)
        try:
            result = await invoke()
        except Exception as exc:
            records = getattr(exc, "usage", ())
            await self._settle(
                handle,
                reservation,
                estimate,
                records,
                known=bool(records) and not getattr(exc, "cost_unknown", False),
            )
            raise
        records = usage(result)
        await self._settle(
            handle,
            reservation,
            estimate,
            records,
            known=bool(records) and not getattr(result, "cost_unknown", False),
        )
        return result

    def _add(self, provider: str, usd: float) -> None:
        self.total += usd
        self.session += usd
        self.providers[provider] = self.providers.get(provider, 0) + usd

    async def _settle(
        self,
        handle: RunHandle,
        reservation: int,
        estimate: float,
        usage: Sequence[Usage],
        *,
        known: bool,
    ) -> None:
        for record in usage:
            cost = await handle.cost(record)
            if cost is None:
                known = False
            else:
                self._add(handle.spec.provider, cost)
        if known:
            await handle.release_cost(reservation)
            self._add(handle.spec.provider, -estimate)
        else:
            self.unknown += 1
