"""Cost of one usage record under a pricing file."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from brao.config.hashing import canonical_json, sha256_hex
from brao.config.pricing import PricingFile, TokenPrice, TokenRates, UnitPrice

UsageKind = Literal["llm", "tool", "search_api", "estimate"]  # estimate: booked, not measured


@dataclass(frozen=True, slots=True)
class Usage:
    """What ONE API call consumed. `item` is a model (LiteLLM name), a tool or a search API name.

    Token fields are disjoint: `input_tokens` counts only uncached prompt tokens;
    `cache_read_tokens` and `cache_write_tokens` count the cached ones. Providers that report cached
    tokens inside the prompt total (e.g. as "prompt tokens" with a "cached" subset) must be
    normalised by the runner before recording, or cached tokens would be charged twice.
    """

    kind: UsageKind
    provider: str
    item: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    units: int = 0  # tool calls or API requests


class Pricing:
    def __init__(self, prices: PricingFile) -> None:
        self.prices = prices
        self.hash = sha256_hex(canonical_json(prices.model_dump(mode="json")))

    def cost(self, usage: Usage) -> float | None:
        """USD, or None when the item has no price (never guessed)."""
        if usage.kind == "llm":
            price = self.prices.models.get(usage.item)
            if price is None:
                return None
            rates: TokenRates = price
            prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
            if price.long_context is not None and prompt > price.long_context.above_tokens:
                rates = price.long_context
            cache_read = rates.cache_read_per_mtok
            cache_write = rates.cache_write_per_mtok
            if (usage.cache_read_tokens and cache_read is None) or (
                usage.cache_write_tokens and cache_write is None
            ):
                return None
            total = (
                usage.input_tokens * rates.input_per_mtok
                + usage.output_tokens * rates.output_per_mtok
                + usage.cache_read_tokens * (cache_read or 0.0)
                + usage.cache_write_tokens * (cache_write or 0.0)
            )
            return total / 1_000_000
        if usage.kind == "estimate":
            return None  # booked amounts carry their own usd (Ledger.record_cost)
        table = self.prices.tools if usage.kind == "tool" else self.prices.search_apis
        unit = table.get(usage.item)
        return None if unit is None else usage.units * unit.per_1k / 1000

    def entry(self, kind: UsageKind, item: str) -> TokenPrice | UnitPrice | None:
        if kind == "llm":
            return self.prices.models.get(item)
        if kind == "estimate":
            return None
        return (self.prices.tools if kind == "tool" else self.prices.search_apis).get(item)

    def problems(self, items: Iterable[tuple[UsageKind, str]], *, today: dt.date) -> list[str]:
        """Why a live stage using these items cannot be priced: missing or expired entries."""
        found: list[str] = []
        sections = {"llm": "models", "tool": "tools", "search_api": "search_apis"}
        for kind, item in dict.fromkeys(items):
            section = sections.get(kind)
            if section is None:
                continue
            price = self.entry(kind, item)
            if price is None:
                found.append(f"{section}.{item}: no price")
            elif isinstance(price, TokenPrice) and price.cache_read_per_mtok is None:
                # providers cache prompts on their own: an unpriced cache read is an unknown cost
                found.append(f"{section}.{item}: no cache_read_per_mtok")
            elif price.valid_until is not None and today > price.valid_until:
                found.append(
                    f"{section}.{item}: price valid until {price.valid_until}; update it from "
                    f"{price.source}"
                )
        return found
