"""pricing.yaml: prices used by the cost ledger and forecasts.

Prices are entered by hand from the providers' official pricing pages, each with its source URL and
the date it was checked; nothing is fetched at run time. A missing price is not guessed: the ledger
records the usage with an unknown cost, and live stages refuse to run without prices (M3).
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import Field

from brao.config.base import HttpUrl, NonNegativeFloat, PositiveInt, StrictModel, Version


class TokenRates(StrictModel):
    """USD per million tokens. Cache writes: the default (shortest-lived) cache tier."""

    input_per_mtok: NonNegativeFloat
    output_per_mtok: NonNegativeFloat
    cache_read_per_mtok: NonNegativeFloat | None = None
    cache_write_per_mtok: NonNegativeFloat | None = None


class LongContextRates(TokenRates):
    """Rates for calls whose prompt (input + cache read + cache write) exceeds a threshold."""

    above_tokens: PositiveInt


class TokenPrice(TokenRates):
    # If the official page prices long prompts differently, fill `long_context`: otherwise those
    # calls would be priced at the base rates.
    long_context: LongContextRates | None = None
    source: HttpUrl
    checked: dt.date
    # Last day these rates apply, when the page announces a change: live stages refuse to run
    # after it until the entry is updated.
    valid_until: dt.date | None = None


class UnitPrice(StrictModel):
    """USD per 1000 units (tool calls such as native web searches, or search API requests)."""

    per_1k: NonNegativeFloat
    source: HttpUrl
    checked: dt.date
    valid_until: dt.date | None = None


class PricingFile(StrictModel):
    version: Version
    currency: Literal["USD"]
    models: dict[str, TokenPrice] = Field(default_factory=dict)  # LiteLLM model names
    tools: dict[str, UnitPrice] = Field(default_factory=dict)  # e.g. anthropic_web_search
    search_apis: dict[str, UnitPrice] = Field(default_factory=dict)  # brave, google_serp
