from __future__ import annotations

import pytest

from brao.budget.pricing import Pricing, Usage
from brao.config.pricing import PricingFile

PRICES = PricingFile.model_validate(
    {
        "version": "0.1",
        "currency": "USD",
        "models": {
            "anthropic/model-a": {
                "input_per_mtok": 3.0,
                "output_per_mtok": 15.0,
                "cache_read_per_mtok": 0.3,
                "cache_write_per_mtok": 3.75,
                "source": "https://example.com/pricing",
                "checked": "2026-11-09",
            },
            "openai/model-b": {
                "input_per_mtok": 1.0,
                "output_per_mtok": 4.0,
                "source": "https://example.com/pricing",
                "checked": "2026-11-09",
            },
        },
        "tools": {
            "anthropic_web_search": {
                "per_1k": 10.0,
                "source": "https://example.com",
                "checked": "2026-11-09",
            }
        },
        "search_apis": {
            "brave": {"per_1k": 5.0, "source": "https://example.com", "checked": "2026-11-09"}
        },
    }
)


def test_token_costs() -> None:
    usage = Usage(
        "llm",
        "anthropic",
        "anthropic/model-a",
        input_tokens=1_000_000,
        output_tokens=200_000,
        cache_read_tokens=500_000,
        cache_write_tokens=100_000,
    )
    assert Pricing(PRICES).cost(usage) == pytest.approx(3.0 + 3.0 + 0.15 + 0.375)


def test_unit_costs() -> None:
    pricing = Pricing(PRICES)
    assert pricing.cost(
        Usage("tool", "anthropic", "anthropic_web_search", units=5)
    ) == pytest.approx(0.05)
    assert pricing.cost(Usage("search_api", "brave", "brave", units=200)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "usage",
    [
        Usage("llm", "google", "gemini/unknown", input_tokens=10),
        Usage("tool", "openai", "openai_web_search", units=1),
        Usage("search_api", "serp", "google_serp", units=1),
        Usage(
            "llm", "openai", "openai/model-b", input_tokens=10, cache_read_tokens=5
        ),  # no cache price
    ],
)
def test_missing_prices_are_never_guessed(usage: Usage) -> None:
    assert Pricing(PRICES).cost(usage) is None


def test_pricing_hash_is_stable() -> None:
    assert Pricing(PRICES).hash == Pricing(PricingFile.model_validate(PRICES.model_dump())).hash


def test_long_context_rates_apply_above_the_threshold() -> None:
    data = PRICES.model_dump(mode="json")
    data["models"]["anthropic/model-a"]["long_context"] = {
        "above_tokens": 200_000,
        "input_per_mtok": 6.0,
        "output_per_mtok": 22.5,
        "cache_read_per_mtok": 0.6,
        "cache_write_per_mtok": 7.5,
    }
    pricing = Pricing(PricingFile.model_validate(data))
    short = Usage(
        "llm", "anthropic", "anthropic/model-a", input_tokens=100_000, output_tokens=1_000
    )
    long = Usage(
        "llm",
        "anthropic",
        "anthropic/model-a",
        input_tokens=150_000,
        cache_read_tokens=100_000,
        output_tokens=1_000,
    )
    assert pricing.cost(short) == pytest.approx(0.3 + 0.015)
    assert pricing.cost(long) == pytest.approx(0.9 + 0.06 + 0.0225)


def test_problems_lists_missing_and_expired_prices() -> None:
    import datetime as dt

    prices = PricingFile.model_validate(
        PRICES.model_dump(mode="json")
        | {
            "tools": {
                "anthropic_web_search": {
                    "per_1k": 10.0,
                    "source": "https://example.com",
                    "checked": "2026-11-09",
                    "valid_until": "2026-12-31",
                }
            }
        }
    )
    pricing = Pricing(prices)
    items = [
        ("llm", "anthropic/model-a"),
        ("tool", "anthropic_web_search"),
        ("tool", "anthropic_web_search"),  # listed once
        ("llm", "gemini/unknown"),
        ("search_api", "brave"),
    ]
    assert pricing.problems(items, today=dt.date(2026, 12, 31)) == [
        "models.gemini/unknown: no price"
    ]
    assert pricing.problems(items, today=dt.date(2027, 1, 1)) == [
        "tools.anthropic_web_search: price valid until 2026-12-31; update it from https://example.com",
        "models.gemini/unknown: no price",
    ]


def test_models_need_a_cache_read_price() -> None:
    """Providers cache prompts on their own: without a cache-read rate those calls are unpriced."""
    import datetime as dt

    pricing = Pricing(PRICES)  # openai/model-b has no cache rates
    assert pricing.problems([("llm", "openai/model-b")], today=dt.date(2026, 11, 9)) == [
        "models.openai/model-b: no cache_read_per_mtok"
    ]
