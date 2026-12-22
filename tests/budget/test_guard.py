from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine

from brao.budget.guard import BudgetGuard, Caps, Spent, mean_run_usd, spent
from brao.budget.pricing import Pricing, Usage
from brao.config.pricing import PricingFile
from brao.errors import BudgetCapReached, ProviderCapReached
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger
from tests.storage.conftest import make_spec

PRICES = PricingFile.model_validate(
    {
        "version": "0.1",
        "currency": "USD",
        "models": {
            "anthropic/m": {
                "input_per_mtok": 1.0,
                "output_per_mtok": 0.0,
                "source": "https://example.com",
                "checked": "2026-11-09",
            }
        },
    }
)


def guard(
    total: float = 10,
    per_provider: float | None = None,
    session: float = 100,
    already: Spent | None = None,
) -> BudgetGuard:
    return BudgetGuard(
        Caps(total, per_provider, session), already or Spent(), {"anthropic": 1.0, "openai": 1.0}
    )


def test_reservations_stop_concurrent_runs_before_the_cap() -> None:
    g = guard(total=3)
    held = [g.admit("anthropic"), g.admit("openai"), g.admit("anthropic")]
    assert held == [1.0, 1.0, 1.0]
    with pytest.raises(BudgetCapReached, match=r"budget\.usd_total"):
        g.admit("openai")  # 3 in flight + 1 > 3
    g.settle("anthropic", 1.0, 0.0)
    assert g.admit("openai") == 1.0  # 0 spent + 2 in flight + 1 <= 3


def test_already_spent_session_and_provider_caps() -> None:
    with pytest.raises(BudgetCapReached, match="usd_total"):
        guard(total=10, already=Spent(total=9.5)).admit("anthropic")
    g = guard(session=1.5)
    g.settle("anthropic", g.admit("anthropic"), 1.0)
    with pytest.raises(BudgetCapReached, match="approved amount"):
        g.admit("openai")
    g = guard(per_provider=2, already=Spent(total=1.5, by_provider={"anthropic": 1.5}))
    with pytest.raises(
        ProviderCapReached, match=r"usd_per_provider \$2\.00 reached for anthropic"
    ) as hit:
        g.admit("anthropic")
    assert hit.value.provider == "anthropic"
    assert g.admit("openai") == 1.0  # the other provider goes on


def test_reservation_follows_the_costliest_observed_run() -> None:
    g = guard(total=20)
    assert not g.observed("anthropic")
    g.settle("anthropic", g.admit("anthropic"), 4.0)  # the estimate was 1.0
    assert g.observed("anthropic")
    assert g.expected("anthropic") == 4.0
    assert g.expected("openai") == 1.0
    g.settle("anthropic", g.admit("anthropic"), 0.5)
    assert g.expected("anthropic") == 4.0  # the max, not the mean
    for _ in range(3):
        g.admit("anthropic")  # 4.5 spent + 4 + 4 + 4 = 16.5 <= 20
    with pytest.raises(BudgetCapReached):
        g.admit("anthropic")


@pytest.fixture
def ledger_engine(tmp_path: Path) -> Iterator[Engine]:
    engine = open_engine(tmp_path / "brao.db")
    yield engine
    engine.dispose()


def test_spent_and_mean_run_cost_from_the_ledger(ledger_engine: Engine, tmp_path: Path) -> None:
    blobs = BlobStore.local(tmp_path / "blobs")

    async def record() -> None:
        async with Ledger(ledger_engine, blobs, Pricing(PRICES)) as ledger:
            await ledger.register_experiment(
                "analytics-calibration-v1",
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={"k": 1},
            )
            specs = [make_spec(repeat_idx=r) for r in range(3)]
            specs.append(make_spec(provider="openai", repeat_idx=0))
            await ledger.plan(specs)
            for spec, tokens in zip(specs, [1_000_000, 3_000_000, 500_000, 2_000_000], strict=True):
                handle = await ledger.start(spec)
                await handle.cost(Usage("llm", spec.provider, "anthropic/m", tokens))
                if spec.repeat_idx == 2:
                    await handle.fail("boom")  # failed runs count as spent, not in the mean
                else:
                    await handle.finish([], extraction="extractor")
            await ledger.record_cost(
                Usage("tool", "x", "unpriced_tool", units=1), experiment="analytics-calibration-v1"
            )

    asyncio.run(record())
    found = spent(ledger_engine, "analytics-calibration-v1")
    assert found.total == pytest.approx(6.5)
    assert found.by_provider == pytest.approx({"anthropic": 4.5, "openai": 2.0})
    assert found.unpriced == 1
    assert spent(ledger_engine, "other").total == 0.0
    mean, n = mean_run_usd(ledger_engine, "anthropic", "bb", "anthropic/m")
    assert (mean, n) == (pytest.approx(2.0), 2)
    assert mean_run_usd(ledger_engine, "anthropic", "bb", "anthropic/other") == (0.0, 0)
