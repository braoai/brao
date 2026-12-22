"""A continued API call can bill tokens and searches in the same response."""

from types import SimpleNamespace

import pytest
from sqlalchemy import select

from brao.budget.pricing import Usage
from brao.storage import schema as t
from brao.storage.db import StorageError
from brao.storage.ledger import Ledger
from tests.storage.conftest import make_spec


@pytest.mark.asyncio
@pytest.mark.parametrize("price", [0.1, None])
async def test_settlement_checks_the_owner_and_keeps_unpriced_reservations(engine, blobs, price):
    spec = make_spec()
    rates = {"assistant": 0.05, "search": price}
    pricing = SimpleNamespace(cost=lambda entry: rates[entry.item], hash="a" * 64)
    usage = [Usage("llm", "anthropic", "assistant"), Usage("tool", "anthropic", "search", units=2)]

    def charges():
        with engine.connect() as conn:
            return conn.execute(
                select(t.costs.c.item, t.costs.c.usd).order_by(t.costs.c.cost_id)
            ).all()

    async with Ledger(engine, blobs, pricing) as ledger:
        await ledger.register_experiment(
            spec.experiment,
            kind="calibration",
            category="analytics",
            config_hash="c" * 64,
            snapshot={},
        )
        await ledger.plan([spec])
        first = await ledger.start(spec)
        cost_id = await first.reserve_cost(0.3, "buyer:claude")
        second = await ledger.start(spec)
        with pytest.raises(StorageError, match="reservation"):
            await second.settle_cost(cost_id, usage)
        pending = [("pending:buyer:claude", 0.3)]
        assert charges() == pending
        total, priced = await first.settle_cost(cost_id, usage)
        assert total == pytest.approx(0.05 + (price or 0))
        assert priced == (price is not None)
        expected = ([] if priced else pending) + [("assistant", 0.05), ("search", price)]
        assert charges() == expected
        if priced:
            with pytest.raises(StorageError, match="reservation"):
                await first.settle_cost(cost_id, usage)
            assert charges() == expected
