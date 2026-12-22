"""Money rules for live stages.

- Before a run: a cost estimate is printed; above `budget.confirm_above_usd` the stage stops and
  asks for `--approve-usd N` (N ≥ the estimate); an estimate beyond the remaining budget refuses.
- During a run: every run reserves its expected cost before it starts (the estimate, or the most a
  finished run of this invocation cost, if higher), so concurrent runs cannot overshoot together;
  nothing new starts once a cap would be crossed: the study total (`usd_total`, including
  everything already spent by the experiment), the per-provider cap, and the invocation cap
  (`--approve-usd`, or `confirm_above_usd` when nothing was approved). Until a provider's first
  run has finished, its runs go one at a time (the measurement loop), so a wrong estimate is seen
  before several runs are in flight. A run in flight cannot be priced in advance: a cap can be
  passed by what the runs in flight cost beyond their reservations.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field

from sqlalchemy import ColumnElement, Connection, Engine, func, select, true

from brao.errors import BudgetCapReached, ProviderCapReached
from brao.storage import schema as t
from brao.storage.db import read_connection


@dataclass
class Spent:
    total: float = 0.0
    by_provider: dict[str, float] = field(default_factory=dict)
    unpriced: int = 0  # cost rows without a price (never expected: live stages need prices)


def spent(engine: Engine | Connection, experiment: str) -> Spent:
    """What an experiment has spent so far (every attempt, failed ones included)."""
    with read_connection(engine) as conn:
        total, unpriced = conn.execute(
            select(
                func.coalesce(func.sum(t.costs.c.usd), 0.0),
                func.count().filter(t.costs.c.usd.is_(None)),
            ).where(t.costs.c.experiment == experiment)
        ).one()
        rows = conn.execute(
            select(t.runs.c.provider, func.coalesce(func.sum(t.costs.c.usd), 0.0))
            .join(t.runs, t.costs.c.run_key == t.runs.c.run_key)
            .where(t.costs.c.experiment == experiment)
            .group_by(t.runs.c.provider)
        ).all()
    return Spent(float(total), {p: float(usd) for p, usd in rows}, int(unpriced))


def collection_cost_rows() -> ColumnElement[bool]:
    """Costs of producing and initially scoring buyer replies, excluding later revisions."""
    return ~t.costs.c.cost_id.in_(select(t.extraction_costs.c.cost_id))


def mean_run_usd(
    engine: Engine | Connection,
    provider: str,
    harness: str,
    model: str,
    *,
    harness_hash: str | None = None,
    experiment: str | None = None,
    phase: str | tuple[str, ...] | None = None,
    extracted_only: bool = False,
) -> tuple[float, int]:
    """Mean cost of completed runs of one provider, harness and model across all experiments
    (all attempts of each run), and how many runs it is based on."""
    with read_connection(engine) as conn:
        original_cost = collection_cost_rows()
        runs_of_model = (
            select(t.costs.c.run_key).where(
                t.costs.c.kind == "llm",
                t.costs.c.item == model,
                original_cost,
            )
        ).scalar_subquery()
        per_run = (
            select(func.sum(t.costs.c.usd).label("usd"))
            .join(t.runs, t.costs.c.run_key == t.runs.c.run_key)
            .where(
                original_cost,
                t.runs.c.provider == provider,
                t.runs.c.harness == harness,
                t.runs.c.status == "done",
                t.runs.c.experiment == experiment if experiment else true(),
                t.runs.c.phase.in_((phase,) if isinstance(phase, str) else phase)
                if phase
                else true(),
                t.runs.c.extraction == "extractor" if extracted_only else true(),
                t.runs.c.harness_hash == harness_hash if harness_hash is not None else true(),
                t.runs.c.run_key.in_(runs_of_model),
            )
            .group_by(t.costs.c.run_key)
            .having(func.count(t.costs.c.usd) == func.count())  # every cost row priced
            .having(
                func.count().filter(t.costs.c.kind == "estimate") == 0 if extracted_only else true()
            )  # retained reserves are not measured prices
            .subquery()
        )
        mean, n = conn.execute(select(func.avg(per_run.c.usd), func.count())).one()
    return (float(mean or 0.0), int(n))


@dataclass(frozen=True)
class Caps:
    total: float  # budget.usd_total, for the whole experiment
    per_provider: float | None  # budget.usd_per_provider
    session: float  # what this invocation may spend: --approve-usd, else confirm_above_usd


class BudgetGuard:
    def __init__(self, caps: Caps, already: Spent, reserve: Mapping[str, float]) -> None:
        self.caps = caps
        self.initial_total = self.total = already.total
        self.by_provider: dict[str, float] = defaultdict(float, already.by_provider)
        self.reserve = dict(reserve)
        self._held: dict[str, float] = defaultdict(float)
        self._observed: dict[str, list[float]] = defaultdict(list)

    def expected(self, provider: str) -> float:
        """One run's reservation: the estimate, or the costliest finished run if higher."""
        return max([self.reserve[provider], *self._observed[provider]])

    def observed(self, provider: str) -> bool:
        return bool(self._observed[provider])

    def admit(self, provider: str) -> float:
        """Reserve one run's expected cost or raise BudgetCapReached; returns the reservation."""
        need = self.expected(provider)
        held = sum(self._held.values())
        self._check(
            provider, need, self.total + held, self.by_provider[provider] + self._held[provider]
        )
        self._held[provider] += need
        return need

    def check_request(self, provider: str, need: float, book: Spent) -> None:
        """The ledger includes in-flight calls and intermediate charges of unfinished runs."""
        if book.unpriced:
            raise BudgetCapReached("unpriced usage in the ledger")
        self._check(provider, need, book.total, book.by_provider.get(provider, 0.0))

    def _check(self, provider: str, need: float, total: float, provider_total: float) -> None:
        checks: list[tuple[str, float | None, float]] = [
            ("budget.usd_total", self.caps.total, total),
            ("the approved amount", self.caps.session, total - self.initial_total),
        ]
        for name, cap, committed in checks:
            if cap is not None and committed + need > cap + 1e-12:
                raise BudgetCapReached(
                    f"{name} ${cap:.2f} reached: ${committed:.2f} spent or in flight, next run "
                    f"needs ~${need:.2f}"
                )
        cap = self.caps.per_provider
        committed = provider_total
        if cap is not None and committed + need > cap + 1e-12:
            raise ProviderCapReached(
                f"budget.usd_per_provider ${cap:.2f} reached for {provider}: ${committed:.2f} "
                f"spent or in flight, next run needs ~${need:.2f}",
                provider,
            )

    def settle(self, provider: str, reserved: float, usd: float) -> None:
        """Release a reservation and book what the run actually cost."""
        self._held[provider] -= reserved
        self._observed[provider].append(usd)
        self.total += usd
        self.by_provider[provider] += usd
