"""Serializable next-stage cost estimates; reporting never authorizes a paid run."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CostLine:
    runs: int | None
    usd_per_run: float | None
    source: str
    usd: float | None


@dataclass
class CostForecast:
    experiment: str
    phase: str
    planned_runs: int | None
    estimated_runs: int | None
    providers: dict[str, CostLine]
    total_usd: float | None
    basis: str  # remaining plan | full plan
    notes: list[str] = field(default_factory=list)


def format_cost_forecast(forecast: CostForecast) -> list[str]:
    lines = [
        f"next stage: {forecast.phase} (black box; {forecast.basis}): "
        f"{forecast.estimated_runs if forecast.estimated_runs is not None else 'unknown'} runs "
        f"estimated of {forecast.planned_runs if forecast.planned_runs is not None else 'unknown'} "
        "planned"
    ]
    for provider, row in forecast.providers.items():
        cost = f"${row.usd:.2f}" if row.usd is not None else "unknown"
        rate = f"~${row.usd_per_run:.3f}" if row.usd_per_run is not None else "unknown cost"
        runs = str(row.runs) if row.runs is not None else "unknown"
        lines.append(f"  {provider}: {runs} runs × {rate} ({row.source}) = {cost}")
    total = f"~${forecast.total_usd:.2f}" if forecast.total_usd is not None else "unknown"
    lines.append(f"  total: {total}; estimate only, next stage not started")
    lines.extend(f"  note: {note}" for note in forecast.notes)
    return lines
