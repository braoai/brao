"""Assigned scenario strata for paired native replays and page experiments."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import fsum
from typing import Any

from brao.errors import ConfigError

Record = dict[str, Any]


@dataclass(frozen=True)
class ScenarioPool:
    names: tuple[str, ...]
    weighting: str | None = "equal"

    def __post_init__(self) -> None:
        if not self.names or len(set(self.names)) != len(self.names):
            raise ConfigError("select distinct assigned scenarios with --scenario")
        if self.weighting not in (None, "equal", "repeats"):
            raise ConfigError("--weighting must be equal or repeats")

    @classmethod
    def from_design(cls, design: Record) -> ScenarioPool | None:
        names = design.get("scenarios")
        return cls(tuple(names), design.get("weighting")) if names else None

    def allocation(self, assignments: list[str]) -> dict[str, Record]:
        counts = Counter(assignments)
        if counts.keys() - set(self.names):
            raise ConfigError("pair assignment outside the frozen scenario pool")
        if self.weighting is None:
            return {name: {"assigned": counts[name]} for name in self.names}
        return {
            name: {
                "assigned": counts[name],
                "weight": 1 / len(self.names)
                if self.weighting == "equal"
                else counts[name] / len(assignments)
                if assignments
                else None,
            }
            for name in self.names
        }


def weighted_bounds(
    strata: dict[str, Record], estimates: dict[str, Record], key: str
) -> list[float] | None:
    if any(not estimates.get(name, {}).get(key) for name in strata):
        return None
    return [
        fsum(row["weight"] * estimates[name][key][j] for name, row in strata.items())
        for j in (0, 1)
    ]


def combine_changes(strata: dict[str, Record], changes: dict[str, Record]) -> Record:
    """Combine simultaneous stratum intervals, never raw outcomes across strata.

    Bonferroni across the planned scenarios gives simultaneous coverage even at
    a data-dependent stopping time when the inputs are confidence sequences.
    Nonnegative weights then project that rectangle onto the chosen contrast.
    """
    raw = ("pairs", "known", "matched", "both_yes", "both_no", "unknown", "gains", "losses")
    return {
        **{field: sum(change[field] for change in changes.values()) for field in raw},
        "difference_pp": fsum(
            row["weight"] * changes[name]["difference_pp"] for name, row in strata.items()
        )
        if all(changes.get(name, {}).get("difference_pp") is not None for name in strata)
        else None,
        **{
            key: weighted_bounds(strata, changes, key)
            for key in ("observed_difference_bounds_pp", "difference_interval_pp")
        },
    }
