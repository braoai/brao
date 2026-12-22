"""Read-only precision planning for a new paired study from a separate pilot."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from brao.calibration.levels import error_probability
from brao.calibration.paired_score import projected_pairs, sufficient_pairs
from brao.errors import ConfigError


@dataclass(frozen=True)
class PairedPilot:
    kind: str
    changes: dict[str, dict[str, Any]]
    price: float | None

    @classmethod
    def read(
        cls,
        panel: dict[str, Any],
        provider: str | None,
        scenarios: list[str] | None,
        turn: str,
        metric: str,
    ) -> PairedPilot:
        design = panel["design"]
        kind = design["comparison_kind"]
        if kind not in {"ab", "agreement"}:
            raise ConfigError("choose a page A/B or Agreement report")
        if provider and provider != design.get("provider", "openai"):
            raise ConfigError("--provider must match the paired report")
        # Pooled counts cannot estimate the correlation in any one scenario.
        parts = panel.get("by_scenario") or {design["scenario"]: panel}
        if scenarios and not set(scenarios).issubset(parts):
            raise ConfigError("choose --scenario from the saved report: " + ", ".join(parts))
        contrast = "variant_vs_original" if kind == "ab" else "original_vs_native"
        changes = {}
        for name, part in parts.items():
            if scenarios and name not in scenarios:
                continue
            series = (
                part["turns"]
                if metric == "recommended"
                else part.get("metric_turns", {}).get(metric)
            )
            if not series or turn not in series:
                raise ConfigError(f"no saved {metric} comparison for {name} at turn {turn}")
            changes[name] = series[turn][contrast]
        price = None
        if len(parts) == 1 and panel.get("pairs") and panel.get("spent_usd"):
            price = panel["spent_usd"] / panel["pairs"]
        return cls(kind, changes, price)

    def describe(
        self,
        metric: str,
        turn: str,
        confidence: float,
        width_pp: float,
        budget: float | None,
        echo: Callable[[str], None],
    ) -> None:
        family = len(self.changes)
        alpha = error_probability(confidence) / family
        upper = sufficient_pairs(alpha, width_pp)
        contrast = "B minus A" if self.kind == "ab" else "graybox minus native"
        echo(
            f"Fresh fixed sample · {contrast} · {metric} at {turn} · "
            f"{confidence:g}% paired Newcombe interval · target ±{width_pp:g} pp."
        )
        if family > 1:
            echo(
                f"Bonferroni across {family} scenarios. Check each planned allocation in --dry-run."
            )
        for name, change in self.changes.items():
            n = projected_pairs(change, alpha, width_pp)
            echo(
                f"{name} · Pilot pairs {change['pairs']} · Gains {change['gains']} · "
                f"Losses {change['losses']} · Unknown {change['unknown']}."
            )
            if n is None:
                echo("Pilot projection unavailable. Check for missing pairs or unknown outcomes.")
            else:
                echo(f"At the pilot proportions, approximately {n} fresh pairs for {name}.")
            echo(f"Conservative target for {name} · {upper} fully scored pairs.")
            if self.price and self.price > 0 and math.isfinite(self.price):
                cost = f" (~${n * self.price:.2f} for {n} pairs)" if n else ""
                echo(f"Observed pilot spend per pair ${self.price:.4f}{cost}.")
                if budget is not None:
                    echo(
                        f"At that price, ${budget:g} would cover {int(budget / self.price)} pairs."
                    )
                echo("New native dialogues, retries and verification costs can change this price.")
            elif budget is not None:
                echo(
                    "No separate price for this scenario. Preview collection costs with --dry-run."
                )
        echo(
            "The projection assumes the same outcome proportions. A small pilot can miss rare "
            "outcomes. Choose a fresh total with --pairs and preview costs before collecting."
        )
