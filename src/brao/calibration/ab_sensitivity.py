"""Sensitivity of a page A/B contrast to an assumed change in simulation bias."""

from __future__ import annotations

from math import isfinite
from typing import Any

from brao.errors import ConfigError


def effect_sensitivity(
    panel: dict[str, Any],
    metric: str,
    turn: str = "final",
    *,
    bias_change_pp: float = 0.0,
    target_pp: float = 0.0,
) -> dict[str, Any] | None:
    """Shift a saved paired contrast and find the bias changes that meet a target.

    Adapt the difference of bias functions in Dahabreh et al., section 2.3
    (doi:10.1002/sim.9550). Here bias is graybox minus native on a given page
    version. The unobserved change in that bias, B minus A, is a scenario
    assumption. Agreement on A cannot estimate it.
    """
    design = panel["design"]
    if design["comparison_kind"] != "ab":
        raise ConfigError("sensitivity requires the original versus edited page contrast")
    if not isfinite(bias_change_pp) or abs(bias_change_pp) > 200:
        raise ConfigError("the change in bias must be between -200 and 200 percentage points")
    if not isfinite(target_pp) or abs(target_pp) > 100:
        raise ConfigError("the target must be between -100 and 100 percentage points")

    # Preserve the trial's stopping rule. A fixed study may also store interim
    # exploratory intervals, which must not become a final threshold.
    if design.get("primary", {}).get("method") == "fixed" and not panel.get("fixed_score"):
        return None
    series = panel["turns"] if metric == "recommended" else panel["metric_turns"].get(metric)
    if not series or turn not in series:
        raise ConfigError("choose a saved A/B metric and turn")
    # Use the saved (possibly scenario-weighted) contrast. Recounting raw pairs
    # here would change the estimand and mishandle shared unknown outcomes.
    change = series[turn]["variant_vs_original"]
    bounds = change.get("observed_difference_bounds_pp")
    interval = change.get("difference_interval_pp")
    if not change.get("pairs") or bounds is None or interval is None:
        return None

    estimate = change["difference_pp"]

    def shift(values: list[float], amount: float) -> list[float]:
        return [v - amount for v in values]

    # Expose an incompatible assumption rather than silently predicting a
    # change larger than 100 percentage points. Keep the two thresholds even
    # when only the conditional estimate is outside the probability scale.
    def feasible(values: list[float]) -> list[float] | None:
        low, high = shift(values, bias_change_pp)
        return [max(-100.0, low), min(100.0, high)] if low <= 100 and high >= -100 else None

    adjusted = estimate - bias_change_pp if estimate is not None else None
    return {
        "bias_change_pp": bias_change_pp,
        "target_pp": target_pp,
        "conditional_effect_pp": adjusted
        if adjusted is not None and abs(adjusted) <= 100
        else None,
        "conditional_bounds_pp": feasible(bounds),
        "conditional_interval_pp": feasible(interval),
        "bias_change_at_target_pp": estimate - target_pp if estimate is not None else None,
        "bias_change_at_target_bounds_pp": shift(bounds, target_pp),
        "bias_change_at_interval_limits_pp": shift(interval, target_pp),
    }


def attach_sensitivity(panel: dict[str, Any]) -> None:
    """Expose zero-effect thresholds and a labelled example on the saved final contrast."""
    for section in (panel, *panel.get("by_scenario", {}).values()):
        # A scenario inherits the pool's fixed-sample completion flag but uses
        # its own simultaneous interval. Do not copy the pooled sensitivity.
        local = {**panel, **section}
        series = {"recommended": local["turns"], **local.get("metric_turns", {})}
        for metric, turns in series.items():
            if metric not in ("recommended", "mentioned") and not metric.startswith("hits@"):
                continue
            if not (row := turns.get("final")) or "variant_vs_original" not in row:
                continue
            row.pop("sensitivity", None)
            # The opening slider position is illustrative. It is independent
            # of the planned precision, the Agreement margin and the A gap.
            bounds = row["variant_vs_original"].get("observed_difference_bounds_pp")
            delta = -10 if bounds and bounds[1] < 0 else 10
            if result := effect_sensitivity(local, metric, bias_change_pp=delta):
                row["sensitivity"] = {
                    "assumption": "change_in_graybox_minus_native_bias_pp",
                    "target_pp": result["target_pp"],
                    "bias_change_at_target_pp": result["bias_change_at_target_pp"],
                    "bias_change_at_target_bounds_pp": result["bias_change_at_target_bounds_pp"],
                    "bias_change_at_interval_limits_pp": result[
                        "bias_change_at_interval_limits_pp"
                    ],
                    "example": {
                        k: v
                        for k, v in result.items()
                        if k == "bias_change_pp" or k.startswith("conditional_")
                    },
                }
