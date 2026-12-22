"""Closing routes per assigned start in an order funnel."""

from __future__ import annotations

from math import fsum
from typing import Any

from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.levels import error_probability

Record = dict[str, Any]
CLOSINGS = ("named", "open", "skipped", "unknown")


def closing(row: Record) -> str:
    turn = row["turns"][-1]
    source = turn.get("sourceTurn")
    if (
        row["ending"] == "skipped"
        or turn["status"] == "skipped"
        or (source and source < len(row["turns"]))
    ):
        return "skipped"
    if turn["answered"] and source == len(row["turns"]) and row["ending"] in ("named", "open"):
        return str(row["ending"])
    return "unknown"


def final_cells(data: Record) -> list[Record]:
    """Sufficient statistics and anytime-valid limits for the standalone HTML and the CLI."""
    cells: list[Record] = [
        {
            "assigned": 0,
            "from_previous_reply": 0,
            "hits": dict.fromkeys(CLOSINGS, 0),
            "intervals": {},
        }
        for _ in data["orders"]
    ]
    for row in data["rows"]:
        cell = cells[row["order"]]
        cell["assigned"] += 1
        cell["hits"][closing(row)] += 1
        # The endpoint key may refer to an earlier substantive answer.
        step = row["turns"][-1]
        source = step.get("sourceTurn")
        if step["answered"] and source:
            cell["from_previous_reply"] += source < len(row["turns"])
    for level in data["levels"]:
        alpha = error_probability(level) / (len(cells) * len(CLOSINGS))
        for cell in cells:
            interval = {}
            for event, hits in cell["hits"].items():
                interval[event] = binary_interval_pct(hits, cell["assigned"], alpha) or [0.0, 100.0]
            cell["intervals"][f"{level:g}"] = interval
    return cells


def final_closings(
    cells: list[Record], left: list[int], right: list[int], level: float, planned: tuple[str, ...]
) -> list[Record]:
    """Compare assigned starts, subtracting shared order weights before projecting intervals."""
    groups = {"shared": left} if left == right else {"a": left, "b": right}
    totals = {side: sum(cells[i]["assigned"] for i in ids) for side, ids in groups.items()}
    weights = {}
    if len(groups) == 2 and all(totals.values()):
        a, b = set(left), set(right)
        weights = {
            i: (cells[i]["assigned"] / totals["a"] if i in a else 0)
            - (cells[i]["assigned"] / totals["b"] if i in b else 0)
            for i in a | b
        }

    def share(event: str) -> Record:
        row: Record = {}
        for side, ids in groups.items():
            hits = sum(cells[i]["hits"][event] for i in ids)
            n = totals[side]
            row[side] = {"count": hits, "assigned": n, "share_pct": 100 * hits / n if n else None}
        row["difference_pp"] = None
        if weights:
            limits = {i: cells[i]["intervals"][f"{level:g}"][event] for i in weights}
            row["difference_pp"] = {
                "estimate": row["a"]["share_pct"] - row["b"]["share_pct"],
                "interval": [
                    fsum(w * limits[i][end if w >= 0 else 1 - end] for i, w in weights.items())
                    for end in (0, 1)
                ],
            }
        return row

    closings = []
    for kind in CLOSINGS:
        row = share(kind)
        if kind in planned or any(row[s]["count"] for s in groups):
            closings.append({"kind": kind, **row})
    return closings
