"""Agreement compares each assigned scenario with its own native reference."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from statistics import fmean
from typing import Any

from brao.calibration.paired_goal import verdict

Record = dict[str, Any]
PROTOCOL = "per-scenario-v1"
EQUIVALENT = "Equivalent within margin"
OUTSIDE = "Outside agreement margin"
PENDING = "Fixed sample pending"
UNKNOWN = "Inconclusive"
PRECISE = "Requested precision reached"


def absolute_errors(changes: dict[str, Record]) -> Record:
    """Descriptive errors. Never turn incomplete labels or an absent stratum into zero."""
    limits: dict[str, tuple[float, float]] = {}
    for name, row in changes.items():
        if bounds := row["observed_difference_bounds_pp"]:
            lo, hi = bounds
            limits[name] = (max(0.0, lo, -hi), max(abs(lo), abs(hi)))
    exact = {name: lo for name, (lo, hi) in limits.items() if lo == hi}
    complete = len(limits) == len(changes) and bool(changes)
    identified = complete and len(exact) == len(changes)
    max_bounds = [max(x[i] for x in limits.values()) for i in (0, 1)] if complete else None
    # A missing label can leave the mean uncertain while another scenario
    # already attains the largest possible error.
    largest = max_bounds[0] if max_bounds and max_bounds[0] == max_bounds[1] else None
    return {
        "scenarios": len(changes),
        "known_scenarios": len(exact),
        "mae_pp": fmean(exact.values()) if identified else None,
        "max_absolute_error_pp": largest,
        "worst_scenarios": [name for name, value in exact.items() if value == largest],
        "mae_bounds_pp": [fmean(x[i] for x in limits.values()) for i in (0, 1)]
        if complete
        else None,
        "max_absolute_error_bounds_pp": max_bounds,
    }


def decision_summary(changes: dict[str, Record], plan: Record, *, pending: bool = False) -> Record:
    """Report each decision with its simultaneous interval, including unresolved strata.

    One violation settles the all-scenarios claim. Continue collecting other
    scenarios for their individual decisions until each has a result or a cap.
    """

    def outcome(values: Record) -> str:
        if pending:
            return PENDING
        if values["difference_interval_pp"] is None:
            return UNKNOWN
        return verdict(plan, values)

    parts = {key: {**values, "decision": outcome(values)} for key, values in changes.items()}
    counts = Counter(p["decision"] for p in parts.values())
    if pending:
        decision = PENDING
    elif counts[OUTSIDE]:
        decision = OUTSIDE
    elif counts[UNKNOWN]:
        decision = UNKNOWN
    elif plan["goal"] == "equivalence":
        decision = EQUIVALENT
    else:
        decision = PRECISE if plan["half_width_pp"] is not None else "Interval estimate"
    return {
        **{field: sum(p[field] for p in parts.values()) for field in ("pairs", "known", "unknown")},
        **absolute_errors(changes),
        "by_scenario": parts,
        "decision_counts": dict(counts),
        "decision": decision,
        "unresolved_scenarios": [
            key for key, p in parts.items() if p["decision"] in (PENDING, UNKNOWN)
        ],
    }


def reference_scope(seeds: int, total: int) -> Record:
    return {
        "source": "native_report_and_new_starts" if total > seeds else "frozen_native_report",
        "matching": "identical_buyer_messages",
        "dialogues": total,
        "source_dialogues": seeds,
        "additional_dialogues": total - seeds,
    }


def native_matches(scripts: Sequence[tuple[Hashable, bool | None]]) -> Record:
    """Fraction of agreeing unordered pairs within identical buyer transcripts.

    See Artstein & Poesio, section on observed agreement. All pairs
    reuse the same dialogues, so their count is never an inferential sample size.
    """
    groups: dict[Hashable, Counter[bool]] = defaultdict(Counter)
    for script, event in scripts:
        if event is not None:
            groups[script][event] += 1
    known = sum(counts.total() for counts in groups.values())
    yes = no = combinations = singletons = 0
    for counts in groups.values():
        hits, misses = counts[True], counts[False]
        n = hits + misses
        singletons += n == 1
        yes += hits * (hits - 1) // 2
        no += misses * (misses - 1) // 2
        combinations += n * (n - 1) // 2
    return {
        "dialogues": len(scripts),
        "known": known,
        "unknown": len(scripts) - known,
        "singletons": singletons,
        "repeated_dialogues": known - singletons,
        "combinations": combinations,
        "matched": yes + no,
        "both_yes": yes,
        "both_no": no,
        "agreement_pct": 100 * (yes + no) / combinations if combinations else None,
        **({} if combinations else {"reason": "insufficient_identical_repeats"}),
    }


def matches(change: Record) -> Record:
    known = change["known"]
    return {
        **{
            k: change[k]
            for k in (
                "pairs",
                "known",
                "unknown",
                "matched",
                "both_yes",
                "both_no",
                "gains",
                "losses",
            )
        },
        "agreement_pct": 100 * change["matched"] / known if known else None,
    }


def resolve_assignment(names: list[str], previous: dict[int, str], active: set[str]) -> str:
    """Rotate through unfinished scenarios. A persisted assignment wins on retries."""
    if not previous:
        return next(key for key in names if key in active)
    start = names.index(previous[max(previous)]) + 1
    return next(key for key in (names[start:] + names[:start]) if key in active)
