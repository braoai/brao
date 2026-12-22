"""Shortlist membership for the company under study."""

from collections.abc import Iterable, Mapping
from typing import Any


def hit_metrics(cutoffs: Iterable[int]) -> dict[str, int]:
    return {f"hits@{k}": k for k in cutoffs}


def shortlist_recommended(reply: Mapping[str, object]) -> bool | None:
    """A valid extracted shortlist records the seller's absence with an empty rank."""
    if "recommended" in reply:
        value = reply["recommended"]
        return value if isinstance(value, bool) else None
    return reply.get("rank") is not None if reply.get("extracted") else None


def seller_metrics(
    seller: str, ids: tuple[str, ...] | None, grade: dict[str, Any] | None
) -> dict[str, Any]:
    """Some replies have trustworthy seller evidence but no usable full shortlist."""
    if grade is not None:
        return grade
    rank = ids.index(seller) + 1 if ids and seller in ids else None
    return {"recommended": rank is not None if ids is not None else None, "rank": rank}


def rank_hit(recommended: bool | None, rank: object, k: int, bounds: object = None) -> bool | None:
    if recommended is False:
        return False
    if recommended is True and type(rank) is int and rank > 0:
        return rank <= k
    if recommended is True and isinstance(bounds, list) and len(bounds) == 2:
        lo, hi = bounds
        if type(lo) is int and type(hi) is int and 0 < lo <= hi:
            return True if hi <= k else False if lo > k else None
    return None


def grade_details(reply: Mapping[str, Any]) -> dict[str, Any]:
    """Carry partial evidence across compact report and replay projections."""
    details = {
        key: reply[key]
        for key in (
            "rank_bounds",
            "rank_issue",
            "competitor_issue",
            "mention_issue",
            "reviewed_metrics",
        )
        if key in reply
    }
    evidence = reply.get("mention_evidence")
    if evidence and ("entities" in evidence or evidence.get("entities_missing")):
        details["mention_evidence"] = evidence
    return details


def answer_hit(reply: Mapping[str, object], k: int) -> bool | None:
    # A reviewer may resolve a cutoff without seeing an exact ordinal rank.
    reviewed = reply.get("reviewed_metrics")
    if isinstance(reviewed, dict) and isinstance(value := reviewed.get(f"hits@{k}"), bool):
        return value
    return rank_hit(shortlist_recommended(reply), reply.get("rank"), k, reply.get("rank_bounds"))
