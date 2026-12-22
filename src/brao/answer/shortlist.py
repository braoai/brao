"""Read the post-response extractor's ranked names. Vendor matching and top-k scoring follow."""

from __future__ import annotations

from typing import Any

from brao.vendors.names import normalize_name


def shortlist_names(data: dict[str, Any] | None) -> list[str] | None:
    """Return all distinct names in rank order, or None for an unusable extractor response."""
    if data is None or not isinstance(data.get("shortlist"), list):
        return None
    entries: list[tuple[float, int, str]] = []
    for position, item in enumerate(data["shortlist"]):
        if isinstance(item, str):
            name, rank = item, position + 1
        elif isinstance(item, dict) and isinstance(item.get("vendor"), str):
            name, rank = item["vendor"], item.get("rank", position + 1)
        else:
            return None
        if not isinstance(rank, (int, float)) or isinstance(rank, bool):
            return None
        if name.strip():
            entries.append((rank, position, name.strip()))
    names: list[str] = []
    seen: set[str] = set()
    for _, _, name in sorted(entries):
        key = normalize_name(name)
        if key and key not in seen:
            seen.add(key)
            names.append(name)
    return names
