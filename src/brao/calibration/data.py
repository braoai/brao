"""Shortlists of valid runs, as matched vendor ids (METRICS §0, §13).

Valid runs: completed, with a shortlist from extraction.
Failed or refused runs and failed extractions are excluded and counted; so are planned runs that
never finished (e.g. stopped by the budget). Only the runs of the given plan are read, so runs
left over from an earlier configuration of the same phase never mix in. Names are matched post hoc
with the current registry; unknown names become `other:<normalized>` (excluded from supports,
share reported). Each shortlist is deduplicated and cut to `k` by rank after matching.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from sqlalchemy import Engine, select

from brao.storage import schema as t
from brao.vendors.match import VendorMatcher

Shortlist = tuple[str, ...]


@dataclass
class HarnessRuns:
    """Valid runs of one provider × harness, per intent, plus what was excluded."""

    runs: dict[str, list[Shortlist]] = field(default_factory=dict)  # intent -> S_r per run
    failed_runs: int = 0  # status failed (errors): excluded
    refused: int = 0  # the model declined: excluded
    failed_extraction: int = 0  # extraction failed: excluded
    missing: int = 0  # planned but never finished (pending, running or not started)
    slots: int = 0  # shortlist slots of valid runs
    unknown_slots: int = 0  # slots holding other:* names

    @property
    def valid(self) -> int:
        return sum(len(r) for r in self.runs.values())


def load_runs(
    engine: Engine,
    matcher: VendorMatcher,
    *,
    experiment: str,
    phase: str,
    harness: str,
    k: int,
    providers: Sequence[str] | None = None,
    planned: Mapping[str, str] | None = None,
    extraction_revision: str | None = None,
) -> dict[str, HarnessRuns]:
    """Per provider: the valid runs' shortlists of one experiment phase and harness.

    `planned` (run key -> provider) restricts the result to those runs and counts the missing ones.
    """
    runs, ranks = t.runs, t.shortlists
    query = select(
        runs.c.run_key,
        runs.c.provider,
        runs.c.intent_id,
        runs.c.status,
        runs.c.extraction,
        runs.c.answer_blob,
        runs.c.attempt,
    ).where(runs.c.experiment == experiment, runs.c.phase == phase, runs.c.harness == harness)
    if providers is not None:
        query = query.where(runs.c.provider.in_(list(providers)))
    names: dict[str, list[str]] = defaultdict(list)
    with engine.connect() as conn:
        rows = conn.execute(query.order_by(runs.c.run_key)).all()
        listed = conn.execute(
            select(ranks.c.run_key, ranks.c.raw_name)
            .join(runs, ranks.c.run_key == runs.c.run_key)
            .where(
                runs.c.experiment == experiment, runs.c.phase == phase, runs.c.harness == harness
            )
            .order_by(ranks.c.run_key, ranks.c.rank)
        ).all()
    for run_key, raw_name in listed:
        names[run_key].append(raw_name)
    result: dict[str, HarnessRuns] = defaultdict(HarnessRuns)
    revised = {}
    if extraction_revision is not None:
        from brao.answer.revisions import revision_rows

        revised = revision_rows(engine, extraction_revision)
    seen: set[str] = set()
    for row in rows:
        if planned is not None and row.run_key not in planned:
            continue
        seen.add(row.run_key)
        found = result[row.provider]
        if row.status == "failed":
            found.failed_runs += 1
            continue
        if row.status != "done":
            found.missing += 1  # pending or interrupted: not a run yet
            continue
        if row.extraction == "refused":
            found.refused += 1
            continue
        if extraction_revision is not None:
            replacement = revised.get(row.run_key)
            if (
                not replacement
                or replacement["status"] != "done"
                or replacement["answer_blob"] != row.answer_blob
                or replacement["run_attempt"] != row.attempt
            ):
                found.failed_extraction += 1
                continue
            raw_names = replacement["names"]
        elif row.extraction != "extractor":
            found.failed_extraction += 1
            continue
        else:
            raw_names = names[row.run_key]
        shortlist = matched_shortlist(raw_names, matcher, k)
        found.slots += len(shortlist)
        found.unknown_slots += sum(v.startswith("other:") for v in shortlist)
        found.runs.setdefault(row.intent_id, []).append(shortlist)
    for key, provider in (planned or {}).items():
        if key not in seen:
            result[provider].missing += 1
    return dict(result)


def matched_shortlist(raw_names: list[str], matcher: VendorMatcher, k: int) -> Shortlist:
    ids: list[str] = []
    for name in raw_names:
        vendor = matcher.match_name(name).vendor_id
        if vendor not in ids:
            ids.append(vendor)
    return tuple(ids[:k])
