"""Which runs a calibration needs: provider × intent × repeat.

Everything that defines a run is fixed by the plan and deterministic (seeded), so a restart plans
the same run keys and skips completed runs:
- paraphrase: repeat r uses text r mod P of the intent (text 0 is the brief or the real query);
- all agent answers are freeform; the user message is exactly the frozen intent text;
- search location: the persona's region mapped through `web.locations`, else `default_location`.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from brao.category.intents import Intent
from brao.config.calibration import Web
from brao.config.hashing import Harness, harness_hash
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.storage.ledger import RunSpec


@dataclass(frozen=True)
class Job:
    spec: RunSpec
    prompt: str
    location: str | None  # ISO country requested for the search, None when none is configured

    requested_count: int | None = None
    mixed_length: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)


def search_location(web: Web, persona: dict[str, str]) -> str | None:
    region = persona.get("region")
    if region is not None and region in web.locations:
        return web.locations[region]
    return web.default_location


def select_intents(
    intents: Sequence[Intent],
    *,
    split: str | None = None,
    ids: Sequence[str] | None = None,
    limit: int | None = None,
    seed: int = 0,
) -> list[Intent]:
    """Intents of a split (None: all), optionally by id, optionally a seeded sample of `limit`."""
    pool = [i for i in intents if split is None or i.split == split]
    if ids is not None:
        known = {i.id for i in pool}
        unknown = [x for x in ids if x not in known]
        if unknown:
            raise ConfigError(f"unknown intent ids (or not in split {split}): {unknown}")
        wanted = set(ids)
        pool = [i for i in pool if i.id in wanted]
    if limit is not None and limit < len(pool):
        rng = random.Random(seed)
        chosen = {i.id for i in rng.sample(pool, limit)}
        pool = [i for i in pool if i.id in chosen]
    return pool


def plan_jobs(
    study: Study,
    *,
    harness: Harness,
    phase: str,
    providers: Sequence[str],
    intents: Sequence[Intent],
    repeats: int | Mapping[str, int],
    start_repeat: int = 0,
) -> list[Job]:
    """Runs in round-robin order (repeat, then intent, then provider), so a run stopped early by
    the budget still covers every intent and provider about equally. Every run sends the frozen
    buyer wording verbatim, including its preregistered requested length when present."""
    cal, cat = study.cal, study.cat
    hashes = {
        p: harness_hash(
            study.calibration,
            study.category,
            provider=p,
            harness=harness,
            intents_hash=study.intents_hash,
        )
        for p in providers
    }
    counts = {p: repeats if isinstance(repeats, int) else repeats[p] for p in providers}
    jobs: list[Job] = []
    for r in range(start_repeat, max(counts.values(), default=0)):
        for intent in intents:
            paraphrase = r % len(intent.texts)
            location = search_location(cal.web, intent.persona)
            for p in providers:
                if r >= counts[p]:
                    continue
                spec = RunSpec(
                    experiment=cal.experiment.name,
                    phase=phase,
                    category=cat.category.id,
                    provider=p,
                    harness=harness,
                    harness_hash=hashes[p],
                    intent_id=intent.id,
                    paraphrase_id=paraphrase,
                    repeat_idx=r,
                )
                ending = study.buyer_endings.get(intent.id)
                prompt = ending.question if ending else intent.texts[paraphrase]
                if prompt is None:
                    raise ConfigError(
                        "cannot send a comparison question with missing candidate evidence"
                    )
                jobs.append(
                    Job(
                        spec,
                        prompt,
                        location,
                        intent.requested_counts[paraphrase] if intent.requested_counts else None,
                        intent.requested_counts is not None,
                    )
                )
    return jobs
