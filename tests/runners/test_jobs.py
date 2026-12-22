from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from brao.config.hashing import Harness
from brao.errors import ConfigError
from brao.runners.jobs import (
    plan_jobs,
    search_location,
    select_intents,
)
from brao.runners.study import load_study


@pytest.mark.parametrize("harness", ["bb", "wb", "replay"])
def test_query_whitespace_and_braces_are_preserved(study: Path, harness: Harness) -> None:
    loaded = load_study(study)
    query = '  Analytics with EU hosting?\nOur config uses {"region": "EU"}.\n'
    intent = replace(loaded.intents[0], texts=[query])
    jobs = plan_jobs(
        loaded,
        harness=harness,
        phase="smoke",
        providers=["anthropic"],
        intents=[intent],
        repeats=2,
    )
    assert [job.prompt for job in jobs] == [query, query]


def test_plan_sends_exact_buyer_text_with_paraphrases_and_locations(study: Path) -> None:
    loaded = load_study(study)
    intents = select_intents(loaded.intents, split="train")
    assert [i.id for i in intents] == ["g000", "g001", "g002", "g003"]
    jobs = plan_jobs(
        loaded,
        harness="bb",
        phase="pilot",
        providers=["anthropic", "openai"],
        intents=intents,
        repeats=10,
    )
    assert len(jobs) == 4 * 10 * 2
    assert len({j.spec.run_key for j in jobs}) == len(jobs)
    # round-robin: the first 8 jobs are repeat 0 of every intent and provider
    assert {(j.spec.repeat_idx, j.spec.intent_id) for j in jobs[:8]} == {(0, i.id) for i in intents}
    for job in jobs:
        assert job.spec.paraphrase_id == job.spec.repeat_idx % 3
        intent = next(i for i in intents if i.id == job.spec.intent_id)
        assert job.prompt == intent.texts[job.spec.paraphrase_id]
    # US -> US, UK -> GB, EU -> DE, no region -> default_location (US)
    assert {j.spec.intent_id: j.location for j in jobs} == {
        "g000": "US",
        "g001": "GB",
        "g002": "DE",
        "g003": "US",
    }
    again = plan_jobs(
        loaded,
        harness="bb",
        phase="pilot",
        providers=["anthropic", "openai"],
        intents=intents,
        repeats=10,
    )
    assert [j.spec.run_key for j in again] == [j.spec.run_key for j in jobs]


def test_phases_and_harnesses_never_share_keys(study: Path) -> None:
    loaded = load_study(study)
    intents = loaded.intents[:1]

    def keys(**kw: str) -> set[str]:
        args = {"harness": "bb", "phase": "main"} | kw
        jobs = plan_jobs(
            loaded,
            providers=["anthropic"],
            intents=intents,
            repeats=2,
            **args,  # type: ignore[arg-type]
        )
        return {j.spec.run_key for j in jobs}

    assert not keys() & keys(phase="pilot")
    assert not keys() & keys(harness="wb")


def test_provider_repeat_counts_keep_existing_keys_and_balance_paraphrases(study: Path) -> None:
    loaded = load_study(study)
    providers = ["anthropic", "openai"]
    args = {"harness": "bb", "phase": "main", "providers": providers, "intents": loaded.intents}
    original = plan_jobs(loaded, repeats=3, **args)
    extended = plan_jobs(loaded, repeats={"anthropic": 3, "openai": 9}, **args)
    assert {j.spec.run_key for j in original} <= {j.spec.run_key for j in extended}
    assert Counter(j.spec.provider for j in extended) == {
        "anthropic": 18,
        "openai": 54,
    }
    counts = Counter((j.spec.provider, j.spec.intent_id, j.spec.paraphrase_id) for j in extended)
    for (provider, _, _), count in counts.items():
        assert count == {"anthropic": 1, "openai": 3}[provider]


def test_select_intents(study: Path) -> None:
    intents = load_study(study).intents
    assert [i.id for i in select_intents(intents, split="holdout")] == ["g004", "g005"]
    assert [i.id for i in select_intents(intents, ids=["g003", "g001"])] == ["g001", "g003"]
    sample = select_intents(intents, split="train", limit=2, seed=42)
    assert len(sample) == 2
    assert sample == select_intents(intents, split="train", limit=2, seed=42)
    with pytest.raises(ConfigError, match="g004"):
        select_intents(intents, split="train", ids=["g004"])


def test_location_without_mapping(study: Path) -> None:
    web = load_study(study).cal.web
    assert search_location(web, {"region": "APAC"}) == "US"  # unmapped: default
    no_default = web.model_copy(update={"default_location": None})
    assert search_location(no_default, {}) is None
