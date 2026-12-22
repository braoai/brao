from __future__ import annotations

import asyncio
from pathlib import Path

from brao.calibration.data import load_runs
from brao.config.entities import EntitiesFile
from brao.config.loader import validate_path
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger
from brao.vendors.match import VendorMatcher
from tests.conftest import EXAMPLES
from tests.storage.conftest import make_spec


def matcher() -> VendorMatcher:
    report = validate_path(EXAMPLES / "entities.yml")
    model = report.files[report.path].model
    assert isinstance(model, EntitiesFile)
    return VendorMatcher(model.registry)


def test_valid_runs_matched_deduplicated_and_cut_to_k(tmp_path: Path) -> None:
    engine = open_engine(tmp_path / "brao.db")

    async def record() -> None:
        async with Ledger(engine, BlobStore.local(tmp_path / "blobs")) as ledger:
            await ledger.register_experiment(
                "exp", kind="calibration", category="analytics", config_hash="c" * 64, snapshot={}
            )
            specs = [make_spec(experiment="exp", phase="pilot", repeat_idx=r) for r in range(5)]
            specs.append(make_spec(experiment="exp", phase="smoke", repeat_idx=0))
            specs.append(make_spec(experiment="exp", phase="pilot", provider="openai"))
            await ledger.plan(specs)
            outcomes = [
                (
                    [
                        "Splunk Enterprise Security",
                        "Splunk ES",
                        "Acme Analytics",
                        "Elastic Security",
                    ],
                    "extractor",
                ),
                (["Microsoft Sentinel"], "extractor"),
                ([], "failed"),  # extraction failed: excluded
                None,  # the run failed: excluded
                ([], "extractor"),  # a valid empty shortlist
                (["Microsoft Sentinel"], "extractor"),  # smoke phase: not loaded
                (["Elastic Security"], "extractor"),  # another provider
            ]
            for spec, outcome in zip(specs, outcomes, strict=True):
                handle = await ledger.start(spec)
                if outcome is None:
                    await handle.fail("API error")
                else:
                    await handle.finish(outcome[0], extraction=outcome[1])

    asyncio.run(record())
    runs = load_runs(engine, matcher(), experiment="exp", phase="pilot", harness="bb", k=3)
    engine.dispose()
    anthropic = runs["anthropic"]
    assert sorted(anthropic.runs["i001"]) == sorted(
        [("splunk_es", "other:acme analytics", "elastic_security"), ("microsoft_sentinel",), ()]
    )
    assert (anthropic.failed_runs, anthropic.failed_extraction, anthropic.valid) == (1, 1, 3)
    assert (anthropic.slots, anthropic.unknown_slots) == (4, 1)
    assert runs["openai"].runs == {"i001": [("elastic_security",)]}


def test_cut_to_k_after_matching_and_only_planned_runs(tmp_path: Path) -> None:
    """Aliases merge after matching (METRICS §0): the k slots go to distinct vendors."""
    engine = open_engine(tmp_path / "brao.db")
    planned = make_spec(experiment="exp", phase="pilot", repeat_idx=0)
    refused = make_spec(experiment="exp", phase="pilot", repeat_idx=1)
    leftover = make_spec(experiment="exp", phase="pilot", repeat_idx=7)  # an older plan's run
    never_run = make_spec(experiment="exp", phase="pilot", repeat_idx=2)

    async def record() -> None:
        async with Ledger(engine, BlobStore.local(tmp_path / "blobs")) as ledger:
            await ledger.register_experiment(
                "exp", kind="calibration", category="analytics", config_hash="c" * 64, snapshot={}
            )
            await ledger.plan([planned, refused, leftover])
            names = ["Microsoft Sentinel", "Azure Sentinel", "Splunk ES", "Google SecOps"]
            for spec, outcome in (
                (planned, (names, "extractor")),
                (refused, ([], "refused")),
                (leftover, (["Splunk ES"], "extractor")),
            ):
                handle = await ledger.start(spec)
                await handle.finish(outcome[0], extraction=outcome[1])

    asyncio.run(record())
    plan = {s.run_key: s.provider for s in (planned, refused, never_run)}
    runs = load_runs(
        engine, matcher(), experiment="exp", phase="pilot", harness="bb", k=3, planned=plan
    )
    engine.dispose()
    found = runs["anthropic"]
    assert found.runs == {"i001": [("microsoft_sentinel", "splunk_es", "google_secops")]}
    assert (found.refused, found.missing, found.valid) == (1, 1, 1)
