from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from brao.calibration.web_activity import analyze_activity
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger
from tests.storage.conftest import make_spec


def test_only_current_plan_and_latest_attempt_with_unknown_denominator(tmp_path: Path) -> None:
    engine = open_engine(tmp_path / "runs.db")
    blobs = BlobStore.local(tmp_path / "blobs")
    first = make_spec(experiment="exp", phase="smoke", repeat_idx=0)
    failed = make_spec(experiment="exp", phase="smoke", repeat_idx=1)
    missing = make_spec(experiment="exp", phase="smoke", repeat_idx=2)
    stale = make_spec(experiment="exp", phase="smoke", repeat_idx=3)
    corrupt = make_spec(experiment="exp", phase="smoke", repeat_idx=4)

    async def record() -> None:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "exp", kind="calibration", category="analytics", config_hash="c" * 64, snapshot={}
            )
            await ledger.plan([first, failed, stale, corrupt])
            # This historical attempt searched; its final retry did not.
            for spec, searched in [(first, True), (first, False), (stale, True)]:
                h = await ledger.start(spec)
                content = (
                    [
                        {
                            "type": "server_tool_use",
                            "name": "web_search",
                            "input": {"query": "analytics"},
                        }
                    ]
                    if searched
                    else []
                )
                sha = await h.blob(json.dumps([{"content": content}]), "application/json")
                await h.event("bb.run", raw_blob=sha)
                await h.finish([], extraction="extractor")
            h = await ledger.start(failed)
            await h.fail("API timeout")
            h = await ledger.start(corrupt)
            await h.event("bb.run", raw_blob="0" * 64)
            await h.finish([], extraction="extractor")

    asyncio.run(record())
    report = analyze_activity(engine, blobs, [first, failed, missing, corrupt])
    engine.dispose()
    (group,) = report.groups
    assert (group.planned, group.observed, group.unknown, group.searched) == (4, 1, 3, 0)
    assert group.search_fraction == 0
    assert group.statuses == {"done": 2, "failed": 1, "not_started": 1}
    assert report.runs[-1].unavailable_reason == "unreadable_raw_response"
    assert len(json.loads(report.to_json())["runs"]) == 4


def test_stage_reports_resume_without_new_requests_and_offline_cli_needs_no_keys(
    study: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.runners.test_measure import Fakes, measure

    fakes = Fakes()
    summary = measure(study, fakes, phase="smoke", split="train", limit=1, repeats=2)
    assert summary.web_activity is not None
    out = study.parents[2] / "runs/analytics/calibration/smoke_web_activity.json"
    assert out.is_file()
    original = out.read_text()
    again = Fakes()
    measure(study, again, phase="smoke", split="train", limit=1, repeats=2)
    assert not again.boxes
    assert out.read_text() == original
    for key in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key)
    report = json.loads(out.read_text())
    assert len(report["runs"]) == 4
    assert len(report["groups"]) == 2
    assert sum(g["planned"] for g in report["groups"]) == 4
    # Fake raw responses have no provider metadata; do not silently classify them as no-search.
    assert all(g["search_fraction"] is None for g in report["groups"])


def test_execution_mode_changes_cost_estimation_scope(study: Path) -> None:
    from tests.runners.conftest import edit
    from tests.runners.test_measure import Fakes, measure

    measure(study, Fakes(), phase="smoke", split="train", limit=1, repeats=2)
    before = measure(study, Fakes(), phase="pilot", split="train", repeats=6, dry_run=True)
    assert all(e.source.startswith("measured") for e in before.estimate.values())
    edit(
        study.parent / "providers.yml",
        "page_reading: true",
        "page_reading: true, tool_execution: direct",
    )
    after = measure(study, Fakes(), phase="pilot", split="train", repeats=6, dry_run=True)
    assert after.estimate["anthropic"].source == "prior"
    assert after.estimate["openai"].source.startswith("measured")


@pytest.mark.parametrize("extraction_crashes", [False, True])
def test_response_with_tool_errors_is_observed_even_if_extraction_crashes(
    study: Path, monkeypatch: pytest.MonkeyPatch, extraction_crashes: bool
) -> None:
    from brao.runners.blackbox.base import BlackBoxResult
    from brao.runners.blackbox.fake import FakeBlackBox
    from tests.runners.test_measure import Fakes, measure

    original = FakeBlackBox.run

    async def with_errors(
        self: FakeBlackBox, prompt: str, *, location: str | None
    ) -> BlackBoxResult:
        result = await original(self, prompt, location=location)
        result.raw = [
            {
                "content": [
                    {
                        "type": "server_tool_use",
                        "name": "web_search",
                        "input": {"query": "analytics"},
                    },
                    {
                        "type": "web_search_tool_result",
                        "content": {"error_code": "max_uses_exceeded"},
                    },
                ]
            }
        ]
        return result

    async def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("extractor crashed after the agent answered")

    monkeypatch.setattr(FakeBlackBox, "run", with_errors)
    if extraction_crashes:
        monkeypatch.setattr("brao.runners.blackbox.measure.extract", crash)
    summary = measure(
        study, Fakes(), phase="smoke", split="train", limit=1, repeats=2, providers=["anthropic"]
    )
    assert summary.web_activity is not None
    (group,) = summary.web_activity.groups
    assert (group.observed, group.searched, group.with_tool_errors) == (2, 2, 2)
    assert group.tool_errors == {"web_search:max_uses_exceeded": 2}
    assert group.statuses == {"done": 2}
    if extraction_crashes:
        assert summary.extraction == {"failed": 2}
        assert summary.cost_unknown == 2
    assert group.with_answer_citations == 0
