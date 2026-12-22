"""A killed process must not make a completed buyer answer runnable again."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest

from brao.answer.revisions import reextract
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from tests.runners.test_measure import JSON_ANSWER, Fakes, db_rows, measure

# Use os._exit, not an exception: finally blocks, writer.close and asyncio cleanup cannot
# accidentally save data that would have been lost on a real process interruption.
CRASH = """
import os
import sys
from pathlib import Path
from brao.llm.fake import FakeLLM
from brao.storage.ledger import RunHandle
from tests.runners.test_measure import Fakes, measure

class Crash(Fakes):
    def llm(self, model, env):
        if sys.argv[3] == 'during':
            return FakeLLM(lambda _: os._exit(17))
        return super().llm(model, env)

original = RunHandle.finish
async def finish(self, *args, **kwargs):
    if sys.argv[3] == 'after' and kwargs['extraction'] == 'extractor':
        os._exit(17)
    return await original(self, *args, **kwargs)
RunHandle.finish = finish
measure(Path(sys.argv[1]), Crash(), providers=[sys.argv[2]], intent_ids=['g000'], repeats=1)
"""


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
@pytest.mark.parametrize("when", ["during", "after"])
def test_killed_extraction_keeps_answer_costs_and_skips_buyer_on_resume(
    study: Path, provider: str, when: str
) -> None:
    child = subprocess.run(
        [sys.executable, "-c", CRASH, str(study), provider, when],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert child.returncode == 17, child.stderr
    (saved,) = db_rows(study, t.runs)
    assert (saved.status, saved.extraction, saved.attempt) == ("done", "failed", 1)
    blobs = BlobStore.local(study.parents[2] / "runs" / "blobs")
    assert blobs.get(saved.answer_blob).decode() == JSON_ANSWER
    assert db_rows(study, t.shortlists) == []
    citations = db_rows(study, t.citations)
    assert len(citations) == 2
    (event,) = [e for e in db_rows(study, t.events) if e.name == "bb.run"]
    assert json.loads(blobs.get(event.attributes["raw_blob"]))[0]["text"] == JSON_ANSWER
    costs = db_rows(study, t.costs)
    buyer_costs = [c for c in costs if c.provider == provider and c.kind != "estimate"]
    assert buyer_costs
    assert all(c.usd is not None for c in costs)
    reservations = [c for c in costs if c.kind == "estimate"]
    if when == "during":
        assert len(reservations) == 1
        assert reservations[0].usd > 0
        assert reservations[0].item.startswith("pending:")
    else:
        assert reservations == []
        assert any(c.kind == "llm" and c.provider != provider for c in costs)

    fresh = Fakes()
    resumed = measure(study, fresh, providers=[provider], intent_ids=["g000"], repeats=1)
    assert resumed.todo == 0
    assert fresh.boxes == {}
    assert fresh.extractors == {}
    assert "saved answers with failed extraction" in "\n".join(resumed.lines)
    assert db_rows(study, t.runs) == [saved]
    assert db_rows(study, t.costs) == costs

    # Repair is explicit and versioned: it uses the saved train answer, never the buyer.
    repair = Fakes()
    report = asyncio.run(
        reextract(
            study,
            phase="main",
            providers=[provider],
            llm_factory=repair.llm,
            today=dt.date(2026, 11, 9),
            echo=lambda _: None,
        )
    )
    assert report.done == 1
    assert repair.boxes == {}
    assert db_rows(study, t.runs) == [saved]
    assert db_rows(study, t.citations) == citations
    assert [c for c in db_rows(study, t.costs) if c.cost_id in {r.cost_id for r in costs}] == costs


def test_postprocessing_error_keeps_the_checkpoint(study: Path, monkeypatch: pytest.MonkeyPatch):
    from brao.storage.ledger import RunHandle

    original = RunHandle.finish

    async def broken(self, *args, **kwargs):
        if kwargs["extraction"] == "extractor":
            raise ValueError("postprocessing failed")
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(RunHandle, "finish", broken)
    result = measure(study, Fakes(), providers=["openai"], intent_ids=["g000"], repeats=1)
    assert result.done == {"openai": 1}
    assert result.extraction == {"failed": 1}
    (saved,) = db_rows(study, t.runs)
    assert (saved.status, saved.extraction, saved.attempt) == ("done", "failed", 1)
    assert saved.answer_blob is not None
