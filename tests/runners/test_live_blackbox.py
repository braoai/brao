"""Live smoke test of the black-box runners (M3 acceptance): real APIs, real money.

Runs only with `pytest -m live` and API keys in the environment, e.g.
    uv run --env-file ~/.config/brao/secrets.env pytest -m live tests/runners/test_live_blackbox.py -s
Each provider: 1 hand-written intent × 2 freeform repeats with cross-provider extraction, capped at $1 by --approve-usd. Set BRAO_SMOKE_DIR to keep the
database for inspection; otherwise everything lives in a temporary directory.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

import pytest
from sqlalchemy import select

from brao.category.intents import Intent
from brao.runners.blackbox.measure import run_blackbox
from brao.storage import schema as t
from brao.storage.db import open_engine
from tests.conftest import FIXTURES, REPO_ROOT
from tests.runners.conftest import edit, freeze

BRIEF = (
    "We're a 400-person fintech in the US with a two-person security team and no 24/7 SOC. "
    "We need an analytics tool with vendor-maintained detections that is quick to onboard, supports our "
    "SOC 2 Type II audit, and stays under about $60k a year. Which analytics products would you "
    "recommend we look at?"
)
CAP_USD = 1.0


def smoke_study(root: Path) -> Path:
    """A copy of examples/ with one frozen intent and the study DB in root."""
    shutil.copytree(FIXTURES, root / "examples")
    shutil.copytree(REPO_ROOT / "docs", root / "docs")
    kit = root / "examples" / "panel"
    edit(kit / "panel.yml", "name: analytics-calibration-v1", "name: analytics-smoke")
    edit(kit / "panel.yml", "pilot: {intents: 10,", "pilot: {intents: 1,")
    intent = Intent(
        id="smoke001",
        source="generated",
        persona={"role": "CISO", "region": "US", "industry": "fintech"},
        requirements=["small_team"],
        texts=[BRIEF],
        split="train",
    )
    return freeze(kit, [intent])


@pytest.mark.live
@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_live_blackbox_smoke(provider: str, tmp_path: Path) -> None:
    keep = os.environ.get("BRAO_SMOKE_DIR")
    root = Path(keep) / provider if keep else tmp_path
    path = smoke_study(root)
    summary = asyncio.run(
        run_blackbox(path, phase="smoke", providers=[provider], repeats=2, approve_usd=CAP_USD)
    )
    assert summary.done[provider] == 2, summary
    assert summary.usd <= CAP_USD + 0.5  # one run in flight may pass its reservation
    engine = open_engine(root / "runs" / "brao.db", read_only=True)
    try:
        with engine.connect() as conn:
            runs = conn.execute(select(t.runs)).all()
            shortlists = conn.execute(select(t.shortlists)).all()
            citations = conn.execute(select(t.citations)).all()
    finally:
        engine.dispose()
    assert {r.extraction for r in runs} == {"extractor"}, [r.extraction for r in runs]
    assert {r.answer_format for r in runs} == {"freeform"}
    assert shortlists, "no vendor extracted"
    assert citations, "no citations recorded"
    print(f"\n{provider}: ${summary.usd:.3f}, models {sorted({r.model_version for r in runs})}")
    for r in runs:
        names = [s.raw_name for s in shortlists if s.run_key == r.run_key]
        cited = sum(c.run_key == r.run_key for c in citations)
        print(f"  {r.answer_format:8} {r.extraction:8} {names} ({cited} citations)")
