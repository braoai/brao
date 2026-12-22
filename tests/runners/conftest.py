"""A calibration study on a copy of tests/fixtures/panel with a small frozen intents file."""

from __future__ import annotations

from pathlib import Path

import pytest

from brao.category.intents import Intent, record_frozen, write_jsonl


def make_intents(n_train: int = 4, n_holdout: int = 2) -> list[Intent]:
    regions = ["US", "UK", "EU", None]
    intents = []
    for i in range(n_train + n_holdout):
        region = regions[i % len(regions)]
        persona = {"role": "CISO", "company_size": "200-1,000 employees"}
        if region is not None:
            persona["region"] = region
        intents.append(
            Intent(
                id=f"g{i:03d}",
                source="generated",
                persona=persona,
                requirements=["small_team"],
                texts=[f"brief {i}", f"paraphrase {i}.1", f"paraphrase {i}.2"],
                split="train" if i < n_train else "holdout",
            )
        )
    return intents


def freeze(kit: Path, intents: list[Intent]) -> Path:
    # These manually reviewed fixture prompts specify their complete buyer wording.
    path = kit / "intents.jsonl"
    sha = write_jsonl(path, intents)
    record_frozen(kit / "panel.yml", "./intents.jsonl", sha)
    return kit / "panel.yml"


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, old
    path.write_text(text.replace(old, new))


@pytest.fixture
def study(kit: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """panel.yml of a study with 6 frozen intents (4 train, 2 holdout) and fake keys."""
    for env in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(env, "test-key-not-secret")
    edit(kit / "panel.yml", "pilot: {intents: 10,", "pilot: {intents: 2,")
    edit(kit / "panel.yml", "  repeats: {}  ", "  repeats: {bb: 20}  ")  # as after a pilot
    return freeze(kit, make_intents())
