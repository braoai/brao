from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine

from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import RunSpec


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    engine = open_engine(tmp_path / "runs" / "brao.db")
    yield engine
    engine.dispose()


@pytest.fixture
def blobs(tmp_path: Path) -> BlobStore:
    return BlobStore.local(tmp_path / "runs" / "blobs")


def make_spec(**overrides: object) -> RunSpec:
    fields: dict[str, object] = {
        "experiment": "analytics-calibration-v1",
        "phase": "main",
        "category": "analytics",
        "provider": "anthropic",
        "harness": "bb",
        "harness_hash": "h" * 64,
        "intent_id": "i001",
        "paraphrase_id": 0,
        "repeat_idx": 0,
    }
    fields.update(overrides)
    return RunSpec(**fields)  # type: ignore[arg-type]
