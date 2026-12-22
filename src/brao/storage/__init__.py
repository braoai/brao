"""SQLite storage with a single async writer and content-addressed blobs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Engine

from brao.config.base import sqlite_path
from brao.config.briefs import BriefStudy
from brao.config.calibration import CalibrationConfig
from brao.config.check import CheckConfig
from brao.config.loader import LoadedConfig
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine


@dataclass(frozen=True)
class StoragePaths:
    db: Path
    blobs: Path


def storage_paths(config: LoadedConfig) -> StoragePaths:
    """Where a calibration or check config keeps its database and blobs."""
    model = config.model
    if not isinstance(model, (CalibrationConfig, CheckConfig, BriefStudy)):
        raise TypeError("storage is configured in calibration and check configs")
    return StoragePaths(
        db=config.resolve(sqlite_path(model.storage.url)),
        blobs=config.resolve(model.storage.blobs),
    )


def open_storage(config: LoadedConfig) -> tuple[Engine, BlobStore]:
    paths = storage_paths(config)
    return open_engine(paths.db), BlobStore.local(paths.blobs)


__all__ = ["StoragePaths", "open_storage", "storage_paths"]
