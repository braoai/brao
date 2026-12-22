from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest
from sqlalchemy import Connection, Engine, inspect, text, update

from brao.storage.db import StorageError, open_engine
from brao.storage.schema import SCHEMA_VERSION, metadata, schema_info


def test_wal_mode_busy_timeout_and_foreign_keys(engine: Engine) -> None:
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert conn.execute(text("PRAGMA busy_timeout")).scalar() == 30_000
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1


def test_schema_version_is_recorded(engine: Engine) -> None:
    with engine.connect() as conn:
        assert conn.execute(text("SELECT version FROM schema_info")).scalar() == SCHEMA_VERSION


@pytest.mark.parametrize("version", [SCHEMA_VERSION - 1, SCHEMA_VERSION + 1])
@pytest.mark.parametrize("read_only", [False, True])
def test_unsupported_schema_is_refused_without_changes(
    engine: Engine, tmp_path: Path, version: int, read_only: bool
) -> None:
    path = tmp_path / "runs" / "brao.db"
    with engine.begin() as conn:
        conn.execute(update(schema_info).values(version=version))
    engine.dispose()
    before = path.read_bytes()
    with pytest.raises(StorageError, match=f"schema version {version}"):
        open_engine(path, read_only=read_only)
    assert path.read_bytes() == before


def test_unversioned_database_is_not_initialized(tmp_path: Path) -> None:
    path = tmp_path / "foreign.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE unrelated (id INTEGER)")
    conn.close()
    before = path.read_bytes()
    with pytest.raises(StorageError, match="schema version"):
        open_engine(path)
    assert path.read_bytes() == before


def test_simultaneous_openers_create_one_complete_schema(tmp_path: Path) -> None:
    path = tmp_path / "study.db"
    ready = Barrier(4)

    def initialize() -> tuple[list[str], str]:
        ready.wait()
        db = open_engine(path)
        try:
            with db.connect() as conn:
                created = conn.execute(text("SELECT created_at FROM schema_info")).scalar_one()
                return inspect(conn).get_table_names(), created
        finally:
            db.dispose()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(initialize) for _ in range(4)]
    first, *rest = [r.result() for r in results]
    assert set(first[0]) == metadata.tables.keys()
    assert all(r == first for r in rest)


def test_interrupted_initialization_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "study.db"

    def interrupt(conn: Connection, *, checkfirst: bool) -> None:
        schema_info.create(conn, checkfirst=checkfirst)
        raise RuntimeError("interrupted during schema creation")

    with monkeypatch.context() as patch:
        patch.setattr(metadata, "create_all", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            open_engine(path)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM sqlite_schema").fetchone() == (0,)
    initialized = open_engine(path)
    try:
        assert set(inspect(initialized).get_table_names()) == metadata.tables.keys()
    finally:
        initialized.dispose()


def test_readers_are_not_blocked_by_an_open_write(engine: Engine, tmp_path: Path) -> None:
    path = tmp_path / "runs" / "brao.db"
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute(
        "INSERT INTO experiments (name, kind, category, created_at) "
        "VALUES ('x', 'calibration', 'analytics', 'now')"
    )
    reader = sqlite3.connect(path, timeout=0.1)
    assert reader.execute("SELECT count(*) FROM experiments").fetchone() == (
        0,
    )  # WAL: old snapshot
    writer.execute("COMMIT")
    assert reader.execute("SELECT count(*) FROM experiments").fetchone() == (1,)
    reader.close()
    writer.close()
