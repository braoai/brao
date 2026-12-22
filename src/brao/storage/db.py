"""SQLite database: WAL mode, busy timeout, foreign keys, schema version check."""

from __future__ import annotations

import datetime as dt
import sqlite3
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from sqlalchemy import URL, Connection, Engine, create_engine, event, inspect, select
from sqlalchemy.exc import OperationalError

from brao import __version__
from brao.errors import BraoError
from brao.storage.schema import SCHEMA_VERSION, metadata, schema_info

BUSY_TIMEOUT_MS = 30_000


class StorageError(BraoError):
    pass


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="microseconds")


def _on_connect(dbapi_connection: Any, _record: Any) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


def read_connection(bind: Engine | Connection) -> AbstractContextManager[Connection]:
    """Reuse a caller's SQLite snapshot, or borrow a connection for an independent read."""
    return nullcontext(bind) if isinstance(bind, Connection) else bind.connect()


def open_engine(path: Path, *, read_only: bool = False) -> Engine:
    """Open the database at `path` and check its schema version.

    A new writable database gets the current schema. Existing databases must match it.
    """
    if read_only:
        if not path.is_file():
            raise StorageError(f"no database at {path}")

        def connect() -> sqlite3.Connection:
            return sqlite3.connect(
                f"{path.resolve().as_uri()}?mode=ro",
                uri=True,
                check_same_thread=False,
                timeout=BUSY_TIMEOUT_MS / 1000,
            )

        engine = create_engine("sqlite://", creator=connect)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            # URL.create: a '?' or '#' in the path is part of the file name, not a query string.
            URL.create("sqlite", database=str(path)),
            # The single writer runs statements from a worker thread (storage/writer.py).
            connect_args={"check_same_thread": False, "timeout": BUSY_TIMEOUT_MS / 1000},
        )
    event.listen(engine, "connect", _on_connect)
    try:
        with engine.connect() as conn:
            initialized = _current_schema(conn, path)
            if not initialized and read_only:
                raise StorageError(f"{path} has no BRAO schema")
            if not read_only:
                _enable_wal(conn)
                if not initialized:
                    _initialize(conn, path)
    except BaseException:
        engine.dispose()
        raise
    return engine


def _enable_wal(conn: Connection) -> None:
    # Concurrent switches from the default journal can return SQLITE_BUSY without waiting.
    deadline = time.monotonic() + BUSY_TIMEOUT_MS / 1000
    while True:
        try:
            conn.exec_driver_sql("PRAGMA journal_mode=WAL").close()
            return
        except OperationalError as exc:
            if getattr(exc.orig, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY:
                raise
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def _initialize(conn: Connection, path: Path) -> None:
    # Check again under the write lock in case another opener initialized the database.
    conn.exec_driver_sql("BEGIN IMMEDIATE")
    if not _current_schema(conn, path):
        metadata.create_all(conn, checkfirst=False)
        conn.execute(
            schema_info.insert().values(
                id=1, version=SCHEMA_VERSION, created_at=utc_now(), created_by=__version__
            )
        )
    conn.commit()


def _current_schema(conn: Connection, path: Path) -> bool:
    """Return False for an empty database. Reject unversioned or incomplete study data."""
    tables = set(inspect(conn).get_table_names())
    if not tables and not inspect(conn).get_view_names():
        return False
    version = (
        conn.scalar(select(schema_info.c.version).where(schema_info.c.id == 1))
        if schema_info.name in tables
        else None
    )
    if version != SCHEMA_VERSION:
        raise StorageError(f"{path} has schema version {version}. BRAO requires {SCHEMA_VERSION}.")
    if missing := metadata.tables.keys() - tables:
        raise StorageError(f"{path} is missing BRAO tables: {', '.join(sorted(missing))}")
    return True
