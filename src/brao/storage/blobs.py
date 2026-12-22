"""Content-addressed blob store: sha256 of the stored bytes, sharded dirs, gzip, atomic writes.

The backend is a small protocol so a remote filesystem (fsspec) can replace the local one later.
Every blob, whatever its media type or encoding, passes through `redact_bytes`: values of our secret
env vars never reach disk, while third-party content otherwise stays byte-for-byte as received
(credential-shaped examples on a docs page included).
"""

from __future__ import annotations

import gzip
import hashlib
import os
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from brao.redact import redact_bytes


class BlobBackend(Protocol):
    def read_bytes(self, path: str) -> bytes: ...

    def write_bytes_atomic(self, path: str, data: bytes) -> None: ...

    def exists(self, path: str) -> bool: ...


class LocalBackend:
    def __init__(self, root: Path) -> None:
        self.root = root

    def read_bytes(self, path: str) -> bytes:
        return (self.root / path).read_bytes()

    def write_bytes_atomic(self, path: str, data: bytes) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def exists(self, path: str) -> bool:
        return (self.root / path).exists()


@dataclass(frozen=True, slots=True)
class BlobRef:
    sha256: str
    size: int
    media_type: str


class BlobStore:
    def __init__(self, backend: BlobBackend) -> None:
        self.backend = backend

    @classmethod
    def local(cls, root: Path) -> BlobStore:
        return cls(LocalBackend(root))

    @staticmethod
    def relpath(sha256: str) -> str:
        return f"{sha256[:2]}/{sha256[2:4]}/{sha256}.gz"

    def put(self, data: bytes | str, media_type: str) -> BlobRef:
        """Store `data` once; returns its reference (the same bytes always give the same hash)."""
        if isinstance(data, str):
            data = data.encode("utf-8")
        data = redact_bytes(data)
        media_type = media_type.strip().lower()
        sha = hashlib.sha256(data).hexdigest()
        path = self.relpath(sha)
        if not self.backend.exists(path):
            self.backend.write_bytes_atomic(path, gzip.compress(data, compresslevel=6, mtime=0))
        return BlobRef(sha, len(data), media_type)

    def get(self, sha256: str) -> bytes:
        return gzip.decompress(self.backend.read_bytes(self.relpath(sha256)))

    def available_text(self, sha256: str | None) -> str | None:
        """Read saved evidence for reports, preserving an unknown outcome if it was lost."""
        if not sha256:
            return None
        try:
            return self.get(sha256).decode()
        except (FileNotFoundError, gzip.BadGzipFile, zlib.error, EOFError, UnicodeDecodeError):
            return None

    def exists(self, sha256: str) -> bool:
        return self.backend.exists(self.relpath(sha256))
