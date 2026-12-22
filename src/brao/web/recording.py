"""Immutable, occurrence-indexed web transcripts. Missing replay data never goes live.

An entry binds recording ID, tool-call position and exact request. The manifest must be sealed
before replay, so an interrupted recording cannot silently become a shorter successful run.
Payloads are private content-addressed blobs; only hashes/metadata belong in CLI reports.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import BraoError
from brao.storage.blobs import BlobStore
from brao.storage.db import utc_now
from brao.storage.ledger import clean

VERSION = "web-recording-v1"


class ReplayError(BraoError):
    pass


class RecordingStore:
    def __init__(self, root: Path, blobs: BlobStore) -> None:
        self.root, self.blobs = root, blobs

    def _dir(self, recording: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", recording):
            raise ReplayError("recording ID must be a SHA-256 hex digest")
        return self.root / recording

    def _write(self, path: Path, value: dict[str, Any]) -> None:
        """Publish atomically without replacing a previously committed entry."""
        raw = canonical_json(clean(value)).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".recording-")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temp, path)
            except FileExistsError as exc:
                if path.read_bytes() != raw:
                    raise ReplayError(
                        "recording entry already exists with different content"
                    ) from exc
        finally:
            Path(temp).unlink(missing_ok=True)

    def _read(self, path: Path) -> dict[str, Any]:
        try:
            data = json.loads(path.read_bytes())
            if not isinstance(data, dict):
                raise ValueError("expected object")
            return data
        except (OSError, ValueError) as exc:
            raise ReplayError(f"missing or unreadable recording file: {path.name}") from exc

    def start(self, recording: str, contract: dict[str, Any], *, source: dict[str, Any]) -> None:
        self._write(
            self._dir(recording) / "manifest.json",
            {
                "version": VERSION,
                "recording": recording,
                "contract": clean(contract),
                "source": clean(source),
                "created_at": utc_now(),
            },
        )

    def append(
        self,
        recording: str,
        position: int,
        request: dict[str, Any],
        payload: dict[str, Any],
        evidence: dict[str, Any],
    ) -> str:
        folder = self._dir(recording)
        if (folder / "complete.json").exists():
            raise ReplayError("cannot append to a sealed recording")
        self._read(folder / "manifest.json")
        if position < 0 or (position and not (folder / f"{position - 1:08d}.json").is_file()):
            raise ReplayError("recording positions must be contiguous")
        body = canonical_json(clean({"payload": payload, "evidence": evidence}))
        blob = self.blobs.put(body, "application/json").sha256
        entry = {
            "position": position,
            "request": clean(request),
            "request_hash": sha256_hex(canonical_json(clean(request))),
            "payload_blob": blob,
        }
        self._write(folder / f"{position:08d}.json", entry)
        return blob

    def seal(self, recording: str, count: int) -> None:
        if count < 0:
            raise ReplayError("negative recording length")
        folder = self._dir(recording)
        manifest = self._read(folder / "manifest.json")
        entries = [self._read(folder / f"{i:08d}.json") for i in range(count)]
        if (folder / f"{count:08d}.json").exists():
            raise ReplayError("recording has more entries than the declared count")
        self._write(
            folder / "complete.json",
            {
                "count": count,
                "manifest_hash": sha256_hex(canonical_json(manifest)),
                "entries_hash": sha256_hex(canonical_json(entries)),
            },
        )

    def inspect(self, recording: str, contract: dict[str, Any] | None = None) -> dict[str, Any]:
        folder = self._dir(recording)
        manifest = self._read(folder / "manifest.json")
        complete = self._read(folder / "complete.json")
        if manifest.get("version") != VERSION or manifest.get("recording") != recording:
            raise ReplayError("recording identity/version mismatch")
        if contract is not None and manifest.get("contract") != clean(contract):
            raise ReplayError("recording settings do not match the requested web contract")
        count = complete.get("count")
        if type(count) is not int or count < 0 or count > 10000:
            raise ReplayError("invalid recording length")
        entries = [self._read(folder / f"{i:08d}.json") for i in range(count)]
        if complete.get("manifest_hash") != sha256_hex(canonical_json(manifest)) or complete.get(
            "entries_hash"
        ) != sha256_hex(canonical_json(entries)):
            raise ReplayError("recording integrity check failed")
        for index, entry in enumerate(entries):
            if entry.get("position") != index or entry.get("request_hash") != sha256_hex(
                canonical_json(entry.get("request"))
            ):
                raise ReplayError("recording request integrity check failed")
            self._payload(entry)
        return manifest | {
            "count": count,
            "entries": entries,
            "digest": sha256_hex(canonical_json(complete)),
        }

    def _payload(self, entry: dict[str, Any]) -> dict[str, Any]:
        sha = entry.get("payload_blob")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ReplayError("invalid recorded blob hash")
        try:
            raw = self.blobs.get(sha)
            if sha256_hex(raw) != sha:
                raise ValueError("blob hash mismatch")
            data = json.loads(raw)
            if not isinstance(data, dict) or not isinstance(data.get("payload"), dict):
                raise ValueError("invalid payload")
            return data
        except (OSError, ValueError, EOFError) as exc:
            raise ReplayError("missing or corrupt recorded payload") from exc

    def read(
        self,
        recording: str,
        position: int,
        request: dict[str, Any],
        *,
        contract: dict[str, Any],
        digest: str | None = None,
    ) -> dict[str, Any]:
        info = self.inspect(recording, contract)
        if digest is not None and info["digest"] != digest:
            raise ReplayError("recording digest changed after replay preflight")
        if not 0 <= position < info["count"]:
            raise ReplayError(f"no recorded web call at position {position}")
        entry = info["entries"][position]
        if entry["request"] != clean(request):
            raise ReplayError(f"web request differs from recording at position {position}")
        return self._payload(entry)
