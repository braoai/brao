"""Exact request/response checkpoints within one interrupted branch buyer turn."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import select

from brao.config.hashing import canonical_json, sha256_hex
from brao.storage import schema as t
from brao.storage.db import StorageError
from brao.storage.ledger import RunHandle

CHECKPOINT_PHASES = ("orders-", "bundle-", "scenario-agreement-", "scenario-page-")


class StepJournal:
    def __init__(self, handle: RunHandle):
        self.handle = handle
        self.prefix = handle.spec.run_key
        with handle.ledger.engine.connect() as conn:
            entries = conn.scalars(
                select(t.events.c.attributes)
                .where(t.events.c.run_key == self.prefix, t.events.c.name == "wb.branch_step")
                .order_by(t.events.c.attempt, t.events.c.end)
            )
            self.saved = {attrs["key"]: attrs["blob"] for attrs in entries}

    def key(self, operation: str, request: str) -> str:
        return sha256_hex(canonical_json([self.prefix, operation, request]))

    def read(self, key: str) -> dict[str, Any] | None:
        digest = self.saved.get(key)
        if digest is None:
            return None
        raw = self.handle.ledger.blobs.available_text(digest)
        if raw is None:
            raise StorageError(f"missing saved white-box step {digest}")
        result: dict[str, Any] = json.loads(raw)
        self.prefix = sha256_hex(canonical_json([key, digest]))
        return result

    async def write(self, key: str, result: dict[str, Any]) -> None:
        digest = await self.handle.blob(canonical_json(result), "application/json")
        await self.handle.event("wb.branch_step", key=key, blob=digest)
        await self.handle.ledger.writer.flush()
        self.saved[key] = digest
        self.prefix = sha256_hex(canonical_json([key, digest]))
