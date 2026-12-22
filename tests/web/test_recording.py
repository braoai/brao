from __future__ import annotations

import asyncio
import json

import pytest

from brao.config.hashing import sha256_hex
from brao.storage.blobs import BlobStore
from brao.web.layer import WebLayer
from brao.web.recording import RecordingStore, ReplayError
from brao.web.search import Hit, SearchRequest, SearchResult

ID = "a" * 64
CONTRACT = {"search": {"engine": "brave"}, "fetch": {"page_chars": 100}}


def test_repeated_query_preserves_each_occurrence_and_replays_without_clients(tmp_path):
    store = RecordingStore(tmp_path / "snapshots", BlobStore.local(tmp_path / "blobs"))
    count = 0

    async def search(query):
        nonlocal count
        count += 1
        request = SearchRequest("brave", "brave", query, "US", "en", 10, 20, {"q": query})
        return SearchResult(
            request, status="ok", hits=[Hit(f"https://example.com/{count}", "Title", "snippet", 1)]
        )

    async def run():
        live = WebLayer(
            mode="record", store=store, recording=ID, contract=CONTRACT, source={}, search=search
        )
        first = await live.call("search", "same query", country="US")
        second = await live.call("search", "same query", country="US")
        live.finish()
        assert first != second
        # No transport, fetcher, DNS resolver or credentials exist in replay.
        replay = WebLayer(mode="replay", store=store, recording=ID, contract=CONTRACT, source={})
        assert await replay.call("search", "same query", country="US") == first
        assert await replay.call("search", "same query", country="US") == second
        replay.finish()
        assert count == 2
        with pytest.raises(ReplayError, match="no recorded"):
            await replay.call("search", "same query", country="US")

    asyncio.run(run())


def recorded(tmp_path):
    store = RecordingStore(tmp_path / "snapshots", BlobStore.local(tmp_path / "blobs"))
    store.start(ID, CONTRACT, source={})
    request = {"tool": "fetch", "value": "https://example.com", "country": None}
    blob = store.append(ID, 0, request, {"status": "error", "error": "robots_unknown"}, {})
    store.seal(ID, 1)
    return store, request, blob


@pytest.mark.parametrize(
    "change", ["query", "settings", "payload", "index", "incomplete", "unconsumed"]
)
def test_replay_fails_closed(tmp_path, change):
    store, request, blob = recorded(tmp_path)
    if change == "query":
        request["value"] = "https://different.example"
    elif change == "payload":
        path = tmp_path / "blobs" / store.blobs.relpath(blob)
        path.write_bytes(b"corrupt")
    elif change == "index":
        path = tmp_path / "snapshots" / ID / "00000000.json"
        data = json.loads(path.read_text())
        data["request"]["value"] = "https://changed.example"
        path.write_text(json.dumps(data))
    elif change == "incomplete":
        (tmp_path / "snapshots" / ID / "complete.json").unlink()

    def read():
        if change == "unconsumed":
            WebLayer(
                mode="replay", store=store, recording=ID, contract=CONTRACT, source={}
            ).finish()
        else:
            store.read(ID, 0, request, contract={} if change == "settings" else CONTRACT)

    with pytest.raises(ReplayError):
        read()


def test_cannot_overwrite_or_path_traverse(tmp_path):
    store, request, _ = recorded(tmp_path)
    with pytest.raises(ReplayError, match="sealed"):
        store.append(ID, 0, request, {}, {})
    with pytest.raises(ReplayError, match="SHA-256"):
        store.inspect("../../outside")
    other = sha256_hex("other")
    store.start(other, CONTRACT, source={})
    store.append(other, 0, request, {"status": "ok"}, {})
    with pytest.raises(ReplayError, match="different content"):
        store.append(other, 0, request, {"status": "changed"}, {})


def test_replay_pins_digest_even_if_recording_is_resealed(tmp_path):
    store, request, _ = recorded(tmp_path)
    layer = WebLayer(mode="replay", store=store, recording=ID, contract=CONTRACT, source={})
    folder = tmp_path / "snapshots" / ID
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["source"] = {"changed": True}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "complete.json").unlink()
    store.seal(ID, 1)
    with pytest.raises(ReplayError, match="digest changed"):
        asyncio.run(layer.call("fetch", request["value"], country="US"))
