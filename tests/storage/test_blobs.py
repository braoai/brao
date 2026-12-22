from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from brao.redact import REDACTED
from brao.storage.blobs import BlobStore


def test_round_trip_and_sharded_layout(blobs: BlobStore, tmp_path: Path) -> None:
    ref = blobs.put("<html>hello</html>", "text/html")
    assert ref.sha256 == hashlib.sha256(b"<html>hello</html>").hexdigest()
    assert blobs.get(ref.sha256) == b"<html>hello</html>"
    stored = tmp_path / "runs" / "blobs" / ref.sha256[:2] / ref.sha256[2:4] / f"{ref.sha256}.gz"
    assert gzip.decompress(stored.read_bytes()) == b"<html>hello</html>"


def test_identical_content_is_stored_once(blobs: BlobStore, tmp_path: Path) -> None:
    first = blobs.put(b"same bytes", "application/octet-stream")
    second = blobs.put(b"same bytes", "application/octet-stream")
    assert first == second
    files = [p for p in (tmp_path / "runs" / "blobs").rglob("*") if p.is_file()]
    assert len(files) == 1
    assert not any(p.name.startswith(".tmp-") for p in files)


def test_compression_is_deterministic(blobs: BlobStore, tmp_path: Path) -> None:
    ref = blobs.put("text", "text/plain")
    path = next(p for p in (tmp_path / "runs" / "blobs").rglob("*.gz"))
    first = path.read_bytes()
    path.unlink()
    blobs.put("text", "text/plain")
    assert path.read_bytes() == first
    assert blobs.exists(ref.sha256)


def test_our_secrets_never_reach_text_blobs(
    blobs: BlobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAO_TEST_API_KEY", "our-secret-value-123456")
    example = (
        "sk-" + "proj-" + "x" * 30
    )  # a docs page showing an example key stays as the agent saw it
    ref = blobs.put(f"page our-secret-value-123456 {example}", "text/html")
    content = blobs.get(ref.sha256).decode()
    assert "our-secret-value-123456" not in content
    assert REDACTED in content
    assert example in content


@pytest.mark.parametrize(
    "media_type",
    ["application/xml", "application/ld+json", "Text/HTML", "application/octet-stream"],
)
def test_secrets_are_removed_whatever_the_media_type(
    blobs: BlobStore, monkeypatch: pytest.MonkeyPatch, media_type: str
) -> None:
    monkeypatch.setenv("BRAO_TEST_API_KEY", "our-secret-value-123456")
    data = b"\x00\x01 our-secret-value-123456 \xff"
    stored = blobs.get(blobs.put(data, media_type).sha256)
    assert stored == data.replace(b"our-secret-value-123456", REDACTED.encode())


def test_non_utf8_text_is_stored_byte_for_byte(blobs: BlobStore) -> None:
    latin1 = "café".encode("latin-1")
    assert blobs.get(blobs.put(latin1, "text/html").sha256) == latin1


def test_media_type_is_normalised(blobs: BlobStore) -> None:
    assert blobs.put(b"x", " Text/HTML ").media_type == "text/html"
