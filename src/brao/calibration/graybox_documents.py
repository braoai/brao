"""Prepare reviewed source documents once, before either arm selects a passage."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt

from brao.config.hashing import sha256_hex
from brao.errors import ConfigError
from brao.redact import redact
from brao.storage.blobs import BlobStore
from brao.web.fetch import CLAUDE_EXTRACTOR_VERSION, SOURCE_EXTRACTOR_VERSION, extract_document
from brao.web.http import public_url
from brao.web.urls import page_url

Json = dict[str, Any]


def include_html_metadata(provider: str | None) -> bool:
    """Use the same HTML header for Claude in page audits and graybox."""
    return provider == "anthropic"


def source_url(value: str) -> str | None:
    """Share the HTTP client's IDNA and path encoding across reads and snapshots."""
    try:
        key = page_url(str(public_url(value)))
    except ValueError:
        return None
    # Hex digits are case-insensitive. Never decode %2F into another path.
    return re.sub(r"%[0-9a-fA-F]{2}", lambda m: m[0].upper(), key) if key else None


def snapshot_media(path: str | Path, text: str) -> str:
    """File format is independent of page identity. Never derive a second URL."""
    suffix = Path(path).suffix.lower()
    html = "<!--" in text or bool(
        re.search(r"<(?:!doctype\s+html|[a-z][\w-]*)(?:\s[^<>]*)?/?>", text, re.I)
    )
    if suffix in (".html", ".htm", ".xhtml"):
        if not html:
            raise ConfigError(f"expected HTML markup in {path}")
        return "text/html"
    if suffix in (".md", ".markdown"):
        # A mislabelled HTML page must not bypass the HTML extractor. Code
        # examples in a Markdown fence, on the other hand, are ordinary text.
        if "<" in text and any(
            token.type in {"html_block", "html_inline"}
            for block in MarkdownIt("commonmark").parse(text)
            for token in (block, *(block.children or []))
        ):
            raise ConfigError(f"embedded HTML in {path}. Supply Markdown without embedded HTML.")
        return "text/markdown"
    return "text/html" if html else "text/plain"


@dataclass(frozen=True)
class SourceDocument:
    media: str
    raw: str
    extracted: str
    claude_metadata: bool = False

    def metadata(self) -> Json:
        return {
            "media_type": self.media,
            "extractor": (
                CLAUDE_EXTRACTOR_VERSION if self.claude_metadata else SOURCE_EXTRACTOR_VERSION
            )
            if self.media == "text/html"
            else "utf8-text-v1",
            "raw_bytes": len(self.raw.encode()),
            "raw_sha256": sha256_hex(self.raw),
            "extracted_chars": len(self.extracted),
            "extracted_sha256": sha256_hex(self.extracted),
        }

    def save(self, blobs: BlobStore) -> Json:
        raw = blobs.put(self.raw, self.media)
        full = blobs.put(self.extracted, "text/plain")
        return {
            "origin": "supplied",
            "provided_blob": raw.sha256,
            "provided_chars": len(self.raw),
            "media_type": self.media,
            "raw_blob": raw.sha256,
            "raw_bytes": raw.size,
            "raw_complete": True,
            "extracted_blob": full.sha256,
            "extracted_chars": len(self.extracted),
        }


Documents = dict[str, dict[str, SourceDocument]]


def prepare_documents(
    originals: dict[str, str],
    edits: dict[str, str],
    media: dict[str, str],
    max_bytes: int,
    *,
    claude_metadata: bool = False,
) -> Documents:
    documents: Documents = {}
    for url, original in originals.items():
        versions = {"original": original}
        if url in edits:
            versions["variant"] = edits[url]
        documents[url] = {}
        for side, source in versions.items():
            if len(source.encode()) > max_bytes:
                raise ConfigError(
                    f"{side} snapshot for {url} exceeds fetcher.max_bytes ({max_bytes})"
                )
            # Redact before parsing and again before slicing. Joined text nodes
            # can form a credential that was not contiguous in the source.
            raw = redact(source)
            try:
                extracted = redact(
                    extract_document(raw.encode(), media[url], url, claude_metadata=claude_metadata)
                )
            except Exception as exc:
                raise ConfigError(f"cannot extract {side} snapshot for {url}") from exc
            if not extracted.strip():
                raise ConfigError(f"no text extracted from {side} snapshot for {url}")
            documents[url][side] = SourceDocument(media[url], raw, extracted, claude_metadata)
    return documents
