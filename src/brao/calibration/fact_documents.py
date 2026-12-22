"""Normalize supplied evidence into the exact text used for quoting and line locators."""

from __future__ import annotations

import mimetypes
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from brao.errors import ConfigError

SOURCE_CHARS = 16000
MAX_FILE_BYTES = 16_000_000
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TEXT_MEDIA = {"application/json", "application/yaml", "application/xml", "application/x-yaml"}


def document_text(data: bytes, media: str) -> str | None:
    try:
        if media == "application/pdf":
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise ValueError("encrypted PDF: supply an unlocked text export")
            pages: list[str] = []
            size = 0
            for i, page in enumerate(reader.pages, 1):
                if body := (page.extract_text() or "").strip():
                    chunk = f"[Page {i}]\n{body}"
                    pages.append(chunk)
                    size += len(chunk)
                    if size > SOURCE_CHARS:
                        break
            return "\n\n".join(pages)
        if media == DOCX:
            from docx import Document
            from docx.table import Table

            with ZipFile(BytesIO(data)) as archive:
                if sum(p.file_size for p in archive.infolist()) > 8 * MAX_FILE_BYTES:
                    raise ValueError("DOCX exceeds the expanded document limit")
            doc = Document(BytesIO(data))
            return "\n".join(
                "\n".join("\t".join(cell.text for cell in row.cells) for row in block.rows)
                if isinstance(block, Table)
                else block.text
                for block in doc.iter_inner_content()
            )
        if media in ("text/html", "application/xhtml+xml"):
            from trafilatura import extract

            return (
                extract(data, include_comments=False, include_tables=True, favor_recall=True) or ""
            )
        if media.startswith("text/") or media in TEXT_MEDIA:
            body = data.decode("utf-8-sig")
            if "\x00" in body:
                raise ValueError("binary data: supply a text export")
            return body
        return None
    except Exception as exc:
        raise ValueError(f"could not read {media}: {type(exc).__name__}: {exc}") from exc


def local_text(path: Path) -> tuple[str, bool]:
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ConfigError(f"{path}: supply a file under {MAX_FILE_BYTES:,} bytes")
    suffix = path.suffix.lower()
    media = mimetypes.guess_type(path.name)[0] or ""
    if suffix in {".yaml", ".yml", ".md", ".txt", ".rst", ".log", ".jsonl", ".tsv", ".csv"}:
        media = "text/plain"
    try:
        raw = document_text(path.read_bytes(), media or "text/plain")
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if raw is None or not raw.strip():
        raise ConfigError(f"{path}: no readable text. Supply a UTF-8 export or OCR transcript.")
    body = raw.replace("\r\n", "\n").replace("\r", "\n")
    return body[:SOURCE_CHARS], len(body) > SOURCE_CHARS
