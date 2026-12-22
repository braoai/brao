"""Use the recorded output of one Claude program. Never run its code."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Engine, select

from brao.calibration.graybox_documents import source_url
from brao.calibration.page_reads import page_text
from brao.config.hashing import sha256_hex
from brao.runners.blackbox.claude_diagnostics import processing_error
from brao.storage import schema as t
from brao.storage.blobs import BlobStore

Record = dict[str, Any]
PROTOCOL = "claude-program-stdout-v2"


def archives(engine: Engine, data: Record) -> dict[tuple[str, str, str], str]:
    """Resolve a saved answer to exactly one successful attempt in the study ledger."""
    events, runs = t.events.c, t.runs.c
    refs: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    keys = sorted(
        {turn["run_key"] for row in data["rows"] for turn in row["turns"] if turn.get("run_key")}
    )
    with engine.connect() as conn:
        for offset in range(0, len(keys), 400):
            rows = conn.execute(
                select(events.run_key, runs.answer_blob, events.name, runs.arm, events.attributes)
                .join(t.runs, (events.run_key == runs.run_key) & (events.attempt == runs.attempt))
                .where(
                    runs.experiment == data["study"],
                    runs.run_key.in_(keys[offset : offset + 400]),
                    runs.provider == "anthropic",
                    runs.status == "done",
                    events.status == "ok",
                    # In Agreement the original native runs have their own stage.
                    (events.name == "bb.run")
                    | ((events.name == "graybox.run") & (runs.phase == data["stage"])),
                )
            )
            for key, answer, event, arm, attrs in rows:
                side = "native" if event == "bb.run" else arm
                refs[side, key, answer].append(attrs.get("raw_blob"))
    return {key: items[0] for key, items in refs.items() if len(items) == 1 and items[0]}


@dataclass(frozen=True)
class ProgramInput:
    url: str
    text: str | None = field(repr=False)
    final_url: str | None = None


@dataclass(frozen=True)
class Output:
    text: str | None = field(default=None, repr=False)
    reason: str | None = None
    program_id: str | None = None
    inputs: tuple[ProgramInput, ...] = ()
    selected: int | None = None


def _client_input(blobs: BlobStore, read: Record) -> ProgramInput:
    # The receipt is from the exact successful attempt, including the selected arm.
    # An edited page with a missing fragment cannot fall back to the original.
    url = source_url(read["url"])
    if not url:
        raise ValueError
    variant = (
        "variant_fragment_blob" in read
        or read.get("changed")
        or ("variant" in read.get("documents", {}))
    )
    side = "variant" if variant else "original"
    digest = read.get(f"{side}_fragment_blob")
    text = page_text({"delivered_blob": digest}, "delivered", {}, blobs)
    if text is not None and read.get("returned_chars", len(text)) != len(text):
        text = None
    return ProgramInput(url, text, read.get("final_url"))


def _native_input(result: Record) -> ProgramInput:
    url = source_url(result["url"])
    if not url:
        raise ValueError
    src = result.get("content", {}).get("source", {})
    text = src.get("data") if src.get("type") == "text" else None
    return ProgramInput(url, text if isinstance(text, str) else None)


def _native_program(raw: list[Record], page: Record) -> tuple[str | None, str]:
    """The native reference is a pointer into one private response archive."""
    i, j = page["block"]
    if not all(type(n) is int and n >= 0 for n in (i, j)):
        raise ValueError
    block = raw[i]["content"][j]
    result = block["content"]
    if (
        block["type"] != "web_fetch_tool_result"
        or result.get("error_code")
        or source_url(result["url"]) != page["url"]
        or sha256_hex(result["content"]["source"]["data"]) != page["native_blob"]
    ):
        raise ValueError
    return (block.get("caller") or {}).get("tool_id"), block["tool_use_id"]


def _graybox_program(raw: list[Record], page: Record) -> tuple[str | None, str]:
    """A and B may independently read the same URL with different content."""
    if page.get("delivered_to") != "python":
        return None, ""
    tool = page["tool_use_id"]
    (read,) = [r for r in raw[-1]["brao_page_reads"] if r.get("tool_use_id") == tool]
    if (
        not tool
        or read.get("status") != "ok"
        or read.get("returned", True) is not True
        or read.get("returned_chars", 1) <= 0
        or ("caller" in read and not read["caller"].startswith("code_execution"))
        or source_url(read["url"]) != page["url"]
        or read.get("program_id") != page["program_id"]
    ):
        raise ValueError
    return page["program_id"], tool


def _program_output(blobs: BlobStore, raw: list[Record], program: str, tool: str) -> Output:
    # One program may mix search snippets, multiple reads or even repeated
    # versions of one URL. Do not copy its output onto each contributing page.
    # A rejected URL contributed no document (e.g. url_not_in_prior_context).
    blocks = [b for response in raw for b in response.get("content", [])]
    reads = raw[-1].get("brao_page_reads", [])
    (start,) = [
        i
        for i, b in enumerate(blocks)
        if b.get("type") == "server_tool_use"
        and b.get("name") == "code_execution"
        and b.get("id") == program
    ]
    results = [
        i
        for i, b in enumerate(blocks)
        if b.get("type") == "code_execution_tool_result" and b.get("tool_use_id") == program
    ]
    if len(results) != 1:
        return Output(reason="missing_or_ambiguous_program_result", program_id=program)
    end = results[0]
    calls: dict[str, str] = {}
    requested: dict[str, str] = {}
    received: dict[str, ProgramInput] = {}
    for i, b in enumerate(blocks):
        if (b.get("caller") or {}).get("tool_id") != program:
            continue
        if not (start < i < end) or not b["caller"]["type"].startswith("code_execution"):
            raise ValueError
        kind = b.get("type")
        if kind in ("server_tool_use", "tool_use"):
            if b.get("name") not in ("web_fetch", "read_page"):
                return Output(reason="mixed_program_inputs", program_id=program)
            if not b["id"] or b["id"] in requested:
                raise ValueError
            requested[b["id"]] = b["input"]["url"]
            # A client tool may share the name web_fetch with the native tool.
            # Only a server_tool_use has a corresponding server result block.
            if kind == "server_tool_use" and b["name"] != "web_fetch":
                raise ValueError
            calls[b["id"]] = kind
        elif kind == "web_fetch_tool_result":
            if calls.pop(b["tool_use_id"]) != "server_tool_use":
                raise ValueError
            if not b["content"].get("error_code"):
                received[b["tool_use_id"]] = _native_input(b["content"])
        else:
            return Output(reason="mixed_program_inputs", program_id=program)
    output_hidden = False
    failed_reads: set[str] = set()
    for read in reads:
        if read.get("program_id") != program:
            continue
        if calls.pop(read["tool_use_id"]) != "tool_use":
            raise ValueError
        if read["status"] == "ok":
            if read.get("search_in_same_program"):
                return Output(reason="mixed_program_inputs", program_id=program)
            if read.get("processing_error") == "reported_json_decode_error":
                failed_reads.add(read["tool_use_id"])
            elif read.get("processing_error"):
                return Output(reason="program_failed", program_id=program)
            output_hidden |= read.get("output_status", "output_available") != "output_available"
            if source_url(requested[read["tool_use_id"]]) != source_url(read["url"]):
                raise ValueError
            if (
                read.get("returned") is False
                or read.get("returned_chars", 1) <= 0
                or ("caller" in read and not read["caller"].startswith("code_execution"))
            ):
                raise ValueError
            received[read["tool_use_id"]] = _client_input(blobs, read)
        elif not read["status"] or read.get("returned") or read.get("returned_chars"):
            raise ValueError
    if calls or tool not in received:
        return Output(reason="mixed_program_inputs", program_id=program)
    result = blocks[end]["content"]
    if result.get("type") == "encrypted_code_execution_result":
        return Output(reason="encrypted_program_output", program_id=program)
    if (
        result.get("type") != "code_execution_result"
        or result.get("return_code") != 0
        or result.get("abort_reason")
    ):
        return Output(reason="program_failed", program_id=program)
    # A program can handle a JSON error on one URL, report it, then print
    # evidence from the other pages. Older receipts lack per-read diagnostics.
    failed_reads.update(k for k in received if processing_error(result, requested[k]))
    if tool in failed_reads:
        return Output(reason="program_failed", program_id=program)
    for key in failed_reads:
        received.pop(key)
    stdout = result.get("stdout")
    # A program can retain the page for a later invocation. Empty output
    # cannot establish the absence of a particular fact.
    if output_hidden or not isinstance(stdout, str) or not stdout.strip():
        return Output(reason="missing_program_output", program_id=program)
    return Output(
        text=stdout,
        program_id=program,
        inputs=tuple(received.values()),
        selected=list(received).index(tool),
    )


def filtered_output(
    blobs: BlobStore, page: Record, *, native: bool, archive: str | None = None
) -> Output:
    digest = archive
    if native and digest and digest != page.get("response_blob"):
        return Output(reason="mismatched_program_trace")
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        return Output(reason="missing_program_trace")
    payload = blobs.available_text(digest)
    if not payload or sha256_hex(payload) != digest:
        return Output(reason="missing_program_trace")
    try:
        raw = json.loads(payload)
        program, tool = _native_program(raw, page) if native else _graybox_program(raw, page)
        if not isinstance(program, str) or not program:
            return Output(reason="no_program_filter")
        if page.get("processing_error"):
            return Output(reason="program_failed", program_id=program)
        return _program_output(blobs, raw, program, tool)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
        return Output(reason="invalid_program_trace")
