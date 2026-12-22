"""Small, content-free receipts for Claude's tool loop. Never export code or stdout."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from brao.redact import redact
from brao.web.urls import page_url

Json = dict[str, Any]


def _shape(block: Any) -> Json:
    """Keep enough to audit tool/result pairing, excluding inputs and encrypted content."""
    info = block if isinstance(block, dict) else vars(block)
    shape = {k: info[k] for k in ("type", "id", "tool_use_id", "name") if info.get(k)}
    if caller := info.get("caller"):
        owner = caller if isinstance(caller, dict) else vars(caller)
        if owner.get("tool_id"):
            shape["caller"] = {k: owner[k] for k in ("type", "tool_id") if owner.get(k)}
    return shape


def request_shape(messages: list[Json], tools: list[Json], continuation: Json) -> Json:
    # Only the tail is new on a continuation. Earlier turns may contain very long pages.
    last = messages[-1]
    return {
        "last_role": last["role"],
        "blocks": [_shape(b) for b in last["content"]]
        if isinstance(last["content"], list)
        else [{"type": "text"}],
        "container": bool(continuation.get("container")),
        "tools": [{"name": t["name"]} for t in tools],
        "tool_choice": continuation.get("tool_choice", {}).get("type", "auto"),
    }


def response_shape(response: Any, searches: int) -> Json:
    return {
        "stop_reason": response.stop_reason,
        "blocks": [_shape(b) for b in response.content],
        "searches": searches,
        "container": bool(getattr(response, "container", None)),
    }


def page_attempts(reads: list[Json]) -> list[Json]:
    # Failed attempts are diagnostic only. They must never count as delivered evidence.
    fields = (
        "tool_use_id",
        "program_id",
        "caller",
        "status",
        "requested",
        "returned",
        "program_result",
        "processing_error",
        "output_status",
    )
    pages = []
    for read in reads:
        page = {k: read[k] for k in fields if k in read}
        # A failed reply can still have successful page reads. Preserve the
        # public path without query values, fragments or guessed URLs.
        if read.get("returned") and (url := page_url(read.get("url") or "")):
            page["page_path"] = redact(url.partition("?")[0])
        pages.append(page)
    return pages


def processing_error(out: Json, url: str) -> str | None:
    """Recognize reported failures in live calls and in older saved programs."""
    if out.get("type") == "code_execution_tool_result_error":
        return "execution_error"
    if out.get("return_code") not in (0, None):
        if (
            out.get("stderr") or ""
        ).strip() == "Server tool use limit exceeded during code execution.":
            return "server_tool_limit"
        # A concurrent program can time out on Anthropic's side before any
        # client call. Only classify the complete error envelope on a failed
        # exit. Page text, an encrypted output or the exit code alone won't do.
        stdout = out.get("stdout")
        if isinstance(stdout, str) and len(stdout) <= 256:
            try:
                status = json.loads(stdout)
            except ValueError:
                status = None
            if (
                isinstance(status, dict)
                and status.keys() == {"status", "error"}
                and status["status"] == "detection_timeout"
                and isinstance(status["error"], str)
                and re.fullmatch(r"Detection timed out after \d+(?:\.\d+)?s", status["error"])
            ):
                return "detection_timeout"
        return "nonzero_exit"
    # A program can catch json.loads failures and exit successfully. Restrict the
    # diagnostic to a labelled line for THIS URL. Ordinary page text mentioning
    # JSON errors, and other URLs in the same program, must not inherit it.
    if url and isinstance(out.get("stdout"), str):
        for line in out["stdout"].splitlines():
            if re.fullmatch(
                r"\s*(?i:err|error)[: ]+"
                + re.escape(url)
                + r"[: ]+(?:JSONDecodeError:\s*)?Expecting value: line 1 column 1 \(char 0\)\s*",
                line,
            ):
                return "reported_json_decode_error"
    return None


def program_errors(raw: Iterable[Json]) -> list[Json]:
    """Include programs that stopped before calling the page reader. Never infer the tool."""
    failures = []
    for response in raw:
        for block in response.get("content", []):
            if block["type"] != "code_execution_tool_result":
                continue
            result = block["content"]
            if reason := processing_error(result, ""):
                failures.append(
                    {
                        "program_id": block["tool_use_id"],
                        "program_result": result.get("type"),
                        "return_code": result.get("return_code"),
                        "processing_error": reason,
                    }
                )
    return failures


def record_program_results(raw: Iterable[Json], reads: list[Json]) -> None:
    """Link a page to its own program across pauses, without copying private stdout."""
    searches: set[str] = set()
    outputs: dict[str, Json] = {}
    requested_urls: dict[str, str] = {}
    for response in raw:
        for block in response.get("content", []):
            if block["type"] == "server_tool_use" and block["name"] == "web_search":
                if program_id := (block.get("caller") or {}).get("tool_id"):
                    searches.add(program_id)
            elif block["type"] == "code_execution_tool_result":
                outputs[block["tool_use_id"]] = block["content"]
            elif block["type"] == "tool_use" and block.get("name") in {"read_page", "web_fetch"}:
                # The stored page URL may have tracking parameters removed. Program
                # diagnostics refer to the literal input, including path case.
                args = block.get("input")
                if isinstance(args, dict) and isinstance(args.get("url"), str):
                    requested_urls[block["id"]] = args["url"]
    for read in reads:
        read["requested"] = True
        read["returned"] = read.get("status") == "ok" and (read.get("returned_chars", 1) or 0) > 0
        if not (program_id := read.get("program_id")):
            continue
        out = outputs.get(program_id, {})
        stdout = out.get("stdout")
        # A program can handle several URLs. Visibility says nothing about whether
        # any particular fact survived filtering, even for an empty visible output.
        read.update(
            search_in_same_program=program_id in searches,
            program_result=out.get("type"),
            return_code=out.get("return_code"),
            stdout_chars=len(stdout) if isinstance(stdout, str) else None,
            output_status="output_available" if isinstance(stdout, str) else "output_unknown",
            processing_error=processing_error(
                out, requested_urls.get(read.get("tool_use_id", "")) or read.get("url") or ""
            ),
        )
