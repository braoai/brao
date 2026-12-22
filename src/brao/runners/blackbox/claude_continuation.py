"""Recover a rejected Claude programmatic continuation without re-running tools."""

from __future__ import annotations

import re
from typing import Any

Json = dict[str, Any]
CODE_EXECUTION = "code_execution_20260120"

# The same parallel call can trigger either validation error, depending on
# which program was listed first. Never infer eligibility from a generic 400.
_PREFILL = (
    "This model does not support assistant message prefill. "
    "The conversation must end with a user message."
)
_MISSING = re.compile(
    r"messages\.\d+: `tool_use` ids were found without `tool_result` blocks immediately after: "
    r"([\w, -]+)\. Each `tool_use` block must have a corresponding `tool_result` block "
    r"in the next message\."
)


def parallel_retry(body: Any, turn: list[Json]) -> list[int] | None:
    """Return a lossless permutation of the last assistant message, or decline.

    Only handle a final uninterrupted batch of Python starts followed by
    outputs and calls from ONE suspended program. Its searches must be
    self-contained. Leave earlier thinking, search and citations in place.
    """
    if not isinstance(body, dict) or len(turn) < 3:
        return None
    error = body.get("error", body)
    if not isinstance(error, dict) or error.get("type") != "invalid_request_error":
        return None
    message = error.get("message")
    if not isinstance(message, str):
        return None
    missing = _MISSING.fullmatch(message)
    if not missing and message != _PREFILL:
        return None
    assistant, user = turn[-2:]
    if assistant["role"] != "assistant" or user["role"] != "user":
        return None
    blocks, results = assistant["content"], user["content"]
    if not isinstance(blocks, list) or not isinstance(results, list):
        return None
    end = len(blocks)
    while end:
        block = blocks[end - 1]
        if block["type"] not in (
            "tool_use",
            "code_execution_tool_result",
            "web_search_tool_result",
        ) and not (block["type"] == "server_tool_use" and block.get("name") == "web_search"):
            break
        end -= 1
    start = end
    while start:
        block = blocks[start - 1]
        if block["type"] != "server_tool_use" or block.get("name") != "code_execution":
            break
        start -= 1
    if end - start < 2 or any(b["type"] == "tool_use" for b in blocks[:start]):
        return None

    calls = [b.get("id") for b in blocks if b["type"] in {"server_tool_use", "tool_use"}]
    if any(not isinstance(key, str) or not key for key in calls) or len(set(calls)) != len(calls):
        return None
    programs = [b["id"] for b in blocks[start:end]]
    reads = [i for i in range(end, len(blocks)) if blocks[i]["type"] == "tool_use"]
    outputs = [
        i for i in range(end, len(blocks)) if blocks[i]["type"] == "code_execution_tool_result"
    ]
    if not reads or len(outputs) != len(programs) - 1:
        return None
    finished = {blocks[i].get("tool_use_id") for i in outputs}
    if len(finished) != len(outputs) or not finished < set(programs):
        return None
    (waiting,) = set(programs) - finished
    pending: set[str] = set()
    suspended = []
    for i in range(end, len(blocks)):
        block = blocks[i]
        if block["type"] == "code_execution_tool_result":
            continue
        suspended.append(i)
        if block["type"] == "web_search_tool_result":
            owner = block.get("caller")
            if owner is not None and (
                owner.get("type") != CODE_EXECUTION or owner.get("tool_id") != waiting
            ):
                return None
            if block.get("tool_use_id") not in pending:
                return None
            pending.remove(block["tool_use_id"])
            continue
        caller = block.get("caller") or {}
        if caller.get("type") != CODE_EXECUTION or caller.get("tool_id") != waiting:
            return None
        if block["type"] == "server_tool_use":
            pending.add(block["id"])
        elif block.get("name") != "web_fetch":
            return None
    if pending:
        return None

    # A missing result or a mismatched ID really is a malformed request.
    ids = [blocks[i]["id"] for i in reads]
    if any(b["type"] != "tool_result" for b in results):
        return None
    if [b.get("tool_use_id") for b in results] != ids:
        return None
    if missing and sorted(missing[1].split(", ")) != sorted(ids):
        return None

    completed = [i for i in range(start, end) if blocks[i]["id"] in finished]
    if suspended != reads:
        # Keep server search calls and their encrypted results in the exact
        # order Claude produced. Pair each finished sibling with its own output.
        by_program = {blocks[i]["tool_use_id"]: i for i in outputs}
        pairs = [j for i in completed for j in (i, by_program[blocks[i]["id"]])]
        return [*range(start), *pairs, start + programs.index(waiting), *suspended]
    # The preceding server requests are already complete. Keep their order
    # and outputs, then place the paused program next to its client calls.
    return [*range(start), *completed, *outputs, start + programs.index(waiting), *reads]
