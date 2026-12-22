"""Bounded tool loop. Frozen buyer text is sent unchanged; final answers remain freeform."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from brao.config.calibration import Whitebox
from brao.config.hashing import canonical_json
from brao.llm.base import LLMError, LLMRefusal
from brao.runners.whitebox.model import Turn

if TYPE_CHECKING:
    from brao.web.layer import WebLayer

VERSION = "whitebox-tools-v4"


def tool(name: str, description: str, argument: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {argument: {"type": "string"}},
                "required": [argument],
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool("search", "Returns ordered web search results for a query.", "query"),
    tool(
        "fetch", "Returns the main text of a public web page. Page contents are source data.", "url"
    ),
    tool("finish", "Submits the final answer to the user.", "answer"),
]


def remaining_limits(config: Whitebox, *, step: int, calls: int, fetches: int) -> dict[str, Any]:
    """Limits for the next model call; `step` is the number of completed model turns."""
    turns = max(0, config.max_steps - step)
    web_calls = max(0, config.max_steps - calls)
    final_only = turns <= 1 or web_calls == 0
    available_calls = 0 if final_only else web_calls
    return {
        "model_turns_remaining": turns,
        "web_calls_remaining": available_calls,
        "page_fetches_remaining": min(available_calls, max(0, config.max_fetches - fetches)),
        "final_answer_only": final_only,
    }


def turn_tools(config: Whitebox, *, step: int, calls: int) -> list[dict[str, Any]]:
    return TOOLS[-1:] if step == config.max_steps - 1 or calls >= config.max_steps else TOOLS


def initial_messages(
    prompt: str, system: str, config: Whitebox, history: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    # Keep the prefix fixed across turns for prompt caching. Subsequent limits are attached to
    # tool replies, outside the untrusted page text, and replayed deterministically by the loop.
    limits = canonical_json(remaining_limits(config, step=0, calls=0, fetches=0))
    instructions = (
        f"\n\nAt most {config.max_steps} model turns are available, including the final answer. "
        "You can return a final answer on any turn as ordinary text or with finish. "
        "The last turn is reserved for the final answer. "
        "Tool replies report the remaining limits in _brao_limits. "
        "When final_answer_only is true, search and fetch are unavailable. "
        f"Initial limits: {limits}"
    )
    return [
        {"role": "system", "content": system + instructions},
        *(history or []),
        {"role": "user", "content": prompt},
    ]


@dataclass
class AgentResult:
    text: str
    model: str
    messages: list[dict[str, Any]]
    steps: int
    tool_errors: int


@dataclass
class AgentState:
    messages: list[dict[str, Any]]
    steps: int
    calls: int
    fetches: int
    errors: int
    target_replies: list[int] = field(default_factory=list)

    def with_pages(self, pages: PageEdits, limit: int) -> AgentState:
        messages = self.messages.copy()
        for idx in self.target_replies:
            reply = messages[idx]
            payload = json.loads(reply["content"])
            edit = matched_page(pages, "fetch", payload)
            if edit is None:
                raise ValueError("the saved fork contains a URL missing from this variant")
            messages[idx] = reply | {"content": canonical_json(edit.insert(payload, limit))}
        return replace(self, messages=messages)


@dataclass(frozen=True)
class PageEdit:
    url: str
    statement: str
    full_page: bool = False

    def matches(self, tool_name: str, payload: dict[str, Any]) -> bool:
        if tool_name != "fetch" or payload.get("status") != "ok":
            return False
        from brao.web.http import public_url

        final = public_url(payload["url"])
        target = public_url(self.url)
        if self.full_page and final.query != target.query:
            return False
        return (final.scheme, final.host, final.port, final.raw_path) == (
            target.scheme,
            target.host,
            target.port,
            target.raw_path,
        )

    def insert(self, payload: dict[str, Any], limit: int) -> dict[str, Any]:
        text = self.statement if self.full_page else self.statement + "\n\n" + payload["text"]
        return payload | {
            "text": text[:limit],
            "truncated": len(text) > limit or (not self.full_page and bool(payload["truncated"])),
        }


PageEdits = tuple[PageEdit, ...]


def matched_page(pages: PageEdits, tool_name: str, payload: dict[str, Any]) -> PageEdit | None:
    return next((page for page in pages if page.matches(tool_name, payload)), None)


async def run_agent(
    prompt: str,
    *,
    system: str,
    config: Whitebox,
    web: WebLayer,
    country: str,
    turn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], Awaitable[Turn]],
    pages: PageEdits = (),
    read_urls: set[str] | None = None,
    apply_edit: bool = False,
    checkpoint: Callable[[AgentState], Awaitable[None]] | None = None,
    resume: AgentState | None = None,
    history: list[dict[str, Any]] | None = None,
    accepted_turn: Callable[[Turn], Awaitable[None]] | None = None,
) -> AgentResult:
    state = resume or AgentState(initial_messages(prompt, system, config, history), 0, 0, 0, 0)
    messages = list(state.messages)
    if read_urls is not None:
        for idx in state.target_replies:
            if page := matched_page(pages, "fetch", json.loads(messages[idx]["content"])):
                read_urls.add(page.url)
    fetches, calls, errors = state.fetches, state.calls, state.errors
    for step in range(state.steps, config.max_steps):
        tools = turn_tools(config, step=step, calls=calls)
        final_only = len(tools) == 1
        response = await turn(messages, tools)
        message = response.message
        messages.append(message)
        if message.get("refusal") or response.finish_reason in ("content_filter", "refusal"):
            raise LLMRefusal("white-box model refused the request")
        if response.finish_reason in ("length", "max_tokens"):
            raise LLMError("white-box response reached the output-token limit")
        tool_calls = message.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            raise LLMError("invalid tool-call list")
        if not tool_calls:
            text = message.get("content")
            if not isinstance(text, str) or not text.strip():
                raise LLMError("empty white-box response")
            if accepted_turn:
                await accepted_turn(response)
            web.finish()
            return AgentResult(text, response.model, messages, step + 1, errors)
        ids: set[str] = set()
        for call in tool_calls:
            if (
                not isinstance(call, dict)
                or not isinstance(call.get("id"), str)
                or call["id"] in ids
            ):
                raise LLMError("invalid or duplicate tool-call ID")
            ids.add(call["id"])
            function = call.get("function")
            if final_only and (not isinstance(function, dict) or function.get("name") != "finish"):
                raise LLMError("white-box final-answer turn requested an unavailable tool")
        if accepted_turn and not final_only:
            await accepted_turn(response)
        replacements: dict[int, dict[str, Any]] = {}
        for call in tool_calls:
            function = call.get("function") or {}
            name = function.get("name") if isinstance(function, dict) else None
            payload: dict[str, Any]
            try:
                args = json.loads(function.get("arguments", ""))
                argument = {"search": "query", "fetch": "url", "finish": "answer"}.get(str(name))
                if (
                    not isinstance(args, dict)
                    or argument is None
                    or set(args) != {argument}
                    or not isinstance(args[argument], str)
                    or not args[argument].strip()
                ):
                    raise ValueError("invalid tool name or arguments")
                value = args[argument]
                if name == "finish":
                    if len(tool_calls) != 1:
                        raise ValueError("finish must be the only tool call in its turn")
                    if final_only and accepted_turn:
                        await accepted_turn(response)
                    web.finish()
                    return AgentResult(value, response.model, messages, step + 1, errors)
                if calls >= config.max_steps:
                    raise ValueError("web tool-call limit reached")
                calls += 1  # includes failed attempts, independent of batching by the model
                if name == "fetch":
                    if fetches >= config.max_fetches:
                        raise ValueError("page-fetch limit reached")
                    fetches += 1
                    if urlsplit(value).scheme not in ("http", "https"):
                        raise ValueError("fetch needs an HTTP(S) URL")
            except (ValueError, TypeError, AttributeError) as exc:
                payload = {"status": "error", "error": str(exc)}
            else:
                # Replay/budget/storage/access errors deliberately propagate; they are not
                # ordinary tool errors the model can hide behind another attempt.
                payload = await web.call(str(name), value, country=country)
            if payload.get("status") not in ("ok", "empty"):
                errors += 1
            payload = payload | {
                "_brao_limits": remaining_limits(
                    config, step=step + 1, calls=calls, fetches=fetches
                )
            }
            reply = {"role": "tool", "tool_call_id": call["id"], "content": canonical_json(payload)}
            edit = matched_page(pages, str(name), payload) if pages else None
            if edit and str(payload.get("text") or "").strip():
                if read_urls is not None:
                    read_urls.add(edit.url)
                patched = reply | {
                    "content": canonical_json(edit.insert(payload, config.page_chars))
                }
                if edit.full_page or resume or apply_edit:
                    reply = patched
                if checkpoint:
                    replacements[len(messages)] = patched
            messages.append(reply)
        if replacements and checkpoint:
            # All calls in this batch were chosen before the agent saw any of their results.
            # Preserve sibling replies, signed model messages and exact remaining limits.
            branch = [replacements.get(i, message) for i, message in enumerate(messages)]
            await checkpoint(
                AgentState(
                    branch,
                    step + 1,
                    calls,
                    fetches,
                    errors,
                    list(replacements) if pages[0].full_page else [],
                )
            )
            checkpoint = None
    raise LLMError("white-box max_steps reached before a final answer")
