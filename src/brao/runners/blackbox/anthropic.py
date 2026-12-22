"""Claude with Anthropic's server-side web search and web fetch (Messages API).

Per the current docs (checked 2026-11-09; Claude API skill + installed SDK `anthropic` 2.6):
- tools `web_search_20260209` (user_location {type: approximate, country}) and
  `web_fetch_20260209` with built-in dynamic filtering. Claude graybox replaces
  web fetch with a client reader called from server-side Python by default;
- `output_config.effort` for reasoning; no temperature (API version 2026-10-21);
- the server-side loop may stop with `stop_reason == "pause_turn"`: the request is re-sent with the
  assistant content so far and the server resumes while the study can fund the next request;
- no server-side fallback: another model answering would not be the agent being measured, so a
  refusal fails the run (excluded and counted, METRICS §13).
Docs: https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool
      https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-fetch-tool
      https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling
      https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from brao.answer.markdown import reply_links
from brao.budget.pricing import Usage
from brao.config.calibration import Blackbox
from brao.errors import SnapshotUnavailable
from brao.llm.anthropic import anthropic_client
from brao.llm.base import LLMError, LLMRefusal
from brao.llm.errors import api_error
from brao.runners.blackbox import claude_diagnostics as diagnostics
from brao.runners.blackbox import claude_fetch
from brao.runners.blackbox.base import Action, BlackBoxResult
from brao.runners.blackbox.claude_continuation import CODE_EXECUTION as CODE_EXECUTION
from brao.runners.blackbox.claude_continuation import parallel_retry
from brao.storage.ledger import Citation

# Messages requires max_tokens. Use the model's actual maximum, including for
# aliases. Cache only successful catalogue lookups for the lifetime of the CLI.
# https://platform.claude.com/docs/en/api/models/retrieve
_MODEL_OUTPUT_TOKENS: dict[tuple[str, str], int] = {}
RequestHook = Callable[[tuple[Usage, ...]], Awaitable[None]]
AdmissionHook = Callable[[tuple[Usage, ...], int], Awaitable[None]]

# A read timeout applies between stream events, not to the full search.
STREAM_IDLE_TIMEOUT_S = 120.0
# Stop reasons that end the turn without a complete answer (SDK `StopReason`).
CUT_OFF = {"max_tokens", "model_context_window_exceeded"}

PageReader = Callable[[str], Awaitable[tuple[str, dict[str, Any]]]]
PARALLEL_RECOVERY = "completed_programs_first_v2"
CONTINUATIONS = {
    "search_policy": "provider_default",
    "budget_policy": "reserve_before_each_request",
}


async def _complete_message(client: Any, **params: Any) -> Any:
    """Keep long native searches connected. Only accept the SDK's final snapshot."""
    # https://platform.claude.com/docs/en/api/errors#long-requests
    stream = getattr(client.messages, "stream", None)
    if stream is None:
        return await client.messages.create(**params)
    final = None
    async with stream(**params) as events:
        async for event in events:
            if event.type == "message_stop":
                final = event.message
        # Exhaust the transport before closing the SDK context.
    if final is None:
        raise ConnectionError("Anthropic stream ended before message_stop")
    return final


def _direct_page_chars(messages: list[dict[str, Any]]) -> int:
    # _read_pages sends is_error on direct results only. Python receives its
    # own payload outside the model context, even when both share one batch.
    return sum(
        len(block["content"])
        for message in messages
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_result" and "is_error" in block
    )


def _readable_urls(messages: list[dict[str, Any]]) -> set[str]:
    """Only buyer URLs and URLs previously supplied by tools in this arm."""
    urls: set[str] = set()
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            if message["role"] == "user":
                urls.update(reply_links(content))
            continue
        for block in content:
            payload = block.get("content")
            if block["type"] == "web_search_tool_result" and isinstance(payload, list):
                urls.update(item["url"] for item in payload if item.get("url"))
            elif (
                block["type"] == "tool_result"
                and not block.get("is_error")
                and isinstance(payload, str)
            ):
                # Only a successfully delivered document authorizes subsequent links.
                try:
                    page = json.loads(payload)
                except ValueError:
                    continue
                if not isinstance(page, dict):
                    continue
                body = claude_fetch.page_body(page)
                if body is None:
                    continue
                if isinstance(page.get("url"), str):
                    urls.add(page["url"])
                urls.update(reply_links(body))
    return urls


class AnthropicBlackBox:
    provider = "anthropic"
    localized = True

    def __init__(
        self,
        *,
        model: str,
        effort: str,
        page_reading: bool = True,
        tool_execution: Literal["provider_default", "direct"] = "provider_default",
        allowed_domains: list[str] | None = None,
        blocked_domains: list[str] | None = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        client: Any = None,
        page_reader: PageReader | None = None,
        programmatic_reader: PageReader | None = None,
    ) -> None:
        self.model = model.removeprefix("anthropic/")
        self.item = f"anthropic/{self.model}"
        self.effort = effort
        self.page_reading = page_reading
        self.tool_execution = tool_execution
        # Validate direct library use too, not just YAML/factory calls.
        policy = Blackbox(
            web_search="native", allowed_domains=allowed_domains, blocked_domains=blocked_domains
        )
        self.domain_policy = {
            field: getattr(policy, field)
            for field in ("allowed_domains", "blocked_domains")
            if getattr(policy, field) is not None
        }
        self.api_key_env = api_key_env
        self._client = client
        self.tool_trace: dict[str, Any] | None = None
        self.client_reads = page_reader is not None or programmatic_reader is not None
        if self.client_reads and (
            not page_reading
            or (page_reader is not None) != (tool_execution == "direct")
            or (programmatic_reader is not None) != (tool_execution != "direct")
        ):
            raise ValueError("Client web_fetch requires one page reader matching tool_execution")
        self.page_reader = page_reader
        self.programmatic_reader = programmatic_reader

    async def _output_tokens(self) -> int:
        import anthropic

        client = self._client
        endpoint = str(getattr(client, "base_url", ""))
        key = (endpoint, self.model)
        if endpoint and key in _MODEL_OUTPUT_TOKENS:
            return _MODEL_OUTPUT_TOKENS[key]
        try:
            model = await client.models.retrieve(self.model)
        except anthropic.APIStatusError as exc:
            raise api_error("anthropic", exc) from exc
        except Exception as exc:
            # No Messages call was made. Do not book a lost generation.
            raise LLMError(f"Anthropic model lookup failed ({type(exc).__name__})") from exc
        maximum = getattr(model, "max_tokens", None)
        if type(maximum) is not int or maximum <= 0:
            raise LLMError(f"Anthropic did not report max_tokens for {self.model}")
        if endpoint:
            _MODEL_OUTPUT_TOKENS[key] = maximum
        return maximum

    def _tools(self, location: str | None) -> list[dict[str, Any]]:
        search: dict[str, Any] = {"type": "web_search_20260209", "name": "web_search"}
        if location:
            search["user_location"] = {"type": "approximate", "country": location}
        tools = [search]
        if self.page_reading:
            tools.append({"type": "web_fetch_20260209", "name": "web_fetch"})
        # Domain-only syntax is the shared search/fetch contract. Keep it on every
        # pause_turn continuation. Search subpaths are not supported by fetch.
        # Checked 2026-11-16: https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools
        for tool in tools:
            tool.update({key: list(value) for key, value in self.domain_policy.items()})
        if self.tool_execution == "direct":
            # Official opt-out of dynamic filtering for both native tools (checked 2026-11-10):
            # https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools
            for tool in tools:
                tool["allowed_callers"] = ["direct"]
        if self.client_reads:
            tools[-1] = {
                "name": "web_fetch",
                "description": claude_fetch.DESCRIPTION,
                "allowed_callers": [CODE_EXECUTION if self.programmatic_reader else "direct"],
                "input_schema": {
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                    "required": ["url"],
                    "additionalProperties": False,
                },
            }
            if self.programmatic_reader:
                tools.append({"type": CODE_EXECUTION, "name": "code_execution"})
        return tools

    async def _read_pages(
        self,
        blocks: list[Any],
        readable_urls: set[str],
        reads: list[dict[str, Any]],
        usage: tuple[Usage, ...],
        programs: set[str],
    ) -> list[dict[str, Any]]:
        results = []
        discovered: set[str] = set()
        for block in blocks:
            if block.type == "web_search_tool_result" and isinstance(block.content, list):
                # Only earlier search results are available to this call. Sibling
                # page results become visible together in the next request.
                readable_urls.update(item.url for item in block.content if item.url)
            if block.type != "tool_use":
                continue
            caller = getattr(block, "caller", None)
            caller_type = caller.type if caller else "direct"
            program_id = getattr(caller, "tool_id", None)
            selected = self.page_reader
            if caller_type != "direct":
                if (
                    caller_type != CODE_EXECUTION
                    or not self.programmatic_reader
                    or program_id not in programs
                ):
                    raise LLMError("unexpected Claude page reader caller", usage=usage)
                selected = self.programmatic_reader
            url = block.input.get("url") if isinstance(block.input, dict) else None
            # Anthropic documents allowed_callers as guidance. A direct tool_use
            # may still arrive, so enforce the frozen reader before any network I/O.
            if selected is None:
                content, receipt = (
                    "Direct page reading is unavailable.",
                    {"status": "caller_not_allowed"},
                )
            elif (
                block.name != "web_fetch" or not isinstance(url, str) or set(block.input) != {"url"}
            ):
                content, receipt = "Expected a page URL.", {"status": "invalid_request"}
            elif url not in readable_urls:
                content, receipt = (
                    "Use a URL from a buyer message or a tool result.",
                    {"status": "unobserved_url"},
                )
            else:
                try:
                    content, receipt = await selected(url)
                except Exception as exc:
                    pending = isinstance(exc, SnapshotUnavailable)
                    reads.append(
                        {
                            "tool_use_id": block.id,
                            "program_id": program_id,
                            "caller": caller_type,
                            "status": "retry_pending" if pending else "read_error",
                        }
                    )
                    if pending:
                        raise
                    raise LLMError(f"page read failed ({type(exc).__name__})", usage=usage) from exc
                if receipt.get("status") == "ok":
                    discovered.update(reply_links(content))
                    # Redirects become available only after this batch returns.
                    discovered.add(receipt.get("final_url") or receipt.get("url") or url)
            reads.append(
                {
                    **receipt,
                    "url": receipt.get("url", url if isinstance(url, str) else ""),
                    "tool_use_id": block.id,
                    "caller": caller_type,
                    **({"program_id": program_id} if program_id else {}),
                }
            )
            # Only the wire representation changes. Compare page text before encoding.
            failed = receipt.get("status") != "ok"
            body = claude_fetch.encode(url if isinstance(url, str) else "", content, receipt)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": body,
                    **({} if program_id else {"is_error": failed}),
                }
            )
        # No caller has seen the result of a sibling call in this same batch yet.
        readable_urls.update(discovered)
        return results

    async def run(
        self,
        prompt: str,
        *,
        location: str | None,
        history: list[dict[str, Any]] | None = None,
        settle_request: RequestHook | None = None,
        before_request: AdmissionHook | None = None,
    ) -> BlackBoxResult:
        # Each graybox replay gets its own runner. Keep diagnostics on failure as
        # well, including HTTP errors before a response can be charged.
        calls: list[dict[str, Any]] = []
        reads: list[dict[str, Any]] = []
        result = BlackBoxResult(text="", model=self.model)
        try:
            return await self._run(
                prompt, location, history, result, reads, calls, settle_request, before_request
            )
        finally:
            if self.client_reads:
                diagnostics.record_program_results(result.raw, reads)
                self.tool_trace = {
                    "calls": calls,
                    "pages": diagnostics.page_attempts(reads),
                    "program_errors": diagnostics.program_errors(result.raw),
                }

    async def _run(
        self,
        prompt: str,
        location: str | None,
        history: list[dict[str, Any]] | None,
        result: BlackBoxResult,
        reads: list[dict[str, Any]],
        calls: list[dict[str, Any]],
        settle_request: RequestHook | None,
        before_request: AdmissionHook | None,
    ) -> BlackBoxResult:
        import anthropic
        import httpx2

        if self._client is None:
            # Let the ledger account for lost requests before another attempt.
            self._client = anthropic_client(
                self.api_key_env, timeout=STREAM_IDLE_TIMEOUT_S, retries=0
            )
        messages: list[dict[str, Any]] = [*(history or []), {"role": "user", "content": prompt}]
        preambles: list[str] = []
        result.turn_messages.append(messages[-1])
        readable_urls = _readable_urls(messages) if self.client_reads else set()
        continuation: dict[str, Any] = {}
        programs: set[str] = set()
        # Tool definitions stay identical while a program is suspended. One
        # logical reply can require many server pauses and client round trips.
        tools = self._tools(location)
        max_tokens = await self._output_tokens()
        direct_chars = _direct_page_chars(messages) if self.page_reader else 0
        retry_order: list[int] | None = None
        while True:
            spent = tuple(result.usage)
            if before_request and retry_order is None:
                # The free model lookup has succeeded. Fund the first Messages
                # request and each continuation only when ready to send it. A
                # rejected validation request still holds its unused reservation.
                await before_request(spent, direct_chars)
            if self.client_reads:
                request = diagnostics.request_shape(messages, tools, continuation)
                if retry_order is not None:
                    request["recovery"] = PARALLEL_RECOVERY
                    request["assistant_block_order"] = retry_order
                calls.append({"request": request})
            try:
                response = await _complete_message(
                    self._client,
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=messages,
                    tools=tools,
                    output_config={"effort": self.effort},
                    **continuation,
                )
            except anthropic.APIStatusError as exc:
                if calls:
                    calls[-1]["http_status"] = exc.status_code
                if (
                    self.client_reads
                    and retry_order is None
                    and exc.status_code == 400
                    and continuation.get("container")
                    and (order := parallel_retry(exc.body, result.turn_messages))
                ):
                    # Preserve the provider's raw response for audit. Only the
                    # continuation and subsequent history use the accepted order.
                    # No new search, page read, program launch or budget reservation.
                    for history_messages in (messages, result.turn_messages):
                        content = history_messages[-2]["content"]
                        history_messages[-2] = {
                            "role": "assistant",
                            "content": [content[i] for i in order],
                        }
                    retry_order = order
                    continue
                error = api_error("anthropic", exc, usage=spent)
                if self.client_reads:
                    # The error body may echo page text or code. Preserve the
                    # classifier (including access errors) and a bounded hint.
                    category = next(
                        (
                            name
                            for name in (
                                "credit balance",
                                "spend limit",
                                "prefill",
                                "tool_result",
                                "tool_use",
                                "container",
                                "max_uses",
                                "invalid_request_error",
                            )
                            if name in str(error).lower()
                        ),
                        "request failed",
                    )
                    error.args = (f"Anthropic API error {exc.status_code} ({category})",)
                raise error from exc
            except (anthropic.APIError, httpx2.TransportError, OSError) as exc:
                # Stream reads can fail outside the SDK's request wrapper.
                cause = exc.__cause__ or exc.__context__
                detail = f" caused by {type(cause).__name__}" if cause else ""
                kind = (
                    "API call failed" if isinstance(exc, anthropic.APIError) else "connection error"
                )
                raise LLMError(
                    f"Anthropic {kind} ({type(exc).__name__}{detail})"
                    + ("" if self.client_reads else f": {exc}"),
                    usage=spent,
                    cost_unknown=True,
                ) from exc
            except Exception as exc:
                if not self.client_reads:
                    raise
                raise LLMError(
                    f"Anthropic client error ({type(exc).__name__})",
                    usage=spent,
                    cost_unknown=True,
                ) from exc
            retry_order = None
            try:
                searches = self._collect(response, result)
                if calls:
                    calls[-1]["response"] = diagnostics.response_shape(response, searches)
                # Anthropic requires the original search result blocks and encrypted
                # citation indices on later turns. Keep every pause and client fetch round.
                result.turn_messages.append(
                    {
                        "role": "assistant",
                        "content": response.model_dump(mode="json", exclude_none=True)["content"],
                    }
                )
            except Exception as exc:  # the call is billed: keep the usage read so far
                billed = len(result.usage) > len(spent)
                raise LLMError(
                    f"unreadable Anthropic response ({type(exc).__name__})"
                    + ("" if self.client_reads else f": {exc}"),
                    usage=tuple(result.usage),
                    cost_unknown=not billed,
                ) from exc
            if response.stop_reason == "refusal":
                refusal_kind = getattr(getattr(response, "stop_details", None), "category", None)
                raise LLMRefusal(
                    f"{response.model} declined (category: {refusal_kind})",
                    usage=tuple(result.usage),
                )
            if response.stop_reason in CUT_OFF:
                raise LLMError(
                    f"answer cut off ({response.stop_reason}, max_tokens={max_tokens})",
                    usage=tuple(result.usage),
                )
            container_id = getattr(getattr(response, "container", None), "id", None)
            if container_id:
                continuation["container"] = container_id
            if self.programmatic_reader:
                # Claude may announce the program alongside a direct client call
                # and return its container only once the program starts running.
                for block in response.content:
                    if block.type == "server_tool_use" and block.name == "code_execution":
                        programs.add(block.id)
                    elif block.type == "code_execution_tool_result":
                        programs.discard(block.tool_use_id)
            client_round = (
                self.client_reads
                and response.stop_reason in {"tool_use", "pause_turn"}
                and any(b.type == "tool_use" for b in response.content)
            )
            paused = response.stop_reason == "pause_turn"
            # Settle once even when a pause carries a client request. This
            # happens before local page I/O and before funding another call.
            if (client_round or paused) and settle_request:
                await settle_request(tuple(result.usage))
            if client_round or paused:
                if result.text.strip():
                    preambles.append(result.text)
                result.text = ""
            if client_round:
                # Preserve native search results and any opaque provider blocks verbatim.
                messages.append({"role": "assistant", "content": response.content})
                results = await self._read_pages(
                    response.content,
                    readable_urls,
                    reads,
                    tuple(result.usage),
                    programs if "container" in continuation else set(),
                )
                messages.append({"role": "user", "content": results})
                result.turn_messages.append(messages[-1])
                direct_chars += _direct_page_chars(messages[-1:])
                continue
            if not paused:
                if response.stop_reason != "end_turn":
                    raise LLMError(
                        f"incomplete Claude response ({response.stop_reason})",
                        usage=tuple(result.usage),
                    )
                break
            if self.client_reads:
                readable_urls.update(c.url for c in result.citations if c.kind == "search_result")
            # The server-side loop paused: send the turn back so the server continues it.
            messages.append({"role": "assistant", "content": response.content})
        if not result.text.strip():
            raise LLMError("empty answer", usage=tuple(result.usage))
        if preambles:
            result.text = "\n\n".join([*preambles, result.text])
        if self.client_reads:
            result.raw.append(
                {
                    "brao_page_reads": reads,
                    "search_sources": list(
                        dict.fromkeys(c.url for c in result.citations if c.kind == "search_result")
                    ),
                    "search_queries": [a.query for a in result.actions if a.kind == "search"],
                }
            )
        return result

    def _collect(self, response: Any, result: BlackBoxResult) -> int:
        # usage first: if anything below cannot be read, the call is still accounted for
        usage = response.usage
        result.usage.append(
            Usage(
                "llm",
                "anthropic",
                self.item,
                input_tokens=usage.input_tokens or 0,
                output_tokens=usage.output_tokens or 0,
                cache_read_tokens=usage.cache_read_input_tokens or 0,
                cache_write_tokens=usage.cache_creation_input_tokens or 0,
            )
        )
        tools = getattr(usage, "server_tool_use", None)
        searches = (tools.web_search_requests or 0) if tools is not None else 0
        fetches = (tools.web_fetch_requests or 0) if tools is not None else 0
        if searches:
            result.usage.append(Usage("tool", "anthropic", "anthropic_web_search", units=searches))
        if fetches:
            result.usage.append(Usage("tool", "anthropic", "anthropic_web_fetch", units=fetches))
        result.model = response.model
        result.raw.append(response.model_dump(mode="json"))
        texts: list[str] = []
        for block in response.content:
            kind = block.type
            if kind == "text":
                texts.append(block.text)
                for citation in getattr(block, "citations", None) or []:
                    url = getattr(citation, "url", None)
                    if url:
                        result.citations.append(
                            Citation(url, "answer", getattr(citation, "title", None))
                        )
            elif kind == "server_tool_use":
                if block.name == "web_search":
                    result.actions.append(Action("search", query=str(block.input.get("query"))))
                elif block.name == "web_fetch":
                    result.actions.append(Action("fetch", url=str(block.input.get("url"))))
            elif kind == "web_search_tool_result" and isinstance(block.content, list):
                for item in block.content:
                    result.citations.append(Citation(item.url, "search_result", item.title))
            elif kind == "web_fetch_tool_result":
                url = getattr(block.content, "url", None)
                if url:
                    result.citations.append(Citation(url, "fetched", None))
        # Text blocks are pieces of one answer (citations split it mid-sentence): no separators.
        result.text += "".join(texts)
        return int(searches)
