"""Claude black box against a stand-in client returning real SDK `Message` objects (no network)."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import Message

from brao.llm.base import LLMError, LLMRefusal
from brao.runners.blackbox.anthropic import AnthropicBlackBox
from brao.storage.ledger import Citation

USAGE = {
    "input_tokens": 1000,
    "output_tokens": 200,
    "cache_read_input_tokens": 50,
    "cache_creation_input_tokens": 0,
    "server_tool_use": {"web_search_requests": 1, "web_fetch_requests": 1},
}
SEARCH = [
    {
        "type": "server_tool_use",
        "id": "srv_1",
        "name": "web_search",
        "input": {"query": "analytics"},
    },
    {
        "type": "web_search_tool_result",
        "tool_use_id": "srv_1",
        "content": [
            {
                "type": "web_search_result",
                "url": "https://www.g2.com/categories/analytics",
                "title": "Best Analytics",
                "encrypted_content": "opaque",
                "page_age": None,
            }
        ],
    },
]
FETCH = [
    {
        "type": "server_tool_use",
        "id": "srv_2",
        "name": "web_fetch",
        "input": {"url": "https://www.splunk.com/pricing"},
    },
    {
        "type": "web_fetch_tool_result",
        "tool_use_id": "srv_2",
        "content": {
            "type": "web_fetch_result",
            "url": "https://www.splunk.com/pricing",
            "retrieved_at": "2026-11-09T10:00:00Z",
            "content": {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": "page text"},
                "title": None,
                "citations": None,
            },
        },
    },
]
ANSWER = {
    "type": "text",
    "text": 'Go with Splunk.\n```json\n{"shortlist": [{"vendor": "Splunk", "rank": 1}]}\n```',
    "citations": [
        {
            "type": "web_search_result_location",
            "url": "https://www.g2.com/categories/analytics",
            "title": "Best Analytics",
            "encrypted_index": "opaque",
            "cited_text": "Splunk",
        }
    ],
}


def message(content: list[dict[str, Any]], stop: str = "end_turn", **extra: Any) -> Message:
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "stop_reason": stop,
            "stop_sequence": None,
            "content": content,
            "usage": USAGE,
            **extra,
        }
    )


class StandIn:
    def __init__(self, *replies: Message | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []
        self.messages = self
        self.models = self
        self.lookups = []

    async def retrieve(self, model):
        self.lookups.append(model)
        return SimpleNamespace(max_tokens=123456)

    async def create(self, **kwargs: Any) -> Message:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def run(stand_in: StandIn, location: str | None = "GB", **options: Any) -> Any:
    runner = AnthropicBlackBox(
        model="anthropic/claude-sonnet-5-5", effort="medium", client=stand_in, **options
    )
    return asyncio.run(runner.run("Which analytics tool?", location=location))


def test_request_uses_native_search_fetch_location_and_effort() -> None:
    stand_in = StandIn(message([*SEARCH, *FETCH, ANSWER]))
    run(stand_in)
    (call,) = stand_in.calls
    assert call["model"] == "claude-sonnet-5-5"
    assert stand_in.lookups == [call["model"]]
    assert call["max_tokens"] == 123456
    assert call["messages"] == [
        {"role": "user", "content": "Which analytics tool?"}
    ]  # no system prompt
    assert "system" not in call
    assert "temperature" not in call
    assert call["output_config"] == {"effort": "medium"}
    search, fetch = call["tools"]
    assert search == {
        "type": "web_search_20260209",
        "name": "web_search",
        "user_location": {"type": "approximate", "country": "GB"},
    }
    assert fetch == {"type": "web_fetch_20260209", "name": "web_fetch"}


def test_without_page_reading_or_location() -> None:
    stand_in = StandIn(message([ANSWER]))
    run(stand_in, location=None, page_reading=False)
    assert stand_in.calls[0]["tools"] == [{"type": "web_search_20260209", "name": "web_search"}]


@pytest.mark.parametrize("page_reading", [True, False])
def test_direct_native_tools_survive_pause_turn(page_reading: bool) -> None:
    stand_in = StandIn(message(SEARCH, "pause_turn"), message([ANSWER]))
    run(stand_in, tool_execution="direct", page_reading=page_reading)
    assert len(stand_in.calls) == 2
    for call in stand_in.calls:
        assert len(call["tools"]) == (2 if page_reading else 1)
        assert all(tool["allowed_callers"] == ["direct"] for tool in call["tools"])
        assert "tool_choice" not in call  # direct controls execution, not whether to search
    assert stand_in.calls[1]["tools"] == stand_in.calls[0]["tools"]


@pytest.mark.parametrize("field", ["allowed_domains", "blocked_domains"])
def test_domain_policy_is_retained_on_search_fetch_and_continuations(field: str) -> None:
    stand_in = StandIn(message(SEARCH, "pause_turn"), message([ANSWER]))
    run(stand_in, tool_execution="direct", **{field: ["SPLUNK.com", "microsoft.com"]})
    for call in stand_in.calls:
        assert call["messages"][0]["content"] == "Which analytics tool?"
        assert "tool_choice" not in call
        assert len(call["tools"]) == 2
        for tool in call["tools"]:
            assert tool[field] == ["microsoft.com", "splunk.com"]


def test_result_has_answer_citations_actions_and_usage() -> None:
    result = run(StandIn(message([*SEARCH, *FETCH, ANSWER])))
    assert result.text.startswith("Go with Splunk.")
    assert result.model == "claude-sonnet-5-5"
    assert result.citations == [
        Citation("https://www.g2.com/categories/analytics", "search_result", "Best Analytics"),
        Citation("https://www.splunk.com/pricing", "fetched", None),
        Citation("https://www.g2.com/categories/analytics", "answer", "Best Analytics"),
    ]
    assert [(a.kind, a.query, a.url) for a in result.actions] == [
        ("search", "analytics", None),
        ("fetch", None, "https://www.splunk.com/pricing"),
    ]
    llm, search, fetch = result.usage
    assert (llm.item, llm.input_tokens, llm.output_tokens, llm.cache_read_tokens) == (
        "anthropic/claude-sonnet-5-5",
        1000,
        200,
        50,
    )
    assert (search.item, search.units) == ("anthropic_web_search", 1)
    assert (fetch.item, fetch.units) == ("anthropic_web_fetch", 1)
    assert result.raw[0]["id"] == "msg_1"  # the full response, for the audit blob


def test_pause_turn_sends_the_turn_back_and_collects_both_parts() -> None:
    stand_in = StandIn(message(SEARCH, stop="pause_turn"), message([ANSWER]))
    result = run(stand_in)
    first, second = stand_in.calls
    assert len(first["messages"]) == 1
    user, assistant = second["messages"]
    assert user == first["messages"][0]
    assert assistant["role"] == "assistant"
    assert [b.type for b in assistant["content"]] == ["server_tool_use", "web_search_tool_result"]
    assert len(result.usage) == 6  # each response is billed: (llm, search, fetch) × 2
    assert result.text.startswith("Go with Splunk.")


def test_native_continues_through_many_pauses_and_keeps_all_usage() -> None:
    replies = [message(SEARCH, stop="pause_turn") for _ in range(20)]
    stand_in = StandIn(*replies, message([ANSWER]))
    result = run(stand_in)
    assert len(result.usage) == 3 * len(stand_in.calls) == 63
    assert result.text == ANSWER["text"]
    assert stand_in.lookups == ["claude-sonnet-5-5"]
    for call in stand_in.calls:
        assert all("max_uses" not in tool for tool in call["tools"])
        assert call["max_tokens"] == 123456


def test_native_pause_preamble_alone_does_not_count_as_an_answer() -> None:
    preamble = {"type": "text", "text": "Let me check."}
    with pytest.raises(LLMError, match="empty answer") as caught:
        run(StandIn(message([preamble, *SEARCH], "pause_turn"), message([])))
    assert len(caught.value.usage) == 6


def test_refusal_and_cut_off_answers_fail_with_their_usage() -> None:
    with pytest.raises(LLMRefusal) as refused:
        run(StandIn(message([], stop="refusal")))
    assert refused.value.usage
    with pytest.raises(LLMError, match="max_tokens"):
        run(StandIn(message([ANSWER], stop="max_tokens")))
    with pytest.raises(LLMError, match="empty answer"):
        run(StandIn(message(SEARCH)))


def test_api_errors_become_llm_errors() -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.APIConnectionError(request=request)
    with pytest.raises(LLMError, match="APIConnectionError") as caught:
        run(StandIn(error))
    assert caught.value.cost_unknown  # a lost connection may still be billed


@pytest.mark.parametrize("finished", [True, False])
def test_stream_requires_complete_receipt_with_search_history(finished):
    class Streaming(StandIn):
        @asynccontextmanager
        async def stream(self, **kwargs):
            exhausted = False

            async def events():
                nonlocal exhausted
                yield SimpleNamespace(type="text", text="partial")
                if finished:
                    yield SimpleNamespace(type="message_stop", message=await self.create(**kwargs))
                exhausted = True

            yield events()
            assert exhausted

    answer = message([*SEARCH, *FETCH, ANSWER])
    if finished:
        streamed = run(Streaming(answer))
        assert streamed == run(StandIn(answer))
    else:
        with pytest.raises(LLMError, match=r"connection error.*message_stop") as caught:
            run(Streaming(answer))
        assert caught.value.cost_unknown


def test_unknown_model_output_size_never_sends_a_guessed_limit() -> None:
    stand_in = StandIn(message([ANSWER]))

    async def missing(model):
        return SimpleNamespace(max_tokens=None)

    stand_in.models = SimpleNamespace(retrieve=missing)
    with pytest.raises(LLMError, match="did not report max_tokens") as error:
        run(stand_in)
    assert not error.value.cost_unknown
    assert not stand_in.calls


def test_context_window_stop_is_a_cut_off() -> None:
    with pytest.raises(LLMError, match="model_context_window_exceeded"):
        run(StandIn(message([ANSWER], stop="model_context_window_exceeded")))


def test_text_blocks_join_without_separators() -> None:
    pieces = [
        {"type": "text", "text": "Splunk fits ", "citations": None},
        {**ANSWER, "text": "your team"},
        {"type": "text", "text": ".", "citations": None},
    ]
    assert run(StandIn(message(pieces))).text == "Splunk fits your team."


def test_unreadable_responses_keep_the_billed_usage() -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    invalid = anthropic.APIResponseValidationError(
        response=httpx2.Response(200, request=request), body=None
    )
    with pytest.raises(LLMError) as unreadable:
        run(StandIn(invalid))
    assert unreadable.value.cost_unknown  # answered, so billed, but the usage is unreadable
    broken = message([ANSWER]).model_copy(update={"content": None})  # usage readable, content not
    with pytest.raises(LLMError, match="unreadable Anthropic response") as partial:
        run(StandIn(broken))
    assert not partial.value.cost_unknown
    assert partial.value.usage[0].input_tokens == 1000


def test_followup_uses_native_roles():
    stand_in = StandIn(message([ANSWER]))
    model = AnthropicBlackBox(model="anthropic/demo", effort="medium", client=stand_in)
    history = [{"role": "user", "content": "First?"}, {"role": "assistant", "content": "A"}]
    asyncio.run(model.run("Second?", location=None, history=history))
    assert stand_in.calls[0]["messages"] == [*history, {"role": "user", "content": "Second?"}]


def test_client_may_repeat_reads_of_observed_urls() -> None:
    url = SEARCH[1]["content"][0]["url"]
    calls = []

    async def read_page(address: str) -> tuple[str, dict[str, Any]]:
        calls.append(address)
        return "A public passage", {"url": address, "status": "ok"}

    def read(key: str, address: str) -> dict[str, Any]:
        return {"type": "tool_use", "name": "web_fetch", "id": key, "input": {"url": address}}

    stand_in = StandIn(
        message(
            [
                *SEARCH,
                read("first", url),
                read("second", url),
                read("unseen", "https://different.example/"),
            ],
            "tool_use",
        ),
        message([ANSWER], usage={**USAGE, "server_tool_use": None}),
    )
    result = run(stand_in, page_reader=read_page, tool_execution="direct")
    assert calls == [url, url]
    first, second = stand_in.calls
    assert [t["name"] for t in first["tools"]] == ["web_search", "web_fetch"]
    assert second["tools"] == first["tools"]
    assert [b["is_error"] for b in second["messages"][-1]["content"]] == [False, False, True]
    assert [b["status"] for b in result.raw[-1]["brao_page_reads"]] == [
        "ok",
        "ok",
        "unobserved_url",
    ]
    assert result.raw[-1]["search_sources"] == [url]


def test_followup_keeps_search_fetch_and_opaque_citation_across_a_pause():
    stand_in = StandIn(
        message(SEARCH, "pause_turn"),
        message([*FETCH, ANSWER]),
        message([{"type": "text", "text": "Second reply."}]),
    )
    model = AnthropicBlackBox(model="anthropic/demo", effort="medium", client=stand_in)
    first = asyncio.run(model.run("First?", location=None))
    second = asyncio.run(model.run("Second?", location=None, history=first.turn_messages))
    sent = stand_in.calls[-1]["messages"]
    assert sent[0] == {"role": "user", "content": "First?"}
    assert sent[1]["content"][1]["content"][0]["encrypted_content"] == "opaque"
    assert sent[2]["content"][1]["content"]["content"]["source"]["data"] == "page text"
    assert sent[2]["content"][-1]["citations"][0]["encrypted_index"] == "opaque"
    assert sent[3] == {"role": "user", "content": "Second?"}
    assert not second.actions
    assert not second.citations
    assert len(second.turn_messages) == 2


def test_graybox_may_read_a_prior_search_result_but_not_an_invented_assistant_url():
    url = SEARCH[1]["content"][0]["url"]
    seen = []

    async def read_page(address):
        seen.append(address)
        return "page A", {"url": address, "status": "ok"}

    other = "https://unknown.example/"
    first = message([*SEARCH, {"type": "text", "text": other}])
    second = message(
        [
            {"type": "tool_use", "id": str(i), "name": "web_fetch", "input": {"url": link}}
            for i, link in enumerate((url, other))
        ],
        "tool_use",
    )
    client = StandIn(first, second, message([ANSWER]))
    runner = AnthropicBlackBox(
        model="demo", effort="medium", client=client, page_reader=read_page, tool_execution="direct"
    )
    original = asyncio.run(runner.run("First?", location=None))
    next_turn = asyncio.run(runner.run("Read it.", location=None, history=original.turn_messages))
    assert seen == [url]
    assert [r["is_error"] for r in next_turn.turn_messages[2]["content"]] == [False, True]
    assert next_turn.raw[-1]["search_sources"] == []


EXECUTION = "code_execution_20260120"
CONTAINER = {"id": "container-1", "expires_at": "2027-01-01T00:00:00Z"}
PROGRAM = {
    "type": "server_tool_use",
    "id": "program-1",
    "name": "code_execution",
    "input": {"code": 'page = await web_fetch({"url": url})'},
}
CALLER = {"type": EXECUTION, "tool_id": PROGRAM["id"]}
READ = {
    "type": "tool_use",
    "name": "web_fetch",
    "id": "read-1",
    "input": {"url": SEARCH[1]["content"][0]["url"]},
    "caller": CALLER,
}
NO_SEARCH = {**USAGE, "server_tool_use": None}


def program_output(encrypted=True):
    return {
        "type": "code_execution_tool_result",
        "tool_use_id": PROGRAM["id"],
        "content": {
            "stderr": "",
            "content": [],
            "return_code": 0,
            **(
                {"type": "encrypted_code_execution_result", "encrypted_stdout": "opaque"}
                if encrypted
                else {"type": "code_execution_result", "stdout": "filtered"}
            ),
        },
    }


@pytest.mark.parametrize("same_program", [True, False])
def test_program_receives_page_and_can_finish_after_last_search(same_program):
    async def programmatic(url):
        assert url == READ["input"]["url"]
        return " " * 36_606 + "certificate", {"status": "ok"}

    search = [{**SEARCH[0], **({"caller": CALLER} if same_program else {})}, SEARCH[1]]
    first = message(
        [PROGRAM, *search, READ] if same_program else [*search, PROGRAM, READ],
        "tool_use",
        container=CONTAINER,
    )
    final = message([program_output(same_program), ANSWER], usage=NO_SEARCH)
    client = StandIn(first, final)
    result = run(
        client,
        programmatic_reader=programmatic,
    )
    start, resume = client.calls
    assert start["tools"] == resume["tools"]
    assert "max_uses" not in start["tools"][0]
    assert start["tools"][1]["allowed_callers"] == [EXECUTION]
    assert start["tools"][2] == {"type": EXECUTION, "name": "code_execution"}
    assert "system" not in start
    assert "tool_choice" not in start
    assert resume["container"] == CONTAINER["id"]
    assert resume["messages"][-2] == first.to_param()
    [tool_result] = resume["messages"][-1]["content"]
    assert "is_error" not in tool_result
    assert tool_result["tool_use_id"] == READ["id"]
    assert json.loads(tool_result["content"])["content"]["source"]["data"][36_606:] == "certificate"
    [receipt] = result.raw[-1]["brao_page_reads"]
    assert receipt["caller"] == EXECUTION
    assert receipt["program_id"] == PROGRAM["id"]
    assert receipt["search_in_same_program"] is same_program
    assert receipt["return_code"] == 0
    assert receipt["stdout_chars"] == (None if same_program else len("filtered"))
    assert receipt["program_result"] == final.content[0].content.type
    assert (
        result.turn_messages[-1]["content"][0]["content"] == program_output(same_program)["content"]
    )
    assert result.text == ANSWER["text"]


@pytest.mark.parametrize("explicit_caller", [True, False])
def test_python_only_refuses_direct_call_then_recovers(explicit_caller):
    seen = []

    async def read(url):
        seen.append(url)
        return "from Python", {"status": "ok"}

    direct = {key: value for key, value in READ.items() if key != "caller"}
    direct["id"] = "denied"
    if explicit_caller:
        direct["caller"] = {"type": "direct"}
    client = StandIn(
        message([*SEARCH, direct], "tool_use", container=CONTAINER),
        message([PROGRAM, READ], "tool_use", container=CONTAINER, usage=NO_SEARCH),
        message([program_output(False), ANSWER], usage=NO_SEARCH),
    )
    result = run(client, programmatic_reader=read)
    start, retry, finish = client.calls
    assert "tool_choice" not in retry
    assert start["tools"] == retry["tools"] == finish["tools"]
    assert retry["tools"][1]["allowed_callers"] == [EXECUTION]
    assert retry["container"] == CONTAINER["id"]
    assert retry["messages"][-1]["content"][0]["is_error"]
    assert seen == [READ["input"]["url"]]
    denied, supplied = result.raw[-1]["brao_page_reads"]
    assert denied["status"] == "caller_not_allowed"
    assert denied["caller"] == "direct"
    assert supplied["caller"] == EXECUTION
    assert supplied["status"] == "ok"


def test_python_only_finishes_after_unexpected_direct_request():
    async def read(url):
        pytest.fail("No direct access")

    invalid = {**READ, "caller": {"type": "direct"}, "input": {"url": ["bad"]}}
    client = StandIn(
        message([*SEARCH, invalid], "tool_use", container=CONTAINER),
        message([ANSWER], usage=NO_SEARCH),
    )
    result = run(client, programmatic_reader=read)
    assert "tool_choice" not in client.calls[1]
    assert client.calls[1]["tools"][1]["allowed_callers"] == [EXECUTION]
    [receipt] = result.raw[-1]["brao_page_reads"]
    assert receipt["status"] == "caller_not_allowed"
    assert receipt["url"] == ""


def test_programmatic_calls_cannot_guess_links_in_sibling_results():
    next_url = "https://www.g2.com/next"
    calls = []

    async def reader(url):
        calls.append(url)
        return next_url, {"status": "ok"}

    client = StandIn(
        message(
            [*SEARCH, PROGRAM, READ, {**READ, "id": "guessed", "input": {"url": next_url}}],
            "tool_use",
            container=CONTAINER,
        ),
        message(
            [{**READ, "id": "follow", "input": {"url": next_url}}],
            "tool_use",
            container=CONTAINER,
            usage=NO_SEARCH,
        ),
        message(
            [program_output(), {**READ, "id": "direct", "caller": {"type": "direct"}}],
            "tool_use",
            container=CONTAINER,
            usage=NO_SEARCH,
        ),
        message([ANSWER], usage=NO_SEARCH),
    )
    result = run(client, programmatic_reader=reader)
    assert calls == [READ["input"]["url"], next_url]
    failed = client.calls[1]["messages"][-1]["content"][1]
    assert failed["tool_use_id"] == "guessed"
    assert json.loads(failed["content"])["error_code"] == "url_not_in_prior_context"
    assert "is_error" not in failed
    reads = result.raw[-1]["brao_page_reads"]
    assert [r["status"] for r in reads] == ["ok", "unobserved_url", "ok", "caller_not_allowed"]
    assert reads[-1]["caller"] == "direct"
    assert "program_id" not in reads[-1]


@pytest.mark.parametrize("case", ["missing_container", "unknown_program", "direct"])
def test_invalid_program_cannot_trigger_fetch(case):
    async def reader(url):
        pytest.fail("Unexpected client fetch")

    client = StandIn(
        message(
            [*SEARCH, *([] if case == "unknown_program" else [PROGRAM]), READ],
            "tool_use",
            container=None if case == "missing_container" else CONTAINER,
        )
    )
    with pytest.raises(LLMError, match="reader caller") as error:
        run(
            client,
            page_reader=reader if case == "direct" else None,
            programmatic_reader=reader if case != "direct" else None,
            tool_execution="direct" if case == "direct" else "provider_default",
        )
    assert error.value.usage
    if case == "direct":
        assert [t["name"] for t in client.calls[0]["tools"]] == ["web_search", "web_fetch"]
        assert client.calls[0]["tools"][0]["allowed_callers"] == ["direct"]


def test_program_capable_reader_keeps_search_and_container_on_denied_direct_call():
    async def unexpected(url):
        pytest.fail("A direct read must not use a program's larger buffer")

    client = StandIn(
        message(
            [
                PROGRAM,
                {**SEARCH[0], "caller": CALLER},
                SEARCH[1],
                program_output(),
                {**READ, "caller": {"type": "direct"}},
            ],
            "tool_use",
            container=CONTAINER,
        ),
        message([ANSWER], usage=NO_SEARCH),
    )
    run(client, programmatic_reader=unexpected)
    assert client.calls[1]["container"] == CONTAINER["id"]
    assert client.calls[1]["tools"] == client.calls[0]["tools"]


def test_denied_direct_read_can_precede_a_program_and_late_container():
    async def programmatic(url):
        return "full", {"status": "ok"}

    client = StandIn(
        message(
            [ANSWER, PROGRAM, {**READ, "id": "direct", "caller": {"type": "direct"}}],
            "tool_use",
            usage=NO_SEARCH,
        ),
        message(
            [{**SEARCH[0], "caller": CALLER}, SEARCH[1], READ], "tool_use", container=CONTAINER
        ),
        message([program_output(), {"type": "text", "text": "Second statement."}], usage=NO_SEARCH),
    )
    result = run(client, programmatic_reader=programmatic)
    first, second, third = client.calls
    assert "container" not in second
    assert third["container"] == CONTAINER["id"]
    assert first["tools"] == second["tools"] == third["tools"]
    # Answer citations do not make a new URL readable. The next tool result does.
    assert second["messages"][-1]["content"][0]["is_error"]
    assert (
        json.loads(third["messages"][-1]["content"][0]["content"])["content"]["source"]["data"]
        == "full"
    )
    assert result.text == ANSWER["text"] + "\n\nSecond statement."
    assert result.citations[0].kind == "answer"


def test_search_tool_stays_available_after_direct_searches():
    async def reader(url):
        return "text", {"status": "ok"}

    client = StandIn(
        message(
            [
                {**SEARCH[0], "caller": {"type": "direct"}},
                SEARCH[1],
                {**READ, "caller": {"type": "direct"}},
            ],
            "tool_use",
        ),
        message([ANSWER], usage=NO_SEARCH),
    )
    run(client, page_reader=reader, tool_execution="direct")
    assert client.calls[1]["tools"] == client.calls[0]["tools"]


def test_caught_json_error_is_scoped_to_the_matching_page():
    from brao.runners.blackbox.claude_diagnostics import record_program_results

    data = program_output(encrypted=False)
    data["content"]["stdout"] = (
        "ERR https://example.com/a Expecting value: line 1 column 1 (char 0)\n"
        "Ordinary article: JSONDecodeError: Expecting value: line 1 column 1 (char 0)"
    )
    reads = [
        {"program_id": data["tool_use_id"], "url": f"https://example.com/{key}", "status": "ok"}
        for key in ["a", "ab", "A"]
    ]
    record_program_results([{"content": [data]}], reads)
    assert reads[0]["output_status"] == "output_available"
    assert reads[0]["processing_error"] == "reported_json_decode_error"
    assert reads[1]["processing_error"] is None
    assert reads[2]["processing_error"] is None
    assert "Ordinary article" not in str(reads)


def test_processing_error_matches_literal_input_even_after_url_cleanup():
    from brao.runners.blackbox.claude_diagnostics import record_program_results

    data = program_output(encrypted=False)
    url = "https://example.com/a?utm_source=ABC"
    data["content"]["stdout"] = f"Error: {url} Expecting value: line 1 column 1 (char 0)"
    read = {
        "tool_use_id": READ["id"],
        "program_id": data["tool_use_id"],
        "url": "https://example.com/a",
        "status": "ok",
    }
    record_program_results([{"content": [{**READ, "input": {"url": url}}, data]}], [read])
    assert read["processing_error"] == "reported_json_decode_error"
    assert url not in str(read)


def test_client_fetch_error_cannot_authorize_a_guessed_url_on_next_turn():

    from brao.runners.blackbox.anthropic import _readable_urls

    async def never(url):
        pytest.fail("unknown URL should not reach the reader")

    runner = AnthropicBlackBox(
        model="claude",
        effort="high",
        programmatic_reader=never,
        client=StandIn(
            message([PROGRAM, READ], "tool_use", usage=NO_SEARCH, container=CONTAINER),
            message([program_output(), {"type": "text", "text": "Done"}], usage=NO_SEARCH),
        ),
    )
    result = asyncio.run(runner.run("Read a page", location=None))
    payload = result.turn_messages[2]["content"][0]
    error = json.loads(payload["content"])
    assert error == {
        "type": "web_fetch_tool_result_error",
        "error_code": "url_not_in_prior_context",
    }
    assert "is_error" not in payload
    assert not _readable_urls(result.turn_messages)
    payload["content"] = json.dumps({**error, "url": "https://example.com/guess"})
    assert not _readable_urls(result.turn_messages)


async def document_reader(url):
    return "document", {"status": "ok"}


def _parallel_error(reason):
    response = httpx2.Response(
        400, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    )
    return anthropic.BadRequestError(
        reason, response=response, body={"type": "invalid_request_error", "message": reason}
    )


def _missing_results(ids):
    names = ", ".join(ids)
    return (
        f"messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: {names}. "
        "Each `tool_use` block must have a corresponding `tool_result` block in the next message."
    )


PREFILL = (
    "This model does not support assistant message prefill. "
    "The conversation must end with a user message."
)


@pytest.mark.parametrize(
    ("waiting_first", "siblings", "num_reads"),
    [(True, 1, 1), (False, 1, 1), (True, 2, 1), (True, 1, 3)],
)
def test_claude_recovers_rejected_parallel_batch_once_and_saves_accepted_history(
    waiting_first, siblings, num_reads
):
    """The SDK received all results. The validator rejected the block order."""
    seen, reservations, settlements = [], [], []

    async def read(url):
        seen.append(url)
        return "private document", {"status": "ok"}

    async def admit(usage, direct):
        reservations.append(len(usage))

    async def settle(usage):
        settlements.append(len(usage))

    prefix = [*SEARCH, {**PROGRAM, "id": "earlier"}, {**program_output(), "tool_use_id": "earlier"}]
    finished = [{**PROGRAM, "id": f"sibling-{i}"} for i in range(siblings)]
    outputs = [{**program_output(), "tool_use_id": p["id"]} for p in finished]
    # The sibling may itself have failed. Retain its status and diagnostic.
    outputs[0]["content"].update(return_code=1, stderr="private error")
    reads = [{**READ, "id": f"read-{i}"} for i in range(num_reads)]
    original = (
        [PROGRAM, *finished, *reads, *outputs]
        if waiting_first
        else [*finished, PROGRAM, *outputs, *reads]
    )
    rejection = _missing_results([r["id"] for r in reads]) if waiting_first else PREFILL
    first = message([*prefix, *original], "tool_use", container=CONTAINER)
    client = StandIn(
        first,
        _parallel_error(rejection),
        message([program_output(False), ANSWER], usage=NO_SEARCH),
        message([{"type": "text", "text": "Next reply."}], usage=NO_SEARCH),
    )
    runner = AnthropicBlackBox(
        model="claude",
        effort="high",
        programmatic_reader=read,
        client=client,
    )
    result = asyncio.run(
        runner.run("Query", location=None, before_request=admit, settle_request=settle)
    )
    assert result.text == ANSWER["text"]
    assert seen == [READ["input"]["url"]] * num_reads
    assert len(reservations) == 2
    assert reservations[1:] == settlements
    assert sum(u.kind == "llm" for u in result.usage) == 2
    _, rejected, accepted = client.calls
    assert rejected["messages"][1] == first.to_param()
    assert accepted["tools"] == rejected["tools"]
    assert accepted["container"] == rejected["container"] == CONTAINER["id"]
    assert accepted["messages"][-1] == rejected["messages"][-1]
    expected = message([*prefix, *finished, *outputs, PROGRAM, *reads])
    assert accepted["messages"][1] == expected.to_param()
    assert result.raw[0]["content"] == first.model_dump(mode="json")["content"]
    assert (
        result.turn_messages[1]["content"]
        == expected.model_dump(mode="json", exclude_none=True)["content"]
    )
    trace = runner.tool_trace
    assert trace["calls"][1]["http_status"] == 400
    recovery = trace["calls"][2]["request"]
    assert recovery["recovery"] == "completed_programs_first_v2"
    assert [first.content[i] for i in recovery["assistant_block_order"]] == expected.content
    assert trace["program_errors"][0]["program_id"] == "sibling-0"
    assert "opaque" not in str(trace)
    assert "private" not in str(trace)
    assert len(trace["pages"]) == num_reads
    asyncio.run(runner.run("Next?", location=None, history=result.turn_messages))
    assert client.calls[-1]["messages"][:-1] == result.turn_messages


@pytest.mark.parametrize(
    ("blocks", "reason"),
    [
        ([PROGRAM, READ], PREFILL),
        ([PROGRAM, READ], _missing_results(["read-1"])),
        ([], "irrelevant prefill and tool_result error"),
        ([], _missing_results(["unrelated"])),
        ([], "Credit balance is too low"),
    ],
)
def test_claude_does_not_reorder_unrelated_rejections(blocks, reason):
    batch = blocks or [
        PROGRAM,
        {**PROGRAM, "id": "sibling"},
        READ,
        {**program_output(), "tool_use_id": "sibling"},
    ]
    client = StandIn(
        message([*SEARCH, *batch], "tool_use", container=CONTAINER),
        _parallel_error(reason),
    )
    with pytest.raises(LLMError, match="400"):
        run(client, programmatic_reader=document_reader)
    assert len(client.calls) == 2


@pytest.mark.parametrize("waiting_first", [False, True])
def test_parallel_retry_keeps_search_and_fetch_with_suspended_program(waiting_first):
    seen = []

    async def read(url):
        seen.append(url)
        return "example text", {"status": "ok"}

    siblings = [{**PROGRAM, "id": f"other-{n}"} for n in range(2)]
    outputs = [{**program_output(), "tool_use_id": p["id"]} for p in siblings]
    nested = [{**SEARCH[0], "caller": CALLER}, SEARCH[1], {**READ, "name": "web_fetch"}]
    blocks = (
        [PROGRAM, *siblings, *nested, *outputs]
        if waiting_first
        else [*siblings, PROGRAM, *reversed(outputs), *nested]
    )
    first = message(blocks, "tool_use", container=CONTAINER)
    reason = _missing_results([READ["id"]]) if waiting_first else PREFILL
    client = StandIn(
        first, _parallel_error(reason), message([program_output(False), ANSWER], usage=NO_SEARCH)
    )
    runner = AnthropicBlackBox(
        model="claude",
        effort="high",
        programmatic_reader=read,
        client=client,
    )
    result = asyncio.run(runner.run("Query", location=None))
    assert result.text == ANSWER["text"]
    assert seen == [READ["input"]["url"]]
    _, rejected, accepted = client.calls
    expected = message([siblings[0], outputs[0], siblings[1], outputs[1], PROGRAM, *nested])
    assert rejected["messages"][1] == first.to_param()
    assert accepted["messages"][1] == expected.to_param()
    assert accepted["messages"][-1] == rejected["messages"][-1]
    assert accepted["container"] == rejected["container"] == CONTAINER["id"]
    assert result.raw[0]["content"] == first.model_dump(mode="json")["content"]
    assert (
        result.turn_messages[1]["content"]
        == expected.model_dump(mode="json", exclude_none=True)["content"]
    )
    calls = runner.tool_trace["calls"]
    assert calls[2]["request"]["recovery"] == "completed_programs_first_v2"
    assert (
        next(b for b in calls[0]["response"]["blocks"] if b.get("name") == "web_search")["caller"]
        == CALLER
    )
    assert "opaque" not in str(calls)


def test_parallel_retry_requires_matching_results_and_uninterrupted_programs():
    from brao.runners.blackbox.claude_continuation import parallel_retry

    body = {"error": {"type": "invalid_request_error", "message": PREFILL}}
    batch = [{**PROGRAM, "id": "s"}, PROGRAM, {**program_output(), "tool_use_id": "s"}, READ]
    output = {"type": "tool_result", "tool_use_id": READ["id"], "content": "page"}

    def order(blocks, results):
        return parallel_retry(
            body,
            [
                {"role": "user", "content": "Query"},
                {"role": "assistant", "content": blocks},
                {"role": "user", "content": results},
            ],
        )

    assert order(batch, [output]) == [0, 2, 1, 3]
    assert order(batch, [{**output, "tool_use_id": "wrong"}]) is None
    assert order(batch, []) is None
    assert order(batch, [output, output]) is None
    assert order([*batch[:2], *SEARCH, *batch[2:]], [output]) is None
    query = {**SEARCH[0], "caller": CALLER}
    valid = [*batch[:3], query, SEARCH[1], READ]
    assert order(valid, [output]) == [0, 2, 1, 3, 4, 5]
    for misplaced in (
        [query],
        [SEARCH[1]],
        SEARCH,
        [SEARCH[1], query],
        [{**query, "caller": {**CALLER, "tool_id": "s"}}, SEARCH[1]],
        [query, {**SEARCH[1], "tool_use_id": "other"}],
        [query, {**SEARCH[1], "caller": {**CALLER, "tool_id": "s"}}],
        [query, {**SEARCH[1], "caller": {"type": "direct"}}],
        [query, SEARCH[1], SEARCH[1]],
        [query, SEARCH[1], ANSWER],
        [{**query, "id": READ["id"]}, {**SEARCH[1], "tool_use_id": READ["id"]}],
    ):
        assert order([*batch[:3], *misplaced, READ], [output]) is None
    assert order([*batch[:2], ANSWER, *batch[2:]], [output]) is None
    assert order([*batch[:3], {**READ, "caller": {"type": "direct"}}], [output]) is None
    assert order([*batch[:2], {**batch[2], "tool_use_id": "other"}, READ], [output]) is None


def test_parallel_retry_does_not_loop_or_retry_transport_failures():
    first = message(
        [*SEARCH, PROGRAM, {**PROGRAM, "id": "s"}, READ, {**program_output(), "tool_use_id": "s"}],
        "tool_use",
        container=CONTAINER,
    )
    error = _parallel_error(_missing_results(["read-1"]))
    lost = anthropic.APIConnectionError(request=error.response.request)
    for failures in [(error, error), (lost,), (error, lost)]:
        client = StandIn(first, *failures)
        with pytest.raises(LLMError) as caught:
            run(client, programmatic_reader=document_reader)
        assert caught.value.cost_unknown == (failures[-1] is lost)
        assert len(client.calls) == len(failures) + 1
        assert sum(u.kind == "llm" for u in caught.value.usage) == 1


def test_client_fetch_rejects_mixed_readers():
    with pytest.raises(ValueError, match="one page reader"):
        run(
            StandIn(),
            page_reader=document_reader,
            programmatic_reader=document_reader,
        )


@pytest.mark.parametrize("reason", ["server_tool_limit", "detection_timeout"])
def test_client_fetch_program_failure_without_a_client_page_has_no_private_output(reason):
    from brao.report_cli import _page_program_errors

    program = program_output(encrypted=reason == "server_tool_limit")
    program["content"]["return_code"] = 1
    if reason == "server_tool_limit":
        program["content"]["stderr"] = "Server tool use limit exceeded during code execution."
    else:
        program["content"]["stdout"] = (
            '{"status": "detection_timeout", "error": "Detection timed out after 90.0s"}\n'
        )
    client = StandIn(message([PROGRAM, program, ANSWER]))
    runner = AnthropicBlackBox(
        model="claude",
        effort="high",
        programmatic_reader=document_reader,
        client=client,
    )
    asyncio.run(runner.run("Query", location=None))
    assert "opaque" not in str(runner.tool_trace)
    assert "stderr" not in str(runner.tool_trace)
    assert "Detection timed out" not in str(runner.tool_trace)
    attempt = {"status": "ok", **runner.tool_trace}
    turn = {"turn": 1, "boxes": {"graybox": {"tool_attempts": [attempt]}}}
    [error] = _page_program_errors({"turns": [turn]})
    assert error["processing_error"] == reason
    assert error["urls"] == []
    assert error["box"] == "graybox"
    attempt["status"] = "error"
    assert not _page_program_errors({"turns": [turn]})


def test_timeout_in_page_text_or_unavailable_output_is_not_a_program_timeout():
    from brao.runners.blackbox.claude_diagnostics import processing_error

    text = '{"status": "detection_timeout", "error": "Detection timed out after 90.0s"}'
    assert processing_error({"stdout": text, "return_code": 0}, "") is None
    for data in (None, "Article: " + text, '{"status": "detection_timeout"}'):
        assert processing_error({"stdout": data, "return_code": 1}, "") == "nonzero_exit"


def test_client_fetch_does_not_read_a_url_only_discovered_after_the_request():
    client = StandIn(
        message([PROGRAM, READ, *SEARCH], "tool_use", container=CONTAINER),
        message([program_output(), ANSWER], usage=NO_SEARCH),
    )
    result = run(client, programmatic_reader=document_reader)
    assert result.raw[-1]["brao_page_reads"][0]["status"] == "unobserved_url"


def test_client_fetch_preserves_tools_and_container_across_two_kinds_of_continuation():

    client = StandIn(
        message(SEARCH, "pause_turn", container=CONTAINER),
        message([PROGRAM, READ], "tool_use", container=CONTAINER),
        message([program_output(), ANSWER], usage=NO_SEARCH),
    )
    run(client, programmatic_reader=document_reader)
    initial, paused, resumed = client.calls
    assert initial["tools"] == paused["tools"] == resumed["tools"]
    assert "max_uses" not in initial["tools"][0]
    assert paused["messages"][-1]["role"] == "assistant"
    assert paused["container"] == resumed["container"] == CONTAINER["id"]
    assert [t["name"] for t in resumed["tools"]] == ["web_search", "web_fetch", "code_execution"]
    assert "tool_choice" not in resumed
    assert (
        json.loads(resumed["messages"][-1]["content"][0]["content"])["content"]["source"]["data"]
        == "document"
    )


@pytest.mark.parametrize("stop", ["tool_use", "pause_turn"])
def test_graybox_returns_twenty_reads_after_six_pauses(stop):
    client = StandIn(
        *[message(SEARCH, "pause_turn") for _ in range(6)],
        *[
            message(
                [*([PROGRAM] if i == 0 else []), {**READ, "id": f"read-{i}"}],
                stop,
                container=CONTAINER,
                usage=NO_SEARCH,
            )
            for i in range(20)
        ],
        message([program_output(), ANSWER], usage=NO_SEARCH),
    )
    result = run(client, programmatic_reader=document_reader)
    assert result.text == ANSWER["text"]
    assert len(client.calls) == 27
    assert all(c["tools"] == client.calls[0]["tools"] for c in client.calls)
    assert [r["status"] for r in result.raw[-1]["brao_page_reads"]] == ["ok"] * 20
    assert sum(i.item == "anthropic_web_search" for i in result.usage) == 6


@pytest.mark.parametrize("stop", ["end_turn", "tool_use", None])
def test_client_fetch_never_counts_a_preamble_as_the_final_answer(stop):
    preamble = {"type": "text", "text": "One moment"}
    client = StandIn(
        message([preamble, *SEARCH], "pause_turn"),
        message([preamble, PROGRAM] if stop != "end_turn" else [], stop, usage=NO_SEARCH),
    )
    with pytest.raises(LLMError, match=r"empty answer|incomplete Claude"):
        run(client, programmatic_reader=document_reader)


def test_attempt_paths_identify_public_pages_without_query_values_or_guesses():
    from brao.runners.blackbox.claude_diagnostics import page_attempts

    page, guess, userinfo = page_attempts(
        [
            {"returned": True, "url": "https://example.com/doc?token=test#private"},
            {"returned": False, "url": "https://example.com/guess"},
            {"returned": True, "url": "https://user:password@example.com/private"},
        ]
    )
    assert page == {"returned": True, "page_path": "https://example.com/doc"}
    assert "page_path" not in guess
    assert "page_path" not in userinfo


def test_web_fetch_redirects_are_discovered_only_after_the_batch():
    from brao.runners.blackbox.anthropic import _readable_urls

    seen = []
    final_url = "https://example.net/final"

    async def read(url):
        seen.append(url)
        return "Page", {"status": "ok", "url": url, "final_url": final_url}

    fetch = {**READ, "name": "web_fetch"}
    other = {**fetch, "id": "sibling", "input": {"url": final_url}}
    client = StandIn(
        message([*SEARCH, PROGRAM, fetch, other], "tool_use", container=CONTAINER),
        message([{**other, "id": "later"}], "tool_use", container=CONTAINER, usage=NO_SEARCH),
        message([program_output(), ANSWER], usage=NO_SEARCH),
    )
    result = run(client, programmatic_reader=read)
    assert seen == [READ["input"]["url"], final_url]
    assert final_url in _readable_urls(result.turn_messages)
    assert result.raw[-1]["brao_page_reads"][1]["status"] == "unobserved_url"


def test_web_fetch_versioned_wire_format_and_history():

    from brao.runners.blackbox.anthropic import _readable_urls

    address = READ["input"]["url"]
    unknown = "https://example.net/guess"

    async def read(url):
        assert url == address
        return "See https://example.net/allowed", {
            "status": "ok",
            "fetched_at": "2026-01-02T03:04:05Z",
            "title": "Test",
        }

    fetch = {**READ, "name": "web_fetch"}
    other = {**fetch, "id": "refused", "input": {"url": unknown}}
    client = StandIn(
        message([*SEARCH, PROGRAM, fetch, other], "tool_use", container=CONTAINER),
        message([program_output(), ANSWER], usage=NO_SEARCH),
    )
    result = run(client, programmatic_reader=read)
    _, spec, program = client.calls[0]["tools"]
    assert spec["name"] == "web_fetch"
    assert "type" not in spec
    assert spec["allowed_callers"] == [program["type"]]
    payload, rejected = result.turn_messages[2]["content"]
    assert json.loads(payload["content"]) == {
        "type": "web_fetch_result",
        "url": address,
        "retrieved_at": "2026-01-02T03:04:05Z",
        "content": {
            "type": "document",
            "title": "Test",
            "source": {
                "type": "text",
                "media_type": "text/plain",
                "data": "See https://example.net/allowed",
            },
        },
    }
    assert json.loads(rejected["content"]) == {
        "type": "web_fetch_tool_result_error",
        "error_code": "url_not_in_prior_context",
    }
    readable = _readable_urls(result.turn_messages)
    assert unknown not in readable
    assert "https://example.net/allowed" in readable


@pytest.mark.parametrize(
    ("status", "error"),
    [
        ("domain_blocked", "url_not_allowed"),
        ("unsupported_content", "unsupported_content_type"),
        ("error", "url_not_accessible"),
    ],
)
def test_web_fetch_direct_error_keeps_diagnostics_private(status, error):

    async def read(url):
        return "private diagnostic", {"status": status}

    fetch = {**READ, "name": "web_fetch", "caller": {"type": "direct"}}
    client = StandIn(message([*SEARCH, fetch], "tool_use"), message([ANSWER], usage=NO_SEARCH))
    result = run(client, page_reader=read, tool_execution="direct")
    assert client.calls[0]["tools"][1]["allowed_callers"] == ["direct"]
    [payload] = result.turn_messages[2]["content"]
    assert payload["is_error"]
    assert json.loads(payload["content"]) == {
        "type": "web_fetch_tool_result_error",
        "error_code": error,
    }
