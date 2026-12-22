"""ChatGPT black box against a stand-in client returning real SDK `Response` objects."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from openai.types.responses import Response

from brao.llm.base import LLMError, LLMRefusal
from brao.runners.blackbox.openai import OpenAIBlackBox
from brao.storage.ledger import Citation

SEARCH = {
    "type": "web_search_call",
    "id": "ws_1",
    "status": "completed",
    "action": {
        "type": "search",
        "query": "best analytics",
        "queries": ["best analytics", "analytics for small teams"],
        "sources": [{"type": "url", "url": "https://www.g2.com/categories/analytics"}],
    },
}
OPEN = {
    "type": "web_search_call",
    "id": "ws_2",
    "status": "completed",
    "action": {"type": "open_page", "url": "https://www.splunk.com/pricing"},
}
FIND = {
    "type": "web_search_call",
    "id": "ws_3",
    "status": "completed",
    "action": {"type": "find_in_page", "url": "https://www.splunk.com/pricing", "pattern": "$"},
}
MESSAGE = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "content": [
        {
            "type": "output_text",
            "text": "Choose Splunk.",
            "annotations": [
                {
                    "type": "url_citation",
                    "url": "https://www.g2.com/categories/analytics",
                    "title": "G2",
                    "start_index": 0,
                    "end_index": 6,
                }
            ],
        }
    ],
}
USAGE = {
    "input_tokens": 5000,
    "input_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 500},
    "output_tokens": 800,
    "output_tokens_details": {"reasoning_tokens": 600},
    "total_tokens": 5800,
}


def response(output: list[dict[str, Any]], **extra: Any) -> Response:
    fields = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-6.1-sol-2026-10-01",
        "status": "completed",
        "output": output,
        "usage": USAGE,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": None,
        "top_p": None,
    }
    return Response.model_validate(fields | extra)


class StandIn:
    def __init__(self, reply: Response) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []
        self.responses = self

    async def create(self, **kwargs: Any) -> Response:
        self.calls.append(kwargs)
        return self.reply


def run(stand_in: StandIn, location: str | None = "US") -> Any:
    runner = OpenAIBlackBox(model="openai/gpt-6.1-sol", effort="medium", client=stand_in)
    return asyncio.run(runner.run("Which analytics tool?", location=location))


def test_request_shape() -> None:
    stand_in = StandIn(response([SEARCH, MESSAGE]))
    run(stand_in)
    (call,) = stand_in.calls
    assert call["model"] == "gpt-6.1-sol"
    assert call["input"] == "Which analytics tool?"  # no instructions: provider defaults
    assert "instructions" not in call
    assert "temperature" not in call
    assert "max_output_tokens" not in call
    assert "max_tool_calls" not in call
    assert call["tools"] == [
        {
            "type": "web_search",
            "user_location": {"type": "approximate", "country": "US"},
        }
    ]
    assert call["include"] == ["web_search_call.action.sources", "web_search_call.results"]
    assert call["reasoning"] == {"effort": "medium"}
    assert call["store"] is False


def test_no_location_sends_no_user_location() -> None:
    stand_in = StandIn(response([MESSAGE]))
    run(stand_in, location=None)
    assert "user_location" not in stand_in.calls[0]["tools"][0]


def test_result_parsing_and_disjoint_usage() -> None:
    result = run(StandIn(response([SEARCH, OPEN, FIND, MESSAGE])))
    assert result.text == "Choose Splunk."
    assert result.model == "gpt-6.1-sol-2026-10-01"
    assert result.citations == [
        Citation("https://www.g2.com/categories/analytics", "search_result", None),
        Citation("https://www.splunk.com/pricing", "fetched", None),
        Citation("https://www.g2.com/categories/analytics", "answer", "G2"),
    ]
    assert [(a.kind, a.query) for a in result.actions] == [
        ("search", "best analytics"),
        ("search", "analytics for small teams"),
        ("open_page", None),
        ("find_in_page", "$"),
    ]
    llm, search = result.usage
    # input_tokens include cached and cache-write tokens: normalised to disjoint fields
    assert (llm.input_tokens, llm.cache_read_tokens, llm.cache_write_tokens) == (3500, 1000, 500)
    assert llm.output_tokens == 800  # reasoning tokens included, billed as output
    assert (search.item, search.units) == ("openai_web_search", 1)  # one search call


def test_reported_tool_usage_wins_over_counting() -> None:
    image_gen = {
        "input_tokens": 0,
        "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
        "output_tokens": 0,
        "total_tokens": 0,
    }
    tool_usage = {"web_search": {"num_requests": 3}, "image_gen": image_gen}
    reply = response([SEARCH, MESSAGE], tool_usage=tool_usage)
    result = run(StandIn(reply))
    assert result.usage[-1].units == 3


def test_no_sdk_retries_for_billed_search(monkeypatch) -> None:
    from brao.runners.blackbox import openai

    options = {}

    def client(env, **kwargs):
        options.update(kwargs)
        return StandIn(response([MESSAGE]))

    monkeypatch.setattr(openai, "openai_client", client)
    runner = OpenAIBlackBox(model="openai/gpt-6.1-sol", effort="high")
    asyncio.run(runner.run("Which?", location=None))
    assert options["retries"] == 0


def test_incomplete_response_without_token_usage_keeps_reservation() -> None:
    reply = response(
        [SEARCH],
        status="incomplete",
        usage=None,
        incomplete_details={"reason": "max_output_tokens"},
    )
    with pytest.raises(LLMError) as caught:
        run(StandIn(reply))
    assert caught.value.cost_unknown
    assert [entry.kind for entry in caught.value.usage] == ["tool"]


def test_refusal_incomplete_and_empty() -> None:
    refusal = {**MESSAGE, "content": [{"type": "refusal", "refusal": "no"}]}
    with pytest.raises(LLMRefusal) as refused:
        run(StandIn(response([refusal])))
    assert refused.value.usage
    incomplete = response(
        [SEARCH], status="incomplete", incomplete_details={"reason": "max_output_tokens"}
    )
    with pytest.raises(LLMError, match="max_output_tokens"):
        run(StandIn(incomplete))
    with pytest.raises(LLMError, match="empty answer"):
        run(StandIn(response([SEARCH])))


def test_unreachable_and_unreadable() -> None:
    import httpx2
    import openai

    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")

    class Failing(StandIn):
        async def create(self, **kwargs: Any) -> Response:
            raise openai.APIConnectionError(request=request)

    with pytest.raises(LLMError, match="APIConnectionError") as lost:
        run(Failing(response([MESSAGE])))
    assert lost.value.cost_unknown
    broken = response([MESSAGE]).model_copy(update={"output": None})
    with pytest.raises(LLMError, match="unreadable OpenAI response") as unreadable:
        run(StandIn(broken))
    assert not unreadable.value.cost_unknown
    assert unreadable.value.usage[0].input_tokens == 3500


def test_followup_uses_native_roles():
    stand_in = StandIn(response([MESSAGE]))
    model = OpenAIBlackBox(model="openai/demo", effort="medium", client=stand_in)
    history = [{"role": "user", "content": "First?"}, {"role": "assistant", "content": "A"}]
    asyncio.run(model.run("Second?", location=None, history=history))
    assert stand_in.calls[0]["input"] == [*history, {"role": "user", "content": "Second?"}]


@pytest.mark.parametrize("extra", [{}, {"results": None}, {"results": []}])
def test_optional_web_results_in_raw(extra):
    result = run(StandIn(response([{**SEARCH, **extra}, MESSAGE])))
    call = result.raw[0]["output"][0]
    assert {k: v for k, v in call.items() if k == "results"} == extra


def test_stateless_followup_replays_all_output_items_once():
    url = OPEN["action"]["url"]
    first = response(
        [
            {**SEARCH, "results": [{"type": "text_result", "url": url, "snippet": "Summary"}]},
            {**OPEN, "results": [{"type": "text_result", "url": url, "snippet": "Document"}]},
            {**FIND, "results": [{"type": "text_result", "url": url, "snippet": "Match"}]},
            MESSAGE,
        ]
    )
    original = response([SEARCH, OPEN, FIND, MESSAGE])
    stand_in = StandIn(first)
    model = OpenAIBlackBox(model="openai/gpt-6.1-sol", effort="medium", client=stand_in)
    answer = asyncio.run(model.run("First?", location=None))
    follow = asyncio.run(model.run("Second?", location=None, history=answer.turn_messages))
    assert stand_in.calls[1]["input"] == [
        {"role": "user", "content": "First?"},
        *original.model_dump(mode="json", exclude_none=True)["output"],
        {"role": "user", "content": "Second?"},
    ]
    assert len(follow.turn_messages) == 5
    assert [c["results"][0]["snippet"] for c in answer.raw[0]["output"][:-1]] == [
        "Summary",
        "Document",
        "Match",
    ]
    before = run(StandIn(original))
    assert (answer.text, answer.usage, answer.actions, answer.citations) == (
        before.text,
        before.usage,
        before.actions,
        before.citations,
    )
