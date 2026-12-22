from __future__ import annotations

import asyncio
import copy
import json

import pytest

from brao.config.calibration import Whitebox
from brao.llm.base import LLMError, LLMRefusal
from brao.prompts import read_template, template_path
from brao.runners.whitebox.agent import run_agent
from brao.runners.whitebox.model import Turn
from brao.storage.blobs import BlobStore
from brao.web.layer import WebLayer
from brao.web.recording import RecordingStore, ReplayError
from brao.web.search import SearchRequest, SearchResult


def config(**changes):
    return Whitebox(
        search="brave",
        results_k=10,
        max_fetches=1,
        page_chars=100,
        max_steps=3,
    ).model_copy(update=changes)


def call(name, argument, value, id="one"):
    return {
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps({argument: value})},
    }


class Scripted:
    def __init__(self, messages, reason="stop"):
        self.messages = iter(messages)
        self.seen = []
        self.tools_seen = []
        self.reason = reason

    async def turn(self, messages, tools):
        self.seen.append(copy.deepcopy(messages))
        self.tools_seen.append(copy.deepcopy(tools))
        message = next(self.messages)
        return Turn(message, "fake", (), self.reason, message)


def test_shipped_prompt_leaves_research_to_the_model(tmp_path):
    history = [
        {"role": "user", "content": "How do I edit a template?"},
        {"role": "assistant", "content": "Open the template in the editor."},
    ]
    question = "What happens when I save it?"
    model = Scripted([{"role": "assistant", "content": "The draft is saved."}])
    web = WebLayer(
        mode="live",
        recording="",
        contract={},
        source={},
        store=RecordingStore(tmp_path, BlobStore.local(tmp_path / "blobs")),
    )
    result = asyncio.run(
        run_agent(
            question,
            system=read_template(template_path("whitebox_system", tmp_path)),
            config=config(),
            web=web,
            country="US",
            turn=model.turn,
            history=history,
        )
    )

    [messages] = model.seen
    [tools] = model.tools_seen
    assert messages[1:] == [*history, {"role": "user", "content": question}]
    assert [t["function"]["name"] for t in tools] == ["search", "fetch", "finish"]
    instructions = " ".join(
        [messages[0]["content"], *(t["function"]["description"] for t in tools)]
    ).lower()
    for cue in (
        "the user is evaluating",
        "research the request",
        "compare options against",
        "cite the urls",
        "citing sources",
        "enough evidence",
        "state material evidence gaps",
        "search and fetch are optional",
    ):
        assert cue not in instructions
    assert result.text == "The draft is saved."
    assert result.steps == 1
    assert web.events == []


def test_malformed_final_tool_result_is_excluded_from_restart_checkpoints(tmp_path):
    model = Scripted(
        [
            {
                "role": "assistant",
                "tool_calls": [{"id": "bad", "function": {"name": "finish", "arguments": "{}"}}],
            },
            {"role": "assistant", "tool_calls": [call("finish", "answer", "Splunk")]},
        ]
    )
    saved = []

    async def remember(reply):
        saved.append(reply.message)

    async def run():
        web = WebLayer(
            mode="live",
            recording="",
            store=RecordingStore(tmp_path, BlobStore.local(tmp_path / "blobs")),
            contract={},
            source={},
            search=None,
            fetcher=None,
        )
        kw = {
            "system": "system",
            "config": config(max_steps=1),
            "web": web,
            "country": "US",
            "turn": model.turn,
            "accepted_turn": remember,
        }
        with pytest.raises(LLMError, match="max_steps"):
            await run_agent("Which product?", **kw)
        assert not saved
        assert (await run_agent("Which product?", **kw)).text == "Splunk"
        assert len(saved) == 1

    asyncio.run(run())


def test_record_then_replay_whole_agent_preserves_user_and_signed_fields(tmp_path):
    store = RecordingStore(tmp_path / "snapshots", BlobStore.local(tmp_path / "blobs"))
    contract = {"fetch": {"page_chars": 100}}
    signed = {
        "role": "assistant",
        "tool_calls": [call("search", "query", "Analytics")],
        "provider_specific_fields": {"thought_signature": "keep-exactly"},
    }
    scripted = [
        signed,
        {
            "role": "assistant",
            "tool_calls": [call("finish", "answer", "Consider Splunk. https://example.com")],
        },
    ]
    count = 0

    async def search(query):
        nonlocal count
        count += 1
        return SearchResult(
            SearchRequest("brave", "brave", query, "US", "en", 10, 20, {}), status="empty"
        )

    async def run():
        first = Scripted(scripted)
        live = WebLayer(
            mode="record",
            store=store,
            recording="a" * 64,
            contract=contract,
            source={},
            search=search,
        )
        a = await run_agent(
            "EXACT buyer query",
            system="system",
            config=config(),
            web=live,
            country="US",
            turn=first.turn,
        )
        second = Scripted(scripted)
        replay = WebLayer(
            mode="replay", store=store, recording="a" * 64, contract=contract, source={}
        )
        b = await run_agent(
            "EXACT buyer query",
            system="system",
            config=config(),
            web=replay,
            country="US",
            turn=second.turn,
        )
        assert a.text == b.text
        assert first.seen == second.seen
        assert second.seen[0][1] == {"role": "user", "content": "EXACT buyer query"}
        assert second.seen[1][2] == signed
        assert (
            json.loads(second.seen[1][-1]["content"])["_brao_limits"]["model_turns_remaining"] == 2
        )
        assert count == 1

    asyncio.run(run())


def test_multiple_tools_cannot_exceed_web_cap(tmp_path):
    count = 0

    async def search(query):
        nonlocal count
        count += 1
        return SearchResult(
            SearchRequest("brave", "brave", query, "US", "en", 10, 20, {}), status="empty"
        )

    async def run():
        model = Scripted(
            [
                {
                    "role": "assistant",
                    "tool_calls": [call("search", "query", "Analytics", str(i)) for i in range(7)],
                },
                {"role": "assistant", "content": "Final"},
            ]
        )
        layer = WebLayer(
            mode="live",
            store=RecordingStore(tmp_path, BlobStore.local(tmp_path)),
            recording="a" * 64,
            contract={},
            source={},
            search=search,
        )
        result = await run_agent(
            "query",
            system="system",
            config=config(max_steps=2),
            web=layer,
            country="US",
            turn=model.turn,
        )
        assert result.tool_errors == 5
        assert count == 2
        assert [t["function"]["name"] for t in model.tools_seen[-1]] == ["finish"]
        limits = json.loads(model.seen[-1][-1]["content"])["_brao_limits"]
        assert limits["web_calls_remaining"] == limits["page_fetches_remaining"] == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    ("message", "reason", "error"),
    [
        ({"role": "assistant", "refusal": "no"}, "stop", LLMRefusal),
        ({"role": "assistant", "content": "cut"}, "length", LLMError),
        ({"role": "assistant", "content": ""}, "stop", LLMError),
    ],
)
def test_bad_final_is_not_done(tmp_path, message, reason, error):
    async def run():
        model = Scripted([message], reason)
        layer = WebLayer(
            mode="live",
            store=RecordingStore(tmp_path, BlobStore.local(tmp_path)),
            recording="a" * 64,
            contract={},
            source={},
        )
        with pytest.raises(error):
            await run_agent(
                "query", system="system", config=config(), web=layer, country="US", turn=model.turn
            )

    asyncio.run(run())


def test_replay_divergence_propagates_out_of_agent(tmp_path):
    store = RecordingStore(tmp_path, BlobStore.local(tmp_path / "blobs"))
    store.start("a" * 64, {}, source={})
    store.seal("a" * 64, 0)

    async def run():
        model = Scripted(
            [{"role": "assistant", "tool_calls": [call("search", "query", "missing")]}]
        )
        layer = WebLayer(mode="replay", store=store, recording="a" * 64, contract={}, source={})
        with pytest.raises(ReplayError, match="no recorded"):
            await run_agent(
                "query", system="system", config=config(), web=layer, country="US", turn=model.turn
            )

    asyncio.run(run())


@pytest.mark.parametrize("max_steps", [1, 3, 15])
def test_last_turn_is_reserved_for_final_answer_with_exact_budget(tmp_path, max_steps):
    calls = []

    async def search(query):
        calls.append(query)
        return SearchResult(
            SearchRequest("brave", "brave", query, "US", "en", 10, 20, {}), status="empty"
        )

    async def run():
        model = Scripted(
            [
                {"role": "assistant", "tool_calls": [call("search", "query", "Analytics", str(i))]}
                for i in range(max_steps - 1)
            ]
            + [{"role": "assistant", "tool_calls": [call("finish", "answer", "Final answer")]}]
        )
        layer = WebLayer(
            mode="live",
            store=RecordingStore(tmp_path, BlobStore.local(tmp_path)),
            recording="a" * 64,
            contract={},
            source={},
            search=search,
        )
        result = await run_agent(
            "EXACT query",
            system="system",
            config=config(max_steps=max_steps),
            web=layer,
            country="US",
            turn=model.turn,
        )
        assert result.text == "Final answer"
        assert result.steps == max_steps
        assert len(model.seen) == max_steps
        assert len(calls) == max_steps - 1
        for messages in model.seen:
            assert messages[1] == {"role": "user", "content": "EXACT query"}
        assert [t["function"]["name"] for t in model.tools_seen[-1]] == ["finish"]
        if max_steps > 1:
            limits = json.loads(model.seen[-1][-1]["content"])["_brao_limits"]
            assert limits == {
                "model_turns_remaining": 1,
                "web_calls_remaining": 0,
                "page_fetches_remaining": 0,
                "final_answer_only": True,
            }

    asyncio.run(run())


def test_final_turn_never_dispatches_hallucinated_search(tmp_path):
    async def forbidden(query):
        pytest.fail("final turn dispatched a paid search")

    async def run():
        model = Scripted(
            [{"role": "assistant", "tool_calls": [call("search", "query", "Analytics")]}]
        )
        layer = WebLayer(
            mode="live",
            store=RecordingStore(tmp_path, BlobStore.local(tmp_path)),
            recording="a" * 64,
            contract={},
            source={},
            search=forbidden,
        )
        with pytest.raises(LLMError, match="final-answer turn"):
            await run_agent(
                "query",
                system="system",
                config=config(max_steps=1),
                web=layer,
                country="US",
                turn=model.turn,
            )
        assert len(model.seen) == 1

    asyncio.run(run())
