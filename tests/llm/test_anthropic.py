"""The Anthropic adapter against a stand-in client (no network): request shape and answers."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from brao.llm.anthropic import FALLBACK_BETA, AnthropicLLM
from brao.llm.base import LLMError, LLMRefusal


def usage(**overrides: Any) -> SimpleNamespace:
    fields = {
        "input_tokens": 120,
        "output_tokens": 80,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "iterations": None,
    }
    return SimpleNamespace(**(fields | overrides))


def response(**overrides: Any) -> SimpleNamespace:
    fields = {
        "model": "claude-sonnet-5-5",
        "stop_reason": "end_turn",
        "stop_details": None,
        "content": [
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="Hello"),
        ],
        "usage": usage(),
    }
    return SimpleNamespace(**(fields | overrides))


class StandIn:
    def __init__(self, reply: SimpleNamespace) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.reply


def complete(llm: AnthropicLLM, stand_in: StandIn, effort: str | None = "low") -> Any:
    llm._client = stand_in
    return asyncio.run(
        llm.complete(
            "Write a brief", model="anthropic/claude-sonnet-5-5", max_tokens=4000, effort=effort
        )
    )


def test_request_shape_follows_the_current_api() -> None:
    stand_in = StandIn(response())
    result = complete(AnthropicLLM(), stand_in)
    (call,) = stand_in.calls
    assert call["model"] == "claude-sonnet-5-5"
    assert "temperature" not in call  # rejected by API version 2026-10-21
    assert call["output_config"] == {"effort": "low"}
    assert call["betas"] == [FALLBACK_BETA]
    assert call["fallbacks"] == "default"
    assert call["messages"] == [{"role": "user", "content": "Write a brief"}]
    assert result.text == "Hello"  # thinking blocks are skipped
    assert result.model == "claude-sonnet-5-5"
    (record,) = result.usage
    assert (record.item, record.input_tokens, record.output_tokens) == (
        "anthropic/claude-sonnet-5-5",
        120,
        80,
    )


def test_without_effort_or_fallbacks() -> None:
    stand_in = StandIn(response())
    complete(AnthropicLLM(fallbacks=False), stand_in, effort=None)
    (call,) = stand_in.calls
    assert "output_config" not in call
    assert "fallbacks" not in call
    assert "betas" not in call


def test_fallback_usage_is_split_per_model() -> None:
    iterations = [
        SimpleNamespace(
            type="message",
            model="claude-sonnet-5-5",
            input_tokens=100,
            output_tokens=5,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        SimpleNamespace(
            type="fallback_message",
            model="claude-opus-5-5",
            input_tokens=100,
            output_tokens=60,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    ]
    result = complete(
        AnthropicLLM(),
        StandIn(response(model="claude-opus-5-5", usage=usage(iterations=iterations))),
    )
    assert [u.item for u in result.usage] == [
        "anthropic/claude-sonnet-5-5",
        "anthropic/claude-opus-5-5",
    ]
    assert result.model == "claude-opus-5-5"  # the model that answered is reported


def test_refusal_raises_with_the_billed_usage() -> None:
    refused = response(
        stop_reason="refusal", stop_details=SimpleNamespace(category="cyber"), content=[]
    )
    with pytest.raises(LLMRefusal, match="cyber") as info:
        complete(AnthropicLLM(), StandIn(refused))
    assert info.value.usage[0].input_tokens == 120


def test_truncated_and_empty_answers_are_errors() -> None:
    with pytest.raises(LLMError, match="max_tokens"):
        complete(AnthropicLLM(), StandIn(response(stop_reason="max_tokens")))
    with pytest.raises(LLMError, match="empty"):
        complete(
            AnthropicLLM(), StandIn(response(content=[SimpleNamespace(type="text", text="  ")]))
        )


def test_missing_key_is_reported_without_a_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BRAO_TEST_ANTHROPIC_KEY", raising=False)
    llm = AnthropicLLM("BRAO_TEST_ANTHROPIC_KEY")
    with pytest.raises(LLMError, match="set the BRAO_TEST_ANTHROPIC_KEY"):
        asyncio.run(llm.complete("x", model="anthropic/claude-sonnet-5-5", max_tokens=10))
