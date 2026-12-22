"""Text adapters for OpenAI and Gemini (shortlist extraction) against stand-in clients."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai._gaos.types.interactions import Interaction
from openai.types.responses import Response

from brao.errors import ConfigError
from brao.llm.anthropic import AnthropicLLM
from brao.llm.base import LLMError, LLMRefusal
from brao.llm.factory import make_llm
from brao.llm.google import GeminiLLM
from brao.llm.openai import OpenAILLM


def openai_response(content: list[dict[str, Any]], status: str = "completed") -> Response:
    return Response.model_validate(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 1,
            "model": "gpt-6.1-sol",
            "status": status,
            "output": [
                {
                    "type": "message",
                    "id": "m",
                    "role": "assistant",
                    "status": "completed",
                    "content": content,
                }
            ],
            "usage": {
                "input_tokens": 300,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens": 40,
                "output_tokens_details": {"reasoning_tokens": 10},
                "total_tokens": 340,
            },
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
    )


class OpenAIStandIn:
    def __init__(self, reply: Response) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []
        self.responses = self

    async def create(self, **kwargs: Any) -> Response:
        self.calls.append(kwargs)
        return self.reply


def test_openai_text_completion() -> None:
    stand_in = OpenAIStandIn(
        openai_response([{"type": "output_text", "text": "{}", "annotations": []}])
    )
    llm = OpenAILLM()
    llm._client = stand_in
    completion = asyncio.run(
        llm.complete("Extract", model="openai/gpt-6.1-sol", max_tokens=2000, effort="low")
    )
    assert completion.text == "{}"
    (call,) = stand_in.calls
    assert call == {
        "model": "gpt-6.1-sol",
        "input": "Extract",
        "max_output_tokens": 2000,
        "reasoning": {"effort": "low"},
        "store": False,
    }
    (usage,) = completion.usage
    assert (usage.item, usage.input_tokens, usage.output_tokens) == ("openai/gpt-6.1-sol", 300, 40)


def test_openai_refusal() -> None:
    stand_in = OpenAIStandIn(openai_response([{"type": "refusal", "refusal": "no"}]))
    llm = OpenAILLM()
    llm._client = stand_in
    with pytest.raises(LLMRefusal):
        asyncio.run(llm.complete("Extract", model="openai/gpt-6.1-sol", max_tokens=10))


def gemini_interaction(text: str | None, status: str = "completed") -> Interaction:
    steps = (
        []
        if text is None
        else [{"type": "model_output", "content": [{"type": "text", "text": text}]}]
    )
    return Interaction.model_validate(
        {
            "id": "int_1",
            "status": status,
            "model": "gemini-3.8-flash",
            "steps": steps,
            "usage": {
                "total_input_tokens": 300,
                "total_output_tokens": 40,
                "total_thought_tokens": 60,
            },
        }
    )


class GeminiStandIn:
    def __init__(self, reply: Interaction) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(interactions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs: Any) -> Interaction:
        self.calls.append(kwargs)
        return self.reply


def test_gemini_text_completion() -> None:
    stand_in = GeminiStandIn(gemini_interaction("{}"))
    llm = GeminiLLM()
    llm._client = stand_in
    completion = asyncio.run(
        llm.complete("Extract", model="gemini/gemini-3.8-flash", max_tokens=2000, effort="low")
    )
    assert completion.text == "{}"
    (call,) = stand_in.calls
    assert call["generation_config"] == {"max_output_tokens": 2000, "thinking_level": "low"}
    assert "tools" not in call
    assert call["store"] is False
    (usage,) = completion.usage
    assert (usage.input_tokens, usage.output_tokens) == (300, 100)  # thinking billed as output


def test_only_structured_extraction_requests_a_json_schema() -> None:
    schema = {"type": "object", "required": ["company_mention"]}
    stand_in = GeminiStandIn(gemini_interaction("{}"))
    llm = GeminiLLM()
    llm._client = stand_in
    asyncio.run(
        llm.complete_json(
            "Extract", model="gemini/test", max_tokens=2000, effort="low", schema=schema
        )
    )
    asyncio.run(llm.complete("Buyer's question", model="gemini/test", max_tokens=2000))
    structured, ordinary = stand_in.calls
    assert structured["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": schema,
    }
    assert "response_format" not in ordinary


def test_gemini_incomplete_and_empty() -> None:
    llm = GeminiLLM()
    llm._client = GeminiStandIn(gemini_interaction("{", status="incomplete"))
    with pytest.raises(LLMError, match="incomplete"):
        asyncio.run(llm.complete("x", model="gemini/gemini-3.8-flash", max_tokens=10))
    llm._client = GeminiStandIn(gemini_interaction(None))
    with pytest.raises(LLMError, match="empty"):
        asyncio.run(llm.complete("x", model="gemini/gemini-3.8-flash", max_tokens=10))


def test_factory_picks_the_adapter_by_prefix() -> None:
    assert isinstance(make_llm("anthropic/claude-sonnet-5-5"), AnthropicLLM)
    assert isinstance(make_llm("openai/gpt-6.1-sol"), OpenAILLM)
    assert isinstance(make_llm("gemini/gemini-3.8-flash", "MY_GEMINI_KEY"), GeminiLLM)
    with pytest.raises(ConfigError):
        make_llm("mistral/large")


def test_missing_key_is_an_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        asyncio.run(OpenAILLM().complete("x", model="openai/gpt-6.1-sol", max_tokens=10))
