"""LiteLLM tool calling for the white-box agent."""

from __future__ import annotations

from typing import Any, Protocol

from brao.config.calibration import Provider, check_prefix
from brao.llm.litellm import Turn as Turn
from brao.llm.litellm import chat_completion


class ToolModel(Protocol):
    async def turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn: ...


class LiteLLMModel:
    def __init__(self, provider: Provider) -> None:
        check_prefix(provider.name, provider.model)
        self.provider = provider

    async def turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
        wb = self.provider.whitebox
        assert wb is not None
        return await chat_completion(
            self.provider,
            messages,
            tools=tools,
            tool_choice="auto",
            parallel_tool_calls=False,
            reasoning_effort=self.provider.reasoning,
            max_tokens=wb.max_output_tokens,
        )
