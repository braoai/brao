"""Answer a saved buyer question in Responses with a frozen, turn-local tool result."""

from __future__ import annotations

import re
from typing import Any

from brao.config.calibration import Provider
from brao.config.hashing import canonical_json
from brao.llm.base import LLMError
from brao.llm.openai import create_response, response_text, response_usage
from brao.runners.blackbox.base import BlackBoxResult

TOOL = {
    "type": "function",
    "name": "recorded_web_sources",
    "description": "Retrieve recorded web passages for the current buyer question.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}


def passage(text: str, query: str, limit: int | None) -> str:
    """Choose one contiguous window by distinct matching terms, breaking ties in source order."""
    if limit is None or len(text) <= limit or not limit:
        return text[:limit]
    words = set(re.findall(r"\w{3,}", query.casefold()))
    stride = max(1, limit // 2)
    offsets = [*range(0, len(text) - limit, stride), len(text) - limit]
    start = max(
        offsets,
        key=lambda i: len(
            words.intersection(re.findall(r"\w{3,}", text[i : i + limit].casefold()))
        ),
    )
    return text[start : start + limit]


def question_input(prompt: str, evidence: dict[str, Any] | None, turn: int) -> list[dict[str, str]]:
    items = [{"role": "user", "content": prompt}]
    if evidence is None:
        return items
    # Give each original action a separate function result. Stable IDs are
    # unique across the full conversation, including repeated URLs.
    by_action = "web_search_calls" in evidence
    for i, payload in enumerate(evidence.get("web_search_calls", [evidence]), 1):
        call_id = f"call_brao_sources_{turn}" + (f"_{i}" if by_action else "")
        items.extend(
            [
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "recorded_web_sources",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": canonical_json(payload),
                },
            ]
        )
    return items


class OpenAIGraybox:
    provider = "openai"
    localized = False

    def __init__(
        self, config: Provider, evidence: dict[str, Any] | None, turn: int, client: Any
    ) -> None:
        self.config = config
        self.model = config.model.removeprefix("openai/")
        self.evidence = evidence
        self.turn = turn
        self.client = client

    async def run(
        self,
        prompt: str,
        *,
        location: str | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> BlackBoxResult:
        current = question_input(prompt, self.evidence, self.turn)
        items = [*(history or []), *current]
        options: dict[str, Any] = {}
        if any(item.get("type") == "function_call" for item in items):
            options.update(tools=[TOOL], tool_choice="none")
        response = await create_response(
            self.client,
            model=self.model,
            input=items,
            reasoning={"effort": self.config.reasoning},
            **options,
        )
        record = response_usage(response, self.config.model)
        usage = [record] if record else []
        text = response_text(response, tuple(usage))
        if not text:
            raise LLMError("empty graybox answer", usage=tuple(usage), cost_unknown=not usage)
        return BlackBoxResult(
            text,
            response.model,
            usage=usage,
            raw=[response.model_dump(mode="json")],
            turn_messages=[
                *current,
                *response.model_dump(mode="json", exclude_none=True)["output"],
            ],
        )
