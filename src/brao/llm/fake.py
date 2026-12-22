"""A scripted LLM for tests (no network): answers come from a function of the prompt."""

from __future__ import annotations

from collections.abc import Callable

from brao.budget.pricing import Usage
from brao.llm.base import Completion, LLMRefusal


class FakeLLM:
    def __init__(
        self,
        respond: Callable[[str], str],
        *,
        served_model: str | None = None,
        tokens_per_call: tuple[int, int] = (100, 50),
    ) -> None:
        self.respond = respond
        self.served_model = served_model
        self.tokens_per_call = tokens_per_call
        self.prompts: list[str] = []

    async def complete(
        self,
        prompt: str,
        *,
        model: str,
        max_tokens: int,
        effort: str | None = None,
    ) -> Completion:
        self.prompts.append(prompt)
        text = self.respond(prompt)
        provider, _, _ = model.partition("/")
        input_tokens, output_tokens = self.tokens_per_call
        usage = Usage(
            "llm", provider, model, input_tokens=input_tokens, output_tokens=output_tokens
        )
        if text == "<refuse>":
            raise LLMRefusal("fake refusal", usage=(usage,))
        return Completion(text, self.served_model or model.split("/", 1)[-1], (usage,))
