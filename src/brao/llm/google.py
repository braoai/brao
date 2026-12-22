"""Plain text completions with Gemini through the Interactions API (no tools).

`thinking_level` sets the reasoning depth; temperature is not sent (deprecated and ignored from
Gemini 3.6 Flash on); `store=False` keeps nothing on Google's side.
Docs: https://aistudio.google.com/docs/thinking, https://aistudio.google.com/docs/whats-new-gemini-3.6
"""

from __future__ import annotations

from typing import Any

from brao.llm.base import Completion, LLMError
from brao.llm.google_client import create_interaction, gemini_client, interaction_usage


class GeminiLLM:
    def __init__(self, api_key_env: str = "GEMINI_API_KEY") -> None:
        self.api_key_env = api_key_env
        self._client: Any = None

    async def complete(
        self,
        prompt: str,
        *,
        model: str,
        max_tokens: int,
        effort: str | None = None,
    ) -> Completion:
        return await self._complete(prompt, model, max_tokens, effort, None)

    async def complete_json(
        self, prompt: str, *, model: str, max_tokens: int, effort: str, schema: dict[str, Any]
    ) -> Completion:
        return await self._complete(prompt, model, max_tokens, effort, schema)

    async def _complete(
        self,
        prompt: str,
        model: str,
        max_tokens: int,
        effort: str | None,
        schema: dict[str, Any] | None,
    ) -> Completion:
        if self._client is None:
            self._client = gemini_client(self.api_key_env)
        bare = model.removeprefix("gemini/")
        config: dict[str, Any] = {"max_output_tokens": max_tokens}
        if effort is not None:
            config["thinking_level"] = effort
        options = (
            {"response_format": {"type": "text", "mime_type": "application/json", "schema": schema}}
            if schema is not None
            else {}
        )
        interaction = await create_interaction(
            self._client, model=bare, input=prompt, generation_config=config, store=False, **options
        )
        usage = tuple(interaction_usage(interaction, f"gemini/{bare}"))
        text = interaction_text(interaction)
        check_status(interaction, usage, max_tokens)
        if not text.strip():
            raise LLMError("empty answer", usage=usage)
        return Completion(text=text, model=str(interaction.model or bare), usage=usage)


def interaction_text(interaction: Any) -> str:
    parts = [
        block.text
        for step in interaction.steps or []
        if step.type == "model_output"
        for block in step.content or []
        if block.type == "text"
    ]
    return "\n".join(parts).strip()


def check_status(interaction: Any, usage: tuple[Any, ...], max_tokens: int) -> None:
    """Raise unless the interaction completed (statuses per the Interaction resource docs)."""
    status = interaction.status
    if status == "completed":
        return
    errors = "; ".join(f"{e.code}: {e.message}" for e in interaction.errors or [])
    if status == "incomplete":
        raise LLMError(f"answer incomplete (max_output_tokens={max_tokens}) {errors}", usage=usage)
    raise LLMError(f"interaction {status}: {errors or 'no details'}", usage=usage)
