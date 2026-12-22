"""Plain text completions through the official Anthropic SDK (Messages API).

Request shape per the current docs (Claude API skill / platform.claude.com, checked 2026-11-09):
- no `temperature`/`top_p`/`top_k`: API version 2026-10-21 (the SDK default) rejects them;
- reasoning depth via `output_config.effort`; thinking blocks are skipped, only text is returned;
- `stop_reason == "refusal"` is checked before reading content; server-side fallbacks
  (`fallbacks="default"`, beta `server-side-fallback-2026-07-01`) let another model answer a
  declined request, and the model that answered is reported so it is recorded with the output;
- usage is taken per model from `usage.iterations` when present (a fallback adds an iteration).
Docs: https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
"""

from __future__ import annotations

import os
from typing import Any

from brao.budget.pricing import Usage
from brao.llm.base import Completion, LLMError, LLMRefusal
from brao.llm.errors import api_error

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def anthropic_client(api_key_env: str, *, timeout: float = 600.0, retries: int = 5) -> Any:
    try:
        import anthropic
    except ImportError as exc:
        raise LLMError("could not import the Anthropic SDK, a dependency of brao") from exc
    key = os.environ.get(api_key_env)
    if not key:
        raise LLMError(f"set the {api_key_env} environment variable (secrets come only from env)")
    return anthropic.AsyncAnthropic(api_key=key, max_retries=retries, timeout=timeout)


def _usage(response: Any) -> tuple[Usage, ...]:
    def record(model: str, part: Any) -> Usage:
        return Usage(
            "llm",
            "anthropic",
            f"anthropic/{model}",
            input_tokens=part.input_tokens or 0,
            output_tokens=part.output_tokens or 0,
            cache_read_tokens=part.cache_read_input_tokens or 0,
            cache_write_tokens=part.cache_creation_input_tokens or 0,
        )

    iterations = getattr(response.usage, "iterations", None) or []
    per_model = [
        record(it.model or response.model, it)
        for it in iterations
        if getattr(it, "type", None) in ("message", "fallback_message")
    ]
    return tuple(per_model) or (record(response.model, response.usage),)


class AnthropicLLM:
    def __init__(self, api_key_env: str = "ANTHROPIC_API_KEY", *, fallbacks: bool = True) -> None:
        self.api_key_env = api_key_env
        self.fallbacks = fallbacks
        self._client: Any = None

    async def complete_json(
        self, prompt: str, *, model: str, max_tokens: int, effort: str, schema: dict[str, Any]
    ) -> Completion:
        from brao.llm.litellm import supports_strict_schema

        # Unsupported models still see the complete contract in the extraction
        # prompt. Do not retry a chargeable request when a provider rejects it.
        native = schema if supports_strict_schema(model) else None
        return await self.complete(
            prompt, model=model, max_tokens=max_tokens, effort=effort, schema=native
        )

    async def complete(
        self,
        prompt: str,
        *,
        model: str,
        max_tokens: int,
        effort: str | None = None,
        schema: dict[str, Any] | None = None,
    ) -> Completion:
        import anthropic

        if self._client is None:
            self._client = anthropic_client(self.api_key_env)
        bare = model.removeprefix("anthropic/")
        kwargs: dict[str, Any] = {
            "model": bare,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if effort is not None:
            kwargs["output_config"] = {"effort": effort}
        if schema is not None:
            kwargs.setdefault("output_config", {})["format"] = {
                "type": "json_schema",
                "schema": anthropic.transform_schema(schema),
            }
        if self.fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        try:
            response = await self._client.beta.messages.create(**kwargs)
        except anthropic.APIStatusError as exc:
            raise api_error("anthropic", exc) from exc
        except anthropic.APIError as exc:  # connection, timeout, unreadable response
            raise LLMError(
                f"Anthropic API call failed ({type(exc).__name__}): {exc}", cost_unknown=True
            ) from exc
        usage = _usage(response)
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise LLMRefusal(
                f"{response.model} declined the request (category: {category})", usage=usage
            )
        if response.stop_reason == "max_tokens":
            raise LLMError(f"answer cut off at max_tokens={max_tokens}", usage=usage)
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text.strip():
            raise LLMError("empty answer", usage=usage)
        return Completion(text=text, model=response.model, usage=usage)
