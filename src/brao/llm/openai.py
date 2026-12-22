"""Plain text completions through the official OpenAI SDK (Responses API, no tools).

`reasoning.effort` sets the reasoning depth; no temperature; `store=False`.
Docs: https://developers.openai.com/api/reference/resources/responses/methods/create
"""

from __future__ import annotations

import os
from typing import Any

from brao.budget.pricing import Usage
from brao.llm.base import Completion, LLMError, LLMRefusal
from brao.llm.errors import api_error


def openai_client(api_key_env: str, *, timeout: float = 600.0, retries: int = 5) -> Any:
    try:
        import openai
    except ImportError as exc:
        raise LLMError("could not import the OpenAI SDK, a dependency of brao") from exc
    key = os.environ.get(api_key_env)
    if not key:
        raise LLMError(f"set the {api_key_env} environment variable (secrets come only from env)")
    return openai.AsyncOpenAI(api_key=key, max_retries=retries, timeout=timeout)


async def create_response(client: Any, **body: Any) -> Any:
    import openai

    try:
        return await client.responses.create(store=False, **body)
    except openai.APIStatusError as exc:
        raise api_error("openai", exc) from exc
    except openai.APIError as exc:  # connection, timeout, unreadable response
        raise LLMError(
            f"OpenAI API call failed ({type(exc).__name__}): {exc}", cost_unknown=True
        ) from exc


def response_usage(response: Any, item: str) -> Usage | None:
    """Token usage as disjoint ledger fields (`input_tokens` includes cached and cache-write
    tokens; reasoning tokens are part of `output_tokens` and billed as output)."""
    usage = response.usage
    if usage is None:
        return None
    details = getattr(usage, "input_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    written = getattr(details, "cache_write_tokens", 0) or 0
    return Usage(
        "llm",
        "openai",
        item,
        input_tokens=max((usage.input_tokens or 0) - cached - written, 0),
        output_tokens=usage.output_tokens or 0,
        cache_read_tokens=cached,
        cache_write_tokens=written,
    )


def response_text(response: Any, usage: tuple[Usage, ...]) -> str:
    """Text of the message items; raises on refusal or an unfinished response."""
    unknown = not any(entry.kind == "llm" for entry in usage)
    if response.status != "completed":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        raise LLMError(f"response {response.status} ({reason})", usage=usage, cost_unknown=unknown)
    texts: list[str] = []
    for item in response.output:
        if item.type != "message":
            continue
        for part in item.content:
            if part.type == "refusal":
                raise LLMRefusal(
                    f"{response.model} declined: {part.refusal}", usage=usage, cost_unknown=unknown
                )
            if part.type == "output_text":
                texts.append(part.text)
    return "\n".join(texts).strip()


class OpenAILLM:
    def __init__(self, api_key_env: str = "OPENAI_API_KEY") -> None:
        self.api_key_env = api_key_env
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
        if self._client is None:
            self._client = openai_client(self.api_key_env)
        bare = model.removeprefix("openai/")
        body: dict[str, Any] = {"model": bare, "input": prompt, "max_output_tokens": max_tokens}
        if effort is not None:
            body["reasoning"] = {"effort": effort}
        if schema is not None:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "brao_entities",
                    "schema": schema,
                    "strict": True,
                }
            }
        response = await create_response(self._client, **body)
        record = response_usage(response, f"openai/{bare}")
        usage = (record,) if record else ()
        text = response_text(response, usage)
        if not text:
            raise LLMError("empty answer", usage=usage)
        return Completion(text=text, model=response.model, usage=usage)
