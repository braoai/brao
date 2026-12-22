"""Shared LiteLLM request and usage accounting for tools and structured fact extraction."""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Protocol

from brao.budget.pricing import Usage
from brao.errors import ConfigError
from brao.llm.base import Completion, LLMError, LLMRefusal
from brao.llm.errors import api_error
from brao.llm.factory import make_llm
from brao.redact import register_secret_env


class ModelEndpoint(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def model(self) -> str: ...
    @property
    def api_key_env(self) -> str: ...


@dataclass
class Turn:
    message: dict[str, Any]
    model: str
    usage: tuple[Usage, ...]
    finish_reason: str
    raw: dict[str, Any]


def load_litellm() -> ModuleType:
    # Disable catalog downloads and telemetry before the library is first imported.
    os.environ["LITELLM_OFFLINE_MODE"] = "true"
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["DO_NOT_TRACK"] = "1"
    try:
        import litellm
    except ImportError as exc:
        raise ConfigError("could not import LiteLLM, a dependency of brao") from exc
    return litellm


def supports_strict_schema(model: str) -> bool:
    library = load_litellm()
    if model.startswith("anthropic/"):
        # Older Claude models can emulate a response format with an unconstrained tool.
        from litellm.utils import supports_native_structured_output

        return supports_native_structured_output(model)
    return bool(library.supports_response_schema(model))


async def chat_completion(
    provider: ModelEndpoint, messages: list[dict[str, Any]], **options: Any
) -> Turn:
    litellm = load_litellm()
    register_secret_env(provider.api_key_env)
    key = os.environ.get(provider.api_key_env)
    if not key:
        raise ConfigError(f"missing key in {provider.api_key_env}")
    # The native buyer uses Responses for this alias. LiteLLM's generic chat
    # adapter rejects its reasoning setting before sending the request.
    model = (
        "openai/responses/chat-latest" if provider.model == "openai/chat-latest" else provider.model
    )
    if model != provider.model:
        options["store"] = False
    try:
        response = await litellm.acompletion(
            model=model,
            api_key=key,
            messages=messages,
            **options,
            num_retries=0,
            max_retries=0,
            fallbacks=[],
            timeout=120,
            drop_params=False,
            caching=False,
            **{"no-log": True},
        )
    except Exception as exc:
        error = api_error(provider.name, exc)
        # Even exceptions without usage may represent a charged attempt; the caller's
        # durable reservation remains. Never expose an exception containing the API key.
        raise error from None
    try:
        raw = response.model_dump(mode="json", exclude_none=True)
        choice = raw["choices"][0]
        usage = raw.get("usage")
        records: tuple[Usage, ...] = ()
        if (
            isinstance(usage, dict)
            and type(usage.get("prompt_tokens")) is int
            and type(usage.get("completion_tokens")) is int
        ):
            details = usage.get("prompt_tokens_details") or {}
            cached = details.get("cached_tokens", usage.get("cache_read_input_tokens", 0)) or 0
            written = (
                details.get("cache_creation_tokens", usage.get("cache_creation_input_tokens", 0))
                or 0
            )
            values = (usage["prompt_tokens"], usage["completion_tokens"], cached, written)
            if any(type(n) is not int or n < 0 for n in values) or cached + written > values[0]:
                raise ValueError("invalid token usage")
            records = (
                Usage(
                    "llm",
                    provider.name,
                    provider.model,
                    input_tokens=values[0] - cached - written,
                    output_tokens=values[1],
                    cache_read_tokens=cached,
                    cache_write_tokens=written,
                ),
            )
        return Turn(
            choice["message"],
            str(raw.get("model") or provider.model),
            records,
            str(choice.get("finish_reason")),
            raw,
        )
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise LLMError(
            f"unreadable model response: {type(exc).__name__}", cost_unknown=True
        ) from exc


class VerifierClient:
    def __init__(self, provider: ModelEndpoint, strict: bool) -> None:
        self.provider = provider
        self.plain = (
            None if strict else make_llm(provider.model, provider.api_key_env, fallbacks=False)
        )

    async def extract(self, prompt: str, schema: dict[str, Any], max_tokens: int) -> Completion:
        if self.plain is not None:
            # Older models without native schema support may reject a reasoning parameter.
            return await self.plain.complete(
                prompt, model=self.provider.model, max_tokens=max_tokens, effort=None
            )
        library = load_litellm()
        model = self.provider.model
        options: dict[str, Any] = {}
        if library.supports_reasoning(model):
            options["reasoning_effort"] = "low"
        if self.provider.name == "anthropic":
            # A generic response_format uses the older output_format field in LiteLLM 1.109.
            config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
            if library.AnthropicConfig.model_supports_effort_param(
                model.removeprefix("anthropic/"), "anthropic"
            ):
                config["effort"] = "low"
            options["output_config"] = config
        else:
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "brao_verification", "strict": True, "schema": schema},
            }
            if self.provider.name == "openai":
                options["store"] = False
        turn = await chat_completion(
            self.provider,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            **options,
        )
        if turn.finish_reason == "content_filter" or turn.message.get("refusal"):
            raise LLMRefusal("verifier declined the request", usage=turn.usage)
        if turn.finish_reason != "stop":
            raise LLMError(f"verifier stopped with {turn.finish_reason}", usage=turn.usage)
        text = turn.message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise LLMError("empty verifier response", usage=turn.usage)
        return Completion(text, turn.model, turn.usage)
