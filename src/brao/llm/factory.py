"""Pick the completion adapter for a LiteLLM-style model name ('<provider>/<model>')."""

from __future__ import annotations

from brao.errors import ConfigError
from brao.llm.base import LLM

DEFAULT_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


def make_llm(model: str, api_key_env: str | None = None, *, fallbacks: bool = True) -> LLM:
    provider = model.split("/", 1)[0]
    env = api_key_env or DEFAULT_KEY_ENV.get(provider)
    if env is None:
        raise ConfigError(f"no completion adapter for '{provider}' models")
    if provider == "anthropic":
        from brao.llm.anthropic import AnthropicLLM

        return AnthropicLLM(env, fallbacks=fallbacks)
    if provider == "openai":
        from brao.llm.openai import OpenAILLM

        return OpenAILLM(env)
    from brao.llm.google import GeminiLLM

    return GeminiLLM(env)
