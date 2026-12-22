"""Build the black-box runner for a configured provider."""

from __future__ import annotations

from typing import Any

from brao.config.calibration import Provider, check_prefix
from brao.runners.blackbox.anthropic import AnthropicBlackBox, PageReader
from brao.runners.blackbox.base import BlackBoxRunner
from brao.runners.blackbox.openai import OpenAIBlackBox


def anthropic_runner(
    provider: Provider,
    *,
    page_reader: PageReader | None = None,
    programmatic_reader: PageReader | None = None,
    client: Any = None,
) -> AnthropicBlackBox:
    bb = provider.blackbox
    return AnthropicBlackBox(
        model=provider.model,
        effort=provider.reasoning,
        page_reading=bb.page_reading,
        tool_execution=bb.tool_execution,
        allowed_domains=bb.allowed_domains,
        blocked_domains=bb.blocked_domains,
        client=client,
        page_reader=page_reader,
        programmatic_reader=programmatic_reader,
        api_key_env=provider.api_key_env,
    )


def make_blackbox(provider: Provider) -> BlackBoxRunner:
    check_prefix(provider.name, provider.model)
    if provider.name == "anthropic":
        return anthropic_runner(provider)
    return OpenAIBlackBox(
        model=provider.model, effort=provider.reasoning, api_key_env=provider.api_key_env
    )
