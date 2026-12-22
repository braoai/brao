"""Gemini client for supporting models using the Interactions API (google-genai SDK).

The client sets explicit SDK retry options and pins the API revision with the
`Api-Revision` header so a running study uses a consistent response shape.
Docs: https://aistudio.google.com/docs/interactions-overview
      https://aistudio.google.com/docs/interactions-breaking-changes-may-2026
      https://aistudio.google.com/docs/troubleshooting
"""

from __future__ import annotations

import os
from typing import Any

from brao.budget.pricing import Usage
from brao.llm.base import LLMError
from brao.llm.errors import api_error

API_REVISION = {"Api-Revision": "2026-05-20"}
TIMEOUT_MS = 600_000


def gemini_client(api_key_env: str) -> Any:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise LLMError("could not import the Google Gen AI SDK, a dependency of brao") from exc
    key = os.environ.get(api_key_env)
    if not key:
        raise LLMError(f"set the {api_key_env} environment variable (secrets come only from env)")
    options = types.HttpOptions(
        timeout=TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=6, initial_delay=1.0, max_delay=60.0),
    )
    return genai.Client(api_key=key, http_options=options)


async def create_interaction(client: Any, **body: Any) -> Any:
    """`client.aio.interactions.create` with SDK and transport errors turned into LLMError."""
    from google.genai._gaos.errors import GenAiError, ResponseValidationError

    try:
        return await client.aio.interactions.create(extra_headers=API_REVISION, **body)
    except ResponseValidationError as exc:  # answered (and billed) but unreadable
        raise LLMError(f"unreadable Gemini response: {exc.message}", cost_unknown=True) from exc
    except GenAiError as exc:
        raise api_error("google", exc) from exc
    except Exception as exc:  # transport errors, timeouts, continuation failures of the SDK
        # Wrappers often expose only "Connection error." Keep the nested error
        # types/errno for diagnosis without logging URLs, headers or proxy settings.
        cause = exc.__cause__ or exc.__context__
        causes: list[str] = []
        seen = {id(exc)}
        while cause is not None and id(cause) not in seen and len(causes) < 6:
            seen.add(id(cause))
            name = type(cause).__name__
            if isinstance(cause, OSError) and cause.errno is not None:
                name += f" errno={cause.errno}"
            causes.append(name)
            cause = cause.__cause__ or cause.__context__
        chain = " [" + " -> ".join(causes) + "]" if causes else ""
        raise LLMError(
            f"Gemini API call failed ({type(exc).__name__}): {exc}{chain}", cost_unknown=True
        ) from exc


def interaction_usage(interaction: Any, item: str) -> list[Usage]:
    """Split cached input from ordinary input and bill thinking tokens as output."""
    usage = interaction.usage
    if usage is None:
        return []
    cached = usage.total_cached_tokens or 0
    return [
        Usage(
            "llm",
            "google",
            item,
            input_tokens=max((usage.total_input_tokens or 0) - cached, 0)
            + (usage.total_tool_use_tokens or 0),
            output_tokens=(usage.total_output_tokens or 0) + (usage.total_thought_tokens or 0),
            cache_read_tokens=cached,
        )
    ]
