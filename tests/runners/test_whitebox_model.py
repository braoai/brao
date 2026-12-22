from __future__ import annotations

import asyncio
import importlib
import json
from types import SimpleNamespace

import httpx
import pytest

from brao.llm.base import LLMError, ProviderUnavailable
from brao.runners.whitebox.model import LiteLLMModel
from tests.config.test_hashing import loaded
from tests.conftest import EXAMPLES


@pytest.fixture
def litellm(monkeypatch):
    # pytest-socket blocks all network, including auxiliary library import/download traffic.
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    return importlib.import_module("litellm")


def provider(name):
    cal, _ = loaded(EXAMPLES / "panel.yml")
    return cal.model.provider(name)


@pytest.mark.parametrize("name", ["google", "openai"])
def test_unvalidated_model_override_cannot_run_gemini_as_assistant(name):
    from brao.runners.blackbox.factory import make_blackbox

    spec = provider("openai").model_copy(update={"name": name, "model": "gemini/test"})
    for factory in (make_blackbox, LiteLLMModel):
        with pytest.raises(ValueError, match="openai"):
            factory(spec)


@pytest.mark.parametrize("name", ["anthropic", "openai"])
def test_explicit_settings_signed_fields_and_disjoint_usage(monkeypatch, litellm, name):
    spec = provider(name)
    monkeypatch.setenv(spec.api_key_env, "test-model-secret")
    signed = {
        "role": "assistant",
        "tool_calls": [],
        "provider_specific_fields": {"thought_signature": "keep-this"},
    }
    sent = []

    async def completion(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            model_dump=lambda **kw: {
                "model": "served",
                "choices": [{"message": signed, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "prompt_tokens_details": {"cached_tokens": 40, "cache_creation_tokens": 20},
                },
            }
        )

    monkeypatch.setattr(litellm, "acompletion", completion)
    result = asyncio.run(LiteLLMModel(spec).turn([{"role": "user", "content": "exact"}], []))
    assert result.message == signed
    assert result.usage[0].input_tokens == 40
    assert result.usage[0].cache_read_tokens == 40
    assert result.usage[0].cache_write_tokens == 20
    assert result.usage[0].output_tokens == 50
    request = sent[0]
    assert request["max_tokens"] == spec.whitebox.max_output_tokens
    assert request["reasoning_effort"] == spec.reasoning
    assert request["num_retries"] == request["max_retries"] == 0
    assert request["fallbacks"] == []
    assert request["no-log"] is True
    assert request["drop_params"] is False
    assert request["caching"] is False
    assert request["parallel_tool_calls"] is False
    assert request["tool_choice"] == "auto"
    assert "temperature" not in request
    assert request["messages"][0]["content"] == "exact"


def test_chat_latest_sends_tools_and_configured_effort_to_responses(monkeypatch, litellm):
    spec = provider("openai").model_copy(update={"model": "openai/chat-latest"})
    monkeypatch.setenv(spec.api_key_env, "offline-test")
    sent = []

    async def wire(client, request, **kwargs):
        sent.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "chat-latest",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_test",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Example.", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 15, "output_tokens": 5, "total_tokens": 20},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", wire)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    result = asyncio.run(LiteLLMModel(spec).turn([{"role": "user", "content": "Example?"}], tools))
    ((route, body),) = sent
    assert route == "/v1/responses"
    assert body["model"] == "chat-latest"
    assert body["reasoning"]["effort"] == spec.reasoning
    assert body["store"] is False
    assert body["tools"][0]["name"] == "search"
    assert body["max_output_tokens"] == spec.whitebox.max_output_tokens
    assert result.message["content"] == "Example."
    assert result.usage[0].item == spec.model


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": None, "completion_tokens": 10}])
def test_unknown_usage_is_not_zero(monkeypatch, litellm, usage):
    spec = provider("openai")
    monkeypatch.setenv(spec.api_key_env, "test-model-secret")

    async def completion(**kwargs):
        return SimpleNamespace(
            model_dump=lambda **kw: {
                "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                "usage": usage,
            }
        )

    monkeypatch.setattr(litellm, "acompletion", completion)
    result = asyncio.run(LiteLLMModel(spec).turn([], []))
    assert result.usage == ()


def test_access_exception_is_classified(monkeypatch, litellm):
    spec = provider("anthropic")
    monkeypatch.setenv(spec.api_key_env, "test-model-secret")

    class Denied(Exception):
        status_code = 403

    async def completion(**kwargs):
        raise Denied("account unavailable")

    monkeypatch.setattr(litellm, "acompletion", completion)
    with pytest.raises(ProviderUnavailable):
        asyncio.run(LiteLLMModel(spec).turn([], []))


def test_malformed_usage_keeps_cost_unknown(monkeypatch, litellm):
    spec = provider("anthropic")
    monkeypatch.setenv(spec.api_key_env, "test-model-secret")

    async def completion(**kwargs):
        return SimpleNamespace(
            model_dump=lambda **kw: {
                "choices": [{"message": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": -1},
            }
        )

    monkeypatch.setattr(litellm, "acompletion", completion)
    with pytest.raises(LLMError) as exc:
        asyncio.run(LiteLLMModel(spec).turn([], []))
    assert exc.value.cost_unknown
