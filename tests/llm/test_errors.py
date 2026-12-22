import asyncio
from types import SimpleNamespace

import pytest

from brao.llm.base import LLMError, ProviderUnavailable
from brao.llm.errors import api_error


def test_gemini_transport_retains_cause_type_without_private_details():
    from brao.llm.google_client import create_interaction

    async def create(**kwargs):
        raise RuntimeError("Connection error") from ConnectionResetError(54, "private proxy URL")

    client = SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=create)))
    with pytest.raises(LLMError, match="ConnectionResetError errno=54") as failure:
        asyncio.run(create_interaction(client))
    assert "private proxy URL" not in str(failure.value)


@pytest.mark.parametrize("provider", ["anthropic", "google", "openai"])
@pytest.mark.parametrize("status", [401, 402, 403])
def test_access_errors_stop_the_configured_provider(provider: str, status: int) -> None:
    error = api_error(
        provider, SimpleNamespace(status_code=status, message="access denied", body={})
    )
    assert isinstance(error, ProviderUnavailable)
    assert error.provider == provider
    assert not error.cost_unknown


@pytest.mark.parametrize(
    ("provider", "status", "body", "message"),
    [
        ("openai", 429, {"error": {"code": "credit_balance_exhausted"}}, "no credits"),
        ("openai", 429, {"type": "insufficient_quota"}, "quota"),
        ("openai", 429, {"code": "project_spend_limit_exceeded"}, "limit"),
        ("anthropic", 400, {}, "Your credit balance is too low to access the API"),
        ("anthropic", 429, {}, "Monthly spend cap reached"),
        ("google", 400, '{"error":{"code":"API_KEY_INVALID"}}', "invalid key"),
        ("google", 400, {}, "User location is not supported for the API use"),
    ],
)
def test_explicit_access_and_billing_codes(provider, status, body, message) -> None:
    assert isinstance(
        api_error(provider, SimpleNamespace(status_code=status, body=body, message=message)),
        ProviderUnavailable,
    )


@pytest.mark.parametrize("provider", ["anthropic", "google", "openai"])
@pytest.mark.parametrize("status", [400, 404, 408, 429, 500, 503, 529])
def test_ordinary_errors_are_not_account_failures(provider: str, status: int) -> None:
    error = api_error(
        provider,
        SimpleNamespace(
            status_code=status, message="try again", body={"error": {"type": "rate_limit_error"}}
        ),
    )
    assert type(error) is LLMError


@pytest.mark.parametrize("provider", ["anthropic", "google", "openai"])
def test_sdk_adapters_preserve_access_classification(provider: str) -> None:
    import httpx2 as httpx

    response = httpx.Response(403, request=httpx.Request("POST", "https://example.test"))
    if provider == "openai":
        import openai

        from brao.llm.openai import create_response

        error = openai.PermissionDeniedError("unsupported region", response=response, body={})
    elif provider == "anthropic":
        import anthropic

        error = anthropic.PermissionDeniedError("denied", response=response, body={})
    else:
        from google.genai._gaos.errors import GenAiError

        error = GenAiError("denied", response)

    async def reject(**kwargs):
        raise error

    async def lookup(model):
        return SimpleNamespace(max_tokens=64000)

    client = SimpleNamespace(
        models=SimpleNamespace(retrieve=lookup),
        responses=SimpleNamespace(create=reject),
        messages=SimpleNamespace(create=reject),
        aio=SimpleNamespace(interactions=SimpleNamespace(create=reject)),
    )
    if provider == "openai":
        call = create_response(client, model="test", input="test")
    elif provider == "google":
        from brao.llm.google_client import create_interaction

        call = create_interaction(client, model="test", input="test")
    else:
        from brao.runners.blackbox.anthropic import AnthropicBlackBox

        call = AnthropicBlackBox(model="test", effort="low", client=client).run(
            "test", location=None
        )
    with pytest.raises(ProviderUnavailable) as caught:
        asyncio.run(call)
    assert caught.value.provider == provider
