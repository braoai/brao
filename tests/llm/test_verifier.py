import asyncio
import json

import httpx
import pytest
from jsonschema import Draft202012Validator

from brao.answer import fact_records
from brao.answer.verification import response_schema
from brao.config.calibration import RoleEndpoint
from brao.llm import litellm as adapter
from brao.llm.base import LLMError
from brao.llm.fake import FakeLLM


@pytest.mark.parametrize("module", ["price", "field", "record"])
@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("openai", "openai/chat-latest"),
        ("openai", "openai/gpt-4o"),
        ("anthropic", "anthropic/claude-sonnet-5-5"),
        ("anthropic", "anthropic/claude-haiku-4-5"),
        ("google", "gemini/gemini-3.8-flash"),
    ],
)
def test_wire_carries_the_closed_batch_schema(monkeypatch, name, model, module):
    provider = RoleEndpoint(
        name=name,
        model=model,
        api_key_env="VERIFIER_TEST_KEY",
    )
    monkeypatch.setenv(provider.api_key_env, "offline-test")
    requests = []

    async def wire(client, request, **kwargs):
        requests.append(json.loads(request.content))
        return httpx.Response(400, request=request, json={"error": {"message": "wire captured"}})

    monkeypatch.setattr(httpx.AsyncClient, "send", wire)
    assert adapter.supports_strict_schema(model)
    schema = (
        fact_records.response_schema(
            {
                "c1": {
                    "schema": {"plan": {"type": "string"}, "rows": {"type": "integer"}},
                    "by": ["plan"],
                },
                "c2": {"schema": {"fact": {"type": "boolean"}}, "by": []},
            }
        )
        if module == "record"
        else response_schema(module, ["c1", "c2"])
    )
    with pytest.raises(LLMError, match="wire captured"):
        asyncio.run(adapter.VerifierClient(provider, True).extract("Read the answer", schema, 4096))
    (body,) = requests
    if name == "openai":
        if model == "openai/chat-latest":
            fmt = body["text"]["format"]
        else:
            assert "reasoning_effort" not in body
            fmt = body["response_format"]["json_schema"]
        assert body["store"] is False
        assert fmt["strict"] is True
        outgoing = fmt["schema"]
    elif name == "anthropic":
        fmt = body["output_config"]["format"]
        assert fmt["type"] == "json_schema"
        assert "tools" not in body
        assert "output_format" not in body
        assert body["output_config"].get("effort") == ("low" if "sonnet" in model else None)
        outgoing = fmt["schema"]
    else:
        generation = body["generationConfig"]
        assert generation["response_mime_type"] == "application/json"
        outgoing = generation["response_json_schema"]
    validator = Draft202012Validator(outgoing)
    values = {"c1": {"claims": []}, "c2": {"claims": []}}
    assert validator.is_valid({"checks": values})
    assert not validator.is_valid({"checks": {"c1": {"claims": []}}})
    assert not validator.is_valid({"checks": {**values, "extra": {"claims": []}}})
    assert not validator.is_valid({"checks": {**values, "c1": {"claims": [{}]}}})
    assert not validator.is_valid({"checks": values, "extra": None})
    subject = {"value": "Vendor", "quote": "Vendor", "ref": "answer"}
    claim = {"subject": subject, "scope": "applies"}
    if module == "price":
        claim.update(
            form="total",
            numbers=[{"value": 199, "quote": "199", "ref": "answer"}],
            unit=None,
            period=None,
            per=None,
        )
    elif module == "record":
        claim.pop("scope")
        claim.update(
            form="exact",
            fields={"plan": None, "rows": {"value": 500, "quote": "500", "ref": "answer"}},
        )
    else:
        claim.update(form="exact", value=False, evidence={"ref": "answer", "quote": "no"})
    assert validator.is_valid({"checks": {**values, "c1": {"claims": [claim]}}})
    if module == "price":
        claim["per"] = {"unit": "seat", "value": 1, "ref": "answer", "quote": "per seat"}
        assert validator.is_valid({"checks": {**values, "c1": {"claims": [claim]}}})
        del claim["per"]["quote"]
        assert not validator.is_valid({"checks": {**values, "c1": {"claims": [claim]}}})


def test_model_without_native_schema_support_uses_plain_completion(monkeypatch):
    model = "anthropic/claude-3-haiku-20240307"
    assert not adapter.supports_strict_schema(model)
    bare = FakeLLM(lambda _: '{"checks":{"c1":{"claims":[]}}}')
    monkeypatch.setattr(adapter, "make_llm", lambda *args, **kwargs: bare)
    provider = RoleEndpoint(
        name="anthropic",
        model=model,
        api_key_env="VERIFIER_TEST_KEY",
    )
    result = asyncio.run(
        adapter.VerifierClient(provider, False).extract("Read saved reply", {}, 200)
    )
    assert bare.prompts == ["Read saved reply"]
    assert json.loads(result.text)["checks"]["c1"] == {"claims": []}
