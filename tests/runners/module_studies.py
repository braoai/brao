"""Small module catalogs for offline study fixtures."""


def set_topics(config, opening, topics, decision, **enumeration):
    modules = {
        "opening": {"text": opening},
        **{key: {"text": text} for key, text in topics.items()},
        "decision": {"selection": "decision", "question": decision},
    }
    config.update(
        modules=modules,
        scenarios={"one": [list(modules)]},
        control="one",
        enumerate={
            "modules": list(topics),
            "shared": [
                {"module": "opening", "at": "start", "merge": True},
                {"module": "decision", "at": "end"},
            ],
            **enumeration,
        },
    )


def install_verifier(monkeypatch, llm):
    from brao.llm.litellm import VerifierClient

    async def extract(client, prompt, schema, max_tokens):
        return await llm.complete(
            prompt, model=client.provider.model, max_tokens=max_tokens, effort="low"
        )

    monkeypatch.setattr(VerifierClient, "extract", extract)


def role_config(name):
    """The same explicit model roles as the fixed test panel."""
    models = {
        "google": "gemini/gemini-3.8-flash",
        "anthropic": "anthropic/claude-sonnet-5-5",
        "openai": "openai/gpt-6.1-sol",
    }
    reader = models[{"anthropic": "openai", "openai": "google"}[name]]
    return {
        "assistant": models[name],
        "reasoning": "medium",
        "buyer": models[name],
        "extractor": reader,
        "verifier": reader,
    }
