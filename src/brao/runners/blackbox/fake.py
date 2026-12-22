"""A scripted black box for tests (no network): the answer is a function of the prompt."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from brao.budget.pricing import Usage
from brao.llm.base import LLMError, LLMRefusal
from brao.runners.blackbox.base import Action, BlackBoxResult
from brao.storage.ledger import Citation


class FakeBlackBox:
    """`respond(prompt)` returns the answer text; "<refuse>" and "<error>" raise like a provider.

    Every run reports one search, the cited URLs given at construction and fixed token usage.
    """

    def __init__(
        self,
        provider: str,
        respond: Callable[[str], str],
        *,
        model: str = "fake-model",
        item: str | None = None,
        citations: tuple[str, ...] = ("https://example.com/review",),
        tokens: tuple[int, int] = (1000, 200),
        searches: int = 1,
        localized: bool = True,
    ) -> None:
        self.provider = provider
        self.model = model
        self.item = item or f"{provider}/{model}"
        self.respond = respond
        self.citations = citations
        self.tokens = tokens
        self.searches = searches
        self.localized = localized
        self.histories: list[list[dict[str, Any]]] = []
        self.calls: list[tuple[str, str | None]] = []

    async def run(
        self, prompt: str, *, location: str | None, history: list[dict[str, Any]] | None = None
    ) -> BlackBoxResult:
        self.histories.append(history or [])
        self.calls.append((prompt, location))
        usage = [Usage("llm", self.provider, self.item, *self.tokens)]
        if self.searches:
            usage.append(
                Usage("tool", self.provider, f"{self.provider}_web_search", units=self.searches)
            )
        text = self.respond(prompt)
        if text == "<refuse>":
            raise LLMRefusal("fake refusal", usage=tuple(usage))
        if text == "<error>":
            raise LLMError("fake API error", usage=tuple(usage))
        return BlackBoxResult(
            text=text,
            model=self.model,
            citations=[Citation(url, "answer") for url in self.citations],
            actions=[Action("search", query="best vendors")],
            usage=usage,
            raw=[{"fake": True, "text": text}],
        )
