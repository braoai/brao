"""The completion protocol shared by every provider adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from brao.budget.pricing import Usage
from brao.errors import BraoError


class LLMError(BraoError):
    """The provider did not return a usable answer (after the SDK's own retries).

    `usage` holds what the failed call still consumed (a refusal or a cut-off answer is billed).
    `cost_unknown`: the call may have been billed but its usage could not be read (a timeout, a
    dropped connection, an unreadable response); callers book an estimate instead of nothing.
    """

    def __init__(
        self, message: str, *, usage: tuple[Usage, ...] = (), cost_unknown: bool = False
    ) -> None:
        super().__init__(message)
        self.usage = usage
        self.cost_unknown = cost_unknown


class LLMRefusal(LLMError):
    """The model declined the request (and no fallback model answered)."""


class ProviderUnavailable(LLMError):
    """Access/billing requires intervention; do not drain the provider's queue."""

    def __init__(self, message: str, *, provider: str, usage: tuple[Usage, ...] = ()) -> None:
        super().__init__(message, usage=usage)
        self.provider = provider


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    model: str  # the model that actually answered, as the provider reports it
    usage: tuple[Usage, ...]  # one record per model that ran (a fallback adds one)


class LLM(Protocol):
    async def complete(
        self,
        prompt: str,
        *,
        model: str,
        max_tokens: int,
        effort: str | None = None,
    ) -> Completion: ...
