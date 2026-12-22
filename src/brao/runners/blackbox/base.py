"""What every black-box runner returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from brao.budget.pricing import Usage
from brao.storage.ledger import Citation

# Let the ledger record a lost request before retrying it. SDK retries can hide a second bill.
RUN_TIMEOUT_S = 900.0


@dataclass(frozen=True, slots=True)
class Action:
    """One visible step of the agent: a search, a page read, an in-page find."""

    kind: str  # search | fetch | open_page | find_in_page
    query: str | None = None
    url: str | None = None


@dataclass
class BlackBoxResult:
    text: str  # the freeform answer visible to the buyer
    model: str  # the model that answered, as the provider reports it
    citations: list[Citation] = field(default_factory=list)  # answer citations, results, reads
    actions: list[Action] = field(default_factory=list)
    usage: list[Usage] = field(default_factory=list)
    raw: list[dict[str, Any]] = field(
        default_factory=list
    )  # full API responses, for the audit blob
    turn_messages: list[dict[str, Any]] = field(default_factory=list)  # current turn only


class BlackBoxRunner(Protocol):
    provider: str
    model: str  # the model id sent to the API
    localized: bool  # whether the API takes a search location

    async def run(
        self, prompt: str, *, location: str | None, history: list[dict[str, Any]] | None = None
    ) -> BlackBoxResult:
        """One buyer turn and the provider history for this arm.

        Location is an optional ISO country code.

        Raises LLMRefusal / LLMError (with the usage the failed call still consumed).
        """
        ...
