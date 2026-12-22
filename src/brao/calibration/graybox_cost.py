"""Use the same page allowances for preview, budget admission and resuming a replay."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from brao.budget.pricing import Pricing, Usage
from brao.calibration.graybox_actions import action_plan
from brao.calibration.graybox_sources import NativeDialogue, NativeTurn
from brao.config.calibration import Provider, RoleEndpoint
from brao.errors import ConfigError
from brao.runners.blackbox import measure
from brao.runners.graybox import question_input

Json = dict[str, Any]
# Used only to price text of unknown length. Neither value clips any tool result.
PRIOR_TURN_CHARS = 32_000
PRIOR_PAGE_CHARS = 12_000


def native_reply_cost(pricing: Pricing, provider: Provider, extractor: RoleEndpoint) -> float:
    """Price the buyer study's native tools and grader on the paired study's rates."""
    usage = measure.prior_usage(provider)
    usage.append(Usage("llm", extractor.name, extractor.model, *measure.PRIOR_EXTRACTION_TOKENS))
    total = 0.0
    for item in usage:
        charge = pricing.cost(item)
        if charge is None:
            raise ConfigError(f"configure a price for {item.item} before collecting native pairs")
        total += charge
    return total


def _web_chars(turn: NativeTurn, design: Json) -> int:
    plan = action_plan(turn, design.get("action_replay"))
    if plan is not None:
        return plan.forecast_chars()
    if not turn.used_web or not turn.urls:
        return 0
    page = design["page_chars"] or PRIOR_PAGE_CHARS
    if design["turn_chars"]:
        page = min(page, design["turn_chars"] // len(turn.urls))
    return int(page) * len(turn.urls)


def forecast_settings(
    provider: Provider, design: Json, seed: Sequence[NativeDialogue] = ()
) -> Json:
    """Replace one default page allowance in the old input prior with the actual limits."""
    inputs, outputs = measure.PRIOR_TOKENS[provider.name]
    profile: Json = {"base_input_tokens": inputs, "output_tokens": outputs}
    # Programmatic tool results go to Python. Only its output reaches Claude,
    # and the page limit tells us nothing about the output length.
    # https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling
    if "direct" not in design.get("page_callers", ["direct"]):
        # Allow for one partial history replay. Python output size and the
        # number of server pauses are unknown before the first live run.
        profile["continuation_input_tokens"] = inputs // 2
        return {**profile, "mode": "python"}
    # Approximation for English. Metadata, query strings, and prior assistant
    # replies stay in the base prior. This is a forecast, never a billing rule.
    # https://help.openai.com/en/articles/4936856-understanding-and-counting-tokens
    profile.update(mode="model", chars_per_token=4)
    if provider.name == "openai":
        default_chars = PRIOR_TURN_CHARS
        # A fresh search can be much longer than the old URL window. Price
        # at least the largest observed tool payload, then recheck the
        # actual native trace before admitting its replay.
        profile["fresh_turn_chars"] = max(
            design["turn_chars"] or PRIOR_TURN_CHARS,
            max((_web_chars(t, design) for row in seed for t in row.turns), default=0),
        )
    else:
        default_chars = PRIOR_PAGE_CHARS * measure.PRIOR_FETCHES
        profile["reads_per_turn"] = measure.PRIOR_FETCHES
    profile["base_input_tokens"] -= default_chars // profile["chars_per_token"]
    return profile


@dataclass(frozen=True)
class ReplayPrice:
    pricing: Pricing
    provider: Provider
    design: Json
    settings: Json
    overhead_usd: float

    def input_tokens(self, row: NativeDialogue | None, turn: int) -> int:
        """Earlier passages appear again in the stateless history of each later turn."""
        cfg = self.settings
        base = int(cfg["base_input_tokens"])
        if cfg.get("mode") != "model":
            return base + int(cfg.get("continuation_input_tokens", 0))
        if self.provider.name == "openai":
            if row is None:
                chars = (
                    int(
                        cfg.get("fresh_turn_chars") or self.design["turn_chars"] or PRIOR_TURN_CHARS
                    )
                    * turn
                )
            else:
                chars = sum(_web_chars(t, self.design) for t in row.turns[:turn])
        else:
            page = int(self.design["page_chars"] or PRIOR_PAGE_CHARS)
            chars = page * int(cfg["reads_per_turn"]) * turn
        per_token = int(cfg["chars_per_token"])
        return base + (chars + per_token - 1) // per_token

    def __call__(
        self,
        row: NativeDialogue | None,
        turn: int,
        *,
        history: list[Json] | None = None,
        evidence: Json | None = None,
    ) -> float:
        tokens = self.input_tokens(row, turn)
        if (
            history is not None
            and self.provider.name == "openai"
            and self.settings.get("mode") == "model"
        ):
            # URL-only archives carry no lengths at preview time. Reprice the
            # actual payload (including earlier turns) before a paid replay.
            chars = sum(
                len(item["output"])
                for item in [*history, *question_input("", evidence, turn)]
                if item.get("type") == "function_call_output"
            )
            size = self.settings["chars_per_token"]
            tokens = max(tokens, self.settings["base_input_tokens"] + (chars + size - 1) // size)
        return self._price(tokens)

    def direct_page_price(self, chars: int) -> float:
        """Reprice known direct tool results, including the preceding turns."""
        size = self.settings.get("chars_per_token", 4)
        return self._price(self.settings["base_input_tokens"] + (chars + size - 1) // size)

    def _price(self, tokens: int) -> float:
        usage = Usage(
            "llm",
            self.provider.name,
            self.provider.model,
            tokens,
            self.settings["output_tokens"],
        )
        price = self.pricing.cost(usage)
        if price is None:
            raise ConfigError(f"configure {self.provider.model} token prices for graybox")
        return price + self.overhead_usd
