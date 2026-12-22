"""Study model choices, reusable provider tools and resolved runtime settings."""

from __future__ import annotations

import ipaddress
import re
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, field_validator, model_validator

from brao.config.base import (
    PROVIDER_NAMES,
    EnvVarName,
    Name,
    NonEmptyStr,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ProviderName,
    RelPath,
    SqliteUrl,
    StrictModel,
    TelemetryOff,
    Version,
    distinct,
    fixed,
)
from brao.config.category import Answer, CategoryInfo, Intents, LlmModel
from brao.errors import ConfigError

# Credentials are shared by all roles, including providers used only for supporting tasks.
ModelProviderName = Literal[ProviderName, "google"]
MODEL_PREFIXES: dict[ModelProviderName, tuple[str, ...]] = {
    "anthropic": ("anthropic/",),
    "google": ("gemini/",),
    "openai": ("openai/",),
}

SearchEngineName = Literal["brave", "google_serp"]


class StudyInfo(StrictModel):
    name: Name
    seed: int


class Blackbox(StrictModel):
    web_search: Literal["native"]
    # Claude has a separate web_fetch tool. ChatGPT's web search reads pages by itself.
    page_reading: bool = True
    # Anthropic native tools: optionally bypass internal code execution / dynamic filtering.
    tool_execution: Literal["provider_default", "direct"] = "provider_default"
    # Shared search/fetch domain policy; currently wired only for Claude Messages.
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None

    @field_validator("allowed_domains", "blocked_domains")
    @classmethod
    def _domains(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("domain filters must be nonempty; omit the field for no filter")
        result = set()
        for raw in value:
            host = raw.lower()
            labels = host.split(".")
            if (
                len(host) > 253
                or len(labels) < 2
                or any(
                    not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                    for label in labels
                )
            ):
                raise ValueError("use bare ASCII/punycode DNS hostnames, without paths or ports")
            try:
                ipaddress.ip_address(host)
            except ValueError:
                pass
            else:
                raise ValueError("domain filters do not accept IP literals")
            if labels[-1].isdigit():
                raise ValueError("domain filters need a DNS suffix")
            result.add(host)
        return sorted(result)

    @model_validator(mode="after")
    def _domain_policy(self) -> Blackbox:
        if self.allowed_domains is not None and self.blocked_domains is not None:
            raise ValueError("choose allowed_domains OR blocked_domains, never both")
        return self


class Whitebox(StrictModel):
    search: SearchEngineName
    results_k: PositiveInt
    max_fetches: PositiveInt
    page_chars: PositiveInt
    max_steps: PositiveInt
    system_prompt: RelPath | None = None
    max_output_tokens: PositiveInt = 4096


Reasoning = Literal["low", "medium", "high"]


def model_provider(model: str) -> ModelProviderName:
    for name, prefixes in MODEL_PREFIXES.items():
        if model.startswith(prefixes):
            return name
    raise ValueError("use a model ID starting with anthropic/, gemini/ or openai/")


def assistant_provider(model: str) -> ProviderName:
    for name in PROVIDER_NAMES:
        if model.startswith(MODEL_PREFIXES[name]):
            return name
    raise ValueError("use a model ID starting with anthropic/ or openai/ for the assistant")


class ModelRoles(StrictModel):
    """One assistant under study and the models assigned to its supporting tasks."""

    assistant: LlmModel = Field(
        description="OpenAI or Anthropic assistant whose answers the study measures.",
        json_schema_extra={"pattern": r"^(?:anthropic|openai)/\S+$"},
    )
    reasoning: Reasoning = Field(description="Reasoning effort for the measured assistant.")
    buyer: LlmModel = Field(description="Adaptive buyer deciding which follow-ups are appropriate.")
    extractor: LlmModel = Field(
        description="A different provider to parse the assistant's replies."
    )
    verifier: LlmModel | None = Field(
        default=None, description="Required for factual verification."
    )

    @field_validator("assistant")
    @classmethod
    def _assistant(cls, value: str) -> str:
        assistant_provider(value)
        return value

    @field_validator("buyer", "extractor", "verifier")
    @classmethod
    def _supported(cls, value: str | None) -> str | None:
        if value is not None:
            model_provider(value)
        return value

    @property
    def provider(self) -> ProviderName:
        return assistant_provider(self.assistant)

    @model_validator(mode="after")
    def _independent(self) -> ModelRoles:
        if model_provider(self.extractor) == self.provider:
            raise ValueError("extractor must use a different provider from assistant")
        return self


class RoleEndpoint(StrictModel):
    name: ModelProviderName
    model: LlmModel
    api_key_env: EnvVarName


class Graybox(StrictModel):
    """Character limits on passages supplied by brao, independent of native search."""

    page_chars: int | None = Field(default=None, gt=0, strict=True)
    turn_chars: int | None = Field(default=None, gt=0, strict=True)


class ProviderTools(StrictModel):
    name: ModelProviderName
    api_key_env: EnvVarName
    blackbox: Blackbox | None = None
    graybox: Graybox | None = None
    whitebox: Whitebox | None = None

    @model_validator(mode="after")
    def _blackbox_options(self) -> ProviderTools:
        """Validate the provider's page-reading and domain policies."""
        bb = self.blackbox
        if self.name == "google" and (
            bb is not None or self.whitebox is not None or self.graybox is not None
        ):
            raise ValueError(
                "Google is available for supporting models only. "
                "Keep api_key_env and remove assistant search settings."
            )
        if self.graybox is not None:
            if not bb or not bb.page_reading:
                raise ValueError("graybox requires native web search with page reading")
            if self.name != "openai" and self.graybox.turn_chars is not None:
                raise ValueError("graybox.turn_chars is supported only for OpenAI replay")
        if bb is None:
            return self
        if self.name != "anthropic" and (
            bb.allowed_domains is not None or bb.blocked_domains is not None
        ):
            raise ValueError("blackbox domain filters are implemented only for Anthropic")
        if self.name != "anthropic" and bb.tool_execution != "provider_default":
            raise ValueError("blackbox.tool_execution: direct is only supported for Anthropic")
        if self.name == "openai" and not bb.page_reading:
            raise ValueError("blackbox.page_reading: OpenAI's web search reads pages by itself")
        return self


class Provider(ProviderTools):
    """The measured assistant and its tools."""

    name: ProviderName
    blackbox: Blackbox
    model: LlmModel
    reasoning: Reasoning

    @model_validator(mode="after")
    def _model_prefix(self) -> Provider:
        check_prefix(self.name, self.model)
        return self

    def blackbox_price_items(self) -> list[tuple[Literal["llm", "tool"], str]]:
        """What a black-box run is billed for, as (usage kind, pricing.yaml item): the model, the
        native search (per call) and, for Claude, web fetch. Checked by validate and live stages."""
        items: list[tuple[Literal["llm", "tool"], str]] = [
            ("llm", self.model),
            ("tool", f"{self.name}_web_search"),
        ]
        if self.name == "anthropic" and self.blackbox.page_reading:
            items.append(("tool", "anthropic_web_fetch"))
        return items


def check_prefix(name: ProviderName, model: str) -> None:
    # Runner factories also check direct overrides, which model_copy(update=...) skips.
    if name not in PROVIDER_NAMES:
        raise ValueError("the measured assistant must use anthropic or openai")
    prefixes = MODEL_PREFIXES[name]
    if not model.startswith(prefixes):
        raise ValueError(f"model for provider '{name}' must start with " + " or ".join(prefixes))


class SearchEngine(StrictModel):
    api_key_env: EnvVarName
    provider: NonEmptyStr | None = None  # SERP API provider, required for google_serp
    language: NonEmptyStr = "en"
    timeout_s: PositiveFloat = 20
    storage_rights: bool = False  # account entitlement; required for Brave response recording


def _honest_user_agent(value: str) -> str:
    if "brao" not in value.lower() or "http" not in value:
        raise ValueError(
            "must identify brao and give a contact URL, e.g. "
            "'brao/0.1 (+https://github.com/braoai/brao)'"
        )
    return value


MAX_PER_DOMAIN_RPS = 2.0
DNSMode = Literal["system", "cloudflare"]
CLOUDFLARE_DNS_VERSION = "cloudflare-doh-json-v1"


class Fetcher(StrictModel):
    user_agent: Annotated[str, AfterValidator(_honest_user_agent)]
    respect_robots: bool
    per_domain_rps: float = Field(gt=0, le=MAX_PER_DOMAIN_RPS)  # hard rule 9: polite rate limit
    timeout_s: PositiveFloat
    max_bytes: PositiveInt = 2_000_000
    max_redirects: int = Field(default=5, ge=0, le=10)
    dns: DNSMode = "system"


def _country(value: str) -> str:
    if not re.fullmatch(r"[A-Z]{2}", value):
        raise ValueError("must be an ISO 3166-1 alpha-2 country code, e.g. US, GB, DE")
    return value


Country = Annotated[str, AfterValidator(_country)]


class Web(StrictModel):
    mode: Literal["live", "record", "replay"]
    snapshot_dir: RelPath
    window_days: PositiveInt
    fetcher: Fetcher
    # Where searches come from: persona region -> country, for black box and white box alike.
    locations: dict[NonEmptyStr, Country] = Field(default_factory=dict)
    default_location: Country | None = None  # intents without a region (or a region not listed)


class Repeats(StrictModel):
    """Fixed case-panel repeats for a configured harness or provider."""

    bb: PositiveInt | dict[ProviderName, PositiveInt] | None = None
    wb: PositiveInt | None = None
    replay: NonNegativeInt | None = None

    def bb_for(self, provider: ProviderName) -> int | None:
        """A shared repeat count is still accepted; maps allow provider-specific plans."""
        return self.bb.get(provider) if isinstance(self.bb, dict) else self.bb


class Pilot(StrictModel):
    intents: PositiveInt
    repeats: PositiveInt
    split: Annotated[str, fixed("train", "the pilot never reads holdout intents")]


class AgreementDesign(StrictModel):
    rmse_width_pp: float = Field(default=10.0, gt=0, le=100)
    # Maximum estimated spending between scheduled looks; default is a quarter
    # of the affordable complete rounds.
    checkpoint_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class Design(StrictModel):
    agreement: AgreementDesign = Field(default_factory=AgreementDesign)
    repeats: Repeats = Field(default_factory=Repeats)
    concurrency: dict[ProviderName, PositiveInt]
    pilot: Pilot | None = None


class Reliability(StrictModel):
    method: Literal["mean-r-mirrored-sb-prpl-eb-v1"] = "mean-r-mirrored-sb-prpl-eb-v1"
    alpha: float = Field(default=0.05, gt=0, lt=1)
    min_splits: int = Field(default=64, ge=64)
    max_splits: PositiveInt = 262144
    batch_size: PositiveInt = 1024
    interval_width: float = Field(default=0.01, gt=0, lt=2)
    # The pilot recommends the fewest repeats whose forecast reliability reaches this [example].
    target: float = Field(default=0.8, gt=0, lt=1)

    @model_validator(mode="after")
    def _split_limits(self) -> Reliability:
        if self.max_splits < self.min_splits:
            raise ValueError("max_splits must be at least min_splits")
        return self


class Budget(StrictModel):
    pricing: RelPath  # pricing.yaml (prices with sources); shared by every config of a study
    usd_total: PositiveFloat
    usd_per_provider: PositiveFloat | None = None
    confirm_above_usd: NonNegativeFloat

    @model_validator(mode="after")
    def _consistent(self) -> Budget:
        if self.usd_per_provider is not None and self.usd_per_provider > self.usd_total:
            raise ValueError("usd_per_provider must not exceed usd_total")
        if self.confirm_above_usd > self.usd_total:
            raise ValueError("confirm_above_usd must not exceed usd_total")
        return self


class Storage(StrictModel):
    url: SqliteUrl
    blobs: RelPath


DEFAULT_HITS_AT = (1, 3)


class CalibrationReport(StrictModel):
    out: RelPath
    hits_at: Annotated[list[Annotated[int, Field(strict=True, gt=0)]], AfterValidator(distinct)] = (
        Field(default=list(DEFAULT_HITS_AT), json_schema_extra={"uniqueItems": True})
    )


class ProviderConfig(StrictModel):
    """Reusable credentials and tool settings. Model choice belongs to the study."""

    version: Version
    providers: list[ProviderTools] = Field(min_length=1)
    search_engines: dict[SearchEngineName, SearchEngine] = Field(default_factory=dict)
    web: Web
    concurrency: dict[ProviderName, PositiveInt] = Field(default_factory=dict)

    @field_validator("providers")
    @classmethod
    def _distinct_providers(cls, providers: list[ProviderTools]) -> list[ProviderTools]:
        if len({p.name for p in providers}) != len(providers):
            raise ValueError("each provider may appear only once")
        return providers


class StudySettings(StrictModel):
    version: Version
    name: Name
    seed: int = 42
    category: CategoryInfo
    answer: Answer = Field(default_factory=Answer)
    provider_config: RelPath = "providers.yml"
    models: list[ModelRoles] = Field(min_length=1)
    agreement: AgreementDesign = Field(default_factory=AgreementDesign)
    budget: Budget
    storage: Storage
    report: CalibrationReport

    @field_validator("models")
    @classmethod
    def _distinct_assistants(cls, models: list[ModelRoles]) -> list[ModelRoles]:
        if len({m.provider for m in models}) != len(models):
            raise ValueError("only one measured assistant per provider is supported in a study")
        return models

    @property
    def providers(self) -> list[ProviderName]:
        return [m.provider for m in self.models]

    def roles(self, name: str) -> ModelRoles:
        for roles in self.models:
            if roles.provider == name:
                return roles
        raise ConfigError(f"no measured assistant for {name}")


class PanelDesign(StrictModel):
    repeats: Repeats = Field(default_factory=Repeats)
    pilot: Pilot


class PanelConfig(StudySettings):
    """Separate fixed case catalog for the page experiment workflow."""

    requirements: RelPath
    intents: Intents
    design: PanelDesign
    reliability: Reliability = Field(default_factory=Reliability)
    telemetry: TelemetryOff = False


class CalibrationConfig(StrictModel):
    """Resolved runtime only. Never parsed from a separate calibration file."""

    experiment: StudyInfo
    providers: list[Provider]
    roles: dict[str, ModelRoles]
    profiles: dict[str, ProviderTools]
    search_engines: dict[SearchEngineName, SearchEngine]
    web: Web
    design: Design
    reliability: Reliability = Field(default_factory=Reliability)
    budget: Budget
    storage: Storage
    report: CalibrationReport

    def provider(self, name: str) -> Provider | None:
        return next((p for p in self.providers if p.name == name), None)

    def model_summary(
        self, name: str, *, whitebox: bool = False, buyer_roles: ModelRoles | None = None
    ) -> str:
        roles = self.roles[name]
        buyer = buyer_roles or roles
        items = [
            f"Assistant {roles.assistant} (reasoning {roles.reasoning})",
            f"buyer {buyer.buyer}",
            f"extractor {roles.extractor}",
        ]
        if buyer.verifier:
            items.append(f"verifier {buyer.verifier}")
        if whitebox and (wb := self.profiles[name].whitebox):
            search = self.search_engines[wb.search]
            items.append(f"whitebox search {wb.search} ({search.api_key_env})")
            if wb.search == "brave" and not search.storage_rights and self.web.mode != "replay":
                items.append(
                    "Live Brave recording requires storage_rights: true on an eligible plan."
                )
        return " | ".join(items)

    def endpoint(self, model: str) -> RoleEndpoint:
        name = model_provider(model)
        profile = self.profiles.get(name)
        if profile is None:
            raise ConfigError(f"missing provider settings for {model}")
        return RoleEndpoint(name=name, model=model, api_key_env=profile.api_key_env)


def extractor_provider(cal: CalibrationConfig, name: str) -> RoleEndpoint:
    roles = cal.roles.get(name)
    if roles is None:
        raise ConfigError(f"no extractor configured for {name}")
    return cal.endpoint(roles.extractor)


def verifier_provider(cal: CalibrationConfig, name: str) -> RoleEndpoint:
    roles = cal.roles.get(name)
    if roles is None or not roles.verifier:
        raise ConfigError(f"set verifier in models for {name} to check factual claims")
    return cal.endpoint(roles.verifier)
