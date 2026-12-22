"""Inline category metadata, matching registry and fixed-panel inputs."""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import AfterValidator, Field, model_validator

from brao.config.base import (
    Id,
    NonEmptyStr,
    OpenFraction,
    PositiveInt,
    Probability,
    RelPath,
    StrictModel,
)

_MODEL = re.compile(r"^[a-z0-9_]+/\S+$")


def _llm_model(value: str) -> str:
    if not _MODEL.fullmatch(value):
        raise ValueError("must use LiteLLM naming '<provider>/<model>', e.g. anthropic/<model>")
    return value


LlmModel = Annotated[str, AfterValidator(_llm_model)]


def train_size(n: int, train: float) -> int:
    """Number of train intents: round half up (the M2 split must use the same rule)."""
    return int(n * train + 0.5)


class CategoryInfo(StrictModel):
    id: Id
    name: NonEmptyStr
    entities: RelPath


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sha256(value: str) -> str:
    if not _SHA256.fullmatch(value):
        raise ValueError("must be a lowercase hex sha256")
    return value


Sha256 = Annotated[str, AfterValidator(_sha256)]


class FrozenIntents(StrictModel):
    """Frozen catalog identity; validation fails if the file changes afterwards."""

    path: RelPath
    sha256: Sha256


class TrainHoldoutSplit(StrictModel):
    train: OpenFraction
    holdout: OpenFraction

    @model_validator(mode="after")
    def _sums_to_one(self) -> TrainHoldoutSplit:
        if abs(self.train + self.holdout - 1) > 1e-9:
            raise ValueError("train + holdout must equal 1")
        return self


class ShortlistRequest(StrictModel):
    min: PositiveInt
    max: PositiveInt
    unspecified_probability: Probability

    @model_validator(mode="after")
    def _range(self) -> ShortlistRequest:
        if self.min > self.max:
            raise ValueError("shortlist_request.min must be <= max")
        return self


class Intents(StrictModel):
    n: PositiveInt
    shortlist_request: ShortlistRequest | None = None
    split: TrainHoldoutSplit
    frozen: FrozenIntents | None = None


class Answer(StrictModel):
    k: PositiveInt = 3
    extractor_prompt: RelPath | None = None


# --- entities.yml ------------------------------------------------------------------------------

_DOMAIN = re.compile(r"^(?!www\.)(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}$")
_URL_PATTERN = re.compile(r"^(?!www\.)(?![a-z]+://)[a-z0-9*][a-z0-9*.-]*\.[a-z*]+(?:/\S*)?$")


def _domain(value: str) -> str:
    if not _DOMAIN.fullmatch(value):
        raise ValueError(
            "must be a bare lowercase domain without scheme, path or 'www.' (e.g. logitech.com)"
        )
    return value


def _url_pattern(value: str) -> str:
    if not _URL_PATTERN.fullmatch(value):
        raise ValueError(
            "must be an fnmatch glob on host+path without scheme or 'www.' "
            "(e.g. logitech.com/*/rally-bar*)"
        )
    return value


Domain = Annotated[str, AfterValidator(_domain)]
UrlPattern = Annotated[str, AfterValidator(_url_pattern)]


class Vendor(StrictModel):
    attributes: dict[str, list[str]] = Field(default_factory=dict)
    id: Id
    name: NonEmptyStr
    group: Id | None = Field(default=None, description="Optional group for comparison eligibility.")
    aliases: list[NonEmptyStr] = Field(default_factory=list)
    # Names that identify the vendor in free text (briefs, page text). Default: name + aliases.
    # Set it when a name is also an ordinary word ("Close", "Copper", "Twenty"): e.g. "Close CRM".
    # An empty list means the vendor is never detected in free text.
    mention_aliases: list[NonEmptyStr] | None = None
    domains: list[Domain] = Field(default_factory=list)
    url_patterns: list[UrlPattern] = Field(default_factory=list)


class VendorGroup(StrictModel):
    aliases: list[NonEmptyStr] = Field(
        min_length=1, description="Whole-word prefixes for unregistered product names."
    )


class EntityRegistry(StrictModel):
    """Compiled names, dictionaries and web match rules shared by study runners."""

    descriptions: dict[str, str] = Field(default_factory=dict)
    dictionaries: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    field_order: tuple[str, ...] = ()
    fallback_fields: tuple[str, ...] = ()
    dictionary_keys: dict[str, dict[str, str]] = Field(default_factory=dict)
    vendors: list[Vendor] = Field(min_length=1)
    groups: dict[Id, VendorGroup] = Field(default_factory=dict)


class Requirement(StrictModel):
    id: Id
    text: NonEmptyStr
    check: NonEmptyStr


class RequirementsFile(StrictModel):
    groups: dict[Id, list[Requirement]] = Field(min_length=1)
