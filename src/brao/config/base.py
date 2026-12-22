"""Shared building blocks for config models.

Conventions:
- every model forbids unknown keys and is immutable;
- `<placeholder>` values are accepted where a real value is filled in later (they are reported as
  warnings by `brao validate`; live stages refuse them);
- file references are kept as written (relative to the config file) and resolved by the loader,
  which also checks them (see `FileRef`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Literal, TypeVar
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

from brao.config.issues import Loc

PLACEHOLDER = re.compile(r"<[A-Za-z][\w-]*>")
DEFAULT_CONFIDENCE = 90

T = TypeVar("T")


def find_placeholders(text: str) -> list[str]:
    return PLACEHOLDER.findall(text)


def has_placeholder(value: object) -> bool:
    return isinstance(value, str) and PLACEHOLDER.search(value) is not None


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


# --- file references ---------------------------------------------------------------------------


class RefKind(StrEnum):
    INPUT = "input"  # must exist
    OUTPUT = "output"  # created by brao; not checked
    ARTIFACT = "artifact"  # produced by an earlier brao step; a warning while missing


@dataclass(frozen=True, slots=True)
class FileRef:
    loc: Loc
    value: str
    kind: RefKind
    hint: str = ""  # for ARTIFACT: which step produces the file


def _rel_path(value: str) -> str:
    if not value.strip():
        raise ValueError("path must not be empty")
    return value


RelPath = Annotated[str, AfterValidator(_rel_path)]


def _sqlite_url(value: str) -> str:
    if not value.startswith("sqlite:///") or value == "sqlite:///":
        raise ValueError(
            "only 'sqlite:///<path>' is supported in the MVP (Postgres arrives in v0.2)"
        )
    return value


SqliteUrl = Annotated[str, AfterValidator(_sqlite_url)]


def sqlite_path(url: str) -> str:
    return url.removeprefix("sqlite:///")


# --- scalar types ------------------------------------------------------------------------------

_ID = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_ENV_VAR = re.compile(r"^[A-Z_][A-Z0-9_]*$")


def _id(value: str) -> str:
    if not _ID.fullmatch(value):
        raise ValueError("must be lowercase letters, digits and underscores (e.g. rally_bar)")
    return value


def _name(value: str) -> str:
    if not has_placeholder(value) and not _NAME.fullmatch(value):
        raise ValueError("must be lowercase letters, digits, '.', '_' and '-' (e.g. video-bars-v1)")
    return value


def _env_var(value: str) -> str:
    if not _ENV_VAR.fullmatch(value):
        raise ValueError(
            "must be the NAME of an environment variable (e.g. ANTHROPIC_API_KEY), never a key "
            "itself: secrets come only from the environment"
        )
    return value


def _non_empty(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be empty")
    return value


def _http_url(value: str) -> str:
    if has_placeholder(value):
        return value
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.netloc or any(c.isspace() for c in value):
        raise ValueError("must be an http(s) URL")
    return value


Id = Annotated[str, AfterValidator(_id)]
Name = Annotated[str, AfterValidator(_name)]
EnvVarName = Annotated[str, AfterValidator(_env_var)]
NonEmptyStr = Annotated[str, AfterValidator(_non_empty)]
HttpUrl = Annotated[str, AfterValidator(_http_url)]
Probability = Annotated[float, Field(ge=0, le=1)]
OpenFraction = Annotated[float, Field(gt=0, lt=1)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]


def _yaml_repr(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value) if isinstance(value, str) else str(value)


def fixed(expected: Any, reason: str) -> AfterValidator:
    """A value the project's rules pin down; any other value is rejected with the rule cited."""

    def check(value: T) -> T:
        if value != expected or type(value) is not type(expected):
            raise ValueError(f"must be {_yaml_repr(expected)} ({reason})")
        return value

    return AfterValidator(check)


def _telemetry_off(value: bool) -> bool:
    if value:
        raise ValueError("telemetry is always off in brao")
    return value


TelemetryOff = Annotated[bool, AfterValidator(_telemetry_off)]

Version = Literal["0.1"]

# Providers whose answers we measure. Supporting models use the wider set in calibration.
ProviderName = Literal["anthropic", "openai"]
PROVIDER_NAMES: tuple[ProviderName, ...] = ("anthropic", "openai")


def _providers_selection(value: object) -> object:
    """`auto` or a non-empty list of distinct provider names, with one friendly error."""
    if value == "auto":
        return value
    if (
        isinstance(value, list)
        and value
        and all(isinstance(v, str) and v in PROVIDER_NAMES for v in value)
        and len(set(value)) == len(value)
    ):
        return value
    raise ValueError(
        "expected 'auto' or a non-empty list of distinct providers from "
        + ", ".join(PROVIDER_NAMES)
    )


ProvidersSelection = Annotated[
    Literal["auto"] | list[ProviderName], BeforeValidator(_providers_selection)
]


def distinct(values: list[T]) -> list[T]:
    if len(set(values)) != len(values):
        raise ValueError("values must be distinct")
    return values


# Non-empty list of distinct items, e.g. DistinctList[str].
DistinctList = Annotated[list[T], Field(min_length=1), AfterValidator(distinct)]
