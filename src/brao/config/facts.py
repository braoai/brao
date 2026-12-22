"""Seller-reviewed product claims and their evidence."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, field_validator, model_validator

from brao.config.base import HttpUrl, Id, NonEmptyStr, StrictModel

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class FactSource(StrictModel):
    source: NonEmptyStr  # local path or final public URL
    origin: Literal["seller", "supplied", "search"]
    status: NonEmptyStr
    snapshot: Digest | None = None  # SHA-256 of the exact normalized text shown to the model
    truncated: bool = False


class Evidence(StrictModel):
    source: NonEmptyStr
    snapshot: Digest
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    quote: NonEmptyStr


class FactIssue(StrictModel):
    statement: NonEmptyStr
    reason: NonEmptyStr
    evidence: list[Evidence] = Field(default_factory=list)


class FactScope(StrictModel):
    plan: NonEmptyStr | None = None
    region: NonEmptyStr | None = None
    version: NonEmptyStr | None = None
    other: NonEmptyStr | None = None


class Fact(StrictModel):
    id: Id
    requirement: Id | None = None
    meets: bool | None = None
    statement: NonEmptyStr
    evidence_url: HttpUrl | None = None
    notes: str | None = None
    origin: Literal["seller", "research"] = "seller"
    evidence: list[Evidence] = Field(default_factory=list)
    scope: FactScope | None = None

    @property
    def scoped_statement(self) -> str:
        limits = self.scope.model_dump(exclude_none=True) if self.scope else {}
        if not limits:
            return self.statement
        return self.statement + " (" + ", ".join(f"{k}: {v}" for k, v in limits.items()) + ")"

    @model_validator(mode="after")
    def _general_facts(self) -> Fact:
        if self.requirement is None and self.meets is not None:
            raise ValueError("a general fact (requirement: null) must have meets: null")
        return self


class FactSheet(StrictModel):
    vendor: NonEmptyStr
    status: Literal["draft", "confirmed"]
    confirmed_by: NonEmptyStr | None = None
    confirmed_at: AwareDatetime | None = None
    facts: list[Fact] = Field(default_factory=list)
    sources: list[FactSource] = Field(default_factory=list)
    unresolved: list[FactIssue] = Field(default_factory=list)
    reviewed_sha256: Digest | None = None

    def review_digest(self) -> str:
        # This module is imported by the config loader, so it cannot import config.hashing.
        data = self.model_dump(mode="json", exclude={"reviewed_sha256"})
        return hashlib.sha256(
            json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()

    @field_validator("facts")
    @classmethod
    def _unique_ids(cls, facts: list[Fact]) -> list[Fact]:
        ids = [f.id for f in facts]
        if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError("duplicate fact ids: " + ", ".join(duplicates))
        return facts

    @model_validator(mode="after")
    def _consistent(self) -> FactSheet:
        if self.status == "draft":
            if any(
                x is not None for x in (self.confirmed_by, self.confirmed_at, self.reviewed_sha256)
            ):
                raise ValueError(
                    "a draft sheet must not carry confirmed_by / confirmed_at "
                    "(editing a confirmed sheet resets it to draft)"
                )
            return self
        problems: list[str] = []
        if self.confirmed_by is None:
            problems.append("confirmed_by is required")
        if self.confirmed_at is None:
            problems.append("confirmed_at is required (ISO 8601 with time zone)")
        if not self.facts:
            problems.append("a confirmed sheet needs at least one fact")
        for fact in self.facts:
            if fact.requirement is not None and fact.meets is None:
                problems.append(f"fact '{fact.id}': meets must be true or false")
            if not fact.evidence and (fact.origin == "research" or fact.evidence_url is None):
                problems.append(
                    f"fact '{fact.id}': evidence_url or a verified source quote is required"
                )
        if (self.reviewed_sha256 or self.sources or any(f.evidence for f in self.facts)) and (
            self.reviewed_sha256 != self.review_digest()
        ):
            problems.append(
                "the reviewed content changed or lacks a review stamp; confirm the draft again"
            )
        if problems:
            raise ValueError("status is confirmed but " + "; ".join(problems))
        return self
