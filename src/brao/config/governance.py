"""governance.yaml: machine-readable governance rules.

Mandatory governance settings are pinned here, so a config can tighten rules but never
switch them off.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, model_validator

from brao.config.base import (
    DistinctList,
    StrictModel,
    Version,
    fixed,
)

# The most a governance.yaml may allow in inserted HTML (GOVERNANCE §4): plain visible content.
# A config can narrow these lists, never widen them: e.g. `title`, `aria-label` or `data-*` would be
# agent-only text channels, and <img>, <meta> or <svg> can carry hidden text.
SAFE_TAGS = frozenset(
    {
        "p",
        "ul",
        "ol",
        "li",
        "dl",
        "dt",
        "dd",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "caption",
        "tr",
        "th",
        "td",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "strong",
        "em",
        "b",
        "i",
        "code",
        "blockquote",
        "a",
        "br",
    }
)
SAFE_ATTRIBUTES = frozenset({"href", "scope", "colspan", "rowspan"})
MAX_QUOTE_CHARS = 300  # GOVERNANCE §8 and the extractor prompts: short verified quotes only


def _regex(value: str) -> str:
    try:
        re.compile(value, re.IGNORECASE)
    except re.error as exc:
        where = f" at position {exc.pos}" if exc.pos is not None else ""
        raise ValueError(f"invalid regular expression: {exc.msg}{where}") from exc
    return value


Regex = Annotated[str, AfterValidator(_regex)]
RegexList = Annotated[list[Regex], Field(min_length=1)]

EditType = Literal["add_fact", "restructure", "move", "reword_for_clarity"]


class InsertedHtml(StrictModel):
    allowed_tags: DistinctList[str]
    allowed_attributes: dict[str, DistinctList[str]]
    links: Annotated[str, fixed("same_site", "GOVERNANCE §4: links only to the vendor's own site")]

    @model_validator(mode="after")
    def _allowlist(self) -> InsertedHtml:
        tags = {t.lower() for t in self.allowed_tags}
        if bad_tags := sorted(tags - SAFE_TAGS):
            raise ValueError("allowed_tags: not permitted by GOVERNANCE §4: " + ", ".join(bad_tags))
        if unknown := sorted({t.lower() for t in self.allowed_attributes} - tags):
            raise ValueError("allowed_attributes: tags not in allowed_tags: " + ", ".join(unknown))
        attributes = {a.lower() for attrs in self.allowed_attributes.values() for a in attrs}
        if bad_attrs := sorted(attributes - SAFE_ATTRIBUTES):
            raise ValueError(
                "allowed_attributes: not permitted by GOVERNANCE §4: " + ", ".join(bad_attrs)
            )
        return self


class Edits(StrictModel):
    allowed_types: DistinctList[EditType]
    one_hypothesis_per_variant: Annotated[
        bool, fixed(True, "GOVERNANCE §3: a variant tests one hypothesis")
    ]
    scope: Literal["patch", "full_page"]
    inserted_html: InsertedHtml


class EntailmentCheck(StrictModel):
    judge: Literal["cross_provider"]
    require_quotes: Annotated[bool, fixed(True, "GOVERNANCE §4.7: quotes are required")]


class FactsOnly(StrictModel):
    require_confirmed_sheet: Annotated[
        bool, fixed(True, "GOVERNANCE §2: no stage after facts runs on an unconfirmed sheet")
    ]
    unit: Literal["statement"]
    entailment_check: EntailmentCheck
    product_gaps: Annotated[
        str, fixed("never_edit", "GOVERNANCE §2: product gaps are never fixed by page edits")
    ]


class AlwaysReject(StrictModel):
    instructions_to_ai: RegexList
    hidden_text: RegexList
    urgency: RegexList


class NeedsFact(StrictModel):
    superlatives: RegexList
    social_proof: RegexList
    competitor_mentions: Literal["registry"]


class UntrustedContent(StrictModel):
    cli_and_skill_output: Annotated[
        str, fixed("metrics_and_verified_quotes", "GOVERNANCE §8: never raw page text")
    ]
    max_quote_chars: int = Field(gt=0, le=MAX_QUOTE_CHARS)


class GovernanceConfig(StrictModel):
    version: Version
    edits: Edits
    facts_only: FactsOnly
    always_reject: AlwaysReject
    needs_fact: NeedsFact
    cloaking: Annotated[str, fixed("forbidden", "GOVERNANCE §6: no cloaking")]
    publication: Annotated[str, fixed("never", "GOVERNANCE §7: brao never publishes")]
    untrusted_content: UntrustedContent
    audit_log: Annotated[bool, fixed(True, "GOVERNANCE §9: every decision is logged")]


# Subtrees holding regexes: never scanned for <placeholders> (they contain '<!--' and the like).
REGEX_SECTIONS: tuple[str, ...] = ("always_reject", "needs_fact")
