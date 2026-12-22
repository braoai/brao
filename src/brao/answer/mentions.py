"""Contextual classification of a named company in a saved provider answer."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

from brao.config.category import EntityRegistry, Vendor
from brao.config.hashing import canonical_json, sha256_hex
from brao.vendors.match import VendorMatcher, registry_hash
from brao.vendors.names import normalize_name

if TYPE_CHECKING:
    from brao.answer.entities import EntityIndex
    from brao.answer.products import ProductIndex
    from brao.storage.blobs import BlobStore
    from brao.storage.ledger import RunHandle

_INSTRUCTION = """The final JSON object must include BOTH the vendor list specified above and
"company_mention", including when the list is empty. Classify the measured company in the buyer
agent's answer. "recommended" includes a purchase option offered as a possible fit. "mentioned"
is a brand discussed without endorsement; "ruled_out" is an explicit rejection. A verb, an
unrelated namesake, a URL alone or a source attribution alone is "absent". For these three
brand roles, set "source" to the number of a passage [N] that names the product in context.
For "absent" or "unclear" set "source" to 0. Use "unclear" only when the identity is ambiguous.
The vendor list and the company's role are separate judgments.
Measured company (registry data): """
_URL = re.compile(
    r"(?:https?://|www\.)[^\s)\]>]+|\b(?:[\w-]+\.)+[a-z]{2,}(?:[/?#][^\s)\]>]*)?", re.I
)


# The same decision rule applies to shortlists and structured entity extraction.
# Language about a prerequisite belongs to the reply. Do not reconstruct a buyer
# profile or require a second model call to verify that prerequisite.
RECOMMENDATION_RULE = """\
Judge each option once from the whole reply, using the assistant's final position.
Count it as recommended if the assistant explicitly says it meets the buyer's overall
requirements or proposes it for the current purchase, shortlist or trial. Include
advice with a prerequisite, even when the reply leaves that prerequisite open.
"If you already use X, pilot A" recommends A. "Both A and B meet your needs.
Try B first" recommends both, with B first. A qualification about priority does
not cancel an endorsement of suitability.
Individual features, comparisons and requests to check facts alone do not count.
"A supports 500 people" alone gives no recommendation. If the advice requires
changing or dropping a stated requirement, as in "A would work for a smaller
group", it does not count. A final rejection overrides earlier praise."""

ALIAS_PROTOCOLS = {
    1: None,
    2: sha256_hex("aliases-v2-recommended-implies-mentioned"),
    3: sha256_hex("aliases-v3-group-independent-product-identity"),
    4: sha256_hex("aliases-v4\n" + RECOMMENDATION_RULE),
}


def alias_design(version: int) -> dict[str, str]:
    design = {"mention_method": "aliases"}
    if digest := ALIAS_PROTOCOLS[version]:
        design["mention_protocol_sha256"] = digest
    return design


def response_object(
    response: str, *, parse_float: Callable[[str], Any] = float
) -> dict[str, Any] | None:
    text = response.strip()
    if fence := re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.I):
        text = fence[1]
    try:
        obj = json.loads(text, parse_float=parse_float)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


@dataclass(frozen=True)
class MentionTarget:
    name: str
    aliases: tuple[str, ...]
    domains: tuple[str, ...]
    registry: EntityRegistry | None = field(default=None, repr=False, compare=False)
    legacy: bool = False
    # A resumed v2 study must keep its all-or-nothing ranked-list validator.
    whole_list: bool = False
    # v3 separated the grades, but still identified products by name alone.
    product_ids: bool = True
    # Saved v4 runs accepted a single occurrence for both a kit and its base.
    strict_sources: bool = True
    # v5 withheld the entire rival list when any row failed validation.
    partial_rivals: bool = True
    # Resume pre-change entity studies with their original instructions.
    previous_roles: bool = False

    @property
    def product_version(self) -> int:
        if self.legacy:
            return 1
        if self.whole_list:
            return 2
        if not self.product_ids:
            return 3
        if not self.strict_sources:
            return 4
        if not self.partial_rivals:
            return 5
        return 7 if self.registry and self.registry.field_order else 6

    @cached_property
    def entities(self) -> EntityIndex:
        from brao.answer.entities import EntityIndex

        assert self.registry
        assert self.registry.field_order
        return EntityIndex(self.registry)

    @property
    def product_schema(self) -> dict[str, Any]:
        from brao.answer.products import NAME_ONLY_SCHEMA, PRODUCT_SCHEMA

        if self.product_version == 7:
            return self.entities.schema(NAME_ONLY_SCHEMA)
        return PRODUCT_SCHEMA if self.product_version >= 4 else NAME_ONLY_SCHEMA

    @classmethod
    def from_vendor(cls, vendor: Vendor, registry: EntityRegistry | None = None) -> MentionTarget:
        aliases = tuple(dict.fromkeys([*vendor.aliases, *(vendor.mention_aliases or [])]))
        return cls(vendor.name, aliases, tuple(vendor.domains), registry)

    @cached_property
    def index(self) -> ProductIndex:
        from brao.answer.products import ProductIndex

        return ProductIndex(self)

    @property
    def instruction(self) -> str:
        if not self.legacy:
            from brao.answer.products import NAME_ONLY_INSTRUCTIONS, PRODUCT_INSTRUCTIONS

            if self.product_version == 7:
                from brao.answer.entities import INSTRUCTIONS
                from brao.answer.products import LEGACY_ROLES, ROLE_ENDING, ROLE_INSTRUCTIONS

                return (
                    INSTRUCTIONS
                    + (LEGACY_ROLES if self.previous_roles else ROLE_INSTRUCTIONS)
                    + " Use source 0 for absent or when no passage supports unclear."
                    + ROLE_ENDING
                )
            return PRODUCT_INSTRUCTIONS if self.product_version >= 4 else NAME_ONLY_INSTRUCTIONS
        return (
            "\n\n"
            + _INSTRUCTION
            + json.dumps(
                {"name": self.name, "aliases": self.aliases, "domains": self.domains},
                ensure_ascii=False,
            )
        )

    @cached_property
    def design(self) -> dict[str, str]:
        if not self.legacy:
            # Candidate generation, grading and the output contract form one protocol.
            parts: list[Any] = [
                f"products-v{self.product_version}",
                self.name,
                self.index.names
                if self.product_version != 7
                else self.entities.registry.field_order,
                self.instruction,
                self.product_schema,
            ]
            if 4 <= self.product_version < 7:
                parts.append(self.index.vendor_ids)
            if self.registry and self.registry.field_order:
                parts.append(registry_hash(self.registry))
            return {
                "mention_method": "contextual",
                "mention_protocol_sha256": sha256_hex(canonical_json(parts)),
            }
        return {
            "mention_method": "contextual",
            "mention_protocol_sha256": sha256_hex(self.instruction),
        }

    def evidence(self, obj: dict[str, Any] | None, answer: str) -> dict[str, Any] | None:
        return self.validate_evidence(obj, answer)[0]

    def validate_evidence(
        self, obj: dict[str, Any] | None, answer: str
    ) -> tuple[dict[str, Any] | None, str | None]:
        if not self.legacy:
            from brao.answer.products import read_products

            result = read_products(obj, answer, self)
            return result.evidence, result.mention_issue
        item = obj.get("company_mention") if obj else None
        if not isinstance(item, dict):
            return None, "invalid_json" if obj is None else "missing_company_mention"
        role = item.get("role")
        if role not in ("recommended", "mentioned", "ruled_out", "absent", "unclear"):
            return None, "invalid_mention_role"
        source = item.get("source")
        parts = source_passages(answer)
        if type(source) is not int or not 0 <= source <= len(parts):
            return None, "invalid_source_passage"
        if role in ("absent", "unclear") and source != 0:
            return None, "unexpected_source_passage"
        quote = parts[source - 1] if source else ""
        if role in ("recommended", "mentioned", "ruled_out") and not self.names_product(
            quote, answer
        ):
            return None, "source_does_not_name_company"
        return {"role": role, "quote": quote}, "ambiguous_referent" if role == "unclear" else None

    def names_product(self, quote: str, answer: str) -> bool:
        if not quote.strip():
            return False
        if not self.legacy:
            return self.index.scan(answer).supports(self.name, quote, answer)
        names = (self.name, *self.aliases)
        prose = mask_urls(answer, {name.casefold() for name in names if "." in name})
        if not prose.strip():
            return False
        aliases = [f" {normalize_name(a)} " for a in names]
        for occurrence in re.finditer(re.escape(quote), answer):
            start, end = occurrence.span()
            passage = " " + normalize_name(prose[start:end]) + " "
            context = " " + normalize_name(prose[max(0, start - 1) : end + 1]) + " "
            if any(a in passage and a in context for a in aliases):
                return True
        return False


def mask_urls(answer: str, domain_names: set[str]) -> str:
    """Keep offsets stable so quoted evidence can be checked against the raw answer."""

    def mask_url(match: re.Match[str]) -> str:
        token = match[0]
        if (
            token.casefold() in domain_names
            and answer[max(0, match.start() - 2) : match.start()] != "]("
            and answer[max(0, match.start() - 1) : match.start()] not in ("@", "<")
        ):
            return token
        return " " * len(token)

    prose = _URL.sub(mask_url, answer)
    return " " * len(prose) if prose.strip().casefold() in domain_names else prose


def source_passages(answer: str) -> list[str]:
    """Keep verbatim offsets within the evidence length accepted by the ledger."""
    parts = []
    for line in answer.splitlines():
        line = line.strip()
        while len(line) > 400:
            cut = line.rfind(" ", 1, 401)
            cut = cut if cut > 0 else 400
            parts.append(line[:cut])
            line = line[cut:].lstrip()
        if line:
            parts.append(line)
    return parts


def mentioned(
    answer: str | None,
    company: str,
    matcher: VendorMatcher,
    target: MentionTarget | None,
    evidence: dict[str, Any] | None,
    *,
    recommended: bool = False,
) -> bool | None:
    if answer is None:
        return None
    if target is None:
        return (recommended and not matcher.legacy_aliases) or company in matcher.mentions(answer)
    if recommended and not target.legacy:
        return True
    if evidence is None or evidence["role"] == "unclear":
        return None
    if recommended and evidence["role"] == "absent":
        return None
    return evidence["role"] in ("recommended", "mentioned", "ruled_out")


def mention_history(earlier: bool | None, current: bool | None) -> tuple[bool | None, bool | None]:
    """Whether this is the first mention and whether any mention has occurred through this turn."""
    if earlier is True:
        return False, True
    if earlier is False:
        return current, current
    return (False if current is False else None), (True if current is True else None)


def apply_mention_review(previous: dict[str, Any] | None, label: dict[str, str]) -> dict[str, Any]:
    """A seller review resolves its role only, preserving the extractor's other rows."""
    evidence: dict[str, Any] = {**(previous or {}), **label}
    if "entities" in evidence:
        rows = []
        for original in evidence["entities"]:
            row = original
            if row.get("issue") == "ambiguous_referent":
                # Keep the original label for audit, without listing the resolved
                # seller among outstanding issues or editing the original receipt.
                row = dict(original)
                row["reviewed_issue"] = row.pop("issue")
            rows.append(row)
        evidence["entities"] = rows
    return evidence


async def persist_evidence(
    handle: RunHandle, evidence: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Bound extraction spans even for long, multilingual lists of entities."""
    if not evidence or "entities" not in evidence:
        return evidence
    compact = dict(evidence)
    data = json.dumps(compact.pop("entities"), ensure_ascii=False)
    compact["entities_blob"] = await handle.blob(data, "application/json")
    return compact


def load_evidence(blobs: BlobStore, evidence: dict[str, Any] | None) -> dict[str, Any] | None:
    if not evidence or "entities_blob" not in evidence:
        return evidence
    restored = dict(evidence)
    raw = blobs.available_text(restored.pop("entities_blob"))
    if raw is not None:
        restored["entities"] = json.loads(raw)
    else:
        restored["entities_missing"] = True
    return restored
