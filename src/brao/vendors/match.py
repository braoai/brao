"""Matching agent output to the vendor registry (METRICS §0: post-hoc, versioned by registry hash).

Names, in order (the first step that decides wins):
1. exact: the normalized name, or its space-free form, equals an alias of exactly one vendor
   ("Rally Bar", "Room Kit" -> "roomkit");
2. contained: the longest alias occurring contiguously in a qualified name
   ("Logitech Rally Bar (VR0019)");
3. fuzzy: a typo of one vendor's alias above a high threshold ("Logitehc").
Two vendors tied at the deciding step make the name ambiguous: it is never guessed and maps to
`other:<normalized>` like an unknown name.

URLs: `url_patterns` (fnmatch on host+path) first, then the vendor's registrable `domains`. A page
on a multi-product domain (microsoft.com) matches only through a pattern.
"""

from __future__ import annotations

import difflib
import fnmatch
import re
from dataclasses import dataclass
from typing import Literal

from brao.config.category import EntityRegistry
from brao.config.hashing import canonical_json, sha256_hex
from brao.domains import host_and_path, registrable_domain
from brao.vendors.names import normalize_attribute, normalize_name

Method = Literal["exact", "contained", "fuzzy", "ambiguous", "unknown"]

FUZZY_THRESHOLD = 0.88
FUZZY_MARGIN = 0.04  # the best vendor must beat every other vendor by this much
MIN_FUZZY_CHARS = 5


@dataclass(frozen=True, slots=True)
class NameMatch:
    vendor_id: str  # a registry id, or "other:<normalized>"
    method: Method
    candidates: tuple[str, ...] = ()  # the tied vendors when ambiguous

    @property
    def known(self) -> bool:
        return not self.vendor_id.startswith("other:")


def registry_hash(registry: EntityRegistry) -> str:
    snapshot = registry.model_dump(mode="json")
    # Keep ungrouped registries stable across resumes of existing studies.
    if not registry.field_order:
        for k in ("field_order", "descriptions", "dictionaries", "dictionary_keys"):
            snapshot.pop(k, None)
    if not registry.fallback_fields:
        snapshot.pop("fallback_fields", None)
    if not snapshot["groups"]:
        del snapshot["groups"]
    for vendor in snapshot["vendors"]:
        if not vendor["attributes"]:
            del vendor["attributes"]
        if vendor["group"] is None:
            del vendor["group"]
    return sha256_hex(canonical_json(snapshot))


class VendorMatcher:
    def __init__(
        self,
        registry: EntityRegistry,
        *,
        exact_names: bool = False,
        legacy_aliases: bool = False,
        legacy_groups: bool = False,
    ) -> None:
        self.registry = registry
        self.exact_names = exact_names
        self.legacy_aliases = legacy_aliases
        self.legacy_groups = legacy_groups
        self.hash = registry_hash(registry)
        self.groups = {v.id: v.group for v in registry.vendors if v.group is not None}
        self._group_prefixes = sorted(
            (
                (normalize_name(alias), group)
                for group, spec in registry.groups.items()
                for alias in spec.aliases
            ),
            key=lambda item: -len(item[0]),
        )
        # alias (normalized) -> vendor ids; the vendor's display name counts as an alias
        self._aliases: dict[str, set[str]] = {}
        self._compact: dict[str, set[str]] = {}
        self._field_values = {v.id: v.attributes for v in registry.vendors}
        self._vocabulary: dict[str, dict[str, set[str]]] = {}
        for field, vocabulary in registry.dictionaries.items():
            terms = self._vocabulary.setdefault(field, {})
            for code, forms in vocabulary.items():
                for word in forms:
                    terms.setdefault(normalize_attribute(word), set()).add(code)
        self._domains: dict[str, str] = {}
        self._patterns: list[tuple[str, str]] = []
        for vendor in registry.vendors:
            for alias in (vendor.name, *vendor.aliases):
                normalized = normalize_name(alias)
                if not normalized:
                    continue
                self._aliases.setdefault(normalized, set()).add(vendor.id)
                self._compact.setdefault(normalized.replace(" ", ""), set()).add(vendor.id)
            for domain in vendor.domains:
                self._domains[domain] = vendor.id
            self._patterns.extend((pattern, vendor.id) for pattern in vendor.url_patterns)
        # longest aliases first for the "contained" step
        self._by_length = sorted(
            ((tuple(alias.split()), ids) for alias, ids in self._aliases.items()),
            key=lambda item: (-len(item[0]), -len(" ".join(item[0]))),
        )
        # free-text detection: mention_aliases when given (names that are also ordinary words)
        mention: dict[tuple[str, ...], set[str]] = {}
        for vendor in registry.vendors:
            names = (
                vendor.mention_aliases
                if vendor.mention_aliases is not None
                else [vendor.name, *vendor.aliases]
            )
            for alias in names:
                if normalized := normalize_name(alias):
                    mention.setdefault(tuple(normalized.split()), set()).add(vendor.id)
        self._mentions = sorted(mention.items(), key=lambda item: -len(item[0]))

    # -- names --

    def match_name(self, raw: str) -> NameMatch:
        normalized = normalize_name(raw)
        other = f"other:{normalized}"
        if not normalized:
            return NameMatch(other, "unknown")
        for index in (self._aliases, self._compact):
            key = normalized if index is self._aliases else normalized.replace(" ", "")
            ids = index.get(key)
            if ids:
                return self._decide(ids, "exact", other)
            # Contextual grades have already resolved identities. Never turn a
            # literal new model (e.g. MeetingBar A30) into its registered sibling A40.
            if self.exact_names:
                return NameMatch(other, "unknown")
        # Older studies used group prefixes to suppress contained and fuzzy matches.
        if self.legacy_groups and self.group_for(other) is not None:
            return NameMatch(other, "unknown")
        tokens = tuple(normalized.split())
        best_len: int | None = None
        found: set[str] = set()
        for alias_tokens, ids in self._by_length:
            if best_len is not None and len(alias_tokens) < best_len:
                break
            if _contains(tokens, alias_tokens):
                best_len = len(alias_tokens)
                found |= ids
        if found:
            if not self.legacy_groups and len(found) == 1 and best_len:
                # "Bar Ultra" may be a new model even if "Bar" is registered.
                # Keep a known SKU or a parenthetical annotation attached to its
                # product. Group definitions must never change this decision.
                prefix = " ".join(tokens[:best_len])
                if self._aliases.get(prefix) == found:
                    suffix = " ".join(tokens[best_len:])
                    qualifier = re.split(r"[(\[+]|\s+with\s+", raw, maxsplit=1, flags=re.I)
                    extra_ids = self._aliases.get(suffix)
                    if extra_ids and extra_ids != found:
                        return self._decide(found | extra_ids, "contained", other)
                    if suffix and not extra_ids and normalize_name(qualifier[0]) != prefix:
                        return NameMatch(other, "unknown")
            return self._decide(found, "contained", other)
        compact = normalized.replace(" ", "")
        if len(compact) >= MIN_FUZZY_CHARS:
            scores: dict[str, float] = {}
            for alias, ids in self._compact.items():
                ratio = difflib.SequenceMatcher(None, compact, alias).ratio()
                for vendor_id in ids:
                    scores[vendor_id] = max(scores.get(vendor_id, 0.0), ratio)
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            if ranked and ranked[0][1] >= FUZZY_THRESHOLD:
                top_id, top = ranked[0]
                if len(ranked) == 1 or ranked[1][1] <= top - FUZZY_MARGIN:
                    return NameMatch(top_id, "fuzzy")
                tied = tuple(sorted(v for v, s in ranked if s > top - FUZZY_MARGIN))
                return NameMatch(other, "ambiguous", tied)
        return NameMatch(other, "unknown")

    @staticmethod
    def _decide(ids: set[str], method: Method, other: str) -> NameMatch:
        if len(ids) == 1:
            return NameMatch(next(iter(ids)), method)
        return NameMatch(other, "ambiguous", tuple(sorted(ids)))

    def vendor_id(self, raw: str) -> str:
        return self.match_name(raw).vendor_id

    def field_value(self, key: str, field: str, observed: str | None = None) -> str | None:
        """Registry values win. Only infer dictionary prefixes for the first field."""
        # A dictionary spelling can belong to multiple manufacturers. For
        # registered products the study's key is unambiguous even in that case.
        if code := self.registry.dictionary_keys.get(key, {}).get(field):
            return code
        values = self._field_values.get(key, {}).get(field)
        raw = values[0] if values else observed
        if raw:
            # Use the same equality as the entity lookup so Pro+ and Pro
            # remain distinct when applying closing conditions.
            normalized = normalize_attribute(raw)
            if field not in self._vocabulary:
                return normalized
            if raw in self.registry.dictionaries[field]:
                return raw
            matches = self._vocabulary[field].get(normalized, set())
            return next(iter(matches)) if len(matches) == 1 else None
        if self.registry.field_order[:1] == (field,):
            return self.group_for(key)
        return None

    def field_aliases(self, key: str, field: str, value: str | None) -> set[str]:
        """Compare every declared spelling, without merging unrelated entities."""
        if value is None:
            return set()
        if field in self._vocabulary:
            return {value}
        aliases = self._field_values.get(key, {}).get(field, [])
        return {value, *(normalize_attribute(word) for word in aliases)}

    def group_for(self, vendor_id: str) -> str | None:
        """Only infer a group for a product outside the registry."""
        if not vendor_id.startswith("other:"):
            return self.groups.get(vendor_id)
        # Match the longest whole prefix. A brand on a bundled accessory
        # must not turn a different manufacturer's product into a sibling.
        name = vendor_id.removeprefix("other:")
        for prefix, group in self._group_prefixes:
            if name == prefix or name.startswith(prefix + " "):
                matches = {code for term, code in self._group_prefixes if term == prefix}
                return group if len(matches) == 1 else None
        return None

    def mentions_company(self, text: str, company: str) -> bool:
        """Same unambiguous aliases as mentions(), without scanning long documents for rivals."""
        tokens = tuple(normalize_name(text).split())
        return any(ids == {company} and _contains(tokens, alias) for alias, ids in self._mentions)

    def mentions(self, text: str) -> set[str]:
        """Vendors named anywhere in free text (whole words), e.g. to keep briefs vendor-free."""
        tokens = tuple(normalize_name(text).split())
        found: set[str] = set()
        for alias_tokens, ids in self._mentions:
            if len(ids) == 1 and _contains(tokens, alias_tokens):
                found |= ids
        return found

    # -- URLs --

    def match_url(self, url: str) -> str | None:
        """Registry id owning the URL, or None (a generic page of a multi-product domain: None)."""
        target = host_and_path(url)
        if target is None:
            return None
        for pattern, vendor_id in self._patterns:
            if fnmatch.fnmatchcase(target, pattern):
                return vendor_id
        domain = registrable_domain(url)
        return self._domains.get(domain) if domain else None


def _contains(tokens: tuple[str, ...], part: tuple[str, ...]) -> bool:
    size = len(part)
    return any(tokens[i : i + size] == part for i in range(len(tokens) - size + 1))
