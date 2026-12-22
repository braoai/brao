"""Choose the final buyer question using only purchase options in this conversation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any

from brao.answer.discovery import CONTROL_EXTRACTOR
from brao.answer.products import PartialRivals
from brao.config.briefs import (
    AlternativeCondition,
    ComparisonConditions,
    ComparisonFallback,
    ComparisonStatus,
    CompetitorBranch,
    MentionedComparisonModule,
)
from brao.config.hashing import canonical_json, sha256_hex
from brao.prompts import render
from brao.vendors.match import VendorMatcher
from brao.vendors.names import normalize_name

if TYPE_CHECKING:
    from brao.storage.blobs import BlobStore
    from brao.storage.ledger import RunHandle

VENDOR_ROLES = (
    CONTROL_EXTRACTOR
    + """
A list offered as possible fits for this buyer counts as recommendations, including several
equally suitable options. A vendor discussed as an alternative without endorsement is mentioned.
Exclude ERP integrations, customers, publishers, and names appearing only in URLs or citations.
"""
)

MENTIONED_METHOD = "mentioned-competitors-v2"
GROUP_RULE = (
    "The IDs in mentioned_comparison_ids ask about options that met the comparison conditions "
    "in earlier assistant replies. Judge whether comparing these options still makes sense "
    "for the disclosed needs. Listing several possibilities can leave this question unanswered."
)


@dataclass(frozen=True)
class RoutingReply:
    vendors: list[dict[str, Any]] | None
    company_mentioned: bool | None
    company_recommended: bool | None
    partial_rivals: PartialRivals | None = None


@dataclass(frozen=True)
class Ending:
    kind: str  # named, open, stop (known unmet condition), or unknown
    question: str | None
    eligible: tuple[str, ...] = ()
    options: tuple[str, ...] = ()
    conditions: tuple[dict[str, Any], ...] = ()

    def record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "question": self.question,
            "eligible": list(self.eligible),
            "options": list(self.options),
            "conditions": list(self.conditions),
        }

    async def save(self, handle: RunHandle) -> None:
        from brao.storage.ledger import MAX_ATTRIBUTES_BYTES

        record = self.record()
        # One decision can include several checks for each of dozens of rivals.
        payload = json.dumps(record)
        if len(payload) > MAX_ATTRIBUTES_BYTES:
            record = {
                "kind": self.kind,
                "ending_blob": await handle.blob(payload, "application/json"),
            }
        await handle.event("buyer.ending", **record)

    @classmethod
    def from_record(cls, record: dict[str, Any], blobs: BlobStore | None = None) -> Ending:
        if blob := record.get("ending_blob"):
            from brao.errors import ConfigError

            if not blobs or not (payload := blobs.available_text(blob)):
                raise ConfigError(f"Restore the missing closing decision {blob} before resuming")
            record = json.loads(payload)
        return cls(
            record["kind"],
            record["question"],
            tuple(record["eligible"]),
            tuple(record["options"]),
            tuple(record["conditions"]),
        )

    @classmethod
    def named(
        cls,
        template: str,
        options: dict[str, str],
        *,
        seed: int,
        endpoint: str,
        repeat: int,
        eligible: tuple[str, ...],
        conditions: tuple[dict[str, Any], ...] = (),
    ) -> Ending:
        # A stable random key per vendor gives every permutation the same chance and
        # reproduces the exact question across harnesses, workers and retries.
        order = sorted(
            options, key=lambda k: sha256_hex(canonical_json([seed, endpoint, repeat, "order", k]))
        )
        names = tuple(options[k] for k in order)
        return cls(
            "named", render(template, {"options": ", ".join(names)}), eligible, names, conditions
        )


def _named_check(
    subject: str, name: str, status: ComparisonStatus, observations: list[bool | None]
) -> dict[str, Any]:
    turns = [i for i, seen in enumerate(observations, 1) if seen is True]
    return {
        "subject": subject,
        "name": name,
        "status": status,
        "turns": turns,
        "met": True if turns else None if None in observations else False,
    }


def _filter_fields(
    rule: AlternativeCondition,
    seller: str,
    matcher: VendorMatcher,
    eligible: dict[str, str],
    observations: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    """Record each predicate, including unknowns, before the minimum and draw."""
    groups = rule.groups
    assert isinstance(groups, dict)
    target = {k: matcher.field_value(seller, k) for k in groups}
    checks = []
    excluded = []
    for key, name in list(eligible.items()):
        for attr, condition in groups.items():
            seen = observations.get(key, {}).get(attr, set())
            value = matcher.field_value(key, attr)
            if len(seen) == 1:
                value = next(iter(seen))
            elif seen:
                value = None
            variants = matcher.field_aliases(key, attr, value)
            reference = matcher.field_aliases(seller, attr, target[attr])
            if value is None:
                reason = (
                    None
                    if condition == "other" and rule.unknown_groups == "keep"
                    else "unknown_group"
                )
            elif isinstance(condition, list):
                allowed = {matcher.field_value("", attr, v) for v in condition}
                reason = None if variants.intersection(allowed) else "group_not_listed"
            elif condition == "same":
                reason = None if variants & reference else "different_group"
            else:
                reason = "same_group" if variants & reference else None
            detail = {"name": name, "field": attr, "group": value, "reason": reason}
            checks.append(detail)
            if reason:
                excluded.append(detail)
                eligible.pop(key, None)
    return {
        "groups": groups,
        "company_fields": target,
        "field_checks": checks,
        "excluded": excluded,
        "unknown_groups": rule.unknown_groups or "exclude",
    }


def _filter_groups(
    rule: AlternativeCondition,
    seller: str,
    matcher: VendorMatcher,
    eligible: dict[str, str],
    observed_groups: dict[str, set[str]],
) -> dict[str, Any]:
    """Restrict the closing candidates in place and record why the pool changed."""
    groups = rule.groups
    if groups == "any":
        return {}
    seller_group = matcher.groups.get(seller)
    if seller_group is None and not isinstance(groups, list):
        raise ValueError(f"groups: {groups} requires a registry group for {seller!r}")
    excluded = []
    ungrouped = []
    inferred = []
    for key, name in list(eligible.items()):
        group = matcher.group_for(key)
        if group is None and key.startswith("other:") and len(observed_groups.get(key, ())) == 1:
            group = next(iter(observed_groups[key]))
        if group is not None and key.startswith("other:"):
            inferred.append({"name": name, "group": group})
        if groups == "other":
            if group is None:
                ungrouped.append(name)
            if group != seller_group:
                continue
            reason = "same_group"
        elif group is None:
            reason = "unknown_group"
        elif isinstance(groups, list):
            if group in groups:
                continue
            reason = "group_not_listed"
        else:
            if group == seller_group:
                continue
            reason = "different_group"
        excluded.append({"name": name, "group": group, "reason": reason})
        del eligible[key]
    return {
        "groups": groups,
        "company_group": seller_group,
        "excluded": excluded,
        "ungrouped": ungrouped,
        **({"inferred_groups": inferred} if inferred else {}),
    }


@dataclass(frozen=True)
class MentionedComparison:
    company: str
    question: str
    count: int
    priority: tuple[str, ...]
    aliases: tuple[tuple[str, str], ...]
    conditions: ComparisonConditions = field(default_factory=ComparisonConditions)
    fallback: ComparisonFallback = "decision"

    @classmethod
    def from_branch(
        cls,
        branch: CompetitorBranch | MentionedComparisonModule,
        company: str,
        main: tuple[str, ...],
        aliases: tuple[tuple[str, str], ...],
        *,
        fallback: ComparisonFallback = "decision",
    ) -> MentionedComparison:
        return cls(
            company,
            branch.question,
            (branch.max_options or 3) - 1,
            main if branch.priority is None else tuple(branch.priority),
            aliases,
            branch.conditions or ComparisonConditions(),
            fallback,
        )

    def snapshot(self, *, adaptive: bool = True) -> dict[str, Any]:
        return {
            "company": self.company,
            "question": self.question,
            "count": self.count,
            "priority": list(self.priority),
            "aliases": dict(self.aliases),
            "method": MENTIONED_METHOD,
            "conditions": self.conditions.model_dump(),
            "extractor_sha256": sha256_hex(VENDOR_ROLES),
            **({"fallback": self.fallback} if not adaptive or self.fallback == "stop" else {}),
            **({"selector_rule_sha256": sha256_hex(GROUP_RULE)} if adaptive else {}),
        }

    @cached_property
    def _aliases(self) -> dict[str, str]:
        return dict(self.aliases)

    def identity(self, matcher: VendorMatcher, name: str) -> str:
        """Always resolve saved options and candidate names with the same study aliases."""
        return matcher.vendor_id(self._aliases.get(normalize_name(name), name))

    def resolve(
        self,
        replies: list[RoutingReply],
        matcher: VendorMatcher,
        *,
        seed: int,
        endpoint: str,
        repeat: int,
        open_question: str,
    ) -> Ending:
        identity = partial(self.identity, matcher)
        observed_groups: dict[str, set[str]] = {}
        fields: dict[str, dict[str, set[str]]] = {}
        filters = self.conditions.alternatives.groups

        seller = identity(self.company)
        eligible: dict[str, str] = {}
        recommended: set[str] = set()
        observations: list[dict[str, dict[str, Any]] | None] = []
        incomplete_turns = []
        for turn, reply in enumerate(replies, 1):
            rows = reply.vendors
            blocked: set[str] = set()
            if rows is None:
                incomplete_turns.append(turn)
                if reply.partial_rivals is not None:
                    rows = reply.partial_rivals.confirmed
                    blocked = {identity(name) for name in reply.partial_rivals.unresolved}
            if rows is None:
                observations.append(None)
                continue
            observed = {}
            for item in rows:
                name = item["name"]
                key = identity(name)
                if key in blocked:
                    continue
                observed[key] = item
                if isinstance(filters, dict) and key.startswith("other:"):
                    attrs: Any = item.get("attributes", {})
                    for field_name in filters:
                        value = matcher.field_value(
                            matcher.vendor_id(name), field_name, attrs.get(field_name)
                        )
                        if value is not None:
                            fields.setdefault(key, {}).setdefault(field_name, set()).add(value)
                # A study alias can shorten "Neat Bar Ultra" to "Bar Ultra".
                # Keep the observed manufacturer even if a later reply omits it.
                if key.startswith("other:") and not matcher.legacy_groups and self.aliases:
                    group = matcher.group_for(matcher.vendor_id(name))
                    if group:
                        observed_groups.setdefault(key, set()).add(group)
            observations.append(observed)
            # A disputed later reference could have ruled out this very model.
            # Drop its earlier eligibility until a subsequent reply confirms it.
            for key in blocked:
                eligible.pop(key, None)
                recommended.discard(key)
            for key, item in observed.items():
                if key == seller:
                    continue
                if item["outcome"] == "ruled_out":
                    eligible.pop(key, None)
                    recommended.discard(key)
                else:
                    eligible[key] = item["name"]
                    if item["outcome"] == "recommended":
                        recommended.add(key)

        checks = []
        named = [("company", self.company, self.conditions.company)]
        named.extend(("vendor", name, status) for name, status in self.conditions.vendors.items())
        for subject, name, status in named:
            key = identity(name)
            if key == seller:
                seen = [
                    r.company_mentioned if status == "mentioned" else r.company_recommended
                    for r in replies
                ]
            else:
                seen = [
                    None
                    if items is None or (key not in items and reply.vendors is None)
                    else key in items
                    and (status == "mentioned" or items[key]["outcome"] == "recommended")
                    for reply, items in zip(replies, observations, strict=True)
                ]
            checks.append(_named_check(subject, name, status, seen))
        alternatives = self.conditions.alternatives
        if alternatives.status == "recommended":
            eligible = {key: name for key, name in eligible.items() if key in recommended}
        group_check = (
            _filter_fields(alternatives, seller, matcher, eligible, fields)
            if isinstance(filters, dict)
            else _filter_groups(alternatives, seller, matcher, eligible, observed_groups)
        )
        # A verified subset can prove a lower bound. It cannot prove the
        # opposite. An unreadable reply has no row-level evidence at all.
        met: bool | None = len(eligible) >= alternatives.min
        if None in observations or (incomplete_turns and not met):
            met = None
        checks.append(
            {
                "subject": "alternatives",
                "status": alternatives.status,
                "min": alternatives.min,
                **group_check,
                "observed": list(eligible.values()),
                "met": met,
                "pool_complete": not incomplete_turns,
                "incomplete_turns": incomplete_turns,
            }
        )
        if any(check["met"] is False for check in checks):
            if self.fallback == "stop":
                return Ending("stop", None, tuple(eligible.values()), conditions=tuple(checks))
            return Ending("open", open_question, tuple(eligible.values()), conditions=tuple(checks))
        if any(check["met"] is None for check in checks):
            return Ending("unknown", None, tuple(eligible.values()), conditions=tuple(checks))

        priority = list(
            dict.fromkeys(identity(name) for name in self.priority if identity(name) in eligible)
        )
        remaining = sorted(
            eligible.keys() - set(priority),
            key=lambda key: sha256_hex(canonical_json([seed, endpoint, repeat, "fill", key])),
        )
        chosen = (priority + remaining)[: self.count]
        return Ending.named(
            self.question,
            {seller: self.company, **{key: eligible[key] for key in chosen}},
            seed=seed,
            endpoint=endpoint,
            repeat=repeat,
            eligible=tuple(eligible.values()),
            conditions=tuple(checks),
        )
