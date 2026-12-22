"""Auditable robots rules: RFC 9309 §§2.2–2.4, https://www.rfc-editor.org/rfc/rfc9309.

Match product tokens case-insensitively, merge their groups, use the longest path rule and
prefer Allow on ties. Crawl-delay is a conservative extension, not an RFC directive.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from urllib.parse import quote, urlsplit

VERSION = "rfc9309-v1"
UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


def normalized(value: str) -> str:
    value = quote(value, safe="/%:@!$&'()*+,;=?-._~")

    def decode(match: re.Match[str]) -> str:
        char = chr(int(match[1], 16))
        return char if char in UNRESERVED else match[0].upper()

    return re.sub(r"%([0-9A-Fa-f]{2})", decode, value)


@dataclass(frozen=True)
class Rule:
    allow: bool
    path: str
    line: int

    def matches(self, path: str) -> bool:
        pattern = normalized(self.path)
        anchored = pattern.endswith("$")
        if anchored:
            pattern = pattern[:-1]
        # Translate the glob without regex backtracking across repeated .* segments.
        parts = pattern.split("*")
        if not path.startswith(parts[0]):
            return False
        pos = len(parts[0])
        for part in parts[1:-1]:
            found = path.find(part, pos)
            if found < 0:
                return False
            pos = found + len(part)
        if len(parts) == 1:
            return not anchored or pos == len(path)
        last = parts[-1]
        return (
            path.endswith(last) and len(path) - len(last) >= pos
            if anchored
            else path.find(last, pos) >= 0
        )

    @property
    def specificity(self) -> int:
        return len(normalized(self.path).replace("*", "").removesuffix("$"))


@dataclass
class Group:
    tokens: list[str] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    delay: float = 0
    started: bool = False


@dataclass(frozen=True)
class Decision:
    token: str
    allowed: bool | None
    groups: tuple[str, ...] = ()
    rule: str | None = None
    line: int | None = None
    crawl_delay: float = 0
    reason: str = "no_matching_rule"


class Rules:
    def __init__(self, text: str) -> None:
        self.groups: list[Group] = []
        group: Group | None = None
        for number, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, value = (s.strip() for s in line.split(":", 1))
            key = key.lower()
            if key == "user-agent":
                if group is None or group.started:
                    group = Group()
                    self.groups.append(group)
                if re.fullmatch(r"[A-Za-z_-]+|\*", value):
                    group.tokens.append(value)
            elif group is not None and key in ("allow", "disallow", "crawl-delay"):
                group.started = True
                if key == "crawl-delay":
                    try:
                        delay = float(value)
                        if math.isfinite(delay) and delay >= 0:
                            group.delay = max(group.delay, delay)
                    except ValueError:
                        pass
                elif value.startswith("/"):
                    group.rules.append(Rule(key == "allow", value, number))

    def evaluate(self, token: str, url: str) -> Decision:
        selected = [g for g in self.groups if token.lower() in [t.lower() for t in g.tokens]]
        if not selected:
            selected = [g for g in self.groups if "*" in g.tokens]
        groups = tuple(dict.fromkeys(t for g in selected for t in g.tokens))
        delay = max((g.delay for g in selected), default=0)
        parsed = urlsplit(url)
        path = normalized((parsed.path or "/") + ("?" + parsed.query if parsed.query else ""))
        matches = [r for g in selected for r in g.rules if r.matches(path)]
        if parsed.path == "/robots.txt" or not matches:
            return Decision(token, True, groups, crawl_delay=delay)
        rule = max(matches, key=lambda r: (r.specificity, r.allow))
        return Decision(token, rule.allow, groups, rule.path, rule.line, delay, "matched_rule")
