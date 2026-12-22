"""Prompt templates.

`{name}` placeholders are replaced by explicit substitution in ONE pass: a value that itself
contains `{name}` (page text, a buyer brief) is never expanded again, and literal JSON braces in
templates (`{"shortlist": ...}`) are left alone because only bare identifiers count as
placeholders. A placeholder without a value, or a value without a placeholder, is an error.

Untrusted content (page text, transcripts) goes inside a tag; occurrences of the closing tag inside
the content are neutralised so the content cannot end the block early.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def template_path(name: str, owner: Path, override: str | None = None) -> Path:
    """Resolve a local override beside its YAML or use the packaged default."""
    if override is not None:
        return (owner.parent / override).resolve()
    return Path(__file__).with_name("templates") / f"{name}.md"


class PromptError(ValueError):
    pass


def placeholders(template: str) -> set[str]:
    return set(PLACEHOLDER.findall(template))


def render(template: str, values: Mapping[str, str]) -> str:
    wanted = placeholders(template)
    if missing := sorted(wanted - values.keys()):
        raise PromptError("no value for placeholder(s): " + ", ".join(missing))
    if unused := sorted(values.keys() - wanted):
        raise PromptError("template has no placeholder for: " + ", ".join(unused))
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def untrusted(tag: str, content: str) -> str:
    """`<tag>content</tag>` with any `</tag>` inside the content neutralised."""
    if not re.fullmatch(r"[a-z_]+", tag):
        raise PromptError(f"invalid tag name: {tag!r}")
    closing = re.compile(rf"</\s*{tag}\s*>", re.IGNORECASE)
    safe = closing.sub(f"</{tag}_>", content)
    return f"<{tag}>\n{safe}\n</{tag}>"


def read_template(path: Path) -> str:
    """A prompt file as sent: UTF-8 (BOM dropped), LF newlines, no trailing whitespace; the same
    normalisation as its content hash (config/hashing.py), so CRLF checkouts send identical text."""
    text = path.read_bytes().decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n").rstrip()
