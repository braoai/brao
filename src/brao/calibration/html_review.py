"""Review visible HTML edits independently of what the replay extractor retains."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import unquote_plus, urljoin

from markdown_it import MarkdownIt

from brao.config.governance import GovernanceConfig
from brao.errors import ConfigError
from brao.redact import redact
from brao.web.fetch import hidden_element
from brao.web.http import public_url

_VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_INLINE = {"a", "b", "code", "em", "i", "span", "strong"}


@dataclass(frozen=True)
class VisibleCopy:
    original: str
    variant: str
    reviewed: str


def _permitted_link(url: str, target: str, rules: GovernanceConfig) -> bool:
    allowed = rules.edits.inserted_html
    if "href" not in allowed.allowed_attributes.get("a", ()):
        return False
    try:
        if public_url(urljoin(url, target)).host != public_url(url).host:
            return False
    except ValueError:
        return False
    reject = rules.always_reject
    return not any(
        re.search(pattern, unquote_plus(target), re.I)
        for pattern in (*reject.instructions_to_ai, *reject.hidden_text, *reject.urgency)
    )


def markdown_review_text(
    url: str, original: str, variant: str, reviewed: str, rules: GovernanceConfig
) -> str | None:
    """Check links in context, including reference definitions outside the edited block."""
    parser = MarkdownIt("commonmark").enable("table")

    def targets(text: str) -> Counter[tuple[str, str]]:
        return Counter(
            (token.type, str(token.attrGet("href") or token.attrGet("src") or ""))
            for block in parser.parse(text)
            for token in block.children or ()
            if token.type in {"link_open", "image"}
        )

    links = targets(variant)
    for kind, target in links - targets(original):
        if kind == "image" or not _permitted_link(url, target, rules):
            return None
    # Check rendered words separately from link destinations. Substituting
    # a validated URL in the source could also erase another URL's prefix.
    lines = []
    for block in parser.parse(reviewed):
        if block.type in {"html_block", "code_block", "fence"}:
            lines.append(block.content)
        if block.type == "inline":
            lines.append(
                "".join(
                    " " if token.type in {"hardbreak", "softbreak"} else token.content
                    for token in block.children or ()
                )
            )
    return "\n".join(lines)


class _Copy(HTMLParser):
    """Keep non-editable markup and hidden sections fixed across the two sources."""

    def __init__(self, source: str, url: str, rules: GovernanceConfig):
        super().__init__()
        self.url = url
        self.rules = rules
        self.fixed: list[str] = []
        self.text: list[str] = []
        self.links: list[str] = []
        self.stack: list[tuple[str, bool, bool]] = []
        self.feed(source)
        self.close()
        if self.stack:
            raise ConfigError(f"unclosed HTML element in {url}. Use balanced HTML snapshots.")

    @property
    def hidden(self) -> bool:
        return bool(self.stack and self.stack[-1][1])

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        html = self.rules.edits.inserted_html
        markup = self.get_starttag_text() or ""
        hidden = (
            self.hidden
            or hidden_element(tag, dict(attrs))
            or any(
                (
                    name == "style"
                    and any(
                        # HTMLParser strips the closing quote. Restore a CSS
                        # boundary for rules such as opacity:0 at the end.
                        re.search(p, (value or "").strip() + ";", re.I)
                        for p in self.rules.always_reject.hidden_text
                    )
                )
                for name, value in attrs
            )
        )
        fixed = hidden or tag not in html.allowed_tags
        for key, value in attrs:
            if key not in html.allowed_attributes.get(tag, ()) or not value:
                fixed = True
            elif key == "href":
                fixed |= not _permitted_link(self.url, value, self.rules)
                if not hidden:
                    self.links.append(value)
            elif not re.fullmatch(r"[0-9]+|row|col|rowgroup|colgroup", value):
                fixed = True
        if fixed:
            self.fixed.append(markup)
        if tag not in _VOID:
            self.stack.append((tag, hidden, fixed))
        if tag not in _INLINE:
            self.text.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1][0] != tag:
            raise ConfigError(f"unbalanced HTML in {self.url}")
        if self.stack.pop()[2]:
            self.fixed.append(f"</{tag}>")
        if tag not in _INLINE:
            self.text.append("\n")

    def handle_data(self, data: str) -> None:
        (self.fixed if self.hidden else self.text).append(data)

    def handle_comment(self, data: str) -> None:
        self.fixed.append(f"<!--{data}-->")

    def handle_decl(self, decl: str) -> None:
        self.fixed.append(f"<!{decl}>")

    def handle_pi(self, data: str) -> None:
        self.fixed.append(f"<?{data}>")


def review_html(
    url: str, original: str, variant: str, insertion: str | None, rules: GovernanceConfig
) -> VisibleCopy:
    """Never use Trafilatura to decide which claims need factual approval."""
    before = _Copy(original, url, rules)
    after = _Copy(variant, url, rules)
    if before.fixed != after.fixed:
        raise ConfigError(f"HTML changes outside permitted visible content for {url}")
    review = after if insertion is None else _Copy(insertion, url, rules)
    if insertion is not None and review.fixed:
        raise ConfigError(f"HTML insertion outside the permitted markup for {url}")
    text = redact("".join(review.text))
    if not text.strip():
        raise ConfigError(f"no visible HTML text to review for {url}")

    def context(page: _Copy) -> str:
        # Show link destinations to the reviewer only when they were edited.
        links = "\nLinks\n" + "\n".join(page.links) if before.links != after.links else ""
        return redact("".join(page.text) + links)

    return VisibleCopy(context(before), context(after), text)
