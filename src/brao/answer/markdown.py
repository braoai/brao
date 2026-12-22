"""Format saved replies for standalone reports without loading remote content."""

import re
from typing import cast

from markdown_it import MarkdownIt


class _ReportMarkdown(MarkdownIt):
    def validateLink(self, url: str) -> bool:
        return url.lower().startswith(("https://", "http://")) and super().validateLink(url)


_PARSER = _ReportMarkdown("commonmark", {"html": False}).enable("table").disable("image")


def render_reply(text: str) -> str:
    return cast(str, _PARSER.render(text))


def trim_url_token(token: str) -> str:
    """Drop prose punctuation while preserving balanced parentheses in a URL."""
    token = token.rstrip(".,;:!?")
    extra = max(0, token.count(")") - token.count("("))
    if extra:
        token = token[: max(len(token.rstrip(")")), len(token) - extra)]
    return token


def reply_links(text: str) -> list[str]:
    """HTTP destinations in Markdown links and bare URLs in the buyer-facing prose."""
    links: dict[str, None] = {}
    for block in _PARSER.parse(text):
        inside_link = False
        for token in block.children or []:
            if token.type == "link_open":
                inside_link = True
                href = token.attrGet("href")
                if isinstance(href, str) and href.lower().startswith(("https://", "http://")):
                    links[href] = None
            elif token.type == "link_close":
                inside_link = False
            elif token.type == "text" and not inside_link:
                for url in re.findall(r"""https?://[^\s<>"'\[\]{}]+""", token.content, re.I):
                    links[trim_url_token(url)] = None
    return list(links)


_READ_ONLY = MarkdownIt("commonmark", {"html": False}).enable("table")


def page_prose(text: str) -> str:
    """Visible page words, without Markdown destinations or bare HTTP URL tokens."""
    pieces = []
    for block in _READ_ONLY.parse(text):
        for token in block.children or ():
            if token.type in {"text", "code_inline"}:
                pieces.append(re.sub(r"""https?://[^\s<>"']+""", " ", token.content, flags=re.I))
    return " ".join(pieces)
