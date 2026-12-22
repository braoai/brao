"""Polite page fetching and per-URL robots evidence; no impersonation of provider crawlers."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import version
from typing import Any
from urllib.parse import urljoin, urlsplit

from trafilatura import extract
from trafilatura.utils import load_html

from brao.config.calibration import Fetcher as FetchConfig
from brao.storage.blobs import BlobStore
from brao.storage.db import utc_now
from brao.storage.ledger import clean, short_error
from brao.web.http import PublicHTTP, Response, public_url
from brao.web.robots import VERSION, Decision, Rules

# Roles checked 2026-11-12; product coverage does not identify every native API request.
# https://developers.openai.com/api/docs/bots
# https://support.claude.com/en/articles/8896518-does-anthropic-crawl-data-from-the-web-and-how-can-site-owners-block-the-crawler
# https://developers.google.com/crawling/docs/crawlers-fetchers/google-common-crawlers
TOKENS = {
    "brao": "our_fetcher",
    "OAI-SearchBot": "search",
    "ChatGPT-User": "user_fetch_robots_may_not_apply",
    "GPTBot": "training",
    "Claude-SearchBot": "search",
    "Claude-User": "user_fetch",
    "ClaudeBot": "training",
    "Googlebot": "search",
    "Google-Extended": "training_and_specified_grounding_control_not_http_ua",
}
REGISTRY_VERSION = "provider-tokens-2026-11-12"
FETCH_VERSION = "public-http-trafilatura-v2"
EXTRACTOR_VERSION = f"trafilatura-{version('trafilatura')}"
SOURCE_EXTRACTOR_VERSION = f"{EXTRACTOR_VERSION}-static-visible-v1"
CLAUDE_EXTRACTOR_VERSION = f"{SOURCE_EXTRACTOR_VERSION}-head-text-v1"
# Only public editorial metadata. Never copy arbitrary meta tags (e.g. CSRF
# tokens), scripts, image assets or the native result from the other box.
CLAUDE_META = (
    "description",
    "og:description",
    "og:image:alt",
    "og:locale",
    "og:site_name",
    "og:title",
    "og:type",
)
REDIRECTS = {301, 302, 303, 307, 308}
ROBOTS_MAX_BYTES = 512_000  # RFC 9309 minimum parsing limit: 500 KiB
ROBOTS_TTL = 3600
ROBOTS_FAILURE_TTL = 60


def hidden_element(tag: str, attrs: Mapping[str, str | None]) -> bool:
    """Explicit HTML hiding and common inline styles only. No CSS engine or JS."""
    if tag in {
        "head",
        "script",
        "style",
        "template",
        "noscript",
        "svg",
        "iframe",
        "title",
        "textarea",
    }:
        return True
    if "hidden" in attrs or "inert" in attrs or (attrs.get("aria-hidden") or "").lower() == "true":
        return True
    style = attrs.get("style")
    if not style:
        return False
    style = re.sub(r"/\*.*?\*/|\s+|!important", "", style.lower(), flags=re.S)
    return bool(
        re.search(
            r"(?:^|;)(?:display:none|visibility:(?:hidden|collapse)|content-visibility:hidden"
            r"|(?:opacity|font-size):(?:0+(?:\.0*)?|\.0+)(?:px|em|rem|pt|%)?"
            r"|text-indent:-\d{3,}(?:px|em|rem|%))(?:;|$)",
            style,
        )
    )


def _title(document: Any) -> str | None:
    node = document.find("head/title") if document is not None else None
    return (" ".join(node.text_content().split()) or None) if node is not None else None


def document_title(body: bytes) -> str | None:
    """Only the explicit HTML title is evidence. Never synthesize one from the URL."""
    return _title(load_html(body))


def _head_text(document: Any, url: str) -> str:
    """Reconstruct a text prefix from this document before pruning its head.

    Claude text results can include a front matter block with a second copy
    of the document title. Use one line per key and a stable order so irrelevant
    DOM reordering cannot create a treatment difference.
    """
    fields = {}
    if title := _title(document):
        fields["title"] = title
    for node in document.findall("head/link"):
        if "canonical" not in (node.get("rel") or "").lower().split():
            continue
        if href := (node.get("href") or "").strip():
            try:
                fields["canonical"] = str(public_url(urljoin(url, href)))
            except ValueError:
                continue
            break
    for node in document.findall("head/meta"):
        key = (node.get("property") or node.get("name") or "").strip().lower()
        if key in CLAUDE_META and (value := " ".join((node.get("content") or "").split())):
            fields.setdefault("meta-" + key, value)
    if not fields:
        return ""
    return "---\n" + "".join(f"{key}: {fields[key]}\n" for key in sorted(fields)) + "---\n\n"


def extract_document(
    body: bytes, media: str, url: str, *, legacy: bool = False, claude_metadata: bool = False
) -> str:
    """The same full-document transform for HTTP responses and local page snapshots."""
    if media in ("text/plain", "text/markdown"):
        # Preserve Markdown headings, links and tables. Do not fetch a linked alternative.
        return body.decode("utf-8", errors="replace")
    if media not in ("text/html", "application/xhtml+xml"):
        raise ValueError(f"unsupported document type: {media}")
    prefix = ""
    document: Any = body
    if not legacy:
        document = load_html(body)
        if document is None or hidden_element(document.tag, document.attrib):
            return ""
        if claude_metadata:
            prefix = _head_text(document, url)
        # Trafilatura can retain text from explicitly hidden elements. Remove
        # those subtrees before its fallback algorithms select visible copy.
        for node in list(document.iterdescendants()):
            if isinstance(node.tag, str) and hidden_element(node.tag, node.attrib):
                node.drop_tree()
    # Barbaresi (2021) https://aclanthology.org/2021.acl-demo.15/
    # https://trafilatura.readthedocs.io/en/latest/corefunctions.html#extract
    text = (
        extract(
            document,
            url=url,
            output_format="txt",
            include_comments=False,
            include_tables=True,
            include_links=True,
            favor_recall=True,
            deduplicate=False,
        )
        or ""
    )
    # A head alone must not make an otherwise empty JS shell a successful read.
    return prefix + text if text.strip() else text


def origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


@dataclass
class RobotsDocument:
    url: str
    response: Response
    blob: str
    fetched_at: str
    monotonic_at: float
    rules: Rules | None
    missing: bool
    redirects: list[dict[str, Any]]
    cache_hit: bool = False

    @property
    def ttl(self) -> int:
        return ROBOTS_TTL if self.rules is not None or self.missing else ROBOTS_FAILURE_TTL

    def audit(self, url: str) -> dict[str, Any]:
        def decision(token: str) -> Decision:
            if self.rules is not None:
                return self.rules.evaluate(token, url)
            if self.missing:
                return Decision(token, True, reason="robots_missing")
            return Decision(token, None, reason="robots_unavailable")

        return {
            "url": url,
            "robots_url": self.url,
            "robots_status": self.response.status,
            "robots_error": self.response.error,
            "dns": self.response.dns,
            "resolved_ips": self.response.resolved_ips,
            "robots_blob": self.blob,
            "fetched_at": self.fetched_at,
            "cache_hit": self.cache_hit,
            "cache_ttl_s": self.ttl,
            "redirects": self.redirects,
            "parser_version": VERSION,
            "registry_version": REGISTRY_VERSION,
            "policies": [
                {"role": role, **asdict(decision(token))} for token, role in TOKENS.items()
            ],
        }


@dataclass
class FetchResult:
    requested_url: str
    final_url: str
    status: str = "error"
    http_status: int | None = None
    error: str | None = None
    raw_blob: str | None = None
    text_blob: str | None = None
    text: str = ""
    truncated: bool = False
    fetched_at: str = field(default_factory=utc_now)
    redirects: list[dict[str, Any]] = field(default_factory=list)
    robots: list[dict[str, Any]] = field(default_factory=list)
    user_agent: str = ""
    respect_robots: bool = True
    dns: str = "system"
    resolved_ips: list[str] = field(default_factory=list)
    extractor_version: str = EXTRACTOR_VERSION
    fetch_version: str = FETCH_VERSION
    # Optional graybox provenance. The bodies live in the private blob store.
    document: dict[str, Any] | None = None

    def report(self) -> dict[str, Any]:
        data = asdict(self)
        if self.document is None:
            data.pop("document")
        data["received_chars"] = len(data.pop("text"))
        data["note"] = (
            "robots[].policies gives the crawler rules for this path. "
            "The HTTP status and extracted text describe BRAO's own request."
        )
        return dict(clean(data))


@dataclass
class RobotsCache:
    documents: dict[str, RobotsDocument] = field(default_factory=dict)
    locks: dict[str, asyncio.Lock] = field(default_factory=dict)


_robots_cache: ContextVar[RobotsCache | None] = ContextVar("brao_robots_cache", default=None)


@contextmanager
def shared_robots_cache() -> Iterator[None]:
    """Share rules between async workers for the lifetime of one collection."""
    token = _robots_cache.set(RobotsCache())
    try:
        yield
    finally:
        _robots_cache.reset(token)


class Fetcher:
    def __init__(
        self,
        config: FetchConfig,
        blobs: BlobStore,
        *,
        http: PublicHTTP | None = None,
        retain_document: bool = False,
        source_documents: bool = False,
        claude_metadata: bool = False,
    ) -> None:
        self.config = config
        self.blobs = blobs
        self.retain_document = retain_document
        self.source_documents = source_documents
        self.claude_metadata = claude_metadata
        self.http = http or PublicHTTP(
            user_agent=config.user_agent,
            timeout=config.timeout_s,
            per_domain_rps=config.per_domain_rps,
            dns=config.dns,
        )
        self.robots_cache = _robots_cache.get() or RobotsCache()

    async def close(self) -> None:
        await self.http.close()

    async def robots(self, url: str) -> RobotsDocument:
        root = origin(url)
        async with self.robots_cache.locks.setdefault(root, asyncio.Lock()):
            old = self.robots_cache.documents.get(root)
            if old is not None and time.monotonic() - old.monotonic_at < old.ttl:
                return replace(old, cache_hit=True)
            initial = current = root + "/robots.txt"
            redirects: list[dict[str, Any]] = []
            for _ in range(6):  # follow up to five robots redirects, including across origins
                response = await self.http.get(current, limit=ROBOTS_MAX_BYTES)
                if response.error or response.status not in REDIRECTS:
                    break
                location = response.headers.get("location")
                if not location or len(redirects) == 5:
                    response.error = "robots_redirect_limit_or_missing_location"
                    break
                redirects.append(
                    {
                        "url": current,
                        "status": response.status,
                        "location": location,
                        "resolved_ips": response.resolved_ips,
                    }
                )
                try:
                    current = urljoin(current, location)
                except ValueError:
                    response.error = "invalid_robots_redirect"
                    break
            body = response.body
            rules = None
            missing = response.error is None and response.status in (404, 410)
            if (
                response.error is None
                and response.status is not None
                and 200 <= response.status < 300
            ):
                # A WAF/login HTML page is not an empty robots file.
                if body.lstrip().startswith(b"<"):
                    response.error = "robots_is_html"
                else:
                    rules = Rules(body.decode("utf-8", errors="replace"))
            blob = await asyncio.to_thread(self.blobs.put, body, "text/plain")
            doc = RobotsDocument(
                initial,
                response,
                blob.sha256,
                utc_now(),
                time.monotonic(),
                rules,
                missing,
                redirects,
            )
            self.robots_cache.documents[root] = doc
            return doc

    async def fetch(
        self,
        value: str,
        *,
        page_chars: int | None = None,
        document_reader: Callable[[bytes, str], str | None] | None = None,
        allow_url: Callable[[str], bool] | None = None,
    ) -> FetchResult:
        if page_chars is not None and page_chars <= 0:
            raise ValueError("page_chars must be positive")
        result = FetchResult(
            value,
            value,
            user_agent=self.config.user_agent,
            respect_robots=self.config.respect_robots,
            dns=self.config.dns,
            extractor_version=CLAUDE_EXTRACTOR_VERSION
            if self.claude_metadata
            else SOURCE_EXTRACTOR_VERSION
            if self.source_documents
            else EXTRACTOR_VERSION,
        )
        current = value
        seen: set[str] = set()
        for _ in range(self.config.max_redirects + 1):
            try:
                current = str(public_url(current))
            except ValueError as exc:
                result.error = str(exc)
                return result
            result.final_url = current
            if allow_url is not None and not allow_url(current):
                result.status = "domain_blocked"
                return result
            if current in seen:
                result.error = "redirect_loop"
                return result
            seen.add(current)
            document = await self.robots(current)
            audit = document.audit(current)
            result.robots.append(audit)
            ours = audit["policies"][0]
            if self.config.respect_robots and ours["allowed"] is not True:
                result.status = (
                    "robots_disallowed" if ours["allowed"] is False else "robots_unknown"
                )
                return result
            delay = float(ours["crawl_delay"]) if self.config.respect_robots else 0
            if delay > self.config.timeout_s:
                result.status, result.error = "deferred", "crawl_delay_exceeds_timeout"
                return result
            response = await self.http.get(current, limit=self.config.max_bytes, crawl_delay=delay)
            result.http_status = response.status
            result.resolved_ips = response.resolved_ips
            media = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if (
                self.retain_document
                and response.status is not None
                and response.status not in REDIRECTS
                and (response.body or not response.error)
            ):
                # Even an over-limit or unsupported response is useful evidence.
                # Never extract from a partial download or serve its prefix.
                raw = await asyncio.to_thread(self.blobs.put, response.body, media)
                result.raw_blob = raw.sha256
                result.document = {
                    "origin": "http",
                    "raw_blob": raw.sha256,
                    "raw_bytes": raw.size,
                    "raw_complete": not (
                        response.error or response.truncated or response.status == 206
                    ),
                    "media_type": media,
                    "extracted_blob": None,
                    "extracted_chars": None,
                }
            if response.error:
                result.error, result.truncated = response.error, response.truncated
                return result
            if self.retain_document and (response.truncated or response.status == 206):
                result.error, result.truncated = "partial_response", True
                return result
            if response.status in REDIRECTS:
                location = response.headers.get("location")
                if not location or len(result.redirects) == self.config.max_redirects:
                    result.error = "redirect_limit_or_missing_location"
                    return result
                result.redirects.append(
                    {
                        "url": current,
                        "status": response.status,
                        "location": location,
                        "resolved_ips": response.resolved_ips,
                    }
                )
                try:
                    current = urljoin(current, location)
                except ValueError:
                    result.error = "invalid_page_redirect"
                    return result
                continue
            if response.status is None or not 200 <= response.status < 300:
                result.error = f"http_status:{response.status}"
                return result
            converted = None
            if media not in ("text/html", "application/xhtml+xml", "text/plain") and not (
                self.source_documents and media == "text/markdown"
            ):
                if document_reader is not None:
                    try:
                        converted = await asyncio.to_thread(document_reader, response.body, media)
                    except ValueError as exc:
                        result.error = short_error(str(exc))
                        return result
                if converted is None:
                    result.status = "unsupported_content"
                    return result
            if result.raw_blob is None:
                result.raw_blob = (
                    await asyncio.to_thread(self.blobs.put, response.body, media)
                ).sha256
            # extract() operates on supplied bytes, never downloads links. Comments are not
            # buyer content; tables and link targets are useful for product research.
            try:
                text = (
                    converted
                    if converted is not None
                    else await asyncio.to_thread(
                        extract_document,
                        response.body,
                        media,
                        current,
                        legacy=not (self.source_documents or self.claude_metadata),
                        claude_metadata=self.claude_metadata,
                    )
                )
            except Exception as exc:
                result.error = short_error(f"text_extraction_failed: {type(exc).__name__}: {exc}")
                return result
            if result.document is not None:
                # Apply the same redaction before both measurements. In particular
                # a character limit must never cut through an unredacted credential.
                extracted = str(clean(text or ""))
                full = await asyncio.to_thread(self.blobs.put, extracted, "text/plain")
                result.document.update(extracted_blob=full.sha256, extracted_chars=len(extracted))
                result.truncated = page_chars is not None and len(extracted) > page_chars
                result.text = extracted[:page_chars]
            else:
                result.truncated = page_chars is not None and len(text or "") > page_chars
                result.text = str(clean((text or "")[:page_chars]))
            stored = await asyncio.to_thread(self.blobs.put, result.text, "text/plain")
            result.text_blob = stored.sha256
            result.status = "ok" if result.text else "empty"
            return result
        return result
