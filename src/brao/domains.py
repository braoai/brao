"""URL hosts and registrable domains (eTLD+1, METRICS §0).

The Public Suffix List is the copy bundled with the `publicsuffixlist` package: no runtime download.
Its version is part of the analysis environment (recorded with exports).
"""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import version
from urllib.parse import urlsplit

from publicsuffixlist import PublicSuffixList


@lru_cache(maxsize=1)
def _psl() -> PublicSuffixList:
    return PublicSuffixList()


def psl_version() -> str:
    return version("publicsuffixlist")


def host(url: str) -> str | None:
    """Lowercase host without a leading 'www.', or None for anything that is not an http(s) URL."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    name = parts.hostname.lower().rstrip(".")
    return name.removeprefix("www.")


def registrable_domain(url: str) -> str | None:
    """eTLD+1 of a URL ('https://learn.microsoft.com/x' -> 'microsoft.com'), or None."""
    name = host(url)
    if name is None:
        return None
    result: str | None = _psl().privatesuffix(name)
    return result


def host_and_path(url: str) -> str | None:
    """'host/path' as matched by entities.yml url_patterns (host without 'www.')."""
    name = host(url)
    if name is None:
        return None
    path = urlsplit(url.strip()).path or "/"
    return name + path
