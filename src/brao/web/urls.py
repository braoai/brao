"""Page identity for offline URL comparisons."""

from urllib.parse import unquote_plus, urlsplit, urlunsplit


def page_url(value: str) -> str | None:
    """Compare HTTP page identities while preserving significant path and query bytes."""
    try:
        parts = urlsplit(value)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
        ):
            return None
        name, port = parts.hostname.lower(), parts.port
    except (ValueError, TypeError):
        return None
    if ":" in name:
        name = f"[{name}]"
    if port is not None and port != {"http": 80, "https": 443}[parts.scheme]:
        name += f":{port}"
    query = "&".join(
        q
        for q in parts.query.split("&")
        if not unquote_plus(q.partition("=")[0]).lower().startswith("utm_")
    )
    return urlunsplit((parts.scheme, name, parts.path or "/", query, ""))
