"""Secret detection and redaction.

Secrets come only from environment variables. Anything that reaches a user-visible message, log or
export goes through `redact()`, which removes (a) values of secret-named environment variables and
(b) strings shaped like well-known credential formats.
"""

from __future__ import annotations

import os
import re

REDACTED = "[REDACTED]"

# A credential never starts in the middle of a word ("task-…" must not match "sk-…").
_START = r"(?<![A-Za-z0-9_\-])"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(_START + pattern)
    for pattern in (
        r"sk-ant-[A-Za-z0-9_\-]{16,}",  # Anthropic
        r"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}",  # OpenAI
        r"AIza[0-9A-Za-z_\-]{30,}",  # Google API key
        r"BSA[0-9A-Za-z_\-]{20,}",  # Brave Search API
        r"gh[pousr]_[A-Za-z0-9]{30,}",  # GitHub tokens
        r"github_pat_[A-Za-z0-9_]{30,}",
        r"AKIA[0-9A-Z]{16}(?![0-9A-Z])",  # AWS access key id
        r"xox[abprs]-[A-Za-z0-9\-]{10,}",  # Slack
        r"(?i:bearer)\s+[A-Za-z0-9._\-]{20,}",
    )
)

_SECRET_ENV_NAME = re.compile(r"(?:^|_)(?:API_?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD)$")
_MIN_ENV_SECRET_LEN = 8

# Env vars that configs name as holding secrets (`*_env` fields), whatever they are called.
_registered_env_names: set[str] = set()


def register_secret_env(*names: str) -> None:
    """Also redact the values of these environment variables (e.g. api_key_env: SERP_CREDS)."""
    _registered_env_names.update(names)


def looks_like_secret(text: str) -> bool:
    """True if `text` contains something shaped like a known credential format."""
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _secret_env_values() -> list[str]:
    values = {
        value
        for name, value in os.environ.items()
        if (_SECRET_ENV_NAME.search(name.upper()) or name in _registered_env_names)
        and len(value) >= _MIN_ENV_SECRET_LEN
    }
    return sorted(values, key=len, reverse=True)


def redact_bytes(data: bytes) -> bytes:
    """Replace the values of our own secret env vars in raw bytes (any encoding-agnostic content).

    Works for every media type, including non-UTF-8 text, without decoding: stored third-party
    content stays byte-for-byte as received apart from our secrets.
    """
    for value in _secret_env_values():
        data = data.replace(value.encode("utf-8"), REDACTED.encode("ascii"))
    return data


def redact(text: str, *, patterns: bool = True) -> str:
    """Replace secrets in `text` with a fixed marker.

    With `patterns=False` only the values of our own secret env vars are replaced: used for stored
    third-party content (fetched pages), where credential-shaped examples (docs showing `sk-...`)
    must stay as the agent saw them.
    """
    for value in _secret_env_values():
        text = text.replace(value, REDACTED)
    if patterns:
        for pattern in _SECRET_PATTERNS:
            text = pattern.sub(REDACTED, text)
    return text
