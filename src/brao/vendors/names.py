"""Name normalization shared by registry validation and the vendor matcher."""

from __future__ import annotations

import re
import unicodedata

_NON_ALNUM = re.compile(r"[\W_]+")


def normalize_name(name: str) -> str:
    """Canonical form for exact comparison: NFKC, casefold, punctuation runs -> one space.

    "Rally Bar" -> "rally bar", "Room-Kit" -> "room kit".
    """
    text = unicodedata.normalize("NFKC", name).casefold()
    return " ".join(_NON_ALNUM.sub(" ", text).split())


def normalize_attribute(value: str) -> str:
    """Ignore case and whitespace. Punctuation and model suffixes can distinguish products."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())
