"""Exact numeric expressions shared by fact checking and reference normalization."""

import re
from decimal import Decimal
from functools import lru_cache

from babel.numbers import get_decimal_symbol, get_group_symbol

from brao.config.locales import DEFAULT, language, scales

_SHORT = {"K": 3, "M": 6, "B": 9, "T": 12}
_CURRENCY = r"(?:[$€£₽]|\b(?:USD|EUR|GBP|RUB)\b)"
_MONEY_BEFORE = re.compile(_CURRENCY + r"[ \t\u00a0\u202f]*$")
_MONEY_AFTER = re.compile(r"[ \t\u00a0\u202f]*" + _CURRENCY)
_SPACE = r"[ \u00a0\u202f]"


@lru_cache(maxsize=64)
def number_pattern(locale: str) -> re.Pattern[str]:
    # Match the entire expression before interpreting its separators. Sorting
    # longest first keeps "mil millones" distinct from "mil".
    words = "|".join(
        re.escape(word).replace(r"\ ", r"[ \u00a0\u202f]+")
        for word in sorted(scales(locale), key=len, reverse=True)
    )
    return re.compile(
        r"(?<![\d.+\u2212-])(?<!\d,)"
        rf"(?P<coefficient>[-+\u2212]?(?:\d{{1,3}}(?:{_SPACE}\d{{3}})+|\d+)"
        r"(?:[.,\u2019\u066b\u066c]\d+)*(?:[eE][+-]?\d+)?)(?!\d)"
        rf"(?:[ \t\u00a0\u202f]*(?P<scale>(?i:{words})|[KMBTkmbt])(?!\w))?"
    )


@lru_cache(maxsize=64)
def _notation(locale: str) -> tuple[re.Pattern[str], str, str]:
    loc = language(locale)
    decimal = get_decimal_symbol(loc, numbering_system="default")
    group = get_group_symbol(loc, numbering_system="default")
    last, other = loc.decimal_formats[None].grouping
    sep = re.escape(group) if not group.isspace() else _SPACE
    grouped = rf"\d{{1,{other}}}(?:{sep}\d{{{other}}})*{sep}\d{{{last}}}"
    pattern = re.compile(
        rf"[+-]?(?:{grouped}|\d{{1,3}}(?:{_SPACE}\d{{3}})+|\d+)"
        rf"(?:{re.escape(decimal)}\d+)?(?:[eE][+-]?\d{{1,4}})?"
    )
    return pattern, decimal, group


def decimal_token(
    token: re.Match[str], *, unit: str | None = None, locale: str = DEFAULT
) -> Decimal | None:
    """Return no value for an unsupported expression, including a bare 30M."""
    text = token["coefficient"].replace("\u2212", "-")
    scale = " ".join((token["scale"] or "").split())
    power = 0
    if scale and scale != unit:
        if len(scale) == 1 and scale.isascii():
            # A letter alone can be a unit (B, K, m). Only expand capital
            # abbreviations next to currency. MB, Mbps etc. never match here.
            if scale not in _SHORT or not (
                _MONEY_BEFORE.search(token.string, max(0, token.start() - 12), token.start())
                or _MONEY_AFTER.match(token.string, token.end())
            ):
                return None
            power = _SHORT[scale]
        else:
            power, locale = scales(locale)[scale.casefold()]
    # Only use English punctuation as a fallback when the selected notation
    # cannot describe the token. Thus "1,500" in ru is 1.5, "1,500 million"
    # retains English grouping, and "30,000,000" works in both.
    pattern, decimal, group = _notation(locale)
    if not pattern.fullmatch(text):
        pattern, decimal, group = _notation(DEFAULT)
        if not pattern.fullmatch(text):
            return None
    amount = Decimal(re.sub(_SPACE, "", text).replace(group, "").replace(decimal, "."))
    if not power:
        return amount
    # Moving the exponent preserves every digit even with a small Decimal context.
    sign, digits, exponent = amount.as_tuple()
    return Decimal((sign, digits, int(exponent) + power))


def decimal_value(text: str, *, locale: str = DEFAULT) -> Decimal | None:
    text = text.strip()
    token = number_pattern(locale).fullmatch(text)
    if not token and text.endswith("."):
        token = number_pattern(locale).fullmatch(text[:-1])
        if not token or not token["scale"]:
            return None
    return decimal_token(token, locale=locale) if token else None
