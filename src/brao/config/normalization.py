"""Canonical values shared by reference validation and local claim grading."""

import re
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import TypeAlias

from brao.config.locales import DEFAULT, language, months
from brao.config.numbers import decimal_value

Value: TypeAlias = str | int | float | bool | Decimal


class UnresolvedValue(ValueError):
    """The evidence cannot be compared at the precision requested by the rule."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _date(text: str, locale: str) -> str:
    text = " ".join(text.casefold().split())
    if language(locale).language == "ru":
        text = re.sub(r"\s+(?:г\.?|года)$", "", text)  # noqa: RUF001
    if re.fullmatch(r"\d{4}(?:-\d{1,2})?|[^\W\d_]+\.? \d{4}", text):
        raise UnresolvedValue("insufficient_precision", "A full calendar date is required.")
    try:
        if iso := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text):
            return date(*map(int, iso.groups())).isoformat()
        if numeric := re.fullmatch(r"(\d{1,2})([./-])(\d{1,2})\2(\d{4})", text):
            a, b, year = int(numeric[1]), int(numeric[3]), int(numeric[4])
            if a != b and 1 <= a <= 12 and 1 <= b <= 12:
                # Generic English doesn't settle US vs UK day/month order.
                loc = language(locale)
                order = re.sub(r"[^dMy]", "", loc.date_formats["short"].pattern)
                if (loc.language == "en" and not loc.territory) or order.startswith("y"):
                    raise UnresolvedValue("ambiguous_date", "Day and month order is ambiguous.")
                month, day = (b, a) if order.startswith("d") else (a, b)
            else:
                month, day = (b, a) if a > 12 else (a, b)
            return date(year, month, day).isoformat()
        if named := re.fullmatch(
            r"(?:([^\W\d_]+)\.? (\d{1,2})|(\d{1,2})\.? ([^\W\d_]+)\.?),? (\d{4})", text
        ):
            month = months(locale)[named[1] or named[4]]
            return date(int(named[5]), month, int(named[2] or named[3])).isoformat()
    except UnresolvedValue:
        raise
    except (ValueError, KeyError):
        pass
    raise UnresolvedValue("invalid_date", "Cannot read an unambiguous calendar date.")


def _timestamp(text: str) -> str:
    # Parse RFC 3339 offsets explicitly. Keep arbitrarily precise fractional seconds
    # outside datetime, which would otherwise silently truncate after six digits.
    parts = re.fullmatch(
        r"(\d{4}-\d\d-\d\d)[Tt ](\d\d:\d\d:\d\d)(?:\.(\d+))?([Zz]|[+-](?:[01]\d|2[0-3]):[0-5]\d)?",
        text,
    )
    if parts:
        if not parts[4]:
            raise UnresolvedValue("missing_offset", "The timestamp needs a UTC offset or Z.")
        zone = "+00:00" if parts[4].upper() == "Z" else parts[4]
        try:
            instant = datetime.fromisoformat(parts[1] + "T" + parts[2] + zone)
            utc = instant.astimezone(UTC).replace(tzinfo=None)
            fraction = (parts[3] or "").rstrip("0")
            return utc.isoformat() + ("." + fraction if fraction else "") + "Z"
        except (ValueError, OverflowError):
            pass
    raise UnresolvedValue("invalid_timestamp", "Cannot read a timestamp with a UTC offset.")


def normalized(value: Value, kind: str, fmt: str | None = None, *, locale: str = DEFAULT) -> Value:
    if fmt:
        text = str(value).strip()
        return _date(text, locale) if fmt == "date" else _timestamp(text)
    if kind not in ("number", "integer") or isinstance(value, bool):
        return value
    # YAML and JSON numbers already have a decimal value, independent of display conventions.
    number = decimal_value(str(value), locale=locale if isinstance(value, str) else DEFAULT)
    if number is None:
        raise UnresolvedValue("invalid_number", "Cannot read an exact numeric value.")
    if kind == "integer" and number == number.to_integral_value():
        return int(number)
    return number


def display(value: Value) -> Value:
    # Decimal is encoded as text so the CLI and the browser keep the same precision.
    if isinstance(value, Decimal):
        if not value:
            return "0"
        text = format(value, "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    return value
