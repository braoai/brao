"""Study-local CLDR data. Never change the process locale or import a module from YAML."""

import re
from functools import lru_cache

import babel
from babel import Locale, UnknownLocaleError
from babel.numbers import get_currency_name
from babel.units import UnknownUnitError, format_unit

DEFAULT = "en"
VERSION = "cldr-v1"
TAG = r"^[A-Za-z]{2,3}(?:-[A-Za-z]{4})?(?:-(?:[A-Za-z]{2}|\d{3}))?$"


@lru_cache(maxsize=64)
def language(tag: str) -> Locale:
    """Load a packaged Babel data file on demand, independent of the host's locale."""
    if not re.fullmatch(TAG, tag):
        raise ValueError("use a locale such as en, en-GB or ru-RU")
    try:
        return Locale.parse(tag, sep="-")
    except (ValueError, UnknownLocaleError) as exc:
        raise ValueError(f"unsupported study locale {tag!r}") from exc


def canonical_tag(tag: str) -> str:
    return str(language(tag)).replace("_", "-")


def protocol(tag: str) -> dict[str, str]:
    return {"locale": tag, "version": VERSION, "babel": babel.__version__}


@lru_cache(maxsize=64)
def months(tag: str) -> dict[str, int]:
    result = {"sept": 9}
    for locale in (language(DEFAULT), language(tag)):
        for mode in ("format", "stand-alone"):
            for width in ("wide", "abbreviated"):
                for month, word in locale.months[mode][width].items():
                    result[word.casefold().rstrip(".")] = int(month)
    return result


@lru_cache(maxsize=64)
def scales(tag: str) -> dict[str, tuple[int, str]]:
    """Read CLDR compact-number suffixes, including plural forms, from Babel.

    The power is the divisor, not the table key. For example, 00 million at
    10^7 still means a multiplier of 10^6. A bare 0 means no compact form.
    """
    result = {}
    # English documentation and the original explicit Russian spellings remain
    # readable in mixed-language studies. The selected locale wins on collisions.
    for source in (DEFAULT, "ru", tag):
        for variants in language(source).compact_decimal_formats.values():
            for patterns in variants.values():
                for magnitude, pattern in patterns.items():
                    if not magnitude.isdigit() or pattern.prefix[0]:
                        continue
                    word = " ".join(pattern.suffix[0].replace("'", "").split()).rstrip(".")
                    power = len(magnitude) - pattern.int_prec[0]
                    if power <= 0 or not word or (len(word) == 1 and word.isascii()):
                        continue
                    result[word.casefold()] = (power, source)
    return result


# A currency sign shared by several currencies (especially "$") cannot
# establish a currency by itself. Keep ISO codes independent of the locale.
@lru_cache(maxsize=256)
def currency_names(tag: str, code: str) -> frozenset[str]:
    names = {code}
    for n in (1, 2, 5, 1.5):
        names.add(get_currency_name(code, count=n, locale=language(tag)))
    if code == "RUB":
        names.add("₽")
        if language(tag).language == "ru":
            names.update(("руб", "рубль", "рубля", "рублей"))  # noqa: RUF001
    return frozenset(names)


@lru_cache(maxsize=256)
def unit_names(tag: str, unit: str) -> frozenset[str]:
    """Only add CLDR names for the same unit. Never convert sizes or rates."""
    # Do not let Babel guess a unit from an arbitrary seller label or change
    # the case of measurement symbols such as MB and Mb.
    if language(tag).language == "ru":
        extra = {
            "email": ("письмо", "письма", "писем"),
            "user": ("пользователь", "пользователя", "пользователей"),
            "seat": ("место", "места", "мест"),
            "row": ("строка", "строки", "строк"),
            "one_time": ("разово", "единовременно"),
        }
        if unit in extra:
            return frozenset(extra[unit])
    if unit in {"day", "week", "month", "year", "hour", "minute", "second"}:
        code = f"duration-{unit}"
    elif re.fullmatch(r"(?:kilo|mega|giga|tera|peta)?(?:byte|bit)", unit):
        code = f"digital-{unit}"
    elif unit in {"item", "meter", "kilometer", "gram", "kilogram", "liter"}:
        code = unit
    else:
        return frozenset()
    words = set()
    for n in (1, 2, 5):
        try:
            label = format_unit(n, code, locale=language(tag))
        except UnknownUnitError:
            continue
        if label.startswith(str(n)):
            words.add(label[len(str(n)) :].strip())
    if language(tag).language == "ru":
        words.update(
            {
                "month": ("мес", "месяц", "месяцев", "ежемесячно"),
                "week": ("неделю", "еженедельно"),
                "year": ("год", "ежегодно"),
                "day": ("день", "сутки", "ежедневно"),
            }.get(unit, ())
        )
    return frozenset(w for w in words if w and w != code)
