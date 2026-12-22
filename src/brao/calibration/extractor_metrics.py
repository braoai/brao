"""Per-read text diagnostics, using the provider's page result as reference."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import pairwise
from statistics import fmean
from typing import Any

from brao.answer.markdown import reply_links
from brao.calibration.graybox_documents import source_url

Record = dict[str, Any]
METRICS = ("rouge_1", "rouge_2", "rouge_l", "links", "numbers")
PROTOCOL = "page-read-rouge-v1"
_NUMBER = re.compile(r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _lcs(a: list[str], b: list[str]) -> int:
    # ROUGE-L (Lin 2004, https://aclanthology.org/W04-1013/). Each set bit
    # marks a column where the current LCS row increases. Keep sparse token
    # positions rather than a quadratic matrix for long technical manuals.
    if len(a) > len(b):
        a, b = b, a
    positions: dict[str, list[int]] = defaultdict(list)
    for i, word in enumerate(a):
        positions[word].append(i)
    frequent: dict[str, int] = {}
    row = 0
    for word in b:
        indices = positions.get(word)
        if not indices:
            continue
        if len(indices) == 1:
            mask = 1 << indices[0]
        else:
            if word not in frequent:
                frequent[word] = sum(1 << i for i in indices)
            mask = frequent[word]
        union = mask | row
        row = union & ~(union - ((row << 1) | 1))
    return row.bit_count()


def _prf(shared: int, reference: int, candidate: int) -> Record:
    return {
        "precision": shared / candidate if candidate else None,
        "recall": shared / reference if reference else None,
        "f1": 2 * shared / (reference + candidate) if reference + candidate else None,
    }


def _numbers(text: str) -> set[Decimal]:
    prose = re.sub(r"https?://\S+", " ", text, flags=re.I)
    return {Decimal(value.replace(",", "")) for value in _NUMBER.findall(prose)}


def _links(text: str) -> set[str]:
    return {page for value in reply_links(text) if (page := source_url(value))}


def score(native: str, candidate: str) -> Record:
    ref, got = normalize(native), normalize(candidate)
    a, b = (re.findall(r"[^\W_]+", text.casefold()) for text in (ref, got))
    unigrams = (Counter(a) & Counter(b)).total()
    bigrams = (Counter(pairwise(a)) & Counter(pairwise(b))).total()
    result = {
        "exact_match": ref == got,
        "length_ratio": len(got) / len(ref),
        "rouge_1": _prf(unigrams, len(a), len(b)),
        "rouge_2": _prf(bigrams, max(0, len(a) - 1), max(0, len(b) - 1)),
        "rouge_l": _prf(_lcs(a, b), len(a), len(b)),
    }
    for key, left, right in (
        ("links", _links(native), _links(candidate)),
        ("numbers", _numbers(ref), _numbers(got)),
    ):
        result[key] = _prf(len(left & right), len(left), len(right))
    return result


def aggregate(rows: list[Record], stage: str) -> Record:
    """Macro average over reads. The denominator can differ between P, R and F1."""
    values = [row[stage] for row in rows if row.get(stage) is not None]
    result: Record = {
        "comparable": len(values),
        "unavailable": dict(
            Counter(
                row.get("reason") or f"missing_{stage}" for row in rows if row.get(stage) is None
            )
        ),
    }
    for key in ("exact_match", "length_ratio"):
        result[key] = fmean(r[key] for r in values) if values else None
    for metric in METRICS:
        result[metric] = {"n": {}}
        for key in ("precision", "recall", "f1"):
            items = [r[metric][key] for r in values if r[metric][key] is not None]
            result[metric][key] = fmean(items) if items else None
            result[metric]["n"][key] = len(items)
    return result
