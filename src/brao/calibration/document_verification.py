"""Plan answer-independent verification of page text and aggregate its read-level grades."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from fractions import Fraction
from typing import Any

from brao.answer import verification as v
from brao.calibration.graybox_documents import source_url
from brao.calibration.page_reads import local_pages, native_pages
from brao.config.hashing import canonical_json
from brao.config.verification import FactCheck, PriceRule, RecordRule

Record = dict[str, Any]
STAGES = ("native", "raw", "extracted", "delivered", "filtered")
CHUNK = 24000
OVERLAP = 1200
PROTOCOL = {
    "version": "grounded-page-v1",
    "chunk_chars": CHUNK,
    "overlap_chars": OVERLAP,
    "url": "source.url",
    "unit": "page_read",
}
UNKNOWN = "technical_unknown"


def supported_raw(page: Record) -> bool:
    """A partial HTTP body or a binary file cannot establish that a fact is absent."""
    return page.get("raw_complete") is True and page.get("media_type") in (
        "text/html",
        "text/markdown",
        "text/plain",
        "application/xhtml+xml",
        "text/x-markdown",
    )


def chunks(text: str) -> Iterator[tuple[int, str]]:
    """Cover the entire document, preferring breaks between lines."""
    start = 0
    while start < len(text):
        end = min(start + CHUNK, len(text))
        if end < len(text):
            split = text.rfind("\n", end - CHUNK // 4, end)
            if split != -1:
                end = split + 1
        yield start, text[start:end]
        if end == len(text):
            break
        start = end - OVERLAP


def documents(answer: Record, web: Record, scope: str, url: str, *, replayed: bool) -> list[Record]:
    """Only grade the rule's reference URL, never another page in the same answer."""
    side = answer.get("side", "native")
    if side in ("native", "blackbox"):
        pages = native_pages(web) if scope in ("native", "filtered") else []
    else:
        pages = (
            local_pages(answer["paired_turn"], side, replayed=replayed, include_fallback=True)
            if scope != "native"
            else []
        )
    exact = source_url(url)
    return [p for p in pages if p["url"] == exact]


def grade_text(rule: FactCheck, page: Record, results: Record, errors: dict[str, str]) -> Record:
    if not page.get("chunks"):
        return {"status": UNKNOWN, "reason": "missing_input_text"}
    # A claim repeated in the chunk overlap is one assertion. Let the existing
    # typed grader resolve conflicting values across the entire page.
    claims = []
    for part in page["chunks"]:
        key = part["extraction_key"]
        if key not in results:
            reason = errors.get(key, "awaiting_extraction")
            if rule.scope == ["filtered"] and key in errors:
                reason = "verification_failed"
            return {"status": UNKNOWN, "reason": reason}
        for claim in results[key]["claims"]:
            if claim not in claims:
                claims.append(claim)
    return v.grade(rule, {"claims": claims})


def _identities(rule: FactCheck, grade: Record) -> set[str]:
    """The rule fixes the seller and property. Compare all remaining typed fields together."""
    if grade["status"] not in ("match", "mismatch"):
        return set()
    if isinstance(rule, PriceRule) and rule.expected.per:
        # A non-ambiguous grade already enforces the same unit, period and
        # currency. Compare exact rates, independent of the displayed basis.
        return {
            str(Fraction(total) / Fraction(claim["per"]["value"]))
            for total, claim in zip(grade["observed_values"], grade["claims"], strict=True)
        }
    identities = set()
    for step in grade["normalization"]:
        value = step["normalized"]
        if isinstance(rule, RecordRule):
            if step["selection"] != "applicable":
                continue
            # Context keys use the grader's case/space equivalence. Explicit
            # universal quantifiers stay distinct from named plans or views.
            value = dict(value)
            for name in rule.by:
                if isinstance(value[name], str):
                    value[name] = " ".join(value[name].casefold().split())
                elif isinstance(value[name], dict) and "all" in value[name]:
                    value[name] = {"all": True}
        identities.add(canonical_json(value))
    return identities


def _attribute(
    rule: FactCheck, output: Record, inputs: list[Record], results: Record, errors: dict[str, str]
) -> Record:
    """Matching content supports a source, but cannot prove which input the code used."""
    status = output["status"]
    identity = _identities(rule, output)
    matched: set[str] = set()
    unresolved = status in (UNKNOWN, "ambiguous")
    selected = False
    if identity:
        for doc in inputs:
            grade = grade_text(rule, doc, results, errors)
            if grade["status"] in (UNKNOWN, "ambiguous"):
                unresolved = True
            elif identity & _identities(rule, grade):
                matched.add(doc["url"])
                selected |= doc["selected"]
    attribution = "unknown" if unresolved else "none"
    if matched and not unresolved:
        attribution = "unique" if len(matched) == 1 else "multiple"
    evidence: Record = {
        "output_status": status,
        "input_count": len(inputs),
        "attribution": attribution,
        "matching_urls": sorted(matched),
    }
    # Keep the stdout observation even when a different URL is the only
    # compatible source. A source-specific rule needs support on its own read.
    if identity and not selected:
        evidence.update(
            status=UNKNOWN,
            reason="incomplete_input_evidence" if unresolved else "unsupported_by_selected_read",
        )
    return evidence


def grade_document(
    rule: FactCheck, page: Record, results: Record, errors: dict[str, str]
) -> Record:
    receipt = dict(page)
    inputs = receipt.pop("_program_inputs", None)
    if "status" in receipt:
        return receipt
    grade = grade_text(rule, receipt, results, errors)
    if rule.scope != ["filtered"]:
        return {**receipt, **grade}
    # Never publish claims, normalized values, private input jobs or free-form
    # errors from the stdout. They can reproduce arbitrary program output.
    receipt["status"] = grade["status"]
    if grade["status"] == UNKNOWN:
        receipt["reason"] = grade["reason"]
    if inputs:
        receipt.update(_attribute(rule, grade, inputs, results, errors))
    return receipt


def grade_documents(
    rule: FactCheck, pages: list[Record], results: Record, errors: dict[str, str]
) -> Record:
    graded = [grade_document(rule, p, results, errors) for p in pages]
    # The answer-level question is existential. An unobserved read can never
    # turn a known match into a miss. Keep individual reads for the extractor.
    for status in ("match", UNKNOWN, "ambiguous", "mismatch", "not_stated"):
        if item := next((g for g in graded if g["status"] == status), None):
            return {
                "status": status,
                "pages": graded,
                **({"reason": item["reason"]} if item.get("reason") else {}),
            }
    return {"status": UNKNOWN, "reason": "no_matching_page_read", "pages": []}


def grade_index(data: Record) -> dict[tuple[int, int, str, str], Record]:
    """Align the same scheduled check on the same pair, reply, URL and read."""
    lookup: dict[tuple[int, int, str, str], Record] = defaultdict(dict)
    scheduled: dict[str, set[str]] = defaultdict(set)
    for check in data.get("verification", {}).get("rows", []):
        scope = check.get("scope")
        if scope not in ("native", "extracted", "delivered"):
            continue
        if check.get("box") != ("blackbox" if scope == "native" else "graybox"):
            continue
        rule = check["rule"].rsplit("@", 1)[0]
        scheduled[rule].add(scope)
        for page in check.get("pages", []):
            key = (check["pair"], check["turn"], page["url"], page["read_id"])
            # A module and a gated final check can refer to the same reply.
            lookup[key].setdefault(rule, {})[scope] = page["status"]
    # Preserve the denominator when the opposite side did not read this URL.
    # An unconfigured scope, in contrast, must not introduce a new comparison.
    for grades in lookup.values():
        for rule, stages in grades.items():
            for stage in scheduled[rule]:
                stages.setdefault(stage, UNKNOWN)
    return lookup


def preservation(rows: list[Record], stage: str) -> Record | None:
    counts: dict[str, Record] = {}
    for row in rows:
        for name, grades in row.get("verification", {}).items():
            if "native" not in grades or stage not in grades:
                continue
            stat = counts.setdefault(
                name,
                {
                    "native_matches": 0,
                    "native_unknown": 0,
                    "comparable": 0,
                    "preserved": 0,
                    "unknown": 0,
                    "recall": None,
                },
            )
            if grades["native"] in (UNKNOWN, "ambiguous"):
                stat["native_unknown"] += 1
            if grades["native"] != "match":
                continue
            stat["native_matches"] += 1
            if row.get(stage) is None or grades[stage] in (UNKNOWN, "ambiguous"):
                stat["unknown"] += 1
                continue
            stat["comparable"] += 1
            stat["preserved"] += int(grades[stage] == "match")
            stat["recall"] = stat["preserved"] / stat["comparable"]
    return counts or None
