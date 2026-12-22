"""Portable, offline page-extraction diagnostics for a graybox Agreement."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from brao.calibration.document_verification import grade_index, preservation
from brao.calibration.extractor_metrics import PROTOCOL, aggregate, score
from brao.calibration.funnel_reader import QuestionGraph
from brao.calibration.graybox_documents import source_url
from brao.calibration.graybox_format import replies
from brao.calibration.page_reads import local_pages, native_pages, page_text
from brao.calibration.source_report import Report, _selected
from brao.config.hashing import sha256_hex
from brao.errors import ConfigError
from brao.storage.blobs import BlobStore

Record = dict[str, Any]
Cache = dict[tuple[str, str], Record]
STAGES = ("extracted", "delivered")


def _observations(
    data: Record,
    turn: Record,
    blobs: BlobStore | None,
    cache: Cache,
    buyer_blobs: BlobStore | None = None,
) -> list[Record]:
    design = data["graybox"]["design"]
    replayed = design.get("provider", "openai") == "openai"
    key = replies(turn).get("blackbox", {}).get("run_key")
    web = data.get("web", {}).get(key, {})
    original = {(p["url"], p["read_id"]): p for p in native_pages(web)}
    local = {(p["url"], p["read_id"]): p for p in local_pages(turn, "graybox", replayed=replayed)}
    rows = []
    for identity in sorted(original.keys() | local.keys()):
        url, read = identity
        row: Record = {"url": url, "read_id": read}
        rows.append(row)
        if identity not in original:
            # A cross-reference in a replayed tool result is not another navigation.
            if replayed and any(
                p["read_id"].split(".")[0] == read.split(".")[0] for p in original.values()
            ):
                rows.pop()
                continue
            row["reason"] = local[identity].get("reason") or "missing_native_read"
            continue
        if identity not in local:
            row["reason"] = original[identity].get("reason") or "missing_graybox_read"
            continue
        page = local[identity]
        if reason := page.get("reason"):
            row["reason"] = reason
            continue
        native = original[identity]
        ref = None
        ref_hash = native.get("native_blob") or sha256_hex(native.get("native") or "")
        for stage in STAGES:
            digest = page.get(f"{stage}_blob")
            if not digest:
                continue
            pair = (ref_hash, digest)
            if pair not in cache:
                ref = ref or page_text(native, "native", data["texts"], blobs)
                if not ref and buyer_blobs:
                    ref = page_text(native, "native", data["texts"], buyer_blobs)
                if not ref or not ref.strip():
                    row["reason"] = "missing_native_text"
                    break
                text = page_text(page, stage, data["texts"], blobs)
                if text is None:
                    continue
                cache[pair] = score(ref, text)
            row[stage] = cache[pair]
        if "delivered" in row:
            row["delivered_to"] = page["delivered_to"]
    return rows


def attach_extractor(
    data: Record,
    blobs: BlobStore,
    cache: Cache,
    *,
    recover: bool = False,
    buyer_blobs: BlobStore | None = None,
) -> None:
    """Persist only scores. A standalone report cannot read the private blob store."""
    if data["graybox"]["design"]["comparison_kind"] != "agreement":
        return
    data["graybox"]["extractor_protocol"] = PROTOCOL
    for dialogue in data["dialogues"]:
        for turn in dialogue["turns"]:
            if recover and "extractor" in turn:
                # A verification rerun with fewer private files should never erase
                # portable scores. Restore only evidence that was missing.
                old = {(r["url"], r["read_id"]): r for r in turn["extractor"]}
                if all(all(s in r for s in STAGES) for r in old.values()) and old:
                    continue
                for item in _observations(data, turn, blobs, cache, buyer_blobs):
                    key = (item["url"], item["read_id"])
                    if key not in old or any(s in item for s in STAGES):
                        combined = {**old.get(key, {}), **item}
                        if any(s in combined for s in STAGES):
                            combined.pop("reason", None)
                        old[key] = combined
                turn["extractor"] = list(old.values())
            else:
                turn["extractor"] = _observations(data, turn, blobs, cache, buyer_blobs)


def _summary(rows: list[Record]) -> Record:
    return {
        "observations": len(rows),
        "delivered_to": dict(Counter(r["delivered_to"] for r in rows if r.get("delivered_to"))),
        **{
            stage: {**aggregate(rows, stage), "verification": preservation(rows, stage)}
            for stage in STAGES
        },
    }


def _result(rows: list[Record], pairs: int) -> Record:
    by_url = defaultdict(list)
    for row in rows:
        by_url[row["url"]].append(row)
    return {
        "pairs": pairs,
        "summary": _summary(rows),
        "urls": [{"url": url, **_summary(group)} for url, group in sorted(by_url.items())],
    }


def extractor_report(
    report: Report, *, scenarios: list[str], url: str | None, turn: str | None, by_scenario: bool
) -> Record:
    if (
        not isinstance(report, QuestionGraph)
        or report.data.get("graybox", {}).get("design", {}).get("comparison_kind") != "agreement"
    ):
        raise ConfigError("report extractor requires a graybox Agreement report")
    exact = source_url(url) if url else None
    if url is not None and not exact:
        raise ConfigError("--url requires an absolute HTTP or HTTPS URL")
    if turn is not None and turn != "final" and not (turn.isdecimal() and not turn.startswith("0")):
        raise ConfigError("--turn requires a positive answer number or final")
    data = report.data
    panel = data["graybox"]
    design = panel["design"]
    names = panel.get("scenarios") or design.get("scenarios") or [design["scenario"]]
    selected = _selected(report, names, scenarios, "*")
    groups: dict[str, list[Record]] = {name: [] for name in selected}
    cache: Cache = {}
    checks = grade_index(data)
    seen = False
    for name, dialogues in selected.items():
        for dialogue in dialogues:
            for step in dialogue["turns"]:
                if turn and not (
                    step["turn"] == dialogue["final_turn"]
                    if turn == "final"
                    else str(step["turn"]) == turn
                ):
                    continue
                seen = True
                rows = step.get("extractor")
                if rows is None:
                    rows = _observations(data, step, None, cache)
                for row in rows:
                    if not exact or row["url"] == exact:
                        key = (dialogue["pair"], step["turn"], row["url"], row["read_id"])
                        groups[name].append({**row, "verification": checks.get(key, {})})
    if turn and turn != "final" and not seen:
        raise ConfigError("no selected answers at that --turn")
    result = {
        "type": "agreement",
        "provider": design.get("provider", "openai"),
        "protocol": panel.get("extractor_protocol", PROTOCOL),
        "aggregation": "mean_per_comparable_read",
        "scenarios": list(selected),
        **_result(
            [row for rows in groups.values() for row in rows], sum(map(len, selected.values()))
        ),
    }
    if by_scenario:
        result["by_scenario"] = {
            name: _result(rows, len(selected[name])) for name, rows in groups.items()
        }
    return result
