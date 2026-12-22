"""Publish the independent-order comparison and its supporting question graph offline."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from brao.answer.markdown import render_reply
from brao.calibration.comparison_view import publish_comparison
from brao.calibration.funnel_graph import graph_snapshot
from brao.calibration.order_snapshot import from_order_report, refresh_order_metrics
from brao.calibration.report_folder import publish_entry, write_text
from brao.storage.blobs import BlobStore

Record = dict[str, Any]


def write_order_report(directory: Path, snapshot: Record) -> None:
    reply_html = {
        sha: render_reply(text) for sha, text in snapshot.get("texts", {}).items() if text
    }
    publish_comparison(directory, {**snapshot, "reply_html": reply_html}, "orders")


def publish_order_funnel(
    out: Path,
    stage: str,
    company: str,
    report: Record,
    groups: list[Record],
    blobs: BlobStore,
    prepare: Callable[[Record], None] | None = None,
) -> None:
    design = report["design"]
    snapshot = from_order_report(report, out / f"{stage}_report.json")
    if "primary" in snapshot:
        report["primary"] = snapshot["primary"]
    snapshot["company_name"] = company
    graph = graph_snapshot(
        stage,
        company,
        groups,
        report["web_evidence"],
        report["web_summary"],
        design["confidence"],
        blobs.available_text,
        mention_method=design["mention_method"],
        mention_protocol_sha256=design.get("mention_protocol_sha256"),
    )
    # Keep one text per blob and one trace per run across the primary sample and
    # the complete collection, which can include partial starts and recovery receipts.
    snapshot["texts"] = graph.pop("texts")
    snapshot["web"] = graph.pop("web")
    snapshot["question_graph"] = graph
    for answer in snapshot["answers"].values():
        sha = answer["blob"]
        if sha and re.fullmatch("[0-9a-f]{64}", sha) and sha not in snapshot["texts"]:
            snapshot["texts"][sha] = blobs.available_text(sha)

    snapshot["stage"] = stage
    if "extraction_retries" in report:
        snapshot["extraction_retries"] = report["extraction_retries"]
    if prepare:
        prepare(snapshot)
        refresh_order_metrics(snapshot)
        if "verification" in snapshot:
            report["verification"] = snapshot["verification"]
        if "primary" in snapshot:
            report["primary"] = snapshot["primary"]
    out.mkdir(parents=True, exist_ok=True)
    records = (
        json.dumps(
            {
                **{k: v for k, v in group.items() if k != "nodes"},
                "mention_method": graph["mention_method"],
                **node,
                "web_evidence": {
                    a["run_key"]: snapshot["web"][a["run_key"]]
                    for a in node["answers"]
                    if a["run_key"] in snapshot["web"]
                },
            },
            ensure_ascii=False,
        )
        for group in groups
        for node in group["nodes"]
    )
    write_text(out / f"{stage}_dialogues.jsonl", "".join(line + "\n" for line in records))
    write_order_report(out / stage, snapshot)
    publish_entry(out / stage, "enumerate", design["buyer_mode"])
