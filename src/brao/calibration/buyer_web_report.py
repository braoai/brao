"""Attach reply evidence to the seller's existing report without collecting new answers."""

from collections import defaultdict
from typing import Any

from sqlalchemy import select

from brao.answer.discovery import CONTROL_PHASE
from brao.calibration.agreement_report import collection_diagnostics
from brao.calibration.buyer_web import SIGNALS, count_label, read_web_evidence, web_counts
from brao.calibration.report_labels import NATIVE_SEARCH, SIMULATED_SEARCH, search_mode_label
from brao.runners.study import Study
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.vendors.match import VendorMatcher

Json = dict[str, Any]


def attach_web(study: Study, report: Json) -> None:
    design = report["plan"]["design"]
    groups: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    answers: dict[str, str] = {}
    for provider, state in report["providers"].items():
        point = state.get("incomplete") or state.get("last_observed") or state.get("last_complete")
        for checkpoint in [*state.get("checkpoints", []), point, state.get("last_complete")]:
            if checkpoint:
                answers.update(
                    (a["run_key"], a["answer_blob"])
                    for r in checkpoint.get("funnel", [])
                    for a in r["answers"]
                )
        if point:
            for r in point.get("funnel", []):
                for a in r["answers"]:
                    named = a.get("company_named_by_buyer", r["company_named_by_buyer"])
                    scope = "Full brief"
                    if r["scenario"] != "control":
                        scope = {
                            True: "After buyer named company",
                            False: "Before buyer named company",
                            None: "Buyer wording unknown",
                        }[named]
                    groups[provider, r["harness"], r["brief"], scope].add(a["run_key"])

    paths = storage_paths(study.calibration)
    if not paths.db.is_file() or (not answers and design.get("collection") != "agreement"):
        report.update(web_evidence={}, web_summary=[])
        return
    extra: dict[tuple[str, str], set[str]] = defaultdict(set)
    engine = open_engine(paths.db, read_only=True)
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("BEGIN")
            # Keep discovery out of paired inference. The descriptive full-brief
            # row alone combines matching native controls across the two stages.
            native_controls = {
                (provider, brief)
                for provider, arm, brief, scope in groups
                if arm == "bb" and scope == "Full brief"
            }
            if native_controls:
                for provider, intent, key, blob in conn.execute(
                    select(
                        t.runs.c.provider,
                        t.runs.c.intent_id,
                        t.runs.c.run_key,
                        t.runs.c.answer_blob,
                    ).where(
                        t.runs.c.experiment == design["experiment"],
                        t.runs.c.phase == CONTROL_PHASE,
                        t.runs.c.harness == "bb",
                        t.runs.c.status == "done",
                        t.runs.c.answer_blob.is_not(None),
                        t.runs.c.extraction != "refused",
                    )
                ):
                    turn = study.buyer_turns.get(intent)
                    if (
                        turn
                        and (provider, turn.brief) in native_controls
                        and turn.scenario == "control"
                    ):
                        extra[provider, turn.brief].add(key)
                        answers[key] = blob
            evidence = read_web_evidence(
                conn,
                BlobStore.local(paths.blobs),
                VendorMatcher(study.pack.vendors),
                design["company_vendor"],
                answers,
            )
            if design.get("collection") == "agreement":
                report["agreement_collection"] = {
                    provider: collection_diagnostics(
                        conn,
                        design["experiment"],
                        dict.fromkeys(("bb", "wb"), design["phase"]),
                        provider,
                        BlobStore.local(paths.blobs),
                        set(evidence),
                    )[1]
                    for provider in report["providers"]
                }
    finally:
        engine.dispose()
    summary = []
    for (provider, arm, brief, scope), members in groups.items():
        discovery = extra.get((provider, brief)) if arm == "bb" and scope == "Full brief" else None
        if discovery:
            summary.append(
                {
                    "provider": provider,
                    "arm": arm,
                    "brief": brief,
                    "scope": "Preliminary full-brief control",
                    "replies": len(discovery),
                    "counts": web_counts(discovery, evidence),
                }
            )
        if (
            scope == "Before buyer named company"
            and (provider, arm, brief, "After buyer named company") not in groups
        ):
            scope = "Dialogue replies without buyer naming"
        summary.append(
            {
                "provider": provider,
                "arm": arm,
                "brief": brief,
                "scope": scope,
                "replies": len(members),
                "counts": web_counts(members, evidence),
            }
        )
        if discovery:
            combined = sorted(members | discovery)
            summary.append(
                {
                    "provider": provider,
                    "arm": arm,
                    "brief": brief,
                    "scope": "Full brief including discovery",
                    "stage_replies": len(members),
                    "discovery_replies": len(discovery),
                    "replies": len(combined),
                    "run_keys": combined,
                    "counts": web_counts(combined, evidence),
                }
            )
    report.update(web_evidence=evidence, web_summary=summary)


def web_table(rows: list[Json]) -> list[str]:
    if not rows:
        return []
    labels = [
        "Searched",
        "Name in query",
        "Site among sources",
        "Page requested",
        "Page returned",
        "Answer link or citation",
        "Third-party mention",
        "Third-party link",
    ]
    lines = [
        "### Search and company sources",
        "",
        "Counts are distinct replies with a recorded event / replies with observable evidence. "
        "A staged dialogue can contribute several replies. The buyer wording reflects what "
        "the buyer had said by each reply. The combined full-brief row counts the initial "
        "native controls plus fresh native replies from this run."
        + (
            f" In each paired round {NATIVE_SEARCH} and {SIMULATED_SEARCH} "
            "answer the same brief independently."
            if {"bb", "wb"} <= {row["arm"] for row in rows}
            else ""
        ),
        "",
        "| Brief | Arm | Buyer wording | Replies | " + " | ".join(labels) + " |",
        "|---|---|---|---:|" + "---:|" * len(labels),
    ]
    for row in rows:
        counts = " | ".join(count_label(row["counts"][k]) for k in SIGNALS)
        scope = {
            "Full brief": "Full brief (this run)",
            "Full brief including discovery": "Full brief (native total across stages)",
        }.get(row["scope"], row["scope"])
        lines.append(
            f"| {row['brief']} | {search_mode_label(row['arm'])} | {scope} | "
            f"{row['replies']} | {counts} |"
        )
    lines += [
        "",
        "The question graph contains the recorded queries, source URLs and tool errors for each "
        "reply. Native returns require a provider "
        "retrieval result. OpenAI exposes page requests.",
    ]
    if any(row.get("provider") == "google" for row in rows):
        lines.append("Archived Gemini replies omit the search-result list.")
    lines.append("")
    return lines
