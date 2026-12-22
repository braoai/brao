"""Reconstruct the native vs original-page contrast without running the harness."""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from sqlalchemy import select

from brao.calibration import agreement_summary, graybox_native
from brao.calibration.answer_verification import attach_saved, rules_for
from brao.calibration.brief_study import load_briefs
from brao.calibration.company_check import load_check, read_check_plan
from brao.calibration.extractor_report import attach_extractor
from brao.calibration.funnel_graph import write_graph_report
from brao.calibration.funnel_reader import QuestionGraph, portable_funnel, read_funnel
from brao.calibration.graybox_protocol import original_stage, public_design
from brao.calibration.graybox_report import make_report
from brao.calibration.graybox_sources import NativeDialogue, native_pool
from brao.calibration.graybox_verification import attach_grades, verification_view
from brao.calibration.levels import error_probability
from brao.calibration.paired_goal import primary_plan
from brao.calibration.paired_score import METHOD as PAIRED_SCORE
from brao.calibration.report_folder import report_source
from brao.calibration.review_reports import refresh_primary
from brao.calibration.scenario_pool import ScenarioPool
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger

Record = dict[str, Any]


def _design(
    panel: Record, metric: str | None, turn: str | None, margin: float, confidence: float | None
) -> Record:
    original = panel["design"]
    primary = original["primary"]
    metric = metric or primary["metric"]
    turn = turn or primary["turn"]
    if metric not in panel["metrics"] or turn not in panel["turns"]:
        raise ConfigError("select a saved answer metric and turn from the A/B report")
    # Stopping early in the parent study does not justify a fixed-sample interval.
    rule = primary_plan(
        "agreement", "equivalence", primary["method"], metric, turn, margin, None, panel["hits_at"]
    )
    if rule["method"] == "fixed":
        if panel.get("planned_pairs") and panel["planned_pairs"] != panel["pairs"]:
            raise ConfigError("finish the planned fixed A/B sample before building Agreement")
        rule["interval_method"] = PAIRED_SCORE
    level = original["confidence"] if confidence is None else confidence
    error_probability(level)
    removed = {
        "hypothesis",
        "variant",
        "fact_sheet_sha256",
        "governance_sha256",
        "weighting",
        "protocol_hash",
    }
    design = {k: v for k, v in original.items() if k not in removed}
    design.update(
        comparison_kind="agreement",
        agreement_protocol=agreement_summary.PROTOCOL,
        source_protocol_hash=original["protocol_hash"],
        primary=rule,
        confidence=level,
        pages={url: {"a": item["a"]} for url, item in original.get("pages", {}).items()},
    )
    if "pages" in design.get("documents", {}):
        pages = {
            url: {"original": item["original"]}
            for url, item in design["documents"]["pages"].items()
        }
        design["documents"] = {**design["documents"], "pages": pages}
    return design


def _read_receipts(data: Record, ledger: Ledger, *, derived: bool = False) -> dict[int, Record]:
    stage, study = data["stage"], data["study"]
    cols = t.dialogue_starts.c
    with ledger.engine.connect() as conn:
        plan = read_check_plan(conn, study, stage)
        if not plan or public_design(plan) != data["graybox"]["design"]:
            raise ConfigError("the A/B ledger does not match the saved protocol")
        records = {
            (key, n): row
            for key, n, row in conn.execute(
                select(cols.stage, cols.start, cols.observation).where(
                    cols.experiment == study, cols.stage.in_((stage, stage + "-native"))
                )
            )
        }
    # The same study name and questions can occur in two independent reruns.
    # Require the actual A reply identity before taking any native data from disk.
    for pair in data["dialogues"]:
        saved = records.get((stage, pair["pair"]), {})
        if derived and len(saved.get("turns", {})) != len(pair["turns"]):
            raise ConfigError("the saved Agreement is missing original A/B turns")
        for turn in pair["turns"]:
            reply = saved.get("turns", {}).get(str(turn["turn"]), {}).get("a", {})
            target = turn["boxes"]["graybox"] if derived else turn.get("a", {})
            if not reply or any(reply.get(k) != target.get(k) for k in ("run_key", "answer_blob")):
                raise ConfigError("original A/B answer does not match the ledger")
    return {n: row for (key, n), row in records.items() if key == stage + "-native"}


def validate_verification_source(study: Study, report: Record) -> None:
    """A retrospective report has no collection plan of its own. Check its A/B parent."""
    panel = report["graybox"]
    source, design = panel["derived_from"], panel["design"]
    paths = storage_paths(study.calibration)
    engine = open_engine(paths.db, read_only=True)
    try:
        stage = original_stage(panel)
        with engine.connect() as conn:
            parent = public_design(read_check_plan(conn, study.cal.experiment.name, stage) or {})
        if (
            parent.get("comparison_kind") != "ab"
            or parent.get("protocol_hash") != source.get("protocol_hash")
            or panel["scenarios"] != (parent.get("scenarios") or [parent.get("scenario")])
            or source.get("study_type") != "ab"
            or source.get("arm") != "a"
            or report["stage"] != "agreement-from-ab-" + source["source_sha256"][:16]
            or not panel["pairs"]
            or len({r["pair"] for r in report["dialogues"]}) != panel["pairs"]
            or len(report["dialogues"]) != panel["pairs"]
        ):
            raise ConfigError("select the Agreement derived from this A/B study")
        primary = design["primary"]
        expected = _design(
            {**panel, "design": parent},
            primary["metric"],
            primary["turn"],
            primary["margin_pp"],
            design["confidence"],
        )
        if public_design(expected) != design:
            raise ConfigError("Agreement differs from its frozen A/B protocol")
        ledger = Ledger(engine, BlobStore.local(paths.blobs))
        fresh = _read_receipts(
            {**report, "stage": stage, "graybox": {"design": parent}}, ledger, derived=True
        )
        seen: set[str] = set()
        for pair in report["dialogues"]:
            native = fresh.get(pair["pair"], {}).get("turns", [])
            for index, turn in enumerate(pair["turns"], 1):
                if turn["turn"] != index:
                    raise ConfigError("Agreement turns must follow the original order")
                for box in ("blackbox", "graybox"):
                    answer = turn["boxes"][box]
                    key, digest = answer["run_key"], answer["answer_blob"]
                    text = report["texts"].get(digest)
                    if not text or not key or key in seen or sha256_hex(text) != digest:
                        raise ConfigError("missing, duplicated or changed Agreement reply")
                    seen.add(key)
                if native and (
                    len(native) != len(pair["turns"])
                    or any(
                        native[index - 1][k] != turn["boxes"]["blackbox"][k]
                        for k in ("run_key", "answer_blob")
                    )
                ):
                    raise ConfigError("native reply differs from the original A/B ledger")
    except (AttributeError, KeyError, TypeError, IndexError) as exc:
        raise ConfigError("incomplete Agreement or A/B provenance") from exc
    finally:
        engine.dispose()


def _original(
    turn: Record, data: Record, texts: dict[str, str], scores: Record, keys: set[str]
) -> Record:
    """Whitelist the original replay. Shared prefixes count once per dialogue."""
    reply = turn.get("a") or {}
    digest = reply.get("answer_blob")
    key = reply.get("run_key")
    text = data["texts"].get(digest)
    if not key or key in keys or not text or sha256_hex(text) != digest:
        raise ConfigError("missing, duplicated or changed original A/B answer")
    texts[digest] = text
    keys.add(key)
    scores[key] = {k: v for k, v in reply.items() if k.startswith("hits@")}
    cell: Record = {k: turn[k] for k in ("replay_mode", "replayed_actions") if k in turn}
    if turn.get("closing_grounded") is not None:
        cell["closing_grounded"] = {"a": turn["closing_grounded"].get("a")}
    pages = []
    for source in turn.get("sources", []):
        if source.get("arm", "a") != "a":
            continue
        page = {k: v for k, v in source.items() if not k.startswith("variant") and k != "changed"}
        if "documents" in source:
            page["documents"] = {k: v for k, v in source["documents"].items() if k == "original"}
        for k in ("original_fragment_blob", "text_blob"):
            if (blob := page.get(k)) and blob in data["texts"]:
                texts[blob] = data["texts"][blob]
        pages.append(page)
    return {**cell, "a": reply, "sources": pages}


def _compose(
    data: Record,
    design: Record,
    seeds: list[NativeDialogue],
    fresh: dict[int, NativeDialogue],
    scores: Record,
    source_hash: str,
) -> Record:
    source = data["graybox"]
    names = source["scenarios"]
    seeded = {r.number: r for r in seeds}
    saved: dict[int, Record] = {}
    selected = []
    texts: dict[str, str] = {}
    keys: set[str] = set()
    native_keys: set[str] = set()
    for pair in data["dialogues"]:
        number = pair["pair"]
        row = seeded.get(number) or fresh.get(number)
        if (
            not row
            or number in saved
            or pair.get("issue")
            or row.native_issue(require_sources=False)
        ):
            raise ConfigError(f"missing, duplicated or incomplete pair {number}")
        expected = row.source_number
        if number in seeded and not row.scenario:
            expected = number - int(source.get("source_collection") != "agreement")
        if (
            pair.get("source_dialogue") != expected
            or pair.get("scenario") != (row.scenario or names[0])
            or pair["final_turn"] != row.final
            or len(row.turns) != len(pair["turns"])
        ):
            raise ConfigError(f"native assignment differs for pair {number}")
        cells = {}
        for step, turn in zip(row.turns, pair["turns"], strict=True):
            if (
                step.number != turn["turn"]
                or step.question != turn["question"]
                or not step.text
                or not step.run_key
                or step.run_key in native_keys
                or tuple(turn.get("modules", ())) != step.modules
            ):
                raise ConfigError(
                    f"native question or reply differs for pair {number}, turn {step.number}"
                )
            native_keys.add(step.run_key)
            cells[str(step.number)] = _original(turn, data, texts, scores, keys)
        saved[number] = {"turns": cells}
        selected.append(row)
    if (
        keys & native_keys
        or set(fresh) != saved.keys() - seeded.keys()
        or len(fresh) != source.get("new_native_starts", 0)
        or len(selected) - len(fresh) != source.get("seed_pairs", len(selected))
    ):
        raise ConfigError("native and A/B reply identities do not match the collection")
    result = make_report(
        design,
        selected,
        saved,
        texts,
        "Complete",
        0.0,
        scores=scores,
        hits_at=source["hits_at"],
        native_reference=seeds,
    )
    result.update(study=data["study"], stage="agreement-from-ab-" + source_hash[:16])
    # Carry over the evidence for reviewed A labels only. The original decision
    # and counts in a review can include B, even when the answer itself is shared.
    for review in data.get("answer_reviews", []):
        items = [item for item in review["items"] if item["run_key"] in keys]
        if items:
            result.setdefault("answer_reviews", []).append(
                {
                    "reviewer": review["reviewer"],
                    "reviewed_at": review["reviewed_at"],
                    "source_sha256": review["source_sha256"],
                    "items": items,
                    "reviewed": len(items),
                    "inherited_from": "ab",
                }
            )
    result["web"].update({key: data["web"][key] for key in keys if key in data["web"]})
    for new, old in zip(result["dialogues"], data["dialogues"], strict=True):
        new.update(scenario=old["scenario"], source_dialogue=old.get("source_dialogue"))
    panel = result["graybox"]
    panel.update(
        {
            k: source[k]
            for k in (
                "scenarios",
                "source_collection",
                "buyer_mode",
                "company_label",
                "scenario_label",
                "scenario_labels",
                "module_labels",
                "completed_pairs",
            )
            if k in source
        }
    )
    panel.update(
        planned_pairs=len(selected),
        seed_pairs=len(selected) - len(fresh),
        new_native_starts=len(fresh),
        allocation=ScenarioPool(tuple(names), None).allocation(
            [r["scenario"] for r in result["dialogues"]]
        ),
        derived_from={
            "study_type": "ab",
            "arm": "a",
            "source_sha256": source_hash,
            "protocol_hash": design["source_protocol_hash"],
            "reviewed": bool(data.get("answer_reviews")),
        },
        interval_method="Paired Newcombe score intervals (method 10)"
        if panel.get("fixed_score")
        else "Paired gain/loss Bernoulli mixture confidence sequences",
        interval_scope=(
            "Retrospective comparison of native replies and the original A/B arm. "
            "Intervals apply to one metric and turn."
        )
        + (" Simultaneous across scenarios with Bonferroni allocation." if len(names) > 1 else ""),
        stop_reason="Retrospective · original A/B pages",
        primary_result={**design["primary"], "decision": ""},
    )
    refresh_primary(panel)
    return result


def build_agreement(
    report: Path,
    native_report: Path,
    out: Path,
    *,
    ab_study: Path | None,
    buyer_check: Path | None,
    metric: str | None,
    turn: str | None,
    margin_pp: float,
    confidence: float | None,
) -> Record:
    if out.exists() or out.is_symlink():
        raise ConfigError("--out must be a new directory, separate from the source reports")
    # A running collector can republish a report. Hash the bytes we actually read.
    try:
        raw = report_source(report).read_bytes()
        source_hash = sha256_hex(raw)
        parent = portable_funnel(json.loads(raw))
        del raw
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ConfigError("select the completed A/B folder or report.json") from exc
    data = parent.data
    source = data.get("graybox", {})
    original = source.get("design", {})
    if not isinstance(parent, QuestionGraph) or original.get("comparison_kind") != "ab":
        raise ConfigError("report agreement requires a completed graybox A/B report")
    if (
        not source.get("pairs")
        or source.get("completed_pairs") != source["pairs"]
        or len(data.get("dialogues", [])) != source["pairs"]
    ):
        raise ConfigError("finish or recover all A/B pairs before building Agreement")
    if (
        not source.get("scenarios")
        or not original.get("protocol_hash")
        or not original.get("primary")
        or not original.get("native_sha256")
        or source["scenarios"] != (original.get("scenarios") or [original.get("scenario")])
    ):
        raise ConfigError("this A/B archive lacks the required protocol or assignments")
    if not ab_study and (source.get("new_native_starts") or buyer_check):
        raise ConfigError(
            "supply --ab-study to load additional native dialogues or cached verification"
        )
    design = _design(source, metric, turn, margin_pp, confidence)
    company = design["company"]
    native = read_funnel(native_report)
    names, seeds, request, scores = native_pool(
        native_report, source["scenarios"], company, source.get("company_label") or company, native
    )
    fingerprint = sha256_hex(
        canonical_json(
            [
                row.frozen_input(include_actions=design.get("action_replay") is not None)
                for row in seeds
            ]
        )
    )
    if (
        fingerprint != design["native_sha256"]
        or names != source["scenarios"]
        or request.pop("provider") != design.get("provider", "openai")
        or request != design["native_request_reported"]
        or any(
            request.get(k) is not None and request[k] != design[k] for k in ("model", "reasoning")
        )
    ):
        raise ConfigError(
            "select the original native report with the saved buyer messages and model"
        )
    fresh = {}
    with ExitStack() as stack:
        if ab_study:
            check = load_check(ab_study)
            if check.config.check.name != data["study"] or check.config.target.vendor != company:
                raise ConfigError("--ab-study must identify the original A/B study")
            buyer = check.study
            if buyer_check:
                cfg, buyer = load_briefs(
                    buyer_check,
                    paired_scenarios=names
                    if source.get("source_collection") != "enumerate"
                    else None,
                    native_report=native.data,
                )
                if cfg.name != design["buyer_study"] or cfg.company != company:
                    raise ConfigError("--buyer-check must identify the original buyer study")
            paths = storage_paths(check.study.calibration)
            if not paths.db.is_file():
                raise ConfigError("the original A/B ledger is missing")
            engine = open_engine(paths.db, read_only=True)
            stack.callback(engine.dispose)
            blobs = BlobStore.local(paths.blobs)
            ledger = Ledger(engine, blobs)
            for number, receipt in _read_receipts(data, ledger).items():
                row = graybox_native.native_input(number, receipt, ledger, buyer, company, scores)
                if len(names) > 1:
                    identifier = (
                        receipt.get("agreement_scenario")
                        or receipt.get("scenario")
                        or names[(number - seeds[-1].number - 1) % len(names)]
                    )
                    row = replace(row, scenario=identifier)
                fresh[number] = row
        result = _compose(data, design, seeds, fresh, scores, source_hash)
        if ab_study:
            buyer_blobs = (
                BlobStore.local(storage_paths(buyer.calibration).blobs) if buyer_check else None
            )
            attach_extractor(result, blobs, {}, buyer_blobs=buyer_blobs)
            if buyer_check:
                view = verification_view(result, cfg)
                book = rules_for(cfg, set(view["design"]["module_groups"]))
                if book:
                    study = replace(
                        check.study,
                        mention_target=buyer.mention_target,
                        alias_version=buyer.alias_version,
                    )
                    attach_saved(
                        view, study, engine, blobs, book, buyer_config=buyer.cal, buyer_study=buyer
                    )
                    attach_grades(result, view["verification"])
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            folder = Path(tmp) / "agreement"
            write_graph_report(folder, result)
            if out.exists() or out.is_symlink():
                raise ConfigError("the output directory already exists")
            folder.rename(out)
    except OSError as exc:
        raise ConfigError(f"cannot publish Agreement to {out}") from exc
    panel = result["graybox"]
    return {
        "study_type": "agreement",
        "report": str(out),
        "pairs": panel["pairs"],
        "primary_result": panel["primary_result"],
        "derived_from": panel["derived_from"],
        "model_calls": 0,
        "spent_usd": 0.0,
    }
