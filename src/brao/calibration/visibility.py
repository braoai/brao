"""Single-study shortlist inclusion for a named registry vendor (METRICS §0, §1, §13)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, select

from brao.calibration.agreement_plan import frozen
from brao.calibration.data import matched_shortlist
from brao.calibration.levels import error_probability
from brao.calibration.report_labels import NATIVE_SEARCH, SIMULATED_SEARCH
from brao.calibration.stages import saved_blackbox_plan
from brao.config.base import DEFAULT_CONFIDENCE
from brao.config.hashing import Harness
from brao.errors import ConfigError
from brao.runners.jobs import Job, plan_jobs, select_intents
from brao.runners.study import Study, load_study
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.vendors.match import VendorMatcher, registry_hash


@dataclass(frozen=True)
class Observation:
    run_key: str
    repeat: int
    wording: int
    outcome: str
    rank: int | None
    answer_blob: str | None
    returned_count: int | None = None
    full_rank: int | None = None
    requested_count: int | None = None
    mixed_length: bool = False


def inclusion_interval(
    hits: int, n: int, confidence: float = DEFAULT_CONFIDENCE
) -> tuple[float, float]:
    """Invert Hoeffding (1963), Theorem 1, at fixed n for independent bounded answers.

    The mean can vary across the planned wordings. Each tail gets half the error probability;
    this is per case, conditional on the prespecified design, without a sequential claim.
    https://doi.org/10.1080/01621459.1963.10500830
    """
    p = hits / n
    limit = math.log(2 / error_probability(confidence)) / n

    def endpoint(outside: float) -> float:
        inside = p
        for _ in range(52):
            q = (inside + outside) / 2
            if q in (inside, outside):
                break
            divergence = (p * math.log(p / q) if p else 0.0) + (
                (1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0.0
            )
            if divergence > limit:
                outside = q
            else:
                inside = q
        return outside

    return endpoint(0.0), endpoint(1.0)


def agreement_jobs(
    engine: Engine, study: Study, providers: Sequence[str] | None, compare: bool
) -> tuple[list[Job], list[str]]:
    plan = frozen(engine, study.cal.experiment.name)
    if plan is None:
        raise ConfigError("no saved agreement plan for this experiment")
    design = plan["design"]
    names = list(dict.fromkeys(providers)) if providers else design["providers"]
    if set(names) - set(design["providers"]):
        raise ConfigError("requested provider is outside the frozen agreement plan")
    if (study.intents_hash, registry_hash(study.pack.vendors), study.cat.answer.k) != (
        design["intents_sha256"],
        design["registry_sha256"],
        design["k"],
    ):
        raise ConfigError("frozen agreement panel or vendor registry does not match")
    repeats = {p: plan["round_cap_by_provider"][p] * design["formulations"] for p in names}
    jobs: list[Job] = []
    arms: tuple[Harness, ...] = ("bb", "wb") if compare else ("bb",)
    for arm in arms:
        batch = plan_jobs(
            study,
            harness=arm,
            phase="agreement",
            providers=names,
            intents=select_intents(study.intents, ids=design.get("case_ids")),
            repeats=repeats,
        )
        if any(job.spec.harness_hash != design["hashes"][job.spec.provider][arm] for job in batch):
            raise ConfigError(f"current {arm} configuration differs from frozen agreement plan")
        jobs.extend(batch)
    return jobs, [p for p in names if repeats[p] == 0]


def read_cases(
    conn: Connection, jobs: list[Job], matcher: VendorMatcher, k: int, vendor: str
) -> dict[tuple[str, str, str], list[Observation]]:
    cases: dict[tuple[str, str, str], list[Observation]] = defaultdict(list)
    runs, ranks = t.runs, t.shortlists
    for start in range(0, len(jobs), 500):
        batch = jobs[start : start + 500]
        query = (
            select(
                runs.c.run_key,
                runs.c.status,
                runs.c.extraction,
                runs.c.answer_blob,
                ranks.c.raw_name,
            )
            .outerjoin(ranks, ranks.c.run_key == runs.c.run_key)
            .where(runs.c.run_key.in_([job.spec.run_key for job in batch]))
            .order_by(runs.c.run_key, ranks.c.rank)
        )
        saved = {}
        for key, group in groupby(conn.execute(query), key=lambda row: row.run_key):
            rows = list(group)
            row = rows[0]
            status = row.status
            rank = full_rank = returned_count = None
            if status == "done":
                if row.extraction == "extractor":
                    status = "valid"
                    names = [r.raw_name for r in rows if r.raw_name is not None]
                    shortlist = matched_shortlist(names, matcher, len(names))
                    returned_count = len(shortlist)
                    full_rank = shortlist.index(vendor) + 1 if vendor in shortlist else None
                    rank = full_rank if full_rank is not None and full_rank <= k else None
                else:
                    status = "refused" if row.extraction == "refused" else "failed_extraction"
            saved[key] = (status, rank, row.answer_blob, returned_count, full_rank)
        for job in batch:
            spec = job.spec
            status, rank, blob, length, full_rank = saved.get(
                spec.run_key, ("not_started", None, None, None, None)
            )
            cases[spec.provider, spec.intent_id, spec.harness].append(
                Observation(
                    spec.run_key,
                    spec.repeat_idx,
                    spec.paraphrase_id,
                    status,
                    rank,
                    blob,
                    length,
                    full_rank,
                    job.requested_count,
                    job.mixed_length,
                )
            )
    return cases


def counts(
    rows: list[Observation],
    fixed: bool,
    blobs: Path | None = None,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    outcomes = Counter(r.outcome for r in rows)
    valid = outcomes["valid"]
    hits = sum(r.rank is not None for r in rows)
    ci = (
        inclusion_interval(hits, valid, confidence)
        if fixed and valid and valid == len(rows)
        else None
    )
    anywhere = sum(r.full_rank is not None for r in rows)
    lengths: dict[str, dict[str, int]] = {}
    for r in rows:
        if r.mixed_length:
            label = str(r.requested_count) if r.requested_count is not None else "unspecified"
            group = lengths.setdefault(label, {"planned": 0, "valid": 0, "top_k": 0, "anywhere": 0})
            group["planned"] += 1
            group["valid"] += int(r.outcome == "valid")
            group["top_k"] += int(r.rank is not None)
            group["anywhere"] += int(r.full_rank is not None)
    anywhere_ci = inclusion_interval(anywhere, valid, confidence) if ci else None
    return {
        "confidence": confidence,
        "anywhere_hits": anywhere,
        "anywhere_inclusion": anywhere / valid if valid else None,
        "anywhere_interval": anywhere_ci,
        "by_requested_count": lengths,
        "planned": len(rows),
        "valid": valid,
        "hits": hits,
        "inclusion": hits / valid if valid else None,
        "interval": ci,
        "outcomes": dict(outcomes),
        "answers": [
            asdict(r)
            | {
                "answer_uri": (blobs / BlobStore.relpath(r.answer_blob)).as_uri()
                if blobs and r.answer_blob
                else None
            }
            for r in rows
        ],
    }


def visibility(
    path: Path,
    vendor: str,
    phase: str,
    providers: Sequence[str] | None,
    compare: bool = False,
    ids: Sequence[str] | None = None,
    *,
    confidence: float | None = None,
) -> dict[str, Any]:
    study = load_study(path)
    registry = study.pack.vendors
    target = next((v for v in registry.vendors if v.id == vendor), None)
    if target is None:
        raise ConfigError(f"unknown vendor ID {vendor!r} in the study registry")
    if compare and phase != "agreement":
        raise ConfigError("--compare-whitebox requires --phase agreement")
    engine = open_engine(storage_paths(study.calibration).db, read_only=True)
    try:
        without_budget: list[str] = []
        if confidence is None:
            plan = frozen(engine, study.cal.experiment.name) if phase == "agreement" else None
            confidence = plan["design"]["confidence"] if plan else DEFAULT_CONFIDENCE
        error_probability(confidence)
        if phase == "agreement":
            jobs, without_budget = agreement_jobs(engine, study, providers, compare)
        else:
            jobs = saved_blackbox_plan(study, phase, providers)
        if ids:
            if missing := set(ids) - {job.spec.intent_id for job in jobs}:
                raise ConfigError(f"case outside the saved plan: {sorted(missing)}")
            jobs = [job for job in jobs if job.spec.intent_id in ids]
        with engine.connect() as conn:
            conn.exec_driver_sql("BEGIN")  # One SQLite snapshot across all plan chunks and arms.
            cases = read_cases(conn, jobs, VendorMatcher(registry), study.cat.answer.k, vendor)
    finally:
        engine.dispose()
    intents = {intent.id: intent for intent in study.intents}
    blobs = storage_paths(study.calibration).blobs.resolve()
    output = []
    for (provider, case_id, arm), bb in cases.items():
        if arm != "bb":
            continue
        case = {
            "provider": provider,
            "case": case_id,
            "split": intents[case_id].split,
            "wordings": intents[case_id].texts,
            "requested_counts": intents[case_id].requested_counts,
            "request_policy": intents[case_id].request_policy,
            "bb": counts(bb, phase != "agreement", blobs, confidence=confidence),
        }
        if compare:
            wb = cases[provider, case_id, "wb"]
            pairs = [
                (b, w) for b, w in zip(bb, wb, strict=True) if b.outcome == w.outcome == "valid"
            ]
            bb_hits = sum(b.rank is not None for b, _ in pairs)
            wb_hits = sum(w.rank is not None for _, w in pairs)
            case["wb"] = counts(wb, False, blobs, confidence=confidence)
            case["paired"] = {
                "valid_pairs": len(pairs),
                "bb_hits": bb_hits,
                "wb_hits": wb_hits,
                "wb_minus_bb_pp": 100 * (wb_hits - bb_hits) / len(pairs) if pairs else None,
            }
        output.append(case)
    return {
        "experiment": study.cal.experiment.name,
        "phase": phase,
        "vendor": vendor,
        "vendor_name": target.name,
        "k": study.cat.answer.k,
        "registry_hash": registry_hash(registry),
        "intents_sha256": study.intents_hash,
        "providers_without_budget": without_budget,
        "cases": output,
        "confidence": confidence,
        "interval_scope": f"Pointwise {confidence:g}% bounds for the fixed wording mix, "
        "assuming independent answers within this case and a prespecified vendor and plan. "
        "Incomplete cases and adaptive agreement runs have descriptive counts only.",
    }


def format_visibility(report: dict[str, Any]) -> str:
    lines = [f"{report['vendor_name']} | Black-box top-{report['k']} inclusion | {report['phase']}"]
    for provider in report["providers_without_budget"]:
        lines.append(f"{provider}: no funded rounds in the saved plan")
    for case in report["cases"]:
        bb = case["bb"]
        ci = bb["interval"]
        interval = (
            f"{report.get('confidence', 95):g}% interval [{ci[0]:.1%}, {ci[1]:.1%}]"
            if ci
            else "interval unavailable"
        )
        observed = f"{bb['hits']}/{bb['valid']}" if bb["valid"] else "no valid answers"
        line = (
            f"{case['provider']} / {case['case']}: {observed}; {bb['planned']} planned; {interval}"
        )
        line += f"; anywhere {bb['anywhere_hits']}/{bb['valid']} valid"
        if "paired" in case:
            p = case["paired"]
            delta = p["wb_minus_bb_pp"]
            gap = f"{delta:+.1f} pp" if delta is not None else "unavailable"
            line += (
                f"; {SIMULATED_SEARCH} minus {NATIVE_SEARCH} {gap} ({p['valid_pairs']} valid pairs)"
            )
        lines.append(line)
    return "\n".join([*lines, report["interval_scope"]])
