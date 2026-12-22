"""Fixed-panel inclusion RMSE and inter-CCC at prespecified cumulative looks.

Inter-CCC on latent inclusion probabilities follows Barnhart, Song & Haber
(2005), doi:10.1002/sim.2006. A common approximate Gaussian mean region is
projected onto both metrics. Bonferroni spends the chosen error over the looks
within each provider. Cases, target vendors and weights are fixed before collection.
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import groupby
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import Engine, and_, select

from brao.calibration.data import matched_shortlist
from brao.calibration.funnel import CompanyFunnel
from brao.calibration.levels import error_probability
from brao.config.base import DEFAULT_CONFIDENCE
from brao.runners.jobs import select_intents
from brao.runners.study import Study
from brao.storage import schema as t
from brao.storage import storage_paths


def intervals(
    rows: NDArray[np.float64],
    looks: int,
    seed: int,
    *,
    min_cell_repeats: int | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """rows[n,2,cells] holds each complete round's formulation means."""
    n, _, cells = rows.shape
    a, b = rows.mean(axis=0)
    root_q = float(np.sqrt(np.mean((a - b) ** 2)))
    root_d = math.sqrt(float(a.var() + b.var() + (a.mean() - b.mean()) ** 2))
    # Numerically equal cell probabilities have zero population contrast.
    if np.ptp(a) == 0 and np.ptp(b) == 0 and a[0] == b[0]:
        root_d = 0.0
    # Repeated-look Hoeffding bound on each arm/cell mean. It covers small
    # samples and zero sample covariance, where Gaussian plug-in can collapse.
    alpha = error_probability(confidence) / looks
    # Unequal, preassigned order samples use the smallest independent cell count.
    shift = min(1.0, 2 * math.sqrt(math.log(4 * cells / alpha) / (2 * (min_cell_repeats or n))))
    method = "bounded cell means"
    draws = 11900
    rank = draws - math.floor(draws * error_probability(confidence) / looks)
    if min_cell_repeats is None and n >= 48 and rank < draws:
        # A degenerate plug-in covariance contains no evidence of future
        # certainty. The full possible range also preserves the look allocation.
        shift, method = 1.0, "uninformative covariance"
    if method == "uninformative covariance" and np.any(rows != rows[0]):
        left, right = (rows - rows.mean(axis=0)).transpose(1, 0, 2)
        ml, mr = left.mean(axis=1, keepdims=True), right.mean(axis=1, keepdims=True)
        # Squared feature norm = (Q+D)/2. SVD retains the covariance across
        # arms, vendors and cases within complete independent rounds.
        features = np.concatenate(
            [left - right, left - ml, right - mr, (ml - mr) * math.sqrt(cells)], axis=1
        )
        s = np.linalg.svd(features, compute_uv=False)
        spectrum = s**2 / (2 * cells * (n - 1))
        if spectrum[0] > 1e-15:
            rng = np.random.default_rng(seed)
            squares = np.empty(draws)
            for i in range(0, draws, 128):
                batch = squares[i : i + 128]
                batch[:] = rng.standard_normal((len(batch), len(spectrum))) ** 2 @ spectrum
            radius_sq = np.partition(squares, rank - 1)[rank - 1] / n + 1e-12
            shift = math.sqrt(2 * radius_sq)
            method = "approximate Gaussian projection"
    rlo, rhi = max(0.0, root_q - shift), min(1.0, root_q + shift)
    dlo, dhi = max(0.0, root_d - shift), min(1.0, root_d + shift)
    c = (
        [max(-1.0, 1 - (rhi / dlo) ** 2), min(1.0, 1 - (rlo / dhi) ** 2)]
        if dlo > 0
        else [-1.0, 1.0]
    )
    return {
        "rounds": n,
        "rmse_pp": 100 * root_q,
        "rmse_interval_pp": [100 * rlo, 100 * rhi],
        "rmse_width_pp": 100 * (rhi - rlo),
        "inter_ccc": 1 - (root_q / root_d) ** 2 if dlo > 0 else None,
        "inter_ccc_interval": c,
        "possibly_undefined": dlo == 0,
        "interval_method": method,
    }


def company_intervals(
    rows: NDArray[np.float64],
    looks: int,
    seed: int,
    *,
    min_cell_repeats: int | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    result = intervals(rows, looks, seed, min_cell_repeats=min_cell_repeats, confidence=confidence)
    a, b = rows.mean(axis=0)
    if rows.shape[2] < 2 or (not np.ptp(a) and not np.ptp(b)):
        result.update(
            inter_ccc=None,
            inter_ccc_interval=None,
            possibly_undefined=True,
            inter_ccc_reason="Needs between-scenario variation across two or more scenarios.",
        )
    else:
        den = a.var() + b.var() + (a.mean() - b.mean()) ** 2
        result["inter_ccc"] = float(2 * np.mean((a - a.mean()) * (b - b.mean())) / den)
    return result


def checkpoint(
    engine: Engine, study: Study, design: dict[str, Any], name: str, n: int, looks: int, seed: int
) -> dict[str, Any]:
    runs, ranks = t.runs, t.shortlists
    y = design["formulations"]
    hashes = design["hashes"][name]
    cols: list[Any] = [
        runs.c.run_key,
        runs.c.intent_id,
        runs.c.repeat_idx,
        runs.c.paraphrase_id,
        runs.c.harness,
        runs.c.status,
        runs.c.extraction,
        runs.c.attempt,
        runs.c.answer_blob,
        ranks.c.raw_name,
    ]
    if study.mention_target:
        attrs_query = (
            select(t.events.c.attributes)
            .where(
                t.events.c.run_key == runs.c.run_key,
                t.events.c.attempt == runs.c.attempt,
                t.events.c.name == runs.c.harness + ".extraction",
            )
            .order_by(t.events.c.end.desc())
            .limit(1)
            .scalar_subquery()
        )
        cols.append(attrs_query.label("extraction_attrs"))
    query = (
        select(*cols)
        .select_from(runs.outerjoin(ranks, ranks.c.run_key == runs.c.run_key))
        .where(
            runs.c.experiment == design["experiment"],
            runs.c.phase == design.get("phase", "agreement"),
            runs.c.provider == name,
            runs.c.arm.is_(None),
            runs.c.fork_id.is_(None),
            runs.c.repeat_idx >= 0,
            runs.c.repeat_idx < n * y,
            (
                and_(runs.c.harness == "bb", runs.c.harness_hash == hashes["bb"])
                | and_(runs.c.harness == "wb", runs.c.harness_hash == hashes["wb"])
            ),
        )
        .order_by(runs.c.run_key, ranks.c.rank)
    )

    selected = select_intents(study.intents, ids=design.get("case_ids"))
    cases = {i.id: k for k, i in enumerate(selected)}
    vendors = {v.id: k for k, v in enumerate(study.pack.vendors.vendors)}
    matcher = study.product_matcher()
    vendor = design.get("company_vendor")
    funnel = (
        CompanyFunnel(
            study.buyer_turns,
            list(cases),
            design["k"],
            vendor,
            matcher,
            storage_paths(study.calibration).blobs,
            n * y,
            mention_target=study.mention_target,
        )
        if study.buyer_turns and vendor
        else None
    )
    # A terminal refusal or exhausted buyer turn cannot have further replies in this dialogue.
    blocked: set[tuple[str, str, str, int]] = set()
    counts: Counter[str] = Counter()
    terminal: Counter[str] = Counter()
    valid: list[tuple[int, int, int, tuple[str, ...]]] = []
    with engine.connect() as conn:
        for _, records in groupby(conn.execute(query), key=lambda r: r.run_key):
            group = list(records)
            first = group[0]
            idx = first.repeat_idx
            if first.paraphrase_id != idx % y:
                continue
            raw = [r.raw_name for r in group if r.raw_name is not None]
            ids = (
                matched_shortlist(raw, matcher, len(raw))
                if first.extraction == "extractor"
                else None
            )
            if funnel is not None:
                if (first.intent_id, first.harness) not in funnel.rows:
                    continue
                attrs = first.extraction_attrs if study.mention_target else None
                answered = funnel.observe(
                    first,
                    ids,
                    mention_evidence=attrs.get("company_mention") if attrs else None,
                    product_grade=attrs.get("product_grade") if attrs else None,
                )
                if not answered:
                    ids = None
                turn = study.buyer_turns[first.intent_id]
                if not turn.final and (
                    first.extraction == "refused"
                    or (first.status == "failed" and first.attempt >= 3)
                ):
                    blocked.add((turn.brief, turn.scenario, first.harness, idx))
            if first.intent_id not in cases:
                continue
            if first.status == "done" or (first.status == "failed" and first.attempt >= 3):
                terminal[first.harness] += 1
            if first.status != "done":
                counts[
                    "exhausted" if first.attempt >= 3 and first.status == "failed" else "pending"
                ] += 1
                continue
            if funnel and vendor and first.extraction == "partial" and attrs and answered:
                # The company endpoint checks membership only. Never pass an
                # incomplete ranked list to the full-list agreement estimator.
                grade = attrs.get("product_grade") or {}
                if grade.get("recommended") is not None:
                    membership = (vendor,) if grade["recommended"] else ()
                    valid.append(
                        (idx // y, int(first.harness == "wb"), cases[first.intent_id], membership)
                    )
                    continue
            if first.extraction != "extractor":
                counts["refused" if first.extraction == "refused" else "failed_extraction"] += 1
                continue
            if ids is None:
                counts["missing_answer"] += 1
                continue
            shortlist = ids if funnel is not None else ids[: design["k"]]
            valid.append((idx // y, int(first.harness == "wb"), cases[first.intent_id], shortlist))
    if blocked:
        counts["blocked_by_earlier_turn"] = len(blocked)
        terminal.update(h for _, _, h, _ in blocked)
    expected = n * 2 * len(cases) * y
    counts["pending"] += expected - len(valid) - sum(counts.values())
    result: dict[str, Any] = {
        "rounds": n,
        "expected": expected,
        "valid": len(valid),
        "excluded": dict(counts),
        "pending_by_arm": {h: expected // 2 - terminal[h] for h in ("bb", "wb")},
    }
    if funnel is not None:
        result["funnel"] = list(funnel.rows.values())
        result["final_outcomes"] = funnel.dialogue_outcomes()
        result["transitions"] = funnel.transitions()
    if len(valid) != expected:
        return result
    if vendor:
        rows = np.zeros((n, 2, len(cases)))
        for z, h, i, shortlist in valid:
            rows[z, h, i] += vendor in shortlist
        hits = rows.sum(axis=0)
        per_arm = n * y
        result["company_cases"] = [
            {
                "case": case,
                "valid_per_arm": per_arm,
                "blackbox_hits": int(hits[0, i]),
                "whitebox_hits": int(hits[1, i]),
                "wb_minus_bb_pp": float(100 * (hits[1, i] - hits[0, i]) / per_arm),
            }
            for case, i in cases.items()
        ]
        primary = [
            i for case, i in cases.items() if case not in design.get("competitor_branches", {})
        ]
        result.update(
            company_intervals(rows[:, :, primary] / y, looks, seed, confidence=design["confidence"])
        )
        if funnel:
            funnel.add_intervals(design["confidence"])
        return result
    rows = np.zeros((n, 2, len(cases), len(vendors)))
    unknown = slots = 0
    for z, h, i, shortlist in valid:
        slots += len(shortlist)
        for v in shortlist:
            if v in vendors:
                rows[z, h, i, vendors[v]] += 1
            else:
                unknown += 1
    result["unknown_slots"] = unknown
    result["slots"] = slots
    result.update(
        intervals(rows.reshape(n, 2, -1) / y, looks, seed, confidence=design["confidence"])
    )
    return result
