"""Paired inclusion differences on the prespecified fixed customer panel."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from brao.calibration.company_check import CompanyCheck
from brao.calibration.levels import error_probability
from brao.calibration.report_labels import NATIVE_SEARCH, SIMULATED_SEARCH
from brao.calibration.visibility import Observation, counts, read_cases
from brao.config.base import DEFAULT_CONFIDENCE
from brao.runners.jobs import Job
from brao.runners.whitebox.forks import control_exposures, page_coverage, target_reads, variant
from brao.storage import storage_paths
from brao.storage.db import open_engine


def effect(
    differences: Sequence[int], *, complete: bool, alpha: float = (100 - DEFAULT_CONFIDENCE) / 100
) -> dict[str, Any]:
    """Hoeffding (1963), Theorem 2, paired differences in [-1,1], fixed independent prefixes.

    https://doi.org/10.1080/01621459.1963.10500830
    """
    n = len(differences)
    delta = sum(differences) / n if n else None
    interval = None
    if delta is not None and complete:
        radius = math.sqrt(2 * math.log(2 / alpha) / n)
        interval = [100 * max(-1, delta - radius), 100 * min(1, delta + radius)]
    return {
        "valid_pairs": n,
        "change_pp": 100 * delta if delta is not None else None,
        "interval_pp": interval,
    }


def paired(
    rows: list[tuple[Observation, Observation, bool | None]],
    *,
    family_alpha: float | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    valid = [
        (int(v.rank is not None) - int(c.rank is not None), exposed)
        for c, v, exposed in rows
        if c.outcome == v.outcome == "valid" and exposed is not None
    ]
    complete = len(valid) == len(rows)
    return {
        "planned_prefixes": len(rows),
        "excluded_or_pending_pairs": len(rows) - len(valid),
        "known_exposed": sum(flag is True for _, _, flag in rows),
        "known_unexposed": sum(flag is False for _, _, flag in rows),
        "unknown_exposure": sum(flag is None for _, _, flag in rows),
        "all_requests": effect(
            [d for d, _ in valid], complete=complete, alpha=error_probability(confidence)
        ),
        **(
            {
                "family_interval_pp": effect(
                    [d for d, _ in valid], complete=complete, alpha=family_alpha
                )["interval_pp"]
            }
            if family_alpha is not None
            else {}
        ),
        "among_exposed": effect(
            [d for d, flag in valid if flag], complete=complete, alpha=error_probability(confidence)
        ),
    }


def company_report(
    check: CompanyCheck,
    names: list[str],
    *,
    experiment: bool,
    arm: str = "variant",
    confidence: float = DEFAULT_CONFIDENCE,
    family_alpha: float | None = None,
) -> dict[str, Any]:
    study = check.study
    paths = storage_paths(study.calibration)
    engine = open_engine(paths.db, read_only=True)
    matcher = study.product_matcher()
    target = check.config.target.vendor
    cases = check.test if experiment else check.cases
    bb_jobs = check.jobs("bb", names)
    controls = check.jobs("wb", names) if experiment else []
    variants = [variant(c, arm) for c in controls]

    def read(jobs: list[Job]) -> dict[tuple[str, str, str], list[Observation]]:
        return read_cases(conn, jobs, matcher, study.cat.answer.k, target)

    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("BEGIN")
            bb, wb, branches = read(bb_jobs), read(controls), read(variants)
            forks = control_exposures(conn, [j.spec.run_key for j in controls], valid_only=False)
            reads = (
                target_reads(conn, [j.spec.run_key for j in (*controls, *variants)])
                if check.hypothesis and experiment
                else {}
            )
    finally:
        engine.dispose()
    providers = []
    for name in names:
        details = []
        pooled: list[tuple[Observation, Observation, bool | None]] = []
        for case in cases:
            base = bb[name, case.id, "bb"]
            detail = {
                "case": case.id,
                "wordings": case.texts,
                "requested_counts": case.requested_counts,
                "request_policy": case.request_policy,
                "blackbox": counts(base, True, paths.blobs, confidence=confidence),
            }
            if experiment:
                original = wb[name, case.id, "wb"]
                treatment = branches[name, case.id, "wb"]
                pairs = []
                for control, edited in zip(original, treatment, strict=True):
                    exposed = (
                        forks[control.run_key] is not None if control.run_key in forks else None
                    )
                    pairs.append((control, control if exposed is False else edited, exposed))
                pooled.extend(pairs)
                detail.update(
                    whitebox_original=counts(original, True, paths.blobs, confidence=confidence),
                    whitebox_variant=counts(
                        [v for _, v, _ in pairs], True, paths.blobs, confidence=confidence
                    ),
                    paired=paired(pairs, confidence=confidence),
                )
            details.append(detail)
        providers.append(
            {"provider": name, "cases": details}
            | (
                {"paired": paired(pooled, family_alpha=family_alpha, confidence=confidence)}
                if experiment
                else {}
            )
        )
        if experiment and check.hypothesis:
            from brao.web.http import public_url

            urls = [str(public_url(p.url)) for p in check.hypothesis.pages]
            providers[-1]["page_coverage"] = {
                label: page_coverage(
                    urls, ((reads.get(row.run_key, set()), bool(row.answer_blob)) for row in rows)
                )
                for label, rows in (
                    ("original", (c for c, _, _ in pooled)),
                    (arm, (v for _, v, _ in pooled)),
                )
            }
    return {
        "check": check.config.check.name,
        "vendor": target,
        "k": study.cat.answer.k,
        "providers": providers,
        "stage": "page-test" if experiment else "baseline",
        "confidence": confidence,
        "interval_scope": f"Pointwise {confidence:g}% bounds for the fixed cases, "
        "wordings and independent prefixes. All-request change weights prefixes equally. "
        "Exposure-conditional change weights the observed exposed prefixes equally. "
        "Incomplete pairs give descriptive estimates only. Page effects apply to this white-box.",
    }


def report_lines(report: dict[str, Any]) -> list[str]:
    confidence = report["confidence"]
    lines = []
    for group in report["providers"]:
        for arm, coverage in group.get("page_coverage", {}).items():
            lines.append(
                f"{arm} · {coverage['any']}/{coverage['assigned']} read any target URL, "
                f"{coverage['all']} read all, {coverage['none']} read none, "
                f"{coverage['unknown']} unknown."
            )
            for url, hits in coverage["by_url"].items():
                lines.append(
                    f"{url} · {hits['read']}/{coverage['assigned']} read, {hits['unknown']} unknown"
                )
        for row in group["cases"]:
            bb = row["blackbox"]
            interval = bb["interval"]
            line = (
                f"{group['provider']} / {row['case']} | {NATIVE_SEARCH} top-{report['k']} "
                f"{bb['hits']}/{bb['valid']} valid"
            )
            if interval:
                line += f" ({confidence:g}% interval {interval[0]:.1%} to {interval[1]:.1%})"
            line += f" | anywhere {bb['anywhere_hits']}/{bb['valid']} valid"
            if counts_by_length := bb["by_requested_count"]:
                line += " | requested length (top-k / valid): " + ", ".join(
                    f"{label} ({part['top_k']}/{part['valid']})"
                    for label, part in counts_by_length.items()
                )
            if "whitebox_original" in row:
                wb = row["whitebox_original"]
                line += f" | {SIMULATED_SEARCH} original {wb['hits']}/{wb['valid']} valid"
            lines.append(line)
        if "paired" in group:
            for kind in ("all_requests", "among_exposed"):
                result = group["paired"][kind]
                delta = result["change_pp"]
                text = f"{delta:+.1f} pp" if delta is not None else "unavailable"
                ci = result["interval_pp"]
                label = "All requests" if kind == "all_requests" else "Among page readers"
                lines.append(
                    f"  {label}: {text}; {result['valid_pairs']} pairs; "
                    + (
                        f"{confidence:g}% interval [{ci[0]:.1f}, {ci[1]:.1f}] pp"
                        if ci
                        else "interval unavailable"
                    )
                )
            if "family_interval_pp" in group["paired"]:
                bounds = group["paired"]["family_interval_pp"]
                lines.append(
                    "  Family-adjusted all-request interval: "
                    + (f"[{bounds[0]:.1f}, {bounds[1]:.1f}] pp" if bounds else "unavailable")
                )
    return lines


def write_company_report(
    report: dict[str, Any], out: Path, formats: Sequence[str], echo: Callable[[str], None]
) -> None:
    from html import escape

    from brao.storage.blobs import LocalBackend
    from brao.storage.ledger import clean
    from brao.storage.report import save_report

    report = clean(report)
    save_report(out, report)
    reports = report.get("variants", [report])
    for item in reports:
        if "arm" in item:
            echo(item["arm"])
        for line in report_lines(item):
            echo(line)
    if "html" not in formats and "md" not in formats:
        echo(f"Saved results and answer links: {out}")
        return

    # Standalone, private report. Link to original saved answers outside the report directory.
    body: list[str] = []
    markdown: list[str] = []

    def block(text: str, level: int = 0) -> None:
        tag = f"h{level}" if level else "p"
        body.append(f"<{tag}>{escape(text)}</{tag}>")
        safe = re.sub(r"([\\*_`{}\[\]()#+!|<>~-])", r"\\\1", text)
        markdown.append(("#" * level + " " if level else "") + safe)

    block(f"{report['vendor']} · {report['stage']}", 1)
    if "variants" in report:
        block(
            f"{len(reports)} tested of {report['requested']} requested hypotheses. "
            f"Primary family bounds cover all-request top-{report['k']} changes across "
            f"hypotheses and providers at {report['family_confidence']:.1%}."
        )
        for row in report["rejected"]:
            block(f"{row['id']} excluded: {row['reason']}")
    for item in reports:
        if "arm" in item:
            block(item["arm"], 2)
            block(item["hypothesis"])
        if variant_design := item.get("variant"):
            block(f"Prepend the confirmed fact to {variant_design['url']}")
            block(variant_design["statement"])
        for group in item["providers"]:
            block(group["provider"], 2)
            if "paired" in group:
                pp = group["paired"]
                block(
                    f"{pp['known_exposed']} exposed, {pp['known_unexposed']} unexposed, "
                    f"{pp['unknown_exposure']} unknown. "
                    f"{pp['excluded_or_pending_pairs']} incomplete pairs."
                )
                if group["below_min_exposed"] or group["low_observed_exposure"]:
                    block("Limited exposure for the page effect.")
            for line in report_lines(item | {"providers": [group]}):
                block(line.strip())
            for row in group["cases"]:
                block(row["case"], 3)
                block(row["wordings"][0])
                for key, label in (
                    ("blackbox", NATIVE_SEARCH),
                    ("whitebox_original", f"{SIMULATED_SEARCH} · original"),
                    ("whitebox_variant", f"{SIMULATED_SEARCH} · variant"),
                ):
                    if key not in row:
                        continue
                    html_links, md_links = [], []
                    for answer in row[key]["answers"]:
                        if url := answer["answer_uri"]:
                            title = f"Answer {answer['repeat'] + 1} ({answer['outcome']})"
                            html_links.append(
                                f'<a href="{escape(url, quote=True)}">{escape(title)}</a>'
                            )
                            md_links.append(f"[{title}](<{url}>)")
                    body.append(
                        f"<p>{label} · " + (", ".join(html_links) or "No saved answers") + "</p>"
                    )
                    markdown.append(f"{label} · " + (", ".join(md_links) or "No saved answers"))
    block(report["interval_scope"])
    store = LocalBackend(out.parent)
    if "html" in formats:
        content = "\n".join(body)
        store.write_bytes_atomic(
            "funnel.html" if out.name == "report.json" else out.with_suffix(".html").name,
            (
                '<!doctype html><html lang="en"><meta charset="utf-8"><title>Company check</title>'
                f"<body>{content}</body></html>\n"
            ).encode(),
        )
    if "md" in formats:
        store.write_bytes_atomic(
            out.with_suffix(".md").name, ("\n\n".join(markdown) + "\n").encode()
        )
    echo(f"Saved results and answer links: {out}")
