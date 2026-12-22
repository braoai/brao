"""Answer-by-answer evidence from matched native and simulated search dialogues."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from sqlalchemy import Connection, or_, select, tuple_

from brao.calibration.buyer_web import SIGNALS, web_failure, web_signal_labels
from brao.calibration.paired_goal import ordinary_reach
from brao.calibration.rank_metrics import (
    answer_hit,
    grade_details,
    hit_metrics,
    shortlist_recommended,
)
from brao.calibration.report_labels import SEARCH_MODE_LABELS
from brao.calibration.scenario_metrics import binary_bounds, paired_binary_changes
from brao.category.scenario_policy import CLOSING
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import ConfigError
from brao.storage import schema as tables
from brao.storage.blobs import BlobStore
from brao.web.urls import page_url

Json = dict[str, Any]
ARMS = ("bb", "wb")
SETS = {"answer-links": "answer_links", "search-sources": "sources"}


def collection_diagnostics(
    conn: Connection,
    experiment: str,
    phases: dict[str, str],
    provider: str,
    blobs: BlobStore,
    published_keys: set[str],
) -> tuple[set[int], list[Json]]:
    """Include attempts that never produced a final receipt, restricted to this stage."""
    by_phase = {
        (phase + suffix, arm): stage
        for arm, phase in phases.items()
        for suffix, stage in (
            ("", "answer"),
            ("-selector", "buyer selector"),
            ("-extraction", "extraction"),
        )
    }
    runs = tables.runs
    where = (
        runs.c.experiment == experiment,
        runs.c.provider == provider,
        tuple_(runs.c.phase, runs.c.harness).in_(list(by_phase)),
    )
    started: set[int] = set()
    issues = []
    current_failures = {}
    for r in conn.execute(select(runs).where(*where)).mappings():
        if r["started_at"] is None and r["status"] == "pending":
            continue
        repeat = r["repeat_idx"]
        started.add(repeat)
        arm = r["harness"]
        stage = by_phase[r["phase"], arm]
        if r["status"] == "failed" or r["extraction"] == "failed":
            current_failures[r["run_key"], r["attempt"]] = r["error"]
            issues.append(
                {
                    "pair": repeat + 1,
                    "arm": arm,
                    "node": r["intent_id"],
                    "run_key": r["run_key"],
                    "stage": stage if r["status"] == "failed" else "extraction",
                    "cause": r["error"]
                    or ("Answer failed" if r["status"] == "failed" else "No valid extraction"),
                }
            )
    events = tables.events
    for repeat, arm, node, key, current, attempt, name, attrs in conn.execute(
        select(
            runs.c.repeat_idx,
            runs.c.harness,
            runs.c.intent_id,
            runs.c.run_key,
            runs.c.attempt,
            events.c.attempt,
            events.c.name,
            events.c.attributes,
        )
        .join(events, events.c.run_key == runs.c.run_key)
        .where(
            *where,
            or_(
                events.c.status == "error", events.c.name.like("%.error"), events.c.name == "wb.web"
            ),
        )
    ):
        attrs = attrs or {}
        if name == "wb.web":
            if attrs.get("status") in ("ok", "empty") or (
                key in published_keys and attempt == current
            ):
                continue
            failure = web_failure(attrs, blobs)
        else:
            if attrs.get("error") and attrs["error"] == current_failures.get((key, attempt)):
                continue
            failure = {"error_stage": name, "error": attrs.get("error") or name}
        issues.append(
            {
                "pair": repeat + 1,
                "arm": arm,
                "node": node,
                "run_key": key,
                "stage": failure["error_stage"],
                "cause": failure["error"],
                "url": failure.get("error_url"),
                "http_status": failure.get("http_status"),
            }
        )
    return started, issues


def agreement_checkpoint_id(report: Json) -> str:
    return sha256_hex(
        canonical_json(
            {
                k: report.get(k)
                for k in (
                    "design",
                    "assignments",
                    "receipts",
                    "agreement_collection",
                    "status",
                    "web_evidence",
                    "hits_at",
                )
            }
        )
    )


def _reference(turn: Json, web: Json, cutoffs: list[int]) -> Json:
    key = turn["run_key"]
    evidence = web.get(key, {})
    rec = shortlist_recommended(turn)
    return {
        "run_key": key,
        "answer_blob": turn.get("answer_blob"),
        "question": turn.get("prompt"),
        **grade_details(turn),
        "turn": turn["turn"],
        "topic": turn.get("topic"),
        "modules": turn.get("modules", []),
        "closing": turn.get("closing", False),
        "events": {
            "recommended": rec,
            "mentioned": turn.get("mention", turn.get("mentioned")),
            **{metric: answer_hit(turn, k) for metric, k in hit_metrics(cutoffs).items()},
            **evidence.get("signals", {}),
        },
    }


def _urls(web: Json, ref: Json, field: str) -> tuple[set[str], bool]:
    trace = web.get(ref.get("run_key", ""), {})
    urls = {
        url
        for r in trace.get(field, [])
        if isinstance(r.get("url"), str) and (url := page_url(r["url"]))
    }
    return urls, trace.get("complete", {}).get(field) is True


def _reference_for(row: Json, arm: str, step: str) -> Json:
    ref: Json = row[arm]["turns"].get(step, {})
    return ref


def _url_comparison(rows: list[Json], step: str, field: str, web: Json) -> Json:
    totals: Json = {a: Counter() for a in ARMS}
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    shared = comparable = both_empty = 0
    similarities: list[float] = []
    pairs = []
    for row in rows:
        refs = {a: _reference_for(row, a, step) for a in ARMS}
        sets, complete = {}, {}
        for arm in ARMS:
            sets[arm], complete[arm] = _urls(web, refs[arm], field)
            if complete[arm]:
                totals[arm]["known"] += 1
                totals[arm]["urls"] += len(sets[arm])
        left, right = sets["bb"], sets["wb"]
        both_known = all(complete.values())
        common, union = left & right, left | right
        # Jaccard's coefficient (doi:10.1111/j.1469-8137.1912.tb05611.x) requires a nonempty union.
        similarity = 100 * len(common) / len(union) if both_known and union else None
        if both_known:
            comparable += 1
            both_empty += int(not union)
            shared += int(bool(common))
            if similarity is not None:
                similarities.append(similarity)
            for url in union:
                counts[url]["bb"] += int(url in left)
                counts[url]["wb"] += int(url in right)
                counts[url]["both"] += int(url in common)
        pairs.append(
            {
                "pair": row["pair"],
                "complete": complete,
                "run_keys": {a: refs[a].get("run_key") for a in ARMS},
                "only_bb": sorted(left - right) if both_known else None,
                "only_wb": sorted(right - left) if both_known else None,
                "common": sorted(common),
                "jaccard_pct": similarity,
                **({"observed": {a: sorted(sets[a]) for a in ARMS}} if not both_known else {}),
            }
        )
    return {
        **{
            a: {
                "known": totals[a]["known"],
                "unavailable": len(rows) - totals[a]["known"],
                "mean_urls": totals[a]["urls"] / totals[a]["known"] if totals[a]["known"] else None,
            }
            for a in ARMS
        },
        "pairs_with_complete_lists": comparable,
        "pairs_with_overlap": shared,
        "both_empty": both_empty,
        "pairs_with_nonempty_union": len(similarities),
        "mean_jaccard_pct": sum(similarities) / len(similarities) if similarities else None,
        "urls": [
            {"url": url, **counts[url]}
            for url in sorted(
                counts,
                key=lambda u: (-counts[u]["both"], -max(counts[u]["bb"], counts[u]["wb"]), u),
            )
        ],
        "pairs": pairs,
    }


def _binary_comparison(rows: list[Json], step: str, metric: str, alpha: float) -> Json:
    samples = [
        tuple(_reference_for(row, arm, step).get("events", {}).get(metric) for arm in ARMS)
        for row in rows
    ]
    n = len(samples)
    result: Json = {}
    for i, arm in enumerate(ARMS):
        hits = sum(s[i] is True for s in samples)
        unknown = sum(s[i] is None for s in samples)
        lo, hi = binary_bounds(hits, unknown, n, alpha)
        result[arm] = {
            "yes": hits,
            "known": n - unknown,
            "unknown": unknown,
            "starts": n,
            **(
                {
                    "reached": sum(
                        _reference_for(row, arm, step).get("reached") is True for row in rows
                    )
                }
                if step != "final"
                else {}
            ),
            "rate_pct": 100 * hits / n if n and not unknown else None,
            "observed_bounds_pct": [100 * hits / n, 100 * (hits + unknown) / n] if n else None,
            "interval_pct": [100 * lo, 100 * hi] if n else None,
        }
    change = paired_binary_changes([(b, w) for b, w in samples], alpha)
    return {
        **result,
        "paired_known": change["known"],
        "both_yes": change["both_yes"],
        "both_no": change["both_no"],
        "matched": change["matched"],
        "only_wb": change["gains"],
        "only_bb": change["losses"],
        "unknown_pairs": change["unknown"],
        "difference_pp": change["difference_pp"],
        "observed_difference_bounds_pp": change["observed_difference_bounds_pp"],
        "difference_interval_pp": change["difference_interval_pp"],
    }


def _diagnostics(rows: list[Json], web: Json, issues: list[Json]) -> list[Json]:
    records: dict[tuple[str, str, str, str | None, int | None], Json] = {}

    def add(
        pair: int,
        arm: str,
        key: str | None,
        stage: str,
        cause: str,
        url: str | None,
        code: int | None,
        count: int = 1,
    ) -> None:
        identity = (arm, stage, cause, url, code)
        record = records.setdefault(
            identity,
            {
                "arm": arm,
                "stage": stage,
                "cause": cause,
                "url": url,
                "http_status": code,
                "occurrences": 0,
                "pairs": set(),
                "run_keys": set(),
            },
        )
        record["occurrences"] += count
        record["pairs"].add(pair)
        if key:
            record["run_keys"].add(key)

    for row in rows:
        pair = row["pair"]
        for arm in ARMS:
            seen = set()
            for ref in row[arm]["turns"].values():
                key = ref.get("run_key")
                if not key or key in seen:
                    continue
                seen.add(key)
                trace = web.get(key, {})
                remaining = Counter(trace.get("errors", {}))
                for action in trace.get("actions", []):
                    if reason := action.get("error"):
                        add(
                            pair,
                            arm,
                            key,
                            action.get("error_stage") or action["kind"],
                            reason,
                            action.get("error_url") or action.get("url"),
                            action.get("http_status"),
                        )
                        remaining[reason] -= 1
                for reason, count in remaining.items():
                    if count > 0:
                        add(pair, arm, key, "provider tool", reason, None, None, count)
    for issue in issues:
        add(
            issue["pair"],
            issue["arm"],
            issue.get("run_key"),
            issue["stage"],
            issue["cause"],
            issue.get("url"),
            issue.get("http_status"),
        )
    return sorted(
        (
            {**v, "pairs": sorted(v["pairs"]), "run_keys": sorted(v["run_keys"])}
            for v in records.values()
        ),
        key=lambda v: (-len(v["pairs"]), -v["occurrences"], v["stage"], v["cause"]),
    )


def agreement_snapshot(
    report: Json,
    web: Json,
    *,
    issues: list[Json] | None = None,
    started: Iterable[int] = (),
) -> Json:
    design = report["design"]
    cutoffs = report["hits_at"]
    provider = design["provider"]
    metrics = {
        "recommended": "Recommended",
        "mentioned": "Mentioned",
        **{m: f"Hits@{k}" for m, k in hit_metrics(cutoffs).items()},
        **SIGNALS,
        "answer-links": "Answer links",
        "search-sources": "Search sources",
    }
    supported = {arm: web_signal_labels(provider, arm) for arm in ARMS}
    receipts = {(r["repeat"], r["arm"]): r for r in report["receipts"]}
    started_ids = set(started) | {i for i, _ in receipts}
    scenarios: Json = {}
    for scope in design["scenarios"]:
        schedule = [s for s in report["assignments"] if s["scenario"] == scope]
        scenario = scope.split("/", 1)[-1]
        rows = []
        steps = set()
        if (primary_step := (report.get("primary_result") or {}).get("turn", "final")) != "final":
            steps.add(int(primary_step))
        for assignment in schedule:
            repeat = assignment["repeat"]
            if repeat not in started_ids:
                continue
            row: Json = {"pair": repeat + 1}
            for arm in ARMS:
                receipt = receipts.get((repeat, arm), {})
                refs = {}
                final_key = receipt.get("outcome_run_key")
                for t in receipt.get("turns", []):
                    closing = t.get("topic") == CLOSING or bool(t.get("closing"))
                    if not closing:
                        steps.add(t["turn"])
                    if not t.get("answered"):
                        continue
                    ref = _reference({**t, "closing": closing}, web, cutoffs)
                    if not closing:
                        refs[str(t["turn"])] = ref
                    if t["run_key"] == final_key:
                        refs["final"] = dict(ref)
                outcome = receipt.get("outcome")
                if outcome in ("pruned", "recommended", "not_recommended"):
                    final = refs.setdefault("final", {})
                    # The frozen recommendation endpoint can classify a pruned path.
                    final["events"] = {
                        **final.get("events", {}),
                        "recommended": outcome == "recommended",
                    }
                    if outcome != "recommended":
                        final["events"].update(dict.fromkeys(hit_metrics(cutoffs), False))
                row[arm] = {
                    "recorded": bool(receipt),
                    "outcome": outcome,
                    "end_reason": receipt.get("end_reason"),
                    "final_source": receipt.get("outcome_source"),
                    "turns": refs,
                }
            rows.append(row)
        for row in rows:
            for arm in ARMS:
                receipt = receipts.get((row["pair"] - 1, arm), {})
                for number in steps:
                    step = str(number)
                    reached = ordinary_reach(receipt, step)
                    ref = row[arm]["turns"].setdefault(step, {})
                    ref["reached"] = reached
                    if reached is False:
                        ref["events"] = dict.fromkeys(metrics, False)
        ids = {r["pair"] for r in rows}
        # Only the contiguous saved paired prefix is eligible for confidence sequences.
        # Asynchronous jobs can finish in a different order than their assignment.
        prefix = report.get("contrasts", {}).get("bb vs wb", {}).get("complete_pairs")
        included = [
            r
            for r in rows
            if (prefix is None or r["pair"] <= prefix) and all(r[a]["recorded"] for a in ARMS)
        ]
        summaries = {}
        for step in [*(str(i) for i in sorted(steps)), "final"]:
            summaries[step] = {
                m: _url_comparison(included, step, SETS[m], web)
                if m in SETS
                else _binary_comparison(included, step, m, design["contrast_alpha"])
                for m in metrics
            }
        scenarios[scope] = {
            "label": scenario.replace("_", " "),
            "provider": provider,
            "web_metrics_by_arm": supported,
            "planned": len(schedule),
            "started": len(rows),
            "paired_prefix": len(included),
            "completed": sum(all(r[a]["recorded"] for a in ARMS) for r in rows),
            "unfinished": [
                {"pair": r["pair"], "missing_receipts": [a for a in ARMS if not r[a]["recorded"]]}
                for r in rows
                if any(not r[a]["recorded"] for a in ARMS)
            ],
            "pairs": rows,
            "steps": summaries,
            "errors": _diagnostics(rows, web, [i for i in issues or [] if i["pair"] in ids]),
        }
    return {
        "provider": provider,
        "arms": {arm: SEARCH_MODE_LABELS[arm] for arm in ARMS},
        "metrics": metrics,
        "web_metrics_by_arm": supported,
        "confidence": 100 * (1 - design["contrast_alpha"]),
        "status": report["status"],
        **{k: report[k] for k in ("spent_usd",) if k in report},
        **({"budget_usd": design["budget_usd"]} if "budget_usd" in design else {}),
        **({"primary_result": report["primary_result"]} if "primary_result" in report else {}),
        "scenarios": scenarios,
        "calibration": report.get("contrasts", {}).get("bb vs wb", {}),
    }


def agreement_query(
    data: Json,
    scenario: str | None,
    turn: str,
    metric: str,
    pair: int | None = None,
    url: str | None = None,
    ids: bool = False,
) -> Json:
    scopes = data["scenarios"]
    if scenario is not None:
        scenario = scenario.removeprefix("scenario:")
    if scenario not in scopes:
        matches = [s for s in scopes if scenario is None or s.split("/", 1)[-1] == scenario]
        if len(matches) != 1:
            raise ConfigError("select --scenario from: " + ", ".join(scopes))
        scenario = matches[0]
    panel = scopes[scenario]
    if metric not in data["metrics"]:
        raise ConfigError("select --metric from: " + ", ".join(data["metrics"]))
    if url is not None and (metric not in SETS or not page_url(url)):
        raise ConfigError(
            "--url requires an HTTP(S) URL and --metric answer-links or search-sources"
        )
    steps = panel["steps"] if turn == "all" else {turn: panel["steps"].get(turn)}
    if any(v is None for v in steps.values()):
        raise ConfigError("select --turn from: " + ", ".join(panel["steps"]))
    selected = [r for r in panel["pairs"] if r["pair"] == pair] if pair is not None else []
    if pair is not None and not selected:
        raise ConfigError("the pair ID was not started for this scenario")
    result: Json = {
        "scenario": scenario,
        "provider": panel["provider"],
        "arms": data["arms"],
        "confidence": data["confidence"],
        "metric": metric,
        **{k: panel[k] for k in ("planned", "started", "completed", "paired_prefix")},
        "turns": [],
    }
    for step, metrics in steps.items():
        cell = dict(metrics[metric])
        if metric in SIGNALS:
            cell["reported_by"] = [a for a in ARMS if metric in panel["web_metrics_by_arm"][a]]
            if len(cell["reported_by"]) < 2:
                cell["difference_pp"] = cell["difference_interval_pp"] = cell[
                    "observed_difference_bounds_pp"
                ] = None
        if metric in SETS:
            diffs = cell.pop("pairs")
            if pair is not None:
                cell["pair_diff"] = next((p for p in diffs if p["pair"] == pair), None)
                if url is None:
                    cell["distinct_urls"] = len(cell.pop("urls"))
            if url is not None:
                key = page_url(url)
                cell["urls"] = [r for r in cell["urls"] if r["url"] == key]
                cell["matching_pairs"] = [
                    p["pair"] for p in diffs if key in p["common"] and all(p["complete"].values())
                ]
                cell["url_pairs"] = {
                    status: [
                        p["pair"] for p in diffs if all(p["complete"].values()) and key in p[status]
                    ]
                    for status in ("only_bb", "common", "only_wb")
                }
        if ids or pair is not None:
            cell["replies"] = [
                {"pair": r["pair"], **{a: _reference_for(r, a, step) for a in ARMS}}
                for r in (selected if pair is not None else panel["pairs"])
            ]
        result["turns"].append({"turn": step, **cell})
    return result


def tree_agreement_snapshot(report: Json) -> Json | None:
    """Pair the two boxes by assigned path and repeat."""
    design = report["plan"]["design"]
    if design.get("collection") != "agreement" or set(design.get("boxes", {})) != set(ARMS):
        return None
    result: Json | None = None
    for provider, state in report["providers"].items():
        complete = state.get("last_observed") or state.get("last_complete") or {}
        partial = state.get("incomplete") or {}
        point = partial if partial.get("rounds", 0) > complete.get("rounds", 0) else complete
        if not point.get("final_outcomes"):
            continue
        cells = {
            (c["brief"] + "/" + c["scenario"], c["harness"]): c for c in point["final_outcomes"]
        }
        steps = {
            (c["brief"] + "/" + c["scenario"], c["harness"], c["turn"]): c for c in point["funnel"]
        }
        for endpoint, messages in design["dialogues"].items():
            path = endpoint.rsplit("/", 1)[0]
            scenario = provider + "/" + path if len(report["providers"]) > 1 else path
            receipts = []
            repeats = set()
            for arm in ARMS:
                cell = cells.get((path, arm), {})
                by_repeat: dict[int, list[Json]] = defaultdict(list)
                for number, message in enumerate(messages, 1):
                    node = steps.get((path, arm, number), {})
                    for reply in node.get("answers", []):
                        by_repeat[reply["repeat"]].append(
                            {
                                **reply,
                                "turn": number,
                                "answered": True,
                                "closing": node["decision"],
                                "prompt": (reply.get("ending") or {}).get("question")
                                or message["text"],
                            }
                        )
                for row in cell.get("dialogues", []):
                    i = row["repeat"]
                    turns = by_repeat[i]
                    repeats.add(i)
                    last = next((t for t in turns if t["turn"] == len(messages)), {})
                    receipts.append(
                        {
                            "repeat": i,
                            "arm": arm,
                            "turns": turns,
                            "outcome": row["final_outcome"],
                            "outcome_run_key": row.get("outcome_run_key") or last.get("run_key"),
                            "outcome_source": row.get("outcome_source")
                            or ("final_reply" if last else None),
                        }
                    )
            assigned = point.get("assignments")
            scheduled = (
                [i for i, ends in enumerate(assigned) if endpoint in ends]
                if assigned is not None
                else list(range(point["rounds"]))
            )
            part = agreement_snapshot(
                {
                    "design": {
                        "provider": provider,
                        "scenarios": [scenario],
                        "contrast_alpha": (100 - design["confidence"]) / 100,
                    },
                    "assignments": [{"repeat": i, "scenario": scenario} for i in scheduled],
                    "receipts": receipts,
                    "hits_at": report.get("hits_at", [1, 3]),
                    "status": state["status"],
                    "contrasts": {"bb vs wb": {"complete_pairs": complete.get("rounds", 0)}},
                },
                report.get("web_evidence", {}),
                issues=[
                    issue
                    for issue in report.get("agreement_collection", {}).get(provider, [])
                    if issue.get("node") in {m["id"] for m in messages}
                ],
                started=repeats,
            )
            if result is None:
                result = part
                result["calibration"] = {}
            else:
                result["scenarios"].update(part["scenarios"])
            result["calibration"][provider] = {
                k: complete[k]
                for k in (
                    "rounds",
                    "rmse_pp",
                    "rmse_interval_pp",
                    "inter_ccc",
                    "inter_ccc_interval",
                    "rmse_vs_tolerance",
                )
                if k in complete
            }
    return result
