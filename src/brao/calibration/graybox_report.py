"""Portable per-turn graybox minus blackbox and B minus A results."""

from __future__ import annotations

from collections import Counter
from statistics import NormalDist
from typing import Any

from brao import __version__
from brao.calibration import agreement_summary as agreement
from brao.calibration.funnel_graph import GRAPH_SCHEMA
from brao.calibration.graybox_format import (
    normalize_paired_report,
    pair_turn,
    replies,
    side_field,
    sides,
)
from brao.calibration.graybox_sources import NativeDialogue
from brao.calibration.paired_score import METHOD as PAIRED_SCORE
from brao.calibration.paired_score import wilson
from brao.calibration.rank_metrics import answer_hit, grade_details, hit_metrics
from brao.calibration.scenario_metrics import binary_bounds, paired_binary_changes
from brao.calibration.scenario_pool import ScenarioPool, combine_changes, weighted_bounds
from brao.calibration.source_events import trace_complete
from brao.config.hashing import canonical_json, sha256_hex
from brao.runners.blackbox.anthropic import CODE_EXECUTION

Json = dict[str, Any]


def comparison_arms(kind: str) -> tuple[str, str]:
    return ("bb", "a") if kind == "agreement" else ("a", "b")


def _pair_values(row: Json, labels: list[str], metric: str) -> Json:
    return {
        key: {side: entry.get(side, {}).get(metric) for side in labels}
        for key, entry in row["outcomes"].items()
    }


def _pair_meta(row: Json) -> Json:
    return {
        k: row[k]
        for k in (
            "pair",
            "scenario",
            "source_dialogue",
            "final_turn",
            "exposure",
            "first_changed_turn",
        )
        if k in row
    }


def pair_outcomes(report: Json, metric: str, step: str) -> list[Json]:
    """One outcome per assignment, including pairs that did not reach a question."""
    labels = sides(report)
    index = []
    for row in report["dialogues"]:
        values = _pair_values(row, labels, metric)
        if step == "all" or step in values:
            index.append({**_pair_meta(row), "outcomes": values if step == "all" else values[step]})
    return index


def pair_comparison(report: Json, metric: str, step: str, pair: int) -> Json:
    """Return a single recorded pair with inline replies, independent of cohort totals."""
    from brao.calibration.answer_query import find_pair, paired_reply

    row = find_pair(report, pair)
    labels = sides(report)
    field = "boxes" if side_field(report) == "box" else "arms"
    values = _pair_values(row, labels, metric)
    result = {
        **_pair_meta(row),
        "scenario": row.get("scenario") or report["graybox"]["design"]["scenario"],
        "metric": metric,
        "issue": row.get("issue"),
    }
    if "native_final" in row:
        result["native_final"] = row["native_final"]

    def detail(turn: Json) -> Json:
        final = row["final_turn"] == turn["turn"]
        key = "final" if final and step in ("final", "all") else str(turn["turn"])
        return {
            "turn": turn["turn"],
            "final": final,
            "question": turn["question"],
            "modules": turn.get("modules", []),
            "outcomes": values.get(key),
            field: {side: paired_reply(report, turn, side) for side in labels},
            **{
                k: turn[k]
                for k in (
                    "source_complete",
                    "native_urls",
                    "used_native_web",
                    "closing_grounded",
                    "native_ending",
                )
                if turn.get(k) is not None
            },
            **({"changed_urls": turn.get("changed_urls")} if field == "arms" else {}),
        }

    if step == "all":
        return {**result, "turns": [detail(t) for t in row["turns"]]}
    if turn := pair_turn(row, step):
        return {**result, **detail(turn)}
    # The outcome can still be a known miss when there was no reply.
    return {
        **result,
        "turn": row["final_turn"] if step == "final" else int(step),
        "final": step == "final",
        "outcomes": values.get(step),
        field: dict.fromkeys(labels),
    }


def answer_evidence(report: Json, key: str) -> Json | None:
    """Identify the native source URLs and the extracts delivered to each replay."""
    labels = sides(report)
    field = side_field(report)
    for row in report["dialogues"]:
        for turn in row["turns"]:
            selected = [s for s in labels if replies(turn).get(s, {}).get("run_key") == key]
            if selected:
                sources = []
                for source in turn.get("sources", []):
                    if source.get(field) and source[field] not in selected:
                        continue
                    fragments = {
                        name: report["texts"].get(source[name + "_blob"])
                        for name in ("original_fragment", "variant_fragment")
                        if name + "_blob" in source
                    }
                    sources.append({**source, **fragments})
                return {
                    "kind": "graybox_replay",
                    **(
                        {"tool_attempts": replies(turn)[selected[0]]["tool_attempts"]}
                        if "tool_attempts" in replies(turn)[selected[0]]
                        else {}
                    ),
                    **{k: turn[k] for k in ("replay_mode", "replayed_actions") if k in turn},
                    **(
                        {"web_search_calls": report["web"][key]["web_search_calls"]}
                        if "web_search_calls" in report.get("web", {}).get(key, {})
                        else {}
                    ),
                    "pair": row["pair"],
                    "turn": turn["turn"],
                    **({"box": selected[0]} if field == "box" else {"arms": selected}),
                    "native_urls": turn.get("native_urls", []),
                    "used_native_web": turn.get("used_native_web"),
                    "source_complete": turn.get("source_complete"),
                    "changed_urls": turn.get("changed_urls"),
                    "sources": sources,
                }
    return None


def scored_reply(reply: Json, annotation: Json, cutoffs: dict[str, int]) -> Json:
    reply = {
        **reply,
        "mentioned": annotation.get("mentioned", reply.get("mentioned")),
        "rank": annotation.get("rank", reply.get("rank")),
        **grade_details(annotation),
    }
    # A portable native report can retain top-k events without publishing an exact rank.
    observed = {
        int(key[5:]): value
        for key, value in annotation.items()
        if key.startswith("hits@") and key[5:].isdecimal() and isinstance(value, bool)
    }
    for metric, k in cutoffs.items():
        value = answer_hit(reply, k)
        if value is None and observed:
            inside = any(hit and cutoff <= k for cutoff, hit in observed.items())
            outside = any(not hit and cutoff >= k for cutoff, hit in observed.items())
            value = inside if inside != outside else None
        reply[metric] = value
    return reply


def comparison(
    rows: list[Json], left: str, right: str, metric: str, alpha: float, *, fixed_score: bool = False
) -> Json:
    pairs = [(r.get(left, {}).get(metric), r.get(right, {}).get(metric)) for r in rows]
    shared_unknown = 0
    if (left, right) == ("a", "b"):
        shared_unknown = sum(
            bool(row.get("shared") and row.get("b", {}).get("answer_blob")) and pair == (None, None)
            for row, pair in zip(rows, pairs, strict=True)
        )
    return paired_binary_changes(
        pairs, alpha, shared_unknown=shared_unknown, fixed_score=fixed_score
    )


def endpoint_cell(
    row: NativeDialogue,
    record: Json,
    step: str,
    scores: dict[str, Json],
    cutoffs: dict[str, int],
    arms: tuple[str, str],
) -> Json:
    """One event per assigned pair, including paths that ended before this ordinary question."""
    final = step == "final"
    number = row.final if final else int(step)
    turn = next((t for t in row.turns if t.number == number), None)
    if final and row.pruned:
        return {
            arm: {"recommended": False, **dict.fromkeys(cutoffs, False)}
            if arm == "bb" or row.replay_complete(record, arm)
            else {}
            for arm in arms
        }
    if not turn or (not final and turn.closing):
        absent = not final and (
            bool(turn and turn.closing)
            or (row.pruned and int(step) > max((t.number for t in row.turns), default=0))
            or (row.final is not None and int(step) > row.final)
        )
        return {
            arm: {"reached": False, **dict.fromkeys(("mentioned", "recommended", *cutoffs), False)}
            if absent
            else {}
            for arm in arms
        }
    cell = dict(record.get("turns", {}).get(str(number), {}))
    if "bb" in arms:
        cell["bb"] = {"run_key": turn.run_key, "recommended": turn.recommended}
    for arm in arms:
        reply = cell.get(arm, {})
        if key := reply.get("run_key"):
            cell[arm] = {**scored_reply(reply, scores.get(key, {}), cutoffs), "reached": True}
    return cell


def primary_change(
    native: list[NativeDialogue],
    saved: dict[int, Json],
    scores: dict[str, Json],
    plan: Json,
    kind: str,
    alpha: float,
    *,
    pool: ScenarioPool | None = None,
    graded: dict[int, Json] | None = None,
) -> Json:
    metric = plan["metric"]
    fixed_score = plan.get("interval_method") == PAIRED_SCORE
    cutoffs = {metric: int(metric[5:])} if metric.startswith("hits@") else {}
    arms = comparison_arms(kind)
    cells = [
        (graded or {}).get(row.number, {})
        if metric.startswith("verification:")
        else endpoint_cell(row, saved.get(row.number, {}), plan["turn"], scores, cutoffs, arms)
        for row in native
    ]
    if pool:
        strata = pool.allocation([r.scenario for r in native])
        changes = {
            name: comparison(
                [cell for r, cell in zip(native, cells, strict=True) if r.scenario == name],
                *arms,
                metric,
                alpha / len(strata),
                fixed_score=fixed_score,
            )
            for name in strata
        }
        if pool.weighting is None:
            return agreement.decision_summary(changes, plan)
        return combine_changes(strata, changes)
    return comparison(cells, *arms, metric, alpha, fixed_score=fixed_score)


def turn_summary(
    cells: list[Json],
    metric: str,
    alpha: float,
    arms: tuple[str, str],
    *,
    fixed_score: bool = False,
) -> Json:
    rates = {}
    for arm in arms:
        values = [cell.get(arm, {}).get(metric) for cell in cells]
        hits, unknown = values.count(True), values.count(None)
        if fixed_score and values:
            z = -NormalDist().inv_cdf(alpha / 2)
            n = len(values)
            bounds = (
                max(0.0, wilson(hits / n, n, z)[0]),
                min(1.0, wilson((hits + unknown) / n, n, z)[1]),
            )
        else:
            bounds = binary_bounds(hits, unknown, len(values), alpha)
        rates[arm] = {
            metric: hits,
            "known": len(values) - unknown,
            "assigned": len(values),
            "reached": sum(cell.get(arm, {}).get("reached") is True for cell in cells),
            "interval_pct": [100 * x for x in bounds] if values else None,
        }
    return {
        "arms": rates,
        ("original_vs_native" if arms[0] == "bb" else "variant_vs_original"): comparison(
            cells, *arms, metric, alpha, fixed_score=fixed_score
        ),
    }


def _level_key(value: float) -> str:
    # Keep a custom level distinct from close neighbouring presets (e.g. 89.99999).
    return str(int(value)) if float(value).is_integer() else str(value)


def _source_repeats(
    rows: list[NativeDialogue],
    scores: dict[str, Json],
    ranks: dict[str, int],
) -> list[Json]:
    """Retain only matching keys and scores for source dialogues outside the replay.

    A later blind review may change a replayed native decision. To rebuild its
    comparison group we also need the unreplayed outcomes, without copying
    those replies, questions or web traces into the paired report.
    """
    extra = []
    for row in rows:
        steps = {}
        for turn in row.turns:
            prefix = [t.question for t in row.turns if t.number <= turn.number]
            if not turn.run_key or len(prefix) != turn.number or not all(prefix):
                continue
            values = scored_reply(
                {"recommended": turn.recommended}, scores.get(turn.run_key, {}), ranks
            )
            record = {
                "reply": sha256_hex(turn.run_key),
                "prefix": sha256_hex(canonical_json(prefix)),
                "scores": {k: values.get(k) for k in ("mentioned", "recommended", *ranks)},
            }
            if not turn.closing:
                steps[str(turn.number)] = record
            if row.final == turn.number:
                steps["final"] = record
        extra.append({"scenario": row.scenario, "steps": steps})
    return extra


def _decision_diagnostics(
    panel: Json,
    samples: dict[str, list[Json]],
    family_size: int,
    level: float,
    fixed_score: bool,
) -> None:
    for step, cells in samples.items():
        # Structural misses in the funnel are not two actual decisions.
        decisions = [cell for cell in cells if cell.get("bb", {}).get("reached") is True]
        for metric, series in {"recommended": panel["turns"], **panel["metric_turns"]}.items():
            entry = series[step]
            entry["native_vs_graybox"] = agreement.matches(
                entry["original_vs_native"]
                if len(decisions) == len(cells)
                else comparison(decisions, "bb", "a", metric, (100 - level) / 100 / family_size)
            )
            # The HTML and CLI select precomputed simultaneous intervals, never
            # revising the frozen stopping decision when the level changes.
            entry["intervals"] = {}
            for confidence in sorted({90.0, 95.0, level}):
                point = (
                    entry
                    if confidence == level
                    else turn_summary(
                        cells,
                        metric,
                        (100 - confidence) / 100 / family_size,
                        ("bb", "a"),
                        fixed_score=fixed_score,
                    )
                )
                entry["intervals"][_level_key(confidence)] = {
                    "blackbox": point["arms"]["bb"]["interval_pct"],
                    "graybox": point["arms"]["a"]["interval_pct"],
                    "difference_pp": point["original_vs_native"]["difference_interval_pp"],
                }


def _errors(parts: dict[str, Json], metric: str, step: str) -> Json:
    return agreement.absolute_errors(
        {
            name: (part["turns"] if metric == "recommended" else part["metric_turns"][metric])[
                step
            ]["original_vs_native"]
            for name, part in parts.items()
        }
    )


def comparison_view(panel: Json, metric: str, step: str, confidence: float | None) -> Json:
    """Select an exploratory view while leaving the prespecified result intact."""
    level = panel["design"]["confidence"] if confidence is None else confidence

    def select(part: Json) -> Json:
        series = part["turns"] if metric == "recommended" else part["metric_turns"][metric]
        result = {}
        for key, row in series.items():
            if step not in ("all", key):
                continue
            cell = dict(row)
            choices = cell.pop("intervals", None)
            if choices:
                if _level_key(level) not in choices:
                    from brao.errors import ConfigError

                    raise ConfigError("choose a saved confidence level from " + ", ".join(choices))
                bounds = choices[_level_key(level)]
                cell["boxes"] = {
                    side: {**r, "interval_pct": bounds[side]} for side, r in cell["boxes"].items()
                }
                cell["original_vs_native"] = {
                    **cell["original_vs_native"],
                    "difference_interval_pp": bounds["difference_pp"],
                }
            result[key] = cell
        return result

    primary = panel["design"]["primary"]
    return {
        "confidence": level,
        "exploratory": bool(panel.get("derived_from"))
        or level != panel["design"]["confidence"]
        or metric != primary["metric"]
        or step != primary["turn"],
        "turns": select(panel),
        **(
            {
                "by_scenario": {
                    name: {
                        **{k: part[k] for k in ("pairs", "primary_result") if k in part},
                        "turns": select(part),
                    }
                    for name, part in panel["by_scenario"].items()
                }
            }
            if "by_scenario" in panel
            else {}
        ),
    }


def pooled_summary(
    strata: dict[str, Json], parts: dict[str, Json], metric: str, arms: tuple[str, str]
) -> Json:
    rates = {}
    for arm in arms:
        cells = {key: summary["arms"][arm] for key, summary in parts.items()}
        for cell in cells.values():
            if n := cell["assigned"]:
                cell["observed_bounds_pct"] = [
                    100 * cell[metric] / n,
                    100 * (cell[metric] + n - cell["known"]) / n,
                ]
        rates[arm] = {
            **{
                field: sum(cell[field] for cell in cells.values())
                for field in (metric, "assigned", "known", "reached")
            },
            "observed_bounds_pct": weighted_bounds(strata, cells, "observed_bounds_pct"),
            "interval_pct": weighted_bounds(strata, cells, "interval_pct"),
        }
    key = "original_vs_native" if arms[0] == "bb" else "variant_vs_original"
    return {
        "arms": rates,
        key: combine_changes(strata, {name: part[key] for name, part in parts.items()}),
    }


def delivered_fragments(source: Json, cell: Json) -> dict[str, str]:
    """Keep prepared passages private until the corresponding reply is saved."""
    delivered = {}
    for version, side in (("original", "a"), ("variant", "b")):
        # A Claude read in B can still return an unchanged original document.
        arm = source.get("arm") or side
        field = f"{version}_fragment_blob"
        if source.get(field) and cell.get(arm, {}).get("answer_blob"):
            delivered[field] = source[field]
    return delivered


def _document_receipts(source: Json, cell: Json, texts: dict[str, str]) -> Json:
    """Link each version to the payload only once its caller has a recorded reply.

    OpenAI can prepare both fragments before either arm runs. Claude makes
    separate reads per arm and can process a page entirely inside Python.
    """
    available = delivered_fragments(source, cell)
    public = dict(source)
    for key in ("original_fragment_blob", "variant_fragment_blob"):
        if key not in available:
            public.pop(key, None)
    if "documents" not in source:
        return public
    documents = {}
    for version, stored in source["documents"].items():
        document = dict(stored)
        digest = available.get(f"{version}_fragment_blob")
        if digest and source["status"] == "ok":
            text = texts.get(digest)
            document.update(
                delivered_blob=digest,
                delivered_chars=len(text) if text is not None else None,
                delivered_to="python" if source.get("caller") == CODE_EXECUTION else "model",
            )
        documents[version] = document
    return {**public, "documents": documents}


def _source_coverage(
    dialogues: list[Json],
    texts: dict[str, str],
    incomplete: int,
    *,
    replayed: bool,
    page_callers: tuple[str, ...] = (),
) -> Json:
    """Keep distinct page coverage separate from client calls, including failed repeats."""
    statuses: dict[str, set[str]] = {}
    attempts: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    callers: dict[str, Counter[str]] = {
        caller: Counter(attempted=0, returned=0) for caller in page_callers
    }
    for row in dialogues:
        for turn in row["turns"]:
            # A paused pair can have prepared actions but no replay yet.
            if replayed and turn.get("replay_mode") and turn.get("a", {}).get("answer_blob"):
                modes[turn["replay_mode"]] += 1
                for entry in turn.get("replayed_actions", []):
                    actions[entry["action"].get("type", "unknown")] += 1
                for url in turn.get("native_urls", []):
                    statuses.setdefault(url, set())
            for page in turn.get("sources", []):
                status = page["status"]
                if status == "ok" and not any(
                    texts.get(page.get(field, ""))
                    for field in ("original_fragment_blob", "variant_fragment_blob")
                ):
                    status = "text_unavailable"
                if url := page.get("url"):
                    statuses.setdefault(url, set()).add(status)
                if not replayed:
                    attempts[status] += 1
                    counts = callers.setdefault(page.get("caller") or "unknown", Counter())
                    counts["attempted"] += 1
                    counts["returned"] += int(status == "ok")
    # A later refusal or limit cannot erase a previous successful read of the URL.
    by_url: Counter[str] = Counter()
    for states in statuses.values():
        if not states:
            by_url["source_only"] += 1
        elif "ok" in states:
            by_url["ok"] += 1
        else:
            by_url[next(iter(states)) if len(states) == 1 else "multiple_failures"] += 1
    coverage: Json = {
        "recorded_urls": len(statuses),
        "snapshotted_urls": by_url["ok"],
        "url_counts_by_status": dict(by_url),
        "incomplete_native_turns": incomplete,
    }
    if modes:
        coverage.update(replay_turns=dict(modes), actions_by_type=dict(actions))
    if not replayed:
        coverage.update(
            reads_by_status=dict(attempts),
            reads_by_caller={key: dict(count) for key, count in callers.items()},
        )
    return coverage


def paired_summaries(
    design: Json,
    dialogues: list[Json],
    samples: dict[str, list[Json]],
    labels: Json,
    fixed_score: bool,
) -> Json:
    """Use identical strata, cutoffs and confidence levels for live and reviewed reports."""
    alpha = (100 - design["confidence"]) / 100
    pool = ScenarioPool.from_design(design)
    separate = design.get("agreement_protocol") == agreement.PROTOCOL
    arms = comparison_arms(design["comparison_kind"])
    by_scenario: dict[str, Json] = {}
    strata: dict[str, Json] = {}
    if pool:
        strata = pool.allocation([r["scenario"] for r in dialogues])
        for name, allocation in strata.items():
            indexes = [i for i, row in enumerate(dialogues) if row["scenario"] == name]
            values = {
                metric: {
                    step: turn_summary(
                        [cells[i] for i in indexes],
                        metric,
                        alpha / len(strata),
                        arms,
                        fixed_score=fixed_score,
                    )
                    for step, cells in samples.items()
                }
                for metric in labels
            }
            by_scenario[name] = {
                **allocation,
                "pairs": len(indexes),
                "turns": values.pop("recommended"),
                "metric_turns": values,
                **(
                    {"exposure": dict(Counter(dialogues[i]["exposure"] for i in indexes))}
                    if "b" in arms
                    else {}
                ),
            }
            if separate:
                _decision_diagnostics(
                    by_scenario[name],
                    {step: [cells[i] for i in indexes] for step, cells in samples.items()},
                    len(strata),
                    design["confidence"],
                    fixed_score,
                )
        summaries = {
            metric: {
                step: _errors(by_scenario, metric, step)
                if separate
                else pooled_summary(
                    strata,
                    {
                        name: (
                            part["turns"]
                            if metric == "recommended"
                            else part["metric_turns"][metric]
                        )[step]
                        for name, part in by_scenario.items()
                    },
                    metric,
                    arms,
                )
                for step in samples
            }
            for metric in labels
        }
    else:
        summaries = {
            metric: {
                step: turn_summary(cells, metric, alpha, arms, fixed_score=fixed_score)
                for step, cells in samples.items()
            }
            for metric in labels
        }
    panel: Json = {
        **(
            {
                "by_scenario": by_scenario,
                "allocation": strata,
                **({"weighting": pool.weighting} if not separate else {}),
            }
            if pool
            else {}
        ),
        "turns": summaries.pop("recommended"),
        "metric_turns": summaries,
    }
    if separate and not pool:
        _decision_diagnostics(
            panel,
            samples,
            1,
            design["confidence"],
            fixed_score,
        )
    return panel


def make_report(
    design: Json,
    native: list[NativeDialogue],
    saved: dict[int, Json],
    texts: dict[str, str],
    status: str,
    cost: float,
    *,
    scores: dict[str, Json],
    hits_at: list[int],
    native_reference: list[NativeDialogue] | None = None,
    fixed_pending: bool = False,
) -> Json:
    fixed_score = (
        design.get("primary", {}).get("interval_method") == PAIRED_SCORE and not fixed_pending
    )
    arms = comparison_arms(design["comparison_kind"])
    replayed = design.get("provider", "openai") == "openai"
    ranks = hit_metrics(hits_at)
    labels = {
        "recommended": "Recommended",
        "mentioned": "Mentioned",
        **{m: f"Hits@{k}" for m, k in ranks.items()},
    }
    numbers = {t.number for row in native for t in row.turns}
    if native_reference is not None:
        numbers.update(t.number for row in native_reference for t in row.turns if not t.closing)
    if (primary_step := design.get("primary", {}).get("turn", "final")) != "final":
        numbers.add(int(primary_step))
    samples: dict[str, list[Json]] = {step: [] for step in [*map(str, sorted(numbers)), "final"]}
    nodes: dict[str, dict[str, Json]] = {a: {} for a in arms}
    dialogues = []
    exposure: Counter[str] = Counter()
    incomplete_sources = 0
    for row in native:
        record = saved.get(row.number, {})
        observed = record.get("turns", {})
        steps: list[Json] = []
        prefix: list[str] = []
        final = None
        first = None
        for turn in row.turns:
            key = str(turn.number)
            cell = dict(observed.get(key, {}))
            if cell.get("sources"):
                cell["sources"] = [
                    _document_receipts(source, cell, texts) for source in cell["sources"]
                ]
            if replayed and cell.get("changed_urls") and not cell.get("b", {}).get("answer_blob"):
                cell["changed_urls"] = []
            incomplete_sources += int(not turn.complete)
            cell.update(
                turn=turn.number,
                question=turn.question,
                used_native_web=turn.used_web,
                native_urls=turn.urls,
                source_complete=turn.complete,
                native_ending=turn.ending,
                modules=list(turn.modules),
            )
            if replayed:
                # The input URL list also contains pages opened directly. Preserve the
                # search-only subset for A/B, which has no native reply in the export.
                trace = scores.get(turn.run_key, {}).get("web", {})
                complete = trace.get("complete", {})
                cell["replayed_search"] = {
                    "source_urls": [item.get("url") for item in trace.get("sources", [])],
                    "queries": list(turn.queries),
                    "sources_complete": complete.get("sources") is True,
                    "query_complete": trace_complete(trace, "query"),
                }
            sha = sha256_hex(turn.text) if turn.text else None
            if sha:
                texts[sha] = turn.text
            cell["bb"] = {
                "run_key": turn.run_key,
                "answer_blob": sha,
                "recommended": turn.recommended,
            }
            if cell.get("changed_urls") and cell.get("b", {}).get("answer_blob") and first is None:
                first = turn.number
            # Equal question text in two assignments must not merge their graph nodes.
            if row.scenario and not prefix:
                prefix.append(row.scenario)
            parent = sha256_hex(canonical_json(prefix))[:16] if steps else None
            prefix.append(turn.question)
            node_id = sha256_hex(canonical_json(prefix))[:16]
            for arm in arms:
                node = nodes[arm].setdefault(
                    node_id,
                    {
                        "id": node_id,
                        "brief": row.scenario or design["scenario"],
                        "prompt": turn.question,
                        "parent": parent,
                        "turn": turn.number,
                        "role": "Buyer question",
                        "answers": [],
                        "answered": 0,
                    },
                )
                if (reply := cell.get(arm)) and reply.get("run_key"):
                    reply = scored_reply(reply, scores.get(reply["run_key"], {}), ranks)
                    cell[arm] = reply
                    node["answers"].append(
                        {
                            **reply,
                            "repeat": row.number - 1,
                            "extracted": reply.get("recommended") is not None,
                        }
                    )
                    node["answered"] += int(bool(reply.get("answer_blob")))
            if "bb" not in arms:
                cell.pop("bb", None)
            steps.append(cell)
            if turn.number == row.final:
                final = cell
        native_final = {"outcome": "pruned", "recommended": False, **dict.fromkeys(ranks, False)}
        outcomes = {}
        for step, cells in samples.items():
            endpoint = endpoint_cell(row, record, step, scores, ranks, arms)
            cells.append(endpoint)
            outcomes[step] = {
                arm: {k: endpoint.get(arm, {}).get(k) for k in labels} for arm in arms
            }
        pruned_complete = row.pruned and row.replay_complete(record)
        coverage = (
            "changed"
            if first is not None
            else "unchanged"
            if pruned_complete or (final and final.get("b", {}).get("answer_blob"))
            else "unknown"
        )
        exposure[coverage] += 1
        dialogues.append(
            {
                "pair": row.number,
                **(
                    {"scenario": row.scenario, "source_dialogue": row.source_number}
                    if row.scenario
                    else {}
                ),
                **({"first_changed_turn": first, "exposure": coverage} if "b" in arms else {}),
                "final_turn": row.final,
                "outcomes": outcomes,
                **({"native_final": native_final} if row.pruned else {}),
                "issue": record.get("issue"),
                "turns": steps,
            }
        )
    # Pair numbers are stable across replays and fresh collection. Keep the
    # whole native source when fewer replays than seeds were budgeted.
    assigned = {row.number for row in native}
    extra = _source_repeats(
        [row for row in native_reference or [] if row.number not in assigned], scores, ranks
    )
    panel: Json = {
        **paired_summaries(
            design,
            dialogues,
            samples,
            labels,
            fixed_score,
        ),
        "design": design,
        **({"fixed_score": True} if fixed_score else {}),
        "report_brao_version": __version__,
        "source_selection": "replayed" if replayed else "independent",
        "pairs": len(native),
        "status": status,
        "spent_usd": cost,
        **({"exposure": dict(exposure)} if "b" in arms else {}),
        "source_coverage": _source_coverage(
            dialogues,
            texts,
            incomplete_sources,
            replayed=replayed,
            page_callers=tuple(design.get("page_callers", [])),
        ),
        "metrics": labels,
        "hits_at": hits_at,
    }
    result: Json = {
        "study_type": design["comparison_kind"],
        "schema": GRAPH_SCHEMA,
        "stage": "graybox",
        "company": design["company"],
        "mention_method": design["mention_method"],
        "confidence": design["confidence"],
        "summary": [],
        "signals": {},
        "texts": texts,
        "web": {
            turn.run_key: scores[turn.run_key]["web"]
            for row in native
            for turn in row.turns
            if "bb" in arms and "web" in scores.get(turn.run_key, {})
        },
        "groups": [
            {
                "provider": design.get("provider", "openai"),
                "arm": arm,
                "box": "bb" if arm == "bb" else "graybox",
                "scope": design.get("scenario", "pool"),
                "rounds": len(native),
                "hits_at": hits_at,
                "status": status,
                "web_metrics": {},
                "nodes": list(nodes[arm].values()),
            }
            for arm in arms
        ],
        "graybox": panel,
        "dialogues": dialogues,
    }
    if design.get("agreement_protocol") == agreement.PROTOCOL:
        if extra:
            result["unreplayed_native"] = extra
        seed_count = len(native_reference) if native_reference is not None else len(native)
        panel["native_reference"] = agreement.reference_scope(seed_count, len(native) + len(extra))
    return normalize_paired_report(result)
