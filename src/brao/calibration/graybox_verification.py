"""Apply the buyer study's grounded fact checks to the same turn in native, A and B."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from sqlalchemy import Engine

from brao.calibration.document_verification import STAGES as DOCUMENT_STAGES
from brao.calibration.graybox_format import normalize_paired_report, replies, side_field, sides
from brao.calibration.order_funnel_query import page
from brao.calibration.scenario_metrics import paired_binary_changes
from brao.calibration.scenario_pool import ScenarioPool, combine_changes, weighted_bounds
from brao.category.scenario_policy import CLOSING
from brao.config.briefs import BriefStudy, MentionedComparisonModule
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.storage.blobs import BlobStore

Record = dict[str, Any]


def verification_view(report: Record, cfg: BriefStudy) -> Record:
    normalize_paired_report(report)
    labels = sides(report)
    panel = report["graybox"]["design"]
    names = panel.get("scenarios") or [panel["scenario"]]
    assignments: dict[str, set[str]] = {}
    closings = {}
    for name in names:
        route = panel.get("scenario_routes", {}).get(name, panel)
        key = name.split("/", 1)[-1]
        assigned: set[str] = set(route.get("assigned_modules", ()))
        if "survey_question_modules" in route:
            assigned.update(route["survey_question_modules"])
        elif report["graybox"].get("source_collection") != "enumerate" and key in cfg.scenarios:
            groups, ending = cfg.assignment(key)
            assigned.update(part for group in groups for part in group)
            if ending != "stop":
                assigned.add(ending)
                closing_module = cfg.modules[ending]
                closings[name] = closing_module
                if (
                    isinstance(closing_module, MentionedComparisonModule)
                    and closing_module.fallback_module
                ):
                    assigned.add(closing_module.fallback_module)
        assignments[name] = assigned
    rows = []
    for dialogue in report["dialogues"]:
        scenario = dialogue.get("scenario") or panel["scenario"]
        assigned = assignments[scenario]
        closing = closings.get(scenario)
        for index, side in enumerate(labels):
            turns = []
            for item in dialogue["turns"]:
                modules = item["modules"]
                ending_info = item.get("native_ending") or {}
                if CLOSING in modules:
                    modules = (
                        [ending_info["part"]]
                        if ending_info.get("part")
                        else [k for k in modules if k != CLOSING]
                    )
                selected = (
                    cfg.modules.get(ending_info["part"]) if ending_info.get("part") else closing
                )
                if ending_info.get("kind") == "open" and isinstance(
                    selected, MentionedComparisonModule
                ):
                    modules = [selected.fallback_module]
                keys = [key for key in modules if key in cfg.modules]
                assigned.update(keys)
                receipt = replies(item).get(side, {})
                turns.append(
                    {
                        "modules": keys,
                        "prompt": item["question"],
                        "side": side,
                        "paired_turn": item,
                        "run_key": receipt.get("run_key"),
                        "answer_blob": receipt.get("answer_blob"),
                    }
                )
            final = dialogue["final_turn"]
            complete = bool(
                final
                and any(
                    t["turn"] == final and replies(t).get(side, {}).get("answer_blob")
                    for t in dialogue["turns"]
                )
            )
            end_reason = "pending"
            if complete:
                end_reason = "closing_answer"
            elif dialogue.get("native_final", {}).get("outcome") == "pruned" and all(
                turn["answer_blob"] for turn in turns
            ):
                end_reason = "native_pruned"
            rows.append(
                {
                    "id": (dialogue["pair"] - 1) * len(labels) + index,
                    "scenario": scenario,
                    "turns": turns,
                    "end_reason": end_reason,
                    "outcome_turn": next(
                        (i for i, t in enumerate(dialogue["turns"], 1) if t["turn"] == final), None
                    )
                    if complete
                    else None,
                    "routing": [],
                }
            )
    design = {
        "company": cfg.company,
        "provider": panel.get("provider", "openai"),
        "scenario_ids": names,
        "survey": None,
        "module_groups": {key: [key] for values in assignments.values() for key in sorted(values)},
        "priorities": {k: sorted(v) for k, v in assignments.items()},
        "scenario_endings": dict.fromkeys(names, "stop"),
    }
    return {
        "stage": report["stage"],
        "study": report["study"],
        "design": design,
        "rows": rows,
        "texts": report["texts"],
        "web": report.get("web", {}),
        "paired_report": report,
    }


def restore_web_evidence(report: Record, study: Study, engine: Engine, blobs: BlobStore) -> None:
    """Fill portable web receipts from the local ledger, including graybox replies."""
    from brao.calibration.buyer_web import read_web_evidence
    from brao.calibration.graybox_sources import answer_link_evidence
    from brao.vendors.match import VendorMatcher

    web = report.setdefault("web", {})
    # Older Claude exports may have complete answer links but no text receipts.
    # Recover those from the matching local run without replacing frozen events.
    recover = {
        key
        for key, entry in web.items()
        if report["graybox"]["design"].get("provider") == "anthropic"
        and entry.get("returned_pages")
        and "native_documents" not in entry
    }
    answers = {
        receipt["run_key"]: receipt["answer_blob"]
        for dialogue in report["dialogues"]
        for turn in dialogue["turns"]
        for side in sides(report)
        if (receipt := replies(turn).get(side))
        and receipt.get("run_key")
        and receipt.get("answer_blob")
        and (
            receipt["run_key"] in recover
            or not web.get(receipt["run_key"], {}).get("complete", {}).get("answer_links")
        )
    }
    with engine.connect() as conn:
        recorded = read_web_evidence(
            conn, blobs, VendorMatcher(study.pack.vendors), report["company"], answers
        )
    for key, evidence in recorded.items():
        if key in recover and web[key].get("complete", {}).get("answer_links"):
            if docs := evidence.get("native_documents"):
                web[key] = {**web[key], "native_documents": docs}
            continue
        # The OpenAI replay itself cannot search. Its search input lives on
        # the turn, separate from the citations in this particular answer.
        if report["graybox"]["design"].get("provider", "openai") == "openai" and key not in web:
            evidence = answer_link_evidence(evidence)
        links = {item["url"]: item for item in web.get(key, {}).get("answer_links", [])}
        links.update({item["url"]: item for item in evidence["answer_links"]})
        previous = web.get(key, {})
        complete = {**evidence.get("complete", {}), **previous.get("complete", {})}
        if evidence.get("complete", {}).get("answer_links"):
            complete["answer_links"] = True
        web[key] = {
            **evidence,
            **previous,
            "complete": complete,
            "answer_links": list(links.values()),
        }


def attach_grades(report: Record, grades: Record) -> None:
    if not grades:
        return
    labels = sides(report)
    field = side_field(report)
    pool = ScenarioPool.from_design(report.get("graybox", {}).get("design", {}))
    assignments = {d["pair"]: d["scenario"] for d in report.get("dialogues", []) if "scenario" in d}
    by_case: dict[tuple[str, str, int | None], dict[int, dict[str, Record]]] = defaultdict(dict)
    for row in grades["rows"]:
        pair, index = divmod(row["dialogue_id"], len(labels))
        row["pair"], row[field] = pair + 1, labels[index]
        if pool:
            row["scenario"] = assignments[pair + 1]
        turn = row.get("turn") if row["read"] == "each_answer" else None
        case = by_case[row["rule"], row["read"], turn]
        case.setdefault(pair + 1, {})[row[field]] = row

    def correct(grade: Record) -> bool | None:
        status = grade.get("status")
        return None if status in (None, "technical_unknown") else status == "match"

    def summarize(pairs: dict[int, dict[str, Record]], alpha: float, stage: str) -> Record:
        counts_by_side = {}
        for side in labels:
            counts = Counter(
                pair.get(side, {}).get("status", "technical_unknown") for pair in pairs.values()
            )
            counts_by_side[side] = {
                "grades": dict(counts),
                "correct": counts["match"],
                "comparable": counts["match"] + counts["mismatch"],
                "assigned": len(pairs),
            }
        comparisons = {}
        for key, left, right in (
            ("variant_vs_original", "a", "b"),
            ("original_vs_native", "blackbox", "graybox"),
        ):
            if left not in labels or right not in labels:
                continue
            # Only Claude's program output is a common document stage across boxes.
            if (
                stage in DOCUMENT_STAGES
                and stage != "filtered"
                and (field == "box" or stage == "native")
            ):
                continue
            outcomes = []
            shared_unknown = 0
            for pair in pairs.values():
                a, b = pair.get(left, {}), pair.get(right, {})
                outcomes.append((correct(a), correct(b)))
                if outcomes[-1] == (None, None):
                    if a.get("extraction_key") and b.get("extraction_key"):
                        shared_unknown += a["extraction_key"] == b["extraction_key"]
                    elif left == "a" and a.get("run_key") and stage not in DOCUMENT_STAGES:
                        # Two different documents can lead to the same delivered
                        # passage and reply, even when both page grades are missing.
                        shared_unknown += a["run_key"] == b.get("run_key")
            comparisons[key] = paired_binary_changes(
                outcomes,
                alpha,
                shared_unknown=shared_unknown,
                fixed_score=report.get("graybox", {}).get("fixed_score", False),
            )
        return {"boxes" if field == "box" else "arms": counts_by_side, **comparisons}

    cases = []
    by_scenario: dict[str, list[Record]] = defaultdict(list)
    alpha = 1 - report["confidence"] / 100
    for (rule, read, turn), pairs in by_case.items():
        stage = next(g.get("scope", "answer") for pair in pairs.values() for g in pair.values())
        identity = {"rule": rule, "read": read, "turn": turn}
        if not pool:
            cases.append({**identity, **summarize(pairs, alpha, stage)})
            continue
        # A check may apply only to some scenarios. Its denominator is the
        # assignments for that check, including all pending/unknown grades.
        grouped: dict[str, dict[int, dict[str, Record]]] = defaultdict(dict)
        for number, pair in pairs.items():
            grouped[assignments[number]][number] = pair
        # Eligibility follows the frozen route even if no pair in that route has
        # started yet. An each-answer check is conditional on reaching its turn.
        owner = grades["rules"].get(rule, {}).get("owner", rule.split("/", 1)[0])
        routes = report["graybox"]["design"].get("scenario_routes", {})
        eligible = tuple(
            name
            for name in pool.names
            if name in grouped
            or (
                read != "each_answer"
                and (owner == "@study" or owner in routes.get(name, {}).get("assigned_modules", ()))
            )
        )
        scope = ScenarioPool(eligible, pool.weighting)
        strata = scope.allocation([assignments[i] for i in pairs])
        cells = {
            key: summarize(group, alpha / len(pool.names), stage) for key, group in grouped.items()
        }
        for name, summary in cells.items():
            by_scenario[name].append({**identity, **summary})
        if pool.weighting is None:
            # There is no pooled binary contrast for a per-scenario Agreement.
            cases.extend(
                {"scenario": name, **identity, **summary} for name, summary in cells.items()
            )
            continue
        total = summarize(pairs, alpha, stage)
        for contrast in ("variant_vs_original", "original_vs_native"):
            if contrast in total:
                total[contrast] = combine_changes(
                    strata, {key: cell[contrast] for key, cell in cells.items()}
                )
        rates_key = "boxes" if field == "box" else "arms"
        for side in labels:
            estimates = {}
            for name, cell in cells.items():
                rate = cell[rates_key][side]
                correct_n = rate["correct"]
                unknown = rate["grades"].get("technical_unknown", 0)
                estimates[name] = {
                    "bounds": [
                        100 * value / rate["assigned"] for value in (correct_n, correct_n + unknown)
                    ]
                }
            total[rates_key][side]["observed_bounds_pct"] = weighted_bounds(
                strata, estimates, "bounds"
            )
        cases.append({**identity, "allocation": strata, **total})
    report["verification"] = {
        **grades,
        "cases": cases,
        **({"by_scenario": dict(by_scenario)} if pool else {}),
    }

    from brao.calibration.paired_verification import attach_metrics

    attach_metrics(report)


def query(
    report: Record, rule: str | None, read: str | None, status: str | None, offset: int, limit: int
) -> Record:
    from brao.calibration.verification_report import STATUSES, matching_rules

    saved = report.get("verification")
    if not saved:
        raise ConfigError("no graybox fact checks are available for this buyer study")
    if read is not None and read not in ("module_answer", "final_answer", "each_answer"):
        raise ConfigError("select module_answer, final_answer or each_answer")
    if status is not None and status not in STATUSES:
        raise ConfigError("choose a saved verification grade")
    rules = matching_rules(saved["rules"], rule)
    if not rules and rule is not None:
        raise ConfigError("choose a saved verification rule from: " + ", ".join(saved["rules"]))
    cases = [c for c in saved["cases"] if c["rule"] in rules and read in (None, c["read"])]
    evidence = [
        row
        for row in saved["rows"]
        if row["rule"] in rules and read in (None, row["read"]) and status in (None, row["status"])
    ]
    panel = report["graybox"]
    return {
        "study_type": panel["design"]["comparison_kind"],
        "confidence": report["confidence"],
        **({"scenario": panel["design"]["scenario"]} if "scenario" in panel["design"] else {}),
        **{
            k: panel[k]
            for k in ("scenarios", "allocation", "weighting", "weight", "assigned")
            if k in panel
        },
        "rules": rules,
        "cases": cases,
        "evidence": page(evidence, offset, limit),
    }
