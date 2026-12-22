"""Observed target-company outcomes for each buyer turn, including unfinished dialogues."""

import math
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from brao.answer.mentions import MentionTarget, load_evidence, mentioned
from brao.calibration.agreement_plan import save
from brao.calibration.buyer_web_report import attach_web, web_table
from brao.calibration.funnel_graph import graph_groups, write_graph
from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.levels import error_probability
from brao.calibration.rank_metrics import answer_hit, seller_metrics, shortlist_recommended
from brao.calibration.report_labels import NATIVE_SEARCH, SIMULATED_SEARCH, search_mode_label
from brao.calibration.requirement_bundling import bundling_results
from brao.category.dialogues import BuyerTurn, question_metadata
from brao.category.mentioned_competitors import Ending
from brao.config.base import DEFAULT_CONFIDENCE
from brao.redact import redact
from brao.runners.study import Study
from brao.storage import storage_paths
from brao.storage.blobs import BlobStore
from brao.vendors.match import VendorMatcher


class CompanyFunnel:
    def __init__(
        self,
        turns: dict[str, BuyerTurn],
        endpoints: list[str],
        k: int,
        target: str,
        matcher: VendorMatcher,
        blob_root: Path,
        planned: int,
        arms: tuple[str, ...] = ("bb", "wb"),
        *,
        mention_target: MentionTarget | None = None,
    ) -> None:
        self.arms = arms
        self.k, self.target, self.matcher = k, target, matcher
        self.mention_target = mention_target
        self.skipped: set[tuple[str, str, int]] = set()
        self.blob_root = blob_root.resolve()
        self.blobs = BlobStore.local(self.blob_root)
        self.ends = [turns[end] for end in endpoints]
        self.turns = turns
        self.started: dict[tuple[str, str, str], set[int]] = defaultdict(set)
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        for turn in self.ends:
            prompted = False
            for i in range(turn.index + 1):
                item = turns[turn.at(i)]
                prompted |= bool(item.competitor) or target in matcher.mentions(item.text)
                for arm in self.arms:
                    self.rows[(item.id, arm)] = {
                        "brief": item.brief,
                        "scenario": item.scenario,
                        "turn": i + 1,
                        "prompt": redact(item.text),
                        "decision": item.final,
                        "harness": arm,
                        "company_named_by_buyer": prompted,
                        "planned": planned,
                        "answered": 0,
                        "mentions": 0,
                        "mention_known": 0,
                        "refusals": 0,
                        "failed_extractions": 0,
                        "missing_answers": 0,
                        "exhausted": 0,
                        "valid_recommendations": 0,
                        "recommended": 0,
                        "top_k": 0,
                        "first_listed": 0,
                        "first_listed_known": 0,
                        "top_k_known": 0,
                        "answers": [],
                    }
                    if item.competitor:
                        self.rows[item.id, arm].update(
                            competitor=item.competitor,
                            base_scenario=item.base_scenario,
                            pair_recommendations={
                                "company_only": 0,
                                "competitor_only": 0,
                                "both": 0,
                                "neither": 0,
                            },
                        )
                    if item.final and item.mentioned_comparison:
                        self.rows[item.id, arm].update(
                            comparison_question=item.mentioned_comparison.question,
                            company_named_by_buyer=True if prompted else None,
                        )

    def add_intervals(self, confidence: float = DEFAULT_CONFIDENCE) -> None:
        """Attach marginal sequences only at a fully resolved, chronological checkpoint."""
        for row in self.rows.values():
            row["intervals_pct"] = {
                event: binary_interval_pct(
                    row[event], row[denominator], error_probability(confidence)
                )
                for event, denominator in (
                    ("mentions", "mention_known"),
                    ("recommended", "valid_recommendations"),
                    ("first_listed", "first_listed_known"),
                    ("top_k", "top_k_known"),
                )
            }

    def dialogue_outcomes(self) -> list[dict[str, Any]]:
        """Partition started repeats, including dialogues blocked before a final reply."""
        result = []
        for end in self.ends:
            for arm in self.arms:
                turns = [self.rows[end.at(i), arm] for i in range(end.index + 1)]
                replies = [{a["repeat"]: a for a in t["answers"]} for t in turns]
                details = []
                counts: Counter[str] = Counter()
                started = self.started[end.brief, end.scenario, arm]
                for repeat in sorted(started):
                    mention, first_turn = "never", None
                    first_unknown_turn = None
                    skipped = [
                        i + 1
                        for i in range(end.index + 1)
                        if (end.at(i), arm, repeat) in self.skipped
                    ]
                    for number, by_repeat in enumerate(replies, start=1):
                        if number in skipped:
                            continue
                        if repeat not in by_repeat or by_repeat[repeat]["mentioned"] is None:
                            mention = "unknown"
                            first_unknown_turn = number
                            break
                        if by_repeat[repeat]["mentioned"]:
                            first_turn = number
                            named = by_repeat[repeat].get(
                                "company_named_by_buyer",
                                turns[number - 1]["company_named_by_buyer"],
                            )
                            mention = "buyer_prompted" if named else "spontaneous"
                            break
                    final = replies[-1].get(repeat)
                    rank = final["rank"] if final else None
                    outcome = "unknown"
                    if final and final["extracted"]:
                        outcome = (
                            "recommended" if shortlist_recommended(final) else "not_recommended"
                        )
                    counts[outcome] += 1
                    details.append(
                        {
                            "repeat": repeat,
                            **({"skipped_turns": skipped} if skipped else {}),
                            "first_mention": mention,
                            "first_mention_turn": first_turn,
                            **(
                                {"first_unknown_mention_turn": first_unknown_turn}
                                if first_unknown_turn
                                else {}
                            ),
                            "final_outcome": outcome,
                            "final_rank": rank,
                        }
                    )
                n = len(started)
                yes, unknown = counts["recommended"], counts["unknown"]
                # Extreme assignments of the unknown binary outcomes (Horowitz & Manski,
                # 2000, doi:10.1080/01621459.2000.10473902). These are sample bounds.
                result.append(
                    {
                        "brief": end.brief,
                        "scenario": end.scenario,
                        "harness": arm,
                        "planned": turns[-1]["planned"],
                        "started": n,
                        "recommended": yes,
                        "not_recommended": counts["not_recommended"],
                        "unknown": unknown,
                        "recommendation_bounds_pct": [100 * yes / n, 100 * (yes + unknown) / n]
                        if n
                        else None,
                        "dialogues": details,
                    }
                )
        return result

    def transitions(self) -> list[dict[str, Any]]:
        """Compare the same dialogues at opening and decision; intermediate silence is neutral."""
        result = []
        for (key, arm), end in self.rows.items():
            if not end["decision"] or end["turn"] == 1:
                continue
            start = self.rows[(key.rsplit("/", 1)[0] + "/1", arm)]
            first = {a["repeat"]: a for a in start["answers"] if a["extracted"]}
            counts = {"kept": 0, "entered": 0, "left": 0, "absent_at_both": 0}
            for last in end["answers"]:
                initial = first.get(last["repeat"])
                if not last["extracted"] or not initial:
                    continue
                was = shortlist_recommended(initial)
                now = shortlist_recommended(last)
                outcome = (
                    ("kept" if now else "left") if was else ("entered" if now else "absent_at_both")
                )
                counts[outcome] += 1
            result.append(
                {
                    k: end[k]
                    for k in ("brief", "scenario", "harness", "planned", "company_named_by_buyer")
                }
                | {"paired_dialogues": sum(counts.values()), **counts}
            )
        return result

    def observe(
        self,
        row: Any,
        ids: tuple[str, ...] | None,
        *,
        ending: Ending | None = None,
        mention_evidence: dict[str, Any] | None = None,
        product_grade: dict[str, Any] | None = None,
    ) -> bool:
        """Record the turn; return whether an inspectable assistant reply was available."""
        mention_evidence = load_evidence(self.blobs, mention_evidence)
        item = self.rows[row.intent_id, row.harness]
        if row.attempt > 0:
            self.started[item["brief"], item["scenario"], row.harness].add(row.repeat_idx)
        if row.status != "done":
            item["exhausted"] += int(row.status == "failed" and row.attempt >= 3)
            return False
        if row.extraction == "refused":
            item["refusals"] += 1
            return False
        answer = self.blobs.available_text(row.answer_blob)
        if answer is None:
            item["missing_answers"] += 1
            return False
        turn = self.turns[row.intent_id]
        named = bool(item["company_named_by_buyer"])
        if named and self.skipped:
            named = any(
                bool(t.competitor) or self.target in self.matcher.mentions(t.text)
                for t in (self.turns[turn.at(i)] for i in range(turn.index + 1))
                if (t.id, row.harness, row.repeat_idx) not in self.skipped
            )
        metrics = seller_metrics(self.target, ids, product_grade)
        recommended = metrics["recommended"]
        item["failed_extractions"] += int(recommended is None)
        mention = mentioned(
            answer,
            self.target,
            self.matcher,
            self.mention_target,
            mention_evidence,
            recommended=recommended is True,
        )
        item["answered"] += 1
        item["mentions"] += mention is True
        item["mention_known"] += mention is not None
        if recommended is not None:
            item["valid_recommendations"] += 1
            item["recommended"] += int(recommended)
            for key, cutoff in (("top_k", self.k), ("first_listed", 1)):
                hit = answer_hit(metrics, cutoff)
                item[key] += int(hit is True)
                item[key + "_known"] += int(hit is not None)
            if turn.competitor and ids is not None:
                rival = self.matcher.vendor_id(turn.competitor) in ids
                if not recommended:
                    outcome = "competitor_only" if rival else "neither"
                else:
                    outcome = "both" if rival else "company_only"
                item["pair_recommendations"][outcome] += 1
        item["answers"].append(
            {
                "repeat": row.repeat_idx,
                "run_key": row.run_key,
                "answer_blob": row.answer_blob,
                "answer_uri": (self.blob_root / BlobStore.relpath(row.answer_blob)).as_uri(),
                "mentioned": mention,
                **({"mention_evidence": mention_evidence} if self.mention_target else {}),
                "extracted": recommended is not None,
                **metrics,
                **(
                    {
                        "ending": ending.record(),
                        "company_named_by_buyer": named or ending.kind == "named",
                    }
                    if ending
                    else {"company_named_by_buyer": named}
                    if named != item["company_named_by_buyer"]
                    else {}
                ),
            }
        )
        return True


def _seller_overview(study: Study, point: dict[str, Any]) -> list[str]:
    """Show observed visibility for each path without pooling shared prefixes."""
    finals = {(g["brief"], g["scenario"], g["harness"]): g for g in point["final_outcomes"]}
    unprompted: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    comparisons: dict[tuple[str, str, str], list[str]] = defaultdict(list)

    def share(group: dict[str, Any]) -> str:
        if not group["started"]:
            return "No starts"
        detail = []
        if group.get("pruned"):
            detail.append(f"{group['pruned']} pruned")
        if group.get("from_previous_reply"):
            detail.append(f"{group['from_previous_reply']} scored from the preceding reply")
        if group["unknown"]:
            detail.append(f"{group['unknown']} unknown")
        suffix = f" ({', '.join(detail)})" if detail else ""
        return f"{group['recommended']}/{group['started']}{suffix}"

    rows = [r for r in point["funnel"] if r["harness"] != "wb"] or point["funnel"]
    for r in rows:
        key = (r["brief"], r["scenario"], r["harness"])
        for a in r["answers"]:
            if shortlist_recommended(a) and not a.get(
                "company_named_by_buyer", r["company_named_by_buyer"]
            ):
                unprompted[key].add(a["repeat"])
        if r.get("competitor"):
            parent = (r["brief"], r["base_scenario"], r["harness"])
            rival = _cell(r["competitor"])
            comparisons[parent].append(f"{rival} {share(finals[key])}")

    final_label = (
        "Final under the selected policy"
        if any("comparison_question" in r for r in rows)
        else "Original final"
    )
    lines = [
        "### Where the company appeared",
        "",
        "Each row follows the same buyer requirements through to a decision. "
        "The first mention column gives the turn of the first observed mention "
        "and the number of dialogues. An unsolicited recommendation can occur at any turn "
        "before the buyer names the company. Each started dialogue counts once per path.",
        "Final columns give observed recommendations / started dialogues. "
        "A direct comparison names the products. Unknown finals can change the share.",
        "",
        "| Buyer path | Arm | First mention (turn × dialogues) | "
        f"Ever recommended before buyer named company / starts | {final_label} | Direct final |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        if not r["decision"]:
            continue
        rival = r.get("competitor")
        if rival and (r["brief"], r["base_scenario"], r["harness"]) in finals:
            continue
        key = (r["brief"], r["scenario"], r["harness"])
        group = finals[key]
        first = Counter(
            (a["first_mention_turn"], a["first_mention"])
            for a in group["dialogues"]
            if a["first_mention_turn"] is not None
        )
        mentions = (
            ", ".join(
                f"{t} × {count} ({'prompted' if origin == 'buyer_prompted' else origin})"
                for (t, origin), count in sorted(first.items())
            )
            or "None observed"
        )
        observed = f"{len(unprompted[key])}/{group['started']}" if group["started"] else "No starts"
        label = _path_label(study, r["brief"], r["scenario"], r["turn"])
        arm = {
            "adaptive": "Adaptive buyer",
            "scripted": "Scripted buyer",
        }.get(r["harness"], search_mode_label(r["harness"]))
        original = "—" if rival else share(group)
        direct = f"{_cell(rival)} {share(group)}" if rival else ", ".join(comparisons[key]) or "—"
        lines.append(f"| {label} | {arm} | {mentions} | {observed} | {original} | {direct} |")
    return [*lines, ""]


def _opening_visibility(study: Study, point: dict[str, Any]) -> list[str]:
    # The collector aliases shared opening replies across schedules and competitor endings.
    groups: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(dict)
    for row in point.get("funnel", []):
        if row["turn"] != 1 or row["decision"] or row["prompt"] is None:
            continue
        turn = study.buyer_turns[f"{row['brief']}/{row['scenario']}/1"]
        if turn.requirement_groups:
            group = groups[row["brief"], row["harness"], row["prompt"]]
            group.update((answer["run_key"], answer) for answer in row["answers"])
    if not groups:
        return []
    lines = [
        "### Visibility in the first reply",
        "",
        "Each distinct provider reply counts once for its actual first buyer message. "
        "Mentions use replies with a known mention outcome. "
        "Recommendations use replies with a valid extraction.",
        "",
        "| Brief | Arm | First buyer message | Rounds with replies | Mentions / known | "
        "Recommended / valid |",
        "|---|---|---|---:|---:|---:|",
    ]
    for (brief, arm, prompt), answers in groups.items():
        replies = answers.values()
        mention_hits = sum(a["mentioned"] is True for a in replies)
        mention_known = sum(a["mentioned"] is not None for a in replies)
        lines.append(
            f"| {_cell(brief)} | {search_mode_label(arm)} | {_cell(prompt)} | "
            f"{len({a['repeat'] for a in replies})} | "
            f"{mention_hits}/{mention_known} | "
            f"{sum(shortlist_recommended(a) is True for a in replies)}/"
            f"{sum(a['extracted'] for a in replies)} |"
        )
    return [*lines, ""]


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", r"\|")


def _path_label(study: Study, brief: str, scenario: str, turn: int = 1) -> str:
    key = f"{brief}/{scenario}"
    item = study.buyer_turns.get(f"{key}/{turn}")
    return f"{_cell(item.label)} (`{key}`)" if item and item.label else key


def _depth_table(design: dict[str, Any], outcomes: list[dict[str, Any]]) -> list[str]:
    groups: dict[tuple[str, int, str, str], Counter[str]] = defaultdict(Counter)
    endpoints = {key.rsplit("/", 1)[0]: key for key in design.get("dialogues", {})}
    for row in outcomes:
        brief, scenario = row["brief"], row["scenario"]
        lengths = design.get("briefs", {}).get(brief, {}).get("dialogue_lengths")
        endpoint = endpoints.get(f"{brief}/{scenario}")
        if not lengths or not endpoint:
            continue
        length = len(design["dialogues"][endpoint])
        if length not in lengths:
            continue
        rival = design.get("competitor_branches", {}).get(endpoint, {}).get("competitor")
        counts = groups[brief, length, row["harness"], rival or "Open recommendation"]
        counts["paths"] += 1
        counts.update(
            {
                k: row.get(k, 0)
                for k in ("started", "recommended", "not_recommended", "pruned", "unknown")
            }
        )
    if not groups:
        return []
    lines = [
        "### Visibility by planned dialogue length",
        "",
        "Each reviewed ending contributes its path counts. Siblings can share a start. "
        "These counts describe the frozen templates and can include the same earlier reply.",
        "",
        "| Brief | Turns | Arm | Ending | Templates | Path starts | Valid decision replies | "
        "Recommended | Pruned | Unknown |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (brief, length, arm, ending), counts in sorted(groups.items()):
        valid = counts["recommended"] + counts["not_recommended"]
        lines.append(
            f"| {_cell(brief)} | {length} | {search_mode_label(arm)} | {_cell(ending)} | "
            f"{counts['paths']} | "
            f"{counts['started']} | {valid} | {counts['recommended']} | "
            f"{counts['pruned']} | {counts['unknown']} |"
        )
    return [*lines, ""]


def write_company_report(study: Study, report: dict[str, Any], phase: str) -> None:
    design = report["plan"]["design"]
    confidence = design["confidence"]
    company = next(
        (v.name for v in study.pack.vendors.vendors if v.id == design["company_vendor"]),
        design["company_vendor"],
    )
    out = study.calibration.resolve(study.cal.report.out)
    stage = (
        phase
        if design.get("collection")
        or phase.startswith(("compare-modes-", "list-order-"))
        or phase == "smoke"
        else "agreement"
    )
    report["models"] = {
        p.name: p.model for p in study.cal.providers if p.name in report["providers"]
    }
    report.update(question_metadata(study.buyer_turns))
    attach_web(study, report)
    report["hits_at"] = study.cal.report.hits_at
    groups = graph_groups(report) if design.get("analysis") else None
    if groups and "primary" in groups[0]:
        report["primary"] = groups[0]["primary"]
    save(study, f"{stage}_report.json", report)
    lines = [f"# {_cell(company)} buyer study", ""]
    if design.get("mention_method") == "contextual":
        lines += [
            "Mentions are classified in context. The funnel links to the source replies.",
            "",
        ]
    focus = design.get("list_order")
    if focus:
        lines += [
            f"Item order within **{_cell(focus['clause'])}** on the fixed scenario "
            f"**{_cell(focus['brief'])}/{_cell(focus['scenario'])}**.",
            "",
        ]
    if write_graph(
        out,
        stage,
        company,
        report,
        BlobStore.local(storage_paths(study.calibration).blobs),
        groups=groups,
    ):
        lines += [
            f"[Open the buyer funnel]({stage}/funnel.html) · "
            f"[Read the dialogue records]({stage}_dialogues.jsonl)",
            "",
        ]

    def path(row: dict[str, Any]) -> str:
        return _path_label(study, row["brief"], row["scenario"])

    def interval(bounds: list[float]) -> str:
        return f"[{bounds[0]:.2f}, {bounds[1]:.2f}]"

    bundling: dict[str, Any] = {}
    for provider, state in report["providers"].items():
        lines += [
            f"## {provider} · {report['models'].get(provider) or 'Model not recorded'}",
            "",
            f"Status: {state['status']}",
            "",
        ]
        if state.get("message"):
            lines.extend([state["message"], ""])
        point = state.get("incomplete") or state.get("last_observed") or state.get("last_complete")
        if point and point.get("funnel"):
            lines.extend(_seller_overview(study, point))
            lines.extend(web_table([r for r in report["web_summary"] if r["provider"] == provider]))
            if design.get("mentioned_comparisons"):
                lines += [
                    "### Comparisons drawn from the conversation",
                    "",
                    "A named question includes the company and alternatives from that dialogue. "
                    "An unmet condition selects the brief's original open question. "
                    "The denominator for recommendations is replies with a valid extraction.",
                    "",
                    "| Scenario | Arm | Started | Named comparisons answered | "
                    "Company recommended / valid named replies | Open endings answered |",
                    "|---|---|---:|---:|---:|---:|",
                ]
                starts = {
                    (g["brief"], g["scenario"], g["harness"]): g["started"]
                    for g in point["final_outcomes"]
                }
                for row in point["funnel"]:
                    if "comparison_question" in row:
                        named_replies = [
                            a for a in row["answers"] if a.get("ending", {}).get("kind") == "named"
                        ]
                        hits = sum(shortlist_recommended(a) is True for a in named_replies)
                        valid = sum(a["extracted"] for a in named_replies)
                        opened = sum(
                            a.get("ending", {}).get("kind") == "open" for a in row["answers"]
                        )
                        started = starts[row["brief"], row["scenario"], row["harness"]]
                        lines.append(
                            f"| {path(row)} | {search_mode_label(row['harness'])} | {started} | "
                            f"{len(named_replies)} | {hits}/{valid} | {opened} |"
                        )
                lines.append("")
            lines.extend(_opening_visibility(study, point))
            complete = state.get("last_complete")
            if (
                not complete
                and not focus
                and len(design.get("boxes", {"bb": "bb", "wb": "wb"})) > 1
            ):
                lines += [
                    "Agreement: insufficient data for a panel-wide estimate at this checkpoint.",
                    "",
                ]
            elif complete and complete.get("rmse_width_pp", 0) > design.get("rmse_width_pp", 100):
                width = complete["rmse_width_pp"]
                lines += [
                    "Agreement: insufficient data for the requested RMSE precision. "
                    f"The interval at the last complete checkpoint spans {width:.1f} pp "
                    f"(target width {design['rmse_width_pp']:g} pp).",
                    "",
                ]
        if point and (comparisons := bundling_results(study.buyer_turns, design, point)):
            bundling[provider] = {"rounds": point["rounds"], "comparisons": comparisons}
            lines += [
                "### Requirement bundling",
                "",
                "The difference is the second layout minus the first, in percentage points "
                "of final seller recommendations. Layouts give the number of clauses per "
                "buyer message. Each pair shares its clause order, round and final question. "
                "Orders have equal weight. A pruned route with no qualifying answer contributes "
                "zero. A missing "
                "answer allows either outcome. Changing the number of messages also changes "
                "how many replies the provider can give. In adaptive mode the estimate includes "
                "which follow-ups the buyer selects.",
                "",
                f"{confidence:g}% intervals cover layout contrasts and shared orders over looks "
                "within one provider, brief, arm and ending.",
                "",
                "| Brief | Arm | Ending | First layout | Second layout | Shared orders | "
                "Independent rounds | Assigned pairs | Unknown pairs | "
                f"Difference (pp) | {confidence:g}% interval (pp) |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
            ]
            for row in comparisons:
                first, second = (
                    " + ".join(map(str, row[k])) for k in ("baseline_layout", "comparison_layout")
                )
                difference = row["difference_pp"]
                estimate = "insufficient data" if difference is None else f"{difference:+.1f}"
                bounds = interval(row["interval_pp"]) if row["interval_pp"] else "no shared order"
                lines.append(
                    f"| {_cell(row['brief'])} | {search_mode_label(row['arm'])} | "
                    f"{_cell(row['ending'] or 'Open recommendation')} | {first} | {second} | "
                    f"{len(row['orders'])} | {row['independent_rounds']} | "
                    f"{row['assigned_pairs']} | {row['unknown_pairs']} | {estimate} | {bounds} |"
                )
            lines += ["", f"[View matched results by order]({stage}_bundling.json)", ""]
        order_key = "item_order" if focus else "requirement_order"
        if point and point.get(order_key):
            lines += [
                "### Item order within the buyer message" if focus else "### Requirement order",
                "",
                "Each round assigns one reviewed order per brief to both arms. "
                "Visibility is reaching a final company recommendation per assigned dialogue. "
                "A pruned route with no qualifying answer contributes zero. Unknowns allow "
                "either outcome. "
                "Intervals cover all reviewed orders and repeated looks within one row group "
                "(brief, arm, message layout and ending). The spread is the largest minus "
                "the smallest order-specific probability.",
                "",
            ]
            for group in point[order_key]:
                layout = " + ".join(map(str, group["layout"]))
                order_label = "Item order" if focus else "Requirement order"
                lines += [
                    f"**{_cell(group['brief'])} / {search_mode_label(group['arm'])} / "
                    f"clauses per message "
                    f"{layout} / {_cell(group['ending'] or 'Open recommendation')}**",
                    "",
                    f"| {order_label} | Assigned | Recommended | Pruned | "
                    f"Unknown or unstarted | {confidence:g}% interval (%) |",
                    "|---|---:|---:|---:|---:|---|",
                ]
                for r in group["orders"]:
                    lines.append(
                        f"| {' → '.join(map(_cell, r['order']))} | {r['assigned']} | "
                        f"{r['recommended']} | "
                        f"{r['pruned']} | {r['unknown']} | {interval(r['interval_pct'])} |"
                    )
                mean, spread = group["mean_pct"], group["range_pp"]
                mean_text = f"{mean:.1f}%" if mean is not None else "insufficient data"
                spread_text = f"{spread:.1f} pp" if spread is not None else "insufficient data"
                lines += [
                    "",
                    f"Observed across assigned orders: {group['recommended']} recommendations "
                    f"from {group['assigned']} assignments ({group['unknown']} unresolved).",
                    f"Equal-order mean: {mean_text} "
                    f"{interval(group['mean_interval_pct'])}%. "
                    f"Order spread: {spread_text} "
                    f"{interval(group['range_interval_pp'])} pp.",
                    "",
                ]
                first_key = "first_item" if focus else "first_message_clauses"
                heading = {
                    "first_item": "First item in the list",
                    "first_message_clauses": "Requirements in first message",
                }[first_key]
                lines += [
                    f"| {heading} | Assigned | Mean over orders | {confidence:g}% interval (%) |",
                    "|---|---:|---:|---|",
                ]
                for first in group[first_key]:
                    label = " + ".join(first["clauses"])
                    rate = first["mean_pct"]
                    estimate = "—" if rate is None else f"{rate:.1f}%"
                    lines.append(
                        f"| {_cell(label)} | {first['assigned']} | "
                        f"{estimate} | {interval(first['interval_pct'])} |"
                    )
                lines += [
                    "",
                    "Evidence of different recommendation rates across orders."
                    if group["range_interval_pp"][0] > 0
                    else "The data leave an order difference unresolved.",
                    "",
                ]
            if point.get("awaiting_orders"):
                lines += ["Agreement is pending observations for every reviewed order.", ""]
        if (complete := state.get("last_complete")) and "rmse_pp" in complete:
            ccc = complete["inter_ccc"]
            lines += [
                f"RMSE {complete['rmse_pp']:.1f} pp, "
                f"interval {interval(complete['rmse_interval_pp'])}.",
                f"Inter-CCC {ccc:.3f}, interval {interval(complete['inter_ccc_interval'])}."
                if ccc is not None
                else "Inter-CCC: insufficient evidence of variation between scenarios.",
                f"Agreement uses the last {complete['rounds']} complete paired rounds.",
                "",
            ]
            if verdict := complete.get("rmse_vs_tolerance"):
                lines += [
                    f"RMSE relative to the {design['tolerance_pp']:g} pp tolerance: {verdict}.",
                    "",
                ]
            primary_cases = [
                case
                for case in complete["company_cases"]
                if design.get("collection") == "agreement"
                or case["case"] not in design.get("competitor_branches", {})
            ]
            if design.get("competitor_branches"):
                lines += ["### Scenarios used for RMSE and inter-CCC", ""]
            if "boxes" in design:
                first, second = design["boxes"]
                lines += [
                    f"| Final scenario | {search_mode_label(first)} reached and recommended | "
                    f"{search_mode_label(second)} reached and recommended | Difference (pp) |",
                    "|---|---:|---:|---:|",
                ]
                for case in primary_cases:
                    n = case["rounds_per_arm"]
                    brief, scenario, _ = case["case"].split("/")
                    lines.append(
                        f"| {_path_label(study, brief, scenario)} | {case['hits'][first]}/{n} | "
                        f"{case['hits'][second]}/{n} | {case['difference_pp']:+.1f} |"
                    )
            else:
                lines.extend(
                    [
                        f"| Final scenario | {NATIVE_SEARCH} recommended | "
                        f"{SIMULATED_SEARCH} recommended | Difference (second minus first, pp) |",
                        "|---|---:|---:|---:|",
                    ]
                )
                for case in primary_cases:
                    valid = case["valid_per_arm"]
                    brief, scenario, _ = case["case"].split("/")
                    lines.append(
                        f"| {_path_label(study, brief, scenario)} | "
                        f"{case['blackbox_hits']}/{valid} | "
                        f"{case['whitebox_hits']}/{valid} | {case['wb_minus_bb_pp']:+.1f} |"
                    )
            lines.append("")
        if not point or not point.get("funnel"):
            continue
        outcomes = point["final_outcomes"]
        lines.extend(_depth_table(design, outcomes))
        pairs = [row for row in point["funnel"] if "pair_recommendations" in row]
        if pairs:
            by_path = {(g["brief"], g["scenario"], g["harness"]): g for g in outcomes}
            lines += [
                "### Direct competitor comparisons",
                "",
                "A comparison is valid when both products can be scored. "
                "A final reply can recommend either named product, both, or neither. "
                "Other products may also be recommended.",
                "",
                "| Buyer path | Competitor | Arm | Valid / started | "
                "Company only | Competitor only | Both | Neither | Pruned | Unknown |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for row in pairs:
                counts = row["pair_recommendations"]
                group = by_path[row["brief"], row["scenario"], row["harness"]]
                # The seller can be known even when its rival's outcome is missing.
                valid = sum(counts.values())
                pruned = group.get("pruned", 0)
                unknown = group["started"] - valid - pruned
                lines.append(
                    f"| {path(row)} | {_cell(row['competitor'])} | "
                    f"{search_mode_label(row['harness'])} | "
                    f"{valid}/{group['started']} | "
                    f"{counts['company_only']} | "
                    f"{counts['competitor_only']} | {counts['both']} | {counts['neither']} | "
                    f"{pruned} | {unknown} |"
                )
            lines.append("")
            explanations = [
                (decision, key, reason)
                for decision in point.get("routing", [])
                for key, reason in (decision.get("reasons") or {}).items()
                if key in design.get("competitor_branches", {})
            ]
            if explanations:
                lines += [
                    "#### Why the buyer asked or skipped the comparison",
                    "",
                    "| Round | Arm | Buyer path | Decision | Selector explanation |",
                    "|---:|---|---|---|---|",
                ]
                for decision, key, reason in explanations:
                    turn = study.buyer_turns[key]
                    choice = "Ask" if decision["suitable"][key] else "Skip"
                    lines.append(
                        f"| {decision['repeat'] + 1} | {search_mode_label(decision['arm'])} | "
                        f"{_path_label(study, turn.brief, turn.scenario)} | {choice} | "
                        f"{_cell(reason)} |"
                    )
                lines.append("")
        lines += [
            "### Final recommendation across all started dialogues",
            "",
            *(
                [
                    "When the immediately preceding answer already resolves the general closing "
                    "question, that answer supplies the recommendation and rank. Named "
                    "comparisons require their own reply.",
                    "",
                ]
                if design.get("recommendation_endpoint") == "last_substantive"
                else []
            ),
            "A recommendation at any position counts. The range assigns unknown finals first "
            "to no and then to yes. Sampling uncertainty is reported separately at complete "
            "checkpoints.",
            "",
            "| Brief / scenario | Arm | Started / planned | Recommended | Not recommended | "
            "Unknown | Possible share among started |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for group in outcomes:
            bounds = group["recommendation_bounds_pct"]
            share = "—" if bounds is None else f"{bounds[0]:.1f}–{bounds[1]:.1f}%"
            lines.append(
                f"| {path(group)} | {search_mode_label(group['harness'])} | "
                f"{group['started']}/{group['planned']} | {group['recommended']} | "
                f"{group['not_recommended']} | {group['unknown']} | {share} |"
            )
        if "boxes" in design:
            for arm, costs in point["costs_by_arm"].items():
                repair = costs.get("extraction_repair_usd", 0)
                lines += [
                    f"{search_mode_label(arm)}: provider replies and extraction "
                    f"${costs['answers_usd']:.4f}, "
                    f"selector ${costs['selector_usd']:.4f}"
                    + (f", saved-answer repair ${repair:.4f}." if repair else "."),
                    "",
                ]
            lines += [
                "",
                "### Branch coverage",
                "",
                "| Scenario | Arm | Started | Recommended | Valid explicit finals | "
                "Scored from preceding reply | Pruned | Unknown |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
            for group in outcomes:
                lines.append(
                    f"| {path(group)} | {search_mode_label(group['harness'])} | "
                    f"{group['started']} | {group['recommended']} | {group['reached_valid']} | "
                    f"{group.get('from_previous_reply', 0)} | "
                    f"{group['pruned']} | {group['unknown']} |"
                )
        lines += [
            "",
            "### First assistant mention",
            "",
            "Counts by turn of first mention. Buyer-prompted means the buyer had already "
            "named the company by that turn.",
            "",
            "| Brief / scenario | Arm | Started | Spontaneous (turn × count) | "
            "Buyer-prompted (turn × count) | Never | Unknown |",
            "|---|---|---:|---|---|---:|---:|",
        ]
        for group in outcomes:
            records = group["dialogues"]
            origins = Counter(r["first_mention"] for r in records)
            by_origin = []
            for origin in ("spontaneous", "buyer_prompted"):
                turns = Counter(
                    r["first_mention_turn"] for r in records if r["first_mention"] == origin
                )
                by_origin.append(", ".join(f"{i} × {turns[i]}" for i in sorted(turns)) or "—")
            lines.append(
                f"| {path(group)} | {search_mode_label(group['harness'])} | "
                f"{group['started']} | {by_origin[0]} | {by_origin[1]} | "
                f"{origins['never']} | {origins['unknown']} |"
            )
        lines += [
            "",
            "### Company funnel by buyer turn",
            "",
            "Mentions use answers with a known mention outcome. "
            "Recommendation counts use valid extractions. "
            "A factual answer can omit a name while the buyer still considers the company.",
            "",
            "| Brief / scenario / turn | Arm | Buyer named company | Answered / planned |"
            " Mentioned / known | Recommended / valid | First listed | "
            "Replies (repeat, position) |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
        for row in point["funnel"]:
            named = (
                "per dialogue"
                if row["company_named_by_buyer"] is None
                else "yes"
                if row["company_named_by_buyer"]
                else "no"
            )
            replies = " ".join(
                f"[{a['repeat'] + 1}]({a['answer_uri']})"
                + (f" (#{a['rank']})" if a["rank"] is not None else "")
                for a in row["answers"]
                if "answer_uri" in a
            )
            lines.append(
                f"| {path(row)} / {row['turn']} | {search_mode_label(row['harness'])} | "
                f"{named} | "
                f"{row['answered']}/{row['planned']} | "
                f"{row['mentions']}/{row['mention_known']} | "
                f"{row['recommended']}/{row['valid_recommendations']} | "
                f"{row['first_listed']} | {replies} |"
            )
        complete = state.get("last_complete")
        if complete and any("intervals_pct" in row for row in complete.get("funnel", [])):
            k = design["k"]
            lines += [
                "",
                "### Uncertainty by buyer turn",
                "",
                f"Last complete checkpoint: {complete['rounds']} independent dialogue rounds. "
                f"Cells give hits / eligible replies and a {confidence:g}% confidence sequence. "
                "Mentions use turns with a known mention outcome. The other columns use valid "
                "extractions, including replies that omit the company. A dash means zero "
                "eligible replies.",
                "Coverage applies across checkpoints for one specified row, arm and event under "
                "independent repeats of the frozen protocol. Selecting the most extreme of many "
                "rows has no simultaneous guarantee. Count each recorded reply once.",
                "",
                f"| Brief / scenario / turn | Arm | Mention | Recommended | First | Top {k} |",
                "|---|---|---|---|---|---|",
            ]
            for row in complete["funnel"]:
                cells = []
                for event in ("mentions", "recommended", "first_listed", "top_k"):
                    bounds = row["intervals_pct"][event]
                    denominator = (
                        row["mention_known"]
                        if event == "mentions"
                        else row.get(event + "_known", row["valid_recommendations"])
                    )
                    if bounds is None:
                        cells.append("—")
                    else:
                        lo, hi = math.floor(bounds[0] * 10) / 10, math.ceil(bounds[1] * 10) / 10
                        cells.append(f"{row[event]}/{denominator} [{lo:.1f}–{hi:.1f}%]")
                lines.append(
                    f"| {path(row)} / {row['turn']} | {search_mode_label(row['harness'])} | "
                    + " | ".join(cells)
                    + " |"
                )
        lines += [
            "",
            "### Opening to final recommendation (explicit final replies only)",
            "",
            "| Brief / scenario | Arm | Valid pairs | Stayed | Entered | Left | Absent at both |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in point["transitions"]:
            lines.append(
                f"| {path(r)} | {search_mode_label(r['harness'])} | "
                f"{r['paired_dialogues']}/{r['planned']} "
                f"| {r['kept']} | {r['entered']} | {r['left']} | {r['absent_at_both']} |"
            )
        lines.append("")
    lines += ["### Study scope", "", report["scope"], "", design["product_fit"], ""]
    out.mkdir(parents=True, exist_ok=True)
    if bundling:
        save(
            study,
            f"{stage}_bundling.json",
            {
                "method": "matched-layouts-v1",
                "company": design["company_vendor"],
                "providers": bundling,
            },
        )
    output = out / f"{stage}_report.md"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, delete=False) as stream:
        stream.write("\n".join(lines) + "\n")
    Path(stream.name).replace(output)
