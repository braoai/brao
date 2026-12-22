"""Render web evidence along the question paths actually visited in each saved dialogue."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from sqlalchemy import Connection

from brao.answer.mentions import mention_history
from brao.calibration.agreement_report import (
    agreement_checkpoint_id,
    agreement_snapshot,
    collection_diagnostics,
)
from brao.calibration.buyer_web import read_web_evidence, web_counts
from brao.calibration.funnel_graph import render_groups
from brao.calibration.mention_review import reviewed_observation
from brao.calibration.order_catalog import OrderCatalog
from brao.calibration.rank_metrics import grade_details, shortlist_recommended
from brao.category.dialogues import question_metadata
from brao.category.scenario_policy import CLOSING
from brao.config.hashing import canonical_json, sha256_hex
from brao.storage.blobs import BlobStore
from brao.vendors.match import VendorMatcher

Json = dict[str, Any]


def _paths(report: Json) -> Iterator[tuple[str, str, str, int, Json]]:
    """Each view links a selected scenario or order to the original paid replies."""
    if "assignments" in report:
        for row in report["receipts"]:
            assignment = report["assignments"][row["repeat"]]
            yield assignment["scenario"], row["arm"], assignment["endpoint"], row["repeat"], row
        return
    d = report["design"]
    observed = {r["start"]: r for r in report["receipts"]}
    observed.update({r["start"]: r for r in report["recovery"]["receipts"]})
    labels = report["recovery"].get("mention_review", {})
    for start, row in sorted(observed.items()):
        if labels:
            row = reviewed_observation(row, labels)
        i = row["order"]
        order = tuple(d["orders"][i])
        for label in ("All orders", "All orders / " + " → ".join(order)):
            yield label, d["harness"], d["endpoints"][i], start, row


def dialogue_web(
    conn: Connection,
    blobs: BlobStore,
    report: Json,
    catalogs: Mapping[str, OrderCatalog],
    out: Path,
    stage: str,
    *,
    render: bool,
    prepare: Callable[[Json], None] | None = None,
) -> bool:
    d = report["design"]
    study = next(iter(catalogs.values())).tree.study
    report["hits_at"] = study.cal.report.hits_at
    provider = study.cal.provider(d["provider"])
    answer_model = report.get("model") or (provider.model if provider else None)
    matcher = VendorMatcher(study.pack.vendors)
    selections = list(_paths(report))
    receipts = [row for _, _, _, _, row in selections]
    if d.get("method") == "balanced-independent-orders-v1":
        receipts.extend(report["receipts"])
        # A named comparison can replace the reviewed final question for an individual start.
        # Save the static cues while the frozen registry is available to the publisher.
        report["buyer_first_named_turn_by_order"] = [
            next(
                (
                    turn
                    for turn, prompt in enumerate(d["reviewed_dialogues"][end], 1)
                    if d["company"] in matcher.mentions(prompt)
                ),
                None,
            )
            for end in d["endpoints"]
        ]
    answers = {
        t["run_key"]: t["answer_blob"] for r in receipts for t in r["turns"] if t["answered"]
    }
    evidence = read_web_evidence(conn, blobs, matcher, d["company"], answers)
    report["web_evidence"] = evidence
    paths: dict[tuple[str, str], dict[tuple[str, ...], Json]] = defaultdict(dict)
    by_turn: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    starts: dict[tuple[str, str], set[int]] = defaultdict(set)
    for scope, arm, endpoint, repeat, receipt in selections:
        starts[scope, arm].add(repeat)
        cat = catalogs[arm]
        nodes = paths[scope, arm]
        prefix: tuple[str, ...] = ()
        parent = None
        mentioned: bool | None = False
        named = False
        observed = {t["turn"]: t for t in receipt["turns"]}
        decisions = {
            (r["parent_reply"], r.get("candidate_turn")): r for r in receipt.get("routing", [])
        }
        skipped = set(receipt.get("skipped_turns", ()))
        previous: dict[str, Any] = {}
        routed = endpoint not in cat.tree.paths
        questions = [t["node"] for t in receipt["turns"]] if routed else cat.tree.paths[endpoint]
        for number, question in enumerate(questions, 1):
            turn = observed.get(number, {})
            if "assignments" in report and not turn.get("answered"):
                if number not in skipped:
                    _, mentioned = mention_history(mentioned, None)
                    previous = {}
                continue
            ending = turn.get("ending") or {}
            if routed:
                # The same slot can hold different questions after earlier answers.
                prompt = turn["prompt"]
                brief = scope.removeprefix("scenario:").partition("/")[0]
                final = turn["topic"] == CLOSING
                named = turn["company_named_by_buyer"]
            else:
                buyer = cat.tree.study.buyer_turns[question]
                brief, final = buyer.brief, buyer.final
                prompt = (
                    buyer.mentioned_comparison.question
                    if final and buyer.mentioned_comparison
                    else buyer.text
                )
                named |= number not in skipped and (
                    bool(buyer.competitor)
                    or d["company"] in matcher.mentions(buyer.text)
                    or ending.get("kind") == "named"
                )
            prefix += (prompt,)
            modules = turn.get("modules", []) if routed else list(buyer.modules)
            fallback = [] if routed else list(buyer.fallback_modules)
            if prefix not in nodes:
                nodes[prefix] = {
                    "id": f"{endpoint}/{sha256_hex(canonical_json(prefix))[:16]}"
                    if routed
                    else f"{endpoint}/{number}",
                    "brief": brief,
                    "turn": number,
                    "parent": parent,
                    "prompt": prompt,
                    "modules": modules,
                    **({"fallback_modules": fallback} if fallback else {}),
                    "role": "Decision" if final else "Buyer question",
                    "company_named": None if ending else named,
                    "answers": {},
                    "scope": scope,
                }
            node = nodes[prefix]
            parent = node["id"]
            if (routed or d.get("method") == "balanced-independent-orders-v1") and previous.get(
                "answered"
            ):
                parent_run = previous["run_key"]
                decision = decisions.get(
                    (parent_run, number), decisions.get((parent_run, None), {})
                )
                candidate = decision.get("choice") if routed else question
                suitable: bool | None
                if routed:
                    selector = decision.get("selector")
                    suitable = candidate in decision.get("eligible", [])
                    fixed = selector is None or candidate not in decision.get("reasons", {})
                else:
                    selector = decision.get("run_key")
                    suitable = (decision.get("suitable") or {}).get(question)
                    fixed = cat.mode == "scripted" or buyer.shared_step
                    if fixed:
                        selector = None
                node.setdefault("transitions", []).append(
                    {
                        "round": repeat + 1,
                        "dialogue_id": repeat,
                        "parent_run": previous["run_key"],
                        "parent_blob": previous.get("answer_blob"),
                        "admission": "fixed"
                        if fixed
                        else {True: "admitted", False: "skipped", None: "unknown"}[suitable],
                        "reason": (decision.get("reasons") or {}).get(candidate),
                        "selector_run": selector,
                        "run_key": turn.get("run_key"),
                        "answered": bool(turn.get("answered")),
                        "answered_in_last_reply": (
                            decision.get("answered_in_last_reply") or {}
                        ).get(question),
                    }
                )
            if number in skipped:
                continue
            previous = turn
            if not turn.get("answered"):
                _, mentioned = mention_history(mentioned, None)
                continue
            if d.get("kind") == "agreement":
                turn.setdefault("closing", final)
                turn.setdefault("prompt", ending.get("question") or prompt)
            key = turn["run_key"]
            first, mentioned = mention_history(mentioned, turn["mention"])
            node["answers"][key] = {
                "modules": fallback if fallback and ending.get("kind") == "open" else modules,
                "repeat": repeat,
                "run_key": key,
                "answer_blob": turn["answer_blob"],
                "mentioned": turn["mention"],
                "rank": turn["rank"],
                "recommended": shortlist_recommended(turn),
                **grade_details(turn),
                "extracted": turn["extracted"],
                "first_mention": first,
                **(
                    {"mention_evidence": turn["mention_evidence"]}
                    if "mention_evidence" in turn
                    else {}
                ),
                "company_named_by_buyer": named,
                **({"ending": ending} if ending else {}),
            }
            by_turn[scope, arm, turn["turn"]].add(key)
    summary, groups = [], []
    for (scope, arm), nodes in paths.items():
        keys: set[str] = set()
        for n in nodes.values():
            replies = list(n["answers"].values())
            keys.update(n["answers"])
            n.update(
                answers=replies,
                answered=len(replies),
                valid=sum(a["extracted"] for a in replies),
                mentions=sum(a["mentioned"] is True for a in replies),
                recommendations=sum(shortlist_recommended(a) is True for a in replies),
                first_mentions=sum(a["first_mention"] is True for a in replies),
                ranks=dict(Counter(a["rank"] for a in replies if a["rank"] is not None)),
            )
        saved_funnel = report.get("observed_funnel", {}).get(scope, {}).get(arm, {})
        for turn in saved_funnel.get("turns", []):
            turn["web_counts"] = web_counts(by_turn[scope, arm, turn["turn"]], evidence)
        summary.append(
            {
                "brief": d.get("brief") or scope.removeprefix("scenario:").partition("/")[0],
                "provider": d["provider"],
                "arm": arm,
                "scope": scope,
                "replies": len(keys),
                "counts": web_counts(keys, evidence),
            }
        )
        groups.append(
            {
                "provider": d["provider"],
                "model": answer_model,
                "arm": arm,
                "box": catalogs[arm].box,
                "hits_at": report["hits_at"],
                "scope": scope,
                "rounds": saved_funnel.get("saved", len(starts[scope, arm])),
                "status": report["status"],
                "partial": False,
                "nodes": list(nodes.values()),
            }
        )
    report["web_summary"] = summary
    if render and d.get("method") == "balanced-independent-orders-v1":
        from brao.calibration.extraction_audit import attach_retry_issues
        from brao.calibration.order_report import publish_order_funnel

        # Both collection and answers recover publish through this path.
        attach_retry_issues(report, conn, blobs, study.cal.experiment.name, answers)
        turns = catalogs[d["harness"]].tree.study.buyer_turns
        report.update(question_metadata(turns))
        report["routing_questions"] = {
            key: turns[key].text
            for row in [*report["receipts"], *report["recovery"]["receipts"]]
            for decision in row.get("routing", [])
            for key in decision.get("suitable") or {}
            if key in turns
        }
        company = next(v.name for v in matcher.registry.vendors if v.id == d["company"])
        publish_order_funnel(out, stage, company, report, groups, blobs, prepare)
        return True
    agreement = None
    if d.get("kind") == "agreement":
        started, issues = collection_diagnostics(
            conn,
            study.cal.experiment.name,
            {arm: cat.stage for arm, cat in catalogs.items()},
            d["provider"],
            blobs,
            set(evidence),
        )
        report["agreement_collection"] = {"started_repeats": sorted(started), "issues": issues}
        agreement = agreement_snapshot(report, evidence, issues=issues, started=started)
        if provider:
            agreement["native_request"] = {"model": provider.model, "reasoning": provider.reasoning}
        agreement["checkpoint_id"] = agreement_checkpoint_id(report)
        report["agreement_diagnostics"] = {
            k: v["errors"] for k, v in agreement["scenarios"].items()
        }
    if (groups or agreement) and render:
        company = next(v.name for v in matcher.registry.vendors if v.id == d["company"])
        level = 100 * (1 - d["contrast_alpha"])
        return render_groups(
            out,
            stage,
            company,
            groups,
            evidence,
            summary,
            level,
            blobs,
            mention_method=d.get("mention_method", "aliases"),
            mention_protocol_sha256=d.get("mention_protocol_sha256"),
            agreement=agreement,
            page_test={
                **(
                    {"primary_result": report["primary_result"]}
                    if "primary_result" in report
                    else {}
                ),
                "hypothesis_id": d["page"]["hypothesis_id"],
                "hypothesis": d["page"]["hypothesis"],
                "pages": d["page"]["pages"],
                "coverage": report["page_coverage"],
                "contrasts": report["contrasts"],
            }
            if "page_coverage" in report
            else None,
        )
    return False
