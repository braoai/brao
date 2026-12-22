"""Observed buyer-question prefixes, with the same evidence for HTML and CLI queries."""

import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from brao.answer.markdown import render_reply
from brao.answer.mentions import mention_history
from brao.calibration.agreement_report import tree_agreement_snapshot
from brao.calibration.buyer_web import SIGNALS, visible_web_summary, web_counts, web_signal_labels
from brao.calibration.comparison_view import publish_comparison
from brao.calibration.funnel_intervals import binary_interval_pct
from brao.calibration.graybox_format import normalize_paired_report
from brao.calibration.levels import error_probability
from brao.calibration.rank_metrics import answer_hit, shortlist_recommended
from brao.calibration.report_folder import publish_entry, publish_report, write_text
from brao.config.base import DEFAULT_CONFIDENCE
from brao.config.calibration import DEFAULT_HITS_AT
from brao.storage.blobs import BlobStore

GRAPH_SCHEMA = "brao.question-graph.v1"


def question_rows(design: dict[str, Any], point: dict[str, Any], arm: str) -> list[dict[str, Any]]:
    rows = {
        f"{r['brief']}/{r['scenario']}/{r['turn']}": r
        for r in point["funnel"]
        if r["harness"] == arm
    }
    # The collection tree shares exact question prefixes only inside a brief. Alias IDs
    # in the funnel can point to the same paid reply in either buyer mode.
    prefixes: dict[tuple[str, ...], str] = {}
    aliases = {}
    nodes: dict[str, dict[str, Any]] = {}
    for path in design["dialogues"].values():
        prefix: tuple[str, ...] = (path[0]["id"].split("/")[0],)
        parent = None
        for turn, message in enumerate(path, 1):
            key, prompt = message["id"], message["text"]
            row = rows[key]
            if "comparison_question" in rows[path[-1]["id"]]:
                prefix += ("mentioned-final" if row["decision"] else "mentioned-disclosure",)
            prefix += ("shared" if message.get("shared_step") else "adaptive", prompt)
            canonical = prefixes.setdefault(prefix, key)
            aliases[key] = canonical
            if canonical not in nodes:
                parts = design.get("briefs", {}).get(prefix[0], {}).get("parts") or {}
                last_topic = (
                    row["decision"]
                    and parts.get("decision") == ""
                    and not (row.get("competitor") or "comparison_question" in row)
                )
                role = (
                    "Choice from this conversation"
                    if "comparison_question" in row
                    else "Direct comparison"
                    if row.get("competitor")
                    else "Full brief"
                    if turn == 1 and row["decision"] and not last_topic
                    else "Open decision"
                    if row["decision"] and not last_topic
                    else "Opening"
                    if turn == 1
                    else "Product question"
                )
                nodes[canonical] = {
                    "id": canonical,
                    "parent": parent,
                    "brief": prefix[0],
                    "turn": turn,
                    "prompt": row.get("comparison_question", prompt),
                    "role": role,
                    "company_named": row["company_named_by_buyer"],
                }
                if row["decision"] and "comparison_question" not in row:
                    if last_topic:
                        nodes[canonical]["fixed_closing"] = "skipped"
                    else:
                        nodes[canonical]["fixed_closing"] = (
                            "named" if row.get("competitor") else "open"
                        )
            parent = canonical

    adaptive = design.get("modes", {}).get(arm) == "adaptive"
    routing = {
        (r["parent_reply"], candidate): r
        for r in point.get("routing", [])
        if r["arm"] == arm
        for candidate in r.get("suitable") or {}
    }
    coverage = {
        (r["node"], r["repeat"]): r for r in point.get("branch_coverage", []) if r["arm"] == arm
    }
    replies: dict[str, dict[str, Any]] = {n: {} for n in nodes}
    edges: dict[str, dict[str, Any]] = {n: {} for n in nodes}
    for path in design["dialogues"].values():
        prior: list[dict[str, Any]] = []
        seen: dict[int, bool | None] = {}
        for message in path:
            key = message["id"]
            node = aliases[key]
            answers = rows[key]["answers"]
            by_repeat = {a["repeat"]: a for a in answers}
            visible_history = {}
            for idx, answer in by_repeat.items():
                earlier = seen.get(idx, False if nodes[node]["turn"] == 1 else None)
                first, visible_history[idx] = mention_history(earlier, answer["mentioned"])
                replies[node][answer["run_key"]] = {**answer, "first_mention": first}
            receipt_key = node if adaptive and "list_order" not in design else key
            bypassed = [
                a
                for a in prior
                if coverage.get((receipt_key, a["repeat"]), {}).get("status") == "skipped"
            ]
            for a in bypassed:
                visible_history[a["repeat"]] = seen.get(a["repeat"])
            seen = visible_history
            for origin in prior:
                parent_run = origin["run_key"]
                if parent_run in edges[node]:
                    continue
                repeat = origin["repeat"]
                reply = by_repeat.get(repeat)
                decision = routing.get((parent_run, receipt_key), {})
                suitable = (decision.get("suitable") or {}).get(receipt_key)
                admission = (
                    "fixed"
                    if not adaptive or message.get("shared_step")
                    else {True: "admitted", False: "skipped", None: "unknown"}[suitable]
                )
                observation = coverage.get((receipt_key, repeat), {})
                status = observation.get("status")
                if status == "candidate_evidence_unknown":
                    admission = "unknown"
                stopped = (observation.get("ending") or {}).get("kind") == "stop"
                if stopped:
                    admission = "skipped"
                attempted = (
                    (status in ("answered", "missing_or_failed"))
                    if status
                    else (True if reply else None)
                )
                edges[node][parent_run] = {
                    "round": repeat + 1,
                    "parent_run": parent_run,
                    "parent_blob": origin["answer_blob"],
                    "admission": admission,
                    "reason": (
                        "Comparison conditions unmet. The dialogue ended on the previous reply."
                        if stopped
                        else "Comparison evidence from earlier replies is incomplete."
                        if status == "candidate_evidence_unknown"
                        else (decision.get("reasons") or {}).get(receipt_key)
                    ),
                    "attempted": attempted,
                    "answered": reply is not None,
                    **({"ending": observation["ending"]} if observation.get("ending") else {}),
                    "run_key": reply["run_key"] if reply else observation.get("run_key"),
                }
            prior = [*answers, *bypassed]
    for key, record in nodes.items():
        evidence = list(replies[key].values())
        transitions = list(edges[key].values())
        record.update(
            answered=len(evidence),
            mentions=sum(a["mentioned"] is True for a in evidence),
            first_mentions=sum(a["first_mention"] is True for a in evidence),
            valid=sum(a["extracted"] for a in evidence),
            recommendations=sum(shortlist_recommended(a) is True for a in evidence),
            ranks=dict(
                sorted(Counter(a["rank"] for a in evidence if a["rank"] is not None).items())
            ),
            available=len(transitions),
            answered_transitions=sum(e["answered"] for e in transitions),
            admitted=sum(e["admission"] in ("admitted", "fixed") for e in transitions),
            skipped=sum(e["admission"] == "skipped" for e in transitions),
            unknown_decisions=sum(e["admission"] == "unknown" for e in transitions),
            attempted=sum(e["attempted"] is True for e in transitions),
            unknown_attempts=sum(e["attempted"] is None for e in transitions),
            answers=evidence,
            transitions=transitions,
        )
    return list(nodes.values())


def write_control_graph(out: Path, company: str, control: dict[str, Any], blobs: BlobStore) -> None:
    design = control["design"]
    dialogues = {key: [{"id": key, "text": text}] for key, text in design["briefs"].items()}
    providers: dict[str, Any] = {}
    summary = []
    for name in design["providers"]:
        rows = []
        for group in control["groups"]:
            if group["provider"] != name:
                continue
            key = f"{group['brief']}/control/1"
            rows.append(
                {
                    "brief": group["brief"],
                    "scenario": "control",
                    "turn": 1,
                    "decision": True,
                    "prompt": design["briefs"][key],
                    "company_named_by_buyer": group["company_named_by_buyer"],
                    "harness": "bb",
                    "answers": [
                        {**a, "extracted": a["status"] == "valid"}
                        for a in group["answers"]
                        if a["answer_blob"]
                    ],
                }
            )
            summary.append(
                {
                    "brief": group["brief"],
                    "provider": name,
                    "arm": "bb",
                    "scope": "Full brief",
                    "replies": group["answered"],
                    "counts": group["web_counts"],
                }
            )
        complete = all(len(row["answers"]) == design["repeats"] for row in rows)
        providers[name] = {
            "status": "complete" if complete else "partial",
            "last_complete" if complete else "incomplete": {
                "rounds": design["repeats"],
                "funnel": rows,
            },
        }
    write_graph(
        out,
        "control",
        company,
        {
            "plan": {
                "design": {
                    "dialogues": dialogues,
                    "confidence": DEFAULT_CONFIDENCE,
                    "mention_method": design["mention_method"],
                    "mention_protocol_sha256": design.get("mention_protocol_sha256"),
                }
            },
            "providers": providers,
            "models": control.get("models", {}),
            "hits_at": control.get("hits_at", DEFAULT_HITS_AT),
            "web_evidence": control["web_evidence"],
            "web_summary": summary,
        },
        blobs,
    )


def write_graph(
    out: Path,
    stage: str,
    company: str,
    report: dict[str, Any],
    blobs: BlobStore,
    *,
    groups: list[dict[str, Any]] | None = None,
) -> bool:
    design = report["plan"]["design"]
    if groups is None:
        groups = graph_groups(report)
    agreement = tree_agreement_snapshot(report)
    rendered = render_groups(
        out,
        stage,
        company,
        groups,
        report.get("web_evidence", {}),
        report.get("web_summary", []),
        design["confidence"],
        blobs,
        mention_method=design["mention_method"],
        mention_protocol_sha256=design.get("mention_protocol_sha256"),
        agreement=agreement,
    )
    if rendered and (design.get("collection") == "agreement" or stage == "agreement"):
        publish_entry(out / stage, "agreement", "whitebox")
    return rendered


def graph_groups(report: dict[str, Any]) -> list[dict[str, Any]]:
    design = report["plan"]["design"]
    if not design.get("dialogues"):
        return []
    groups = []
    for provider, state in report["providers"].items():
        observed = state.get("last_observed") or state.get("last_complete") or {}
        partial = state.get("incomplete") or {}
        point = partial if partial.get("rounds", 0) > observed.get("rounds", 0) else observed
        if not point or not point.get("funnel"):
            continue
        for arm in dict.fromkeys(r["harness"] for r in point["funnel"]):
            meta = {
                "hits_at": list(report.get("hits_at", DEFAULT_HITS_AT)),
                "provider": provider,
                "model": report.get("models", {}).get(provider),
                "arm": arm,
                "status": state["status"],
                "rounds": point["rounds"],
                "partial": point is partial,
                "box": design.get("boxes", {}).get(arm, arm),
                "buyer_mode": design.get("modes", {}).get(arm),
            }
            nodes = question_rows(design, point, arm)
            for node in nodes:
                key = node["id"]
                if key not in report.get("question_modules", {}):
                    continue
                node["modules"] = report["question_modules"][key]
                fallback = report.get("fallback_modules", {}).get(key)
                if fallback:
                    node["fallback_modules"] = fallback
                    node["fallback_label"] = report.get("fallback_labels", {}).get(key)
                for answer in node["answers"]:
                    opened = (answer.get("ending") or {}).get("kind") == "open"
                    answer["modules"] = fallback if fallback and opened else node["modules"]
            groups.append({**meta, "nodes": nodes})
    return groups


def render_groups(
    out: Path,
    stage: str,
    company: str,
    groups: list[dict[str, Any]],
    web: dict[str, Any],
    summary: list[dict[str, Any]],
    confidence: float,
    blobs: BlobStore,
    *,
    mention_method: str,
    mention_protocol_sha256: str | None = None,
    page_test: dict[str, Any] | None = None,
    agreement: dict[str, Any] | None = None,
) -> bool:
    if not groups and agreement is None:
        return False
    snapshot = graph_snapshot(
        stage,
        company,
        groups,
        web,
        summary,
        confidence,
        blobs.available_text,
        mention_method=mention_method,
        mention_protocol_sha256=mention_protocol_sha256,
    )
    snapshot["control_graph"] = (out / "control" / "report.json").is_file()
    if agreement is not None:
        snapshot["agreement"] = agreement
    if page_test is not None:
        snapshot["page_test"] = page_test
    if stage == "control":
        snapshot["study_stage"] = next(
            (s for s in ("agreement", "smoke") if (out / s / "report.json").is_file()), None
        )
    out.mkdir(parents=True, exist_ok=True)
    records = (
        json.dumps(
            {
                **{k: v for k, v in group.items() if k != "nodes"},
                "mention_method": mention_method,
                **node,
                "web_evidence": {
                    r["run_key"]: web[r["run_key"]] for r in node["answers"] if r["run_key"] in web
                },
            },
            ensure_ascii=False,
        )
        for group in groups
        for node in group["nodes"]
    )
    write_text(out / f"{stage}_dialogues.jsonl", "\n".join(records) + "\n")
    write_graph_report(out / stage, snapshot)
    return True


def visibility_counts(node: dict[str, Any], cutoffs: list[int], level: float | None) -> None:
    replies = node["answers"]
    node["visibility_counts"] = {}
    recommendations = [shortlist_recommended(r) for r in replies]
    events = {
        "Mentioned": [r["mentioned"] for r in replies],
        "Recommended": recommendations,
    }
    for k in cutoffs:
        events[f"Hits@{k}"] = [answer_hit(reply, k) for reply in replies]
    for name, outcomes in events.items():
        yes, unknown = outcomes.count(True), outcomes.count(None)
        known = len(outcomes) - unknown
        counts: dict[str, Any] = {"yes": yes, "known": known, "unknown": unknown}
        if known and level is not None:
            counts["interval_pct"] = binary_interval_pct(yes, known, error_probability(level))
        node["visibility_counts"][name] = counts


def graph_snapshot(
    stage: str,
    company: str,
    groups: list[dict[str, Any]],
    web: dict[str, Any],
    summary: list[dict[str, Any]],
    confidence: float,
    load_text: Callable[[str], str | None],
    *,
    mention_method: str,
    mention_protocol_sha256: str | None = None,
) -> dict[str, Any]:
    texts: dict[str, str | None] = {}
    for group in groups:
        signals = web_signal_labels(group["provider"], group["box"])
        group["web_metrics"] = signals
        cutoffs = group.setdefault("hits_at", list(DEFAULT_HITS_AT))
        for node in group["nodes"]:
            replies = node["answers"]
            if replies:
                naming = {r.get("company_named_by_buyer", node["company_named"]) for r in replies}
                node["company_named"] = naming.pop() if len(naming) == 1 else None
            unique_rounds = len({r["repeat"] for r in replies}) == len(replies)
            level = (
                confidence
                if unique_rounds and not group["partial"] and not group.get("scope")
                else None
            )
            counts_by_signal = web_counts((r["run_key"] for r in replies), web, level)
            node["web_counts"] = {key: counts_by_signal[key] for key in signals}
            visibility_counts(node, cutoffs, level)
            for reply in node["answers"]:
                sha = reply["answer_blob"]
                if sha and re.fullmatch("[0-9a-f]{64}", sha) and sha not in texts:
                    texts[sha] = load_text(sha)
    return {
        "schema": GRAPH_SCHEMA,
        "company": company,
        "stage": stage,
        "mention_method": mention_method,
        "mention_protocol_sha256": mention_protocol_sha256,
        "groups": groups,
        "texts": texts,
        "web": web,
        "signals": {
            key: label
            for key, label in SIGNALS.items()
            if any(key in g["web_metrics"] for g in groups)
        },
        "confidence": confidence,
        "summary": visible_web_summary(summary, groups),
        "control_graph": False,
        "study_stage": None,
    }


def write_graph_report(directory: Path, snapshot: dict[str, Any]) -> None:
    root = Path(__file__).parent
    if "graybox" in snapshot:
        normalize_paired_report(snapshot)
        # Source excerpts stay verbatim. Only buyer-facing replies use the Markdown renderer.
        replies = {
            reply["answer_blob"]
            for group in snapshot["groups"]
            for node in group["nodes"]
            for reply in node["answers"]
            if reply.get("answer_blob")
        }
        html = {
            key: render_reply(snapshot["texts"][key])
            for key in replies
            if snapshot["texts"].get(key)
        }
        publish_comparison(directory, {**snapshot, "reply_html": html}, "graybox")
        return
    html = {sha: render_reply(text) for sha, text in snapshot["texts"].items() if text}
    document = {**snapshot, "reply_html": html}
    if "agreement" in snapshot:
        template = (root / "agreement_funnel.html").read_text(encoding="utf-8")
        style = (root / "comparison_funnel.css").read_text(encoding="utf-8")
        template = template.replace("{{FUNNEL_STYLE}}", style).replace(
            "{{AGREEMENT_VIEW}}", (root / "agreement_funnel.js").read_text(encoding="utf-8")
        )
    else:
        template = (root / "funnel_graph.html").read_text(encoding="utf-8")
    template = template.replace(
        "{{PRODUCT_GRADES}}", (root / "product_grades.js").read_text(encoding="utf-8")
    )
    publish_report(directory, template, document)
