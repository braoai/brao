"""Audit the recorded extractor output, independent of the current entity registry."""

from collections import Counter
from collections.abc import Iterator
from typing import Any

from brao.calibration.funnel_reader import QuestionGraph
from brao.calibration.graybox_format import side_field
from brao.calibration.order_funnel_query import OrderFunnel
from brao.calibration.scenario_funnel import ScenarioFunnel

Report = QuestionGraph | OrderFunnel | ScenarioFunnel
Record = dict[str, Any]


def _replies(report: Report) -> Iterator[tuple[str, Record, Record]]:
    if isinstance(report, ScenarioFunnel):
        for row in report.rows:
            for i, step in enumerate(row["turns"], 1):
                if key := step.get("run_key"):
                    yield (
                        key,
                        step,
                        {"dialogue_id": row["id"], "scenario": row["scenario"], "turn": i},
                    )
    elif isinstance(report, OrderFunnel):
        answers = report.data["answers"]
        for row in [*report.rows, *report.data.get("extra_routing", [])]:
            for i, step in enumerate(row.get("turns", []), 1):
                if (key := step.get("key")) and key in answers:
                    yield (
                        key,
                        answers[key],
                        {
                            "dialogue_id": row.get("id"),
                            "order": report.orders[row["order"]],
                            "turn": step.get("sourceTurn") or i,
                        },
                    )
        # A partial checkpoint can retain replies before it has a complete path.
        for key, answer in answers.items():
            yield key, answer, {}
    else:
        data = getattr(report, "data", {})
        field = side_field(data)
        for i, group in enumerate(report.groups):
            for node in group["nodes"]:
                for answer in node["answers"]:
                    if key := answer.get("run_key"):
                        yield (
                            key,
                            answer,
                            {
                                "group": i,
                                "node": node["id"],
                                field: group.get(field),
                                **(
                                    {"pair": answer["repeat"] + 1}
                                    if "graybox" in data and "repeat" in answer
                                    else {}
                                ),
                                "repeat": answer.get("repeat"),
                                "turn": node.get("turn"),
                            },
                        )


def _issue(key: str, where: Record, trace: Record) -> Record:
    return {
        **where,
        "run_key": key,
        "reason": trace.get("issue") or trace.get("rank_issue"),
        **({"rank_issue": trace["rank_issue"]} if trace.get("rank_issue") else {}),
        "name": trace.get("name"),
        "attributes": trace.get("attributes"),
        "candidate_ids": trace.get("candidate_ids", []),
        "match_method": trace.get("match_method"),
        "match_fields": trace.get("match_fields", []),
        "role": trace.get("role"),
        "rank": trace.get("rank"),
        "source": trace.get("source"),
        "quote": trace.get("quote") or None,
    }


def _page(items: list[Record], offset: int, limit: int | None) -> Record:
    return {
        "total": len(items),
        "by_reason": dict(Counter(item["reason"] for item in items)),
        "offset": offset,
        "next_offset": offset + limit if limit and offset + limit < len(items) else None,
        "items": items[offset : None if limit is None else offset + limit],
    }


def entity_issues(report: Report, offset: int = 0, limit: int | None = None) -> Record:
    # Each extraction row contributes once, even when the final answer is reused.
    seen: set[str] = set()
    items = []
    attempts = getattr(report, "data", {}).get("extraction_retries", {})
    retries = []
    unavailable = 0
    audited = 0
    fallback_matches = 0
    for key, reply, where in _replies(report):
        if key in seen:
            continue
        seen.add(key)
        # A successful repair can remove every current issue. Keep historical
        # failures queryable without counting them against the active grades.
        for retry in attempts.get(key, []):
            unavailable += int(bool(retry.get("entities_missing")))
            for trace in retry.get("entities", []):
                retries.append(
                    {
                        **_issue(key, where, trace),
                        "retry_run_key": retry["retry_run_key"],
                        "origin": retry.get("origin", "retry"),
                        "attempt": retry["attempt"],
                    }
                )
        evidence = reply.get("mention_evidence") or {}
        if "entities" not in evidence:
            continue
        audited += 1
        for trace in evidence["entities"]:
            if (
                trace.get("match_method") == "fallback"
                and trace.get("id")
                and not trace.get("issue")
            ):
                fallback_matches += 1
            if trace.get("issue") or trace.get("rank_issue"):
                items.append(_issue(key, where, trace))
    return {
        **_page(items, offset, limit),
        "replies": len(seen),
        "fallback_matches": fallback_matches,
        "replies_with_entity_evidence": audited,
        "replies_without_entity_evidence": len(seen) - audited,
        "retry_issues": {**_page(retries, offset, limit), "unavailable_attempts": unavailable},
    }
