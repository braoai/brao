"""Resolve one recorded buyer reply without exposing the report's blob layout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from brao.calibration.funnel_reader import QuestionGraph, read_answer, read_funnel
from brao.calibration.graybox_format import pair_turn, replies, side_field
from brao.calibration.order_funnel_query import OrderFunnel
from brao.calibration.rank_metrics import answer_hit
from brao.calibration.scenario_funnel import ScenarioFunnel
from brao.errors import ConfigError

Record = dict[str, Any]


def with_review_history(data: Record, reply: Record, key: str | None = None) -> Record:
    """Keep the original extractor evidence alongside each human decision."""
    history = [
        {
            "reviewer": review["reviewer"],
            "reviewed_at": review["reviewed_at"],
            **{k: row[k] for k in ("labels", "quote", "note", "before", "after")},
        }
        for review in data.get("answer_reviews", [])
        for row in review["items"]
        if row["run_key"] == (key or reply.get("run_key"))
    ]
    return {**reply, "answer_reviews": history} if history else reply


def _answer(
    reply: Record,
    text: str | None,
    cutoffs: list[int],
    sources: list[str],
    **selection: Any,
) -> Record:
    # Paired reports can preserve a known Hits@k without an exact position.
    hits = {}
    for k in cutoffs:
        metric = f"hits@{k}"
        hits[metric] = reply[metric] if metric in reply else answer_hit(reply, k)
    return {
        **selection,
        "run_key": reply.get("run_key"),
        "text": text,
        "text_available": bool(text),
        "mentioned": reply.get("mentioned"),
        "recommended": reply.get("recommended"),
        "rank": reply.get("rank"),
        **{
            k: reply[k]
            for k in ("rank_bounds", "rank_issue", "reviewed_metrics")
            if reply.get(k) is not None
        },
        **hits,
        "sources": list(dict.fromkeys(url for url in sources if url)),
        "status": reply.get("status") or ("done" if text else "unavailable"),
        "error": reply.get("error"),
    }


def find_pair(data: Record, pair: int) -> Record:
    # Pair numbers come from the original study and can have gaps.
    row: Record | None = next((r for r in data["dialogues"] if r["pair"] == pair), None)
    if row is None:
        raise ConfigError("choose a recorded --pair ID from report compare --dialogue-ids")
    return row


def paired_reply(data: Record, step: Record, side: str) -> Record | None:
    reply = replies(step).get(side)
    if not reply:
        return None
    if side == "blackbox":
        urls = list(step.get("native_urls", []))
    else:
        # OpenAI replays shared sources. Claude can request different pages on each side.
        field = side_field(data)
        urls = list(reply.get("search_sources", []))
        if step.get("replay_mode") == "native_results":
            urls.extend(step["native_urls"])
        urls.extend(
            page["url"]
            for page in step.get("sources", [])
            if page.get(field) in (None, side) and page.get("url")
        )
    return _answer(
        reply,
        data["texts"].get(reply.get("answer_blob")),
        data["graybox"].get("hits_at", []),
        urls,
        **{k: reply[k] for k in ("recovered_extraction", "retry_extraction") if reply.get(k)},
    )


def _paired(data: Record, pair: int, turn: str, arm: str | None, box: str | None) -> Record:
    field = side_field(data)
    if field == "box":
        if arm is not None or box not in ("blackbox", "graybox"):
            raise ConfigError("Agreement uses --box blackbox or --box graybox. --arm is for A/B.")
        side = box
    else:
        if box is not None or arm not in ("a", "b"):
            raise ConfigError("A/B uses --arm a or --arm b. --box is for Agreement.")
        side = arm
    row = find_pair(data, pair)
    step = pair_turn(row, turn)
    if step is None or not (reply := paired_reply(data, step, side)):
        hint = " Use --turn final for the closing question." if turn != "final" else ""
        raise ConfigError(f"no saved {side} reply for pair {pair} at turn {turn}.{hint}")
    return {
        "scenario": row.get("scenario") or data["graybox"]["design"]["scenario"],
        "pair": pair,
        **({"source_dialogue": row["source_dialogue"]} if "source_dialogue" in row else {}),
        field: side,
        "turn": step["turn"],
        "final": step["turn"] == row.get("final_turn"),
        "modules": step.get("modules", []),
        "question": step.get("question"),
        **(
            {"tool_attempts": replies(step)[side]["tool_attempts"]}
            if "tool_attempts" in replies(step)[side]
            else {}
        ),
        **(
            {
                "page_reads": [
                    {
                        k: page[k]
                        for k in (
                            "url",
                            "status",
                            "requested",
                            "returned",
                            "program_id",
                            "program_result",
                            "processing_error",
                            "output_status",
                        )
                        if k in page
                    }
                    for page in step.get("sources", [])
                    if page.get(field) == side
                ]
            }
            if any(p.get(field) == side and p.get("caller") for p in step.get("sources", []))
            else {}
        ),
        **reply,
    }


def _dialogue(
    source: Path, report: ScenarioFunnel | OrderFunnel, dialogue: int, turn: str
) -> Record:
    row = next((r for r in report.rows if r["id"] == dialogue), None)
    if row is None:
        raise ConfigError("choose a recorded --dialogue ID from report replies")
    if isinstance(report, ScenarioFunnel):
        reply = report.answer_at(row, turn)
        if not reply:
            raise ConfigError(f"no saved reply for dialogue {dialogue} at turn {turn}")
        text = report.data["texts"].get(reply.get("answer_blob"))
        number = len(row["turns"]) if turn == "final" else int(turn)
        final = reply is report.answer_at(row, "final")
        modules = reply.get("modules", [])
        question = reply["prompt"]
        selection = {"scenario": row["scenario"]}
    else:
        receipt = report.receipt(row, report.step(turn))
        number = receipt["source_turn"]
        if (
            not number
            or not receipt["run_key"]
            or (turn != "final" and not receipt["answered_at_turn"])
        ):
            raise ConfigError(f"no saved reply for dialogue {dialogue} at turn {turn}")
        # A stopped dialogue can reuse an earlier answer for its final decision.
        final = number == row["turns"][-1].get("sourceTurn")
        question, modules = receipt["buyer_question"], receipt["modules"]
        reply = {
            k: receipt.get(k)
            for k in (
                "run_key",
                "mentioned",
                "recommended",
                "rank",
                "rank_bounds",
                "rank_issue",
                "reviewed_metrics",
            )
        }
        text = read_answer(source, receipt["run_key"], report)["text"]
        selection = {"order": receipt["order"]}
    web = report.data["web"].get(reply["run_key"]) or {}
    urls = [s.get("url") for s in web.get("sources", [])]
    urls.extend(
        a.get("url")
        for a in web.get("actions", [])
        if a.get("kind") in ("fetch", "open_page", "find_in_page")
    )
    return _answer(
        reply,
        text,
        list(report.hit_metrics.values()),
        urls,
        **selection,
        dialogue=dialogue,
        turn=number,
        final=final,
        modules=modules,
        question=question,
    )


def selected_answer(
    source: Path,
    dialogue: int | None,
    pair: int | None,
    turn: str,
    arm: str | None,
    box: str | None,
) -> Record:
    if (dialogue is None) == (pair is None):
        raise ConfigError("provide a run key, --dialogue ID or --pair ID")
    if turn != "final" and not (turn.isdecimal() and turn[0] != "0"):
        raise ConfigError("choose a positive --turn number or final")
    report = read_funnel(source)
    if pair is not None:
        if not isinstance(report, QuestionGraph) or not report.data.get("graybox"):
            raise ConfigError("--pair requires a graybox Agreement or A/B report")
        return with_review_history(report.data, _paired(report.data, pair, turn, arm, box))
    if arm is not None or box is not None:
        raise ConfigError("--arm and --box require --pair")
    if isinstance(report, QuestionGraph):
        raise ConfigError(
            "--dialogue requires Scenarios or Enumerate. "
            "Use --pair for paired reports or a run key for a question graph."
        )
    assert dialogue is not None
    return with_review_history(report.data, _dialogue(source, report, dialogue, turn))
