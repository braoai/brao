"""Reconstruct the native buyer questions and ordered sources seen at each recorded turn."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import zip_longest
from pathlib import Path
from typing import Any

from brao.calibration.buyer_web import openai_web_call
from brao.calibration.funnel_reader import QuestionGraph, order_archive, read_funnel
from brao.calibration.order_funnel_query import OrderFunnel
from brao.calibration.rank_metrics import grade_details
from brao.calibration.scenario_funnel import ScenarioFunnel
from brao.category.scenario_policy import CLOSING
from brao.errors import ConfigError
from brao.web.urls import page_url

Json = dict[str, Any]


@dataclass(frozen=True)
class NativeTurn:
    number: int
    run_key: str
    question: str
    recommended: bool | None
    urls: tuple[str, ...]
    queries: tuple[str, ...]
    used_web: bool
    complete: bool
    text: str
    ending: Json | None = None
    modules: tuple[str, ...] = ()
    # None identifies archives without result capture. An empty tuple means the
    # provider returned no web actions, a materially different observation.
    web_search_calls: tuple[Json, ...] | None = None

    @property
    def closing(self) -> bool:
        return bool(self.ending or CLOSING in self.modules)

    def replayable(self) -> bool:
        # A recorded call can be replayed even if the provider omitted its
        # source list or returned a failure. Keep URL coverage unknown there.
        if self.web_search_calls is not None:
            return bool(self.web_search_calls) or (not self.used_web and self.complete)
        return self.complete


@dataclass(frozen=True)
class NativeDialogue:
    number: int
    turns: tuple[NativeTurn, ...]
    final: int | None
    pruned: bool = False
    scenario: str = ""
    source_number: int | None = None

    def native_issue(self, *, require_sources: bool = True) -> str | None:
        for i, t in enumerate(self.turns, 1):
            if t.number != i or (require_sources and not t.replayable()) or not t.question:
                return f"incomplete native question or web trace at turn {i}"
        if self.final is None and not self.pruned:
            return "native final answer unavailable"
        return None

    def frozen_input(self, *, include_actions: bool = True) -> Json:
        data = asdict(self)
        for turn in data["turns"]:
            if not include_actions or turn["web_search_calls"] is None:
                # Claude searches independently. URL-only traces have no action list.
                del turn["web_search_calls"]
        if not self.scenario:
            del data["scenario"], data["source_number"]
        if not self.pruned:
            # Preserve the input identity of previously collected ordinary dialogues.
            del data["pruned"]
        return data

    def replay_complete(self, record: Json, arm: str = "b") -> bool:
        if record.get("issue"):
            return False
        turns = record.get("turns", {})
        if self.pruned:
            return all(
                turns.get(str(turn.number), {}).get(arm, {}).get("answer_blob")
                for turn in self.turns
            )
        return bool(self.final and turns.get(str(self.final), {}).get(arm, {}).get("answer_blob"))


def native_turn(ref: Json, web: Json, texts: Json) -> NativeTurn:
    key = ref["run_key"]
    evidence = web.get(key, {})
    sources = evidence.get("sources", [])
    calls = evidence.get("search_calls", [])
    searched = evidence.get("signals", {}).get("searched")
    complete = evidence.get("complete", {}).get("sources") is True and searched is not None
    urls: dict[str, None] = {}
    queries: dict[str, None] = {}
    for call in calls:
        queries.update(dict.fromkeys(call.get("queries", [])))
        indices = call.get("source_indices")
        if not isinstance(indices, list) or call.get("status") != "completed":
            complete = False
            continue
        for index in indices:
            if type(index) is not int or not 0 <= index < len(sources):
                complete = False
                continue
            url = page_url(sources[index].get("url", ""))
            if url:
                urls[url] = None
            else:
                complete = False
    if searched and not calls:
        complete = False
    for source in sources:
        url = page_url(source.get("url", ""))
        if url:
            urls[url] = None
        else:
            complete = False
    opened = False
    for action in evidence.get("actions", []):
        if action.get("kind") in ("open_page", "find_in_page", "fetch"):
            opened = True
            url = page_url(action.get("url") or "")
            if url:
                urls[url] = None
            else:
                complete = False
    modules = (
        tuple(ref.get("modules") or str(ref.get("topic") or "").split("+"))
        if ref.get("modules") or ref.get("topic")
        else ()
    )
    if ref.get("closing") and not ref.get("ending") and CLOSING not in modules:
        modules = (*modules, CLOSING)
    recorded = evidence.get("web_search_calls")
    actions = None
    if "web_search_calls" in evidence:
        if not isinstance(recorded, list) or not all(isinstance(item, dict) for item in recorded):
            raise ConfigError(f"invalid OpenAI action trace for {key}")
        actions = tuple(openai_web_call(item) for item in recorded)
    return NativeTurn(
        ref["turn"],
        key,
        ref.get("question") or "",
        ref.get("events", {}).get("recommended"),
        tuple(urls),
        tuple(queries),
        bool(searched or opened or urls),
        complete,
        texts.get(ref.get("answer_blob") or "") or "",
        ref.get("ending"),
        modules,
        actions,
    )


def answer_link_evidence(web: Json) -> Json:
    return {
        "answer_links": web.get("answer_links", []),
        "complete": {"answer_links": bool(web.get("complete", {}).get("answer_links"))},
    }


def scenario_dialogue(
    number: int, row: Json, web: Json, texts: Json, scores: dict[str, Json]
) -> NativeDialogue:
    turns = []
    for i, t in enumerate(row["turns"], 1):
        scores[t["run_key"]] = {
            "mentioned": t.get("mentioned"),
            "rank": t.get("rank"),
            **grade_details(t),
            "web": web.get(t["run_key"], {}),
        }
        ref = {
            **t,
            "turn": i,
            "question": t["prompt"],
            "events": {"recommended": t.get("recommended")},
            "ending": t.get("ending") or (row.get("ending") if t.get("topic") == CLOSING else None),
        }
        turns.append(native_turn(ref, web, texts))
    stopped_before_opening = not turns and row.get("end_reason") in {"survey_stop", "scenario_stop"}
    return NativeDialogue(
        number,
        tuple(turns),
        row.get("outcome_turn"),
        pruned=stopped_before_opening or row.get("outcome") == "pruned",
    )


def native_dialogues(
    source: Path,
    scenario: str,
    company: str,
    display_name: str | None = None,
    *,
    report: QuestionGraph | OrderFunnel | ScenarioFunnel | None = None,
) -> tuple[str, list[NativeDialogue], Json, dict[str, Json]]:
    report = report or read_funnel(source)
    data = report.data
    if isinstance(report, OrderFunnel) and report.native_checkpoint and not data.get("texts"):
        # The checkpoint indexes replies by digest. Their portable companion holds the text.
        archived = order_archive(source, report)
        data["texts"] = archived.get("texts", {})
        data["web"] = {**archived.get("web", {}), **data.get("web", {})}
    identifiers = {company.casefold(), (display_name or company).casefold()}
    if not identifiers.intersection(
        str(value).casefold()
        for value in (data.get("company"), data.get("design", {}).get("company"))
    ):
        raise ConfigError("the native report and page hypothesis must refer to the same seller")
    name = scenario.removeprefix("scenario:")
    web, texts = data.get("web", {}), data.get("texts", {})
    rows = []
    # Reporting annotations can change without changing the frozen replay inputs.
    scores: dict[str, Json] = {}
    if isinstance(report, QuestionGraph) and (agreement := data.get("agreement")):
        matches = [
            key for key in agreement["scenarios"] if key == name or key.split("/", 1)[-1] == name
        ]
        if len(matches) != 1:
            raise ConfigError(
                "select one native --scenario from " + ", ".join(agreement["scenarios"])
            )
        name = matches[0]
        provider = agreement["scenarios"][name].get("provider", agreement["provider"])
        requested = dict(agreement.get("native_request", {}))
        answers = {
            a["run_key"]: (n["prompt"], a)
            for group in report.groups
            if group["box"] == "bb"
            for n in group["nodes"]
            for a in n["answers"]
        }
        for pair in agreement["scenarios"][name]["pairs"]:
            arm = pair["bb"]
            refs = arm["turns"]
            final = refs.get("final", {})
            by_number: dict[int, Json] = {}
            for ref in refs.values():
                if key := ref.get("run_key"):
                    prompt, answer = answers.get(key, (None, {}))
                    ending = answer.get("ending")
                    events = ref.get("events", {})
                    scores[key] = {
                        "web": web.get(key, {}),
                        "mentioned": events.get("mentioned", answer.get("mentioned")),
                        "rank": ref.get("rank", answer.get("rank")),
                        **grade_details(answer),
                        **grade_details(ref),
                        **{m: v for m, v in events.items() if m.startswith("hits@")},
                    }
                    previous = by_number.get(ref["turn"])
                    if previous is not None and previous["run_key"] != key:
                        raise ConfigError("conflicting native replies for one dialogue turn")
                    by_number[ref["turn"]] = {
                        **ref,
                        "question": ref.get("question") or (ending or {}).get("question") or prompt,
                        "ending": ending,
                    }
            turns = tuple(native_turn(r, web, texts) for _, r in sorted(by_number.items()))
            pruned = arm.get("outcome") == "pruned" and not final.get("run_key")
            if pruned:
                events = final.get("events", {})
                if final.get("turn") is not None or any(
                    value is True
                    for metric, value in events.items()
                    if metric == "recommended" or metric.startswith("hits@")
                ):
                    raise ConfigError("conflicting native outcome for a pruned final")
            rows.append(NativeDialogue(pair["pair"], turns, final.get("turn"), pruned=pruned))
    elif isinstance(report, OrderFunnel):
        if data["design"].get("harness") != "bb":
            raise ConfigError("graybox requires a native black-box report")
        requested = {key: data[key] for key in ("model", "reasoning") if key in data}
        provider = data["design"]["provider"]
        orders = [",".join(order) for order in report.orders]
        name = name.removeprefix("order:")
        if name not in orders:
            raise ConfigError(
                "use a complete assigned order for --scenario from " + ", ".join(orders)
            )
        order = orders.index(name)
        for row in report.selected_rows([order]):
            rows.append(order_dialogue(report, row, scores))
    elif isinstance(report, ScenarioFunnel):
        requested = {key: data[key] for key in ("model", "reasoning") if key in data}
        provider = report.design.get("provider")
        if report.design.get("harness") != "bb":
            raise ConfigError("graybox requires a native black-box report")
        if report.design.get("survey"):
            raise ConfigError("select an assigned native scenario for graybox")
        for row in report.select("scenario:" + name):
            rows.append(scenario_dialogue(row["id"] + 1, row, web, texts, scores))
    else:
        raise ConfigError("use a published native scenario report for graybox")
    if provider not in ("openai", "anthropic"):
        raise ConfigError("graybox supports native OpenAI and Anthropic reports")
    requested = {**requested, "provider": provider}
    if not rows:
        raise ConfigError("no assigned native dialogues for this scenario")
    rows.sort(key=lambda r: r.number)
    keys = [turn.run_key for row in rows for turn in row.turns]
    if len(set(keys)) != len(keys) or len({r.number for r in rows}) != len(rows):
        raise ConfigError(
            "graybox needs independent native dialogues without shared source replies"
        )
    return name, rows, requested, scores


def order_dialogue(report: OrderFunnel, row: Json, scores: dict[str, Json]) -> NativeDialogue:
    """Replay the actual transcript once, including a reused final answer only once."""
    data = report.data
    turns: list[NativeTurn] = []
    final = None
    by_source: dict[int, int] = {}
    for i, step in enumerate(row["turns"]):
        source = step.get("sourceTurn")
        if not step.get("answered") or source is None or source in by_source:
            continue
        key = step["key"]
        answer = data["answers"][key]
        scores[key] = {
            "mentioned": step.get("m"),
            "rank": answer.get("rank"),
            **grade_details(answer),
            "web": data["web"].get(key, {}),
        }
        closing = report.has_closing and source == report.final
        by_source[source] = len(turns) + 1
        turns.append(
            native_turn(
                {
                    "turn": len(turns) + 1,
                    "question": report.prompt(row, i),
                    "run_key": key,
                    "modules": step.get("modules") or report.modules[row["order"]][source - 1],
                    "events": {"recommended": step.get("r")},
                    "answer_blob": answer.get("blob"),
                    "closing": closing,
                    "ending": row.get("endingRecord") if closing else None,
                },
                data["web"],
                data["texts"],
            )
        )
    last = row["turns"][-1]
    if last.get("answered"):
        final = by_source.get(last.get("sourceTurn"))
    return NativeDialogue(
        row["id"] + 1,
        tuple(turns),
        final,
        pruned=last.get("status") == "skipped" and last.get("r") is False,
    )


def native_pool(
    source: Path,
    scenarios: str | list[str],
    company: str,
    display: str,
    report: QuestionGraph | OrderFunnel | ScenarioFunnel,
) -> tuple[list[str], list[NativeDialogue], Json, dict[str, Json]]:
    """Stable round-robin prefixes. Source pair IDs may be local to a scenario."""
    selectors = [scenarios] if isinstance(scenarios, str) else scenarios
    groups: dict[str, list[NativeDialogue]] = {}
    scores: dict[str, Json] = {}
    requested: Json = {}
    for selector in selectors:
        name, rows, model, annotations = native_dialogues(
            source, selector, company, display, report=report
        )
        if name in groups:
            raise ConfigError("duplicate --scenario assignment " + name)
        if requested and requested != model:
            raise ConfigError("pool scenarios must share a native model and provider")
        if scores.keys() & annotations.keys():
            raise ConfigError("pool scenarios must have independent native replies")
        groups[name] = rows
        requested = model
        scores.update(annotations)
    if not groups:
        raise ConfigError("select at least one --scenario")
    if len(groups) == 1:
        return list(groups), next(iter(groups.values())), requested, scores
    pooled: list[NativeDialogue] = []
    for batch in zip_longest(*groups.values()):
        for name, row in zip(groups, batch, strict=True):
            if row:
                pooled.append(
                    replace(
                        row,
                        scenario=name,
                        number=len(pooled) + 1,
                        source_number=row.number
                        if isinstance(report, QuestionGraph)
                        else row.number - 1,
                    )
                )
    return list(groups), pooled, requested, scores
