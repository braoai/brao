"""Read-only JSON queries for local agents working with the human funnel report."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal, cast, get_args

import typer

from brao.calibration.agreement_report import agreement_query
from brao.calibration.funnel_reader import (
    QuestionGraph,
    order_archive,
    order_graph,
    read_answer,
    read_funnel,
)
from brao.calibration.graybox_format import replies as paired_replies
from brao.calibration.graybox_format import scenario_view, side_field, sides
from brao.calibration.order_funnel_query import (
    Closing,
    Metric,
    OrderFunnel,
    Outcome,
    Sort,
    VisibilityMetric,
    matches_outcome,
    metric_key,
    page,
)
from brao.calibration.reply_filters import cohort_summary, reply_filters
from brao.calibration.scenario_funnel import (
    ScenarioFunnel,
    branch_steps,
    continuation,
)
from brao.errors import ConfigError

Source = Annotated[
    Path, typer.Argument(help="Report folder, report.json, or saved collection checkpoint JSON.")
]
Group = Annotated[int | None, typer.Option(min=0, help="Question graph group ID from overview.")]
Node = Annotated[str | None, typer.Option(help="Question graph node ID from paths.")]
Prefix = Annotated[
    str, typer.Option("--path", help="A selection ID from report paths, or * for all.")
]
SideA = Annotated[
    str,
    typer.Option("--a", help="Assigned scenario, actual path, or order prefix for A."),
]
SideB = Annotated[
    str | None,
    typer.Option("--b", help="Omit B for a single scenario funnel. @other selects the rest."),
]
Turn = Annotated[str, typer.Option(help="One-based answer number, or final.")]
Level = Annotated[
    float | None, typer.Option("--confidence", help="Saved level, typically 90 or 95.")
]
Offset = Annotated[int, typer.Option(min=0)]
Limit = Annotated[int, typer.Option(min=1, max=500)]
Dialogue = Annotated[int | None, typer.Option(min=0, help="Zero-based saved dialogue ID.")]
ReportMetric = Annotated[
    Metric,
    typer.Option(
        help="recommended, mentioned, a configured hits@K (e.g. hits@3), or a saved web event.",
    ),
]


def emit(record: dict[str, Any]) -> None:
    typer.echo(
        json.dumps(
            {"schema": "brao.funnel-query.v1", **record},
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )


def _graph_option_error() -> None:
    raise ConfigError("--group, --node, --parent and --visited apply to question graphs")


def register(app: typer.Typer) -> None:
    app.command("open")(open_report)
    app.command("agreement")(agreement_from_ab)
    app.command()(overview)
    app.command()(sources)
    app.command()(extractor)
    app.command("primary")(primary_results)
    app.command()(paths)
    app.command()(compare)
    app.command("errors")(agreement_errors)
    app.command()(patterns)
    app.command()(replies)
    app.command()(answer)
    app.command()(unresolved)
    app.command()(verification)
    app.command()(transitions)
    app.command()(closing)
    app.command("plan-more")(plan_more)


def open_report(
    source: Annotated[
        Path,
        typer.Argument(help="A report path, or scenarios, enumerate or funnel with a study YAML."),
    ],
    study: Annotated[Path | None, typer.Argument(help="Buyer study YAML.")] = None,
    buyer_mode: Annotated[
        Literal["scripted", "adaptive"] | None,
        typer.Option(help="Select a buyer in the study's published reports."),
    ] = None,
    no_browser: Annotated[
        bool,
        typer.Option(
            "--no-browser", help="Print the local URL and serve without launching a browser."
        ),
    ] = False,
) -> None:
    """Open a report by path or collection. Use 'funnel STUDY.yml' for a single report."""
    from brao.calibration.report_folder import study_funnel
    from brao.calibration.report_server import serve_report

    if study is not None:
        source = study_funnel(study, str(source), buyer_mode)
    elif buyer_mode:
        raise ConfigError("--buyer-mode requires a collection and a study YAML")
    serve_report(source, launch_browser=not no_browser, echo=typer.echo)


def verification(
    source: Annotated[
        Path,
        typer.Argument(
            help="Scenarios, Enumerate, control, Agreement or A/B report folder or JSON."
        ),
    ],
    a: Annotated[
        str,
        typer.Option(
            "--a", help="Scenario, order prefix, path or pinned selection from report paths."
        ),
    ] = "*",
    b: SideB = None,
    confidence: Level = None,
    rule: Annotated[
        str | None,
        typer.Option(help="Rule name, owner/name, owner/name/field, or verification series."),
    ] = None,
    status: Annotated[str | None, typer.Option(help="Filter the evidence list by grade.")] = None,
    read: Annotated[
        str | None, typer.Option(help="module_answer, final_answer or each_answer.")
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(help="Select a control provider or check a paired report's provider."),
    ] = None,
    scenario: Annotated[
        str | None, typer.Option(help="Assigned scenario in a paired report.")
    ] = None,
    offset: Offset = 0,
    limit: Limit = 25,
) -> None:
    """Read fact checks, quotes, source references and differences between selected starts."""
    from brao.calibration.verification_report import VerificationIndex

    if source.name == "control_report.json" and source.is_file():
        groups = [
            g for g in json.loads(source.read_text())["groups"] if provider in (None, g["provider"])
        ]
        if len(groups) != 1:
            raise ConfigError("select a control --provider")
        target = groups[0].get("verification_report") or groups[0].get("report")
        if not target:
            raise ConfigError(
                "use answers verify on this control to publish its verification report"
            )
        root = source.resolve().parent
        source = (root / target).resolve()
        if not source.is_relative_to(root):
            raise ConfigError("the control links to a report outside its study directory")
    report = read_funnel(source)
    if isinstance(report, QuestionGraph) and report.data.get("graybox"):
        from brao.calibration.graybox_verification import query

        if a != "*" or b:
            raise ConfigError("verification uses both sides of the saved comparison")
        saved_provider = report.data["graybox"]["design"].get("provider", "openai")
        if provider not in (None, saved_provider):
            raise ConfigError(f"saved comparison uses --provider {saved_provider}")
        if confidence not in (None, report.data["confidence"]):
            raise ConfigError(f"saved graybox confidence is {report.data['confidence']:g}%")
        emit(query(scenario_view(report.data, scenario), rule, read, status, offset, limit))
        return
    if scenario is not None:
        raise ConfigError("--scenario selects a paired report. Use --a scenario:ID for Scenarios")
    if not isinstance(report, ScenarioFunnel | OrderFunnel) or not report.data.get("verification"):
        raise ConfigError(
            "select a saved scenario, order or control report with verification rules"
        )
    if provider and provider != report.data["design"]["provider"]:
        raise ConfigError("the report uses a different buyer provider")
    if isinstance(report, OrderFunnel):
        if b:
            a, b = report.explicit_path(a, b), report.explicit_path(b, a)
    elif b == "@other":
        b = "other:" + a
    emit(
        VerificationIndex(report).query(
            a,
            b,
            report.level(confidence),
            rule,
            status,
            read,
            offset,
            limit,
        )
    )


def extractor(
    source: Source,
    scenario: Annotated[
        list[str] | None,
        typer.Option("--scenario", help="Assigned scenario or full order. Repeat for a union."),
    ] = None,
    url: Annotated[str | None, typer.Option(help="Exact normalized page URL.")] = None,
    turn: Annotated[str | None, typer.Option(help="One-based answer number or final.")] = None,
    by_scenario: Annotated[
        bool, typer.Option("--by-scenario", help="Include separate scenario summaries.")
    ] = False,
) -> None:
    """Compare native page results with independently extracted and delivered text in Agreement."""
    from brao.calibration.extractor_report import extractor_report

    emit(
        extractor_report(
            read_funnel(source),
            scenarios=scenario or [],
            url=url,
            turn=turn,
            by_scenario=by_scenario,
        )
    )


def sources(
    source: Source,
    scenario: Annotated[
        list[str] | None,
        typer.Option(
            "--scenario",
            help="Assigned scenario ID or complete Enumerate order. Repeat for a union.",
        ),
    ] = None,
    path: Annotated[
        str, typer.Option(help="Module sequence or order prefix, e.g. certification,kit_cost.")
    ] = "*",
    url: Annotated[str | None, typer.Option(help="Exact normalized HTTP(S) URL.")] = None,
    search: Annotated[
        str | None, typer.Option(help="Case-insensitive URL substring, literal text.")
    ] = None,
    turn: Annotated[
        str | None,
        typer.Option(help="One-based answer number or final. Default includes every answer."),
    ] = None,
    by_scenario: Annotated[
        bool, typer.Option("--by-scenario", help="Also break down counts by assigned scenario.")
    ] = False,
) -> None:
    """Count URL events once per answer for Scenarios, Enumerate, graybox Agreement or A/B."""
    from brao.calibration.source_report import source_report

    emit(
        source_report(
            read_funnel(source),
            scenarios=scenario or [],
            path=path,
            url=url,
            search=search,
            turn=turn,
            by_scenario=by_scenario,
        )
    )


def overview(source: Source) -> None:
    """Identify the report, study design, sample and available paths or graph groups."""
    report = read_funnel(source)
    result = report.overview()
    if reviews := report.data.get("answer_reviews"):
        result["answer_reviews"] = [
            {key: value for key, value in review.items() if key != "items"} for review in reviews
        ]
    if not isinstance(report, (QuestionGraph, ScenarioFunnel)):
        archive = order_archive(source, report)
        if "question_graph" in archive:
            result["groups"] = order_graph(archive).overview()["groups"]
    emit(result)


def primary_results(source: Source) -> None:
    """Read the frozen comparisons, progress and family-adjusted intervals."""
    data = read_funnel(source).data
    result = data.get("primary")
    if not result:
        raise ConfigError("no primary comparisons were declared for this report")
    emit(result)


def paths(
    source: Source,
    path: Prefix = "*",
    group: Group = None,
    node: Node = None,
    parent: str | None = None,
    visited: bool = False,
    top: Annotated[
        int | None, typer.Option(min=1, help="Top observed paths and remaining scenario starts.")
    ] = None,
    offset: Offset = 0,
    limit: Limit = 25,
) -> None:
    """List available paths, inspect a prefix or show the top observed scenario paths."""
    report = read_funnel(source)
    if top is not None:
        if not isinstance(report, ScenarioFunnel):
            raise ConfigError("--top requires a named-scenario or survey funnel")
        if path != "*" or any(v is not None for v in (parent, group, node)) or visited:
            raise ConfigError("--top ranks observed paths across the whole scenario funnel")
        result = report.top_paths(top)
        emit({**result, **page(result["items"], offset, limit)})
        return
    if isinstance(report, ScenarioFunnel):
        if parent is not None or path != "*":
            key = parent if parent is not None else path
            emit(
                {
                    "parent": key,
                    "parent_starts": len(report.select(key)),
                    **page(report.branches(key), offset, limit),
                }
            )
        else:
            emit(page(report.paths(), offset, limit))
        return
    if not isinstance(report, QuestionGraph) and (
        group is not None or node is not None or parent is not None or visited
    ):
        report = order_graph(order_archive(source, report))
    if isinstance(report, QuestionGraph):
        if path != "*":
            raise ConfigError("use --parent or --node to navigate a question graph")
        emit(report.paths(report.group(group), parent, node, visited, offset, limit))
    else:
        if group is not None or node is not None or parent is not None or visited:
            _graph_option_error()
        result = report.paths(path)
        result["orders"] = page(result["orders"], offset, limit)
        emit(result)


def compare(
    source: Source,
    a: Annotated[
        str | None, typer.Option("--a", help="Scenario or path for A in a study funnel.")
    ] = None,
    b: SideB = None,
    turn: Turn = "all",
    module: Annotated[
        str | None,
        typer.Option(
            "--module",
            help="Compare the same module at its actual answer positions. Omit --turn. "
            "Without --a and --b, compare earlier positions to later ones.",
        ),
    ] = None,
    metric: ReportMetric = "recommended",
    confidence: Level = None,
    dialogue_ids: Annotated[
        bool,
        typer.Option(help="Include the outcome and identifiers for individual dialogues."),
    ] = False,
    scenario: Annotated[
        str | None, typer.Option(help="Assigned scenario in an Agreement or A/B report.")
    ] = None,
    pair: Annotated[
        int | None,
        typer.Option(
            min=1, help="Return only this graybox Agreement or A/B pair, with both replies."
        ),
    ] = None,
    url: Annotated[str | None, typer.Option("--url", hidden=True)] = None,
) -> None:
    """Compare funnel selections, graybox agreement, or original and edited pages.

    For graybox, select recommended, mentioned, or a hits@K listed by report overview.
    Add --pair for both replies and their URLs instead of aggregate rates.
    Add --turn final or a turn number to receive a single comparison.
    """
    report = read_funnel(source)
    if module is not None:
        if turn != "all":
            raise ConfigError("choose either --module or --turn")
        if not module.strip():
            raise ConfigError("--module requires a module ID")
        if b and not a:
            raise ConfigError("provide --a with --b, or omit both to compare positions")
        if isinstance(report, QuestionGraph) and (
            report.data.get("graybox") or "agreement" in report.data
        ):
            raise ConfigError("--module selects questions in a study funnel. Use --turn here.")
    if isinstance(report, QuestionGraph) and (panel := report.data.get("graybox")):
        if any(v is not None for v in (a, b, url)):
            raise ConfigError("the report fixes both sides of this comparison. See report overview")
        paired = scenario_view(report.data, scenario)
        panel = paired["graybox"]
        series = {"recommended": panel["turns"], **panel.get("metric_turns", {})}
        if metric not in series:
            raise ConfigError(
                f"unavailable graybox metric {metric}; choose from " + ", ".join(series)
            )
        separate = bool(panel["design"].get("agreement_protocol"))
        if confidence not in (None, report.data["confidence"]) and not separate:
            raise ConfigError(f"saved graybox confidence is {report.data['confidence']:g}%")
        turns = series[metric]
        if turn != "all" and turn not in turns:
            raise ConfigError("choose a saved turn or final")
        if pair is not None:
            from brao.calibration.graybox_report import pair_comparison

            emit(pair_comparison(paired, metric, turn, pair))
            return
        result = {
            "study_type": panel["design"]["comparison_kind"],
            **{k: v for k, v in panel.items() if k not in ("metric_turns", "by_scenario")},
            "metric": metric,
            "turns": turns if turn == "all" else {turn: turns[turn]},
        }
        if separate:
            from brao.calibration.graybox_report import comparison_view

            result.update(comparison_view(panel, metric, turn, confidence))
        if dialogue_ids:
            from brao.calibration.graybox_report import pair_outcomes

            result["pair_outcomes"] = pair_outcomes(paired, metric, turn)
        emit(result)
        return
    if isinstance(report, QuestionGraph) and "agreement" in report.data:
        agreement = report.data["agreement"]
        if any(v is not None for v in (a, b)):
            raise ConfigError("this report fixes both boxes. Choose --scenario and --turn")
        if confidence is not None and not math.isclose(confidence, agreement["confidence"]):
            raise ConfigError(f"saved agreement confidence is {agreement['confidence']:g}%")
        emit(agreement_query(agreement, scenario, turn, metric, pair, url, dialogue_ids))
        return
    if scenario is not None or pair is not None:
        raise ConfigError("--scenario and --pair apply to Agreement and A/B reports")
    if url is not None:
        raise ConfigError("--url applies to agreement reports")
    if isinstance(report, QuestionGraph):
        raise ConfigError("compare requires a Scenarios, Enumerate, Agreement or A/B report")
    if module is not None:
        if isinstance(report, ScenarioFunnel) and b == "@other":
            b = "other:" + str(a)
        result = report.compare_module(
            module, a or "*", b, metric, report.level(confidence), dialogue_ids
        )
        emit({"status": "exploratory", **result})
        return
    if a is None:
        raise ConfigError("select --a from brao report paths")
    if isinstance(report, ScenarioFunnel):
        if b == "@other":
            b = "other:" + a
        result = report.compare(a, b, turn, metric, report.level(confidence))
        if dialogue_ids:
            result["dialogues_a"] = [r["id"] for r in report.select(a)]
            result["dialogues_b"] = [r["id"] for r in report.select(b)] if b else []
        emit(result)
        return
    b = b or "@other"
    if dialogue_ids:
        raise ConfigError("use --module for Enumerate comparisons with --dialogue-ids")
    steps = list(range(report.final)) if turn == "all" else [report.step(turn)]
    emit(report.compare(a, b, steps, metric, report.level(confidence)))


def _page_program_errors(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep failures of the filtering program separate from failures to read a URL."""
    failures: dict[tuple[Any, ...], dict[str, Any]] = {}
    for turn in row["turns"]:
        # A server program can exhaust a tool limit without ever reading a page.
        # Failed reply attempts remain separate from the selected answer.
        field = "box" if "boxes" in turn else "arm"
        for side in ("graybox",) if field == "box" else ("a", "b"):
            for attempt in paired_replies(turn).get(side, {}).get("tool_attempts", []):
                if attempt["status"] != "ok":
                    continue
                for error in attempt.get("program_errors", []):
                    key = (turn["turn"], side, error["program_id"])
                    failures[key] = {"turn": turn["turn"], field: side, **error, "urls": []}
        for receipt in turn.get("sources", []):
            program = receipt.get("program_id")
            if not program or (
                receipt.get("return_code") in (None, 0)
                and receipt.get("program_result") != "code_execution_tool_result_error"
                and not receipt.get("processing_error")
            ):
                continue
            # Several reads, even retries of the same URL, can share one invocation.
            side = "box" if "box" in receipt else "arm"
            key = (turn["turn"], receipt.get(side), program)
            entry = failures.setdefault(
                key,
                {
                    "turn": turn["turn"],
                    side: receipt.get(side),
                    "program_id": program,
                    "program_result": receipt.get("program_result"),
                    "return_code": receipt.get("return_code"),
                    "urls": [],
                },
            )
            if (url := receipt.get("url")) and url not in entry["urls"]:
                entry["urls"].append(url)
            if (
                receipt.get("processing_error")
                and entry.get("processing_error") != "server_tool_limit"
            ):
                entry["processing_error"] = receipt["processing_error"]
    return list(failures.values())


def agreement_errors(
    source: Source, scenario: Annotated[str | None, typer.Option()] = None
) -> None:
    """List collection, page and page filtering errors by pair in Agreement or A/B."""
    report = read_funnel(source)
    if isinstance(report, QuestionGraph) and (panel := report.data.get("graybox")):
        paired = scenario_view(report.data, scenario)
        name = paired["graybox"]["design"].get("scenario")
        issues = []
        for row in paired["dialogues"]:
            pages = [
                {"turn": turn["turn"], **page}
                for turn in row["turns"]
                for page in turn.get("sources", [])
                if page.get("status") not in {"ok", "limited", "no_text"}
            ]
            programs = _page_program_errors(row)
            failures = [
                {"turn": turn["turn"], side_field(paired): side, **trace}
                for turn in row["turns"]
                for side in sides(paired)
                for trace in paired_replies(turn).get(side, {}).get("tool_attempts", [])
                if trace["status"] == "error"
            ]
            if row.get("issue") or pages or programs or failures:
                issues.append(
                    {
                        "pair": row["pair"],
                        **({"scenario": row["scenario"]} if "scenario" in row else {}),
                        "issue": row.get("issue"),
                        "pages": pages,
                        **({"program_errors": programs} if programs else {}),
                        **({"failed_attempts": failures} if failures else {}),
                    }
                )
        emit(
            {
                "status": panel["status"],
                **({"scenario": name} if name else {"scenarios": panel["scenarios"]}),
                "errors": issues,
            }
        )
        return
    if not isinstance(report, QuestionGraph) or "agreement" not in report.data:
        raise ConfigError("choose a published agreement or A/B report")
    agreement = report.data["agreement"]
    scopes = {
        k: {key: v[key] for key in ("started", "completed", "planned", "unfinished", "errors")}
        for k, v in agreement["scenarios"].items()
        if scenario is None or scenario in (k, k.split("/", 1)[-1])
    }
    if not scopes:
        raise ConfigError("select a --scenario from brao report overview")
    emit({"status": agreement["status"], "scenarios": scopes})


def patterns(
    source: Source,
    turn: Turn = "final",
    metric: ReportMetric = "recommended",
    sort: Sort = "absolute",
    scope: Annotated[
        Literal["pairs", "branches", "closings"] | None,
        typer.Option(help="Assigned branches, completed path pairs, or observed closing options."),
    ] = None,
    confidence: Level = None,
    offset: Offset = 0,
    limit: Limit = 25,
    dialogue_ids: bool = False,
    view: Annotated[
        Literal["events", "verifications"], typer.Option(help="Autodiscovery tab.")
    ] = "events",
    rule: Annotated[str | None, typer.Option(help="Saved verification rule or field ID.")] = None,
    read: Annotated[
        Literal["module_answer", "final_answer"] | None, typer.Option(help="Reply being checked.")
    ] = None,
    status: Annotated[
        Literal["match", "mismatch"] | None, typer.Option(help="Count correct or incorrect checks.")
    ] = None,
    path: Annotated[
        str | None,
        typer.Option("--path", help="Assigned scenario when grouping by observed closing options."),
    ] = None,
    min_starts: Annotated[
        int | None, typer.Option(min=1, help="Minimum applicable starts per verification group.")
    ] = None,
) -> None:
    """Discover pairwise differences in a conversion event or the same saved fact check."""
    report = read_funnel(source)
    if isinstance(report, ScenarioFunnel):
        from brao.calibration.scenario_discovery import ScenarioDiscovery

        emit(
            ScenarioDiscovery(report).query(
                view=view,
                scope=scope or report.default_scope,
                turn=turn,
                metric=metric,
                level=report.level(confidence),
                sort=sort,
                rule=rule,
                read=read,
                grade=status,
                assignment=path,
                min_starts=min_starts,
                offset=offset,
                limit=limit,
                dialogue_ids=dialogue_ids,
            )
        )
        return
    if (
        view != "events"
        or scope == "closings"
        or any(v is not None for v in (rule, read, status, path, min_starts))
    ):
        raise ConfigError("verification Autodiscovery requires a named-scenario or survey funnel")
    scope = scope or "pairs"
    if isinstance(report, QuestionGraph):
        raise ConfigError("Autodiscovery requires a Scenarios or Enumerate funnel")
    level = report.level(confidence)
    t = report.step(turn)
    matches = report.patterns(t, metric, level, sort, scope)
    results = page(matches, offset, limit)
    if dialogue_ids:
        for item in results["items"]:
            for side in ("a", "b"):
                paths = {tuple(order) for order in item[side]["orders"]}
                item[side]["dialogue_ids"] = [
                    r["id"] for r in report.rows if tuple(report.orders[r["order"]]) in paths
                ]
    emit(
        {
            "study": report.data["study"],
            "source": report.data["report"],
            "status": "exploratory",
            "complete_starts": report.data["complete"],
            "turn": t + 1,
            "metric": metric,
            "confidence": level,
            "sort": sort,
            "scope": scope,
            "turn_sample": report.summary(
                report.all, t, metric_key(metric, report.events, report.hit_metrics), level
            ),
            **results,
        }
    )


def replies(
    source: Source,
    turn: Turn = "final",
    path: Prefix = "*",
    group: Group = None,
    node: Node = None,
    metric: ReportMetric = "recommended",
    outcome: Outcome | None = None,
    question: Annotated[
        str | None,
        typer.Option(
            help="Question or module ID. Final scenario statuses: @stop, @skipped, @unknown."
        ),
    ] = None,
    next_question: Annotated[
        str | None,
        typer.Option(
            "--next", help="Observed continuation ID. Use --turn opening for the first choice."
        ),
    ] = None,
    dialogue: Dialogue = None,
    rank: Annotated[
        int | None, typer.Option(min=1, help="Recorded recommendation position.")
    ] = None,
    offset: Offset = 0,
    limit: Limit = 25,
    where: Annotated[
        list[str] | None,
        typer.Option(
            "--where",
            metavar="CONDITIONS",
            help="Keep dialogues matching e.g. 'turn=2,question=guest_laptop,source=true'. "
            "Repeat for another step. Accepts true/false, yes/no and unknown.",
        ),
    ] = None,
    verified: Annotated[
        list[str] | None,
        typer.Option(
            "--verified",
            metavar="RULE=GRADE",
            help="Require a saved verification grade on this reply. Repeat to require all checks.",
        ),
    ] = None,
) -> None:
    """List the original run keys for selected outcomes, questions or one assigned start."""
    report = read_funnel(source)
    # Keep the denominator for a filtered cohort even if only positive examples are requested.
    item_outcome = None if where else outcome

    def emit_rows(rows: list[dict[str, Any]], **extra: Any) -> None:
        if where:

            def value(row: dict[str, Any]) -> bool | None:
                return row.get("outcome", row.get("value"))

            extra["summary"] = cohort_summary(turn, metric, where, (value(r) for r in rows))
            extra["summary"]["unit"] = "dialogue"
            rows = [r for r in rows if matches_outcome(value(r), outcome)]
        emit({**page(rows, offset, limit), **extra})

    verified_replies = None
    if verified:
        from brao.calibration.verification_report import VerificationIndex

        if not isinstance(report, ScenarioFunnel) or not report.data.get("verification", {}).get(
            "rules"
        ):
            raise ConfigError("--verified requires a scenario or control funnel with saved checks")
        verified_replies = VerificationIndex(report).matching_replies(verified)
    if isinstance(report, ScenarioFunnel):
        if turn not in ("opening", *report.steps):
            raise ConfigError(
                "choose a scenario turn from " + ", ".join(["opening", *report.steps])
            )
        if metric not in report.metrics:
            raise ConfigError(
                f"unavailable metric {metric}. Choose from " + ", ".join(report.metrics)
            )
        if next_question is not None and next_question not in report.labels:
            raise ConfigError(f"unknown continuation {next_question!r}; see report compare")
        answer_turn = report.steps[0] if turn == "opening" else turn
        filters = (
            reply_filters(where, report.steps, report.metrics, report.saved_questions())
            if where
            else []
        )
        rows = []
        total_before_verified = 0
        for r in report.select(path):
            if dialogue is not None and r["id"] != dialogue:
                continue
            if not all(report.matches_filter(r, f) for f in filters):
                continue
            observed_next = continuation(r, turn)[0]
            if next_question is not None and observed_next != next_question:
                continue
            step = report.answer_at(r, answer_turn)
            value = report.value(r, answer_turn, metric)
            observed_path = branch_steps(r)
            questions = report.question_ids(step) if step else set()
            if "@decision" in questions:
                questions.add(observed_path[-1])
            if turn == "final" and question is not None:
                _, asked, status = report.closing_route(r)
                if (
                    question in ("@stop", "@skipped", "@unknown")
                    or question in report.module_selections
                ):
                    questions = {asked or "@" + status}
            if (
                not matches_outcome(value, item_outcome)
                or (rank is not None and (not step or step["rank"] != rank))
                or (question is not None and question not in questions)
            ):
                continue
            total_before_verified += 1
            if verified_replies is not None and (
                step is None or (r["id"], step["run_key"]) not in verified_replies
            ):
                continue
            rows.append(
                {
                    "dialogue_id": r["id"],
                    "scenario": r["scenario"],
                    "actual_path": observed_path,
                    "end_reason": r["end_reason"],
                    "closing_kind": report.closing_kind(r),
                    "observed_next": observed_next,
                    "outcome": value,
                    "reply": step,
                }
            )
        emit_rows(
            rows,
            **(
                {"total_before_verified": total_before_verified}
                if verified_replies is not None
                else {}
            ),
        )
        return
    if next_question is not None:
        raise ConfigError("--next requires a named-scenario or survey funnel")
    if not isinstance(report, QuestionGraph) and (node is not None or group is not None):
        report = order_graph(order_archive(source, report))
    if isinstance(report, QuestionGraph):
        selected = report.group(group)
        if where:
            raise ConfigError("--where requires a study funnel with saved dialogue paths")
        if path != "*" or turn != "final" or dialogue is not None or question is not None:
            raise ConfigError("use --group and --node for graph receipts")
        items = report.replies(selected, report.node(selected, node), metric, outcome)
    else:
        if group is not None or node is not None:
            _graph_option_error()
        items = report.replies(
            report.ids(path), report.step(turn), metric, item_outcome, question, dialogue, where
        )
    if rank is not None:
        items = [r for r in items if r["recommended"] is True and r.get("rank") == rank]
    emit_rows(items)


def answer(
    source: Source,
    run_key: Annotated[str | None, typer.Argument(help="Saved run key for full evidence.")] = None,
    dialogue: Dialogue = None,
    pair: Annotated[int | None, typer.Option(min=1, help="Saved Agreement or A/B pair ID.")] = None,
    turn: Annotated[
        str | None, typer.Option(help="One-based answer number or final (default).")
    ] = None,
    arm: Annotated[
        Literal["a", "b"] | None, typer.Option(help="A/B only. Original or edited pages.")
    ] = None,
    box: Annotated[
        Literal["blackbox", "graybox"] | None,
        typer.Option(help="Agreement only. Native or simulated search."),
    ] = None,
) -> None:
    """Read one reply by run key, dialogue, or pair. The JSON text field holds the answer.

    Choose --dialogue for scenarios or independent orders. For --pair, select
    --arm in A/B or --box in Agreement. Use --turn final for a dedicated
    closing question in a pair. Use a run key alone for full evidence.
    """
    from brao.calibration.answer_query import selected_answer, with_review_history

    if run_key is not None:
        if any(value is not None for value in (dialogue, pair, turn, arm, box)):
            raise ConfigError("use the run key alone or select a reply by --dialogue or --pair")
        report = read_funnel(source)
        emit(with_review_history(report.data, read_answer(source, run_key, report), run_key))
        return
    emit(selected_answer(source, dialogue, pair, "final" if turn is None else turn, arm, box))


def unresolved(
    source: Source,
    offset: Offset = 0,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Defaults to all unresolved rows.")
    ] = None,
) -> None:
    """Export unresolved entities with quotes and candidate IDs. Retry issues are separate."""
    from brao.calibration.unresolved import entity_issues

    emit(entity_issues(read_funnel(source), offset, limit))


def transitions(
    source: Source,
    node: Annotated[
        str | None, typer.Argument(help="Graph node ID or order parent reply run key.")
    ] = None,
    group: Group = None,
    path: Prefix = "*",
    turn: Annotated[
        int | None, typer.Option(min=1, help="Preceding answer number in an order.")
    ] = None,
    dialogue: Dialogue = None,
    offset: Offset = 0,
    limit: Limit = 25,
) -> None:
    """Read graph routing decisions, reasons, parent replies and child run keys."""
    report = read_funnel(source)
    if isinstance(report, ScenarioFunnel):
        rows = [
            {
                **entry,
                "dialogue_id": r["id"],
                "assigned_scenario": r["scenario"],
                "observed_next": continuation(r, str(i))[0],
            }
            for r in report.select(path)
            if dialogue is None or r["id"] == dialogue
            for i, entry in enumerate(r["routing"], 1)
            if (turn is None or turn == i) and (node is None or node == entry["parent_reply"])
        ]
        emit(page(rows, offset, limit))
        return
    if not isinstance(report, QuestionGraph):
        if group is None:
            emit(report.transitions(node, path, turn, dialogue, offset, limit))
            return
        report = order_graph(order_archive(source, report))
    if path != "*" or turn is not None or dialogue is not None:
        raise ConfigError("--path, --turn and --dialogue select recorded order decisions")
    record = report.node(report.group(group), node)
    emit(
        {
            "node": node,
            "parent": record.get("parent"),
            "recorded": "transitions" in record,
            **page(record.get("transitions", []), offset, limit),
        }
    )


def closing(
    source: Source,
    path: Prefix = "*",
    preview: VisibilityMetric | None = None,
    dialogue: Dialogue = None,
    kind: Annotated[
        str | None,
        typer.Option(
            help="Scenario module ID or @stop/@skipped/@unknown. "
            "Enumeration filters observed outcomes. A skipped conditional question "
            "can have recorded_kind=stop. Use named/open/stop/skipped/unknown."
        ),
    ] = None,
    details: Annotated[
        bool, typer.Option("--details", help="Include individual scenario closing receipts.")
    ] = False,
    offset: Offset = 0,
    limit: Limit = 10,
) -> None:
    """Summarize assigned and asked scenario closings, or inspect an enumeration closing rule."""
    report = read_funnel(source)
    if isinstance(report, ScenarioFunnel):
        if preview:
            raise ConfigError("review the saved closing rule and actual dialogue routes")
        emit(
            report.closing_report(
                path,
                kind,
                dialogue,
                details or kind is not None or dialogue is not None,
                offset,
                limit,
            )
        )
        return
    if details:
        raise ConfigError(
            "--details applies to scenario funnels; enumeration includes receipts by default"
        )
    if kind is not None and kind not in get_args(Closing):
        raise ConfigError("choose an enumeration closing kind from " + ", ".join(get_args(Closing)))
    if isinstance(report, QuestionGraph):
        raise ConfigError("closing requires a Scenarios or Enumerate funnel")
    emit(
        report.rule(
            report.ids(path), preview, dialogue, cast("Closing | None", kind), offset, limit
        )
    )


def plan_more(
    source: Source,
    a: SideA,
    b: SideB = None,
    turn: Turn = "final",
    metric: ReportMetric = "recommended",
    confidence: Level = None,
    half_width_pp: Annotated[float, typer.Option(min=0, max=100)] = 5,
) -> None:
    """Export an offline follow-up specification for a shared rate or a contrast."""
    if not math.isfinite(half_width_pp) or half_width_pp <= 0:
        raise ConfigError("--half-width-pp must be above zero and at most 100")
    report = read_funnel(source)
    if isinstance(report, ScenarioFunnel):
        if b == "@other":
            b = "other:" + a
        result = report.compare(a, b, turn, metric, report.level(confidence))
        emit(
            {
                "study": report.data["study"],
                "selection": result,
                "target_half_width_pp": half_width_pp,
                "requires_new_budget": True,
                "resume": "brao run scenarios",
                "assigned_scenarios": report.design["scenario_ids"],
            }
        )
        return
    b = b or "@other"
    if isinstance(report, QuestionGraph):
        raise ConfigError("plan-more requires a Scenarios or Enumerate funnel")
    emit(report.follow_up(a, b, turn, metric, report.level(confidence), half_width_pp))


def agreement_from_ab(
    report: Annotated[Path, typer.Argument(help="Completed A/B report or reviewed revision.")],
    native_report: Annotated[Path, typer.Option(help="Original native report used to seed A/B.")],
    out: Annotated[Path, typer.Option(help="New directory for Agreement JSON and HTML.")],
    ab_study: Annotated[
        Path | None,
        typer.Option(help="A/B YAML with the ledger. Required for additional native dialogues."),
    ] = None,
    buyer_check: Annotated[
        Path | None,
        typer.Option(help="Original buyer YAML for cached verification with --ab-study."),
    ] = None,
    metric: Annotated[
        str | None,
        typer.Option(
            help="Defaults to the A/B metric. Choose recommended, mentioned or a saved hits@K."
        ),
    ] = None,
    turn: Annotated[
        str | None, typer.Option(help="One-based turn or final. Defaults to the A/B turn.")
    ] = None,
    margin_pp: Annotated[
        float, typer.Option(help="Symmetric equivalence margin in percentage points.")
    ] = 10.0,
    confidence: Level = None,
) -> None:
    """Compare native replies with the original A/B arm offline, without new model calls."""
    from brao.calibration.ab_agreement import build_agreement

    emit(
        build_agreement(
            report,
            native_report,
            out,
            ab_study=ab_study,
            buyer_check=buyer_check,
            metric=metric,
            turn=turn,
            margin_pp=margin_pp,
            confidence=confidence,
        )
    )
