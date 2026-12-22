"""brao command line.

Non-interactive by design so a Codex or Claude Code skill can drive it. Exit codes: 0 done, 1 error,
2 config error, 3 checkpoint (human action needed), 4 budget cap. Usage errors exit with 1, so 2
always means a config problem.

"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal, NoReturn

import typer

from brao import __version__
from brao.answer.buyer_revisions import BuyerStage
from brao.config.base import DEFAULT_CONFIDENCE, PROVIDER_NAMES, ProviderName
from brao.config.briefs import BriefStudy, MentionMethod
from brao.config.issues import display_path
from brao.config.loader import ConfigKind, LoadedConfig, ValidationReport, validate_path
from brao.errors import BraoError, ConfigError, ExitCode
from brao.redact import redact
from brao.report_cli import register as register_report_queries
from brao.storage import storage_paths


def _show_help_without_command(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(ExitCode.OK)


def _group(help_text: str) -> typer.Typer:
    return typer.Typer(
        help=help_text,
        invoke_without_command=True,
        callback=_show_help_without_command,
        context_settings={"help_option_names": ["-h", "--help"]},
        add_completion=False,
        rich_markup_mode=None,
        pretty_exceptions_enable=False,
        pretty_exceptions_show_locals=False,
    )


app = typer.Typer(
    name="brao",
    help="Measure how AI agents mention and recommend your B2B company across buyer conversations.",
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
    pretty_exceptions_show_locals=False,  # locals may hold secrets
)
check_app = _group("Prepare controls, smoke tests and targeted diagnostics for a buyer study.")
study_app = _group("Test how a change to a vendor page affects the buyer's decision.")
run_app = _group("Measure reviewed scenarios or compare native replies with graybox.")
plan_app = _group("Prepare a reusable study plan from saved evidence, offline.")
report_app = _group("Read saved study results offline.")
answers_app = _group("Inspect, recover, re-extract or review saved replies.")
review_app = _group("Review unknown product metrics offline and publish a separate report.")
answers_app.add_typer(review_app, name="review")
facts_app = _group(
    "Collect seller facts, optionally research sources, and confirm evidence for page tests."
)
web_app = _group("Audit web access and check facts on selected pages.")
skill_app = _group("Connect the BRAO study skill to an agent in the current project.")

app.add_typer(answers_app, name="answers")
app.add_typer(check_app, name="check")
app.add_typer(study_app, name="study")
app.add_typer(run_app, name="run")
app.add_typer(plan_app, name="plan")
app.add_typer(report_app, name="report")
register_report_queries(report_app)
check_app.add_typer(facts_app, name="facts")
app.add_typer(web_app, name="web")
app.add_typer(skill_app, name="skill")


# Paths are checked in code (not with typer's exists=True) so that a wrong path is a config
# error (exit 2) like every other config problem, not a usage error (exit 1).
DEFAULT_STUDY = Path("study.yml")
StudyArg = Annotated[
    Path, typer.Argument(metavar="[STUDY]", help="Study configuration. Defaults to ./study.yml.")
]
DryRun = Annotated[bool, typer.Option("--dry-run", help="Print the plan and cost estimate only.")]
ProviderChoice = Annotated[
    ProviderName | None,
    typer.Option("--provider", help="Study provider. Inferred when only one is configured."),
]


def _finite_usd(value: float | None) -> float | None:
    if value is not None and not math.isfinite(value):
        raise typer.BadParameter("must be a finite amount in USD")
    return value


ApproveUsd = Annotated[
    float | None,
    typer.Option(
        "--approve-usd",
        min=0,
        callback=_finite_usd,
        help="Approve a stage estimate up to this amount (USD).",
    ),
]


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")


def _load_valid(path: Path, *kinds: ConfigKind) -> tuple[LoadedConfig, ValidationReport]:
    """Validate a config (printing any problems) and return it, or stop with exit code 2."""
    _require_file(path)
    report = validate_path(path)
    if report.failed():
        for line in render_report(report):
            typer.echo(line, err=True)
        raise ConfigError(_summary(report, strict=False))
    (root,) = [c for c in report.files.values() if c.path == report.path]
    if root.kind not in kinds:
        expected = " or ".join(k.value for k in kinds)
        raise ConfigError(f"expected a {expected} config, got a {root.kind.value} config")
    return root, report


@web_app.command("audit")
def web_audit(
    study: Annotated[Path, typer.Argument(metavar="STUDY", help="Path to study.yml.")],
    url: Annotated[
        str | None, typer.Argument(help="One page. Omit to run all audit groups in the study.")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Save the JSON audit to this file.")
    ] = None,
    page_chars: Annotated[
        int | None,
        typer.Option(
            "--page-chars",
            min=1,
            help="Preview the first N characters alongside the full extraction.",
        ),
    ] = None,
    verify: Annotated[
        bool,
        typer.Option("--verify", help="Use factual rules for the URL even without an audit group."),
    ] = False,
    rule: Annotated[
        list[str] | None, typer.Option("--rule", help="Select a factual rule ID. Repeat as needed.")
    ] = None,
    provider: ProviderChoice = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Fetch pages and estimate verification without model calls."
        ),
    ] = False,
    approve_usd: ApproveUsd = None,
) -> None:
    """Check robots.txt, HTTP access and configured facts before collecting dialogues.

    A listed URL runs its configured checks even without --verify. Preview costs
    with --dry-run. --provider selects the graybox extractor and study verifier.
    """
    config, report = _load_valid(study, ConfigKind.STUDY)
    from brao.web.commands import audit_page

    asyncio.run(
        audit_page(
            config,
            report,
            url,
            out=out,
            page_chars=page_chars,
            emit=typer.echo,
            verify=verify,
            rules=rule,
            provider=provider,
            dry_run=dry_run,
            approve_usd=approve_usd,
        )
    )


@app.callback(invoke_without_command=True)
def _root(
    ctx: typer.Context,
    version: Annotated[
        bool, typer.Option("--version", is_eager=True, help="Show the version and exit.")
    ] = False,
) -> None:
    if version:
        typer.echo(f"brao {__version__}")
        raise typer.Exit(ExitCode.OK)
    _show_help_without_command(ctx)


@skill_app.command("install")
def skill_install(
    agent: Annotated[
        Literal["codex", "claude-code"], typer.Option("--agent", help="Agent to configure.")
    ],
) -> None:
    """Link the installed brao-study skill into the current project."""
    package = Path(__file__).resolve().parent
    source = package / "_skills" / "brao-study"
    if not source.is_dir() and package.parent.name == "src":
        source = package.parents[1] / "skills" / "brao-study"  # Editable checkout
    if not (source / "SKILL.md").is_file():
        raise ConfigError(f"brao-study is missing from this BRAO installation: {source}")

    folder, prompt = (".agents", "$brao-study") if agent == "codex" else (".claude", "/brao-study")
    destination = Path(folder) / "skills" / "brao-study"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            destination.symlink_to(source, target_is_directory=True)
        except FileExistsError:
            if not destination.is_dir() or not destination.samefile(source):
                raise ConfigError(
                    f"{destination} already exists. Move it aside to install this version."
                ) from None
    except OSError as exc:
        raise ConfigError(f"Could not link {source} at {destination}: {exc}") from exc
    typer.echo(f"Ready at {destination}. Open this project in {agent} and use {prompt}.")


@app.command()
def validate(
    config: Annotated[
        Path, typer.Argument(help="Study or other BRAO configuration.")
    ] = DEFAULT_STUDY,
    kind: Annotated[
        ConfigKind | None,
        typer.Option("--kind", help="Config kind, if it cannot be detected from its keys."),
    ] = None,
    strict: Annotated[
        bool, typer.Option("--strict", help="Treat warnings (e.g. placeholders) as errors.")
    ] = False,
) -> None:
    """Validate a config and every file it references."""
    report = validate_path(config, kind)
    for line in render_report(report, strict=strict):
        typer.echo(line)
    if report.failed(strict=strict):
        raise ConfigError(_summary(report, strict=strict))


def render_report(report: ValidationReport, *, strict: bool = False) -> list[str]:
    head = display_path(report.path)
    kind = report.kind.value if report.kind else "unknown"
    others = sorted(display_path(p) for p in report.files if p != report.path)
    lines = [f"{head} ({kind} config)" + (f" + {len(others)} referenced files" if others else "")]
    lines += [f"  {issue.format()}" for issue in report.issues]
    if not report.failed(strict=strict):
        lines.append(_summary(report, strict=strict))
    return lines


def _summary(report: ValidationReport, *, strict: bool) -> str:
    counts = (
        f"{len(report.errors)} errors, {len(report.warnings)} warnings, {len(report.infos)} notes"
    )
    if report.failed(strict=strict):
        reason = " (--strict: warnings count as errors)" if strict and not report.errors else ""
        return f"invalid: {counts}{reason}"
    if report.warnings:
        return f"OK: {counts}; resolve the warnings before live runs"
    return f"OK: {counts}"


@review_app.command("export")
def review_export(
    report: Annotated[Path, typer.Argument(help="Published report directory or report.json.")],
    out: Annotated[Path, typer.Option("--out", help="New JSON file of blinded replies.")],
) -> None:
    """Export unknown Mentioned, Recommended and Hits@k labels without arm or box IDs.

    Send only this shuffled queue to the reviewer. Question and answer texts
    are verbatim and may contain private information.
    """
    from brao.calibration.answer_review import export_review

    typer.echo(json.dumps(export_review(report, out), ensure_ascii=False))


@review_app.command("apply")
def review_apply(
    report: Annotated[Path, typer.Argument(help="Same report snapshot used for export.")],
    review: Annotated[
        Path, typer.Option("--input", help="Completed review JSON with exact quotes.")
    ],
    reviewer: Annotated[
        str, typer.Option("--reviewer", help="Name or identifier of the reviewer.")
    ],
    out: Annotated[Path, typer.Option("--out", help="New directory for the reviewed report.")],
) -> None:
    """Validate labels, recalculate metrics and keep the original collection unchanged.

    Keep every item. Use true, false or null in labels and include a verbatim
    quote for each reviewed reply. The original report must match the export.
    The new directory contains report.json and funnel.html. No API calls are made.
    """
    from brao.calibration.answer_review import apply_review

    typer.echo(json.dumps(apply_review(report, review, reviewer, out), ensure_ascii=False))


@answers_app.command("verify")
def answers_verify(
    config: StudyArg = DEFAULT_STUDY,
    report: Annotated[
        Path | None,
        typer.Option(
            help="Saved report in the study directory, or an Agreement exported from A/B."
        ),
    ] = None,
    buyer_check: Annotated[
        Path | None,
        typer.Option("--buyer-check", help="Buyer study for A/B or Agreement derived from it."),
    ] = None,
    provider: Annotated[
        ProviderName | None, typer.Option(help="Buyer provider in a multi-provider control.")
    ] = None,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
) -> None:
    """Verify seller claims in saved evidence and update the selected report."""
    from brao.calibration.answer_verification import run_verification

    asyncio.run(
        run_verification(
            config, report, provider, dry_run, approve_usd, typer.echo, buyer_check=buyer_check
        )
    )


SavedBuyerMode = Annotated[
    Literal["adaptive", "scripted"] | None,
    typer.Option(
        "--buyer-mode", metavar="adaptive|scripted", help="Select saved replies by buyer mode."
    ),
]


@answers_app.command("reextract")
def answers_reextract(
    config: StudyArg = DEFAULT_STUDY,
    buyer_mode: SavedBuyerMode = None,
    stage: Annotated[
        list[BuyerStage] | None,
        typer.Option("--stage", help="Saved buyer stage. Repeat to include more than one."),
    ] = None,
    box: BoxChoice = "bb",
    mention_method: Annotated[
        MentionMethod | None, typer.Option(help="Mention method for this buyer revision.")
    ] = None,
    provider: Annotated[
        list[str] | None, typer.Option("--provider", metavar="|".join(PROVIDER_NAMES))
    ] = None,
    run_key: Annotated[list[str] | None, typer.Option("--run-key")] = None,
    include_successful: Annotated[
        bool, typer.Option(help="Include successfully extracted answers.")
    ] = False,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
) -> None:
    """Re-read saved replies with the extractor and write a separate revision."""
    from brao.answer.buyer_revisions import BuyerSelection
    from brao.answer.mentions import ALIAS_PROTOCOLS, MentionTarget
    from brao.answer.revisions import reextract

    if not stage:
        raise ConfigError("select at least one saved buyer --stage")
    from brao.calibration.agreement import collection_lock
    from brao.calibration.brief_study import load_briefs

    cfg, study = load_briefs(config)
    selected = tuple(sorted(set(provider or cfg.providers)))
    if set(selected) - set(cfg.providers):
        raise ConfigError("select providers configured in the buyer study")
    if not storage_paths(study.calibration).db.is_file():
        raise ConfigError("no saved replies for this buyer study")
    # A revision explicitly re-grades saved replies. Original runs and recovery
    # keep the extraction policy frozen in their own study plans.
    if mention_method is not None or study.mention_target is not None:
        vendor = next(v for v in study.pack.vendors.vendors if v.id == cfg.company)
        study = replace(
            study,
            mention_target=MentionTarget.from_vendor(vendor, study.pack.vendors)
            if (mention_method or cfg.mention_method) == "contextual"
            else None,
        )
    if study.mention_target is None:
        study = replace(study, alias_version=max(ALIAS_PROTOCOLS))
    buyer = BuyerSelection(study, cfg.company, tuple(sorted(set(stage))), selected, box, buyer_mode)
    with collection_lock(buyer.study) if not dry_run else nullcontext():
        asyncio.run(
            reextract(
                config,
                phase="buyer",
                providers=provider,
                run_keys=run_key,
                include_successful=include_successful,
                dry_run=dry_run,
                approve_usd=approve_usd,
                buyer=buyer,
                echo=typer.echo,
            )
        )


ConfidenceOption = Annotated[
    float | None,
    typer.Option(
        "--confidence",
        help="Confidence in percent. New studies default "
        "to 90; pass 95 for stricter intervals. Resume uses the saved level.",
    ),
]

AgreementCases = Annotated[
    list[str] | None, typer.Option("--case", help="Frozen case ID. Repeat for a subset.")
]
AllCases = Annotated[bool, typer.Option("--all-cases", help="Use every case in the frozen panel.")]


# Keep explicit native flags in existing scripts without offering a one-item menu.
BoxChoice = Annotated[Literal["bb"], typer.Option("--box", hidden=True)]
BuyerModeChoice = Annotated[
    Literal["adaptive", "scripted"] | None,
    typer.Option(
        "--buyer-mode",
        metavar="adaptive|scripted",
        help="Override buyer_mode in study.yml. New runs default to adaptive.",
    ),
]
ScenarioChoice = Annotated[
    list[str] | None,
    typer.Option("--scenario", help="Named scenario ID. Repeat to select several."),
]
GrayboxScenario = Annotated[
    list[str],
    typer.Option(
        "--scenario",
        help="One assigned scenario ID or complete comma-separated order. Repeat for a pool.",
    ),
]


def _provider(cfg: BriefStudy, provider: str | None) -> str:
    if provider is None and len(cfg.providers) == 1:
        return cfg.providers[0]
    if provider not in cfg.providers or provider is None:
        raise ConfigError("choose --provider from: " + ", ".join(cfg.providers))
    return provider


@answers_app.command("recover")
def answers_recover(
    study_path: StudyArg = DEFAULT_STUDY,
    buyer_mode: SavedBuyerMode = None,
    provider: ProviderChoice = None,
    box: BoxChoice = "bb",
    stage: Annotated[
        str | None,
        typer.Option(
            help="Saved collection: scenarios, enumerate, or an exact saved stage."
            " Inferred when unambiguous."
        ),
    ] = None,
    brief: Annotated[str | None, typer.Option(help="Buyer brief for the saved dialogues.")] = None,
    layout: Annotated[str | None, typer.Option(help="Saved grouping, for example 1,1,1.")] = None,
    competitor: Annotated[str | None, typer.Option(help="Named ending of the saved study.")] = None,
    dialogue: Annotated[
        list[int] | None,
        typer.Option(
            "--dialogue", min=0, help="Zero-based saved start ID. Repeat to select several."
        ),
    ] = None,
    apply: Annotated[
        bool,
        typer.Option("--apply", help="Continue eligible dialogues from their saved turns."),
    ] = False,
    jobs: Annotated[int | None, typer.Option(min=1, help="Maximum concurrent recoveries.")] = None,
    mention_review: Annotated[
        Path | None,
        typer.Option(help="JSON with reviewed contextual mentions and exact source passages."),
    ] = None,
    budget_usd: Annotated[
        float | None,
        typer.Option(
            min=0,
            help="Lifetime ceiling for the original stage and recovery, within the study budget.",
        ),
    ] = None,
    approve_usd: ApproveUsd = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print machine-readable diagnoses.")
    ] = False,
) -> None:
    """Diagnose missing outcomes and continue saved buyer histories. Offline by default."""
    from brao.calibration.answer_recovery import recover_answers
    from brao.calibration.brief_study import load_briefs
    from brao.calibration.recovery_stages import recovery_stage

    _require_file(study_path)
    cfg, study = load_briefs(study_path, control_only=True)
    name = _provider(cfg, provider)
    selected = recovery_stage(
        study, name, box, stage, brief, buyer_mode, layout=layout, competitor=competitor
    )
    if selected.startswith("routes-"):
        from brao.calibration.company_check import saved_check_plan
        from brao.calibration.independent_orders import run_orders
        from brao.calibration.routed_scenarios import scenario_catalog
        from brao.category.scenario_policy import SurveyPaths

        if layout or competitor or budget_usd is not None or mention_review:
            raise ConfigError("select the saved scenario stage and use --approve-usd for recovery")
        cfg, study = load_briefs(study_path, routing_templates=True)
        plan = saved_check_plan(study, selected)
        if not plan:
            raise ConfigError("no saved scenarios plan")
        design = plan["design"]
        survey = SurveyPaths.model_validate(design["survey"]) if design["survey"] else None
        c = scenario_catalog(
            cfg,
            study,
            name,
            box,
            design["brief"],
            design["ending"],
            None if survey else design["scenario_ids"],
            survey,
            frozen_surveys=design.get("survey_modules"),
            buyer_mode=design["buyer_mode"],
        )
        result = asyncio.run(
            run_orders(
                study_path,
                cfg,
                study,
                provider=name,
                box=box,
                brief=c.brief,
                competitor=design["ending"],
                repeats=None,
                jobs=jobs,
                confidence=None,
                inherit_mode=False,
                dry_run=not apply,
                report_only=False,
                approve_usd=approve_usd,
                echo=lambda _: None,
                routed=c,
                repair=set(dialogue or []),
            )
        )
        assert result is not None
        if as_json:
            typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            estimate = result["estimated_usd_at_full_start_price"]
            typer.echo(
                f"{result['buyer_mode']} buyer | {result['eligible']} eligible saved dialogues "
                f"of {result['admitted']} starts. "
                f"Estimated at full-dialogue price: ${estimate:.2f}."
            )
            if apply:
                remaining = result["remaining"] if "remaining" in result else result["dialogues"]
                typer.echo(
                    f"Unresolved dialogues: {len(remaining)}. "
                    f"Spent ${result['invocation_spent_usd']:.4f}."
                )
        return
    cfg, study = load_briefs(study_path)
    from brao.calibration.company_check import saved_check_plan

    saved = saved_check_plan(study, selected)
    if saved is None:
        raise ConfigError("no saved orders for this selection")
    order_design = saved["design"]
    cfg = cfg.model_copy(update={"buyer_mode": order_design["buyer_mode"]})
    report = asyncio.run(
        recover_answers(
            study_path,
            cfg,
            study,
            provider=name,
            box=box,
            brief=order_design["brief"],
            layout=order_design["layout"],
            competitor=order_design["ending"],
            dialogues=set(dialogue) if dialogue else None,
            jobs=jobs,
            mention_review=mention_review,
            budget_usd=budget_usd,
            apply=apply,
            approve_usd=approve_usd,
            echo=lambda _: None,
        )
    )
    recovery = report["recovery"]
    items = recovery["unknowns"]
    result = {
        "study": cfg.name,
        "stage": report["stage"],
        "buyer_mode": order_design["buyer_mode"],
        "status": report["status"],
        "detail": report["detail"],
        "complete_starts": report["complete_starts"],
        "unfinished_starts": len(report["unfinished_dialogues"]),
        "unfinished_dialogues": report["unfinished_dialogues"],
        "resumable_starts": sum(item["resumable"] for item in report["unfinished_dialogues"]),
        "resumed_starts": report["resumed_starts"],
        "original_unknowns": len(items),
        "recovered": sum(i["status"] == "recovered" for i in items),
        "eligible": recovery["eligible"],
        "available_usd": report["available_usd"],
        "invocation_spent_usd": recovery["invocation_spent_usd"],
        "forecast": recovery["forecast"],
        "dialogues": items,
    }
    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        typer.echo(
            f"{cfg.name} | {result['buyer_mode']} buyer | {result['status']} | "
            f"{len(items)} originally unknown, "
            f"{result['recovered']} recovered, {result['eligible']} eligible in that group"
        )
        for item in items:
            typer.echo(f"Dialogue {item['dialogue']} | {item['status']} | {item['outcome']}")
            for step in item["steps"]:
                typer.echo(
                    f"  Turn {step['turn']} | {step['step']} | {step['cause']} | "
                    f"{step['error'] or step['status'] or 'no error detail'}"
                )
            if item["reason"]:
                typer.echo(f"  {item['reason']}")
        quote = recovery["forecast"]
        typer.echo(
            f"Remaining estimate ${quote['estimated_usd']:.4f} for "
            f"{quote['saved_answers_to_reextract']} saved-answer extractions, "
            f"{quote['remaining_selector_calls']} selector calls and "
            f"{quote['remaining_provider_turns']} provider turns. "
            f"This invocation ${result['invocation_spent_usd']:.4f}."
        )
        if result["detail"]:
            typer.echo(result["detail"])
        if result["unfinished_starts"]:
            typer.echo(
                f"{result['unfinished_starts']} assigned starts have no final receipt. "
                f"{result['resumable_starts']} can continue from their saved progress."
            )
            for row in result["unfinished_dialogues"]:
                typer.echo(
                    f"  Dialogue {row['dialogue']} | {row['status']} | "
                    f"{len(row['saved_replies'])} saved replies"
                )
                for step in row["steps"]:
                    typer.echo(f"    Turn {step['turn']} | {step['step']} | {step['cause']}")
            typer.echo(
                "Use --apply for started dialogues after resolving any provider issues. "
                "The original brao enumerate command also continues the full collection."
            )
        if result["resumed_starts"]:
            typer.echo(f"Completed {result['resumed_starts']} previously unfinished starts.")
    if recovery["exit_code"]:
        raise typer.Exit(recovery["exit_code"])


PairsOption = Annotated[
    int | None,
    typer.Option(
        "--pairs", min=1, help="Total fixed sample or sequential cap across all scenarios."
    ),
]
PairMethodOption = Annotated[
    Literal["fixed", "sequential"] | None,
    typer.Option(
        help="New studies default to fixed. Choose sequential for early stopping. "
        "Resume keeps the saved method."
    ),
]
PairWidthOption = Annotated[
    float | None,
    typer.Option(
        help="Precision goal in percentage points. Check at the fixed target or stop "
        "early with --method sequential."
    ),
]
PairJobsOption = Annotated[
    int | None,
    typer.Option(
        "--jobs",
        min=1,
        help="Concurrent pairs, up to the provider limit (default). Fixed runs refill "
        "free slots as budget allows. Sequential goals are checked after each batch. "
        "Use 1 to check after each pair.",
    ),
]
StageBudgetOption = Annotated[
    float | None,
    typer.Option("--budget-usd", min=0, help="Lifetime USD ceiling of this stage."),
]


@plan_app.command("mentions")
def plan_mentions_command(
    study_path: StudyArg = DEFAULT_STUDY,
    method: Annotated[
        MentionMethod | None,
        typer.Option(
            "--method", help="Save the measurement method in the study before collection."
        ),
    ] = None,
) -> None:
    """Show or set how the buyer study identifies company mentions. Runs offline."""
    from brao.calibration.brief_study import plan_mentions

    selected = plan_mentions(study_path, method)
    detail = (
        "names and aliases in the reply"
        if selected == "aliases"
        else "extractor classification with a quoted passage"
    )
    typer.echo(f"mention_method: {selected} ({detail})")


@plan_app.command("sample-size")
def plan_sample_size(
    report: Annotated[
        Path,
        typer.Argument(
            help="Study YAML, a saved scenario rate or an Agreement or A/B pilot report."
        ),
    ],
    scenario: ScenarioChoice = None,
    # Archived reports may name a retired provider. YAML plans still use _provider.
    provider: Annotated[str | None, typer.Option(help="Inferred for a single provider.")] = None,
    harness: Annotated[Literal["bb"] | None, typer.Option("--harness", hidden=True)] = None,
    turn: Annotated[str, typer.Option(help="One-based answer number, or final.")] = "final",
    metric: Annotated[
        str, typer.Option(help="recommended, mentioned, hits@K, verification:RULE or a web event.")
    ] = "recommended",
    denominator: Annotated[
        Literal["starts", "valid"],
        typer.Option(
            "--denominator", help="Per assigned start or per reply with a known selected event."
        ),
    ] = "starts",
    confidence: Annotated[float | None, typer.Option(help="Confidence level in percent.")] = None,
    half_width_pp: Annotated[
        float | None,
        typer.Option(
            "--half-width-pp",
            help="Target in percentage points. For a paired effect, bound both distances "
            "from the estimate. For a single rate, use half the full interval width.",
        ),
    ] = None,
    budget_usd: Annotated[
        float | None,
        typer.Option(
            "--budget-usd",
            help="Preview the sample affordable from a study plan or observed pilot costs.",
        ),
    ] = None,
    buyer_mode: BuyerModeChoice = None,
    enumerate_orders: Annotated[
        bool, typer.Option("--enumerate", help="Preview independent orders.")
    ] = False,
    brief: Annotated[str | None, typer.Option(help="Enumeration panel.")] = None,
    repeats: Annotated[
        int | None, typer.Option(min=1, help="Total planned repeats per arm.")
    ] = None,
) -> None:
    """Plan primary comparisons, a single rate or a fixed paired effect from a pilot."""
    from brao.calibration.sample_size import describe_sample_size

    if report.is_file() and report.suffix.lower() in (".yml", ".yaml"):
        if budget_usd is not None and (not math.isfinite(budget_usd) or budget_usd < 0):
            raise ConfigError("--budget-usd must be finite and nonnegative")
        if metric != "recommended" or turn != "final" or denominator != "starts":
            raise ConfigError("set the metrics and turns in analysis.primary_comparisons")
        if not enumerate_orders and brief:
            raise ConfigError("--brief requires --enumerate")
        _independent_dialogues(
            report,
            scenario=scenario,
            provider=provider,
            box=harness or "bb",
            confidence=confidence,
            repeats=repeats,
            dry_run=True,
            report_only=False,
            approve_usd=budget_usd,
            half_width_pp=half_width_pp,
            brief=brief,
            enumerate_orders=enumerate_orders,
            buyer_mode=buyer_mode,
            planning=True,
        )
        return
    if enumerate_orders or brief or repeats or buyer_mode:
        raise ConfigError("enumeration and repeats options require a buyer study YAML")
    describe_sample_size(
        report,
        provider,
        harness or "bb",
        scenario,
        denominator,
        5 if half_width_pp is None else half_width_pp,
        budget_usd,
        typer.echo,
        turn=turn,
        metric=metric,
        confidence=DEFAULT_CONFIDENCE if confidence is None else confidence,
    )


@check_app.command("compare-modes")
def check_compare_modes(
    study_path: StudyArg = DEFAULT_STUDY,
    *,
    provider: Annotated[
        ProviderName, typer.Option("--provider", help="One provider from the brief study.")
    ],
    harness: Annotated[Literal["bb"], typer.Option("--harness", hidden=True)] = "bb",
    tolerance_pp: Annotated[
        float | None,
        typer.Option(
            "--tolerance-pp",
            min=0,
            max=100,
            help="Largest acceptable RMSE in percentage points. Freezes before collection.",
        ),
    ] = None,
    confidence: ConfidenceOption = None,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
    report_only: Annotated[bool, typer.Option("--report-only")] = False,
) -> None:
    """Compare scripted and adaptive buyers on fresh native dialogues."""
    from brao.calibration.brief_study import load_briefs
    from brao.calibration.buyer_modes import run_modes

    _require_file(study_path)
    cfg, study = load_briefs(study_path)
    asyncio.run(
        run_modes(
            study_path,
            cfg,
            study,
            provider=provider,
            box=harness,
            tolerance_pp=tolerance_pp,
            confidence=confidence,
            dry_run=dry_run,
            report_only=report_only,
            approve_usd=approve_usd,
            echo=typer.echo,
        )
    )


@check_app.command("list-order")
def check_list_order(
    study_path: StudyArg = DEFAULT_STUDY,
    *,
    scenario: Annotated[str, typer.Option(help="One staged path, e.g. order_entry/order_1.")],
    clause: Annotated[str, typer.Option(help="Module ID with reviewed list_items.")],
    blocks: Annotated[
        int | None,
        typer.Option(min=1, help="Balanced blocks; defaults to one or the frozen count."),
    ] = None,
    confidence: ConfidenceOption = None,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
    report_only: Annotated[bool, typer.Option("--report-only")] = False,
) -> None:
    """Measure item order within one buyer message in fresh native dialogues."""
    from brao.calibration.brief_study import load_briefs
    from brao.calibration.buyer_modes import run_modes
    from brao.calibration.list_order import prepare_list_order

    _require_file(study_path)
    cfg, base = load_briefs(study_path)
    study, focus = prepare_list_order(cfg, base, scenario, clause)
    asyncio.run(
        run_modes(
            study_path,
            cfg,
            study,
            scripted_pair=cfg.buyer_mode == "scripted",
            list_order=focus,
            blocks=blocks,
            confidence=confidence,
            dry_run=dry_run,
            report_only=report_only,
            approve_usd=approve_usd,
            echo=typer.echo,
        )
    )


@check_app.command("control")
def check_control(
    study_path: StudyArg = DEFAULT_STUDY,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
    report_only: Annotated[bool, typer.Option("--report-only")] = False,
    retry_extraction: Annotated[
        bool,
        typer.Option(
            "--retry-extraction", help="Retry failed vendor extraction on saved control answers."
        ),
    ] = False,
) -> None:
    """Run the native control, discover competitors and verify configured facts in the replies."""
    from brao.calibration.brief_control import run_control

    _require_file(study_path)
    asyncio.run(
        run_control(
            study_path,
            dry_run=dry_run,
            report_only=report_only,
            approve_usd=approve_usd,
            retry_extraction=retry_extraction,
            echo=typer.echo,
        )
    )


def _selected_dialogues(
    study_path: Path,
    kind: Literal["smoke", "agreement"],
    provider: str | None,
    box: Literal["bb", "wb", "both"],
    scenarios: list[str] | None,
    repeats: int | None,
    buyer_mode: str | None,
    confidence: float | None,
    dry_run: bool,
    report_only: bool,
    approve_usd: float | None,
) -> None:
    from brao.calibration.brief_study import load_briefs
    from brao.calibration.buyer_modes import ScenarioSelection, run_modes
    from brao.calibration.company_check import collection_stage, saved_check_plan

    cfg, study = load_briefs(study_path, control_only=kind == "smoke")
    name = _provider(cfg, provider)
    if kind == "smoke" and not cfg.single_message_control:
        from brao.calibration.brief_control import study_costs
        from brao.calibration.independent_orders import run_orders
        from brao.calibration.routed_scenarios import scenario_catalog

        _, slots = load_briefs(study_path, routing_templates=True)
        chosen_ids = list(
            dict.fromkeys(
                [cfg.control, next((k for k in cfg.scenarios if k != cfg.control), cfg.control)]
            )
        )
        smoke_boxes: tuple[Literal["bb", "wb"], ...] = ("bb", "wb") if box == "both" else (box,)
        initial = study_costs(slots).total
        limit = cfg.budget.confirm_above_usd if approve_usd is None else approve_usd
        for arm in smoke_boxes:
            smoke_stage, smoke_mode = collection_stage(
                slots,
                f"smoke-routes-{name}-{arm}",
                buyer_mode or cfg.buyer_mode,
                saved_only=report_only,
            )
            routes = scenario_catalog(
                cfg,
                slots,
                name,
                arm,
                None,
                None,
                chosen_ids,
                None,
                buyer_mode=smoke_mode,
            )
            routes.stage = smoke_stage
            asyncio.run(
                run_orders(
                    study_path,
                    cfg,
                    slots,
                    provider=name,
                    box=arm,
                    brief=None,
                    competitor=None,
                    repeats=1,
                    jobs=None,
                    confidence=confidence,
                    inherit_mode=False,
                    dry_run=dry_run,
                    report_only=report_only,
                    approve_usd=max(0.0, limit - (study_costs(slots).total - initial)),
                    echo=typer.echo,
                    routed=routes,
                )
            )
        return
    if kind == "smoke":
        cfg, study = load_briefs(study_path)
    if kind == "smoke" and box == "both" and len(cfg.providers) == 1:
        # A paired smoke measures both boxes and prices the main agreement study.
        from brao.calibration.brief_study import run_briefs

        asyncio.run(
            run_briefs(
                study_path,
                buyer_mode=buyer_mode,
                confidence=confidence,
                smoke=True,
                dry_run=dry_run,
                report_only=report_only,
                approve_usd=approve_usd,
                echo=typer.echo,
            )
        )
        return
    chosen = tuple(dict.fromkeys(scenarios or []))
    if kind != "smoke" and not chosen:
        explicit = {f"{b.id}/{key}" for b in cfg.panels for key in (b.schedules or {})}
        ends = [t for t in study.buyer_turns.values() if t.final]
        chosen = tuple(key for t in ends if (key := f"{t.brief}/{t.scenario}") in explicit)
        if not chosen:
            raise ConfigError(
                "select a reviewed --scenario (repeatable): "
                + ", ".join(f"{t.brief}/{t.scenario}" for t in ends)
            )
    selection = ScenarioSelection(
        kind, name, ("bb", "wb") if box == "both" else (box,), chosen, repeats
    )
    mode = buyer_mode
    saved = saved_check_plan(study, selection.stage)
    if saved:
        mode = mode or next(iter(saved["design"]["modes"].values()))
        selection = replace(selection, repeats=repeats or saved["design"]["max_rounds"])
    else:
        mode = mode or cfg.buyer_mode
    asyncio.run(
        run_modes(
            study_path,
            cfg,
            study,
            provider=name,
            selection=selection,
            scripted_pair=mode == "scripted",
            smoke=kind == "smoke",
            confidence=confidence,
            dry_run=dry_run,
            report_only=report_only,
            approve_usd=approve_usd,
            echo=typer.echo,
        )
    )


@check_app.command("smoke")
def check_smoke(
    study_path: StudyArg = DEFAULT_STUDY,
    provider: ProviderChoice = None,
    box: BoxChoice = "bb",
    buyer_mode: BuyerModeChoice = None,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
    report_only: Annotated[bool, typer.Option("--report-only")] = False,
) -> None:
    """Try the selected control and a buyer path with native search."""
    _selected_dialogues(
        study_path,
        "smoke",
        provider,
        box,
        None,
        None,
        buyer_mode,
        None,
        dry_run,
        report_only,
        approve_usd,
    )


PrimaryWidth = Annotated[
    float | None,
    typer.Option(
        "--half-width-pp", help="Target half-width for planned comparisons in percentage points."
    ),
]


def _planning_config(cfg: BriefStudy, budget_usd: float | None) -> BriefStudy:
    if cfg.analysis:
        return cfg
    if budget_usd is None:
        raise ConfigError("add analysis.primary_comparisons to the study before planning")
    from brao.config.analysis import AnalysisPlan, PrimaryComparison

    typer.echo(
        "No analysis configured. Illustrative fixed design for final recommendations "
        "across all selected pairs. Add analysis.primary_comparisons before collecting "
        "to use this design."
    )
    proposed = AnalysisPlan(
        method="fixed", primary_comparisons=[PrimaryComparison(metric="recommended")]
    )
    return cfg.model_copy(update={"analysis": proposed})


def _primary_width(cfg: BriefStudy, width: float | None) -> BriefStudy:
    if width is None:
        return cfg
    spec = cfg.analysis
    if not spec or not 0 < width < 100:
        raise ConfigError("--half-width-pp requires analysis and a target between 0 and 100 pp")
    if spec.half_width_pp not in (None, width) or (spec.method == "fixed" and spec.repeats):
        raise ConfigError("--half-width-pp conflicts with the configured analysis target")
    return cfg.model_copy(update={"analysis": spec.model_copy(update={"half_width_pp": width})})


@run_app.command("scenarios")
def run_scenarios(
    study_path: StudyArg = DEFAULT_STUDY,
    scenario: ScenarioChoice = None,
    buyer_mode: BuyerModeChoice = None,
    survey: Annotated[
        Path | None, typer.Option(help="Frozen paths from plan google-forms.")
    ] = None,
    provider: ProviderChoice = None,
    box: BoxChoice = "bb",
    repeats: Annotated[
        int | None,
        typer.Option(min=1, help="Total starts per assigned scenario, or total survey draws."),
    ] = None,
    jobs: Annotated[int | None, typer.Option(min=1)] = None,
    confidence: ConfidenceOption = None,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
    report_only: Annotated[bool, typer.Option("--report-only")] = False,
    half_width_pp: PrimaryWidth = None,
) -> None:
    """Follow named scenarios or a frozen survey and verify configured facts in the funnel."""
    _independent_dialogues(
        study_path,
        scenario=scenario,
        buyer_mode=buyer_mode,
        survey=survey,
        provider=provider,
        box=box,
        repeats=repeats,
        jobs=jobs,
        confidence=confidence,
        dry_run=dry_run,
        approve_usd=approve_usd,
        report_only=report_only,
        half_width_pp=half_width_pp,
    )


def _independent_dialogues(
    study_path: Path,
    *,
    scenario: list[str] | None = None,
    provider: str | None,
    box: Literal["bb", "wb"],
    repeats: int | None,
    confidence: float | None,
    dry_run: bool,
    approve_usd: float | None,
    report_only: bool,
    half_width_pp: float | None,
    jobs: int | None = None,
    survey: Path | None = None,
    enumerate_orders: bool = False,
    brief: str | None = None,
    competitor: str | None = None,
    buyer_mode: Literal["adaptive", "scripted"] | None = None,
    planning: bool = False,
) -> None:
    from brao.calibration.brief_study import load_briefs
    from brao.calibration.independent_orders import run_orders
    from brao.calibration.routed_scenarios import scenario_catalog
    from brao.category.scenario_policy import SurveyPaths

    if enumerate_orders and scenario:
        raise ConfigError(
            "--enumerate uses all reviewed orders for a brief. Select one with --brief."
        )
    cfg, study = load_briefs(study_path, routing_templates=not enumerate_orders)
    if planning:
        cfg = _planning_config(cfg, approve_usd)
    cfg = _primary_width(cfg, half_width_pp)
    if buyer_mode is not None:
        cfg = cfg.model_copy(update={"buyer_mode": buyer_mode})
    name = _provider(cfg, provider)
    routed = (
        None
        if enumerate_orders
        else scenario_catalog(
            cfg,
            study,
            name,
            box,
            None,
            None,
            scenario,
            SurveyPaths.load(survey) if survey else None,
            buyer_mode=cfg.buyer_mode,
            saved_only=report_only,
        )
    )
    asyncio.run(
        run_orders(
            study_path,
            cfg,
            study,
            provider=name,
            box=box,
            brief=brief,
            competitor=competitor,
            repeats=repeats,
            jobs=jobs,
            confidence=confidence,
            inherit_mode=enumerate_orders and report_only,
            dry_run=dry_run,
            report_only=report_only,
            approve_usd=approve_usd,
            echo=typer.echo,
            routed=routed,
            budget_preview=planning and approve_usd is not None,
        )
    )


@plan_app.command("google-forms")
def import_google_forms(
    study_or_source: Annotated[
        str,
        typer.Argument(help="Form, folder or CSV source, or a study file followed by the source."),
    ],
    source: Annotated[
        str | None, typer.Argument(help="Survey source when an explicit study file is supplied.")
    ] = None,
    *,
    out: Annotated[Path, typer.Option(help="Save reviewed survey paths as a local snapshot.")],
    step: Annotated[
        list[str],
        typer.Option(
            "--step", help="Column title or Google question ID in buyer turn order. Repeat."
        ),
    ],
    mapping: Annotated[
        Path | None,
        typer.Option(
            help="YAML mapping answer text to module IDs, @stop, @decision, @continue or @unknown."
        ),
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print path counts and shares as JSON.")
    ] = False,
    form: Annotated[
        str | None, typer.Option(help="Form ID to select from a multi-form folder.")
    ] = None,
) -> None:
    """Import individual buyer sequences and preview their counts before a study."""
    from brao.category.forms_survey import import_survey
    from brao.category.scenario_policy import write_survey

    study_path = DEFAULT_STUDY if source is None else Path(study_or_source)
    source = study_or_source if source is None else source
    root, _ = _load_valid(study_path, ConfigKind.STUDY)
    assert isinstance(root.model, BriefStudy)
    result = import_survey(source, root.model, step, mapping, form)
    write_survey(out, result)
    total = sum(row.count for row in result.paths)
    paths = []
    for row in sorted(result.paths, key=lambda row: -row.count):
        modules = row.topics if row.ending in {"continue", "stop"} else [*row.topics, row.ending]
        paths.append(
            {
                **row.model_dump(),
                "scenario": modules or None,
                "share_pct": 100 * row.count / total,
            }
        )
    if json_output:
        typer.echo(
            json.dumps(
                {
                    "snapshot": str(out),
                    "complete": total,
                    "incomplete": result.incomplete_responses,
                    "stop_offered": result.permits_stop,
                    "paths": paths,
                },
                ensure_ascii=False,
            )
        )
        return
    typer.echo(f"{total} complete responses · {result.incomplete_responses} incomplete")
    for item in paths:
        modules = item["scenario"]
        priority = json.dumps(modules, ensure_ascii=False) if modules else "(no buyer question)"
        typer.echo(
            f"{item['count']}/{total} · {item['share_pct']:.1f}% · {priority} "
            f"· ending {item['ending']}"
        )
    typer.echo(f"Saved survey paths: {out}")


@app.command("enumerate")
def enumerate_scenarios(
    study_path: StudyArg = DEFAULT_STUDY,
    provider: ProviderChoice = None,
    box: BoxChoice = "bb",
    brief: Annotated[str | None, typer.Option(help="Enumeration panel ID.")] = None,
    competitor: Annotated[
        str | None, typer.Option(help="Named ending for the chosen orders.")
    ] = None,
    buyer_mode: BuyerModeChoice = None,
    repeats: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Total repeats per order, including saved repeats.",
        ),
    ] = None,
    jobs: Annotated[
        int | None,
        typer.Option(min=1, help="Concurrent independent dialogues."),
    ] = None,
    confidence: ConfidenceOption = None,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
    report_only: Annotated[bool, typer.Option("--report-only")] = False,
    half_width_pp: PrimaryWidth = None,
) -> None:
    """Start a fresh dialogue for each order of the enumerated modules."""
    _independent_dialogues(
        study_path,
        provider=provider,
        box=box,
        repeats=repeats,
        jobs=jobs,
        confidence=confidence,
        dry_run=dry_run,
        approve_usd=approve_usd,
        report_only=report_only,
        half_width_pp=half_width_pp,
        enumerate_orders=True,
        brief=brief,
        competitor=competitor,
        buyer_mode=buyer_mode,
    )


@run_app.command("agreement")
def run_agreement(
    study_path: StudyArg = DEFAULT_STUDY,
    *,
    box: Annotated[Literal["graybox"], typer.Option("--box", help="Compare graybox to native.")],
    native_report: Annotated[
        Path,
        typer.Option("--native-report", help="Native OpenAI or Anthropic scenario report."),
    ],
    scenario: GrayboxScenario,
    provider: ProviderChoice = None,
    goal: Annotated[
        Literal["equivalence", "precision"] | None,
        typer.Option(help="Agreement goal. New studies default to equivalence."),
    ] = None,
    method: PairMethodOption = None,
    metric: Annotated[
        str, typer.Option(help="recommended, mentioned, configured hits@K or verification:RULE.")
    ] = "recommended",
    turn: Annotated[str, typer.Option(help="final or a positive answer number.")] = "final",
    half_width_pp: PairWidthOption = None,
    original_page: Annotated[
        list[str] | None,
        typer.Option(help="Freeze an original page from URL=FILE. Repeat for multiple URLs."),
    ] = None,
    margin_pp: Annotated[
        float | None, typer.Option(help="Maximum absolute difference for equivalence.")
    ] = None,
    pairs: PairsOption = None,
    jobs: PairJobsOption = None,
    budget_usd: StageBudgetOption = None,
    confidence: ConfidenceOption = None,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
    report_only: Annotated[bool, typer.Option("--report-only")] = False,
) -> None:
    """Check graybox against native separately for each assigned scenario on the original pages."""
    from brao.calibration.brief_study import load_briefs
    from brao.calibration.funnel_reader import read_funnel
    from brao.calibration.graybox import run_graybox
    from brao.calibration.order_funnel_query import OrderFunnel

    seed = read_funnel(native_report)
    cfg, study = load_briefs(
        study_path,
        paired_scenarios=None if isinstance(seed, OrderFunnel) else scenario,
        native_report=seed.data,
    )
    asyncio.run(
        run_graybox(
            None,
            cfg,
            study,
            native_report,
            scenario,
            source_report=seed,
            requested_provider=provider,
            pairs=pairs,
            jobs=jobs,
            goal=goal,
            method=method,
            metric=metric,
            turn=turn,
            original_pages=original_page,
            margin_pp=margin_pp,
            half_width_pp=half_width_pp,
            confidence=confidence,
            approve_usd=approve_usd,
            budget_usd=budget_usd,
            dry_run=dry_run,
            report_only=report_only,
            echo=typer.echo,
        )
    )


@facts_app.command("init")
def check_facts_init(
    study_path: StudyArg = DEFAULT_STUDY,
    *,
    out: Annotated[Path, typer.Option("--out", help="New private draft YAML file.")],
    intake: Annotated[
        Path | None,
        typer.Option("--intake", help="Seller YAML or responses saved by the coding agent."),
    ] = None,
) -> None:
    """Start a draft from the seller's statements. Local, with zero API cost."""
    from brao.calibration.fact_sheets import init_sheet

    sheet = init_sheet(study_path, out, intake)
    label = "fact" if len(sheet.facts) == 1 else "facts"
    typer.echo(f"Saved {out} with {len(sheet.facts)} {label} for review.")


@facts_app.command("discover")
def check_facts_discover(
    study_path: StudyArg = DEFAULT_STUDY,
    *,
    out: Annotated[Path, typer.Option("--out", help="New private draft YAML file.")],
    model: Annotated[
        str, typer.Option("--model", help="Priced provider/model ID for extracting facts.")
    ],
    source: Annotated[
        list[str] | None,
        typer.Option(
            "--source",
            help="Supplied document or public URL. Repeatable. Defaults to the target URL.",
        ),
    ] = None,
    draft: Annotated[
        Path | None,
        typer.Option("--draft", help="Existing seller or research sheet to supplement."),
    ] = None,
    web: Annotated[
        bool, typer.Option("--web/--no-web", help="Look for additional public sources.")
    ] = True,
    engine: Annotated[
        str | None,
        typer.Option(
            "--engine",
            help="Search engine from search_engines for discovering additional sources.",
        ),
    ] = None,
    max_pages: Annotated[
        int,
        typer.Option(
            "--max-pages", min=1, max=10, help="Maximum distinct additional pages from search."
        ),
    ] = 4,
    topic: Annotated[
        str, typer.Option("--topic", help="Optional public topic for search queries.")
    ] = "",
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
) -> None:
    """Research additional product evidence and conflicts."""
    from brao.calibration.fact_research import discover

    asyncio.run(
        discover(
            study_path,
            out,
            model,
            source or [],
            draft,
            web=web,
            engine_name=engine,
            max_pages=max_pages,
            topic=topic,
            dry_run=dry_run,
            approve_usd=approve_usd,
            echo=typer.echo,
        )
    )


@facts_app.command("confirm")
def check_facts_confirm(
    study_or_draft: Annotated[
        Path, typer.Argument(help="Reviewed draft, or a study file followed by its draft.")
    ],
    draft: Annotated[
        Path | None, typer.Argument(help="Reviewed draft when an explicit study file is supplied.")
    ] = None,
    *,
    out: Annotated[Path, typer.Option("--out", help="New confirmed YAML file.")],
    by: Annotated[str, typer.Option("--by", help="Name of the person who approved the claims.")],
    accept: Annotated[
        list[str] | None,
        typer.Option(
            "--accept",
            help="Accept a fact ID. Repeat to select a subset. Defaults to all listed facts.",
        ),
    ] = None,
) -> None:
    """Save the approved facts after checking evidence locators. Local, with zero API cost."""
    from brao.calibration.fact_sheets import confirm_sheet

    study_path = DEFAULT_STUDY if draft is None else study_or_draft
    draft = study_or_draft if draft is None else draft
    sheet = confirm_sheet(study_path, draft, out, by, accept or [])
    typer.echo(
        f"Confirmed by {sheet.confirmed_by}. Set facts.sheet in the page study to {out.resolve()}."
    )


@check_app.command("propose")
def check_propose(
    study_path: StudyArg = DEFAULT_STUDY,
    *,
    page: Annotated[
        Path | None,
        typer.Option(
            "--page",
            help="Original snapshot for target.url. A named hypothesis lists its own page files.",
        ),
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Authoring model for pages without a supplied B.")
    ] = None,
    review_model: Annotated[
        str | None,
        typer.Option(
            "--review-model",
            help="Fact-check page edits. Required unless the author has a configured extractor.",
        ),
    ] = None,
    review_max_tokens: Annotated[
        int | None,
        typer.Option(
            "--review-max-tokens",
            min=1,
            help="Hard output limit per factual review, including retries.",
        ),
    ] = None,
    variants: Annotated[
        int, typer.Option("--variants", min=1, help="Number of distinct hypotheses.")
    ] = 1,
    confidence: ConfidenceOption = None,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
) -> None:
    """Prepare or review page edits against confirmed facts before a graybox test."""
    from brao.calibration.proposals import propose

    asyncio.run(
        propose(
            study_path,
            page,
            model,
            variants,
            review_model=review_model,
            review_max_tokens=review_max_tokens,
            confidence=confidence,
            dry_run=dry_run,
            approve_usd=approve_usd,
            echo=typer.echo,
        )
    )


@study_app.command("test")
def study_test(
    study_path: StudyArg = DEFAULT_STUDY,
    *,
    buyer_check: Annotated[
        Path, typer.Option("--buyer-check", help="Buyer study with the reviewed scenario.")
    ],
    graybox: Annotated[
        Path, typer.Option("--graybox", help="Native OpenAI or Anthropic scenario report.")
    ],
    scenario: GrayboxScenario,
    weighting: Annotated[
        Literal["equal", "repeats"],
        typer.Option(
            help="Give each scenario equal weight or weight by assigned pairs, including unknowns."
        ),
    ] = "equal",
    provider: ProviderChoice = None,
    goal: Annotated[
        Literal["improvement", "precision"] | None,
        typer.Option(help="A/B goal. New studies default to improvement."),
    ] = None,
    method: PairMethodOption = None,
    metric: Annotated[
        str, typer.Option(help="recommended, mentioned, configured hits@K or verification:RULE.")
    ] = "recommended",
    turn: Annotated[str, typer.Option(help="final or a positive answer number.")] = "final",
    half_width_pp: PairWidthOption = None,
    pairs: PairsOption = None,
    jobs: PairJobsOption = None,
    budget_usd: StageBudgetOption = None,
    confidence: ConfidenceOption = None,
    dry_run: DryRun = False,
    approve_usd: ApproveUsd = None,
    report_only: Annotated[bool, typer.Option("--report-only")] = False,
    mde_pp: Annotated[
        float | None,
        typer.Option(
            "--mde-pp",
            help="Advanced. Minimum net gain in final recommendations (percentage points).",
        ),
    ] = None,
    discordance_pct: Annotated[
        float | None,
        typer.Option(
            "--discordance-pct",
            help="Advanced. Expected pairs with a recommendation in only one arm (%).",
        ),
    ] = None,
    power: Annotated[
        float | None,
        typer.Option(
            "--power",
            help="Advanced. Target fixed-sample power (%). Defaults to 80.",
        ),
    ] = None,
) -> None:
    """Compare original and reviewed pages in a paired graybox A/B test."""
    from brao.calibration.brief_study import load_briefs
    from brao.calibration.funnel_reader import read_funnel
    from brao.calibration.graybox import run_graybox
    from brao.calibration.order_funnel_query import OrderFunnel

    seed = read_funnel(graybox)
    cfg, study = load_briefs(
        buyer_check,
        paired_scenarios=None if isinstance(seed, OrderFunnel) else scenario,
        native_report=seed.data,
    )
    asyncio.run(
        run_graybox(
            study_path,
            cfg,
            study,
            graybox,
            scenario,
            source_report=seed,
            weighting=weighting,
            requested_provider=provider,
            goal=goal,
            method=method,
            metric=metric,
            turn=turn,
            half_width_pp=half_width_pp,
            pairs=pairs,
            jobs=jobs,
            mde_pp=mde_pp,
            discordance_pct=discordance_pct,
            power=power,
            confidence=confidence,
            approve_usd=approve_usd,
            budget_usd=budget_usd,
            dry_run=dry_run,
            report_only=report_only,
            echo=typer.echo,
        )
    )


@report_app.command("funnel")
def report_funnel(
    study_path: Annotated[
        Path,
        typer.Argument(
            metavar="[STUDY_OR_REPORT]",
            help="Defaults to ./study.yml. With --out, supply a saved report folder or JSON.",
        ),
    ] = DEFAULT_STUDY,
    stage: Annotated[
        Literal["scenarios", "enumerate", "control", "smoke"],
        typer.Option("--stage"),
    ] = "scenarios",
    provider: ProviderChoice = None,
    buyer_mode: SavedBuyerMode = None,
    box: BoxChoice = "bb",
    scenario: ScenarioChoice = None,
    brief: Annotated[
        str | None, typer.Option(help="Enumeration panel in a saved Enumerate study.")
    ] = None,
    competitor: Annotated[
        str | None, typer.Option(help="Named ending of a saved Enumerate study.")
    ] = None,
    survey: Annotated[
        Path | None, typer.Option(help="Frozen survey used for a scenarios run.")
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(help="Export the viewer and report.json to this directory."),
    ] = None,
) -> None:
    """Publish a report folder from saved replies or export a saved report."""
    if buyer_mode and (out is not None or stage == "control"):
        raise ConfigError("--buyer-mode selects a saved buyer collection in a study YAML")
    if out is not None:
        from brao.calibration.funnel_graph import write_graph_report
        from brao.calibration.funnel_reader import QuestionGraph, order_archive, read_funnel
        from brao.calibration.order_report import write_order_report
        from brao.calibration.scenario_funnel import ScenarioFunnel, write_scenario_report

        if (
            stage not in ("scenarios", "enumerate")
            or provider
            or scenario
            or brief
            or competitor
            or survey
        ):
            raise ConfigError("the saved report already selects the study, stage, provider and box")
        if (out.exists() and not out.is_dir()) or (
            not out.exists() and out.suffix.lower() in {".html", ".htm", ".json"}
        ):
            raise ConfigError("use --out DIRECTORY for funnel.html and report.json")
        graph = read_funnel(study_path)
        if stage == "enumerate" and isinstance(graph, (ScenarioFunnel, QuestionGraph)):
            raise ConfigError("--stage enumerate requires a saved independent-order report")
        if isinstance(graph, ScenarioFunnel):
            write_scenario_report(out, graph.data)
        elif isinstance(graph, QuestionGraph):
            write_graph_report(out, graph.data)
        else:
            archive = order_archive(study_path, graph)
            snapshot = {**graph.data, "web": {**archive.get("web", {}), **graph.data["web"]}}
            for key in ("texts", "question_graph", "company_name"):
                if key in archive:
                    snapshot[key] = archive[key]
            write_order_report(out, snapshot)
        typer.echo(f"Report folder: {out}")
        return
    if stage != "scenarios" and scenario:
        raise ConfigError("--scenario selects a named scenario report")
    if brief and stage != "enumerate":
        raise ConfigError("--brief selects an enumeration report")
    if competitor and stage != "enumerate":
        raise ConfigError("--competitor selects an Enumerate report")
    if survey and stage != "scenarios":
        raise ConfigError("--survey applies to scenarios")
    if stage == "control":
        if provider:
            raise ConfigError("the native control uses the providers in the study")
        check_control(study_path, report_only=True)
    elif stage == "smoke":
        check_smoke(study_path, provider, box, buyer_mode=buyer_mode, report_only=True)
    elif stage == "scenarios":
        run_scenarios(
            study_path,
            scenario=scenario,
            buyer_mode=buyer_mode,
            survey=survey,
            provider=provider,
            box=box,
            report_only=True,
        )
    elif stage == "enumerate":
        enumerate_scenarios(
            study_path,
            buyer_mode=buyer_mode,
            provider=provider,
            box=box,
            brief=brief,
            competitor=competitor,
            report_only=True,
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code (never calls sys.exit)."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        result = app(args=args, prog_name="brao", standalone_mode=False)
    except BraoError as exc:
        typer.echo(redact(f"error: {exc}"), err=True)
        return int(exc.exit_code)
    except typer.Exit as exc:
        return int(exc.exit_code)
    except typer.Abort:
        typer.echo("aborted", err=True)
        return int(ExitCode.ERROR)
    except typer.TyperException as exc:  # usage errors: bad option, missing argument, ...
        ctx = getattr(exc, "ctx", None)
        if ctx is not None:
            typer.echo(ctx.get_usage(), err=True)
        typer.echo(redact(f"error: {exc.format_message()}"), err=True)
        return int(ExitCode.ERROR)
    except Exception as exc:
        if os.environ.get("BRAO_DEBUG"):
            raise
        # No traceback by default: it could carry config values.
        typer.echo(redact(f"internal error: {type(exc).__name__}: {exc}"), err=True)
        typer.echo("set BRAO_DEBUG=1 to see the traceback", err=True)
        return int(ExitCode.ERROR)
    return result if isinstance(result, int) else int(ExitCode.OK)


def run() -> NoReturn:
    sys.exit(main())
