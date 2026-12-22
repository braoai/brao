"""Offline regression fixtures for research workflows outside the public CLI."""

import asyncio
from contextlib import redirect_stdout
from io import StringIO

from brao.calibration.brief_study import load_briefs
from brao.calibration.bundle_study import run_bundle_study
from brao.calibration.company import company_stage
from brao.calibration.scenario_pairs import run_scenario_pairs
from brao.cli import _provider, _selected_dialogues


def captured(function, *args, **kwargs):
    output = StringIO()
    with redirect_stdout(output):
        function(*args, **kwargs)
    return output.getvalue()


def bundle_study(path, *, box="bb", dry_run=False, **options):
    cfg, study = load_briefs(path)
    lines = []
    asyncio.run(
        run_bundle_study(
            path,
            cfg,
            study,
            provider=_provider(cfg, None),
            box=box,
            brief=None,
            layout=None,
            competitor=None,
            budget_usd=options.pop("budget_usd", None),
            confidence=options.pop("confidence", None),
            tolerance_pp=None,
            dry_run=dry_run,
            compare_order_prices=dry_run,
            report_only=options.pop("report_only", False),
            approve_usd=options.pop("approve_usd", None),
            echo=lines.append,
            **options,
        )
    )
    return "\n".join(lines)


def whitebox_pairs(path, *, scenarios, **options):
    cfg, study = load_briefs(path, paired_scenarios=scenarios)
    lines = []
    asyncio.run(
        run_scenario_pairs(
            path,
            cfg,
            study,
            provider=_provider(cfg, None),
            scenarios=scenarios,
            echo=lines.append,
            **options,
        )
    )
    return "\n".join(lines)


def whitebox_screen(path, *, fact=None, **options):
    lines = []
    asyncio.run(
        company_stage(path, fact_id=fact, generated=fact is None, echo=lines.append, **options)
    )
    return "\n".join(lines)


def paired_tree(path, *, scenarios, pairs=None, buyer_mode=None, report_only=False, dry_run=False):
    return captured(
        _selected_dialogues,
        path,
        "agreement",
        None,
        "both",
        scenarios,
        pairs,
        buyer_mode,
        None,
        dry_run,
        report_only,
        None,
    )
