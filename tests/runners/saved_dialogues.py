"""Build a small stored-order fixture with the suite's offline provider implementations."""

import asyncio
import json

from brao import cli as commands
from brao.calibration.brief_study import run_briefs
from tests.runners.research_cases import captured


def saved(out):
    return json.loads(next(out.glob("orders-*_report.json")).read_text())


def store_dialogues(path, box="bb", mode=None):
    """Populate one complete enumeration block with the offline provider implementations."""
    captured(
        commands.enumerate_scenarios,
        path,
        provider="openai",
        box=box,
        repeats=1,
        jobs=1,
        approve_usd=5,
        buyer_mode=mode,
    )


def paired_protocol(
    path, *, smoke=False, dry_run=False, report_only=False, approve_usd=None, **options
):
    """Exercise the paired buyer protocol with the suite's offline providers."""
    lines = []
    asyncio.run(
        run_briefs(
            path,
            smoke=smoke,
            dry_run=dry_run,
            report_only=report_only,
            approve_usd=approve_usd,
            echo=lines.append,
            **options,
        )
    )
    return "\n".join(lines)
