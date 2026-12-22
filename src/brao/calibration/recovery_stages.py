"""Select saved Scenarios and Enumerate runs for recovery."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Connection, select

from brao.calibration.buyer_tree import Box
from brao.category.scenario_policy import SCENARIO_METHOD
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.db import open_engine

Record = dict[str, Any]


def recovery_stage(
    study: Study,
    provider: str,
    box: Box,
    stage: str | None,
    brief: str | None,
    buyer_mode: str | None = None,
    *,
    layout: str | None = None,
    competitor: str | None = None,
) -> str:
    """Preserve the single-study shortcut and disambiguate multiple frozen selections."""
    from brao.calibration.company_check import collection_mode

    db = storage_paths(study.calibration).db
    if not db.is_file():
        raise ConfigError("no saved dialogues for this selection")
    routes: list[str] = []
    orders: list[str] = []
    modes = {}
    engine = open_engine(db, read_only=True)
    try:
        with engine.connect() as conn:
            for name, plan in conn.execute(
                select(t.check_plans.c.stage, t.check_plans.c.plan).where(
                    t.check_plans.c.experiment == study.cal.experiment.name
                )
            ):
                d = plan.get("design", {})
                mode = collection_mode(d)
                if buyer_mode is not None and mode != buyer_mode:
                    continue
                modes[name] = mode
                if (
                    name.startswith("routes-")
                    and d.get("method") == SCENARIO_METHOD
                    and d.get("provider") == provider
                    and d.get("harness") == box
                    and (brief is None or d["brief"] == brief)
                ):
                    routes.append(name)
                elif (
                    name.startswith("orders-")
                    and d.get("method") == "balanced-independent-orders-v1"
                    and (layout is None or d.get("layout") == layout)
                    and (
                        competitor is None
                        or (d.get("ending") or "").casefold() == competitor.casefold()
                    )
                    and d.get("provider") == provider
                    and d.get("harness") == box
                    and (brief is None or d.get("brief") == brief)
                ):
                    orders.append(name)
    finally:
        engine.dispose()
    if stage in [*routes, *orders]:
        assert stage is not None
        return stage
    if stage == "scenarios":
        choices = routes
    elif stage == "enumerate":
        choices = orders
    elif stage is None:
        choices = [*routes, *orders]
    else:
        raise ConfigError("choose --stage scenarios, enumerate or a saved stage ID")
    if len(choices) == 1:
        return choices[0]
    if not choices:
        raise ConfigError("no saved buyer collection for this stage, provider, box and brief")
    if len({modes[c] for c in choices}) > 1:
        raise ConfigError("choose --stage and --buyer-mode adaptive or --buyer-mode scripted")
    raise ConfigError("choose --stage from: " + ", ".join(sorted(choices)))


def saved_buyer_steps(
    conn: Connection, study: str, provider: str, box: Box, phase: str
) -> dict[str, Record]:
    runs = t.runs.c
    records = {
        r["run_key"]: dict(r)
        for r in conn.execute(
            select(t.runs).where(
                runs.experiment == study,
                runs.provider == provider,
                runs.harness == box,
                runs.phase.in_((phase, phase + "-selector", phase + "-extraction")),
            )
        ).mappings()
    }
    for key, attrs in conn.execute(
        select(t.events.c.run_key, t.events.c.attributes)
        .join(t.runs, runs.run_key == t.events.c.run_key)
        .where(
            runs.experiment == study,
            runs.provider == provider,
            runs.phase == phase,
            runs.harness == box,
            t.events.c.attempt == runs.attempt,
            t.events.c.name == f"{box}.extraction",
        )
        .order_by(t.events.c.end)
    ):
        records[key]["diagnostics"] = attrs
    return records
