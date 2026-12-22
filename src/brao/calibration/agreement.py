"""Budget-limited cumulative BB/WB collection. Decisions use only complete prefixes."""

from __future__ import annotations

import datetime as dt
import math
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine
from sqlalchemy.dialects.sqlite import insert

from brao.budget.guard import spent
from brao.calibration.agreement_metrics import checkpoint
from brao.calibration.agreement_plan import PHASE, describe, forecast, frozen, panel_design, save
from brao.calibration.report_labels import NATIVE_SEARCH, SIMULATED_SEARCH
from brao.config.calibration import extractor_provider
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import (
    BraoError,
    BudgetCapReached,
    CheckpointRequired,
    ConfigError,
    ProviderCapReached,
    ProvidersUnavailable,
)
from brao.runners.blackbox.measure import run_blackbox
from brao.runners.study import Study, load_study
from brao.storage import open_storage, storage_paths
from brao.storage import schema as t
from brao.storage.db import open_engine


class CollectionInProgress(BraoError):
    """Another paid collector owns this study database."""


@contextmanager
def collection_lock(study: Study | Path) -> Iterator[None]:
    # A separate SQLite writer lock releases on process death without blocking
    # the ledger's own writer. Concurrent agreement collectors share this lock.
    db = study if isinstance(study, Path) else storage_paths(study.calibration).db
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db) + ".agreement-lock", timeout=0)
    try:
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise CollectionInProgress(
                "another agreement or check collection is active for this database"
            ) from exc
        yield
    finally:
        conn.close()


async def agreement(
    path: Path,
    *,
    providers: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
    all_cases: bool = False,
    customer: bool = False,
    confidence: float | None = None,
    dry_run: bool = False,
    approve_usd: float | None = None,
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    if approve_usd is not None and (not math.isfinite(approve_usd) or approve_usd < 0):
        raise ConfigError("--approve-usd must be finite and nonnegative")
    if case_ids and all_cases:
        raise ConfigError("choose either --case IDs or --all-cases")
    if case_ids is not None and len(case_ids) != len(set(case_ids)):
        raise ConfigError("duplicate --case ID")
    check = None
    if customer:
        from brao.calibration.company_check import load_check

        check = load_check(path)
        study = check.study
    else:
        study = load_study(path)
    db = storage_paths(study.calibration).db
    if not dry_run:
        engine, _ = open_storage(study.calibration)
    elif db.is_file():
        engine = open_engine(db, read_only=True)
    else:
        engine = create_engine("sqlite://")
        t.metadata.create_all(engine)
    try:
        with nullcontext() if dry_run else collection_lock(study):
            plan = frozen(engine, study.cal.experiment.name)
            if not case_ids and not all_cases:
                if plan is not None:
                    case_ids = plan["design"].get("case_ids")
                elif check:
                    case_ids = [i.id for i in check.cases]
            if check and all_cases:
                case_ids = [i.id for i in study.intents]
            if not providers:
                if plan is not None:
                    providers = plan["design"]["providers"]
                elif check:
                    providers = check.config.measurement.providers
            design = panel_design(
                study,
                providers,
                case_ids,
                confidence=confidence,
                frozen_design=plan["design"] if plan else None,
            )
            if check:
                design.update(company_vendor=check.config.target.vendor, method="company-topk-v1")
            if plan is not None and plan["design"] != design:
                raise ConfigError(
                    "agreement design changed; restore the frozen plan or use a new experiment"
                )
            if plan is None:
                plan = forecast(study, engine, design)
            if design["cases"] == len(study.intents):
                echo(
                    "Budget warning: this selection covers every frozen case. "
                    "Each round collects paid answers from both harnesses for every wording."
                )
            if ids := design.get("case_ids"):
                echo("Agreement cases: " + ", ".join(ids))
            describe(plan, echo, study)
            if dry_run:
                return plan
            if plan["unavailable"]:
                raise ConfigError("; ".join(plan["unavailable"]))
            if not plan["checkpoints"]:
                save(
                    study,
                    "agreement_report.json",
                    {
                        "plan": plan,
                        "spent_usd": plan["spent_usd"],
                        "invocation_usd": 0,
                        "providers": {
                            p: {"status": "budget", "last_complete": None, "checkpoints": []}
                            for p in design["providers"]
                        },
                    },
                )
                raise BudgetCapReached("remaining budget cannot fund one complete paired round")
            with engine.begin() as conn:
                conn.execute(
                    insert(t.agreement_plans)
                    .values(experiment=design["experiment"], plan=plan)
                    .on_conflict_do_nothing()
                )
            from brao.web.fetch import shared_robots_cache

            with shared_robots_cache():
                return await collect(path, study, engine, plan, approve_usd, echo)
    finally:
        engine.dispose()


async def collect(
    path: Path,
    study: Study,
    engine: Engine,
    plan: dict[str, Any],
    approve_usd: float | None,
    echo: Callable[[str], None],
    *,
    report_only: bool = False,
) -> dict[str, Any]:
    from brao.runners.whitebox.measure import check_window, run_whitebox

    d = plan["design"]
    names = d["providers"]
    points = plan["checkpoints"]
    phase = d.get("phase", PHASE)
    filename = "smoke_report.json" if phase == "smoke" else "agreement_report.json"
    initial = spent(engine, d["experiment"])
    if initial.unpriced:
        raise ConfigError("experiment contains unpriced costs")
    limit = approve_usd if approve_usd is not None else study.cal.budget.confirm_above_usd
    results: dict[str, Any] = {
        p: {"status": "pending", "last_complete": None, "checkpoints": []} for p in names
    }
    report: dict[str, Any] = {
        "plan": plan,
        "providers": results,
        "scope": (
            f"Only {d['company_vendor']}. Equal weight per primary final scenario."
            if d.get("company_vendor")
            else "Selected cases and registry vendors."
        )
        + " Intervals use independent rounds per provider. Gaussian intervals are approximate.",
    }
    if d.get("competitor_branches"):
        report["scope"] += " Named competitor forks are reported separately from primary agreement."

    def persist() -> None:
        paid = spent(engine, d["experiment"])
        report.update(
            spent_usd=paid.total,
            spent_usd_by_provider=paid.by_provider,
            invocation_usd=paid.total - initial.total,
        )
        if study.buyer_turns:
            from brao.calibration.funnel import write_company_report

            write_company_report(study, report, phase)
        else:
            save(study, filename, report)

    previous = dict.fromkeys(names, 0)
    stopped: list[BraoError] = []
    unavailable: set[str] = set()
    for n in points:
        for name in names:
            state = results[name]
            provider_points = plan["checkpoints_by_provider"][name]
            if not provider_points:
                state["status"] = "provider_budget"
            if n not in provider_points or state["status"] not in ("pending", "collecting"):
                continue
            seed = int(sha256_hex(canonical_json([d["method"], d["seed"], name, n]))[:16], 16)

            def observe(provider: str = name, size: int = n, stream: int = seed) -> dict[str, Any]:
                return checkpoint(
                    engine,
                    study,
                    d,
                    provider,
                    size,
                    len(plan["checkpoints_by_provider"][provider]),
                    stream,
                )

            point = observe()
            if (
                not report_only
                and point["excluded"]["pending"]
                and (
                    study.buyer_turns
                    or not any(
                        point["excluded"].get(k)
                        for k in ("exhausted", "refused", "failed_extraction")
                    )
                )
            ):
                config = study.cal.provider(name)
                assert config is not None
                assert config.whitebox is not None
                affected = unavailable & {
                    name,
                    extractor_provider(study.cal, name).name,
                    config.whitebox.search,
                }
                if affected:
                    state.update(status="unavailable", services=sorted(affected), incomplete=point)
                    persist()
                    continue
                state["status"] = "collecting"
                persist()
                try:
                    check_window(engine, study, phase, dt.datetime.now(dt.UTC))
                    for arm in ("bb", "wb"):
                        if not point["pending_by_arm"][arm]:
                            continue
                        groups = [d.get("case_ids")]
                        if dialogues := d.get("dialogues"):
                            groups = [
                                [path[i]["id"] for path in dialogues.values() if len(path) > i]
                                for i in range(max(map(len, dialogues.values())))
                            ]
                        for group in groups:
                            remaining = max(
                                0.0, limit - (spent(engine, d["experiment"]).total - initial.total)
                            )
                            kw: dict[str, Any] = {
                                "phase": phase,
                                "providers": [name],
                                "repeats": n * d["formulations"],
                                "start_repeat": previous[name] * d["formulations"],
                                "approve_usd": remaining,
                                "expected_answer_usd": plan["arm_prices"][name][arm]["answer_usd"],
                                "echo": echo,
                            }
                            if study.kind == "check":
                                kw["study_override"] = study
                            if group:
                                kw["intent_ids" if arm == "bb" else "case_ids"] = group
                            if arm == "bb":
                                await run_blackbox(path, **kw)
                            else:
                                await run_whitebox(path, **kw)
                        if arm == "bb" and not dialogues:
                            point = observe()
                            if any(
                                point["excluded"].get(k)
                                for k in ("exhausted", "refused", "failed_extraction")
                            ):
                                break
                except BraoError as exc:
                    state.update(
                        status="provider_budget"
                        if isinstance(exc, ProviderCapReached)
                        else "budget"
                        if isinstance(exc, BudgetCapReached)
                        else "approval_required"
                        if isinstance(exc, CheckpointRequired)
                        else "interrupted",
                        message=str(exc),
                        incomplete=observe(),
                    )
                    persist()
                    if isinstance(exc, ProvidersUnavailable):
                        unavailable.update(exc.providers)
                        state.update(status="unavailable", services=sorted(exc.providers))
                        persist()
                    if isinstance(exc, (ProviderCapReached, ProvidersUnavailable)):
                        stopped.append(exc)
                        continue
                    raise
                point = observe()
            if "rmse_pp" not in point:
                state.update(status="insufficient_evidence", incomplete=point)
                echo(f"  {name}: incomplete paired data at Z={n}; insufficient evidence")
                persist()
                continue
            state["last_complete"] = point
            state["checkpoints"].append(point)
            state["status"] = (
                "precision"
                if point["rmse_width_pp"] <= d["rmse_width_pp"]
                else "planned_limit"
                if n == provider_points[-1]
                else "collecting"
            )
            ccc = point["inter_ccc"]
            c_status = "unavailable" if ccc is None else f"{ccc:.3f}"
            echo(
                f"  {name}, Z={n}: RMSE {point['rmse_pp']:.2f} pp {point['rmse_interval_pp']}; "
                f"inter-CCC {c_status} {point['inter_ccc_interval']}; {state['status']}"
            )
            for row in point.get("company_cases", []):
                endpoint = "recommended" if study.buyer_turns else f"top-{d['k']}"
                echo(
                    f"    {row['case']} / {d['company_vendor']}: {endpoint} "
                    f"{NATIVE_SEARCH} {row['blackbox_hits']}/{row['valid_per_arm']}, "
                    f"{SIMULATED_SEARCH} {row['whitebox_hits']}/{row['valid_per_arm']}, "
                    f"observed gap {row['wb_minus_bb_pp']:+.1f} pp"
                )
            persist()
            previous[name] = n
        if all(r["status"] not in ("collecting", "pending") for r in results.values()):
            break
    persist()
    echo(f"  Written: {study.calibration.resolve(study.cal.report.out) / filename}")
    if study.buyer_turns:
        directory = study.calibration.resolve(study.cal.report.out)
        echo(f"  Company funnel: {directory / Path(filename).with_suffix('.md')}")
    if stopped:
        raise stopped[0]
    return report
