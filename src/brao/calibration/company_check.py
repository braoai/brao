"""Customer-selected fixed panel, check-wide spend and immutable stage plans."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, select
from sqlalchemy.dialects.sqlite import insert

from brao.budget.pricing import Pricing
from brao.calibration.report_folder import study_report_archive
from brao.category.intents import Intent
from brao.config.base import has_placeholder
from brao.config.category import train_size
from brao.config.check import CheckConfig, PageHypothesis
from brao.config.facts import FactSheet
from brao.config.governance import GovernanceConfig
from brao.config.hashing import Harness, harness_hash
from brao.config.loader import ConfigKind, LoadedConfig, validate_path
from brao.config.pricing import PricingFile
from brao.errors import CheckpointRequired, ConfigError
from brao.runners.jobs import Job, plan_jobs, select_intents
from brao.runners.study import Study, load_study
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.db import open_engine
from brao.vendors.match import registry_hash


def bind_check_plan(
    study: Study, stage: str, plan: dict[str, Any], *, save: bool, require: bool = False
) -> None:
    path = storage_paths(study.calibration).db
    if not path.exists() and not save:
        if require:
            raise ConfigError("no saved plan for this check")
        return
    engine = open_engine(path, read_only=not save)
    try:
        with engine.begin() as conn:
            name = study.cal.experiment.name
            if save:
                conn.execute(
                    insert(t.check_plans)
                    .values(experiment=name, stage=stage, plan=plan)
                    .on_conflict_do_nothing()
                )
            saved = conn.execute(
                select(t.check_plans.c.plan).where(
                    t.check_plans.c.experiment == name, t.check_plans.c.stage == stage
                )
            ).scalar()
            if saved is None and require:
                raise ConfigError(f"no saved {stage} plan for this check")
            if saved is not None and saved != plan:
                raise ConfigError(
                    f"{stage} differs from the frozen check plan; use a new study name"
                )
    finally:
        engine.dispose()


def read_check_plan(conn: Connection, experiment: str, stage: str) -> dict[str, Any] | None:
    row = conn.execute(
        select(t.check_plans.c.plan).where(
            t.check_plans.c.experiment == experiment, t.check_plans.c.stage == stage
        )
    ).scalar_one_or_none()
    return dict(row) if row is not None else None


def saved_check_plan(study: Study, stage: str) -> dict[str, Any] | None:
    path = storage_paths(study.calibration).db
    if not path.exists():
        return None
    engine = open_engine(path, read_only=True)
    try:
        with engine.connect() as conn:
            return read_check_plan(conn, study.cal.experiment.name, stage)
    finally:
        engine.dispose()


def collection_mode(design: dict[str, Any]) -> str | None:
    """Read a single buyer mode across the frozen assignments."""
    if "buyer_mode" in design:
        return str(design["buyer_mode"])
    modes = set(design.get("modes", {}).values())
    return str(next(iter(modes))) if len(modes) == 1 else None


def collection_stage(
    study: Study, base: str, mode: str | None, *, saved_only: bool = False
) -> tuple[str, str]:
    """An old stage without a mode belongs only to its original frozen buyer."""
    legacy = saved_check_plan(study, base)
    original = collection_mode(legacy["design"]) if legacy else None
    if saved_only and mode is None:
        available = [
            key
            for key in ("adaptive", "scripted")
            if key == original or saved_check_plan(study, f"{base}-{key}")
        ]
        if len(available) > 1:
            raise ConfigError("select --buyer-mode adaptive or --buyer-mode scripted")
        if available:
            mode = available[0]
    chosen = mode or "adaptive"
    return (base if chosen == original else f"{base}-{chosen}"), chosen


@dataclass
class CompanyCheck:
    root: LoadedConfig
    config: CheckConfig
    study: Study
    cases: list[Intent]
    test: list[Intent]
    facts: FactSheet | None
    governance: GovernanceConfig
    hypothesis: PageHypothesis | None

    @property
    def out(self) -> Path:
        return self.study.calibration.resolve(self.study.cal.report.out)

    def confirmed_facts(self) -> tuple[FactSheet, Path]:
        if self.config.facts is None or self.facts is None:
            raise CheckpointRequired(
                "set facts.sheet to your company's confirmed evidence file before editing a page"
            )
        if self.facts.status != "confirmed" or self.facts.vendor != self.config.target.vendor:
            raise CheckpointRequired("a named person must confirm the target vendor's fact sheet")
        if any(f.evidence for f in self.facts.facts):
            from brao.calibration.fact_sheets import verify_evidence
            from brao.storage.blobs import BlobStore

            verify_evidence(
                self.facts,
                BlobStore.local(storage_paths(self.study.calibration).blobs),
                self.governance.untrusted_content.max_quote_chars,
            )
        return self.facts, self.root.resolve(self.config.facts.sheet)

    def jobs(self, harness: Harness, names: list[str]) -> list[Job]:
        return plan_jobs(
            self.study,
            harness=harness,
            phase="baseline" if harness == "bb" else "page-test",
            providers=names,
            intents=self.cases if harness == "bb" else self.test,
            repeats=self.config.measurement.repeats,
        )

    def bind(self, stage: str, plan: dict[str, Any], *, save: bool, require: bool = False) -> None:
        bind_check_plan(self.study, stage, plan, save=save, require=require)

    def saved(self, stage: str) -> dict[str, Any] | None:
        return saved_check_plan(self.study, stage)

    def bind_panel(self, *, save: bool, require: bool = False) -> None:
        names = list(self.config.measurement.providers)
        design = {
            "version": 1,
            "vendor": self.config.target.vendor,
            "intents": self.study.intents_hash,
            "k": self.study.cat.answer.k,
            "registry": registry_hash(self.study.pack.vendors),
            "cases": [i.id for i in self.cases],
            "test": [i.id for i in self.test],
            "repeats": self.config.measurement.repeats,
            "providers": {
                name: harness_hash(
                    self.study.calibration,
                    self.study.category,
                    provider=name,
                    harness="bb",
                    intents_hash=self.study.intents_hash,
                )
                for name in names
            },
        }
        self.bind("panel", design, save=save, require=require)


def load_check(path: Path) -> CompanyCheck:
    report = validate_path(path, ConfigKind.CHECK)
    if report.failed():
        raise ConfigError("; ".join(i.format() for i in report.errors[:5]))
    root = report.files[report.path]
    cfg = root.model
    assert isinstance(cfg, CheckConfig)
    if has_placeholder(cfg.target.vendor) or has_placeholder(cfg.check.name):
        raise ConfigError("set target.vendor and check.name before running a company check")
    study = load_study(root.resolve(cfg.check.panel))
    prices = report.files[root.resolve(cfg.budget.pricing)].model
    assert isinstance(prices, PricingFile)
    facts = None
    if cfg.facts is not None:
        loaded = report.files.get(root.resolve(cfg.facts.sheet))
        if loaded is None or not isinstance(loaded.model, FactSheet):
            raise ConfigError("set facts.sheet to a valid evidence file or omit it for measurement")
        facts = loaded.model
    governance = report.files[root.resolve(cfg.check.governance)].model
    assert isinstance(governance, GovernanceConfig)
    hypothesis: PageHypothesis | None = None
    if cfg.target.hypothesis:
        model = report.files[root.resolve(cfg.target.hypothesis)].model
        assert isinstance(model, PageHypothesis)
        hypothesis = model
    paths = storage_paths(root)
    # Preserve calibration-relative search snapshots and prompts. Resolve check-owned paths here.
    cal = study.cal.model_copy(
        update={
            "experiment": study.cal.experiment.model_copy(update={"name": cfg.check.name}),
            "storage": cfg.storage.model_copy(
                update={"url": f"sqlite:///{paths.db}", "blobs": str(paths.blobs)}
            ),
            "budget": cfg.budget,
            "report": study.cal.report.model_copy(
                update={
                    "out": str(study_report_archive(root.resolve(cfg.report.out), cfg.check.name))
                }
            ),
        }
    )
    study = replace(
        study,
        kind="check",
        calibration=replace(study.calibration, model=cal),
        pricing=Pricing(prices),
    )
    pool = [
        i
        for i in study.intents
        if all(
            bool(set(i.requirements).intersection(values))
            if key == "requirements"
            else i.persona.get(key) in values
            for key, values in (cfg.cases.filter or {}).items()
        )
    ]
    cases = select_intents(pool, ids=cfg.cases.ids, limit=cfg.cases.n, seed=cfg.check.seed)
    if len(cases) != cfg.cases.n:
        raise ConfigError(f"only {len(cases)} frozen cases match the requested {cfg.cases.n}")
    n_test = max(1, min(len(cases) - 1, train_size(len(cases), cfg.cases.split.test)))
    selected = set(random.Random(cfg.check.seed).sample(sorted(i.id for i in cases), n_test))
    return CompanyCheck(
        root,
        cfg,
        study,
        cases,
        [i for i in cases if i.id in selected],
        facts,
        governance,
        hypothesis,
    )
