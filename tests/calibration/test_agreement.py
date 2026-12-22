import asyncio
import json
from collections import Counter
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pytest
from ruamel.yaml import YAML
from sqlalchemy import select

from brao.calibration import agreement as collection
from brao.calibration.agreement_metrics import intervals
from brao.calibration.agreement_plan import affordable_rounds, forecast, frozen, panel_design
from brao.calibration.stages import smoke
from brao.errors import BudgetCapReached, ConfigError
from brao.runners.study import load_study
from brao.runners.whitebox import measure as whitebox
from brao.storage import open_storage
from brao.storage import schema as t
from tests.calibration.test_stages import RandomShortlists, factories
from tests.runners.conftest import edit
from tests.runners.test_whitebox_measure import Fakes, wb_study

__all__ = ["wb_study"]


def test_small_or_singular_samples_retain_uncertainty_and_undefined_flag():
    for n in (1, 100):
        r = intervals(np.full((n, 2, 8), 1 / 3), 4, 24)
        assert r["rmse_pp"] == 0
        assert r["rmse_width_pp"] > 0
        assert r["inter_ccc"] is None
        assert r["inter_ccc_interval"] == [-1, 1]
        assert r["possibly_undefined"]


@pytest.mark.parametrize(("confidence", "index"), [(90, 11729), (95, 11814)])
def test_gaussian_projection_against_rank_one_quantile(confidence, index):
    # All coordinates within an arm are identical, so Q=D=(a-b)^2.
    rows = np.repeat([[[0.7, 0.7], [0.3, 0.3]], [[0.5, 0.5], [0.5, 0.5]]], 24, axis=0)
    r = intervals(rows, 7, 853, confidence=confidence)
    dim = min(48, 3 * 2 + 1)
    draws = np.random.default_rng(853).normal(size=(11900, dim))[:, 0] ** 2
    var = np.var(rows[:, 0, 0] - rows[:, 1, 0], ddof=1)
    shift = np.sqrt(2 * (np.sort(draws)[index] * var / 48 + 1e-12))
    assert r["rmse_interval_pp"] == pytest.approx([100 * (0.2 - shift), 100 * (0.2 + shift)])
    assert r["inter_ccc_interval"] == pytest.approx(
        [
            max(-1, 1 - ((0.2 + shift) / (0.2 - shift)) ** 2),
            1 - ((0.2 - shift) / (0.2 + shift)) ** 2,
        ]
    )
    assert r["interval_method"] == "approximate Gaussian projection"


def test_dry_run_prices_both_arms_and_shares_one_budget(wb_study):
    edit(wb_study, "usd_per_provider: 25", "usd_per_provider: 60")
    study = load_study(wb_study)
    engine, _ = open_storage(study.calibration)
    try:
        plan = forecast(study, engine, panel_design(study, None))
        assert plan["design"]["cases"] == len(study.intents)
        assert plan["round_usd"] == pytest.approx(sum(plan["round_usd_by_provider"].values()))
        assert plan["round_cap"] == int(study.cal.budget.usd_total / plan["round_usd"])
        assert plan["checkpoints"][-1] == plan["round_cap"]
        assert len(plan["checkpoints"]) <= 4
        assert frozen(engine, study.cal.experiment.name) is None
        with engine.connect() as conn:
            assert conn.execute(select(t.runs)).first() is None
    finally:
        engine.dispose()


def test_missing_whitebox_price_keeps_shared_forecast_unknown(study):
    price_file = study.parent.parent / "pricing.yaml"
    yaml = YAML()
    prices = yaml.load(price_file)
    del prices["search_apis"]["brave"]
    yaml.dump(prices, price_file)
    loaded = load_study(study)
    engine, _ = open_storage(loaded.calibration)
    try:
        plan = forecast(loaded, engine, panel_design(loaded, ["anthropic"]))
        assert plan["arm_prices"]["anthropic"]["wb"]["answer_usd"] is None
        assert plan["round_usd"] is None
        assert plan["checkpoints"] == []
        assert plan["unavailable"]
    finally:
        engine.dispose()


@pytest.mark.parametrize("partial_wb", [0, 2], ids=["between-harnesses", "inside-whitebox-round"])
def test_smoke_then_checkpoint_budget_resume_and_immutable_plan(wb_study, monkeypatch, partial_wb):
    # One paid block at a time. Freeze the panel before the first response.
    edit(wb_study, "design:\n", "agreement: {checkpoint_usd: 0.01, rmse_width_pp: 1}\ndesign:\n")
    loaded = load_study(wb_study)
    out = loaded.calibration.resolve(loaded.cal.report.out)
    bb = factories(RandomShortlists())
    wb = Fakes()
    asyncio.run(smoke(wb_study, providers=["openai"], factories=bb, echo=lambda _: None))
    baseline = json.loads((out / "agreement_forecast.json").read_text())
    assert baseline["arm_prices"]["openai"]["bb"]["source"] == "measured smoke"
    assert baseline["arm_prices"]["openai"]["wb"]["source"] == "pricing prior"
    raw_bb, raw_wb = collection.run_blackbox, whitebox.run_whitebox
    charged = []
    fail_at = 2

    async def black(path, **kw):
        return await raw_bb(path, **kw, runner_factory=bb.runner, llm_factory=bb.llm)

    original_one = whitebox.one

    async def limit_during_round(job, study, ledger, budget, *args, **kw):
        if partial_wb and job.spec.repeat_idx == 3 * (fail_at - 1) and job.spec.intent_id == "g002":
            budget.caps = replace(budget.caps, session=budget.session)
        return await original_one(job, study, ledger, budget, *args, **kw)

    monkeypatch.setattr(whitebox, "one", limit_during_round)

    async def white(path, **kw):
        if not partial_wb and kw["start_repeat"] == 3 * (fail_at - 1):
            raise BudgetCapReached("fixture: no further calls")
        charged.append((kw["start_repeat"], kw["repeats"], kw["approve_usd"]))
        return await raw_wb(
            path, **kw, model_factory=wb.model, search_factory=wb.search, llm_factory=wb.extractor
        )

    monkeypatch.setattr(collection, "run_blackbox", black)
    monkeypatch.setattr(whitebox, "run_whitebox", white)

    def collect():
        return asyncio.run(
            collection.agreement(
                wb_study, providers=["openai"], approve_usd=10, echo=lambda _: None
            )
        )

    with pytest.raises(BudgetCapReached, match="invocation cap" if partial_wb else "fixture"):
        collect()
    first = json.loads((out / "agreement_report.json").read_text())
    p = first["providers"]["openai"]
    assert p["last_complete"]["rounds"] == 1
    assert p["incomplete"]["rounds"] == 2
    assert p["incomplete"]["pending_by_arm"] == {"bb": 0, "wb": 18 - partial_wb}
    assert p["incomplete"]["valid"] == 36 + 18 + partial_wb
    assert "rmse_interval_pp" not in p["incomplete"]
    assert len(wb.turns) == 2 * (18 + partial_wb)
    assert p["last_complete"]["expected"] == 2 * 6 * 3
    assert p["status"] == "budget"
    assert charged[0][2] < 10
    fail_at = 3
    with pytest.raises(BudgetCapReached, match="invocation cap" if partial_wb else "fixture"):
        collect()
    second = json.loads((out / "agreement_report.json").read_text())
    assert first["plan"] == second["plan"]
    assert second["providers"]["openai"]["last_complete"]["rounds"] == 2
    assert second["providers"]["openai"]["checkpoints"][0] == p["last_complete"]
    engine, _ = open_storage(loaded.calibration)
    try:
        with engine.connect() as conn:
            runs = conn.execute(select(t.runs).where(t.runs.c.phase == "agreement")).all()
        assert all(r.attempt == 1 for r in runs if r.status == "done")
        assert len(wb.turns) == 2 * (36 + partial_wb)
        assert {r.intent_id for r in runs} == {i.id for i in loaded.intents}
        assert Counter(r.harness for r in runs if r.repeat_idx < 6) == {"bb": 36, "wb": 36}
    finally:
        engine.dispose()
    edit(wb_study, "rmse_width_pp: 1", "rmse_width_pp: 2")
    with pytest.raises(ConfigError, match="design changed"):
        collect()


def test_provider_cap_leaves_remaining_usd_available_to_other_providers():
    rates = {"a": Decimal("2"), "b": Decimal("3")}
    # a has already consumed its allowance after one round; b can afford six.
    assert affordable_rounds(rates, Decimal("20"), {"a": Decimal("2"), "b": Decimal("20")}) == {
        "a": 1,
        "b": 6,
    }
    assert affordable_rounds(rates, Decimal("20"), {"a": Decimal("0"), "b": Decimal("20")}) == {
        "a": 0,
        "b": 6,
    }


@pytest.mark.parametrize("refused", [False, True], ids=["precision", "refusal"])
def test_stop_at_first_look_or_report_insufficient_without_more_calls(
    wb_study, monkeypatch, refused
):
    from brao.runners.blackbox.fake import FakeBlackBox

    edit(wb_study, "design:\n", "agreement: {checkpoint_usd: 0.01, rmse_width_pp: 100}\ndesign:\n")
    answers = factories(RandomShortlists())
    white = Fakes()
    original_bb, original_wb = collection.run_blackbox, whitebox.run_whitebox

    def box(provider):
        if refused:
            return FakeBlackBox(
                provider.name, lambda _: "<refuse>", model=provider.model, item=provider.model
            )
        return answers.runner(provider)

    async def run_bb(path, **kwargs):
        return await original_bb(path, **kwargs, runner_factory=box, llm_factory=answers.llm)

    async def run_wb(path, **kwargs):
        return await original_wb(
            path,
            **kwargs,
            model_factory=white.model,
            search_factory=white.search,
            llm_factory=white.extractor,
        )

    monkeypatch.setattr(collection, "run_blackbox", run_bb)
    monkeypatch.setattr(whitebox, "run_whitebox", run_wb)

    def run():
        return asyncio.run(
            collection.agreement(
                wb_study, providers=["openai"], approve_usd=10, echo=lambda _: None
            )
        )

    result = run()
    state = result["providers"]["openai"]
    assert len(result["plan"]["checkpoints"]) > 1
    assert state["status"] == ("insufficient_evidence" if refused else "precision")
    if refused:
        assert state["last_complete"] is None
        assert state["incomplete"]["excluded"]["refused"] == 18
        assert not white.turns
    else:
        assert state["last_complete"]["rounds"] == 1
        assert state["last_complete"]["inter_ccc_interval"] == [-1, 1]
        assert len(state["checkpoints"]) == 1
    assert run()["invocation_usd"] == 0


def test_dry_run_before_smoke_creates_no_database_or_report(wb_study):
    from brao.storage import storage_paths

    study = load_study(wb_study)
    db = storage_paths(study.calibration).db
    assert not db.exists()
    plan = asyncio.run(collection.agreement(wb_study, dry_run=True, echo=lambda _: None))
    assert plan["checkpoints"]
    assert not db.exists()
    assert not (study.calibration.resolve(study.cal.report.out) / "agreement_report.json").exists()


def test_whitebox_smoke_refreshes_price_and_remaining_budget(wb_study):
    loaded = load_study(wb_study)
    dest = loaded.calibration.resolve(loaded.cal.report.out) / "agreement_forecast.json"
    asyncio.run(
        smoke(
            wb_study,
            providers=["openai"],
            factories=factories(RandomShortlists()),
            echo=lambda _: None,
        )
    )
    bb_only = json.loads(dest.read_text())
    fake = Fakes()
    asyncio.run(
        whitebox.run_whitebox(
            wb_study,
            smoke=True,
            providers=["openai"],
            model_factory=fake.model,
            search_factory=fake.search,
            llm_factory=fake.extractor,
            echo=lambda _: None,
        )
    )
    paired = json.loads(dest.read_text())
    rates = paired["arm_prices"]["openai"]
    assert rates["bb"] == bb_only["arm_prices"]["openai"]["bb"]
    assert rates["wb"]["source"] == "measured smoke"
    assert rates["wb"]["smoke_runs"] == 2
    assert paired["round_usd"] == pytest.approx(
        6 * 3 * (rates["bb"]["answer_usd"] + rates["wb"]["answer_usd"])
    )
    assert paired["remaining_usd"] < bb_only["remaining_usd"]
