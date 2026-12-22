"""Smoke and pilot stages end to end with fake providers whose answers are random but have a known
structure (per-intent vendor probabilities)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from brao.calibration.stages import (
    FORECAST_FILE,
    SMOKE_FORECAST_FILE,
    Factories,
    analyze_pilot,
    format_forecast,
    pilot,
    smoke,
)
from brao.config.calibration import Provider
from brao.llm.fake import FakeLLM
from brao.runners.blackbox.fake import FakeBlackBox
from brao.runners.study import load_study
from brao.storage import schema as t
from brao.storage.db import open_engine
from tests.runners.conftest import edit, freeze, make_intents

NAMES = [
    "Splunk Enterprise Security",
    "Microsoft Sentinel",
    "Elastic Security",
    "IBM QRadar",
]


class RandomShortlists:
    """Each intent has its own vendor probabilities; every run draws a shortlist from them.

    Each fake provider has its own prompt counters so scheduling across providers cannot
    change a provider's sample."""

    def __init__(self, seed: int = 5) -> None:
        self.seed = seed
        self.seen: Counter[tuple[str, str]] = Counter()
        self.calls = 0

    def reply(self, provider: str, prompt: str) -> str:
        self.calls += 1
        key = (provider, prompt)
        self.seen[key] += 1
        digest = hashlib.sha256(
            f"{self.seed}:{provider}:{self.seen[key]}:{prompt}".encode()
        ).hexdigest()
        rng = random.Random(int(digest[:16], 16))
        intent = int(re.search(r"(?:brief|paraphrase) (\d+)", prompt).group(1))  # type: ignore[union-attr]
        weights = [0.95, 0.85, 0.15, 0.05] if intent % 2 == 0 else [0.05, 0.15, 0.85, 0.95]
        picked = [n for n, w in zip(NAMES, weights, strict=True) if rng.random() < w]
        listed = [{"vendor": n, "rank": r + 1} for r, n in enumerate(picked[:3])]
        return "Advice.\n```json\n" + json.dumps({"shortlist": listed}) + "\n```"


def factories(answers: RandomShortlists) -> Factories:
    def box(provider: Provider) -> FakeBlackBox:
        return FakeBlackBox(
            provider.name,
            lambda prompt: answers.reply(provider.name, prompt),
            model=provider.model.split("/", 1)[1],
            item=provider.model,
            localized=True,
        )

    def llm(model: str, env: str) -> FakeLLM:
        # The fake extractor reads the known simulated answer; it must not flatten all
        # intent probabilities to the same vendor when extraction becomes mandatory.
        return FakeLLM(lambda prompt: prompt.split("```json\n", 1)[1].split("```", 1)[0])

    return Factories(runner=box, llm=llm)


def runs_of(study: Path) -> list[Any]:
    engine = open_engine(study.parents[2] / "runs" / "brao.db", read_only=True)
    try:
        with engine.connect() as conn:
            return list(conn.execute(select(t.runs)).all())
    finally:
        engine.dispose()


def test_smoke_runs_two_freeform_answers_and_extractions_per_provider(study: Path) -> None:
    lines: list[str] = []
    summary = asyncio.run(smoke(study, echo=lines.append, factories=factories(RandomShortlists())))
    assert summary.planned == 1 * 2 * 2
    runs = runs_of(study)
    assert {r.phase for r in runs} == {"smoke"}
    assert len({r.intent_id for r in runs}) == 1
    assert Counter((r.provider, r.answer_format) for r in runs) == Counter(
        {(p, "freeform"): 2 for p in ("anthropic", "openai")}
    )
    assert any("estimate $" in line for line in lines)
    forecast = summary.next_stage_forecast
    assert forecast is not None
    assert forecast.phase == "pilot"
    assert forecast.planned_runs == forecast.estimated_runs == 2 * 6 * 2
    assert all(
        row.runs == 12 and row.source == "measured (2 runs)" for row in forecast.providers.values()
    )
    assert forecast.total_usd == pytest.approx(sum(row.usd for row in forecast.providers.values()))
    written = json.loads(
        (study.parents[2] / "runs/analytics/calibration" / SMOKE_FORECAST_FILE).read_text()
    )
    assert written["total_usd"] == forecast.total_usd
    assert any("next stage: pilot" in line for line in lines)
    answers = RandomShortlists()
    again = asyncio.run(smoke(study, echo=lambda _: None, factories=factories(answers)))
    assert answers.calls == 0
    assert again.next_stage_forecast == forecast


def test_pilot_forecasts_repeats_and_writes_the_forecast(study: Path, kit: Path) -> None:
    edit(study, "repeats: {bb: 20}", "repeats: {}")
    study = freeze(kit, make_intents(n_train=10, n_holdout=4))  # a pilot of 10 train intents
    edit(kit / "panel.yml", "pilot: {intents: 2,", "pilot: {intents: 10,")
    answers = RandomShortlists()
    lines: list[str] = []
    forecast = asyncio.run(
        pilot(study, echo=lines.append, factories=factories(answers), approve_usd=40)
    )
    assert forecast is not None
    assert answers.calls == 10 * 6 * 2  # pilot intents × repeats × providers
    assert {r.phase for r in runs_of(study)} == {"pilot"}
    assert {r.intent_id for r in runs_of(study)} == {f"g{i:03d}" for i in range(10)}  # train only
    for p in forecast.providers:
        assert p.reliability.rel is not None
        assert 0 < p.reliability.rel < 1
        assert p.repeats is not None
        assert p.repeats % 3 == 0
        assert p.usd_per_run is not None
        assert p.usd_per_run > 0
        assert p.valid_runs == 60
        assert p.excluded_runs == 0
    assert forecast.recommended == {p.provider: p.repeats for p in forecast.providers}
    assert forecast.main_intents == 14
    assert forecast.main_cost is not None
    assert forecast.main_cost.planned_runs == 14 * sum(forecast.recommended.values())
    assert forecast.main_cost.total_usd == pytest.approx(
        14 * sum(p.repeats * p.usd_per_run for p in forecast.providers)
    )
    assert [row["repeats"] for row in forecast.table][:3] == [3, 6, 9]
    costs = [row["main_bb_usd"] for row in forecast.table]
    assert costs == sorted(costs)
    assert costs[1] == pytest.approx(2 * costs[0], rel=0.01)
    written = json.loads(
        (kit.parents[1] / "runs" / "analytics" / "calibration" / FORECAST_FILE).read_text()
    )
    assert written["recommended"] == forecast.recommended
    assert written["analysis_version"] == "mean-r-mirrored-sb-prpl-eb-v1"
    assert all(p["reliability"]["status"] == "resolved" for p in written["providers"])
    assert all(p["reliability"]["family_size"] == 2 for p in written["providers"])
    assert any("recommended: design.repeats.bb: {anthropic:" in line for line in lines)

    # resuming reruns nothing and gives the same forecast
    again = asyncio.run(pilot(study, echo=lambda _: None, factories=factories(answers)))
    assert answers.calls == 10 * 6 * 2
    assert again is not None
    assert again.recommended == forecast.recommended
    engine = open_engine(study.parents[2] / "runs/brao.db", read_only=True)
    try:
        only = analyze_pilot(load_study(study), engine, ["openai"])
    finally:
        engine.dispose()
    assert only.providers[0].reliability == next(
        p.reliability for p in forecast.providers if p.provider == "openai"
    )


def test_smoke_forecast_skips_completed_pilot_and_respects_provider_filter(study: Path) -> None:
    answers = RandomShortlists()
    asyncio.run(
        pilot(study, providers=["openai"], echo=lambda _: None, factories=factories(answers))
    )
    summary = asyncio.run(
        smoke(study, providers=["openai"], echo=lambda _: None, factories=factories(answers))
    )
    forecast = summary.next_stage_forecast
    assert forecast is not None
    assert list(forecast.providers) == ["openai"]
    assert forecast.planned_runs == 12
    assert forecast.estimated_runs == 0
    assert forecast.total_usd == 0


def test_smoke_dry_run_does_not_write_forecast_or_call_providers(study: Path) -> None:
    answers = RandomShortlists()
    summary = asyncio.run(
        smoke(study, dry_run=True, echo=lambda _: None, factories=factories(answers))
    )
    assert answers.calls == 0
    assert summary.next_stage_forecast is None
    assert not (study.parents[2] / "runs/analytics/calibration" / SMOKE_FORECAST_FILE).exists()


def test_pilot_dry_run_estimates_only(study: Path) -> None:
    answers = RandomShortlists()
    assert (
        asyncio.run(pilot(study, dry_run=True, echo=lambda _: None, factories=factories(answers)))
        is None
    )
    assert answers.calls == 0
    assert runs_of(study) == []


def test_forecast_text_marks_providers_it_cannot_forecast(study: Path) -> None:
    edit(study, "repeats: {bb: 20}", "repeats: {}")
    same = '{"shortlist": [{"vendor": "Microsoft Sentinel", "rank": 1}]}'
    fakes = Factories(  # every run (and every extraction) the same: no variance, no reliability
        runner=lambda p: FakeBlackBox(
            p.name, lambda _: f"x\n```json\n{same}\n```", model="m", item=p.model
        ),
        llm=lambda model, env: FakeLLM(lambda _: same),
    )
    forecast = asyncio.run(pilot(study, echo=lambda _: None, factories=fakes, providers=["openai"]))
    assert forecast is not None
    (openai,) = forecast.providers
    assert openai.repeats is None
    assert forecast.recommended == {"openai": None}
    text = "\n".join(format_forecast(forecast))
    assert "cannot forecast" in text
    assert "insufficient_cells" in text
    assert "total: unknown" in text


def test_main_total_never_sums_only_priced_providers(
    study: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit(study, "repeats: {bb: 20}", "repeats: {bb: 9}")
    asyncio.run(
        pilot(study, echo=lambda _: None, factories=factories(RandomShortlists()), approve_usd=40)
    )
    from brao.budget.guard import mean_run_usd

    monkeypatch.setattr(
        "brao.calibration.stages.mean_run_usd",
        lambda engine, provider, *a, **kw: (
            (0.0, 0) if provider == "openai" else mean_run_usd(engine, provider, *a, **kw)
        ),
    )
    engine = open_engine(study.parents[2] / "runs/brao.db", read_only=True)
    try:
        forecast = analyze_pilot(load_study(study), engine, ["anthropic", "openai"])
    finally:
        engine.dispose()
    assert forecast.main_cost is not None
    assert forecast.main_cost.planned_runs == 6 * 9 * 2  # all train + holdout intents
    assert forecast.main_cost.total_usd is None
    assert all(row["main_bb_usd"] is None for row in forecast.table)
    assert "total: unknown" in "\n".join(format_forecast(forecast))


def test_main_cost_uses_configured_individual_counts(study: Path) -> None:
    edit(study, "repeats: {bb: 20}", "repeats: {bb: {anthropic: 3, openai: 9}}")
    forecast = asyncio.run(
        pilot(study, echo=lambda _: None, factories=factories(RandomShortlists()), approve_usd=40)
    )
    assert forecast is not None
    assert forecast.main_cost is not None
    assert {p: row.runs for p, row in forecast.main_cost.providers.items()} == {
        "anthropic": 18,
        "openai": 54,
    }
    assert forecast.main_cost.planned_runs == 72
    assert forecast.main_cost.total_usd == pytest.approx(
        sum(row.runs * row.usd_per_run for row in forecast.main_cost.providers.values())
    )


def test_provider_recommendation_survives_when_other_providers_have_not_run(
    study: Path, kit: Path
) -> None:
    edit(study, "repeats: {bb: 20}", "repeats: {}")
    study = freeze(kit, make_intents(n_train=10, n_holdout=4))
    edit(study, "pilot: {intents: 2,", "pilot: {intents: 10,")
    partial = asyncio.run(
        pilot(
            study,
            providers=["anthropic"],
            echo=lambda _: None,
            factories=factories(RandomShortlists()),
            approve_usd=40,
        )
    )
    assert partial is not None
    assert partial.recommended["anthropic"] is not None
    engine = open_engine(study.parents[2] / "runs/brao.db", read_only=True)
    try:
        forecast = analyze_pilot(load_study(study), engine, ["anthropic", "openai"])
    finally:
        engine.dispose()
    assert forecast.providers[0].repeats is not None
    assert forecast.recommended == {**partial.recommended, "openai": None}
    assert forecast.main_cost is not None
    assert forecast.main_cost.total_usd is None
    assert forecast.main_cost.planned_runs is None
    assert forecast.main_cost.providers["anthropic"].usd is not None
    assert "total: unknown" in "\n".join(format_forecast(forecast))


def test_holdout_and_main_answers_do_not_change_pilot_recommendation(study: Path) -> None:
    from tests.runners.test_measure import Fakes, measure

    before = asyncio.run(
        pilot(
            study,
            providers=["anthropic"],
            echo=lambda _: None,
            factories=factories(RandomShortlists()),
        )
    )
    assert before is not None
    # Deliberately inject out-of-plan holdout answers into the same pilot experiment, then
    # train answers from the main phase. Neither may enter reliability/support or change m.
    measure(study, Fakes(), phase="pilot", split="holdout", providers=["anthropic"], repeats=6)
    measure(study, Fakes(), phase="main", split="train", providers=["anthropic"], repeats=3)
    engine = open_engine(study.parents[2] / "runs/brao.db", read_only=True)
    try:
        after = analyze_pilot(load_study(study), engine, ["anthropic"])
    finally:
        engine.dispose()
    assert after.recommended == before.recommended
    assert after.providers[0].reliability == before.providers[0].reliability
    assert after.providers[0].valid_runs == before.providers[0].valid_runs == 12
    assert after.providers[0].unknown_share == before.providers[0].unknown_share


def test_unresolved_intervals_leave_main_cost_unknown_despite_positive_points(
    study: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from brao.calibration.reliability import HalfSplitSampler

    # Fix the numerical decision boundary independently of concurrent fake-provider outcomes.
    monkeypatch.setattr(HalfSplitSampler, "sample", lambda self, rng, n: np.full(n, 4 / 7))
    edit(study, "repeats: {bb: 20}", "repeats: {}")
    edit(study, "max_splits: 262144", "max_splits: 64")
    edit(study, "batch_size: 1024", "batch_size: 64")
    forecast = asyncio.run(
        pilot(study, echo=lambda _: None, factories=factories(RandomShortlists()), approve_usd=40)
    )
    assert forecast is not None
    assert any(p.reliability.rel is not None for p in forecast.providers)
    assert all(p.reliability.status == "budget_exhausted" for p in forecast.providers)
    assert all(p.repeats is None for p in forecast.providers)
    assert forecast.main_cost.total_usd is None
    assert forecast.main_cost.planned_runs is None
    assert "more paid model runs" in "\n".join(format_forecast(forecast))
