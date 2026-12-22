from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from brao.answer.revisions import reextract
from brao.budget.guard import mean_run_usd, spent
from brao.calibration.data import load_runs
from brao.errors import BraoError, CheckpointRequired, ConfigError
from brao.llm.base import LLMError, ProviderUnavailable
from brao.llm.fake import FakeLLM
from brao.runners.study import load_study
from brao.storage import schema as t
from brao.storage.db import open_engine
from brao.vendors.match import VendorMatcher
from tests.runners.test_measure import Fakes, db_rows, measure


class BadExtraction(Fakes):
    def llm(self, model: str, env: str) -> FakeLLM:
        return FakeLLM(lambda _: "unparseable")


def rerun(study: Path, **kwargs):
    return asyncio.run(
        reextract(
            study,
            phase="pilot",
            echo=lambda _: None,
            llm_factory=kwargs.pop(
                "llm_factory", lambda model, env: FakeLLM(lambda _: '{"shortlist":["Splunk"]}')
            ),
            **kwargs,
        )
    )


def seed(study: Path, **kwargs) -> None:
    measure(
        study,
        BadExtraction(),
        phase="pilot",
        intent_ids=["g000"],
        repeats=2,
        providers=["openai"],
        **kwargs,
    )


def test_reextract_keeps_originals_versions_costs_and_resume(study: Path) -> None:
    seed(study)
    originals = {table.name: db_rows(study, table) for table in (t.runs, t.shortlists, t.citations)}
    engine = open_engine(study.parents[2] / "runs/brao.db")
    before_mean = mean_run_usd(engine, "openai", "bb", "openai/gpt-6.1-sol")
    before_spend = spent(engine, "analytics-calibration-v1")
    report = rerun(study)
    assert (report.done, report.failed, report.todo) == (2, 0, 2)
    assert report.usd > 0
    for table in (t.runs, t.shortlists, t.citations):
        assert db_rows(study, table) == originals[table.name]
    assert spent(engine, "analytics-calibration-v1").total == pytest.approx(
        before_spend.total + report.usd
    )
    assert mean_run_usd(engine, "openai", "bb", "openai/gpt-6.1-sol") == before_mean
    assert len(db_rows(study, t.extraction_costs)) == 2
    again = rerun(study)
    assert again.todo == 0
    assert again.usd == 0
    assert len(db_rows(study, t.answer_extractions)) == 2
    loaded = load_study(study)
    args = {"experiment": "analytics-calibration-v1", "phase": "pilot", "harness": "bb", "k": 3}
    original = load_runs(engine, VendorMatcher(loaded.pack.vendors), **args)
    revised = load_runs(
        engine, VendorMatcher(loaded.pack.vendors), extraction_revision=report.revision, **args
    )
    assert original["openai"].failed_extraction == 2
    assert revised["openai"].valid == 2
    assert revised["openai"].runs == {"g000": [("splunk_es",), ("splunk_es",)]}
    engine.dispose()
    from tests.config.test_hashing import override_templates

    override_templates(study.parent)
    prompt = study.parent / "prompts/shortlist_extractor.md"
    prompt.write_text(prompt.read_text() + "\nKeep spelling.\n")
    changed = rerun(study)
    assert changed.revision != report.revision
    assert changed.todo == 2
    assert len(db_rows(study, t.answer_extractions)) == 4


def test_dry_run_and_approval_do_not_call_extractor(study: Path) -> None:
    seed(study)

    def forbidden(model, env):
        pytest.fail("no call expected")

    assert rerun(study, dry_run=True, llm_factory=forbidden).todo == 2
    assert db_rows(study, t.answer_extractions) == []
    with pytest.raises(CheckpointRequired):
        rerun(study, approve_usd=0.000001, llm_factory=forbidden)
    assert db_rows(study, t.answer_extractions) == []


def test_only_failed_train_answers_by_default(study: Path) -> None:
    seed(study)
    measure(
        study, Fakes(), phase="pilot", intent_ids=["g001", "g004"], repeats=1, providers=["openai"]
    )
    assert rerun(study, dry_run=True).selected == 2
    assert rerun(study, dry_run=True, include_successful=True).selected == 3
    holdout = next(r for r in db_rows(study, t.runs) if r.intent_id == "g004")
    with pytest.raises(ConfigError, match="outside this experiment/phase/train"):
        rerun(study, run_keys=[holdout.run_key], include_successful=True)


def test_three_failures_stop_and_never_fall_back_to_original(study: Path) -> None:
    seed(study)
    for _ in range(3):
        with pytest.raises(BraoError, match="incomplete"):
            rerun(study, llm_factory=lambda m, e: FakeLLM(lambda _: "bad"))
    report = rerun(study, dry_run=True)
    assert report.todo == 0
    assert report.given_up == 2
    assert len(db_rows(study, t.answer_extractions)) == 6


def test_unavailable_extractor_stops_without_starting_remaining_attempts(study: Path) -> None:
    seed(study)

    def unavailable(_: str) -> str:
        raise ProviderUnavailable("no credits", provider="google")

    with pytest.raises(BraoError, match="incomplete"):
        rerun(study, llm_factory=lambda m, e: FakeLLM(unavailable))
    assert len(db_rows(study, t.answer_extractions)) == 1
    recovered = rerun(study)
    assert recovered.done == 2
    assert sorted(r.attempt for r in db_rows(study, t.answer_extractions)) == [1, 1, 2]


def test_unknown_extraction_cost_counts_towards_caps(study: Path) -> None:
    seed(study)

    def lost(_: str) -> str:
        raise LLMError("timeout", cost_unknown=True)

    prior = rerun(study, dry_run=True).estimate_usd
    with pytest.raises(BraoError, match="incomplete"):
        rerun(study, llm_factory=lambda m, e: FakeLLM(lost))
    costs = [r for r in db_rows(study, t.costs) if r.kind == "estimate"]
    assert sum(r.usd for r in costs) == pytest.approx(prior)


def test_interrupted_extractor_keeps_only_its_reservation_on_resume(study: Path) -> None:
    seed(study)

    def interrupted(_: str) -> str:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        rerun(study, llm_factory=lambda m, e: FakeLLM(interrupted))
    reserved = [r for r in db_rows(study, t.costs) if r.kind == "estimate"]
    assert len(reserved) == 1
    assert reserved[0].usd > 0
    assert rerun(study).done == 2
    assert [r for r in db_rows(study, t.costs) if r.kind == "estimate"] == reserved
