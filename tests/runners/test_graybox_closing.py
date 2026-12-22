"""Resume an as-yet unasked conditional closing in the same paired assignment."""

import json
from functools import partial

import pytest
from ruamel.yaml import YAML
from sqlalchemy import select

from brao.calibration import branch_collection, graybox, graybox_native
from brao.calibration.brief_study import load_briefs
from brao.errors import BudgetCapReached
from brao.llm.fake import FakeLLM
from brao.runners.blackbox import measure
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.db import open_engine
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import experiment  # noqa: F401
from tests.runners.test_graybox_review import fake_native
from tests.runners.test_graybox_workers import set_workers
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401


def _labels(rival):
    rows = [{"name": "Splunk", "outcome": "recommended"}]
    if rival:
        rows.append({"name": "Elastic Security", "outcome": "mentioned"})
    return json.dumps({"vendors": rows, "shortlist": ["Splunk"]})


def _study(setup, monkeypatch, kind, jobs, *, mode="scripted", rival=True):
    args, source, check, replays, _ = setup
    path = args[args.index("--buyer-check") + 1]
    set_workers(source, jobs)
    cfg = YAML().load(path)
    cfg["modules"]["compare"] = {
        "selection": "mentioned",
        "question": "Considering {options}, which fits?",
        "fallback": "decision",
    }
    cfg["scenarios"]["compare_tools"] = [["opening", "r1"], "r2", "compare"]
    YAML().dump(cfg, path)
    calls = fake_native(monkeypatch, "Try Splunk and Elastic Security.")
    native_labels = FakeLLM(lambda _: _labels(True))
    monkeypatch.setattr(
        measure,
        "run_blackbox",
        partial(measure.run_blackbox, llm_factory=lambda *_: native_labels),
    )
    _, study = load_briefs(path, paired_scenarios=["compare_tools"])
    out = study.calibration.resolve(study.cal.report.out)
    cli(
        "run",
        "scenarios",
        path,
        "--provider",
        "openai",
        "--scenario",
        "compare_tools",
        "--buyer-mode",
        mode,
        "--repeats",
        1,
        "--approve-usd",
        10,
    )
    seed = next(out.glob("routes-openai-bb-*/report.json"))
    assert len(calls) == 3
    assert "Elastic Security" in calls[-1]
    if kind == "agreement":
        args = ["run", "agreement", path, "--box", "graybox", "--native-report", seed]
    else:
        args = ["study", "test", args[2], "--graybox", seed, "--buyer-check", path]
        study, out = check.study, check.out
    args += [
        "--scenario",
        "compare_tools",
        "--method",
        "fixed",
        "--pairs",
        jobs + 1,
        "--jobs",
        jobs,
        "--budget-usd",
        15,
    ]
    # Every fresh native prefix has one fully labelled reply and one failed extraction.
    native_labels.respond = lambda _: "{}" if len(native_labels.prompts) % 2 else _labels(rival)
    cli(*args, "--approve-usd", 15)
    folder = next(out.glob(f"graybox-{kind}-openai-*"))
    engine = open_engine(storage_paths(study.calibration).db)
    return args, folder, seed, calls, replays, engine


def _receipts(engine):
    cols = t.dialogue_starts.c
    with engine.connect() as conn:
        return {
            n: (stage, row)
            for n, stage, row in conn.execute(
                select(cols.start, cols.stage, cols.observation).where(
                    cols.stage.like("graybox-%-native")
                )
            )
        }


@pytest.mark.parametrize(("kind", "jobs"), [("agreement", 1), ("ab", 2)])
def test_unknown_closing_resumes_at_cap(experiment, monkeypatch, kind, jobs):  # noqa: F811
    args, folder, seed, native, replay, engine = _study(experiment, monkeypatch, kind, jobs)
    before = _receipts(engine)
    assert set(before) == set(range(2, jobs + 2))
    assert all(r["end_reason"] == "unknown_closing" for _, r in before.values())
    assert len(native) == 3 + jobs * 2
    original = seed.read_bytes()
    # Before automatic recovery the replay side was permanently terminal.
    for n, (stage, _) in before.items():
        graybox.save_progress(
            engine,
            json.loads((folder / "report.json").read_text())["study"],
            stage.removesuffix("-native"),
            n,
            {
                "turns": {},
                "scenario": "compare_tools",
                "terminal": True,
                "issue": "native final answer unavailable",
            },
        )
    repairs = FakeLLM(lambda _: _labels(True))
    monkeypatch.setattr(branch_collection, "make_llm", lambda *_: repairs)
    prior = len(native), len(replay)
    assert f"eligible for recovery: {jobs} " in cli(*args, "--dry-run")
    cli(*args, "--report-only")
    cli(*args, "--approve-usd", 0)
    assert not repairs.prompts
    assert prior == (len(native), len(replay))
    assert before == _receipts(engine)
    cli(*args, "--approve-usd", 15)
    after = _receipts(engine)
    assert set(after) == set(before)
    for n, (_, row) in after.items():
        assert row["end_reason"] == "closing_answer"
        assert row["ending"]["kind"] == "named"
        assert row["original_ending"] == before[n][1]["ending"]
        assert row["routing"] == before[n][1]["routing"]
        assert [x["answer_blob"] for x in row["turns"][:-1]] == [
            x["answer_blob"] for x in before[n][1]["turns"]
        ]
    assert len(native) == prior[0] + jobs
    assert all("Elastic Security" in q for q in native[prior[0] :])
    assert len(repairs.prompts) == jobs
    status = json.loads(cli("report", "overview", folder))
    assert status["completed_pairs"] == status["planned_pairs"] == jobs + 1
    assert status["new_native_starts"] == jobs
    done = len(native), len(replay), len(repairs.prompts)
    cli(*args, "--approve-usd", 15)
    assert done == (len(native), len(replay), len(repairs.prompts))
    assert seed.read_bytes() == original
    engine.dispose()


def test_repaired_fallback_survives_interrupted_commit(experiment, monkeypatch):  # noqa: F811
    args, folder, _, native, _, engine = _study(
        experiment, monkeypatch, "agreement", 1, mode="adaptive", rival=False
    )
    before = _receipts(engine)[2][1]
    assert before["end_reason"] == "unknown_closing"
    assert before["ending"]["question"] is None
    repairs = FakeLLM(lambda _: _labels(False))
    monkeypatch.setattr(branch_collection, "make_llm", lambda *_: repairs)
    acquire = graybox_native.acquire

    async def interrupt(*args, **kwargs):
        receipt = await acquire(*args, **kwargs)
        assert receipt["ending"]["kind"] == "open"
        raise BudgetCapReached("interrupted before paired checkpoint")

    async def no_selector(*args, **kwargs):
        pytest.fail("the adaptive buyer already picked this path")

    from brao.calibration.buyer_tree import DialogueRunner

    monkeypatch.setattr(DialogueRunner, "select", no_selector)
    monkeypatch.setattr(graybox_native, "acquire", interrupt)
    assert "interrupted before paired checkpoint" in cli(*args, "--approve-usd", 15)
    assert _receipts(engine)[2][1] == before
    assert native[-1] == "Recommend one?"
    attempts = len(native)
    monkeypatch.setattr(graybox_native, "acquire", acquire)
    cli(*args, "--approve-usd", 15)
    assert len(native) == attempts
    assert len(repairs.prompts) == 1
    after = _receipts(engine)[2][1]
    assert after["routing"] == before["routing"]
    assert after["turns"][-1]["modules"] == ["decision"]
    assert json.loads(cli("report", "overview", folder))["completed_pairs"] == 2
    engine.dispose()


def test_unresolved_closing_has_bounded_attempts_and_no_fallback(experiment, monkeypatch):  # noqa: F811
    args, folder, _, native, replays, engine = _study(experiment, monkeypatch, "ab", 1)
    repairs = FakeLLM(lambda _: "{}")
    monkeypatch.setattr(branch_collection, "make_llm", lambda *_: repairs)
    prior = len(native), len(replays)
    for attempt in range(1, 4):
        cli(*args, "--approve-usd", 15)
        assert len(repairs.prompts) == attempt
        receipt = _receipts(engine)[2][1]
        assert receipt["end_reason"] == "unknown_closing"
        assert receipt["outcome_turn"] is None
        assert receipt["ending"]["question"] is None
    assert "eligible for recovery" not in cli(*args, "--dry-run")
    cli(*args, "--approve-usd", 15)
    assert len(repairs.prompts) == 3
    assert (len(native), len(replays)) == prior
    status = json.loads(cli("report", "overview", folder))
    assert status["completed_pairs"] == 1
    assert status["primary_result"]["unknown"] == 1
    engine.dispose()
