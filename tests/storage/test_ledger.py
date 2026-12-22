"""Run ledger: idempotency, resume after a crash, atomic results, writer failures, secrets."""

from __future__ import annotations

import asyncio
import gzip
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, MetaData, select

from brao.budget.pricing import Usage
from brao.storage import schema as t
from brao.storage.blobs import BlobStore
from brao.storage.db import StorageError
from brao.storage.ledger import Citation, Ledger, RunHandle, RunSpec
from tests.storage.conftest import make_spec


def rows(engine: Engine, table: Any) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(select(table))]


# --- run keys ----------------------------------------------------------------------------------


def test_run_key_is_pinned() -> None:
    assert make_spec().run_key == "0262ef123fe00cfc4621255ecc08a273f9097a0b413f8dab2280c5fde5da1a4e"


@pytest.mark.parametrize(
    "change",
    [
        {"experiment": "other"},
        {"phase": "pilot"},
        {"provider": "google"},
        {"harness": "wb"},
        {"harness_hash": "g" * 64},
        {"intent_id": "i002"},
        {"paraphrase_id": 1},
        {"repeat_idx": 1},
        {"arm": "variant-1"},
        {"fork_id": "f1"},
    ],
)
def test_every_identifying_field_changes_the_key(change: dict[str, object]) -> None:
    assert make_spec(**change).run_key != make_spec().run_key


# --- planning, idempotency, resume -------------------------------------------------------------


def test_plan_is_idempotent_and_skips_done_runs(engine: Engine, blobs: BlobStore) -> None:
    specs = [make_spec(repeat_idx=i) for i in range(3)]

    async def scenario() -> list[RunSpec]:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "analytics-calibration-v1",
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={"k": 1},
            )
            todo = await ledger.plan(specs)
            assert todo == specs
            handle = await ledger.start(specs[0])
            await handle.finish(["Splunk"], extraction="extractor")
            return await ledger.plan([*specs, specs[1]])  # duplicates are ignored

    assert asyncio.run(scenario()) == specs[1:]
    assert len(rows(engine, t.runs)) == 3


def test_resume_after_a_crash(engine: Engine, blobs: BlobStore) -> None:
    specs = [make_spec(repeat_idx=i) for i in range(3)]

    async def before_crash() -> None:
        ledger = Ledger(engine, blobs)
        await ledger.writer.start()
        await ledger.register_experiment(
            "analytics-calibration-v1",
            kind="calibration",
            category="analytics",
            config_hash="c" * 64,
            snapshot={},
        )
        await ledger.plan(specs)
        done = await ledger.start(specs[0])
        await done.event("search", query="analytics for small team")
        await done.finish(["Splunk", "Sentinel"], extraction="extractor")
        crashed = await ledger.start(specs[1])
        await crashed.event("search", query="analytics pricing")
        await crashed.cost(Usage("llm", "anthropic", "anthropic/m", input_tokens=100))
        await ledger.writer.flush()
        assert ledger.writer._task is not None
        ledger.writer._task.cancel()  # the process dies: no finish, no close

    async def after_restart() -> list[RunSpec]:
        async with Ledger(engine, blobs) as ledger:
            todo = await ledger.plan(specs)
            handle = await ledger.start(todo[0])
            assert handle.attempt == 2
            await handle.cost(Usage("llm", "anthropic", "anthropic/m", input_tokens=50))
            await handle.finish(["Splunk"], extraction="extractor")
            return todo

    asyncio.run(before_crash())
    run_rows = {r["repeat_idx"]: r for r in rows(engine, t.runs)}
    assert run_rows[1]["status"] == "running"  # left behind by the crash

    todo = asyncio.run(after_restart())
    assert todo == specs[1:]  # the done run is skipped, the crashed one comes back
    run_rows = {r["repeat_idx"]: r for r in rows(engine, t.runs)}
    assert (run_rows[1]["status"], run_rows[1]["attempt"]) == ("done", 2)
    events = [(e["run_key"], e["attempt"]) for e in rows(engine, t.events)]
    assert (specs[1].run_key, 1) in events  # the crashed attempt stays auditable
    costs = sorted((c["attempt"], c["input_tokens"]) for c in rows(engine, t.costs))
    assert costs == [(1, 100), (2, 50)]  # money spent by the crashed attempt is kept
    shortlist = [
        r["raw_name"] for r in rows(engine, t.shortlists) if r["run_key"] == specs[1].run_key
    ]
    assert shortlist == ["Splunk"]


def test_finish_writes_results_and_status_together(engine: Engine, blobs: BlobStore) -> None:
    spec = make_spec()

    async def scenario() -> None:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "analytics-calibration-v1",
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={},
            )
            await ledger.plan([spec])
            handle = await ledger.start(spec)
            async with (
                handle.span("agent") as parent,
                handle.span("search", parent=parent, query="q") as span,
            ):
                span.set(results=10)
            await handle.finish(
                ["Splunk", "Exabeam"],
                [Citation("https://www.splunk.com/", "answer", "Splunk")],
                extraction="extractor",
                answer="I recommend Splunk and Exabeam.",
                model_version="model-2026-11",
            )

    asyncio.run(scenario())
    (run,) = rows(engine, t.runs)
    assert (run["status"], run["extraction"], run["model_version"]) == (
        "done",
        "extractor",
        "model-2026-11",
    )
    assert blobs.get(run["answer_blob"]) == b"I recommend Splunk and Exabeam."
    assert [(r["rank"], r["raw_name"]) for r in rows(engine, t.shortlists)] == [
        (1, "Splunk"),
        (2, "Exabeam"),
    ]
    spans = {e["name"]: e for e in rows(engine, t.events)}
    assert spans["search"]["parent_id"] == spans["agent"]["span_id"]
    assert spans["search"]["attributes"] == {"query": "q", "results": 10}


def test_cost_reservation_release_cannot_remove_actual_or_other_attempt_costs(
    engine: Engine, blobs: BlobStore
) -> None:
    spec = make_spec()

    async def scenario() -> None:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                spec.experiment,
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={},
            )
            await ledger.plan([spec])
            first = await ledger.start(spec)
            reservation = await first.reserve_cost(0.5, "extractor")
            assert rows(engine, t.costs)[0]["usd"] == 0.5  # committed before returning
            await first.cost(Usage("llm", "google", "gemini/test", input_tokens=100))
            actual = next(r["cost_id"] for r in rows(engine, t.costs) if r["kind"] == "llm")
            with pytest.raises(StorageError, match="reservation"):
                await first.release_cost(actual)
            second = await ledger.start(spec)
            with pytest.raises(StorageError, match="reservation"):
                await second.release_cost(reservation)
            assert len(rows(engine, t.costs)) == 2
            await first.release_cost(reservation)
            assert [r["cost_id"] for r in rows(engine, t.costs)] == [actual]

    asyncio.run(scenario())


def test_failed_runs_are_retried(engine: Engine, blobs: BlobStore) -> None:
    spec = make_spec()

    async def scenario() -> list[RunSpec]:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "analytics-calibration-v1",
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={},
            )
            await ledger.plan([spec])
            handle = await ledger.start(spec)
            await handle.fail("provider returned 529")
            return await ledger.plan([spec])

    assert asyncio.run(scenario()) == [spec]
    (run,) = rows(engine, t.runs)
    assert (run["status"], run["error"]) == ("failed", "provider returned 529")


def test_a_failed_write_stops_the_writer_loudly(engine: Engine, blobs: BlobStore) -> None:
    async def scenario() -> None:
        async with Ledger(engine, blobs) as ledger:
            # a run that was never planned: the events foreign key rejects the span
            orphan = RunHandle(ledger, make_spec(), attempt=1)
            await orphan.event("search")
            with pytest.raises(StorageError, match="writer failed"):
                await ledger.writer.flush()
            with pytest.raises(StorageError, match="writer failed"):
                await ledger.writer.submit(lambda conn: None)

    with pytest.raises(StorageError, match="writer failed"):  # closing does not hide it either
        asyncio.run(scenario())


def test_one_bad_write_does_not_roll_back_other_runs(engine: Engine, blobs: BlobStore) -> None:
    good = make_spec()

    async def scenario() -> None:
        ledger = Ledger(engine, blobs)
        await ledger.writer.start()
        await ledger.register_experiment(
            "analytics-calibration-v1",
            kind="calibration",
            category="analytics",
            config_hash="c" * 64,
            snapshot={},
        )
        await ledger.plan([good])
        handle = await ledger.start(good)
        # the same batch: an event of a good run, an orphan event (FK violation), another event
        await handle.event("before")
        await RunHandle(ledger, make_spec(intent_id="ghost"), attempt=1).event("orphan")
        await handle.event("after")
        with pytest.raises(StorageError):
            await ledger.writer.close()

    asyncio.run(scenario())
    assert sorted(e["name"] for e in rows(engine, t.events)) == ["after", "before"]


@pytest.mark.parametrize(
    ("attrs", "error"),
    [
        ({"path": Path("/x")}, TypeError),
        ({"n": float("nan")}, TypeError),
        ({"big": "x" * 20_000}, ValueError),
    ],
)
def test_bad_attributes_fail_at_the_call_site(
    engine: Engine, blobs: BlobStore, attrs: dict[str, object], error: type[Exception]
) -> None:
    spec = make_spec()

    async def scenario() -> None:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "analytics-calibration-v1",
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={},
            )
            await ledger.plan([spec])
            handle = await ledger.start(spec)
            with pytest.raises(error):
                await handle.event("search", **attrs)
            await handle.finish(["Splunk"], extraction="extractor")  # the writer is still healthy

    asyncio.run(scenario())


def test_flush_never_hangs_after_the_writer_is_cancelled(engine: Engine, blobs: BlobStore) -> None:
    async def scenario() -> None:
        ledger = Ledger(engine, blobs)
        await ledger.writer.start()
        assert ledger.writer._task is not None
        ledger.writer._task.cancel()
        await asyncio.sleep(0)
        with pytest.raises(StorageError):
            await asyncio.wait_for(ledger.writer.flush(), timeout=2)
        with pytest.raises(StorageError):
            await ledger.writer.submit(lambda conn: None)

    asyncio.run(scenario())


def test_cancelled_close_leaves_a_closed_writer(engine: Engine, blobs: BlobStore) -> None:
    async def scenario() -> None:
        ledger = Ledger(engine, blobs)
        await ledger.writer.start()
        closing = asyncio.create_task(ledger.writer.close())
        await asyncio.sleep(0)
        closing.cancel()
        await asyncio.gather(closing, return_exceptions=True)
        with pytest.raises(StorageError):
            await ledger.writer.submit(lambda conn: None)
        with pytest.raises(StorageError):
            await asyncio.wait_for(ledger.writer.flush(), timeout=2)

    asyncio.run(scenario())


def test_submit_during_close_is_refused(engine: Engine, blobs: BlobStore) -> None:
    async def scenario() -> None:
        ledger = Ledger(engine, blobs)
        await ledger.writer.start()
        closing = asyncio.create_task(ledger.writer.close())
        await asyncio.sleep(0)
        with pytest.raises(StorageError, match="closed"):
            await ledger.writer.submit(lambda conn: None)
        await closing

    asyncio.run(scenario())


def test_attempt_numbers_are_unique_even_for_immediate_retries(
    engine: Engine, blobs: BlobStore
) -> None:
    spec = make_spec()

    async def scenario() -> tuple[int, int]:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "analytics-calibration-v1",
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={},
            )
            await ledger.plan([spec])
            first, second = await asyncio.gather(ledger.start(spec), ledger.start(spec))
            return first.attempt, second.attempt

    assert sorted(asyncio.run(scenario())) == [1, 2]


def test_a_stale_attempt_cannot_overwrite_the_newer_one(engine: Engine, blobs: BlobStore) -> None:
    spec = make_spec()

    async def scenario() -> None:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "analytics-calibration-v1",
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={},
            )
            await ledger.plan([spec])
            old = await ledger.start(spec)
            new = await ledger.start(spec)
            await new.finish(["Splunk"], extraction="extractor")
            with pytest.raises(StorageError, match="stale"):
                await old.finish(["Exabeam"], extraction="extractor")
            with pytest.raises(StorageError, match="stale"):
                await old.fail("late failure")

    asyncio.run(scenario())
    (run,) = rows(engine, t.runs)
    assert (run["status"], run["attempt"]) == ("done", 2)
    assert [r["raw_name"] for r in rows(engine, t.shortlists)] == ["Splunk"]


def test_resume_when_the_crash_lost_queued_writes(engine: Engine, blobs: BlobStore) -> None:
    spec = make_spec()

    async def crash() -> None:
        ledger = Ledger(engine, blobs)
        await ledger.writer.start()
        await ledger.register_experiment(
            "analytics-calibration-v1",
            kind="calibration",
            category="analytics",
            config_hash="c" * 64,
            snapshot={},
        )
        await ledger.plan([spec])
        handle = await ledger.start(spec)
        await handle.event("search")  # queued, never flushed
        assert ledger.writer._task is not None
        ledger.writer._task.cancel()

    async def restart() -> int:
        async with Ledger(engine, blobs) as ledger:
            (todo,) = await ledger.plan([spec])
            handle = await ledger.start(todo)
            await handle.finish(["Splunk"], extraction="extractor")
            return handle.attempt

    asyncio.run(crash())
    assert asyncio.run(restart()) == 2
    assert rows(engine, t.runs)[0]["status"] == "done"


def test_an_experiment_name_cannot_change_kind(engine: Engine, blobs: BlobStore) -> None:
    async def scenario() -> None:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "acme", kind="calibration", category="analytics", config_hash="c" * 64, snapshot={}
            )
            with pytest.raises(StorageError, match="already exists as a calibration"):
                await ledger.register_experiment(
                    "acme", kind="check", category="crm", config_hash="d" * 64, snapshot={}
                )

    asyncio.run(scenario())


# --- secrets -----------------------------------------------------------------------------------

SECRET = "zz-planted-secret-value-0042"
KEY_SHAPED = "sk-" + "ant-api03-" + "K9" * 20  # credential-shaped, not an env value


def test_secrets_never_reach_the_database_or_blobs(
    engine: Engine, blobs: BlobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("brao_TEST_API_KEY", SECRET)
    spec = make_spec(intent_id=f"i-{SECRET}")

    async def scenario() -> None:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "analytics-calibration-v1",
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={"api_key_env": "brao_TEST_API_KEY", "leak": SECRET},
            )
            await ledger.plan([spec])
            handle = await ledger.start(spec)
            await handle.event(
                f"call {SECRET}", header=f"x-api-key: {SECRET}", nested={"k": [SECRET]}
            )
            await handle.cost(Usage("llm", "anthropic", f"model-{SECRET}", input_tokens=1))
            await handle.blob(f"transcript {SECRET}", "application/json")
            await handle.finish(
                [f"Vendor {SECRET}"],
                [Citation(f"https://example.com/?key={SECRET}", "answer", f"title {SECRET}")],
                extraction="extractor",
                answer=f"answer {SECRET}",
                model_version=SECRET,
            )
            other = make_spec(repeat_idx=1)
            await ledger.plan([other])
            failing = await ledger.start(other)
            async with failing.span("call") as span:
                span.set(note="x")
            with pytest.raises(RuntimeError):
                async with failing.span("call"):
                    raise RuntimeError("x" * 480 + SECRET)  # truncation must not cut it in half
            await failing.fail(f"401 Unauthorized: key {SECRET}")
            await ledger.put_blob(b"payload", f"text/{KEY_SHAPED}")
            shaped = make_spec(repeat_idx=2, category=KEY_SHAPED)
            await ledger.plan([shaped])
            shaped_run = await ledger.start(shaped)
            await shaped_run.finish(
                [KEY_SHAPED], [Citation("https://example.com/", KEY_SHAPED)], extraction=KEY_SHAPED
            )

    asyncio.run(scenario())

    meta = MetaData()
    meta.reflect(engine)
    with engine.connect() as conn:
        for table in meta.sorted_tables:
            for row in conn.execute(select(table)):
                stored = repr(tuple(row))
                assert SECRET[:10] not in stored, f"(part of) a secret stored in table {table.name}"
                assert KEY_SHAPED not in stored, f"credential-shaped value stored in {table.name}"
    for path in (tmp_path / "runs" / "blobs").rglob("*.gz"):
        assert SECRET.encode() not in gzip.decompress(path.read_bytes()), path


def test_many_concurrent_runs_share_one_writer(engine: Engine, blobs: BlobStore) -> None:
    specs = [make_spec(repeat_idx=i) for i in range(50)]

    async def one(ledger: Ledger, spec: RunSpec) -> None:
        handle = await ledger.start(spec)
        for step in range(5):
            await handle.event("step", n=step)
            await asyncio.sleep(0)
        await handle.cost(Usage("llm", "anthropic", "anthropic/m", input_tokens=10))
        await handle.finish([f"Vendor {spec.repeat_idx}"], extraction="extractor")

    async def scenario() -> None:
        async with Ledger(engine, blobs) as ledger:
            await ledger.register_experiment(
                "analytics-calibration-v1",
                kind="calibration",
                category="analytics",
                config_hash="c" * 64,
                snapshot={},
            )
            await ledger.plan(specs)
            await asyncio.gather(*(one(ledger, spec) for spec in specs))

    asyncio.run(scenario())
    assert {r["status"] for r in rows(engine, t.runs)} == {"done"}
    assert len(rows(engine, t.events)) == 250
    assert len(rows(engine, t.costs)) == 50
    assert len(rows(engine, t.shortlists)) == 50
