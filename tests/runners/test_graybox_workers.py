"""Agreement and A/B workers share the budget and frozen sources, never a history."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

from brao.calibration import graybox
from brao.errors import BudgetCapReached, ConfigError, ReservationDenied
from brao.storage.blobs import BlobStore
from brao.storage.db import open_engine
from brao.web.fetch import FetchResult
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import RIVAL, SUPPORT, baseline_command, experiment  # noqa: F401
from tests.runners.test_graybox_pool import _top_up_seed, add_scenario
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401


def set_workers(source, limit):
    providers = source.parent / "providers.yml"
    cfg = YAML().load(providers)
    cfg["concurrency"] = {"openai": limit, "anthropic": limit}
    YAML().dump(cfg, providers)


@pytest.mark.parametrize("experiment", ["anthropic"], indirect=True)
def test_fixed_agreement_uses_eight_workers_and_preserves_history(experiment, monkeypatch):  # noqa: F811
    from tests.runners.test_blackbox_anthropic import NO_SEARCH, StandIn, message

    args, source, _, _, _ = experiment
    set_workers(source, 8)
    data = json.loads(source.read_text())
    pairs = data["agreement"]["scenarios"]["region"]["pairs"]
    for i in range(3, 11):
        extra = json.loads(json.dumps(pairs[1]).replace("native-2-", f"native-{i}-"))
        extra["pair"] = i
        pairs.append(extra)
        for field in ("texts", "web"):
            for step in (1, 2, 3):
                data[field][f"native-{i}-{step}"] = data[field][f"native-2-{step}"]
    for i, pair in enumerate(pairs, 1):
        pair["bb"]["turns"]["1"]["question"] = f"Buyer number {i}?"
    source.write_text(json.dumps(data))
    active = peak = 0
    gate = asyncio.Event()
    histories = []

    class Client(StandIn):
        async def create(self, **kwargs):
            nonlocal active, peak
            history = kwargs["messages"]
            histories.append(history)
            active += 1
            peak = max(active, peak)
            if active == 8:
                gate.set()
            try:
                await asyncio.wait_for(gate.wait(), timeout=5)
                first = history[0]["content"]
                return message([{"type": "text", "text": f"Elastic. {first}"}], usage=NO_SEARCH)
            finally:
                active -= 1

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield Client()

    monkeypatch.setattr(graybox, "anthropic_client", session)
    command, folder = baseline_command(args, source)
    command += ["--pairs", 10, "--method", "fixed"]
    assert "up to 8 concurrent pairs" in cli(*command, "--dry-run")
    assert not histories
    cli(*command, "--approve-usd", 20)
    assert peak == 8
    assert len(histories) == 30
    for i in range(1, 11):
        label = f"Buyer number {i}?"
        group = [h for h in histories if label in str(h[0]["content"])]
        assert [len(h) for h in group] == [1, 3, 5]
        for history in group:
            assert all(label in str(m["content"]) for m in history if m["role"] == "assistant")
    report = json.loads(next(folder.glob("graybox-agreement-*/report.json")).read_text())
    assert report["graybox"]["completed_pairs"] == 10
    assert [r["pair"] for r in report["dialogues"]] == list(range(1, 11))
    set_workers(source, 2)
    cli(*command, "--approve-usd", 20)
    assert len(histories) == 30


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (["--method", "fixed"], 2),
        (["--method", "sequential", "--goal", "precision"], 2),
        (["--method", "sequential", "--goal", "precision", "--half-width-pp", 10], 2),
        (["--method", "sequential", "--goal", "equivalence"], 2),
        (["--method", "sequential", "--goal", "equivalence", "--jobs", 1], 1),
    ],
)
def test_pair_workers_respect_stopping_rule(experiment, monkeypatch, options, expected):  # noqa: F811
    args, source, _, calls, fetched = experiment
    set_workers(source, 2)
    command, _ = baseline_command(args, source)
    dialogue = graybox.Replay.dialogue
    active = peak = 0

    async def replay(*args, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            await asyncio.sleep(0)
            return await dialogue(*args, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(graybox.Replay, "dialogue", replay)
    cli(*command, *options, "--pairs", 2, "--approve-usd", 10)
    assert peak == expected
    assert len(calls) == 6
    assert fetched.count(RIVAL) == 1


@pytest.mark.parametrize("kind", ["ab", "agreement"])
def test_fixed_refills_a_free_slot_before_the_slow_pair_finishes(experiment, monkeypatch, kind):  # noqa: F811
    args, source, check, calls, _ = experiment
    add_scenario(source)
    command, folder = (args, check.out) if kind == "ab" else baseline_command(args, source)
    set_workers(args[2] if kind == "ab" else source, 2)
    command += ["--scenario", "other", "--method", "fixed", "--pairs", 3]
    original = graybox.Replay.dialogue
    last_started = asyncio.Event()
    started, finished = [], []

    async def delayed(self, row, *args, **kwargs):
        started.append(row.number)
        if row.number == 1:
            await asyncio.wait_for(last_started.wait(), timeout=5)
        elif row.number == 3:
            assert finished == [2]
            last_started.set()
        await original(self, row, *args, **kwargs)
        finished.append(row.number)

    monkeypatch.setattr(graybox.Replay, "dialogue", delayed)
    assert "free workers take the next pair" in cli(*command, "--dry-run")
    cli(*command, "--approve-usd", 10)
    assert started == [1, 2, 3]
    result = json.loads(next(folder.glob("graybox-*/report.json")).read_text())
    assert [r["pair"] for r in result["dialogues"]] == [1, 2, 3]
    assert result["graybox"]["completed_pairs"] == 3
    count = len(calls)
    cli(*command, "--approve-usd", 10)
    assert len(calls) == count


@pytest.mark.parametrize("kind", ["ab", "agreement"])
def test_fixed_refill_crosses_from_seed_to_fresh_and_keeps_ids(experiment, monkeypatch, kind):  # noqa: F811
    command, folder, _, _, names = _top_up_seed(experiment, monkeypatch, kind=kind)
    set_workers(experiment[1], 2)
    if kind == "ab":
        set_workers(command[2], 2)
    replay = graybox.Replay.dialogue
    acquire = graybox.graybox_native.acquire
    last_started = asyncio.Event()
    native_ids = []

    async def slow_first(self, row, *args, **kwargs):
        if row.number == 1:
            await asyncio.wait_for(last_started.wait(), timeout=5)
        await replay(self, row, *args, **kwargs)

    async def native(*args, **kwargs):
        native_ids.append(args[3])
        if args[3] == 5:
            last_started.set()
        return await acquire(*args, **kwargs)

    monkeypatch.setattr(graybox.Replay, "dialogue", slow_first)
    monkeypatch.setattr(graybox.graybox_native, "acquire", native)
    command += ["--pairs", 5, "--method", "fixed", "--approve-usd", 20]
    cli(*command)
    assert native_ids == [3, 4, 5]
    result = json.loads(next(folder.glob(f"graybox-{kind}-*/report.json")).read_text())
    assert result["graybox"]["completed_pairs"] == 5
    assert [r["scenario"] for r in result["dialogues"]] == names * 2 + names[:1]
    cli(*command)
    assert native_ids == [3, 4, 5]


@pytest.mark.parametrize("kind", ["ab", "agreement"])
def test_new_goal_defaults_to_full_fixed_sample(experiment, kind):  # noqa: F811
    args, source, check, calls, _ = experiment
    command, folder = (args, check.out) if kind == "ab" else baseline_command(args, source)
    command += ["--goal", "precision", "--half-width-pp", 100, "--turn", 1, "--jobs", 1]
    assert "fixed target" in cli(*command, "--dry-run")
    assert not calls
    # Even though the first pair meets this width, both pairs must be measured.
    cli(*command, "--pairs", 2, "--approve-usd", 10)
    path = next(folder.glob(f"graybox-{kind}-*/report.json"))
    panel = json.loads(path.read_text())["graybox"]
    assert panel["primary_result"]["method"] == "fixed"
    assert "Newcombe" in panel["interval_method"]
    assert panel["completed_pairs"] == panel["planned_pairs"] == 2
    assert panel["primary_result"]["decision"] == "Requested precision reached"
    contrast = "variant_vs_original" if kind == "ab" else "original_vs_native"
    change = panel["turns"]["1"][contrast]
    assert panel["primary_result"]["difference_interval_pp"] == change["difference_interval_pp"]
    before = len(calls)
    forecast = cli("plan", "sample-size", path, "--turn", 1, "--half-width-pp", 10)
    assert "271 fully scored pairs" in forecast
    assert len(calls) == before
    assert "fixed target of 2" in cli(*command, "--dry-run")
    with pytest.raises(ConfigError, match="fixed pair count"):
        cli(*command, "--pairs", 3, "--dry-run")


def test_legacy_fixed_design_keeps_original_interval(experiment, monkeypatch):  # noqa: F811
    args, source, _, _, _ = experiment
    command, folder = baseline_command(args, source)
    bind = graybox.bind_check_plan

    def save_old_design(study, stage, plan, **kwargs):
        plan["primary"].pop("interval_method")
        bind(study, stage, plan, save=True)

    with monkeypatch.context() as patch:
        patch.setattr(graybox, "bind_check_plan", save_old_design)
        cli(*command, "--pairs", 2, "--dry-run")
    cli(*command, "--pairs", 2, "--approve-usd", 10)
    panel = json.loads(next(folder.glob("graybox-agreement-*/report.json")).read_text())["graybox"]
    assert panel["primary_result"]["method"] == "fixed"
    assert "confidence sequences" in panel["interval_method"]
    assert "interval_method" not in panel["design"]["primary"]


@pytest.mark.parametrize("kind", ["ab", "agreement"])
@pytest.mark.parametrize("jobs", [1, 2])
def test_sequential_decisions_wait_for_all_workers(experiment, monkeypatch, kind, jobs):  # noqa: F811
    args, source, _, calls, _ = experiment
    command = args if kind == "ab" else baseline_command(args, source)[0]
    set_workers(args[2] if kind == "ab" else source, 3)
    # Even the first pair satisfies this deliberately wide precision target.
    command += [
        "--method",
        "sequential",
        "--pairs",
        2,
        "--goal",
        "precision",
        "--half-width-pp",
        100,
        "--turn",
        1,
    ]
    with pytest.raises(ConfigError, match="configured provider limit 3"):
        cli(*command, "--dry-run", "--jobs", 4)
    assert "up to 3 concurrent pairs" in cli(*command, "--dry-run")
    assert not calls
    replay = graybox.Replay.dialogue
    started = []
    gate = asyncio.Event()

    async def concurrent(self, row, *args, **kwargs):
        started.append(row.number)
        if len(started) == jobs:
            gate.set()
        await asyncio.wait_for(gate.wait(), timeout=3)
        return await replay(self, row, *args, **kwargs)

    monkeypatch.setattr(graybox.Replay, "dialogue", concurrent)
    output = cli(*command, "--jobs", jobs, "--approve-usd", 10)
    assert "checked after each " + ("batch" if jobs > 1 else "pair") in output
    assert started == list(range(1, jobs + 1))
    count = len(calls)
    assert count > 0
    cli(*command, "--jobs", 3, "--approve-usd", 10)
    assert len(calls) == count


def test_old_sequential_plan_keeps_exact_stop_on_resume(experiment, monkeypatch):  # noqa: F811
    args, source, _, calls, _ = experiment
    set_workers(source, 3)
    command, _ = baseline_command(args, source)
    command += ["--goal", "equivalence", "--margin-pp", 100]
    bind = graybox.bind_check_plan

    def save_old_design(study, stage, plan, **kwargs):
        assert plan.pop("sequential_stopping") == "batch"
        bind(study, stage, plan, save=True)

    with monkeypatch.context() as patch:
        patch.setattr(graybox, "bind_check_plan", save_old_design)
        cli(*command, "--method", "sequential", "--dry-run")
    assert "checked after each pair" in cli(*command, "--dry-run")
    with pytest.raises(ConfigError, match="--jobs 1"):
        cli(*command, "--jobs", 2, "--dry-run")
    assert not calls
    cli(*command, "--approve-usd", 10)
    assert len(calls) == 3


def test_sequential_pool_never_exceeds_total_cap(experiment):  # noqa: F811
    args, source, _, calls, _ = experiment
    add_scenario(source)
    set_workers(source, 8)
    command, folder = baseline_command(args, source)
    command += [
        "--method",
        "sequential",
        "--scenario",
        "other",
        "--pairs",
        2,
        "--goal",
        "equivalence",
    ]
    cli(*command, "--approve-usd", 10)
    path = next(folder.glob("graybox-agreement-*/report.json"))
    report = json.loads(path.read_text())
    assert [r["pair"] for r in report["dialogues"]] == [1, 2]
    count = len(calls)
    cli(*command, "--approve-usd", 10)
    assert len(calls) == count


@pytest.mark.parametrize("pre_send", [False, True])
def test_pause_drains_siblings_and_retries_only_unsent_calls(experiment, monkeypatch, pre_send):  # noqa: F811
    args, source, _, calls, _ = experiment
    set_workers(source, 2)
    command, folder = baseline_command(args, source)
    command += ["--pairs", 2, "--approve-usd", 10]
    answer = graybox.Replay.answer
    blocked = False

    async def interrupted(self, row, turn, *args, **kwargs):
        nonlocal blocked
        if row.number == 1 and turn.number == 2 and not blocked:
            blocked = True
            if pre_send:
                raise ReservationDenied("another reply holds the balance")
            raise BudgetCapReached("continuation stopped after a charge")
        return await answer(self, row, turn, *args, **kwargs)

    monkeypatch.setattr(graybox.Replay, "answer", interrupted)
    output = cli(*command)
    assert blocked
    report = json.loads(next(folder.glob("graybox-agreement-*/report.json")).read_text())
    assert report["graybox"]["completed_pairs"] == (2 if pre_send else 1)
    if not pre_send:
        assert "continuation stopped" in output
        assert len(calls) == 4
        set_workers(source, 1)
        cli(*command)
    assert len(calls) == 6


def test_concurrent_replies_cannot_both_reserve_the_last_balance(experiment, monkeypatch):  # noqa: F811
    from brao.storage.ledger import RunHandle

    args, source, _, calls, _ = experiment
    set_workers(source, 2)
    command, folder = baseline_command(args, source)
    command += ["--pairs", 2, "--budget-usd", 0.75, "--approve-usd", 1]

    # Both estimates fit. The actual history makes the first two requests
    # cost more to reserve. Force both past preflight before either books.
    def price(self, row, turn, **kwargs):
        return 0.5 if kwargs.get("history") is not None else 0.01

    arrived = 0
    denied = 0
    gate = asyncio.Event()
    reserve = RunHandle.reserve_cost

    async def reserve_together(self, usd, item, **kwargs):
        nonlocal arrived, denied
        if item.startswith("buyer:") and arrived < 2:
            arrived += 1
            if arrived == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), timeout=3)
        try:
            return await reserve(self, usd, item, **kwargs)
        except ReservationDenied:
            denied += 1
            raise

    monkeypatch.setattr(graybox.ReplayPrice, "__call__", price)
    monkeypatch.setattr(RunHandle, "reserve_cost", reserve_together)
    cli(*command)
    report = json.loads(next(folder.glob("graybox-agreement-*/report.json")).read_text())
    assert denied == 1
    assert len(calls) == 6
    assert report["graybox"]["completed_pairs"] == 2
    assert report["graybox"]["spent_usd"] < 0.75


@pytest.mark.parametrize("interrupt", [False, True])
def test_fresh_pairs_keep_assignment_order(experiment, monkeypatch, interrupt):  # noqa: F811
    args, folder, _, _, names = _top_up_seed(experiment, monkeypatch)
    set_workers(experiment[1], 2)
    acquire = graybox.graybox_native.acquire
    last = asyncio.Event()
    finish = []

    async def native(*args, **kwargs):
        number = args[3]
        if number == 3:
            await asyncio.wait_for(last.wait(), timeout=5)
        receipt = await acquire(*args, **kwargs)
        finish.append(number)
        last.set()
        if interrupt and number == 3:
            raise BudgetCapReached("paused native")
        return receipt

    monkeypatch.setattr(graybox.graybox_native, "acquire", native)
    options = [*args, "--method", "fixed", "--pairs", 4, "--approve-usd", 15]
    output = cli(*options)
    assert finish == [4, 3]
    if interrupt:
        assert "paused native" in output
        monkeypatch.setattr(graybox.graybox_native, "acquire", acquire)
        cli(*options)
    report = json.loads(next(folder.glob("graybox-agreement-*/report.json")).read_text())
    assert report["graybox"]["completed_pairs"] == 4
    assert [r["scenario"] for r in report["dialogues"]] == names * 2


@pytest.mark.parametrize("kind", ["agreement", "ab"])
def test_workers_resume_multiple_reserved_native_pairs_at_the_cap(experiment, monkeypatch, kind):  # noqa: F811
    args, folder, _, _, names = _top_up_seed(experiment, monkeypatch, kind=kind)
    set_workers(experiment[1], 2)
    command = [
        *args,
        "--goal",
        "precision",
        "--half-width-pp",
        1,
        "--pairs",
        4,
        "--jobs",
        2,
        "--approve-usd",
        15,
    ]
    acquire = graybox.graybox_native.acquire
    barrier = asyncio.Barrier(2)
    seen = []

    async def synchronize(*args, **kwargs):
        seen.append(args[3])
        await asyncio.wait_for(barrier.wait(), timeout=4)
        if pause:
            raise BudgetCapReached("paused both native pairs")
        return await acquire(*args, **kwargs)

    monkeypatch.setattr(graybox.graybox_native, "acquire", synchronize)
    pause = True
    assert "paused both native pairs" in cli(*command)
    assert seen == [3, 4]
    pause = False
    barrier = asyncio.Barrier(2)
    cli(*command)
    assert seen == [3, 4, 3, 4]
    path = next(folder.glob(f"graybox-{kind}-*/report.json"))
    report = json.loads(path.read_text())
    assert report["graybox"]["completed_pairs"] == 4
    assert [r["scenario"] for r in report["dialogues"]] == names * 2


@pytest.mark.asyncio
async def test_overlapping_reads_freeze_each_document_once(tmp_path):
    blobs = BlobStore.local(tmp_path / "blobs")
    engine = open_engine(tmp_path / "results.sqlite")
    calls = []
    both = asyncio.Event()

    async def fetch(url, *, page_chars):
        calls.append(url)
        if len(set(calls)) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=2)
        return FetchResult(url, url, status="ok", text_blob=blobs.put(url, "text/plain").sha256)

    try:
        pages = graybox.PageSnapshots(
            engine, blobs, SimpleNamespace(fetch=fetch), "study", "agreement", {}
        )
        first, second, other = await asyncio.gather(
            pages.get(RIVAL), pages.get(RIVAL), pages.get(SUPPORT)
        )
        assert calls == [RIVAL, SUPPORT]
        assert first == second
        assert first[1] == RIVAL
        assert other[1] == SUPPORT
    finally:
        engine.dispose()
