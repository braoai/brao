"""Black-box measurement end to end with fake providers (no network)."""

from __future__ import annotations

import asyncio
import datetime as dt
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from brao.budget.guard import spent
from brao.config.calibration import Provider
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError
from brao.llm.base import LLMError
from brao.llm.fake import FakeLLM
from brao.runners.blackbox.fake import FakeBlackBox
from brao.runners.blackbox.measure import Summary, extractor_provider, run_blackbox
from brao.runners.study import load_study
from brao.storage import schema as t
from brao.storage.db import open_engine
from tests.runners.conftest import edit, freeze, make_intents

JSON_ANSWER = 'Splunk fits.\n```json\n{"shortlist": [{"vendor": "Splunk", "rank": 1}]}\n```'
EXTRACTED = '{"shortlist": [{"vendor": "Elastic", "rank": 1}]}'


class Fakes:
    """Fake black boxes and extractors, remembering what they were asked."""

    def __init__(self, respond: Any = None, tokens: tuple[int, int] = (1000, 200)) -> None:
        self.respond = respond or (lambda prompt: JSON_ANSWER)
        self.tokens = tokens
        self.boxes: dict[str, FakeBlackBox] = {}
        self.extractors: dict[str, FakeLLM] = {}

    def box(self, provider: Provider) -> FakeBlackBox:
        box = FakeBlackBox(
            provider.name,
            self.respond,
            model=provider.model.split("/", 1)[1],
            item=provider.model,
            citations=(
                "https://www.g2.com/analytics",
                "https://www.g2.com/analytics",
                "https://splunk.com",
            ),
            tokens=self.tokens,
            localized=True,
        )
        self.boxes[provider.name] = box
        return box

    def llm(self, model: str, env: str) -> FakeLLM:
        llm = FakeLLM(lambda prompt: EXTRACTED)
        self.extractors[model] = llm
        return llm


def measure(path: Path, fakes: Fakes, **kwargs: Any) -> Summary:
    lines: list[str] = []
    kwargs.setdefault("today", dt.date(2026, 11, 9))
    summary = asyncio.run(
        run_blackbox(
            path,
            runner_factory=fakes.box,
            llm_factory=fakes.llm,
            echo=lines.append,
            **kwargs,
        )
    )
    summary.lines = lines  # type: ignore[attr-defined]
    return summary


def db_rows(study: Path, table: Any) -> list[Any]:
    engine = open_engine(study.parents[2] / "runs" / "brao.db", read_only=True)
    try:
        with engine.connect() as conn:
            return list(conn.execute(select(table)).all())
    finally:
        engine.dispose()


def test_dry_run_prints_the_estimate_and_runs_nothing(study: Path) -> None:
    fakes = Fakes()
    summary = measure(study, fakes, dry_run=True, split="train")
    assert summary.planned == summary.todo == 4 * 20 * 2  # train intents × repeats.bb × providers
    assert set(summary.estimate) == {"anthropic", "openai"}
    assert all(e.source == "prior" and e.per_run > 0 for e in summary.estimate.values())
    assert "estimate $" in "\n".join(summary.lines)  # type: ignore[attr-defined]
    assert fakes.boxes == {}
    assert db_rows(study, t.runs) == []


def test_main_accepts_individual_repeats_and_requires_selected_provider_counts(study: Path) -> None:
    from tests.runners.conftest import edit

    edit(study, "repeats: {bb: 20}", "repeats: {bb: {anthropic: 3, openai: 9}}")
    summary = measure(study, Fakes(), dry_run=True, split="train")
    assert summary.planned == 4 * (3 + 9)
    assert {p: e.runs for p, e in summary.estimate.items()} == {
        "anthropic": 12,
        "openai": 36,
    }
    edit(study, "anthropic: 3, openai: 9", "anthropic: 3")
    assert measure(study, Fakes(), dry_run=True, providers=["anthropic"]).planned == 18
    with pytest.raises(ConfigError, match="not set for openai"):
        measure(study, Fakes(), dry_run=True)


def test_above_the_threshold_needs_approval(study: Path) -> None:
    fakes = Fakes()
    with pytest.raises(CheckpointRequired, match="--approve-usd"):
        measure(study, fakes, split="train")
    with pytest.raises(CheckpointRequired):
        measure(study, fakes, split="train", approve_usd=1.0)  # less than the estimate
    assert fakes.boxes == {}
    assert db_rows(study, t.runs) == []


def test_runs_record_shortlists_citations_costs_and_events(study: Path) -> None:
    fakes = Fakes()
    summary = measure(study, fakes, split="train", repeats=10, approve_usd=50)  # 80 runs
    assert sum(summary.done.values()) == 80
    assert summary.failed == Counter()
    assert summary.stopped is None
    # Every buyer response, including unsolicited JSON, goes through the extractor.
    assert summary.extraction == Counter({"extractor": 80})
    runs = db_rows(study, t.runs)
    assert len(runs) == 80
    assert {r.status for r in runs} == {"done"}
    assert {r.model_version for r in runs} == {
        "claude-sonnet-5-5",
        "gpt-6.1-sol",
    }
    shortlists = db_rows(study, t.shortlists)
    assert Counter(s.raw_name for s in shortlists) == Counter({"Elastic": 80})
    citations = db_rows(study, t.citations)
    assert len(citations) == 2 * 80  # duplicates dropped per run
    costs = db_rows(study, t.costs)
    assert all(c.usd is not None for c in costs)
    assert sum(c.usd for c in costs) == pytest.approx(summary.usd)
    events = Counter(e.name for e in db_rows(study, t.events))
    assert events == Counter({"bb.run": 80, "bb.action": 80, "bb.extraction": 80})
    # the experiment, its intents and the vendor registry are registered
    assert [e.name for e in db_rows(study, t.experiments)] == ["analytics-calibration-v1"]
    assert len(db_rows(study, t.intents)) == 6
    expected = Counter(v.id for v in load_study(study).pack.vendors.vendors)
    assert Counter(row.vendor_id for row in db_rows(study, t.vendors)) == expected


def test_prompts_locations_and_extractors(study: Path) -> None:
    fakes = Fakes()
    measure(study, fakes, intent_ids=["g001"], repeats=10, approve_usd=10)  # g001: region UK
    for box in fakes.boxes.values():
        prompts = [p for p, _ in box.calls]
        # Concurrent requests may start out of repeat order; the planned multiset is fixed.
        assert Counter(prompts) == Counter(
            ["brief 1", "paraphrase 1.1", "paraphrase 1.2"][r % 3] for r in range(10)
        )
        assert {loc for _, loc in box.calls} == {"GB"}
    # cross-provider extraction: anthropic -> openai, openai -> google
    assert set(fakes.extractors) == {
        "openai/gpt-6.1-sol",
        "gemini/gemini-3.8-flash",
    }
    assert all(len(llm.prompts) == 10 for llm in fakes.extractors.values())


def test_restart_skips_done_runs_and_retries_failed_ones(study: Path) -> None:
    failing = Fakes(respond=lambda p: "<error>" if p.startswith("brief 1") else JSON_ANSWER)
    first = measure(study, failing, intent_ids=["g000", "g001"], repeats=3, providers=["openai"])
    assert first.failed == Counter({"openai": 1})
    assert first.done == Counter({"openai": 5})
    runs = {r.run_key: r for r in db_rows(study, t.runs)}
    assert Counter(r.status for r in runs.values()) == Counter({"done": 5, "failed": 1})
    failed_costs = [c for c in db_rows(study, t.costs) if runs[c.run_key].status == "failed"]
    assert failed_costs  # a failed call is still billed

    fakes = Fakes()
    second = measure(study, fakes, intent_ids=["g000", "g001"], repeats=3, providers=["openai"])
    assert (second.todo, second.done) == (1, Counter({"openai": 1}))
    (retried,) = [r for r in db_rows(study, t.runs) if r.attempt == 2]
    assert retried.status == "done"
    third = measure(study, Fakes(), intent_ids=["g000", "g001"], repeats=3, providers=["openai"])
    assert third.todo == 0


def test_refusals_are_outcomes_excluded_and_not_retried(study: Path) -> None:
    fakes = Fakes(respond=lambda p: "<refuse>")
    summary = measure(study, fakes, intent_ids=["g000"], repeats=2, providers=["anthropic"])
    assert summary.refused == Counter({"anthropic": 2})
    runs = db_rows(study, t.runs)
    assert {(r.status, r.extraction) for r in runs} == {("done", "refused")}
    again = measure(study, Fakes(), intent_ids=["g000"], repeats=2, providers=["anthropic"])
    assert again.todo == 0  # resampling refusals would hide them (METRICS §13)


def test_runs_failing_three_times_are_given_up(study: Path) -> None:
    args: dict[str, Any] = {"intent_ids": ["g000"], "repeats": 1, "providers": ["openai"]}
    for _ in range(3):
        assert measure(study, Fakes(respond=lambda p: "<error>"), **args).failed["openai"] == 1
    fakes = Fakes()
    fourth = measure(study, fakes, **args)
    assert fourth.todo == 0
    assert fourth.given_up == Counter({"openai": 1})
    assert "openai" not in fakes.boxes or fakes.boxes["openai"].calls == []


def test_without_approval_an_invocation_spends_at_most_the_threshold(study: Path) -> None:
    # $2 per run against a ~$0.21 prior: the estimate ($2.1 for 10 runs) needs no approval,
    # so the invocation may spend at most confirm_above_usd ($5)
    fakes = Fakes(tokens=(1_000_000, 0))
    with pytest.raises(BudgetCapReached, match="approved amount"):
        measure(study, fakes, intent_ids=["g000"], repeats=10, providers=["anthropic"])
    done = [r for r in db_rows(study, t.runs) if r.status == "done"]
    assert len(done) == 2  # $2 + $2; a third would pass $5
    assert sum(c.usd for c in db_rows(study, t.costs)) <= 5.0


def test_native_pauses_charge_each_request_and_stop_at_approved_budget(study: Path) -> None:
    from brao.runners.blackbox.factory import anthropic_runner
    from tests.runners.test_blackbox_anthropic import SEARCH, StandIn, message

    # Smoke has no enclosing scenario budget. A pause still incurs a bill.
    client = StandIn(*[message(SEARCH, "pause_turn") for _ in range(25)])
    with pytest.raises(BudgetCapReached, match="Claude continuation stopped by budget"):
        asyncio.run(
            run_blackbox(
                study,
                phase="smoke",
                intent_ids=["g000"],
                repeats=1,
                providers=["anthropic"],
                runner_factory=lambda p: anthropic_runner(p, client=client),
                llm_factory=Fakes().llm,
                approve_usd=0.41,
                today=dt.date(2026, 11, 9),
            )
        )
    costs = db_rows(study, t.costs)
    # $0.221 reserve and ~$0.014 per paused request. The old guard stopped after six.
    assert 12 < len(client.calls) < 25
    assert len(costs) == 3 * len(client.calls)
    assert sum(c.usd for c in costs) == pytest.approx(len(client.calls) * 0.014005)
    assert all(c.kind != "estimate" for c in costs)
    [attempt] = db_rows(study, t.runs)
    assert attempt.status == "failed"
    assert not attempt.answer_blob


def test_native_checks_remaining_money_before_grading_a_paid_reply(study: Path) -> None:
    from brao.runners.blackbox.factory import anthropic_runner
    from tests.runners.test_blackbox_anthropic import ANSWER, SEARCH, USAGE, StandIn, message

    client = StandIn(
        message(SEARCH, "pause_turn"), message([ANSWER], usage={**USAGE, "input_tokens": 130_000})
    )
    fakes = Fakes()
    with pytest.raises(BudgetCapReached, match="approved amount"):
        asyncio.run(
            run_blackbox(
                study,
                phase="smoke",
                intent_ids=["g000"],
                repeats=1,
                providers=["anthropic"],
                runner_factory=lambda p: anthropic_runner(p, client=client),
                llm_factory=fakes.llm,
                approve_usd=0.241,
                today=dt.date(2026, 11, 9),
            )
        )
    assert len(client.calls) == 2
    assert not any(grader.prompts for grader in fakes.extractors.values())
    [saved] = db_rows(study, t.runs)
    assert saved.status == "done"
    assert saved.answer_blob
    assert saved.extraction == "failed"
    assert sum(c.usd for c in db_rows(study, t.costs)) == pytest.approx(
        2 * 0.014005 + 129_000 * 2 / 1_000_000
    )


def test_native_rechecks_concurrent_spend_before_claude_continues(study: Path) -> None:
    from brao.runners.blackbox.factory import anthropic_runner
    from tests.runners.test_blackbox_anthropic import SEARCH, StandIn, message

    fakes = Fakes(tokens=(1_000_000, 0))

    class Interleaved(StandIn):
        async def create(self, **kwargs):
            # The other assistant spends more than the combined allowance.
            # Only let this outstanding call return once that spend is durable.
            async with asyncio.timeout(5):
                while not any(
                    c.kind == "llm" and c.provider == "openai" for c in db_rows(study, t.costs)
                ):
                    await asyncio.sleep(0.01)
            return await super().create(**kwargs)

    client = Interleaved(message(SEARCH, "pause_turn"))
    with pytest.raises(BudgetCapReached):
        asyncio.run(
            run_blackbox(
                study,
                phase="smoke",
                intent_ids=["g000"],
                repeats=1,
                runner_factory=lambda p: (
                    anthropic_runner(p, client=client) if p.name == "anthropic" else fakes.box(p)
                ),
                llm_factory=fakes.llm,
                approve_usd=0.5,
                today=dt.date(2026, 11, 9),
            )
        )
    assert len(client.calls) == 1
    assert not any(grader.prompts for grader in fakes.extractors.values())
    assert all(c.kind != "estimate" for c in db_rows(study, t.costs))


@pytest.mark.parametrize("lookup", [True, False])
def test_native_cancellation_bills_only_started_requests(study: Path, lookup: bool) -> None:
    from brao.runners.blackbox.factory import anthropic_runner
    from tests.runners.test_blackbox_anthropic import SEARCH, StandIn, message

    class Cancelled(StandIn):
        async def retrieve(self, model):
            if lookup:
                raise asyncio.CancelledError
            return await super().retrieve(model)

        async def create(self, **kwargs):
            if self.calls:
                self.calls.append(kwargs)
                raise asyncio.CancelledError
            return await super().create(**kwargs)

    client = Cancelled(message(SEARCH, "pause_turn"))
    args = {
        "phase": "smoke",
        "intent_ids": ["g000"],
        "providers": ["anthropic"],
        "runner_factory": lambda p: anthropic_runner(p, client=client),
        "llm_factory": Fakes().llm,
        "approve_usd": 0.445,
        "today": dt.date(2026, 11, 9),
    }
    if lookup:
        summary = asyncio.run(run_blackbox(study, repeats=1, **args))
        assert not client.calls
        assert summary.usd == 0
        assert not db_rows(study, t.costs)
        [saved] = db_rows(study, t.runs)
        assert saved.status == "pending"
        assert saved.attempt == 0
    else:
        with pytest.raises(BudgetCapReached, match="approved amount"):
            asyncio.run(run_blackbox(study, repeats=2, **args))
        assert len(client.calls) == 2
        assert sum(c.usd for c in db_rows(study, t.costs)) == pytest.approx(0.235005)


@pytest.mark.parametrize(
    ("provider", "pause"), [("openai", False), ("anthropic", False), ("anthropic", True)]
)
def test_cancellation_during_reservation_does_not_bill_an_unsent_request(
    study, monkeypatch, provider, pause
):
    from brao.runners.blackbox.factory import anthropic_runner
    from brao.storage.writer import Writer
    from tests.runners.test_blackbox_anthropic import SEARCH, StandIn, message

    submit = Writer.submit
    reservations = 0

    async def cancel_before_confirmation(self, op):
        nonlocal reservations
        await submit(self, op)
        if "reserve_cost" in op.__qualname__:
            reservations += 1
            if reservations == 1 + int(pause):
                asyncio.current_task().cancel()

    monkeypatch.setattr(Writer, "submit", cancel_before_confirmation)
    client = StandIn(message(SEARCH, "pause_turn"))
    fakes = Fakes()
    summary = asyncio.run(
        run_blackbox(
            study,
            phase="smoke",
            intent_ids=["g000"],
            repeats=1,
            providers=[provider],
            runner_factory=lambda p: (
                anthropic_runner(p, client=client) if p.name == "anthropic" else fakes.box(p)
            ),
            llm_factory=fakes.llm,
            today=dt.date(2026, 11, 9),
        )
    )
    assert reservations == 1 + int(pause)
    assert not any(box.calls for box in fakes.boxes.values())
    assert len(client.calls) == int(pause)
    charges = db_rows(study, t.costs)
    assert all(c.kind != "estimate" for c in charges)
    assert sum(c.usd for c in charges) == pytest.approx(summary.usd)
    assert summary.usd == pytest.approx(0.014005 if pause else 0)
    [attempt] = db_rows(study, t.runs)
    assert attempt.attempt == int(pause)
    assert attempt.status == ("failed" if pause else "pending")


def test_native_continuations_settle_against_their_own_concurrent_runs(study: Path) -> None:
    from brao.runners.blackbox.factory import anthropic_runner
    from tests.runners.test_blackbox_anthropic import ANSWER, SEARCH, USAGE, StandIn, message

    class Interleaved(StandIn):
        async def create(self, **kwargs):
            messages = kwargs["messages"]
            turn = len(messages)
            await asyncio.sleep(0)
            return message(
                SEARCH if turn <= 7 else [ANSWER],
                "pause_turn" if turn <= 7 else "end_turn",
                usage={**USAGE, "input_tokens": 1000 + turn},
            )

    client = Interleaved()
    summary = asyncio.run(
        run_blackbox(
            study,
            intent_ids=["g000", "g001", "g002"],
            repeats=2,
            providers=["anthropic"],
            runner_factory=lambda p: anthropic_runner(p, client=client),
            llm_factory=Fakes().llm,
            approve_usd=5,
            today=dt.date(2026, 11, 9),
        )
    )
    assert summary.done == {"anthropic": 6}
    costs = db_rows(study, t.costs)
    assert sum(c.usd for c in costs) == pytest.approx(summary.usd)
    assert all(c.kind != "estimate" for c in costs)
    for run in db_rows(study, t.runs):
        tokens = [
            c.input_tokens
            for c in costs
            if c.run_key == run.run_key and c.kind == "llm" and c.provider == "anthropic"
        ]
        assert sorted(tokens) == list(range(1001, 1009))


def test_first_run_of_each_provider_goes_alone(study: Path) -> None:
    active: Counter[str] = Counter()
    peak: dict[str, list[int]] = {}

    class Slow(FakeBlackBox):
        async def run(self, prompt: str, *, location: str | None) -> Any:
            active[self.provider] += 1
            peak.setdefault(self.provider, []).append(active[self.provider])
            await asyncio.sleep(0.01)
            active[self.provider] -= 1
            return await super().run(prompt, location=location)

    def box(provider: Provider) -> FakeBlackBox:
        return Slow(provider.name, lambda p: JSON_ANSWER, model="m", item=provider.model)

    asyncio.run(
        run_blackbox(
            study,
            intent_ids=["g000", "g001"],
            repeats=4,
            runner_factory=box,
            llm_factory=Fakes().llm,
            echo=lambda _: None,
            today=dt.date(2026, 11, 9),
        )
    )
    for provider, levels in peak.items():
        assert levels[0] == 1, provider  # nobody else in flight during the first run
        assert max(levels) > 1, provider  # concurrency resumes afterwards


def test_one_providers_cap_does_not_stop_the_others(study: Path, kit: Path) -> None:
    edit(kit / "panel.yml", "usd_per_provider: 25", "usd_per_provider: 1")
    edit(kit / "providers.yml", "concurrency: {anthropic: 4,", "concurrency: {anthropic: 1,")

    def box(provider: Provider) -> FakeBlackBox:
        tokens = (400_000, 0) if provider.name == "anthropic" else (1_000, 0)  # $0.80 a run
        return FakeBlackBox(
            provider.name, lambda p: JSON_ANSWER, model="m", item=provider.model, tokens=tokens
        )

    with pytest.raises(BudgetCapReached, match="for anthropic") as stop:
        asyncio.run(
            run_blackbox(
                study,
                intent_ids=["g000"],
                repeats=4,
                runner_factory=box,
                llm_factory=Fakes().llm,
                echo=lambda _: None,
                today=dt.date(2026, 11, 9),
            )
        )
    done = Counter(r.provider for r in db_rows(study, t.runs) if r.status == "done")
    assert done["anthropic"] == 1
    assert done["openai"] == 4
    assert "runs not started" in str(stop.value)


def test_an_unexpected_error_fails_only_its_run_and_books_its_reservation(study: Path) -> None:
    class Broken(FakeBlackBox):
        async def run(self, prompt: str, *, location: str | None) -> Any:
            if prompt.startswith("brief 0"):
                raise KeyError("SDK surprise")
            return await super().run(prompt, location=location)

    def box(provider: Provider) -> FakeBlackBox:
        return Broken(provider.name, lambda p: JSON_ANSWER, model="m", item=provider.model)

    summary = asyncio.run(
        run_blackbox(
            study,
            intent_ids=["g000", "g001"],
            repeats=3,
            providers=["openai"],
            runner_factory=box,
            llm_factory=Fakes().llm,
            echo=lambda _: None,
            today=dt.date(2026, 11, 9),
        )
    )
    runs = db_rows(study, t.runs)
    # "brief 0" is g000's repeat 0 only: that run fails, the other five finish
    assert Counter(r.status for r in runs) == Counter({"done": 5, "failed": 1})
    assert summary.cost_unknown == 1
    booked = [c for c in db_rows(study, t.costs) if c.kind == "estimate"]
    assert len(booked) == 1
    assert booked[0].usd == pytest.approx(summary.estimate["openai"].per_run)
    assert "KeyError" in summary.errors[0]


def test_calls_with_unknown_cost_are_booked(study: Path) -> None:
    class Lost(FakeBlackBox):
        async def run(self, prompt: str, *, location: str | None) -> Any:
            raise LLMError("timed out", cost_unknown=True)

    summary = asyncio.run(
        run_blackbox(
            study,
            intent_ids=["g000"],
            repeats=2,
            providers=["anthropic"],
            runner_factory=lambda p: Lost(p.name, lambda _: "", model="m", item=p.model),
            llm_factory=Fakes().llm,
            echo=lambda _: None,
            today=dt.date(2026, 11, 9),
        )
    )
    assert summary.cost_unknown == 2
    assert summary.usd == pytest.approx(2 * summary.estimate["anthropic"].per_run)
    engine = open_engine(study.parents[2] / "runs" / "brao.db", read_only=True)
    found = spent(engine, "analytics-calibration-v1")
    engine.dispose()
    assert found.total == pytest.approx(summary.usd)  # the next invocation sees the booking


def test_budget_cap_stops_new_runs(study: Path, kit: Path) -> None:
    edit(kit / "panel.yml", "usd_total: 60", "usd_total: 3")
    edit(kit / "panel.yml", "usd_per_provider: 25", "usd_per_provider: 3")
    edit(kit / "panel.yml", "confirm_above_usd: 5", "confirm_above_usd: 2.5")
    edit(kit / "providers.yml", "concurrency: {anthropic: 4,", "concurrency: {anthropic: 1,")
    fakes = Fakes(tokens=(1_000_000, 0))  # $2 of input per run, far above the estimate
    with pytest.raises(BudgetCapReached, match="usd_total"):
        measure(study, fakes, intent_ids=["g000"], repeats=4, providers=["anthropic"])
    runs = db_rows(study, t.runs)
    assert Counter(r.status for r in runs) == Counter({"done": 1, "pending": 3})


def test_estimate_beyond_the_remaining_budget_refuses(study: Path, kit: Path) -> None:
    edit(kit / "panel.yml", "usd_total: 60", "usd_total: 1")
    edit(kit / "panel.yml", "usd_per_provider: 25", "usd_per_provider: 1")
    edit(kit / "panel.yml", "confirm_above_usd: 5", "confirm_above_usd: 1")
    with pytest.raises(BudgetCapReached, match="remaining budget"):
        measure(study, Fakes(), split="train", repeats=10, approve_usd=100)


def test_missing_or_expired_prices_refuse_before_any_call(study: Path, kit: Path) -> None:
    with pytest.raises(ConfigError, match=r"models\.gemini/gemini-3\.8-flash: price valid until"):
        measure(study, Fakes(), intent_ids=["g000"], repeats=1, today=dt.date(2027, 1, 1))
    edit(kit.parent / "pricing.yaml", "  openai_web_search:", "  openai_web_search_old:")
    fakes = Fakes()
    with pytest.raises(ConfigError, match=r"tools\.openai_web_search: no price"):
        measure(study, fakes, intent_ids=["g000"], repeats=1)
    assert fakes.boxes == {}


def test_missing_keys_are_named_not_shown(study: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(ConfigError, match="GEMINI_API_KEY") as caught:
        measure(study, Fakes(), intent_ids=["g000"], repeats=1, providers=["openai"])
    assert "test-key" not in str(caught.value)  # openai's extractor is gemini: its key is needed
    measure(study, Fakes(), intent_ids=["g000"], repeats=1, providers=["openai"], dry_run=True)


def test_unfrozen_intents_and_unknown_providers(study: Path, kit: Path) -> None:
    with pytest.raises(ConfigError, match="not configured"):
        measure(study, Fakes(), providers=["mistral"], dry_run=True)
    (kit / "intents.jsonl").write_text("")
    with pytest.raises(ConfigError, match="invalid config"):
        measure(study, Fakes(), dry_run=True)


def test_extractor_is_explicit_even_when_other_assistants_are_removed(study: Path) -> None:
    cal = load_study(study).cal
    alone = cal.model_copy(update={"providers": [cal.providers[0]]})
    assert extractor_provider(alone, "anthropic").name == "openai"
    missing = cal.model_copy(update={"profiles": {"anthropic": cal.profiles["anthropic"]}})
    with pytest.raises(ConfigError, match="missing provider settings"):
        extractor_provider(missing, "anthropic")


def test_freshly_frozen_bigger_study(kit: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for env in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(env, "k")
    path = freeze(kit, make_intents(n_train=12, n_holdout=8))
    summary = measure(path, Fakes(), dry_run=True, repeats=20)
    assert summary.planned == 20 * 20 * 2


def test_main_runs_need_repeats_from_the_pilot(kit: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = freeze(kit, make_intents())
    with pytest.raises(ConfigError, match=r"design\.repeats\.bb is not set"):
        measure(path, Fakes(), dry_run=True)
    assert measure(path, Fakes(), dry_run=True, repeats=2).planned == 6 * 2 * 2


def test_changed_extractor_prompt_requires_fresh_answers_and_cost_samples(study: Path) -> None:
    args = {"intent_ids": ["g000"], "repeats": 2}
    measure(study, Fakes(), **args)
    repeat = measure(study, Fakes(), dry_run=True, **args)
    assert all(e.source.startswith("measured") for e in repeat.estimate.values())
    from tests.config.test_hashing import override_templates

    override_templates(study.parent)
    prompt = study.parent / "prompts/shortlist_extractor.md"
    prompt.write_text(prompt.read_text() + "\nPreserve company names verbatim.\n")
    fresh = Fakes()
    plan = measure(study, fresh, dry_run=True, **args)
    assert plan.todo == plan.planned == 4
    assert all(e.source == "prior" for e in plan.estimate.values())
    assert fresh.boxes == {}
    assert len(db_rows(study, t.runs)) == 4  # dry-run preserves both runs per assistant


def test_unknown_extractor_cost_is_booked_without_repeating_the_buyer(study: Path) -> None:
    class LostExtractor(Fakes):
        def llm(self, model: str, env: str) -> FakeLLM:
            def timeout(_: str) -> str:
                raise LLMError("extractor timed out", cost_unknown=True)

            return FakeLLM(timeout)

    args = {"intent_ids": ["g000"], "repeats": 1, "providers": ["openai"]}
    summary = measure(study, LostExtractor(), **args)
    assert summary.extraction == {"failed": 1}
    assert summary.cost_unknown == 1
    estimates = [c for c in db_rows(study, t.costs) if c.kind == "estimate"]
    assert len(estimates) == 1
    # Only the grading call is unknown. Its reserve is based on the saved
    # answer and the extractor model, without a second buyer generation.
    assert 0 < estimates[0].usd < summary.estimate["openai"].per_run
    assert sum(c.usd for c in db_rows(study, t.costs)) == pytest.approx(summary.usd)
    (run,) = db_rows(study, t.runs)
    assert run.status == "done"
    assert run.answer_blob is not None
    assert measure(study, Fakes(), **args).todo == 0
