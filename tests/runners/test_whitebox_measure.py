from __future__ import annotations

import asyncio
import copy
import datetime as dt
import json

import httpx2
import pytest
from sqlalchemy import select, update

from brao.budget.guard import spent
from brao.budget.pricing import Usage
from brao.errors import BraoError, BudgetCapReached, ConfigError, ProviderCapReached
from brao.llm.fake import FakeLLM
from brao.runners.study import load_study
from brao.runners.whitebox.measure import run_whitebox
from brao.runners.whitebox.model import Turn
from brao.storage import schema as t
from brao.storage.db import open_engine
from brao.web.search import SearchClient
from tests.runners.conftest import edit
from tests.runners.test_whitebox_agent import call


@pytest.fixture
def wb_study(study, monkeypatch):
    edit(
        study.parent / "providers.yml",
        "brave: {api_key_env: BRAVE_API_KEY}",
        "brave: {api_key_env: BRAVE_API_KEY, storage_rights: true}",
    )
    edit(study, "repeats: {bb: 20}", "repeats: {bb: 20, wb: 1}")
    for name in ("BRAVE_API_KEY", "SERPER_API_KEY"):
        monkeypatch.setenv(name, "test-search-key")
    return study


class Fakes:
    def __init__(self, fail=None, extract_fail=False):
        self.turns = []
        self.searches = []
        self.fail = fail
        self.extract_fail = extract_fail

    def model(self, provider):
        owner = self

        class Model:
            async def turn(self, messages, tools):
                owner.turns.append((provider.name, copy.deepcopy(messages)))
                if owner.fail:
                    raise owner.fail
                message = {"role": "assistant"}
                if len(messages) == 2:
                    message["tool_calls"] = [call("search", "query", "Analytics")]
                else:
                    message["content"] = "Consider Splunk. https://example.com/product"
                return Turn(
                    message,
                    provider.model,
                    (
                        Usage(
                            "llm", provider.name, provider.model, input_tokens=100, output_tokens=50
                        ),
                    ),
                    "stop",
                    {"message": message},
                )

        return Model()

    def search(self, engine, cfg):
        def respond(request):
            self.searches.append(request)
            row = {
                "title": "Title",
                "url": "https://example.com/product",
                "link": "https://example.com/product",
                "description": "snippet",
                "snippet": "snippet",
            }
            return httpx2.Response(
                200, json={"web": {"results": [row]}, "organic": [row], "credits": 1}
            )

        return SearchClient(engine, cfg, transport=httpx2.MockTransport(respond))

    def extractor(self, model, env):
        def respond(prompt):
            if self.extract_fail:
                raise RuntimeError("extractor interrupted")
            return '{"shortlist":[{"vendor":"Splunk","rank":1}]}'

        return FakeLLM(respond)


def measure(path, fakes, **kw):
    kw.setdefault("smoke", True)
    return asyncio.run(
        run_whitebox(
            path,
            model_factory=fakes.model,
            search_factory=fakes.search,
            llm_factory=fakes.extractor,
            echo=lambda s: None,
            **kw,
        )
    )


def test_smoke_both_providers_and_resume(wb_study):
    fakes = Fakes()
    report = measure(wb_study, fakes)
    assert report["planned"] == 4
    assert len(fakes.turns) == 8
    assert len(fakes.searches) == 4
    assert all(r["status"] == "done" and r["extraction"] == "extractor" for r in report["runs"])
    assert len(report["web"]) == 4
    assert measure(wb_study, fakes)["invocation_booked_usd"] == 0
    assert len(fakes.turns) == 8
    db = open_engine(wb_study.parents[2] / "runs" / "brao.db")
    try:
        with db.connect() as conn:
            assert set(conn.execute(select(t.citations.c.kind)).scalars()) == {
                "search_result",
                "answer",
            }
            assert set(conn.execute(select(t.runs.c.harness)).scalars()) == {"wb"}
            assert set(conn.execute(select(t.costs.c.kind)).scalars()) == {"llm", "search_api"}
    finally:
        db.dispose()


def test_dry_run_no_clients_or_keys(wb_study, monkeypatch):
    for env in (
        "BRAVE_API_KEY",
        "SERPER_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(env, raising=False)
    fakes = Fakes()
    result = measure(wb_study, fakes, dry_run=True)
    assert result["estimated_usd"] > 0
    assert not fakes.turns
    assert not fakes.searches


def test_extraction_failure_preserves_answer_and_does_not_repeat_buyer(wb_study):
    fakes = Fakes(extract_fail=True)
    report = measure(wb_study, fakes, providers=["openai"])
    assert all(r["status"] == "done" and r["extraction"] == "failed" for r in report["runs"])
    assert report["unknown_costs"] == 2
    assert len(fakes.turns) == 4
    measure(wb_study, fakes, providers=["openai"])
    assert len(fakes.turns) == 4
    db = open_engine(wb_study.parents[2] / "runs" / "brao.db")
    try:
        with db.connect() as conn:
            assert all(conn.execute(select(t.runs.c.answer_blob)).scalars())
            assert list(
                conn.execute(select(t.costs.c.usd).where(t.costs.c.kind == "estimate")).scalars()
            )
    finally:
        db.dispose()


def test_unknown_cost_is_durable_and_three_attempts_stop(wb_study):
    fakes = Fakes(fail=RuntimeError("lost response"))
    for _ in range(3):
        report = measure(wb_study, fakes, providers=["openai"])
        assert report["unknown_costs"] == 2
    assert len(fakes.turns) == 6
    report = measure(wb_study, fakes, providers=["openai"])
    assert report["invocation_booked_usd"] == 0
    assert len(fakes.turns) == 6
    assert all(r["attempt"] == 3 and r["status"] == "failed" for r in report["runs"])


def test_budget_cap_prevents_first_paid_call(wb_study):
    fakes = Fakes()
    with pytest.raises(BudgetCapReached):
        measure(wb_study, fakes, approve_usd=0.00001)
    assert not fakes.turns
    assert not fakes.searches


def test_collection_window_enforced_before_new_calls(wb_study):
    fakes = Fakes()
    measure(wb_study, fakes, providers=["openai"])
    db = open_engine(wb_study.parents[2] / "runs" / "brao.db")
    with db.begin() as conn:
        conn.execute(
            update(t.runs).values(
                started_at=(dt.datetime.now(dt.UTC) - dt.timedelta(days=4)).isoformat()
            )
        )
    db.dispose()
    with pytest.raises(ConfigError, match="window"):
        measure(wb_study, fakes, providers=["anthropic"])
    assert len(fakes.turns) == 4


def test_usage_cost_survives_final_checkpoint(wb_study):
    report = measure(wb_study, Fakes(), providers=["openai"])
    db = open_engine(wb_study.parents[2] / "runs" / "brao.db")
    try:
        assert spent(db, "analytics-calibration-v1").total == pytest.approx(
            report["invocation_booked_usd"]
        )
    finally:
        db.dispose()


def test_pending_only_continues_unstarted_jobs_without_retrying_failed_samples(wb_study):
    failed = measure(wb_study, Fakes(fail=RuntimeError("interrupted")), providers=["openai"])
    assert all(r["status"] == "failed" and r["attempt"] == 1 for r in failed["runs"])
    fresh = Fakes()
    result = measure(wb_study, fresh, pending_only=True)
    assert len(fresh.turns) == 4
    assert {provider for provider, _ in fresh.turns} == {"anthropic"}
    assert sum(r["status"] == "done" for r in result["runs"]) == 2
    assert sum(r["status"] == "failed" and r["attempt"] == 1 for r in result["runs"]) == 2
    again = measure(wb_study, fresh, pending_only=True)
    assert again["invocation_booked_usd"] == 0
    assert len(fresh.turns) == 4


def test_report_only_keeps_failed_attempts_without_keys_or_clients(wb_study, monkeypatch):
    fakes = Fakes(fail=RuntimeError("lost response"))
    before = measure(wb_study, fakes, providers=["openai"])
    for env in (
        "BRAVE_API_KEY",
        "SERPER_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(env, raising=False)

    def unexpected(*args, **kwargs):
        raise AssertionError("report must not create clients")

    monkeypatch.setattr("brao.runners.whitebox.model.LiteLLMModel.__init__", unexpected)
    monkeypatch.setattr("brao.web.search.SearchClient.__init__", unexpected)
    monkeypatch.setattr("brao.web.fetch.Fetcher.__init__", unexpected)
    measure(wb_study, Fakes(), report_only=True)
    study = load_study(wb_study)
    path = study.calibration.resolve(study.cal.report.out) / "smoke_whitebox.json"
    report = json.loads(path.read_text())
    assert report["plan_booked_usd"] == pytest.approx(before["plan_booked_usd"])
    assert report["plan_unknown_reserves"] == 2
    assert report["invocation_booked_usd"] == 0
    assert sum(r["status"] == "failed" and r["attempt"] == 1 for r in report["runs"]) == 2
    assert sum(r["status"] == "pending" and r["attempt"] == 0 for r in report["runs"]) == 2


def test_provider_cap_does_not_stop_other_buyers_using_its_extractor(wb_study, monkeypatch):
    from brao.runners.whitebox.costs import CallBudget

    ensure = CallBudget.ensure

    def capped(self, provider, estimate):
        if provider == "openai":
            raise ProviderCapReached("openai buyer allocation exhausted", provider)
        ensure(self, provider, estimate)

    monkeypatch.setattr(CallBudget, "ensure", capped)
    fakes = Fakes()
    with pytest.raises(ProviderCapReached):
        measure(wb_study, fakes)
    # Anthropic uses OpenAI extraction. The cap applies to runs originating with OpenAI.
    assert {name for name, _ in fakes.turns} == {"anthropic"}
    report = measure(wb_study, fakes, report_only=True)
    assert sum(r["status"] == "done" for r in report["runs"]) == 2
    assert sum(r["status"] == "pending" and r["attempt"] == 0 for r in report["runs"]) == 2


def test_search_access_failure_is_counted_and_preserved_before_queue_stops(wb_study):
    fakes = Fakes()

    def denied(engine, cfg):
        return SearchClient(
            engine,
            cfg,
            transport=httpx2.MockTransport(
                lambda r: httpx2.Response(401, json={"error": "no access"})
            ),
        )

    fakes.search = denied
    with pytest.raises(BraoError, match="access unavailable"):
        measure(wb_study, fakes, providers=["openai"])
    report = measure(wb_study, fakes, providers=["openai"], report_only=True)
    assert sum(r["search_calls"] for r in report["runs"]) == 1
    assert sum(r["web_errors"] for r in report["runs"]) == 1
    assert sum(r["status"] == "pending" for r in report["runs"]) == 1
    assert report["web"][0]["attributes"]["evidence_blob"]


def test_resume_requires_search_keys_only_for_pending_providers(wb_study, monkeypatch):
    fakes = Fakes()
    measure(wb_study, fakes, providers=["anthropic"])
    monkeypatch.delenv("BRAVE_API_KEY")
    report = measure(wb_study, fakes, providers=["anthropic", "openai"])
    assert [row["status"] for row in report["runs"]] == ["done"] * 4


def test_completed_turn_preserves_tool_signatures_and_closes_finish():
    from brao.runners.whitebox.measure import completed_turn

    messages = [
        {"role": "user", "content": "Which one?"},
        {
            "role": "assistant",
            "tool_calls": [call("search", "query", "Analytics")],
            "provider_specific_fields": {"signature": "opaque"},
        },
        {
            "role": "tool",
            "tool_call_id": "id",
            "content": '{"hits": ["A"], "_brao_limits": {"final_answer_only": true}}',
        },
        {"role": "assistant", "tool_calls": [call("finish", "answer", "A")]},
    ]
    completed = completed_turn(messages, "A")
    assert completed[:2] == messages[:2]
    assert completed[2]["content"] == '{"hits":["A"]}'
    assert completed[3] == {"role": "assistant", "content": "A"}
    assert "_brao_limits" in messages[2]["content"]
