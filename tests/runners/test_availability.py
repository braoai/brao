from collections import Counter
from pathlib import Path

import pytest

from brao.errors import BraoError
from brao.llm.base import LLMError, ProviderUnavailable
from brao.llm.fake import FakeLLM
from brao.storage import schema as t
from tests.runners.test_measure import Fakes, db_rows, measure


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_account_error_leaves_queue_pending_and_resume_preserves_attempts(
    study: Path, provider: str
) -> None:
    calls = 0

    def unavailable(prompt: str) -> str:
        nonlocal calls
        calls += 1
        raise ProviderUnavailable("no credits", provider=provider)

    with pytest.raises(BraoError, match="fix access before resuming"):
        measure(study, Fakes(unavailable), providers=[provider], intent_ids=["g000"], repeats=10)
    assert calls == 1
    rows = db_rows(study, t.runs)
    assert Counter((r.status, r.attempt) for r in rows) == {("failed", 1): 1, ("pending", 0): 9}
    resumed = measure(study, Fakes(), providers=[provider], intent_ids=["g000"], repeats=10)
    assert resumed.done[provider] == 10
    assert Counter(r.attempt for r in db_rows(study, t.runs)) == {1: 9, 2: 1}


def test_transient_failure_does_not_stop_queue(study: Path) -> None:
    def transient(_: str) -> str:
        raise LLMError("rate limited")

    summary = measure(study, Fakes(transient), providers=["openai"], intent_ids=["g000"], repeats=4)
    assert summary.failed == {"openai": 4}
    assert summary.unavailable == {}


def test_unavailable_extractor_retains_answer_and_stops_dependent_queue(study: Path) -> None:
    class BrokenExtractor(Fakes):
        def llm(self, model: str, env: str) -> FakeLLM:
            def broken(_: str) -> str:
                raise ProviderUnavailable("invalid credentials", provider="google")

            return FakeLLM(broken)

    with pytest.raises(BraoError, match="provider access unavailable"):
        measure(study, BrokenExtractor(), providers=["openai"], intent_ids=["g000"], repeats=10)
    rows = db_rows(study, t.runs)
    assert Counter(r.status for r in rows) == {"done": 1, "pending": 9}
    (done,) = [r for r in rows if r.status == "done"]
    assert done.extraction == "failed"
    assert done.answer_blob
    assert measure(study, Fakes(), providers=["openai"], intent_ids=["g000"], repeats=10).todo == 9


def test_independent_provider_continues(study: Path) -> None:
    from brao.runners.blackbox.fake import FakeBlackBox

    # OpenAI can continue because its extractor uses a separate Google endpoint.
    class Mixed(Fakes):
        def box(self, provider):
            if provider.name == "anthropic":

                def fail(_: str) -> str:
                    raise ProviderUnavailable("region not supported", provider="anthropic")

                return FakeBlackBox(provider.name, fail, model="m", item=provider.model)
            return super().box(provider)

    with pytest.raises(BraoError, match="provider access unavailable"):
        measure(study, Mixed(), providers=["anthropic", "openai"], intent_ids=["g000"], repeats=6)
    rows = db_rows(study, t.runs)
    assert sum(r.status == "done" and r.provider == "openai" for r in rows) == 6
    assert sum(r.status == "pending" and r.provider == "anthropic" for r in rows) == 5
