"""Customer baseline, first-fetch screen and offline reports."""

import json
from functools import partial
from urllib.parse import unquote, urlsplit

import pytest
from typer.testing import CliRunner

from brao.calibration import company
from brao.calibration.company_check import load_check
from brao.cli import app
from brao.errors import CheckpointRequired
from brao.llm.fake import FakeLLM
from brao.runners.whitebox import measure as wb
from brao.runners.whitebox.model import Turn
from brao.web.fetch import FetchResult
from tests.runners.conftest import edit
from tests.runners.research_cases import whitebox_screen
from tests.runners.test_measure import Fakes as Blackboxes
from tests.runners.test_whitebox_agent import call
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401


@pytest.fixture
def check_path(wb_study, monkeypatch):  # noqa: F811
    monkeypatch.setattr("brao.calibration.proposals.supports_strict_schema", lambda model: False)
    path = wb_study.parent / "page-check.yaml"
    edits = [
        ("<vendor_id>-pricing", "customer-test"),
        ("vendor: <vendor_id>", "vendor: splunk_es"),
        ("https://<vendor-domain>/pricing", "https://splunk.com/pricing"),
        ("  n: 16", "  ids: [g001, g002]\n  n: 2"),
        ("providers: [anthropic, openai]", "providers: [openai]"),
        ("providers: auto", "providers: [openai]"),
        ("repeats: 10", "repeats: 2"),
    ]
    for old, new in edits:
        edit(path, old, new)
    with path.open("a") as stream:
        stream.write("\nfacts: {sheet: ./evidence.yaml}\n")
    sheet = path.parent / "evidence.yaml"
    sheet.write_text("""vendor: splunk_es
status: confirmed
confirmed_by: Test Reviewer
confirmed_at: '2026-11-01T12:00:00Z'
facts:
  - id: f_entra
    requirement: null
    meets: null
    statement: "Supports Entra ID."
    evidence_url: https://splunk.com/integrations
""")
    return path


def cli(*args, code=0):
    result = CliRunner().invoke(app, list(map(str, args)), catch_exceptions=False)
    assert result.exit_code == code, result.output
    return result.output


def test_only_page_edits_need_a_confirmed_evidence_file(check_path):
    edit(check_path, "facts: {sheet: ./evidence.yaml}", "")
    (check_path.parent / "evidence.yaml").unlink()
    with pytest.raises(CheckpointRequired, match=r"facts\.sheet"):
        whitebox_screen(check_path, fact="f_entra", dry_run=True)
    with pytest.raises(CheckpointRequired, match=r"facts\.sheet"):
        whitebox_screen(check_path, dry_run=True)
    with pytest.raises(CheckpointRequired, match=r"facts\.sheet"):
        cli(
            "check",
            "propose",
            check_path,
            "--page",
            check_path,
            "--model",
            "test/model",
            "--variants",
            "1",
            "--dry-run",
        )


class WebExperiment:
    def __init__(self, fail=False):
        self.turns = []
        self.fetches = []
        self.fail = fail

    def model(self, provider):
        owner = self

        class Model:
            async def turn(self, messages, tools):
                owner.turns.append(messages.copy())
                message = {"role": "assistant"}
                if len(messages) == 2 and messages[1]["content"].startswith("brief"):
                    message["tool_calls"] = [
                        call("fetch", "url", "https://splunk.com/pricing#info")
                    ]
                    message["provider_specific_fields"] = {"signature": "signed"}
                elif len(messages) > 2:
                    if owner.fail:
                        raise RuntimeError("control lost after reading the page")
                    text = json.loads(messages[-1]["content"])["text"]
                    message["content"] = (
                        "Splunk" if text.startswith("Supports Entra ID.") else "Elastic"
                    )
                else:
                    message["content"] = "Elastic"
                return Turn(message, provider.model, (), "stop", message)

        return Model()

    def fetcher(self, cfg, blobs):
        owner = self

        class Fetcher:
            async def fetch(self, url, page_chars):
                owner.fetches.append(url)
                return FetchResult(url, "https://splunk.com/pricing", "ok", 200, text="Overview.")

            async def close(self):
                pass

        return Fetcher()

    @staticmethod
    def extractor(model, env):
        return FakeLLM(
            lambda prompt: json.dumps(
                {
                    "shortlist": [
                        {
                            "vendor": "Splunk"
                            if any(
                                f"<answer>\n{prefix}Splunk\n</answer>" in prompt
                                for prefix in ("", "[1] ")
                            )
                            else "Elastic",
                            "rank": 1,
                        }
                    ]
                }
            )
        )


def with_fakes(monkeypatch, model):
    bb = Blackboxes()
    monkeypatch.setattr(
        company,
        "run_blackbox",
        partial(company.run_blackbox, runner_factory=bb.box, llm_factory=bb.llm),
    )
    monkeypatch.setattr(
        wb,
        "run_whitebox",
        partial(
            wb.run_whitebox,
            model_factory=model.model,
            fetch_factory=model.fetcher,
            llm_factory=model.extractor,
        ),
    )
    return bb


def test_customer_check_e2e(check_path, monkeypatch):
    from pathlib import Path

    model = WebExperiment()
    with_fakes(monkeypatch, model)
    # A previously measured native baseline supplies context for the page report.
    import asyncio

    asyncio.run(company.company_stage(check_path, confidence=95))
    run = partial(whitebox_screen, check_path, fact="f_entra")
    run(dry_run=True)
    assert model.turns == []
    run()
    check = load_check(check_path)
    report = json.loads((check.out / "page-test" / "report.json").read_text())
    assert report["confidence"] == 90
    assert json.loads((check.out / "baseline.json").read_text())["confidence"] == 95
    group = report["providers"][0]
    assert group["paired"]["all_requests"]["change_pp"] == 50
    assert group["paired"]["among_exposed"]["change_pp"] == 100
    assert group["exposure"] == 0.5
    for filename in ("funnel.html", "report.md"):
        readable = (check.out / "page-test" / filename).read_text()
        assert "Among page readers" in readable
        assert "file:///" in readable
    case = group["cases"][0]
    assert case["blackbox"]["valid"] == 2
    assert case["whitebox_original"]["hits"] == 0
    assert case["whitebox_variant"]["hits"] == 1
    pair = case["paired"]["all_requests"]
    assert pair["valid_pairs"] == 2
    assert pair["interval_pp"][0] < 50 <= pair["interval_pp"][1]
    assert len(model.turns) == 4
    assert len(model.fetches) == 1
    assert model.turns[1][:-1] == model.turns[2][:-1]
    assert model.turns[2][-2]["provider_specific_fields"]["signature"] == "signed"
    assert (
        json.loads(model.turns[1][-1]["content"])["_brao_limits"]
        == json.loads(model.turns[2][-1]["content"])["_brao_limits"]
    )
    for row in case["blackbox"]["answers"]:
        assert Path(unquote(urlsplit(row["answer_uri"]).path)).is_file()
    assert (
        case["whitebox_original"]["answers"][1]["run_key"]
        == case["whitebox_variant"]["answers"][1]["run_key"]
    )
    run()
    monkeypatch.delenv("GEMINI_API_KEY")
    run(report_only=True)
    assert len(model.turns) == 4
    assert (
        group == json.loads((check.out / "page-test" / "report.json").read_text())["providers"][0]
    )
    edit(check_path, "repeats: 2", "repeats: 3")
    with pytest.raises(company.ConfigError, match="frozen check plan"):
        run()


def test_resume_preserves_failed_exposure_and_exclusions(check_path, monkeypatch):
    model = WebExperiment(fail=True)
    with_fakes(monkeypatch, model)
    run = partial(whitebox_screen, check_path, fact="f_entra")
    run()
    n = len(model.turns)
    monkeypatch.delenv("GEMINI_API_KEY")
    run()
    assert len(model.turns) == n
    p = json.loads((load_check(check_path).out / "page-test" / "report.json").read_text())[
        "providers"
    ][0]["paired"]
    assert p["known_exposed"] == 1
    assert p["excluded_or_pending_pairs"] == 1
    assert p["all_requests"]["interval_pp"] is None


def test_declined_budget_does_not_freeze_new_check(check_path):
    edit(check_path, "confirm_above_usd: 5", "confirm_above_usd: 0")
    run = partial(whitebox_screen, check_path, fact="f_entra")
    with pytest.raises(CheckpointRequired):
        run()
    edit(check_path, "repeats: 2", "repeats: 1")
    run(dry_run=True)


def test_resume_unstarted_variant_from_exact_saved_fork(check_path, monkeypatch):
    model = WebExperiment()
    with_fakes(monkeypatch, model)
    run = partial(whitebox_screen, check_path, fact="f_entra")
    reserve = wb.llm_reserve

    def expensive_continuation(pricing, model_id, text, output_tokens):
        if "Supports Entra ID." in text:
            return 200
        return reserve(pricing, model_id, text, output_tokens)

    with monkeypatch.context() as m:
        m.setattr(wb, "llm_reserve", expensive_continuation)
        with pytest.raises(company.BudgetCapReached):
            run()
    out = load_check(check_path).out / "page-test" / "report.json"
    before = json.loads(out.read_text())["providers"][0]
    assert before["paired"]["known_exposed"] == 1
    assert before["cases"][0]["whitebox_variant"]["answers"][0]["outcome"] == "pending"
    assert before["paired"]["all_requests"]["interval_pp"] is None
    assert len(model.fetches) == 1
    run()
    after = json.loads(out.read_text())["providers"][0]
    assert after["paired"]["all_requests"]["change_pp"] == 50
    assert len(model.fetches) == 1
    assert len(model.turns) == 4


def test_no_exposure_and_missing_blackbox_are_visible(check_path, monkeypatch):
    model = WebExperiment()
    with_fakes(monkeypatch, model)
    edit(check_path, "https://splunk.com/pricing", "https://splunk.com/other")
    run = partial(whitebox_screen, check_path, fact="f_entra")
    run()
    group = json.loads((load_check(check_path).out / "page-test" / "report.json").read_text())[
        "providers"
    ][0]
    assert group["cases"][0]["blackbox"]["inclusion"] is None
    assert group["paired"]["known_unexposed"] == 2
    assert group["paired"]["all_requests"]["change_pp"] == 0
    assert group["paired"]["all_requests"]["interval_pp"][1] > 0
    assert group["paired"]["among_exposed"]["change_pp"] is None
    assert len(model.turns) == 3


def test_only_confirmed_target_fact_can_be_used(check_path):
    from brao.config.facts import Fact

    check = load_check(check_path)
    with pytest.raises(company.ConfigError, match="choose a confirmed fact"):
        company.page_edit(check, "unknown")
    check.facts = check.facts.model_copy(update={"status": "draft"})
    with pytest.raises(CheckpointRequired):
        company.page_edit(check, "f_entra")
    check.facts = check.facts.model_copy(
        update={
            "status": "confirmed",
            "facts": [
                Fact(id="f_entra", requirement="example", meets=False, statement="No integration.")
            ],
        }
    )
    with pytest.raises(company.ConfigError, match="product gaps"):
        company.page_edit(check, "f_entra")


def test_exposure_requires_success_on_the_exact_final_resource():
    from brao.runners.whitebox.agent import PageEdit

    edit = PageEdit("https://Splunk.com:443", "Confirmed.")
    assert edit.matches("fetch", {"url": "https://splunk.com/#anchor", "status": "ok"})
    assert not edit.matches("search", {"url": "https://splunk.com/", "status": "ok"})
    assert not edit.matches("fetch", {"url": "https://splunk.com/", "status": "error"})
    target = PageEdit("https://splunk.com/a%2Fb?q=1", "Confirmed.")
    for other in (
        "https://example.com/a%2Fb?q=1",
        "https://splunk.com/a/b?q=1",
        "https://splunk.com/a%2Fb?q=2",
    ):
        assert not target.matches("fetch", {"url": other, "status": "ok"})


def test_generated_family_shares_original_and_freezes_review(check_path, monkeypatch):
    from brao.calibration import proposals

    model = WebExperiment()
    with_fakes(monkeypatch, model)
    page = check_path.parent / "visible.txt"
    page.write_text("Frozen starting page.")
    check = load_check(check_path)
    author = check.study.cal.provider("openai").model
    judge = check.study.cal.roles["openai"].extractor
    texts = iter(["Supports Entra ID.", "Integration with Entra ID.", "Unsupported promise."])
    captured = []

    def fake(model_id, env, *, fallbacks):
        assert not fallbacks

        def answer(prompt):
            captured.append((model_id, prompt))
            if model_id == author:
                block = next(texts)
                return json.dumps({"hypothesis": f"Lead with {block}", "blocks": [block]})
            assert model_id == judge
            if len(captured) == 2:
                raise TimeoutError("test reviewer interrupted")
            quote = "made up" if "Unsupported promise." in prompt else "Entra ID"
            return json.dumps(
                {
                    "permitted_edits": True,
                    "distinct_hypothesis": True,
                    "judgments": [
                        {
                            "block": 1,
                            "entailed": True,
                            "no_claim": False,
                            "fact_ids": ["f_entra"],
                            "quotes": [{"fact_id": "f_entra", "quote": quote}],
                            "unsupported": None,
                        }
                    ],
                }
            )

        return FakeLLM(answer)

    monkeypatch.setattr(proposals, "make_llm", fake)
    proposal = [
        "check",
        "propose",
        check_path,
        "--page",
        page,
        "--model",
        author,
        "--variants",
        "3",
    ]
    assert "6 calls" in cli(*proposal, "--dry-run")
    assert not captured
    with pytest.raises(CheckpointRequired):
        cli(*proposal, "--approve-usd", "0.00001")
    assert not captured
    with pytest.raises(TimeoutError, match="reviewer interrupted"):
        cli(*proposal)
    assert "5 calls remaining" in cli(*proposal, "--dry-run")
    cli(*proposal)
    assert [m for m, _ in captured].count(author) == 3
    assert len(captured) == 7
    assert all(check.test[0].texts[0] not in prompt for _, prompt in captured)
    frozen = check.saved("proposals")
    assert len(frozen["accepted"]) == 2
    assert frozen["rejected"][0]["id"] == "variant-3"
    assert "quote failed" in frozen["rejected"][0]["reason"]
    cli(*proposal)
    assert len(captured) == 7
    run = partial(whitebox_screen, check_path)
    assert "6 runs" in run(dry_run=True)
    assert model.turns == []
    run()
    assert len(model.fetches) == 1
    assert len(model.turns) == 5
    observed = [
        json.loads(messages[-1]["content"])["text"] for messages in model.turns if len(messages) > 2
    ]
    assert observed == ["Frozen starting page.", "Supports Entra ID.", "Integration with Entra ID."]
    report = json.loads((check.out / "page-test" / "report.json").read_text())
    assert report["requested"] == 3
    first, second = [v["providers"][0] for v in report["variants"]]
    assert first["cases"][0]["whitebox_original"] == second["cases"][0]["whitebox_original"]
    assert first["paired"]["all_requests"]["change_pp"] == 50
    assert second["paired"]["all_requests"]["change_pp"] == 0
    assert first["paired"]["family_interval_pp"]
    assert "variant-3" in (check.out / "page-test" / "funnel.html").read_text()
    run(report_only=True)
    run()
    assert len(model.turns) == 5
    page.write_text("A new original.")
    with pytest.raises(company.ConfigError, match="frozen check plan"):
        cli(*proposal)


@pytest.mark.parametrize("exhaust_review", [False, True])
def test_truncated_factual_review_resumes_with_a_larger_budgeted_output(
    check_path, monkeypatch, exhaust_review
):
    from brao.budget.pricing import Usage
    from brao.calibration import proposals
    from brao.errors import BudgetCapReached
    from brao.llm.base import LLMError

    page = check_path.parent / "visible.txt"
    page.write_text("Frozen original.")
    check = load_check(check_path)
    author = check.study.cal.provider("openai").model
    judge = check.study.cal.roles["openai"].extractor
    calls = []

    class Reviewer(FakeLLM):
        async def complete(self, prompt, *, model, max_tokens, effort=None):
            calls.append((model, max_tokens))
            if exhaust_review and model == judge and len(calls) == 3:
                raise TimeoutError("interrupted extended review")
            if model == judge and (max_tokens == 4096 or exhaust_review):
                usage = Usage("llm", "google", model, output_tokens=max_tokens - 4)
                raise LLMError(
                    f"answer incomplete (max_output_tokens={max_tokens})", usage=(usage,)
                )
            return await super().complete(prompt, model=model, max_tokens=max_tokens)

    def fake(model_id, env, *, fallbacks):
        reply = (
            {"hypothesis": "Surface the integration", "blocks": ["Supports Entra ID."]}
            if model_id == author
            else {
                "distinct_hypothesis": True,
                "permitted_edits": True,
                "judgments": [
                    {
                        "block": 1,
                        "entailed": True,
                        "no_claim": False,
                        "fact_ids": ["f_entra"],
                        "quotes": [{"fact_id": "f_entra", "quote": "Entra ID"}],
                        "unsupported": None,
                    }
                ],
            }
        )
        return Reviewer(lambda _: json.dumps(reply))

    monkeypatch.setattr(proposals, "make_llm", fake)
    args = ["check", "propose", check_path, "--page", page, "--model", author, "--variants", "1"]
    with pytest.raises(LLMError, match="incomplete"):
        cli(*args)
    preview = cli(*args, "--dry-run")
    assert "1 calls remaining" in preview
    assert "16384-token output limit" in preview
    with pytest.raises(BudgetCapReached):
        cli(*args, "--approve-usd", "0.000001")
    assert calls == [(author, 4096), (judge, 4096)]
    if exhaust_review:
        with pytest.raises(TimeoutError, match="interrupted extended"):
            cli(*args)
        with pytest.raises(LLMError, match="incomplete"):
            cli(*args)
        assert "0 calls remaining, forecast $0.0000" in cli(*args, "--dry-run")
    cli(*args)
    cli(*args)
    expected_retries = 2 if exhaust_review else 1
    assert calls == [(author, 4096), (judge, 4096), *[(judge, 16384)] * expected_retries]
    family = check.saved("proposals")
    if exhaust_review:
        assert not family["accepted"]
        assert family["rejected"][0]["outcome"] == "unavailable"
    else:
        assert len(family["accepted"]) == 1
